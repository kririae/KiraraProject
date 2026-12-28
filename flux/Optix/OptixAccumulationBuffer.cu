#include <cstddef>
#include <cstdint>
#include <new>
#include <stdexcept>
#include <type_traits>

#include "flux/Optix/KernelUtils.cuh"
#include "flux/Optix/OptixAccumulationBuffer.h"
#include "flux/Optix/OptixAccumulationBufferPImpl.h"
#include "flux/Scene/AdaptiveSampling.h"
#include "flux/Scene/FilmImpl.h"

namespace flux {
namespace {
struct ClearFilmChannels {
    Film::Impl film;

    KIRA_DEVICE void operator()(std::size_t index) const noexcept { film.clear(index); }
};

struct ScaleFilmChannels {
    Film::Impl film;
    Spectrum *classAColor;
    std::uint32_t const *activePixels;
    float accumWeight;
    float accumGuideWeight;

    KIRA_DEVICE void operator()(std::size_t index) const noexcept {
        std::size_t const pixelIndex{
            activePixels != nullptr ? static_cast<std::size_t>(activePixels[index]) : index
        };
        film.scale(pixelIndex, accumWeight, accumGuideWeight);
        if (classAColor != nullptr)
            classAColor[pixelIndex] = classAColor[pixelIndex] * accumWeight;
    }
};

struct Resolve {
    Spectrum *color;
    Spectrum const *classAColor;
    Spectrum const *classBColor;
    std::uint32_t const *activePixels;

    KIRA_DEVICE void operator()(std::size_t index) const noexcept {
        std::size_t const pixelIndex{
            activePixels != nullptr ? static_cast<std::size_t>(activePixels[index]) : index
        };
        color[pixelIndex] = classAColor[pixelIndex] + classBColor[pixelIndex];
    }
};
} // namespace

OptixAccumulationBuffer::pImpl::pImpl(
    OptixDeviceSession const &deviceSession, FilmSpec const &spec, std::uint64_t target,
    AdaptiveSamplingSpec adaptiveSpec
)
    : session(deviceSession), cudaContextGuard(std::in_place, deviceSession.getPrimaryContext()),
      targetSamples{target}, adaptiveSampling{adaptiveSpec} {
    detail::checkFilmSpec(spec);
    detail::checkAdaptiveSamplingSpec(adaptiveSampling);

    film.width = spec.resolution.x();
    film.height = spec.resolution.y();
    activePixelCount = getPixelCount();
    auto const pixelCount = static_cast<std::size_t>(activePixelCount);
    storage.forEach([&](auto &channel) {
        using Channel = typename std::remove_reference_t<decltype(channel)>::ChannelType;
        if (!any(spec.channels & Channel::flag))
            return;
        channel.buffer.resize(pixelCount);
        film.channels.template get<Channel>().data = channel.buffer.data();
    });

    if (adaptiveSampling.isEnabled() && film.hasChannel<ColorChannel>()) {
        classAColor.resize(pixelCount);
        classBColor.resize(pixelCount);
        activePixels.emplace(session, spec.resolution);
    }

    // The allocations are stream-ordered, so wait for them before the buffer is used.
    cudaCheck(cudaStreamSynchronize(deviceSession.getStream()));
    cudaContextGuard.reset();
}

OptixAccumulationBuffer::pImpl::~pImpl() {
    // Member destruction enqueues stream releases that need the session's context current. C++
    // destroys the members declared after cudaContextGuard first, then cudaContextGuard, which
    // pops.
    cudaContextGuard.emplace(session.getPrimaryContext(), std::nothrow);
}

OptixBatchParams OptixAccumulationBuffer::pImpl::beginBatch(std::uint32_t samplesPerPixel) {
    auto batch = OptixBatchParams{
        .film = film,
        .activePixelCount = static_cast<std::uint32_t>(activePixelCount),
        .samplesPerPixel = samplesPerPixel,
        .accumSamples = samples,
        .targetSamples = targetSamples,
    };
    if (activePixels) {
        batch.film.channels.get<ColorChannel>().data = classBColor.data();
        batch.classAColor = classAColor.data();
        if (activePixelCount < getPixelCount())
            batch.activePixels = activePixels->getIndices();
    }

    clear();
    if (batch.accumSamples != 0) {
        scaleChannels(batch);
        return batch;
    }

    clearChannels();
    if (activePixels)
        activePixels->activateAll();
    return batch;
}

void OptixAccumulationBuffer::pImpl::endBatch(OptixBatchParams const &batch) {
    std::uint64_t activeCount{batch.activePixelCount};
    if (activePixels) {
        resolve(batch);
        if (shouldEvaluateAdaptiveSampling(adaptiveSampling, batch.getTotalSamples()))
            activeCount = activePixels->retireConverged(
                classAColor.data(), classBColor.data(), adaptiveSampling.noiseThreshold
            );
    }

    cudaCheck(cudaStreamSynchronize(session.getStream()));
    samples = batch.getTotalSamples();
    activePixelCount = activeCount;
}

void OptixAccumulationBuffer::pImpl::clearChannels() {
    launchLinearKernel(getPixelCount(), ClearFilmChannels{.film = film}, session.getStream());
    classAColor.zero();
    classBColor.zero();
}

void OptixAccumulationBuffer::pImpl::scaleChannels(OptixBatchParams const &batch) {
    auto const getWeight = [](std::uint64_t accumSamples, std::uint64_t totalSamples) {
        return static_cast<float>(accumSamples) / static_cast<float>(totalSamples);
    };
    launchLinearKernel(
        batch.activePixelCount,
        ScaleFilmChannels{
            .film = batch.film,
            .classAColor = batch.classAColor,
            .activePixels = batch.activePixels,
            .accumWeight = getWeight(batch.accumSamples, batch.getTotalSamples()),
            .accumGuideWeight = getWeight(
                film.getGuideSampleCount(batch.accumSamples),
                film.getGuideSampleCount(batch.getTotalSamples())
            ),
        },
        session.getStream()
    );
}

void OptixAccumulationBuffer::pImpl::resolve(OptixBatchParams const &batch) {
    launchLinearKernel(
        batch.activePixelCount,
        Resolve{
            .color = film.channels.get<ColorChannel>().data,
            .classAColor = classAColor.data(),
            .classBColor = classBColor.data(),
            .activePixels = batch.activePixels,
        },
        session.getStream()
    );
}

FilmSpec OptixAccumulationBuffer::pImpl::getSpec() const noexcept {
    auto held = FilmChannels::None;
    film.channels.forEach([&](auto const &view) {
        using Channel = typename std::remove_reference_t<decltype(view)>::ChannelType;
        if (view.data)
            held = held | Channel::flag;
    });
    return {.resolution = {film.width, film.height}, .channels = held};
}

OptixAccumulationBuffer::OptixAccumulationBuffer(
    OptixDeviceSession const &session, FilmSpec const &spec, std::uint64_t targetSamples,
    AdaptiveSamplingSpec adaptiveSampling
)
    : pImpl_(std::make_unique<pImpl>(session, spec, targetSamples, adaptiveSampling)) {}

OptixAccumulationBuffer::~OptixAccumulationBuffer() = default;

void OptixAccumulationBuffer::clear() noexcept { pImpl_->clear(); }

std::uint64_t OptixAccumulationBuffer::getSampleCount() const noexcept { return pImpl_->samples; }

std::uint64_t OptixAccumulationBuffer::getTargetSampleCount() const noexcept {
    return pImpl_->targetSamples;
}

AdaptiveSamplingSpec OptixAccumulationBuffer::getAdaptiveSamplingSpec() const noexcept {
    return pImpl_->adaptiveSampling;
}

std::uint64_t OptixAccumulationBuffer::getActivePixelCount() const noexcept {
    return pImpl_->activePixelCount;
}

FilmSpec OptixAccumulationBuffer::getSpec() const noexcept { return pImpl_->getSpec(); }

Film::Impl OptixAccumulationBuffer::getImpl() noexcept { return pImpl_->film; }

void OptixAccumulationBuffer::download(Film &film) {
    auto &impl = *pImpl_;
    if (film.getSpec() != impl.getSpec())
        throw std::invalid_argument(
            "OptixAccumulationBuffer: film differs in resolution or channels from the buffer"
        );
    if (impl.samples == 0)
        return;

    CudaContextGuard const guard(impl.session.getPrimaryContext());
    auto const destination = film.getImpl();
    impl.storage.forEach([&](auto &channel) {
        using Channel = typename std::remove_reference_t<decltype(channel)>::ChannelType;
        auto *output = destination.channels.template get<Channel>().data;
        channel.buffer.copyToHost({output, channel.buffer.size()}, impl.session.getStream());
    });
}
} // namespace flux
