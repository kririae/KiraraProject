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
} // namespace

OptixAccumulationBuffer::pImpl::pImpl(
    OptixDeviceSession const &deviceSession, FilmSpec const &spec, std::uint64_t target,
    AdaptiveSamplingSpec adaptiveSpec
)
    : session(deviceSession), cudaContextGuard(std::in_place, deviceSession.getPrimaryContext()),
      storage(std::in_place, deviceSession.getStream(), deviceSession.getMemoryPool()),
      classAColor{deviceSession.getStream(), deviceSession.getMemoryPool()},
      classBColor{deviceSession.getStream(), deviceSession.getMemoryPool()},
      activeMask{deviceSession.getStream(), deviceSession.getMemoryPool()},
      votes{deviceSession.getStream(), deviceSession.getMemoryPool()},
      activePixels{deviceSession.getStream(), deviceSession.getMemoryPool()},
      activeCounter{deviceSession.getStream(), deviceSession.getMemoryPool()},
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

    if (usesAdaptiveSampling()) {
        classAColor.resize(pixelCount);
        classBColor.resize(pixelCount);
        activeMask.resize(pixelCount);
        votes.resize(pixelCount);
        activePixels.resize(pixelCount);
        activeCounter.resize(1);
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

Film::Impl OptixAccumulationBuffer::pImpl::prepareFilm(
    std::uint64_t totalSamples, std::uint32_t const *indices
) {
    auto const accumSamples = samples;
    auto const activeCount = activePixelCount;
    reset();

    auto const stream = session.getStream();
    auto const adaptive = usesAdaptiveSampling();
    auto target = film;
    if (adaptive)
        target.channels.get<ColorChannel>().data = classBColor.data();

    if (getSpec().channels == FilmChannels::None)
        return target;

    if (accumSamples == 0) {
        launchLinearKernel(getPixelCount(), ClearFilmChannels{.film = film}, stream);
        if (adaptive) {
            classAColor.zero();
            classBColor.zero();
            cudaCheck(cudaMemsetAsync(activeMask.data(), 1, activeMask.size(), stream));
        }
    } else {
        launchLinearKernel(
            activeCount,
            ScaleFilmChannels{
                .film = target,
                .classAColor = adaptive ? classAColor.data() : nullptr,
                .activePixels = indices,
                .accumWeight = static_cast<float>(accumSamples) / static_cast<float>(totalSamples),
                .accumGuideWeight = static_cast<float>(film.getGuideSampleCount(accumSamples)) /
                                    static_cast<float>(film.getGuideSampleCount(totalSamples)),
            },
            stream
        );
    }
    return target;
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

void OptixAccumulationBuffer::clear() noexcept { pImpl_->reset(); }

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
