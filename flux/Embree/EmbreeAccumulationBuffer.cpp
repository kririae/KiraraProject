#include "flux/Embree/EmbreeAccumulationBuffer.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "flux/Embree/EmbreeAccumulationBufferPImpl.h"

namespace flux {
EmbreeAccumulationBuffer::pImpl::pImpl(
    FilmSpec const &spec, std::uint64_t target, AdaptiveSamplingSpec adaptiveSpec
)
    : targetSamples{target}, adaptiveSampling{adaptiveSpec} {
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
        channel.values.assign(pixelCount, Channel::getClearValue());
        film.channels.template get<Channel>().data = channel.values.data();
    });

    if (adaptiveSampling.isEnabled() && film.hasChannel<ColorChannel>()) {
        classAColor.assign(pixelCount, Spectrum{});
        classBColor.assign(pixelCount, Spectrum{});
        activePixels.emplace(spec.resolution);
    }
}

EmbreeAccumulationBuffer::pImpl::Batch
EmbreeAccumulationBuffer::pImpl::beginBatch(std::uint32_t samplesPerPixel) {
    auto const batch = Batch{
        .activePixelCount = activePixelCount,
        .accumSamples = samples,
        .totalSamples = samples + samplesPerPixel,
    };

    clear();
    if (batch.accumSamples != 0)
        return batch;

    clearChannels();
    if (activePixels)
        activePixels->activateAll();
    return batch;
}

void EmbreeAccumulationBuffer::pImpl::endBatch(Batch const &batch) {
    auto activeCount = batch.activePixelCount;
    if (activePixels && shouldEvaluateAdaptiveSampling(adaptiveSampling, batch.totalSamples))
        activeCount = activePixels->retireConverged(
            classAColor.data(), classBColor.data(), adaptiveSampling.noiseThreshold
        );

    samples = batch.totalSamples;
    activePixelCount = activeCount;
}

void EmbreeAccumulationBuffer::pImpl::clearChannels() {
    storage.forEach([](auto &channel) {
        using Channel = typename std::remove_reference_t<decltype(channel)>::ChannelType;
        std::ranges::fill(channel.values, Channel::getClearValue());
    });
    std::ranges::fill(classAColor, Spectrum{});
    std::ranges::fill(classBColor, Spectrum{});
}

FilmSpec EmbreeAccumulationBuffer::pImpl::getSpec() const noexcept {
    auto held = FilmChannels::None;
    film.channels.forEach([&](auto const &view) {
        using Channel = typename std::remove_reference_t<decltype(view)>::ChannelType;
        if (view.data)
            held = held | Channel::flag;
    });
    return {.resolution = {film.width, film.height}, .channels = held};
}

EmbreeAccumulationBuffer::EmbreeAccumulationBuffer(
    FilmSpec const &spec, std::uint64_t targetSamples, AdaptiveSamplingSpec adaptiveSampling
)
    : pImpl_(std::make_unique<pImpl>(spec, targetSamples, adaptiveSampling)) {}

EmbreeAccumulationBuffer::~EmbreeAccumulationBuffer() = default;

void EmbreeAccumulationBuffer::clear() noexcept { pImpl_->clear(); }

std::uint64_t EmbreeAccumulationBuffer::getSampleCount() const noexcept { return pImpl_->samples; }

std::uint64_t EmbreeAccumulationBuffer::getTargetSampleCount() const noexcept {
    return pImpl_->targetSamples;
}

AdaptiveSamplingSpec EmbreeAccumulationBuffer::getAdaptiveSamplingSpec() const noexcept {
    return pImpl_->adaptiveSampling;
}

std::uint64_t EmbreeAccumulationBuffer::getActivePixelCount() const noexcept {
    return pImpl_->activePixelCount;
}

FilmSpec EmbreeAccumulationBuffer::getSpec() const noexcept { return pImpl_->getSpec(); }

void EmbreeAccumulationBuffer::download(Film &film) {
    auto &impl = *pImpl_;
    if (film.getSpec() != impl.getSpec())
        throw std::invalid_argument(
            "EmbreeAccumulationBuffer: film differs in resolution or channels from the buffer"
        );
    if (impl.samples == 0)
        return;

    auto const destination = film.getImpl();
    impl.storage.forEach([&](auto const &channel) {
        using Channel = typename std::remove_reference_t<decltype(channel)>::ChannelType;
        std::ranges::copy(channel.values, destination.channels.template get<Channel>().data);
    });
}
} // namespace flux
