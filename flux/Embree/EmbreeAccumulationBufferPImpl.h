#pragma once

#include <cstdint>

#include "flux/Embree/EmbreeAccumulationBuffer.h"
#include "flux/Scene/AdaptiveSampling.h"
#include "flux/Scene/Film.h"
#include "kira/SmallVector.h"

namespace flux {
struct EmbreeAccumulationBuffer::pImpl final {
    pImpl(FilmSpec const &spec, std::uint64_t targetSamples, AdaptiveSamplingSpec adaptiveSampling);

    /// \brief Returns the spec that \c film views.
    [[nodiscard]] FilmSpec getSpec() const noexcept;

    [[nodiscard]] std::uint64_t getPixelCount() const noexcept {
        return static_cast<std::uint64_t>(film.width) * static_cast<std::uint64_t>(film.height);
    }

    [[nodiscard]] bool usesAdaptiveSampling() const noexcept {
        return adaptiveSampling.isEnabled() && film.hasChannel<ColorChannel>();
    }

    void reset() noexcept {
        samples = 0;
        activePixelCount = getPixelCount();
    }

    template <typename Channel> struct ChannelStorage {
        using ChannelType = Channel;
        kira::SmallVector<typename Channel::Value, 0> values;
    };

    /// One allocation for each channel that the buffer holds.
    /// The other channels have no allocation.
    FilmChannelListOf<ChannelStorage> storage;

    /// Host view of \c storage.
    /// A channel is held exactly when its pointer is not null.
    Film::Impl film;

    /// Number of samples completed by the accumulation.
    std::uint64_t samples{};

    /// Planned samples per pixel for this accumulation, or 0 if unknown.
    std::uint64_t targetSamples{};

    AdaptiveSamplingSpec adaptiveSampling{};

    /// Number of pixels still receiving samples.
    std::uint64_t activePixelCount{0};

    /// Per-pixel Class A color sum divided by the pixel's sample count.
    ///
    /// Empty unless \c usesAdaptiveSampling holds.
    kira::SmallVector<Spectrum, 0> classAColor;

    /// Per-pixel Class B color sum divided by the pixel's sample count.
    ///
    /// Empty unless \c usesAdaptiveSampling holds.
    kira::SmallVector<Spectrum, 0> classBColor;

    /// Per-pixel active flags (1 = active, 0 = retired).
    ///
    /// Empty unless \c usesAdaptiveSampling holds.
    kira::SmallVector<std::uint8_t, 0> activeMask;

    /// Scratch buffer for per-pixel unconverged votes before dilation.
    ///
    /// Empty unless \c usesAdaptiveSampling holds.
    kira::SmallVector<std::uint8_t, 0> votes;
};
} // namespace flux
