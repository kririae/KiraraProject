#pragma once

#include <cstdint>
#include <optional>

#include "flux/Embree/EmbreeAccumulationBuffer.h"
#include "flux/Embree/EmbreeActivePixels.h"
#include "flux/Scene/AdaptiveSampling.h"
#include "flux/Scene/Film.h"
#include "kira/SmallVector.h"

namespace flux {
struct EmbreeAccumulationBuffer::pImpl final {
public:
    pImpl(FilmSpec const &spec, std::uint64_t targetSamples, AdaptiveSamplingSpec adaptiveSampling);

public:
    // Channels.

    /// \brief Returns the spec that \c film views.
    [[nodiscard]] FilmSpec getSpec() const noexcept;

    [[nodiscard]] std::uint64_t getPixelCount() const noexcept {
        return static_cast<std::uint64_t>(film.width) * static_cast<std::uint64_t>(film.height);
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

public:
    // Samples. A pixel value is the mean of the samples that the buffer counts.

    /// \brief The counts of one batch.
    struct Batch {
        std::uint64_t activePixelCount;
        std::uint64_t accumSamples;
        std::uint64_t totalSamples;
    };

    /// \brief Prepares the channels for \p samplesPerPixel more samples per active pixel.
    ///
    /// The buffer counts no samples until \c endBatch returns.
    [[nodiscard]] Batch beginBatch(std::uint32_t samplesPerPixel);

    /// \brief Counts the samples of \p batch.
    ///
    /// \pre Every path of \p batch has written its sample.
    void endBatch(Batch const &batch);

    void clear() noexcept {
        samples = 0;
        activePixelCount = getPixelCount();
    }

    void clearChannels();

    /// Number of samples completed by the accumulation.
    std::uint64_t samples{};

    /// Planned samples per pixel for this accumulation, or 0 if unknown.
    std::uint64_t targetSamples{};

    /// Number of pixels still receiving samples.
    std::uint64_t activePixelCount{};

public:
    // Adaptive sampling. It runs if and only if activePixels holds a value.

    AdaptiveSamplingSpec adaptiveSampling{};

    /// The two halves of the color channel, or empty when adaptive sampling does not run.
    kira::SmallVector<Spectrum, 0> classAColor;
    kira::SmallVector<Spectrum, 0> classBColor;

    std::optional<EmbreeActivePixels> activePixels;
};
} // namespace flux
