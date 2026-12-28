#pragma once

#include <cstdint>
#include <optional>
#include <utility>

#include "flux/Optix/DeviceBuffer.h"
#include "flux/Optix/OptixAccumulationBuffer.h"
#include "flux/Optix/OptixActivePixels.h"
#include "flux/Optix/OptixDeviceSession.h"
#include "flux/Optix/OptixUtils.h"
#include "flux/Scene/AdaptiveSampling.h"
#include "flux/Scene/Film.h"

namespace flux {
template <typename Channel> struct AccumulatedChannel {
    using ChannelType = Channel;
    AccumulatedChannel(cudaStream_t stream, cudaMemPool_t pool) noexcept : buffer(stream, pool) {}

    DeviceBuffer<typename Channel::Value> buffer;
};

struct OptixAccumulationBuffer::pImpl final {
public:
    pImpl(
        OptixDeviceSession const &session, FilmSpec const &spec, std::uint64_t targetSamples,
        AdaptiveSamplingSpec adaptiveSampling
    );
    ~pImpl();

    /// Outlives the buffer. Its stream orders the storage.
    OptixDeviceSession const &session;

    /// Holds the primary context of \c session current while the members after it are built or
    /// destroyed. Their CUDA calls then use that context.
    ///
    /// It is empty unless a \c pImpl constructor or destructor is running.
    std::optional<CudaContextGuard> cudaContextGuard;

public:
    // Channels.

    /// \brief Returns the spec that \c film views.
    [[nodiscard]] FilmSpec getSpec() const noexcept;

    [[nodiscard]] std::uint64_t getPixelCount() const noexcept {
        return static_cast<std::uint64_t>(film.width) * static_cast<std::uint64_t>(film.height);
    }

    /// One allocation for each channel that the buffer holds.
    /// The other channels have no allocation.
    FilmChannelListOf<AccumulatedChannel> storage{
        std::in_place, session.getStream(), session.getMemoryPool()
    };

    /// Device view of \c storage.
    /// A channel is held exactly when its pointer is not null.
    Film::Impl film;

public:
    // Samples. A pixel value is the mean of the samples that the buffer counts.

    /// \brief What the launches of one batch read and write.
    struct Batch {
        /// With adaptive sampling, its color is Class B.
        Film::Impl film;

        /// Null without adaptive sampling.
        Spectrum *classAColor{};

        /// Null when all pixels are active.
        std::uint32_t const *activePixels{};

        std::uint64_t activePixelCount;
        std::uint64_t accumSamples;
        std::uint64_t totalSamples;
    };

    /// \brief Prepares the channels for \p batchSize more samples per active pixel.
    ///
    /// The buffer counts no samples until \c endBatch returns.
    ///
    /// \pre The primary context is current.
    [[nodiscard]] Batch beginBatch(std::uint32_t batchSize);

    /// \brief Waits for the launches of \p batch, and counts its samples.
    ///
    /// \pre The primary context is current.
    void endBatch(Batch const &batch);

    void clear() noexcept {
        samples = 0;
        activePixelCount = getPixelCount();
    }

    void clearChannels();

    /// \brief Rescales the means of the active pixels to the sample count after \p batch.
    void scaleChannels(Batch const &batch);

    /// \brief Writes the sum of Class A and Class B to the color of the active pixels.
    void resolve(Batch const &batch);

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
    DeviceBuffer<Spectrum> classAColor{session.getStream(), session.getMemoryPool()};
    DeviceBuffer<Spectrum> classBColor{session.getStream(), session.getMemoryPool()};

    std::optional<OptixActivePixels> activePixels;
};
} // namespace flux
