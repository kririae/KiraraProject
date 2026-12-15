#pragma once

#include <cstdint>
#include <optional>

#include "flux/Optix/DeviceBuffer.h"
#include "flux/Optix/OptixAccumulationBuffer.h"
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
    pImpl(
        OptixDeviceSession const &session, FilmSpec const &spec, std::uint64_t targetSamples,
        AdaptiveSamplingSpec adaptiveSampling
    );
    ~pImpl();

    /// \brief Returns the spec that \c film views.
    [[nodiscard]] FilmSpec getSpec() const noexcept;

    [[nodiscard]] std::uint64_t getPixelCount() const noexcept {
        return static_cast<std::uint64_t>(film.width) * static_cast<std::uint64_t>(film.height);
    }

    [[nodiscard]] bool usesAdaptiveSampling() const noexcept {
        return adaptiveSampling.isEnabled() && film.hasChannel<ColorChannel>();
    }

    /// \brief Clears or rescales active pixels and returns the film for this batch.
    ///
    /// With adaptive sampling, the returned film targets Class B. Class A has its own buffer.
    /// The sample count stays zero until the handler commits the completed batch.
    /// \pre The primary context is current and \p totalSamples includes this batch.
    /// \pre \p indices points to the active pixel indices, or is null when all pixels are active.
    [[nodiscard]] Film::Impl prepareFilm(std::uint64_t totalSamples, std::uint32_t const *indices);

    void reset() noexcept {
        samples = 0;
        activePixelCount = getPixelCount();
    }

    /// Outlives the buffer. Its stream orders the storage.
    OptixDeviceSession const &session;

    /// Holds the primary context of \c session current while the members after it are built or
    /// destroyed. Their CUDA calls then use that context.
    ///
    /// It is empty unless a \c pImpl constructor or destructor is running.
    std::optional<CudaContextGuard> cudaContextGuard;

    /// One allocation for each channel that the buffer holds.
    /// The other channels have no allocation.
    FilmChannelListOf<AccumulatedChannel> storage;

    /// Per-pixel Class A color sum divided by the pixel's sample count.
    ///
    /// Empty unless \c usesAdaptiveSampling holds.
    DeviceBuffer<Spectrum> classAColor;

    /// Per-pixel Class B color sum divided by the pixel's sample count.
    ///
    /// Empty unless \c usesAdaptiveSampling holds.
    DeviceBuffer<Spectrum> classBColor;

    /// Per-pixel active flags (1 = active, 0 = retired).
    ///
    /// Empty unless \c usesAdaptiveSampling holds.
    DeviceBuffer<std::uint8_t> activeMask;

    /// Scratch buffer for per-pixel unconverged votes before dilation.
    ///
    /// Empty unless \c usesAdaptiveSampling holds.
    DeviceBuffer<std::uint8_t> votes;

    /// Compacted linear indices of active pixels, populated when \c activePixelCount is less than
    /// the pixel count.
    ///
    /// Empty unless \c usesAdaptiveSampling holds.
    DeviceBuffer<std::uint32_t> activePixels;

    /// Single-element device counter for active-pixel compaction.
    ///
    /// Empty unless \c usesAdaptiveSampling holds.
    DeviceBuffer<std::uint32_t> activeCounter;

    /// Device view of \c storage.
    /// A channel is held exactly when its pointer is not null.
    Film::Impl film;

    /// Number of samples completed by the accumulation.
    std::uint64_t samples{};

    /// Planned samples per pixel for this accumulation, or 0 if unknown.
    std::uint64_t targetSamples{};

    AdaptiveSamplingSpec adaptiveSampling{};

    /// Number of pixels still receiving samples.
    std::uint64_t activePixelCount{0};
};
} // namespace flux
