#pragma once

#include <cstdint>
#include <memory>

#include "flux/Core/Math.h"
#include "flux/Core/Object.h"
#include "flux/Scene/AdaptiveSampling.h"
#include "flux/Scene/Film.h"

namespace flux {
class OptixDeviceSession;
class OptixHandler;

/// \brief Holds the samples that an \c OptixHandler renders.
///
/// The samples live in device memory.
///
/// Public operations do not need a current CUDA context.
/// They leave the current CUDA context of the calling thread unchanged.
///
/// \warning Destroy the buffer before its session.
/// \remark A buffer is not thread-safe.
class OptixAccumulationBuffer final : private Noncopyable {
public:
    /// \brief Creates a buffer from \p spec.
    ///
    /// The buffer starts with no samples and all pixels active.
    ///
    /// - \p targetSamples records the planned samples per pixel for the accumulation, or 0 if
    ///   unknown.
    /// - \p adaptiveSampling configures adaptive sampling, which runs only when \p spec includes
    ///   \c FilmChannels::Color.
    ///
    /// \pre \p session outlives the buffer.
    /// \pre Both dimensions of the resolution of \p spec are nonzero.
    /// \pre The channels of \p spec have no unknown bit.
    /// \pre \p adaptiveSampling is valid.
    /// \throw kira::Anyhow If CUDA fails.
    OptixAccumulationBuffer(
        OptixDeviceSession const &session, FilmSpec const &spec, std::uint64_t targetSamples = 0,
        AdaptiveSamplingSpec adaptiveSampling = {}
    );

    ~OptixAccumulationBuffer();

    /// \brief Removes all samples and marks all pixels active.
    ///
    /// The next render starts a new accumulation.
    void clear() noexcept;

    /// \brief Returns the number of samples completed by the accumulation.
    ///
    /// Each pixel received at most this many samples, and every active pixel received this many.
    [[nodiscard]] std::uint64_t getSampleCount() const noexcept;

    /// \brief Returns the planned target samples per pixel, or 0 if unknown.
    [[nodiscard]] std::uint64_t getTargetSampleCount() const noexcept;

    [[nodiscard]] AdaptiveSamplingSpec getAdaptiveSamplingSpec() const noexcept;

    /// \brief Returns the number of pixels still receiving samples.
    [[nodiscard]] std::uint64_t getActivePixelCount() const noexcept;

    /// \brief Returns the spec that the buffer was built from.
    [[nodiscard]] FilmSpec getSpec() const noexcept;

    /// \brief Returns the device view of the channels of the buffer.
    ///
    /// The view stays valid until the buffer is destroyed.
    [[nodiscard]] Film::Impl getImpl() noexcept;

    /// \brief Copies the channels of the buffer into \p film.
    ///
    /// Waits until the copy is done.
    ///
    /// \warning If the copy fails, the values in \p film are unspecified.
    ///
    /// \pre \p film has the resolution and the channels of the buffer.
    /// \throw kira::Anyhow If CUDA fails.
    void download(Film &film);

private:
    friend class OptixHandler;

    struct pImpl;
    std::unique_ptr<pImpl> pImpl_;
};
} // namespace flux
