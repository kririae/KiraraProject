#pragma once

#include <cstdint>
#include <memory>

#include "flux/Core/Math.h"
#include "flux/Core/Object.h"
#include "flux/Scene/AdaptiveSampling.h"
#include "flux/Scene/Film.h"

namespace flux {
class EmbreeHandler;

/// \brief Holds the samples that an \c EmbreeHandler renders.
///
/// The samples live in host memory.
///
/// For every pixel, each channel holds the mean of the samples accumulated for that pixel.
///
/// \remark A buffer is not thread-safe.
class EmbreeAccumulationBuffer final : private Noncopyable {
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
    /// \pre Both dimensions of the resolution of \p spec are nonzero.
    /// \pre The channels of \p spec have no unknown bit.
    /// \pre \p adaptiveSampling is valid.
    explicit EmbreeAccumulationBuffer(
        FilmSpec const &spec, std::uint64_t targetSamples = 0,
        AdaptiveSamplingSpec adaptiveSampling = {}
    );

    ~EmbreeAccumulationBuffer();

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

    /// \brief Copies the mean of the samples into \p film.
    ///
    /// \pre \p film has the resolution and the channels of the buffer.
    void download(Film &film);

private:
    friend class EmbreeHandler;

    struct pImpl;
    std::unique_ptr<pImpl> pImpl_;
};
} // namespace flux
