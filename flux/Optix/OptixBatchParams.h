#pragma once

#include <cstdint>
#include <type_traits>

#include "flux/Scene/Film.h"
#include "kira/Compiler.h"

namespace flux {
/// \brief The parameters of a batch, which is the samples that one render adds to an accumulation.
struct OptixBatchParams {
    /// With adaptive sampling, its color is Class B.
    Film::Impl film;

    /// Null without adaptive sampling.
    Spectrum *classAColor{};

    /// Linear pixel indices, or null when all pixels are active.
    std::uint32_t const *activePixels{};

    std::uint32_t activePixelCount;

    /// New samples of each active pixel.
    std::uint32_t samplesPerPixel;

    /// Samples accumulated before this batch.
    std::uint64_t accumSamples;

    /// Planned samples per pixel for the accumulation, or 0 if unknown.
    std::uint64_t targetSamples;

public:
    /// \pre The count fits in 32 bits.
    [[nodiscard]] KIRA_HOST_DEVICE std::uint32_t getPathCount() const noexcept {
        return activePixelCount * samplesPerPixel;
    }

    /// \brief Returns the samples accumulated once this batch ends.
    [[nodiscard]] KIRA_HOST_DEVICE std::uint64_t getTotalSamples() const noexcept {
        return accumSamples + samplesPerPixel;
    }

    /// \brief Returns the contribution weight for one sample in this batch.
    ///
    /// \pre getTotalSamples() is nonzero.
    [[nodiscard]] KIRA_HOST_DEVICE float getSampleWeight() const noexcept {
        return 1.0F / static_cast<float>(getTotalSamples());
    }
};

static_assert(std::is_standard_layout_v<OptixBatchParams>);
static_assert(std::is_trivially_copyable_v<OptixBatchParams>);
} // namespace flux
