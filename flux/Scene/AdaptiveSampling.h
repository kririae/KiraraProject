#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "flux/Core/Math.h"
#include "kira/Compiler.h"

namespace flux {
/// \brief Parameters for adaptive sampling.
///
/// A valid spec has a nonnegative \c noiseThreshold and a \c minSamples of at least
/// \c minSupportedSamples.
struct AdaptiveSamplingSpec {
    static constexpr std::uint32_t minSupportedSamples{4U};
    static constexpr std::uint32_t defaultEvaluationStep{16U};

    /// Relative error threshold for pixel convergence.
    ///
    /// Zero disables adaptive sampling.
    float noiseThreshold{0.0F};

    /// Minimum samples per pixel before convergence is evaluated.
    std::uint32_t minSamples{16U};

    [[nodiscard]] constexpr bool isEnabled() const noexcept { return noiseThreshold > 0.0F; }

    [[nodiscard]] KIRA_HOST_DEVICE constexpr bool isValid() const noexcept {
        return !(noiseThreshold < 0.0F) && minSamples >= minSupportedSamples;
    }

    bool operator==(AdaptiveSamplingSpec const &) const = default;
};

namespace detail {
[[nodiscard]] KIRA_HOST_DEVICE constexpr std::uint64_t
firstAdaptiveEvaluationSample(AdaptiveSamplingSpec const &spec) noexcept {
    return (std::max<std::uint64_t>(spec.minSamples, AdaptiveSamplingSpec::minSupportedSamples) +
            3ULL) &
           ~std::uint64_t{3ULL};
}

/// \brief Checks that \p spec satisfies the invariants of \c AdaptiveSamplingSpec.
///
/// \throw std::invalid_argument If \p spec is invalid.
inline void checkAdaptiveSamplingSpec(AdaptiveSamplingSpec const &spec) {
    if (spec.noiseThreshold < 0.0F)
        throw std::invalid_argument(
            "checkAdaptiveSamplingSpec: noise threshold must be nonnegative"
        );
    if (spec.minSamples < AdaptiveSamplingSpec::minSupportedSamples)
        throw std::invalid_argument(
            "checkAdaptiveSamplingSpec: minimum samples must be at least 4"
        );
}
} // namespace detail

/// \brief Returns whether \p sampleIndex belongs to the Class A half of the sample split.
///
/// Every aligned block of 4 indices contains 2 Class A samples.
///
/// Matches Cycles \c sample_is_class_A, from Christensen, Kensler, and Kilpatrick, "Progressive
/// Multi-Jittered Sample Sequences", Computer Graphics Forum (EGSR 2018).
[[nodiscard]] KIRA_HOST_DEVICE inline bool
isAdaptiveClassASample(std::uint64_t sampleIndex) noexcept {
    std::uint64_t const masked{sampleIndex & 0xaaaaaaaaaaaaaaaaULL};
#if defined(__CUDA_ARCH__)
    return (__popcll(masked) & 1) != 0;
#else
    return (std::popcount(masked) & 1) != 0;
#endif
}

/// \brief Returns whether adaptive convergence is evaluated after \p sampleCount samples.
///
/// Evaluates at the smallest multiple of 4 at least \c spec.minSamples, then at multiples of
/// \p evaluationStep.
///
/// \pre \p evaluationStep is nonzero and a multiple of 4.
[[nodiscard]] KIRA_HOST_DEVICE constexpr bool shouldEvaluateAdaptiveSampling(
    AdaptiveSamplingSpec const &spec, std::uint64_t sampleCount,
    std::uint32_t evaluationStep = AdaptiveSamplingSpec::defaultEvaluationStep
) noexcept {
    if (!spec.isEnabled())
        return false;

    std::uint64_t const firstEval{detail::firstAdaptiveEvaluationSample(spec)};
    if (sampleCount < firstEval)
        return false;
    return sampleCount == firstEval || (sampleCount % evaluationStep) == 0ULL;
}

/// \brief Returns the next batch size aligned to adaptive evaluation points.
///
/// When adaptive sampling is disabled, returns the smaller of \p remainingSamples and
/// \p maxBatchSize. Otherwise stops at the next sample count where
/// \c shouldEvaluateAdaptiveSampling holds, capped by \p remainingSamples and \p maxBatchSize.
///
/// \pre \p remainingSamples, \p maxBatchSize, and \p evaluationStep are nonzero.
/// \pre \p evaluationStep is a multiple of 4.
[[nodiscard]] constexpr std::uint32_t nextAdaptiveBatchSize(
    AdaptiveSamplingSpec const &spec, std::uint64_t accumSamples, std::uint64_t remainingSamples,
    std::uint32_t maxBatchSize,
    std::uint32_t evaluationStep = AdaptiveSamplingSpec::defaultEvaluationStep
) noexcept {
    auto limit = std::min<std::uint64_t>(remainingSamples, maxBatchSize);
    if (!spec.isEnabled())
        return static_cast<std::uint32_t>(limit);

    std::uint64_t const firstEval{detail::firstAdaptiveEvaluationSample(spec)};
    std::uint64_t const nextEval{
        accumSamples < firstEval ? firstEval
                                 : ((accumSamples / evaluationStep) + 1ULL) * evaluationStep
    };
    limit = std::min<std::uint64_t>(limit, nextEval - accumSamples);
    return static_cast<std::uint32_t>(limit);
}

/// \brief Returns whether a pixel has converged under the split-buffer error criterion.
///
/// \p classAColor and \p classBColor hold the Class A and Class B sample sums over an equal number
/// of samples, each divided by the pixel's total sample count. Their sum is the full mean, and
/// \p classBColor minus \p classAColor equals the full mean minus the Class A mean.
///
/// Matches the stopping criterion of Dammertz, Hanika, Keller, and Lensch, "A Hierarchical
/// Automatic Stopping Condition for Monte Carlo Global Illumination", WSCG 2010, as implemented
/// in Cycles, with an unscaled \p noiseThreshold.
///
/// \pre \p noiseThreshold is positive.
[[nodiscard]] KIRA_HOST_DEVICE inline bool isPixelConverged(
    Spectrum const &classAColor, Spectrum const &classBColor, float noiseThreshold
) noexcept {
    float const errorDifference{
        std::abs(classBColor.x() - classAColor.x()) + std::abs(classBColor.y() - classAColor.y()) +
        std::abs(classBColor.z() - classAColor.z())
    };
    float const intensity{
        (classAColor.x() + classBColor.x()) + (classAColor.y() + classBColor.y()) +
        (classAColor.z() + classBColor.z())
    };
    float const errorScale{intensity < 1.0F ? std::sqrt(intensity) : intensity};
    float const thresholdBound{noiseThreshold * (1e-4F + errorScale)};
    return errorDifference < thresholdBound;
}
} // namespace flux
