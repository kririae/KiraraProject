#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "flux/Integrator/PathIntegrator.h"
#include "flux/Optix/OptixCallableLaunchParams.h"
#include "flux/Optix/OptixContext.h"
#include "flux/Optix/OptixPathTable.h"
#include "flux/Sampling/Sampler.h"
#include "flux/Scene/Camera.h"
#include "flux/Scene/Film.h"

namespace flux {
/// \brief The pixel and the sequence index of one path.
struct OptixLaunchSample {
    /// Pixel receiving this sample.
    Vec2u pixel;

    /// Linear pixel index in row-major order.
    std::uint32_t pixelIndex;

    /// Absolute index in the pixel's sample sequence.
    std::uint64_t sampleIndex;

    /// Zero-based index of this sample within the current accumulation.
    std::uint64_t accumSampleIndex;
};

/// \brief Parameters shared by an OptiX render launch.
struct OptixLaunchParams {
    /// The part that callable modules read too.
    OptixCallableLaunchParams callable;

    /// OptiX scene for this launch.
    OptixContext::Impl scene;

    Camera::Impl camera;
    Sampler::Impl sampler;

    /// A depth limit of zero keeps primary depth and IDs without evaluating radiance.
    PathIntegrator::Impl integrator;

    BSDF::Dispatcher bsdfDispatcher;
    EDF::Dispatcher edfDispatcher;

    /// Samples accumulated before this batch.
    std::uint64_t accumSamples;

    /// Number of sequence elements skipped before sample zero.
    std::uint64_t sampleOffset;

    /// Planned samples per pixel for the accumulation, or 0 if unknown.
    std::uint64_t targetSamples;

    /// Per-pixel Class A color buffer, or null when adaptive sampling does not run.
    ///
    /// When non-null, Class A paths accumulate here and Class B paths accumulate into \c film.
    Spectrum *classAColor;

    /// Compacted linear indices of active pixels, or null when all pixels are active.
    std::uint32_t const *activePixels;

    Film::Impl film;

    std::uint32_t activePixelCount;

    /// Equals \c activePixelCount times \c batchSize.
    std::uint32_t activePathCount;

    /// Number of samples assigned to each active pixel in this batch.
    std::uint32_t batchSize;

    /// Whether radiance traversal uses shader execution reordering.
    bool shaderReorder;

    /// Only these BSDFs can suspend a path before shading.
    static constexpr BSDFTypeMask suspendableBSDFTypes{bsdfTypeBit(BSDFType::Shader)};

    /// Whether paths may suspend at hits with suspendable BSDFs.
    bool canSuspend;

    /// Whether the scene has an active environment map.
    bool hasEnvMap;

    /// Cleared output for incoming paths and hits awaiting shading.
    /// Reserve a slot per launch lane.
    /// To drain all work in a launch, reserve a slot for each input path.
    /// An empty view keeps the entire path on the lane.
    OptixPathTable::Impl suspendedPaths{};

    /// Optional shader BSDF slot per appended hit, with the same capacity as \c suspendedPaths.
    std::uint32_t *outputKeys{};

    /// Unshaded surface hits from a completed launch of this batch with the same sampler.
    /// Any suspension output must be a separate table.
    OptixPathTable::Impl pathsToResume{};

    /// Maps each successful input ticket to a slot in \c pathsToResume. Null uses append order.
    std::uint32_t const *inputOrder{};

    /// Zeroed claim counter for \c pathsToResume, or null for no input.
    /// Failed claims can advance the counter beyond the 32-bit slot range.
    unsigned long long *nextInputSlot{};

    /// Ticket of the next camera path that no lane has claimed. Failed claims advance it past the
    /// number of paths.
    unsigned long long *nextCameraPath{};

public:
    /// \brief Maps the ticket that a lane draws to the index of the camera path that it traces.
    ///
    /// The path index alone decides the pixel and the sample of a path, so this mapping decides
    /// only the order in which lanes take the paths of a batch. Each path of an active pixel has
    /// exactly one ticket.
    ///
    /// Consecutive tickets hold samples of the same pixel. The tickets form rounds, and a round
    /// holds up to \c maxGroupSize samples of every active pixel. A batch of 40 samples for two
    /// active pixels has two rounds:
    ///
    /// \verbatim
    /// ticket    0..31    32..63 |  64..71    72..79
    /// pixel         0         1 |       0         1
    /// sample    0..31     0..31 |  32..39    32..39
    /// \endverbatim
    ///
    /// A launch that can suspend paths, or that has few samples per pixel, takes the paths in the
    /// order of their indices, which is one sample of every active pixel after another.
    ///
    /// \pre \p ticket is smaller than the number of paths.
    [[nodiscard]] KIRA_DEVICE KIRA_FORCEINLINE std::uint32_t
    getCameraPathIndex(std::uint32_t ticket) const noexcept {
        // At most this many consecutive tickets share a pixel, whatever the batch size.
        std::uint32_t const maxGroupSize{canSuspend || batchSize < 4 ? 1U : 32U};

        // Every round before the last one is full.
        auto const firstSample = ticket / maxGroupSize / activePixelCount * maxGroupSize;
        auto const ticketInRound = ticket - firstSample * activePixelCount;
        auto const groupSize = std::min(maxGroupSize, batchSize - firstSample);

        auto const pixel = ticketInRound / groupSize;
        auto const sample = firstSample + ticketInRound % groupSize;
        auto const pixelIndex = activePixels ? activePixels[pixel] : pixel;
        return sample * (film.width * film.height) + pixelIndex;
    }

    /// \brief Decodes a path index into the sample it renders.
    ///
    /// \pre The film dimensions are nonzero.
    /// \pre \p pathIndex is smaller than the number of pixels times \c batchSize.
    [[nodiscard]] KIRA_DEVICE OptixLaunchSample
    getLaunchSample(std::uint32_t pathIndex) const noexcept {
        auto const pixelCount = film.width * film.height;
        auto const sample = pathIndex / pixelCount;
        auto const pixelIndex = pathIndex % pixelCount;
        return {
            .pixel = {pixelIndex % film.width, pixelIndex / film.width},
            .pixelIndex = pixelIndex,
            .sampleIndex = accumSamples + sampleOffset + sample,
            .accumSampleIndex = accumSamples + sample,
        };
    }

    /// \brief Returns the contribution weight for one sample in this batch.
    ///
    /// \pre `accumSamples + batchSize` is nonzero and representable.
    [[nodiscard]] KIRA_DEVICE float getSampleWeight() const noexcept {
        return 1.0F / static_cast<float>(accumSamples + batchSize);
    }
};

static_assert(std::is_standard_layout_v<OptixLaunchSample>);
static_assert(std::is_trivially_copyable_v<OptixLaunchSample>);
static_assert(std::is_standard_layout_v<OptixLaunchParams>);
static_assert(std::is_trivially_copyable_v<OptixLaunchParams>);
static_assert(offsetof(OptixLaunchParams, callable) == 0);
} // namespace flux
