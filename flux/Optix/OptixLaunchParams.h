#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "flux/Integrator/PathIntegrator.h"
#include "flux/Optix/OptixBatchParams.h"
#include "flux/Optix/OptixCallableLaunchParams.h"
#include "flux/Optix/OptixContext.h"
#include "flux/Optix/OptixPathTable.h"
#include "flux/Sampling/Sampler.h"
#include "flux/Scene/Camera.h"
#include "flux/Scene/Film.h"

namespace flux {
/// \brief A pixel of the full film and a sample within the current batch.
struct OptixPathIndex {
    std::uint32_t pixelIndex;
    std::uint32_t batchIndex;

    [[nodiscard]] KIRA_DEVICE std::uint32_t pack(std::uint32_t pixelCount) const noexcept {
        return batchIndex * pixelCount + pixelIndex;
    }

    /// \pre \p pixelCount is the nonzero pixel count of the full film.
    [[nodiscard]] KIRA_DEVICE static OptixPathIndex
    unpack(std::uint32_t index, std::uint32_t pixelCount) noexcept {
        return {index % pixelCount, index / pixelCount};
    }
};

/// \brief The pixel and the sequence index of one path.
struct OptixPathSample {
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

public:
    // Scene.

    OptixContext::Impl scene;
    Camera::Impl camera;
    Sampler::Impl sampler;

    /// Number of sequence elements skipped before sample zero.
    std::uint64_t sampleOffset;

    /// A depth limit of zero keeps primary depth and IDs without evaluating radiance.
    PathIntegrator::Impl integrator;

public:
    // Specialization. Each value equals the one that the module was compiled for.

    BSDF::Dispatcher bsdfDispatcher;
    EDF::Dispatcher edfDispatcher;

    /// Whether radiance traversal uses shader execution reordering.
    bool shaderReorder;

    /// Whether paths may suspend at hits with suspendable BSDFs.
    bool canSuspend;

    /// Only these BSDFs can suspend a path before shading.
    static constexpr BSDFTypeMask suspendableBSDFTypes{bsdfTypeBit(BSDFType::Shader)};

public:
    // Batch.

    OptixBatchParams batch;

    /// Ticket of the next camera path that no lane has claimed. Failed claims advance it past the
    /// number of paths.
    unsigned long long *nextCameraPath{};

public:
    // Launch.

    /// \brief Unshaded surface hits that a launch resumes and suspends.
    struct SurfaceHits {
        /// Hits that an earlier launch of the batch suspended.
        struct {
            OptixPathTable::Impl paths;

            /// Slot of the path that each ticket resumes. Null uses append order.
            std::uint32_t const *slots;

            /// Ticket of the next path that no lane has claimed, or null when there is nothing to
            /// resume. Failed claims can advance it beyond the 32-bit slot range.
            unsigned long long *nextTicket;
        } curr{};

        /// Hits that this launch suspends. It is a cleared table other than \c curr.paths, with a
        /// slot for each lane and for each hit of \c curr. An empty view keeps each path on its
        /// lane until it ends.
        OptixPathTable::Impl next{};
    } surfaceHits{};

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
    [[nodiscard]] KIRA_DEVICE KIRA_FORCEINLINE OptixPathIndex
    getCameraPathIndex(std::uint32_t ticket) const noexcept {
        // At most this many consecutive tickets share a pixel, whatever the batch size.
        std::uint32_t const maxGroupSize{canSuspend || batch.samplesPerPixel < 4 ? 1U : 32U};

        // Every round before the last one is full.
        auto const firstSample =
            batch.samplesPerPixel <= maxGroupSize
                ? 0U
                : ticket / maxGroupSize / batch.activePixelCount * maxGroupSize;
        auto const ticketInRound = ticket - firstSample * batch.activePixelCount;
        auto const groupSize = std::min(maxGroupSize, batch.samplesPerPixel - firstSample);

        auto const pixel = ticketInRound / groupSize;
        auto const sample = firstSample + ticketInRound % groupSize;
        auto const pixelIndex = batch.activePixels ? batch.activePixels[pixel] : pixel;
        return {pixelIndex, sample};
    }

    [[nodiscard]] KIRA_DEVICE OptixPathSample getPathSample(OptixPathIndex index) const noexcept {
        auto const [pixelIndex, sample] = index;
        return {
            .pixel = {pixelIndex % batch.film.width, pixelIndex / batch.film.width},
            .pixelIndex = pixelIndex,
            .sampleIndex = batch.accumSamples + sampleOffset + sample,
            .accumSampleIndex = batch.accumSamples + sample,
        };
    }
};

static_assert(std::is_standard_layout_v<OptixPathSample>);
static_assert(std::is_trivially_copyable_v<OptixPathSample>);
static_assert(std::is_standard_layout_v<OptixLaunchParams>);
static_assert(std::is_trivially_copyable_v<OptixLaunchParams>);
static_assert(offsetof(OptixLaunchParams, callable) == 0);
} // namespace flux
