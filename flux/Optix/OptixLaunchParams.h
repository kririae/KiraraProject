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
/// \brief The pixel that one path samples, and the place of the path in its sample sequence.
struct OptixPixelSample {
    /// Pixel receiving this sample.
    Vec2u pixel;

    /// Linear pixel index in row-major order.
    std::uint32_t pixelIndex;

    /// Absolute index in the pixel's sample sequence.
    std::uint64_t sampleIndex;

    /// Zero-based index of this sample within the current accumulation.
    std::uint64_t accumulatedSampleIndex;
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

    /// Guides follow the scene's depth limit even when the film omits color.
    std::uint32_t guideMaxDepth;

    /// Samples accumulated before this batch.
    std::uint64_t accumulatedSamples;

    /// Number of sequence elements skipped before sample zero.
    std::uint64_t sampleOffset;

    /// Planned samples per pixel for the accumulation, or 0 if unknown.
    std::uint64_t targetSamples;

    /// Camera chunk counter after the initial assignment, or null for no chunks.
    std::uint32_t *nextChunk;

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

    std::uint32_t pathCount;

    /// Consecutive paths in a chunk.
    std::uint32_t chunkSize;

    /// Number of chunks in the batch, or \c activePathCount when \c activePixels is non-null.
    std::uint32_t chunkCount;

    /// Whether radiance traversal uses shader execution reordering.
    bool shaderReorder;

    /// Only these BSDFs can suspend a path before shading.
    static constexpr BSDFTypeMask suspendableBSDFTypes{bsdfTypeBit(BSDFType::Shader)};

    /// Whether paths may suspend at hits with suspendable BSDFs.
    bool canSuspend;

    /// \brief Unshaded surface hits that a launch resumes and suspends.
    struct SurfaceHits {
        struct {
            /// Hits from a completed launch of this batch with the same sampler. A launch that
            /// resumes them leaves camera chunks unbound.
            OptixPathTable::Impl paths;
            /// Maps each successful ticket to a slot in \c paths. Null uses append order.
            std::uint32_t const *slots;
            /// Zeroed claim counter for \c paths, or null for no input. Failed claims can advance
            /// it beyond the 32-bit slot range.
            unsigned long long *nextTicket;
        } curr;

        struct {
            /// Cleared output for incoming paths and hits awaiting shading, distinct from the
            /// current table. Reserve a slot per launch lane. Multi-path camera chunks require a
            /// slot per active path. To drain all work in a launch, reserve a slot for each input
            /// path. An empty view keeps the entire path on the lane.
            OptixPathTable::Impl paths;
            /// Optional shader BSDF slot per appended hit, with the same capacity as \c paths.
            std::uint32_t *sortKeys;
        } next;
    } surfaceHits{};

    /// Shared active-path cursor for a batch spanning several camera launches.
    /// After the input runs out, lanes claim one path at a time until this counter reaches
    /// \c activePathCount. Null for chunk launches and launches that only resume hits.
    unsigned long long *nextCameraPath{};

public:
    /// \brief Maps a compacted active-path slot to its full launch path index.
    ///
    /// \pre \c activePixels is non-null and \c activePixelCount is nonzero.
    /// \pre \p slot is smaller than \c activePathCount.
    [[nodiscard]] KIRA_DEVICE KIRA_FORCEINLINE std::uint32_t
    getActivePathIndex(std::uint32_t slot) const noexcept {
        std::uint32_t const pixelCount{film.width * film.height};
        std::uint32_t const batchIndex{slot / activePixelCount};
        std::uint32_t const pixelIndex{activePixels[slot % activePixelCount]};
        return batchIndex * pixelCount + pixelIndex;
    }

    /// \brief Maps the slot that a lane claims to the index of the camera path that it traces.
    ///
    /// The path index alone decides the pixel and the sample of a path, so this mapping decides
    /// only the order in which lanes take the paths of a batch. Each path of an active pixel has
    /// exactly one slot.
    ///
    /// Consecutive slots hold samples of the same pixel. The slots form rounds, and a round holds
    /// up to \c groupSize samples of every active pixel. A batch of 40 samples for two active
    /// pixels has two rounds:
    ///
    /// \verbatim
    /// slot      0..31    32..63 |  64..71    72..79
    /// pixel         0         1 |       0         1
    /// sample    0..31     0..31 |  32..39    32..39
    /// \endverbatim
    ///
    /// A launch that can suspend paths, that claims several paths at once, or that has few samples
    /// per pixel takes the paths in the order of their indices, which is one sample of every active
    /// pixel after another.
    ///
    /// \pre \p slot is smaller than \c activePathCount.
    [[nodiscard]] KIRA_DEVICE KIRA_FORCEINLINE std::uint32_t
    getCameraPathIndex(std::uint32_t slot) const noexcept {
        if (canSuspend || chunkSize != 1 || batchSize < 4)
            return activePixels ? getActivePathIndex(slot) : slot;

        // At most this many consecutive slots share a pixel, whatever the batch size.
        constexpr std::uint32_t groupSize{32};

        // Every round before the last one is full.
        auto const firstSample = slot / groupSize / activePixelCount * groupSize;
        auto const slotInRound = slot - firstSample * activePixelCount;
        auto const samplesPerPixel = std::min(groupSize, batchSize - firstSample);

        auto const pixel = slotInRound / samplesPerPixel;
        auto const sample = firstSample + slotInRound % samplesPerPixel;
        auto const pixelIndex = activePixels ? activePixels[pixel] : pixel;
        return sample * (film.width * film.height) + pixelIndex;
    }

    /// \brief Decodes a path index into the sample it renders.
    ///
    /// \pre The film dimensions are nonzero.
    /// \pre \p pathIndex is smaller than \c pathCount.
    [[nodiscard]] KIRA_DEVICE OptixPixelSample
    getPixelSample(std::uint32_t pathIndex) const noexcept {
        auto const pixelCount = film.width * film.height;
        auto const batchIndex = pathIndex / pixelCount;
        auto const pixelIndex = pathIndex % pixelCount;
        return {
            .pixel = {pixelIndex % film.width, pixelIndex / film.width},
            .pixelIndex = pixelIndex,
            .sampleIndex = accumulatedSamples + sampleOffset + batchIndex,
            .accumulatedSampleIndex = accumulatedSamples + batchIndex,
        };
    }

    /// \brief Returns the first path of the chunk that a lane claims, or \c pathCount if none is
    /// left.
    ///
    /// \p claimed is the number of earlier claims.
    ///
    /// \pre \c chunkCount is \c pathCount over \p chunkSize, rounded up.
    /// \pre \p launchSize is at most \c chunkCount.
    [[nodiscard]] KIRA_DEVICE std::uint32_t getChunkBegin(
        std::uint32_t claimed, std::uint32_t launchSize, std::uint32_t chunkSize
    ) const noexcept {
        return claimed < chunkCount - launchSize ? (launchSize + claimed) * chunkSize : pathCount;
    }

    /// \brief Returns the contribution weight for one sample in this batch.
    ///
    /// \pre `accumulatedSamples + batchSize` is nonzero and representable.
    [[nodiscard]] KIRA_DEVICE float getSampleWeight() const noexcept {
        return 1.0F / static_cast<float>(accumulatedSamples + batchSize);
    }
};

static_assert(std::is_standard_layout_v<OptixPixelSample>);
static_assert(std::is_trivially_copyable_v<OptixPixelSample>);
static_assert(std::is_standard_layout_v<OptixLaunchParams>);
static_assert(std::is_trivially_copyable_v<OptixLaunchParams>);
static_assert(offsetof(OptixLaunchParams, callable) == 0);
} // namespace flux
