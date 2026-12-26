#pragma once

#include <cstdint>
#include <type_traits>

#include "flux/Core/Ray.h"
#include "flux/Core/RayFootprint.h"
#include "flux/Integrator/CameraSampling.h"
#include "flux/Integrator/PathRegularization.h"
#include "flux/Sampling/SamplerImpl.h"
#include "flux/Scene/Light.h"
#include "flux/Scene/LightSampler.h"
#include "flux/Scene/RenderObject.h"
#include "flux/Shading/BSDF.h"
#include "flux/Shading/EDF.h"
#include "kira/Compiler.h"

namespace flux {
/// \brief State carried by one path between radiance traversals.
///
/// \verbatim
/// previous vertex -- rayDirection --> current hit
///                    \---- previous light context and BSDF PDF
/// \endverbatim
///
/// A BSDF sample replaces \c rayDirection and records the data needed when the
/// ray it starts reaches an emitter.
struct PathState {
    /// Sampling sequence advanced across path vertices.
    Sampler::Impl sampler;
    /// Direction the last vertex scattered into, which the next radiance traversal follows.
    Vec3f rayDirection;
    /// Radiance accumulated by this sample.
    Spectrum radiance{};
    /// Path throughput carried by the next ray.
    Spectrum throughput{1.0F, 1.0F, 1.0F};
    /// Product of relative IORs along the path.
    float eta{1.0F};

public:
    /// Previous vertex used to evaluate the light-sampling PDF at an emitter.
    LightSamplingContext prevLightCtx{};
    /// BSDF PDF that produced \c rayDirection.
    float prevBSDFPdf{};
    PathRegularization regularization{};
    PackedRayFootprint footprint{};
    /// Number of surface interactions that produced a continuation ray.
    std::uint32_t depth{};
    /// Whether another radiance vertex should be processed.
    bool active{true};
    /// Whether the BSDF sample that produced \c rayDirection was discrete.
    bool prevBSDFDelta{};

public:
    [[nodiscard]] KIRA_HOST_DEVICE static PathState
    fromCameraRay(CameraRay const &cameraRay, Sampler::Impl const &sampler) noexcept {
        return {
            .sampler = sampler,
            .rayDirection = cameraRay.ray.direction,
            .prevLightCtx = {.position = cameraRay.ray.origin},
            .footprint = cameraRay.footprint,
        };
    }

    /// \brief Returns the ray for the next radiance traversal.
    ///
    /// The ray starts at \c prevLightCtx.position, offset along \c prevLightCtx.normal as
    /// \c SurfaceInteraction::spawnRay offsets it. A zero normal, as at the camera, leaves the
    /// origin unoffset.
    [[nodiscard]] KIRA_HOST_DEVICE Ray getRay() const noexcept {
        return {
            .origin = offsetRayOrigin(prevLightCtx.position, prevLightCtx.normal, rayDirection),
            .direction = rayDirection,
        };
    }
};

/// \brief Estimates radiance with path tracing.
class PathIntegrator final : public RenderObject {
    friend class TXContext;

public:
    /// \brief The transport of a path, with light sampling and BSDF sampling combined by MIS.
    struct Impl {
        /// Maximum number of path vertices.
        ///
        /// A value of zero adds no radiance. A value of one only evaluates directly visible
        /// emission.
        std::uint32_t maxDepth;
        /// RR applies at and after this path depth.
        std::uint32_t rrDepth;
        /// Glossy path regularization strength. Zero disables regularization.
        float filterGlossy;

    public:
        Impl() = default;

        KIRA_HOST_DEVICE
        Impl(std::uint32_t maxDepth, std::uint32_t rrDepth, float filterGlossy = 0.0F) noexcept
            : maxDepth(maxDepth), rrDepth(rrDepth), filterGlossy(filterGlossy) {}

        /// \brief Returns the power-heuristic weight for the first PDF.
        [[nodiscard]] KIRA_HOST_DEVICE static float
        misWeight(float firstPdf, float secondPdf) noexcept {
            firstPdf *= firstPdf;
            secondPdf *= secondPdf;
            return firstPdf / (firstPdf + secondPdf);
        }

        /// \brief Adds the emission of the environment, and ends the path.
        template <typename Evaluator, typename Scene>
        KIRA_HOST_DEVICE void
        onMiss(PathState &path, Scene const &scene, bool hasEnvMap) const noexcept;

        [[nodiscard]] KIRA_HOST_DEVICE bool canContinue(PathState const &state) const noexcept {
            return state.depth + 1 < maxDepth;
        }

        /// \brief Shades the surface that the path hits, and samples the next direction.
        ///
        /// Returns the radiance that the path gains if nothing blocks \p shadowRay, even if the
        /// path ends. \p shadowRay is valid only if the radiance is not black. The path carries
        /// the data of this vertex even if the BSDF sample ends it.
        /// \pre \p hit is the intersection of \c PathState::getRay with \p scene.
        template <typename Evaluator, typename Scene, typename Hit>
        [[nodiscard]] KIRA_HOST_DEVICE Spectrum onSurfaceHit(
            PathState &path, Scene const &scene, Hit const &hit,
            BSDF::Dispatcher const &bsdfDispatcher, EDF::Dispatcher const &edfDispatcher,
            bool hasEnvMap, Ray &shadowRay
        ) const noexcept;
    };

    [[nodiscard]] Impl getImpl() const noexcept { return impl_; }

    [[nodiscard]] bool isRoot() const noexcept override { return true; }

    /// \brief Returns whether OptiX radiance traversal requests shader execution reordering.
    [[nodiscard]] bool usesShaderReorder() const noexcept { return shaderReorder_; }

    /// \brief Returns whether an OptiX path may suspend at an unshaded hit and resume later.
    [[nodiscard]] bool usesWavefront() const noexcept { return wavefront_; }

    [[nodiscard]] std::uint32_t getChunkSize() const noexcept { return chunkSize_; }

    [[nodiscard]] LightSamplerType getLightSamplerType() const noexcept {
        return lightSamplerType_;
    }

private:
    PathIntegrator(TXContext &tx, kira::Properties const &props);

    Impl impl_;
    bool shaderReorder_;
    bool wavefront_;
    std::uint32_t chunkSize_;
    LightSamplerType lightSamplerType_;
};

static_assert(std::is_standard_layout_v<PathState>);
static_assert(std::is_trivially_copyable_v<PathState>);
static_assert(sizeof(PathState) <= 112, "PathState carry-over grew");
static_assert(std::is_standard_layout_v<PathIntegrator::Impl>);
static_assert(std::is_trivially_copyable_v<PathIntegrator::Impl>);
} // namespace flux
