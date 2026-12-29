#pragma once

#include <cstdint>
#include <type_traits>

#include "flux/Core/Ray.h"
#include "flux/Core/RayFootprint.h"
#include "flux/Integrator/PathRegularization.h"
#include "flux/Sampling/SamplerImpl.h"
#include "flux/Scene/Camera.h"
#include "flux/Scene/Light.h"
#include "flux/Scene/LightSampler.h"
#include "flux/Scene/Primitive.h"
#include "flux/Scene/RenderObject.h"
#include "flux/Shading/BSDF.h"
#include "flux/Shading/EDF.h"
#include "flux/Shading/Interaction.h"
#include "kira/Compiler.h"

namespace flux {
/// \brief A path between two vertices.
///
/// A vertex is the camera, a surface hit, or a medium scatter.
///
/// \verbatim
/// previous vertex -- rayDirection --> next vertex
/// \endverbatim
struct PathState {
    Sampler::Impl sampler;
    /// Radiance that the path has gathered.
    Spectrum radiance{};
    /// Factor that the path applies to radiance that arrives at the previous vertex.
    /// \c PathIntegrator::Impl::sampleMediumScatter extends it to the next vertex.
    Spectrum throughput{1.0F, 1.0F, 1.0F};
    /// Product of the relative IORs along the path.
    float eta{1.0F};
    PathRegularization regularization{};
    /// Number of times the path has scattered.
    std::uint32_t depth{};

public:
    Vec3f prevPosition{};
    /// Geometric normal if the previous vertex lies on a surface, and zero otherwise.
    Vec3f prevNormal{};
    Vec3f rayDirection{};
    PackedRayFootprint footprint{};

public:
    /// PDF with which the previous vertex sampled \c rayDirection.
    float rayDirectionPdf{};
    /// Whether light sampling at the previous vertex could not have chosen \c rayDirection.
    bool prevDelta{};
    RayVisibility visibility{RayVisibility::Camera};

public:
    /// Whether the path continues along \c rayDirection.
    bool active{true};

public:
    [[nodiscard]] KIRA_HOST_DEVICE static PathState
    fromCameraRay(CameraRay const &cameraRay, Sampler::Impl const &sampler) noexcept {
        return {
            .sampler = sampler,
            .prevPosition = cameraRay.ray.origin,
            .rayDirection = cameraRay.ray.direction,
            .footprint = cameraRay.footprint,
            .prevDelta = true,
        };
    }

    /// \brief Returns the ray from the previous vertex to the next one.
    [[nodiscard]] KIRA_HOST_DEVICE Ray getRay() const noexcept {
        return {
            .origin = offsetRayOrigin(prevPosition, prevNormal, rayDirection),
            .direction = rayDirection,
        };
    }

    /// \brief Returns the previous vertex as a reference point for light sampling.
    [[nodiscard]] KIRA_HOST_DEVICE LightSamplingContext getPrevLightCtx() const noexcept {
        return {.position = prevPosition, .normal = prevNormal};
    }

    /// \brief Leaves the vertex \p intr along \p sample, whose world-space direction is \p wi.
    KIRA_HOST_DEVICE void
    scatter(SurfaceInteraction const &intr, Vec3f const &wi, BSDFSample const &sample) noexcept {
        prevPosition = intr.position;
        prevNormal = intr.geometricNormal;
        rayDirection = wi;
        rayDirectionPdf = sample.pdf;
        prevDelta = sample.isDelta();
        if (!prevDelta)
            visibility = RayVisibility::Secondary;

        throughput = throughput * sample.weight;
        eta *= sample.eta;
        regularization.update(sample);
        ++depth;
    }

    /// \brief Leaves a scatter in a medium at \p position along \p wi, sampled with \p pdf.
    KIRA_HOST_DEVICE void scatter(Vec3f const &position, Vec3f const &wi, float pdf) noexcept {
        prevPosition = position;
        prevNormal = Vec3f{};
        rayDirection = wi;
        rayDirectionPdf = pdf;
        prevDelta = false;
        visibility = RayVisibility::Secondary;
        ++depth;
    }
};

/// \brief A ray toward a sampled light, with the light that it carries.
struct ShadowRay {
    Ray ray;
    /// Radiance that the path gains if nothing blocks \c ray. Black if there is no ray to trace.
    Spectrum Ld{};
};

/// \brief Estimates radiance with path tracing.
class PathIntegrator final : public RenderObject {
    friend class TXContext;

public:
    /// \brief The transport of a path.
    ///
    /// A backend traces the rays, and drives each path so:
    /// \code
    /// while (path.active) {
    ///     auto ray = path.getRay();
    ///     bool const hasHit = scene.intersect(ray, hit, path.visibility);
    ///     if (hasHit)
    ///         ray.maxDistance = hit.preliminary.distance;
    ///     bool const hasScatter = sampleMediumScatter(path, scene, ray, scatterDistance);
    ///
    ///     ShadowRay shadowRay{};
    ///     if (hasScatter || hasHit) {
    ///         auto const light = sampleDirectLight(
    ///             scene, edfDispatcher, lightCtx, uSelect, uLight
    ///         );
    ///         if (hasScatter)
    ///             shadowRay = onMediumScatter(path, position, distance, light);
    ///         else
    ///             shadowRay = onSurfaceHit(
    ///                 path, scene, bsdfDispatcher, edfDispatcher, intr, distance, light
    ///             );
    ///         shadowRay.Ld *= transmittance(shadowRay.ray);
    ///         if (path.active)
    ///             russianRoulette(path);
    ///     } else {
    ///         onMiss(path, scene);
    ///     }
    ///
    ///     if (shadowRay.Ld.norm2() != 0.0F && scene.isVisible(shadowRay.ray))
    ///         path.radiance += shadowRay.Ld;
    /// }
    /// \endcode
    struct Impl {
        /// Maximum number of path vertices after the camera.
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

        /// \brief Adds the emission of the environment, and ends the path.
        template <typename Evaluator, typename Scene>
        KIRA_HOST_DEVICE void onMiss(PathState &path, Scene const &scene) const noexcept;

        /// \brief Samples whether the path scatters in the medium along \p ray, and extends the
        /// throughput to the next vertex.
        ///
        /// Sets \p scatterDistance to that of the scatter if there is one.
        ///
        /// \pre \p ray is \c PathState::getRay, and ends at the surface that it hits.
        template <typename Scene>
        [[nodiscard]] KIRA_HOST_DEVICE bool sampleMediumScatter(
            PathState &path, Scene const &scene, Ray const &ray, float &scatterDistance
        ) const noexcept;

        /// \brief Shades the surface vertex \p intr of the path, and returns the shadow ray to
        /// trace toward \p light.
        ///
        /// The shadow ray counts even if the path ends. \c Ld leaves out the medium.
        ///
        /// \pre \p intr lies on \c PathState::getRay at \p distance, and \p light is sampled for
        /// it. The throughput extends to \p intr.
        template <typename Evaluator, typename Scene>
        [[nodiscard]] KIRA_HOST_DEVICE ShadowRay onSurfaceHit(
            PathState &path, Scene const &scene,                                          //
            BSDF::Dispatcher const &bsdfDispatcher, EDF::Dispatcher const &edfDispatcher, //
            SurfaceInteraction const &intr, float distance, DirectLightSample const &light
        ) const noexcept;

        /// \brief Shades the scatter of the path in the medium at \p position, and returns the
        /// shadow ray to trace toward \p light.
        ///
        /// The shadow ray counts even if the path ends. \c Ld leaves out the medium.
        ///
        /// \pre \p position lies on \c PathState::getRay at \p distance, and \p light is sampled
        /// for it. The throughput extends to \p position.
        [[nodiscard]] KIRA_HOST_DEVICE ShadowRay onMediumScatter(
            PathState &path, Vec3f const &position, float distance, DirectLightSample const &light
        ) const noexcept;

        /// \brief Ends the path at random, and scales the throughput of a path that goes on to keep
        /// the estimate unbiased.
        KIRA_HOST_DEVICE void russianRoulette(PathState &path) const noexcept;

        /// \brief Returns whether \p path may scatter at its next vertex.
        [[nodiscard]] KIRA_HOST_DEVICE bool canScatter(PathState const &path) const noexcept {
            return path.depth + 1 < maxDepth;
        }

        /// \brief Returns whether \p path scatters when it hits \p primitive.
        [[nodiscard]] KIRA_HOST_DEVICE bool
        canScatter(PathState const &path, Primitive::Impl const &primitive) const noexcept {
            return canScatter(path) && primitive.hasBSDF();
        }

    private:
        /// \brief Returns the power-heuristic weight for the technique that drew the sample.
        [[nodiscard]] KIRA_HOST_DEVICE static float
        misWeight(float samplePdf, float otherPdf) noexcept {
            float const ratio{otherPdf / samplePdf};
            return 1.0F / (1.0F + ratio * ratio);
        }
    };

    [[nodiscard]] bool isRoot() const noexcept override { return true; }

    [[nodiscard]] Impl getImpl() const noexcept { return impl_; }

    [[nodiscard]] LightSamplerType getLightSamplerType() const noexcept {
        return lightSamplerType_;
    }

public:
    /// \brief Returns whether OptiX radiance traversal requests shader execution reordering.
    ///
    /// An integrator that reorders does not use wavefront.
    [[nodiscard]] bool usesShaderReorder() const noexcept { return shaderReorder_; }

    /// \brief Returns whether an OptiX path may suspend at an unshaded hit and resume later.
    [[nodiscard]] bool usesWavefront() const noexcept { return wavefront_; }

private:
    PathIntegrator(TXContext &tx, kira::Properties const &props);

    Impl impl_;
    bool shaderReorder_;
    bool wavefront_;
    LightSamplerType lightSamplerType_;
};

static_assert(std::is_standard_layout_v<PathState>);
static_assert(std::is_trivially_copyable_v<PathState>);
static_assert(sizeof(PathState) <= 112, "PathState carry-over grew");
static_assert(std::is_standard_layout_v<ShadowRay>);
static_assert(std::is_trivially_copyable_v<ShadowRay>);
static_assert(std::is_standard_layout_v<PathIntegrator::Impl>);
static_assert(std::is_trivially_copyable_v<PathIntegrator::Impl>);
} // namespace flux
