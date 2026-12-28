#pragma once

#include <algorithm>
#include <cstdint>

#include "flux/Core/Ray.h"
#include "flux/Integrator/PathRegularization.h"
#include "flux/Sampling/SamplerImpl.h"
#include "flux/Scene/Camera.h"
#include "flux/Scene/EnvMapLightImpl.h"
#include "flux/Scene/SceneTable.h"
#include "flux/Shading/BSDFImpl.h"
#include "flux/Shading/Frame.h"

namespace flux {
/// \brief A denoising query starting at a camera sample.
///
/// The sampler advances independently of radiance after the lens draw.
struct GuideState {
    Ray ray;
    PackedRayFootprint footprint;
    Sampler::Impl sampler;
    Spectrum throughput{1.0F, 1.0F, 1.0F};
    PathRegularization regularization{};
    std::uint32_t depth{};
    RayVisibility visibility{RayVisibility::Camera};
    Spectrum albedo{};
    Vec3f normal{};

public:
    [[nodiscard]] KIRA_HOST_DEVICE static GuideState
    fromCameraRay(CameraRay const &cameraRay, Sampler::Impl const &sampler) noexcept {
        return {.ray = cameraRay.ray, .footprint = cameraRay.footprint, .sampler = sampler};
    }
};

/// \brief Resolves denoising features along a specular chain.
///
/// The diffuse fraction contributes at the hit. Only the remaining specular
/// fraction reaches the next vertex. Emission ends the query on a miss or
/// a surface with no scattering contribution.
struct GuideIntegrator {
    std::uint32_t maxDepth;
    float filterGlossy;
    BSDF::Dispatcher bsdfDispatcher;
    EDF::Dispatcher edfDispatcher;

public:
    template <typename Evaluator>
    KIRA_HOST_DEVICE void
    onMiss(GuideState &state, EnvMapLight::Impl const *envMap) const noexcept {
        if (!envMap)
            return;
        auto const angle = state.footprint.unpack().angle();
        addEmission(state, envMap->template eval<Evaluator>(state.ray.direction, angle));
    }

    /// \brief Accumulates the hit and returns whether to trace the next ray.
    /// \pre The current vertex is below \c maxDepth.
    template <typename Evaluator>
    [[nodiscard]] KIRA_HOST_DEVICE bool onSurfaceHit(
        GuideState &state, SceneTable const &table, SurfaceInteraction const &intr, float distance
    ) const noexcept {
        auto const &primitive = table.getPrimitive(intr.primitiveIndex);
        auto footprint = state.footprint.unpack();
        footprint.propagate(distance);
        auto const frame = Frame{intr.shadingNormal};
        auto result = BSDFGuideSample{};
        if (primitive.hasBSDF()) {
            auto const ctx = makeShadingContext(
                intr, state.ray.direction, footprint,
                state.regularization.computeMinMicrofacetAlpha(filterGlossy)
            );
            auto const u = state.sampler.get3D(SampleUse::Bsdf, state.depth);
            result = bsdfDispatcher.sampleGuide<Evaluator>(
                table.getBSDF(primitive.getBSDFIndex()), ctx, frame.toLocal(-state.ray.direction),
                u.x(), {u.y(), u.z()}
            );
        }

        if (result.guide.diffuseAlbedo.hmax() == 0.0F &&
            result.guide.specularAlbedo.hmax() == 0.0F) {
            if (primitive.hasEDF()) {
                auto const &edf = table.getEDF(primitive.getEDFIndex());
                addEmission(
                    state, edfDispatcher.evaluate<Evaluator>(edf, intr, -state.ray.direction)
                );
            }
            return false;
        }

        addSurface(state, result.guide, intr.shadingNormal);

        auto const &sample = result.continuation;
        ++state.depth;
        if (state.depth >= maxDepth || state.throughput.hmax() <= minThroughput ||
            sample.pdf <= 0.0F || sample.weight.norm2() == 0.0F)
            return false;

        if (!sample.isDelta())
            state.visibility = RayVisibility::Secondary;
        state.regularization.update(sample);
        state.ray = intr.spawnRay(frame.toWorld(sample.wi));
        sample.scatterFootprint(footprint);
        state.footprint = PackedRayFootprint::pack(footprint);
        return true;
    }

private:
    static constexpr float minThroughput = 1.0e-4F;

    KIRA_HOST_DEVICE static void addEmission(GuideState &state, Spectrum const &radiance) noexcept {
        auto const compress = [](float value) {
            auto const positive = std::max(value, 0.0F);
            return positive / (positive + 1.0F);
        };
        state.albedo =
            state.albedo +
            state.throughput *
                Spectrum{compress(radiance.x()), compress(radiance.y()), compress(radiance.z())};
    }

    KIRA_HOST_DEVICE static void
    addSurface(GuideState &state, BSDFGuide const &guide, Vec3f const &normal) noexcept {
        auto const average = [](Spectrum const &s) {
            return (s.x() + s.y() + s.z()) * (1.0F / 3.0F);
        };
        auto const diffuse = average(guide.diffuseAlbedo);
        auto const total = diffuse + average(guide.specularAlbedo);
        auto const t = total > 0.0F ? saturate(2.0F * diffuse / total) : 0.0F;
        auto const weight = t * t * (3.0F - 2.0F * t);
        state.albedo = state.albedo + state.throughput * (guide.diffuseAlbedo * weight);
        state.normal = state.normal + normal * (average(state.throughput) * weight);
        state.throughput = state.throughput * (guide.specularAlbedo * (1.0F - weight));
    }
};
} // namespace flux
