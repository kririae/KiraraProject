#pragma once

#include "flux/Integrator/PathIntegrator.h"
#include "flux/Scene/EnvMapLightImpl.h"
#include "flux/Scene/LightSampling.h"
#include "flux/Scene/MediumImpl.h"
#include "flux/Shading/BSDFImpl.h"
#include "flux/Shading/Frame.h"
#include "flux/Shading/Interaction.h"

namespace flux {
template <typename Evaluator, typename Scene>
KIRA_HOST_DEVICE void
PathIntegrator::Impl::onMiss(PathState &path, Scene const &scene) const noexcept {
    path.active = false;
    if (!scene.lightSampler.hasLights(LightType::EnvMap) || path.depth >= maxDepth)
        return;

    // Under MIS, both strategies read the unfiltered map.
    float const angle{path.prevDelta ? path.footprint.unpack().angle() : 0.0F};

    Spectrum const Le{scene.lights.envMap->template eval<Evaluator>(path.rayDirection, angle)};
    float const weight{
        path.prevDelta ? 1.0F
                       : misWeight(
                             path.rayDirectionPdf,
                             pdfDirectLight(scene, path.getPrevLightCtx(), path.rayDirection)
                         )
    };
    path.radiance = path.radiance + path.throughput * Le * weight;
}

template <typename Evaluator, typename Scene>
KIRA_HOST_DEVICE KIRA_FORCEINLINE ShadowRay PathIntegrator::Impl::onSurfaceHit(
    PathState &path, Scene const &scene,                                          //
    BSDF::Dispatcher const &bsdfDispatcher, EDF::Dispatcher const &edfDispatcher, //
    SurfaceInteraction const &intr, DirectLightSample const &light
) const noexcept {
    auto const &primitive{scene.table.getPrimitive(intr.primitiveIndex)};
    Vec3f const wo{-path.rayDirection};

    // -------------------------------- Direct emission --------------------------------
    if (primitive.hasEDF() && path.depth < maxDepth) {
        // A shader EDF evaluates with zero texture derivatives.
        auto const &edf{scene.table.getEDF(primitive.edfIndex)};
        Spectrum const Le{edfDispatcher.evaluate<Evaluator>(edf, intr, wo)};

        float const weight{
            path.prevDelta
                ? 1.0F
                : misWeight(
                      path.rayDirectionPdf, pdfDirectLight(scene, path.getPrevLightCtx(), intr)
                  )
        };
        path.radiance = path.radiance + path.throughput * Le * weight;
    }

    if (!canScatter(path, primitive)) {
        path.active = false;
        return {};
    }

    // -------------------------- BSDF evaluation and sampling -------------------------
    // Split the sample before the BSDF dispatch. NVCC generates a much slower launch when the
    // direction is built in the dispatched call's arguments.
    Vec3f const u{path.sampler.get3D(SampleUse::Bsdf, path.depth)};
    float const uLobe{u.x()};
    Vec2f const uDirection{u.y(), u.z()};

    // NVCC generates a faster path when the unpacked footprint stays in this scope.
    auto footprint = path.footprint.unpack();
    footprint.propagate(intr.distance);
    float const minAlpha{path.regularization.computeMinMicrofacetAlpha(filterGlossy)};
    auto const ctx{makeShadingContext(intr, path.rayDirection, footprint, minAlpha)};

    Frame const frame{intr.shadingNormal};
    auto const &bsdf{scene.table.getBSDF(primitive.bsdfIndex)};
    auto const [bsdfEval, bsdfSample]{bsdfDispatcher.execute<Evaluator>(
        bsdf, ctx, frame.toLocal(wo), frame.toLocal(light.wi), light.pdf > 0.0F, uLobe, uDirection
    )};

    // -------------------------- Light sampling contribution --------------------------
    ShadowRay shadowRay{};
    if (light.pdf > 0.0F && bsdfEval.value.norm2() != 0.0F) {
        // BSDF sampling cannot reach a delta light.
        float const weight{light.delta ? 1.0F : misWeight(light.pdf, bsdfEval.pdf)};
        shadowRay.ray = light.isInfLight() ? intr.spawnRay(light.wi)
                                           : intr.spawnRayTo(light.position, light.normal);
        shadowRay.Ld = path.throughput * bsdfEval.value * light.radiance * (weight / light.pdf);
    }

    // ------------------------------------ Next ray -----------------------------------
    // NVCC generates a much slower launch if an invalid sample returns here, before the end.
    path.scatter(intr, bsdfSample);
    bsdfSample.scatterFootprint(footprint);
    path.footprint = PackedRayFootprint::pack(footprint);

    if (bsdfSample.pdf <= 0.0F || path.throughput.hmax() == 0.0F)
        path.active = false;
    return shadowRay;
}

KIRA_HOST_DEVICE KIRA_FORCEINLINE bool PathIntegrator::Impl::sampleMediumScatter(
    PathState &path, Medium::Impl const &medium, Ray const &ray, float &distance
) const noexcept {
    Vec2f const u{path.sampler.get2D(SampleUse::FreeFlight, path.depth)};
    auto const mediumSample{medium.sampleFreeFlight(ray, path.throughput, u)};
    path.throughput = path.throughput * mediumSample.weight;

    if (medium.isEmissive() && path.depth < maxDepth) {
        float const uEmission{path.sampler.get1D(SampleUse::Emission, path.depth)};
        Vec3f const uFilter{path.sampler.get3D(SampleUse::Emission, path.depth)};
        Spectrum const Le{medium.sampleEmission(ray, mediumSample, uEmission, uFilter)};
        path.radiance = path.radiance + path.throughput * Le;
    }

    distance = mediumSample.distance;
    return mediumSample.scatters;
}

KIRA_HOST_DEVICE KIRA_FORCEINLINE ShadowRay PathIntegrator::Impl::onMediumScatter(
    PathState &path, MediumInteraction const &intr, DirectLightSample const &light
) const noexcept {
    path.throughput = path.throughput * intr.albedo;
    if (!canScatter(path) || path.throughput.hmax() == 0.0F) {
        path.active = false;
        return {};
    }

    Vec3f const wo{-path.rayDirection};

    // -------------------------- Light sampling contribution --------------------------
    ShadowRay shadowRay{};
    if (light.pdf > 0.0F) {
        float const value{intr.phase.eval(wo, light.wi)};
        // Phase sampling cannot reach a delta light.
        float const weight{light.delta ? 1.0F : misWeight(light.pdf, value)};
        shadowRay.ray = light.isInfLight()
                            ? Ray{.origin = intr.position, .direction = light.wi}
                            : spawnRayTo(intr.position, Vec3f{}, light.position, light.normal);
        shadowRay.Ld = path.throughput * value * light.radiance * (weight / light.pdf);
    }

    // ------------------------------------ Next ray -----------------------------------
    auto const sample{intr.phase.sample(wo, path.sampler.get2D(SampleUse::Phase, path.depth))};
    path.scatter(intr, sample);
    auto footprint = path.footprint.unpack();
    footprint.propagate(intr.distance);
    footprint.scatter(sample.pdf);
    path.footprint = PackedRayFootprint::pack(footprint);

    return shadowRay;
}

KIRA_HOST_DEVICE KIRA_FORCEINLINE void
PathIntegrator::Impl::russianRoulette(PathState &path) const noexcept {
    // Refraction divides the throughput by the squared relative IOR. Survival ignores that factor.
    float const continueProb{path.throughput.hmax() * path.eta * path.eta};
    if (path.depth < rrDepth || continueProb >= 1.0F)
        return;

    if (path.sampler.get1D(SampleUse::Terminate, path.depth) >= continueProb)
        path.active = false;
    else
        path.throughput = path.throughput / continueProb;
}
} // namespace flux
