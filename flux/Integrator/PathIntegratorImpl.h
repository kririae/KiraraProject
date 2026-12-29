#pragma once

#include <numbers>

#include "flux/Integrator/PathIntegrator.h"
#include "flux/Sampling/Warp.h"
#include "flux/Scene/EnvMapLightImpl.h"
#include "flux/Scene/LightSampling.h"
#include "flux/Shading/BSDFImpl.h"
#include "flux/Shading/Frame.h"
#include "flux/Shading/Interaction.h"
#include "flux/Shading/MediumImpl.h"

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
        auto const &edf{scene.table.getEDF(primitive.getEDFIndex())};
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
    auto const &bsdf{scene.table.getBSDF(primitive.getBSDFIndex())};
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

template <typename Scene>
KIRA_HOST_DEVICE KIRA_FORCEINLINE bool PathIntegrator::Impl::sampleMediumScatter(
    PathState &path, Scene const &scene, Ray const &ray, MediumInteraction &intr
) const noexcept {
    Vec2f const u{path.sampler.get2D(SampleUse::FreeFlight, path.depth)};
    auto const flight{scene.worldMedium.sampleFreeFlight(ray, path.throughput, u.x(), u.y())};
    path.throughput = path.throughput * flight.weight;
    intr = flight.intr;
    return flight.scatters;
}

KIRA_HOST_DEVICE KIRA_FORCEINLINE ShadowRay PathIntegrator::Impl::onMediumScatter(
    PathState &path, MediumInteraction const &intr, DirectLightSample const &light
) const noexcept {
    if (!canScatter(path) || path.throughput.hmax() == 0.0F) {
        path.active = false;
        return {};
    }

    // --------------------------------- Phase function --------------------------------
    // The phase function is isotropic, so its value is also the PDF of its samples.
    constexpr float phase{0.25F * std::numbers::inv_pi_v<float>};
    Vec3f const wi{uniformSampleSphere(path.sampler.get2D(SampleUse::Phase, path.depth))};

    // -------------------------- Light sampling contribution --------------------------
    ShadowRay shadowRay{};
    if (light.pdf > 0.0F) {
        // Phase sampling cannot reach a delta light.
        float const weight{light.delta ? 1.0F : misWeight(light.pdf, phase)};
        shadowRay.ray = light.isInfLight()
                            ? Ray{.origin = intr.position, .direction = light.wi}
                            : spawnRayTo(intr.position, Vec3f{}, light.position, light.normal);
        shadowRay.Ld = path.throughput * phase * light.radiance * (weight / light.pdf);
    }

    // ------------------------------------ Next ray -----------------------------------
    path.scatter(intr, wi, phase);
    auto footprint = path.footprint.unpack();
    footprint.propagate(intr.distance);
    footprint.setDiffuse();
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
