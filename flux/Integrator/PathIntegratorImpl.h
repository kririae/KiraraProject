#pragma once

#include "flux/Integrator/PathIntegrator.h"
#include "flux/Scene/EnvMapLightImpl.h"
#include "flux/Scene/LightSampling.h"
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

template <typename Evaluator, typename Scene, typename Hit>
KIRA_HOST_DEVICE KIRA_FORCEINLINE ShadowRay PathIntegrator::Impl::onSurfaceHit(
    PathState &path, Scene const &scene, BSDF::Dispatcher const &bsdfDispatcher,
    EDF::Dispatcher const &edfDispatcher, Hit const &hit
) const noexcept {
    auto const &intr = scene.makeSurfaceInteraction(path.getRay(), hit);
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

    // --------------------------------- Light sampling --------------------------------
    Vec3f const u{path.sampler.get3D(SampleUse::Light, path.depth)};
    float const uSelect{u.x()};
    Vec2f const uLight{u.y(), u.z()};
    auto const light{sampleDirectLight<Evaluator>(
        scene, edfDispatcher, {.position = intr.position, .normal = intr.geometricNormal}, uSelect,
        uLight
    )};

    // -------------------------- BSDF evaluation and sampling -------------------------
    // Split the sample before the BSDF dispatch. NVCC generates a much slower launch when the
    // direction is built in the dispatched call's arguments.
    Vec3f const uBSDF{path.sampler.get3D(SampleUse::Bsdf, path.depth)};
    float const uLobe{uBSDF.x()};
    Vec2f const uDirection{uBSDF.y(), uBSDF.z()};

    // NVCC generates a faster path when the unpacked footprint stays in this scope.
    auto footprint = path.footprint.unpack();
    footprint.propagate(hit.preliminary.distance);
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
        shadowRay.Ld = path.throughput * bsdfEval.value * light.radiance * (weight / light.pdf);
        shadowRay.ray = light.isInfLight() ? intr.spawnRay(light.wi)
                                           : intr.spawnRayTo(light.position, light.normal);
    }

    // ------------------------------------ Next ray -----------------------------------
    path.scatter(intr, frame.toWorld(bsdfSample.wi), bsdfSample);
    bsdfSample.scatterFootprint(footprint);
    path.footprint = PackedRayFootprint::pack(footprint);

    // ------------------------------- Stopping criterion ------------------------------
    // Refraction divides the throughput by the squared relative IOR. Survival ignores that factor.
    float const continueProb{path.throughput.hmax() * path.eta * path.eta};
    if (bsdfSample.pdf <= 0.0F || path.throughput.hmax() == 0.0F) {
        path.active = false;
    } else if (path.depth >= rrDepth && continueProb < 1.0F) {
        if (path.sampler.get1D(SampleUse::Terminate, path.depth) >= continueProb)
            path.active = false;
        else
            path.throughput = path.throughput / continueProb;
    }
    return shadowRay;
}
} // namespace flux
