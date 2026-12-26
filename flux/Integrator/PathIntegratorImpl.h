#pragma once

#include "flux/Integrator/PathIntegrator.h"
#include "flux/Scene/LightSamplingImpl.h"
#include "flux/Scene/SceneTable.h"
#include "flux/Shading/BSDFImpl.h"
#include "flux/Shading/Frame.h"

namespace flux {
template <typename Evaluator, typename Scene>
KIRA_HOST_DEVICE void
PathIntegrator::Impl::onMiss(PathState &path, Scene const &scene, bool hasEnvMap) const noexcept {
    path.active = false;
    if (!hasEnvMap || path.depth >= maxDepth)
        return;

    auto const &envMap{*scene.lightSampler.table.envMap};
    bool const usesMis{path.depth > 0 && !path.prevBSDFDelta};

    // Under MIS, both strategies read the unfiltered map.
    float const angle{usesMis ? 0.0F : path.footprint.unpack().angle()};
    Spectrum const radiance{envMap.template eval<Evaluator>(path.rayDirection, angle)};

    float weight{1.0F};
    if (usesMis) {
        float const selectPmf{
            scene.lightSampler.pmf(path.prevLightCtx, {.type = LightType::EnvMap, .index = 0})
        };
        weight = misWeight(path.prevBSDFPdf, selectPmf * envMap.pdf(path.rayDirection));
    }

    path.radiance = path.radiance + path.throughput * radiance * weight;
}

template <typename Evaluator, typename Scene, typename Hit>
KIRA_HOST_DEVICE KIRA_FORCEINLINE Spectrum PathIntegrator::Impl::onSurfaceHit(
    PathState &path, Scene const &scene, Hit const &hit, BSDF::Dispatcher const &bsdfDispatcher,
    EDF::Dispatcher const &edfDispatcher, bool hasEnvMap, Ray &shadowRay
) const noexcept {
    // NVCC generates a faster path when the unpacked footprint stays in this scope.
    auto const &isect = scene.makeSurfaceInteraction(path.getRay(), hit);
    auto footprint = path.footprint.unpack();
    footprint.propagate(hit.preliminary.distance);

    auto const &primitive{scene.table.getPrimitive(isect.primitiveIndex)};
    Vec3f const wo{-path.rayDirection};

    // -------------------------------- Direct emission --------------------------------
    if (primitive.hasEDF() && path.depth < maxDepth) {
        // Light sampling cannot produce a camera ray or a delta direction.
        float weight{1.0F};
        if (path.depth > 0 && !path.prevBSDFDelta)
            weight = misWeight(path.prevBSDFPdf, scene.pdfDirectLight(path.prevLightCtx, isect));

        // A shader EDF evaluates with zero texture derivatives.
        auto const radiance{edfDispatcher.evaluate<Evaluator>(
            scene.table.getEDF(primitive.getEDFIndex()), isect, wo
        )};
        path.radiance = path.radiance + path.throughput * radiance * weight;
    }

    // A surface without a BSDF, and the last vertex, do not scatter.
    if (!primitive.hasBSDF() || !canContinue(path)) {
        path.active = false;
        return {};
    }

    // --------------------------------- Light sampling --------------------------------
    LightSamplingContext const lightCtx{
        .position = isect.position, .normal = isect.geometricNormal
    };
    auto const uLight{path.sampler.get3D(SampleUse::Light, path.depth)};
    DirectLightSample const lightSample{sampleDirectLight<Evaluator>(
        scene, edfDispatcher, lightCtx, uLight.x(), {uLight.y(), uLight.z()}, hasEnvMap
    )};

    // -------------------------- BSDF evaluation and sampling -------------------------
    Frame const frame{isect.shadingNormal};
    auto const localWo = frame.toLocal(wo);
    auto const localLightWi = frame.toLocal(lightSample.wi);

    // Split the sample before the BSDF dispatch. NVCC generates a much slower launch when the
    // direction is built in the dispatched call's arguments.
    auto const uBsdf = path.sampler.get3D(SampleUse::Bsdf, path.depth);
    auto const uLobe = uBsdf.x();
    auto const uDirection = Vec2f{uBsdf.y(), uBsdf.z()};
    auto const &bsdf = scene.table.getBSDF(primitive.getBSDFIndex());
    auto const shadingCtx = makeShadingContext(
        isect, path.rayDirection, footprint,
        path.regularization.computeMinMicrofacetAlpha(filterGlossy)
    );
    auto const result = bsdfDispatcher.execute<Evaluator>(
        bsdf, shadingCtx, localWo, localLightWi, lightSample.pdf > 0.0F, uLobe, uDirection
    );
    auto const &[bsdfEval, bsdfSample] = result;

    // -------------------------- Light sampling contribution --------------------------
    Spectrum Ld{};
    if (lightSample.pdf > 0.0F && bsdfEval.value.norm2() != 0.0F) {
        // BSDF sampling cannot reach a delta light.
        float const weight{lightSample.delta ? 1.0F : misWeight(lightSample.pdf, bsdfEval.pdf)};

        Ld = path.throughput * bsdfEval.value * lightSample.radiance * (weight / lightSample.pdf);
        shadowRay = lightSample.type == LightType::EnvMap
                        ? isect.spawnRay(lightSample.wi)
                        : isect.spawnRayTo(lightSample.position, lightSample.normal);
    }

    // ------------------------------------ Next ray -----------------------------------
    // The path takes the state of this vertex even if the sample ends it.
    path.rayDirection = frame.toWorld(bsdfSample.wi);
    path.prevLightCtx = lightCtx;
    path.prevBSDFPdf = bsdfSample.pdf;
    path.prevBSDFDelta = bsdfSample.isDelta();
    path.regularization.update(bsdfSample);
    path.throughput = path.throughput * bsdfSample.weight;
    path.eta *= bsdfSample.eta;
    ++path.depth;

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

    bsdfSample.scatterFootprint(footprint);
    path.footprint = PackedRayFootprint::pack(footprint);
    return Ld;
}
} // namespace flux
