#include "flux/Integrator/GuideIntegrator.h"
#include "flux/Optix/OptixContext.cuh"
#include "flux/Optix/OptixEvaluator.cuh"
#include "flux/Optix/OptixLaunchParams.cuh"
#include "flux/Scene/FilmImpl.h"
#include "flux/Scene/TriangleMeshImpl.h"

namespace {
KIRA_DEVICE __forceinline__ void traceGuides(std::uint32_t pathIndex) noexcept {
    auto const &params = optixLaunchParams;
    auto const integrator = flux::GuideIntegrator{
        .maxDepth = params.guideMaxDepth,
        .filterGlossy = params.integrator.filterGlossy,
        .bsdfDispatcher = params.bsdfDispatcher,
        .edfDispatcher = params.edfDispatcher,
    };

    flux::Sampler::Impl sampler;
    auto const cameraRay = sampleCameraRay(pathIndex, sampler);

    auto state = flux::GuideState{cameraRay, sampler};
    while (state.depth < integrator.maxDepth) {
        flux::OptixContext::Impl::Hit hit;
        if (!params.scene.intersect(state.ray, hit, params.shaderReorder)) {
            integrator.onMiss<OptixEvaluator>(state, params.scene.lightSampler.table.envMap);
            break;
        }

        auto const &isect = params.scene.makeSurfaceInteraction(state.ray, hit);
        if (!integrator.onSurfaceHit<OptixEvaluator>(
                state, params.scene.table, isect, hit.preliminary.distance
            ))
            break;
    }

    auto const pixel = params.getLaunchSample(pathIndex).pixel;
    auto const sampleWeight = params.getSampleWeight();
    params.film.accumulate<flux::AlbedoChannel>(pixel, state.albedo * sampleWeight);
    params.film.accumulate<flux::NormalChannel>(pixel, state.normal * sampleWeight);
}
} // namespace

extern "C" __global__ void __miss__megakernel() {} // NOLINT

extern "C" __global__ void __raygen__guides() { // NOLINT
    for (std::uint64_t slot = optixGetLaunchIndex().x; slot < optixLaunchParams.activePathCount;
         slot += optixGetLaunchDimensions().x) {
        auto const activeIndex = static_cast<std::uint32_t>(slot);
        auto const pathIndex = optixLaunchParams.activePixels
                                   ? optixLaunchParams.getActivePathIndex(activeIndex)
                                   : activeIndex;
        traceGuides(pathIndex);
    }
}
