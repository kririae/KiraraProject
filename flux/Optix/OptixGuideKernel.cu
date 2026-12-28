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
        .maxDepth = params.integrator.maxDepth,
        .filterGlossy = params.integrator.filterGlossy,
        .bsdfDispatcher = params.bsdfDispatcher,
        .edfDispatcher = params.edfDispatcher,
    };
    auto state = flux::GuideState{sampleCameraRay(pathIndex)};
    while (state.depth < integrator.maxDepth) {
        flux::OptixContext::Impl::Hit hit;
        auto const mask{static_cast<unsigned int>(state.visibility)};
        if (!params.scene.intersect(state.ray, hit, params.shaderReorder, mask)) {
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
    auto const weight = params.batch.getSampleWeight();
    params.batch.film.accumulate<flux::AlbedoChannel>(pixel, state.albedo * weight);
    params.batch.film.accumulate<flux::NormalChannel>(pixel, state.normal * weight);
}
} // namespace

extern "C" __global__ void __miss__megakernel() {} // NOLINT

extern "C" __global__ void __raygen__guides() { // NOLINT
    std::uint32_t pathIndex{};
    while (claimCameraPath(pathIndex))
        traceGuides(pathIndex);
}
