#include "flux/Integrator/PathIntegrator.h"
#include "flux/Optix/OptixContext.cuh"
#include "flux/Optix/OptixEvaluator.cuh"
#include "flux/Optix/OptixInteraction.cuh"
#include "flux/Optix/OptixLaunchParams.cuh"
#include "flux/Scene/AdaptiveSampling.h"
#include "flux/Scene/FilmImpl.h"
#include "flux/Scene/TriangleMeshImpl.h"
#include "flux/Shading/BSDFImpl.h"
#include "flux/Shading/Frame.h"

namespace {
[[nodiscard]] KIRA_DEVICE __forceinline__ flux::PathState startPath(std::uint32_t index) noexcept {
    return flux::PathState::fromCameraRay(sampleCameraRay(index));
}

/// \brief What one path vertex asks of the shadow ray.
///
/// A zero \c mask traces without visiting any instance, so a lane with no light candidate holds
/// the traversal site without contributing anything. Such a lane leaves \c ray zeroed, which
/// keeps it out of the continuation frame.
struct ShadowQuery {
    flux::Ray ray;
    flux::Spectrum contribution;
    unsigned int mask;
};

/// \brief Claims the next chunk of \p chunkSize paths for a lane whose chunk is done, and returns
/// its first path, or the path count if no chunk is left.
[[nodiscard]] KIRA_DEVICE std::uint32_t claimChunk(std::uint32_t chunkSize) noexcept {
    auto const launchSize = optixGetLaunchDimensions().x;
    auto const claimed = atomicAdd(optixLaunchParams.nextChunk, 1U);
    return optixLaunchParams.getChunkBegin(claimed, launchSize, chunkSize);
}

[[nodiscard]] KIRA_DEVICE __noinline__ std::uint32_t getFirstActivePath() noexcept {
    return optixLaunchParams.getActivePathIndex(optixGetLaunchIndex().x);
}

/// \brief Claims the next compacted active path and returns its full launch path index, or
/// \c pathCount if no active path is left.
///
/// \pre \c activePixels is non-null and \c activePixelCount is nonzero.
/// \pre The launch dimension is at most \c activePathCount.
[[nodiscard]] KIRA_DEVICE __noinline__ std::uint32_t claimActivePath() noexcept {
    std::uint32_t const launchSize{optixGetLaunchDimensions().x};
    std::uint32_t const claimed{atomicAdd(optixLaunchParams.nextChunk, 1U)};
    std::uint32_t const remaining{optixLaunchParams.activePathCount - launchSize};
    return claimed < remaining ? optixLaunchParams.getActivePathIndex(launchSize + claimed)
                               : optixLaunchParams.pathCount;
}

/// \brief Shades the vertex \p hit of path \p index and returns its shadow request.
///
/// Reaches no traversal site, so an early return here cannot desynchronize a warp: the caller
/// traces the shadow ray either way.
[[nodiscard]] KIRA_DEVICE __forceinline__ ShadowQuery shade(
    flux::PathState &state, flux::OptixContext::Impl::Hit const &hit, std::uint32_t index
) noexcept {
    auto const sampleWeight = optixLaunchParams.getSampleWeight();

    // NVCC generates a faster path when the unpacked footprint stays in this scope.
    auto const &isect = optixLaunchParams.scene.makeSurfaceInteraction(state.getRay(), hit);
    auto footprint = state.footprint.unpack();
    footprint.propagate(hit.preliminary.distance);

    auto const &primitive = optixLaunchParams.scene.table.getPrimitive(isect.primitiveIndex);
    auto const isPrimary = state.depth == 0;
    auto const wo = -state.rayDirection;
    optixLaunchParams.integrator.onEmitterHit<OptixEvaluator>(
        state, optixLaunchParams.scene, optixLaunchParams.edfDispatcher, primitive, isect, wo
    );
    if (isPrimary) {
        auto const pixel = optixLaunchParams.getLaunchSample(index).pixel;
        auto const depth = optixLaunchParams.camera.getDepth(isect.position);
        optixLaunchParams.film.accumulate<flux::DepthChannel>(
            pixel, flux::Vec2f{depth, 1.0F} * sampleWeight
        );
        if (optixLaunchParams.accumulatedSamples == 0 &&
            index < optixLaunchParams.film.width * optixLaunchParams.film.height) {
            optixLaunchParams.film.set<flux::ObjectIdChannel>(pixel, primitive.objectId);
            optixLaunchParams.film.set<flux::InstanceIdChannel>(pixel, primitive.instanceId);
        }
    }
    if (!primitive.hasBSDF() || !optixLaunchParams.integrator.canContinue(state)) {
        optixLaunchParams.integrator.onSurfaceHit(state);
        return ShadowQuery{};
    }

    auto const directLight = optixLaunchParams.integrator.sampleDirectLight<OptixEvaluator>(
        state, optixLaunchParams.scene, optixLaunchParams.edfDispatcher,
        {.position = isect.position, .normal = isect.geometricNormal}, optixLaunchParams.hasEnvMap
    );

    auto const frame = flux::Frame{isect.shadingNormal};
    auto const localWo = frame.toLocal(wo);
    auto const localLightWi = frame.toLocal(directLight.wi);

    // Split the sample before the BSDF dispatch. NVCC generates a much slower launch when the
    // direction is built in the dispatched call's arguments.
    auto const u = state.sampler.get3D(flux::SampleUse::Bsdf, state.depth);
    auto const uLobe = u.x();
    auto const uDirection = flux::Vec2f{u.y(), u.z()};
    auto const &bsdf = optixLaunchParams.scene.table.getBSDF(primitive.getBSDFIndex());
    auto const ctx = flux::makeShadingContext(
        isect, state.rayDirection, footprint,
        state.regularization.computeMinMicrofacetAlpha(optixLaunchParams.integrator.filterGlossy)
    );
    auto const result = optixLaunchParams.bsdfDispatcher.execute<OptixEvaluator>(
        bsdf, ctx, localWo, localLightWi, directLight.pdf > 0.0F, uLobe, uDirection
    );

    auto const candidate = optixLaunchParams.integrator.makeDirectLightCandidate(
        state.throughput, directLight, result.evaluation
    );
    optixLaunchParams.integrator.onSurfaceHit(
        state, isect, frame.toWorld(result.sample.wi), result.sample
    );
    if (state.active) {
        result.sample.scatterFootprint(footprint);
        state.footprint = flux::PackedRayFootprint::pack(footprint);
    }

    if (!candidate.valid)
        return ShadowQuery{};
    return ShadowQuery{
        .ray = directLight.type == flux::LightType::EnvMap
                   ? isect.spawnRay(directLight.wi)
                   : isect.spawnRayTo(directLight.position, directLight.normal),
        .contribution = candidate.contribution,
        .mask = 255U,
    };
}

/// \brief Advances \p state by one path vertex.
///
/// Owns both traversal sites and reaches them in the same order on every lane, so a warp
/// suspends and resumes together no matter which path each lane carries.
KIRA_DEVICE __forceinline__ void step(flux::PathState &state, std::uint32_t index) noexcept {
    auto query = ShadowQuery{};
    flux::OptixContext::Impl::Hit hit;
    auto const ray = state.getRay();

    if (optixLaunchParams.scene.intersect(ray, hit, optixLaunchParams.shaderReorder))
        query = shade(state, hit, index);
    else if (optixLaunchParams.hasEnvMap)
        optixLaunchParams.integrator.onMiss<OptixEvaluator>(state, optixLaunchParams.scene);
    else
        optixLaunchParams.integrator.onMiss(state);

    // The one shadow traversal, kept outside shade so no early return there can skip it. A lane
    // that skipped it would suspend at the next extension traversal instead and resume in a
    // different continuation from the rest of its warp, with nothing to merge the two groups
    // again.
    auto const visible = optixLaunchParams.scene.isVisible(query.ray, query.mask);
    if (query.mask != 0U && visible)
        state.radiance = state.radiance + query.contribution;
}

///
KIRA_DEVICE __forceinline__ void
accumulateRadiance(std::uint32_t pathIndex, flux::Spectrum const &radiance) noexcept {
    auto const sample = optixLaunchParams.getLaunchSample(pathIndex);
    flux::Spectrum *colorTarget{optixLaunchParams.film.channels.get<flux::ColorChannel>().data};
    if (optixLaunchParams.classAColor != nullptr &&
        flux::isAdaptiveClassASample(sample.accumulatedSampleIndex))
        colorTarget = optixLaunchParams.classAColor;
    if (colorTarget != nullptr) {
        flux::Spectrum const weighted{radiance * optixLaunchParams.getSampleWeight()};
        flux::Spectrum &destination{colorTarget[sample.pixelIndex]};
        atomicAdd(&destination[0], weighted.x());
        atomicAdd(&destination[1], weighted.y());
        atomicAdd(&destination[2], weighted.z());
    }
}

} // namespace

extern "C" __global__ void __miss__megakernel() {} // NOLINT

extern "C" __global__ void __raygen__megakernel() { // NOLINT
    auto const chunkSize = std::min(optixLaunchParams.chunkSize, optixLaunchParams.pathCount);
    std::uint32_t index{
        optixLaunchParams.activePixels != nullptr ? getFirstActivePath()
                                                  : optixGetLaunchIndex().x * chunkSize
    };
    while (index < optixLaunchParams.pathCount) {
        // (1)
        auto state = startPath(index);
        do
            step(state, index);
        while (state.active);

        // (2)
        accumulateRadiance(index, state.radiance);

        // (3)
        if (optixLaunchParams.activePixels != nullptr)
            index = claimActivePath();
        else if (++index % chunkSize == 0)
            index = claimChunk(chunkSize);
    }
}
