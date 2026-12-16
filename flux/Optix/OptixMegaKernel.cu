#include "flux/Integrator/PathIntegrator.h"
#include "flux/Optix/OptixContext.cuh"
#include "flux/Optix/OptixEvaluator.cuh"
#include "flux/Optix/OptixInteraction.cuh"
#include "flux/Optix/OptixLaunchParams.cuh"
#include "flux/Optix/OptixPathTable.cuh"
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

[[nodiscard]] KIRA_DEVICE std::uint32_t
getSortKey(flux::OptixContext::Impl::Hit const &hit) noexcept {
    auto const &scene{optixLaunchParams.scene};
    auto const bsdfIndex{scene.table.getPrimitive(hit.primitiveIndex).getBSDFIndex()};
    return scene.table.getBSDF(bsdfIndex).type == flux::BSDFType::Shader
               ? scene.getShaderBSDFSlot(bsdfIndex) + 1U
               : 0U;
}

[[nodiscard]] KIRA_DEVICE bool hasShaderBSDFs() noexcept {
    return (optixLaunchParams.bsdfDispatcher.types & flux::bsdfTypeBit(flux::BSDFType::Shader)) !=
           0;
}

/// \brief Tracks which path a raygen lane owns.
///
/// A lane owns its path until it publishes the unshaded hit or commits the radiance.
/// A retired lane cannot claim another path.
class PathScheduler {
public:
    enum class Phase { Initial, Running, Idle, Retired };

    /// \brief Returns true only when the lane acquires a new camera path.
    /// A lane that already owns a path keeps it and returns false.
    [[nodiscard]] KIRA_DEVICE bool tryClaimCameraPath() noexcept {
        auto const &params{optixLaunchParams};
        if (hasPath() || phase_ == Phase::Retired)
            return false;

        if (hasShaderBSDFs() && params.nextCameraPath) {
            // Retiring all lanes takes a full table. Until every input hit has an owner,
            // the claimed hits alone cannot fill it.
            if (canResume())
                return false;

            auto const ticket{atomicAdd(params.nextCameraPath, 1ULL)};
            if (ticket >= params.activePathCount)
                return false;

            auto const slot{static_cast<std::uint32_t>(ticket)};
            pathIndex_ = params.activePixels ? params.getActivePathIndex(slot) : slot;
            phase_ = Phase::Running;
            return true;
        }

        if (!params.nextChunk)
            return false;

        auto const chunkSize{std::min(params.chunkSize, params.pathCount)};

        if (phase_ == Phase::Initial) {
            auto const lane{optixGetLaunchIndex().x};
            pathIndex_ = params.activePixels ? params.getActivePathIndex(lane) : lane * chunkSize;
        } else if (!params.activePixels && (pathIndex_ + 1U) % chunkSize != 0) {
            if (pathIndex_ + 1U == params.pathCount)
                return false;
            ++pathIndex_;
        } else {
            auto const width{optixGetLaunchDimensions().x};
            auto const ticket{atomicAdd(params.nextChunk, 1U)};
            if (ticket >= params.chunkCount - width)
                return false;
            pathIndex_ = params.activePixels ? params.getActivePathIndex(width + ticket)
                                             : params.getChunkBegin(ticket, width, chunkSize);
        }

        phase_ = Phase::Running;
        return true;
    }

    /// \brief Publishes the current path and its unshaded hit and returns the lane's new phase.
    ///
    /// A full batch fits even if every path suspends. In a smaller table each lane
    /// keeps one slot in reserve and can refill only while there are spare slots.
    /// \pre The lane owns the path. The cleared table has at least one slot per launch lane.
    [[nodiscard]] KIRA_DEVICE Phase
    suspend(flux::PathState const &path, flux::OptixContext::Impl::Hit const &hit) noexcept {
        auto const &params{optixLaunchParams};
        auto const &output{params.suspendedPaths};
        auto const ticket{output.append(pathIndex_, path, hit)};
        if (params.outputKeys)
            params.outputKeys[ticket] = getSortKey(hit);

        auto const spare{output.capacity - optixGetLaunchDimensions().x};
        bool const canRefill{output.capacity >= params.activePathCount || ticket < spare};
        phase_ = canRefill ? Phase::Idle : Phase::Retired;
        return phase_;
    }

    [[nodiscard]] KIRA_DEVICE bool canResume() const noexcept {
        return hasShaderBSDFs() && optixLaunchParams.nextInputSlot && !inputExhausted_;
    }

    /// \brief Claims an unshaded hit for a free lane and restores its path.
    /// Returns false without changing either output when no input remains.
    /// \pre The lane is neither running nor retired.
    [[nodiscard]] KIRA_DEVICE bool
    tryResume(flux::PathState &outPath, flux::OptixContext::Impl::Hit &outHit) noexcept {
        auto const &params{optixLaunchParams};
        if (!canResume())
            return false;

        auto const &input{params.pathsToResume};
        auto const ticket{atomicAdd(params.nextInputSlot, 1ULL)};
        if (ticket >= *input.count) {
            inputExhausted_ = true;
            return false;
        }

        auto const index{static_cast<std::uint32_t>(ticket)};
        auto const slot{params.inputOrder ? params.inputOrder[index] : index};
        outPath = input.load(slot, params.sampler.type, pathIndex_, outHit);
        phase_ = Phase::Running;
        return true;
    }

    [[nodiscard]] KIRA_DEVICE bool hasPath() const noexcept { return phase_ == Phase::Running; }

    /// \brief Returns the full launch index of the current path.
    /// \pre hasPath()
    [[nodiscard]] KIRA_DEVICE std::uint32_t getPathIndex() const noexcept { return pathIndex_; }

    /// \pre The lane has committed the current path's radiance.
    KIRA_DEVICE void releasePath() noexcept { phase_ = Phase::Idle; }

private:
    Phase phase_{Phase::Initial};
    bool inputExhausted_{};
    std::uint32_t pathIndex_{};
};

[[nodiscard]] KIRA_DEVICE __forceinline__ bool
shouldSuspend(flux::OptixContext::Impl::Hit const &hit) noexcept {
    auto const &params{optixLaunchParams};
    auto const &output{params.suspendedPaths};
    if (!hasShaderBSDFs())
        return false;
    if (!output.count || output.capacity < optixGetLaunchDimensions().x)
        return false;
    // A retiring lane cannot leave an unfinished camera chunk behind.
    if (params.nextChunk && !params.activePixels && params.chunkSize != 1U &&
        output.capacity < params.activePathCount)
        return false;

    return params.scene.table.getPrimitive(hit.primitiveIndex).hasBSDF();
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
    auto const &params{optixLaunchParams};
    PathScheduler scheduler{};
    flux::PathState path;

    for (;;) {
        // (1) Camera
        if (scheduler.tryClaimCameraPath())
            path = startPath(scheduler.getPathIndex());

        // (2) Intersection
        bool const hadRay{scheduler.hasPath()};
        if (!hadRay && !scheduler.canResume())
            return;

        // Lanes that can resume must reach the same traversal site as lanes tracing a ray.
        auto const ray{
            hadRay ? path.getRay() : flux::Ray{.origin = {}, .direction = {0.0F, 0.0F, 1.0F}}
        };
        flux::OptixContext::Impl::Hit hit;
        bool hitSurface{params.scene.intersect(ray, hit, params.shaderReorder, hadRay ? 255U : 0U)};

        // (3) Suspension or miss
        if (hitSurface && shouldSuspend(hit)) {
            if (scheduler.suspend(path, hit) == PathScheduler::Phase::Retired)
                return;
        } else if (hadRay && !hitSurface) {
            if (params.hasEnvMap)
                params.integrator.onMiss<OptixEvaluator>(path, params.scene);
            else
                params.integrator.onMiss(path);

            // A miss has no pending shadow contribution. Its lane can resume immediately.
            if (params.nextInputSlot) {
                accumulateRadiance(scheduler.getPathIndex(), path.radiance);
                scheduler.releasePath();
            }
        }

        // (4) Resumption
        if (!scheduler.hasPath()) {
            hitSurface = scheduler.tryResume(path, hit);
            if (!hadRay && !hitSurface && !params.nextCameraPath)
                return;
        }

        // (5) Shading
        ShadowQuery query{};
        if (scheduler.hasPath() && hitSurface)
            query = shade(path, hit, scheduler.getPathIndex());

        // (6) A zero mask keeps a lane that can refill at the same traversal site as its peers.
        auto const visible{params.scene.isVisible(query.ray, query.mask)};
        if (query.mask != 0U && visible)
            path.radiance = path.radiance + query.contribution;

        // (7) Completion
        if (scheduler.hasPath() && !path.active) {
            accumulateRadiance(scheduler.getPathIndex(), path.radiance);
            scheduler.releasePath();
        }
    }
}
