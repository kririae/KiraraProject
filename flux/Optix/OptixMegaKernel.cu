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
[[nodiscard]] KIRA_DEVICE __forceinline__ flux::PathState
startPath(std::uint32_t pathIndex) noexcept {
    return flux::PathState::fromCameraRay(sampleCameraRay(pathIndex));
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

[[nodiscard]] KIRA_DEVICE bool
shouldSuspend(flux::PathState const &path, flux::OptixContext::Impl::Hit const &hit) noexcept {
    auto const &params{optixLaunchParams};
    if (!params.canSuspend || params.surfaceHits.next.capacity == 0 ||
        !params.integrator.canContinue(path))
        return false;

    auto const &table{params.scene.table};
    auto const &primitive{table.getPrimitive(hit.primitiveIndex)};
    if (!primitive.hasBSDF())
        return false;

    auto const type{table.getBSDF(primitive.getBSDFIndex()).type};
    return (flux::bsdfTypeBit(type) & flux::OptixLaunchParams::suspendableBSDFTypes) != 0;
}

[[nodiscard]] KIRA_DEVICE std::uint32_t
getSortKey(flux::OptixContext::Impl::Hit const &hit) noexcept {
    auto const &scene{optixLaunchParams.scene};
    auto const bsdfIndex{scene.table.getPrimitive(hit.primitiveIndex).getBSDFIndex()};
    return scene.getShaderBSDFSlot(bsdfIndex);
}

/// \brief A raygen lane and the path that it owns.
///
/// A lane owns its path until it suspends the path or commits the radiance.
class Lane {
public:
    [[nodiscard]] KIRA_DEVICE bool hasPath() const noexcept { return state_ == State::Running; }

    /// \brief Returns the index of the path in the batch.
    /// \pre hasPath()
    [[nodiscard]] KIRA_DEVICE std::uint32_t getPathIndex() const noexcept { return pathIndex_; }

    /// \brief Returns true only when the lane acquires a new camera path.
    /// A lane that already owns a path keeps it and returns false.
    [[nodiscard]] KIRA_DEVICE bool tryClaimCameraPath() noexcept {
        // The next table has room for every hit to resume, so these go before camera paths.
        if (hasPath() || mayResume())
            return false;

        if (!claimCameraPath(pathIndex_))
            return false;
        state_ = State::Running;
        return true;
    }

    /// \brief Returns false only when the lanes have claimed every hit to resume.
    [[nodiscard]] KIRA_DEVICE bool mayResume() const noexcept {
        return optixLaunchParams.canSuspend && optixLaunchParams.surfaceHits.curr.nextTicket &&
               !surfaceHitsExhausted_;
    }

    /// \brief Claims an unshaded hit and restores its path.
    /// Returns false without changing either argument when no hit remains.
    /// \pre !hasPath()
    [[nodiscard]] KIRA_DEVICE bool
    tryResume(flux::PathState &outPath, flux::OptixContext::Impl::Hit &outHit) noexcept {
        if (!mayResume())
            return false;

        auto const &curr{optixLaunchParams.surfaceHits.curr};
        auto const ticket{atomicAdd(curr.nextTicket, 1ULL)};
        if (ticket >= *curr.paths.count) {
            surfaceHitsExhausted_ = true;
            return false;
        }

        auto const slot{curr.slots ? curr.slots[ticket] : static_cast<std::uint32_t>(ticket)};
        outPath = curr.paths.load(slot, optixLaunchParams.sampler.type, pathIndex_, outHit);
        state_ = State::Running;
        return true;
    }

    /// \brief Suspends the path at its unshaded hit, and returns whether the lane may take
    /// another path.
    ///
    /// The table keeps a slot for each lane that may still own a path.
    /// \pre hasPath(). The launch meets the contract of \c surfaceHits.next.
    [[nodiscard]] KIRA_DEVICE bool
    suspend(flux::PathState const &path, flux::OptixContext::Impl::Hit const &hit) noexcept {
        auto const &next{optixLaunchParams.surfaceHits.next};
        auto const slot{next.append(pathIndex_, path, hit, getSortKey(hit))};
        state_ = State::Idle;
        return slot < next.capacity - optixGetLaunchDimensions().x;
    }

    /// \pre The lane has committed the radiance of the path.
    KIRA_DEVICE void releasePath() noexcept { state_ = State::Idle; }

private:
    // NVCC generates a slower launch when the state is a bool.
    enum class State { Idle, Running };

    State state_{State::Idle};
    bool surfaceHitsExhausted_{};
    std::uint32_t pathIndex_{};
};

/// \brief Shades the vertex \p hit of path \p pathIndex and returns its shadow request.
///
/// Reaches no traversal site, so an early return here cannot desynchronize a warp: the caller
/// traces the shadow ray either way.
[[nodiscard]] KIRA_DEVICE __forceinline__ ShadowQuery shade(
    flux::PathState &state, flux::OptixContext::Impl::Hit const &hit, std::uint32_t pathIndex
) noexcept {
    auto const sampleWeight = optixLaunchParams.batch.getSampleWeight();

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
        auto const sample = optixLaunchParams.getLaunchSample(pathIndex);
        auto const depth = optixLaunchParams.camera.getDepth(isect.position);
        optixLaunchParams.batch.film.accumulate<flux::DepthChannel>(
            sample.pixel, flux::Vec2f{depth, 1.0F} * sampleWeight
        );
        if (sample.accumSampleIndex == 0) {
            optixLaunchParams.batch.film.set<flux::ObjectIdChannel>(
                sample.pixel, primitive.objectId
            );
            optixLaunchParams.batch.film.set<flux::InstanceIdChannel>(
                sample.pixel, primitive.instanceId
            );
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
    result.sample.scatterFootprint(footprint);
    state.footprint = flux::PackedRayFootprint::pack(footprint);

    if (!candidate.valid)
        return ShadowQuery{};
    return ShadowQuery{
        .ray = directLight.isInfLight()
                   ? isect.spawnRay(directLight.wi)
                   : isect.spawnRayTo(directLight.position, directLight.normal),
        .contribution = candidate.contribution,
        .mask = static_cast<unsigned int>(flux::RayVisibility::Secondary),
    };
}

KIRA_DEVICE __forceinline__ void
accumulateRadiance(std::uint32_t pathIndex, flux::Spectrum const &radiance) noexcept {
    auto const sample = optixLaunchParams.getLaunchSample(pathIndex);
    flux::Spectrum *colorTarget{
        optixLaunchParams.batch.film.channels.get<flux::ColorChannel>().data
    };
    if (optixLaunchParams.batch.classAColor != nullptr &&
        flux::isAdaptiveClassASample(sample.accumSampleIndex))
        colorTarget = optixLaunchParams.batch.classAColor;
    if (colorTarget != nullptr) {
        flux::Spectrum const weighted{radiance * optixLaunchParams.batch.getSampleWeight()};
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
    Lane lane{};
    flux::PathState path;

    for (;;) {
        // (1) Camera
        if (lane.tryClaimCameraPath())
            path = startPath(lane.getPathIndex());

        // (2) Intersection
        bool const hadRay{lane.hasPath()};
        if (!hadRay && !lane.mayResume())
            return;

        // Lanes that can resume must reach the same traversal site as lanes tracing a ray.
        auto const ray{
            hadRay ? path.getRay() : flux::Ray{.origin = {}, .direction = {0.0F, 0.0F, 1.0F}}
        };
        flux::OptixContext::Impl::Hit hit;
        unsigned int const mask{hadRay ? static_cast<unsigned int>(path.visibility) : 0U};
        bool hitSurface{params.scene.intersect(ray, hit, params.shaderReorder, mask)};

        // (3) Suspension or miss
        if (hitSurface && shouldSuspend(path, hit)) {
            bool const mayTakePath{lane.suspend(path, hit)};
            if (!mayTakePath)
                return;
        } else if (hadRay && !hitSurface) {
            if (params.hasEnvMap)
                params.integrator.onMiss<OptixEvaluator>(path, params.scene);
            else
                params.integrator.onMiss(path);

            // A miss has no pending shadow contribution. Its lane can resume immediately.
            if (lane.mayResume()) {
                accumulateRadiance(lane.getPathIndex(), path.radiance);
                lane.releasePath();
            }
        }

        // (4) Resumption
        if (!lane.hasPath()) {
            hitSurface = lane.tryResume(path, hit);
            if (!hadRay && !hitSurface && !mayHaveCameraPath())
                return;
        }

        // (5) Shading
        ShadowQuery query{};
        if (lane.hasPath() && hitSurface)
            query = shade(path, hit, lane.getPathIndex());

        // (6) A zero mask keeps a lane that may take another path at the same traversal site as its
        // peers.
        auto const visible{params.scene.isVisible(query.ray, query.mask)};
        if (query.mask != 0U && visible)
            path.radiance = path.radiance + query.contribution;

        // (7) Completion
        if (lane.hasPath() && !path.active) {
            accumulateRadiance(lane.getPathIndex(), path.radiance);
            lane.releasePath();
        }
    }
}
