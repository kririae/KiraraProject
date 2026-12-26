#include "flux/Integrator/PathIntegratorImpl.h"
#include "flux/Optix/OptixContext.cuh"
#include "flux/Optix/OptixEvaluator.cuh"
#include "flux/Optix/OptixInteraction.cuh"
#include "flux/Optix/OptixLaunchParams.cuh"
#include "flux/Optix/OptixPathTable.cuh"
#include "flux/Scene/AdaptiveSampling.h"
#include "flux/Scene/FilmImpl.h"
#include "flux/Scene/TriangleMeshImpl.h"

namespace {
[[nodiscard]] KIRA_DEVICE __forceinline__ flux::PathState startPath(std::uint32_t index) noexcept {
    flux::Sampler::Impl sampler;
    auto const cameraRay{sampleCameraRay(index, sampler)};
    return flux::PathState::fromCameraRay(cameraRay, sampler);
}

[[nodiscard]] KIRA_DEVICE bool
shouldSuspend(flux::PathState const &path, flux::OptixContext::Impl::Hit const &hit) noexcept {
    auto const &params{optixLaunchParams};
    if (!params.canSuspend || !params.suspendedPaths.count || !params.integrator.canContinue(path))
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

        if (params.canSuspend && params.nextCameraPath) {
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
            pathIndex_ = params.getCameraPathIndex(params.activePixels ? lane : lane * chunkSize);
        } else if (!params.activePixels && (pathIndex_ + 1U) % chunkSize != 0) {
            if (pathIndex_ + 1U == params.pathCount)
                return false;
            ++pathIndex_;
        } else {
            auto const width{optixGetLaunchDimensions().x};
            auto const ticket{atomicAdd(params.nextChunk, 1U)};
            if (ticket >= params.chunkCount - width)
                return false;
            pathIndex_ = params.getCameraPathIndex(
                params.activePixels ? width + ticket
                                    : params.getChunkBegin(ticket, width, chunkSize)
            );
        }

        phase_ = Phase::Running;
        return true;
    }

    /// \brief Publishes the current path and its unshaded hit and returns the lane's new phase.
    ///
    /// A full batch fits even if every path suspends. In a smaller table each lane
    /// keeps one slot in reserve and can refill only while there are spare slots.
    /// \pre The lane owns the path. The launch meets the contract of \c suspendedPaths.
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
        return optixLaunchParams.canSuspend && optixLaunchParams.nextInputSlot && !inputExhausted_;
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

/// \brief Writes the depth and the IDs of the surface that the camera ray of a path hits.
KIRA_DEVICE __forceinline__ void writeFirstHit(
    std::uint32_t pathIndex, flux::Ray const &ray, flux::OptixContext::Impl::Hit const &hit
) noexcept {
    auto const &params{optixLaunchParams};
    auto const pixel{params.getLaunchSample(pathIndex).pixel};
    auto const depth{params.camera.getDepth(ray(hit.preliminary.distance))};
    params.film.accumulate<flux::DepthChannel>(
        pixel, flux::Vec2f{depth, 1.0F} * params.getSampleWeight()
    );

    if (params.accumulatedSamples == 0 && pathIndex < params.film.width * params.film.height) {
        auto const &primitive{params.scene.table.getPrimitive(hit.primitiveIndex)};
        params.film.set<flux::ObjectIdChannel>(pixel, primitive.objectId);
        params.film.set<flux::InstanceIdChannel>(pixel, primitive.instanceId);
    }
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

        if (hitSurface && path.depth == 0)
            writeFirstHit(scheduler.getPathIndex(), ray, hit);

        // (3) Suspension or miss
        if (hitSurface && shouldSuspend(path, hit)) {
            if (scheduler.suspend(path, hit) == PathScheduler::Phase::Retired)
                return;
        } else if (hadRay && !hitSurface) {
            params.integrator.onMiss<OptixEvaluator>(path, params.scene, params.hasEnvMap);

            // A miss has no pending shadow contribution. Its lane can resume immediately.
            if (scheduler.canResume()) {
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
        flux::Ray shadowRay{};
        flux::Spectrum Ld{};
        if (scheduler.hasPath() && hitSurface)
            Ld = params.integrator.onSurfaceHit<OptixEvaluator>(
                path, params.scene, hit, params.bsdfDispatcher, params.edfDispatcher,
                params.hasEnvMap, shadowRay
            );

        // (6) A zero mask keeps a lane that can refill at the same traversal site as its peers.
        bool const hasShadowRay{Ld.hmax() != 0.0F};
        auto const visible{params.scene.isVisible(shadowRay, hasShadowRay ? 255U : 0U)};
        if (hasShadowRay && visible)
            path.radiance = path.radiance + Ld;

        // (7) Completion
        if (scheduler.hasPath() && !path.active) {
            accumulateRadiance(scheduler.getPathIndex(), path.radiance);
            scheduler.releasePath();
        }
    }
}
