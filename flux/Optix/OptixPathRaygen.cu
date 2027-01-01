#include "flux/Integrator/PathIntegratorImpl.h"
#include "flux/Optix/OptixContext.cuh"
#include "flux/Optix/OptixEvaluator.cuh"
#include "flux/Optix/OptixInteraction.cuh"
#include "flux/Optix/OptixLaunchParams.cuh"
#include "flux/Optix/OptixPathTable.cuh"
#include "flux/Scene/AdaptiveSampling.h"
#include "flux/Scene/FilmImpl.h"
#include "flux/Scene/LightSampling.h"
#include "flux/Scene/TriangleMeshImpl.h"

namespace {
[[nodiscard]] KIRA_DEVICE bool
shouldSuspend(flux::PathState const &path, flux::OptixContext::Impl::Hit const &hit) noexcept {
    auto const &params{optixLaunchParams};
    if (!params.canSuspend || params.surfaceHits.next.capacity == 0)
        return false;

    auto const &table{params.scene.table};
    auto const &primitive{table.getPrimitive(hit.primitiveIndex)};
    if (!params.integrator.canScatter(path, primitive))
        return false;

    auto const type{table.getBSDF(primitive.bsdfIndex).type};
    return (flux::bsdfTypeBit(type) & flux::OptixLaunchParams::suspendableBSDFTypes) != 0;
}

[[nodiscard]] KIRA_DEVICE std::uint32_t
getSortKey(flux::OptixContext::Impl::Hit const &hit) noexcept {
    auto const &scene{optixLaunchParams.scene};
    auto const bsdfIndex{scene.table.getPrimitive(hit.primitiveIndex).bsdfIndex};
    return scene.getShaderBSDFSlot(bsdfIndex);
}

[[nodiscard]] KIRA_DEVICE std::uint32_t getFilmPixelCount() noexcept {
    auto const &film{optixLaunchParams.batch.film};
    return film.width * film.height;
}

KIRA_DEVICE __forceinline__ void
accumRadiance(flux::OptixPathIndex pathIndex, flux::Spectrum const &radiance) noexcept {
    auto const sample = optixLaunchParams.getPathSample(pathIndex);
    flux::Spectrum *colorTarget{
        optixLaunchParams.batch.film.channels.get<flux::ColorChannel>().data
    };
    // Class A holds the color of its samples, and the film that of the others.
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

/// \brief A raygen lane and the path that it owns.
///
/// A lane owns its path until it suspends the path or commits the radiance.
class Lane {
public:
    [[nodiscard]] KIRA_DEVICE bool hasPath() const noexcept { return state_ == State::Running; }

    /// \brief Returns the index of the path in the batch.
    /// \pre hasPath()
    [[nodiscard]] KIRA_DEVICE flux::OptixPathIndex getPathIndex() const noexcept {
        return pathIndex_;
    }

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
        std::uint32_t pathIndex;
        outPath = curr.paths.load(slot, optixLaunchParams.sampler.type, pathIndex, outHit);
        pathIndex_ = flux::OptixPathIndex::unpack(pathIndex, getFilmPixelCount());
        state_ = State::Running;
        return true;
    }

    /// \brief Suspends the path at its unshaded hit, and returns whether the lane may take
    /// another path.
    /// \pre hasPath(). The launch meets the contract of \c surfaceHits.next.
    [[nodiscard]] KIRA_DEVICE bool
    suspend(flux::PathState const &path, flux::OptixContext::Impl::Hit const &hit) noexcept {
        auto const &next{optixLaunchParams.surfaceHits.next};
        auto const slot{
            next.append(pathIndex_.pack(getFilmPixelCount()), path, hit, getSortKey(hit))
        };
        state_ = State::Idle;

        // The table keeps a slot for each lane that may still own a path.
        return slot < next.capacity - optixGetLaunchDimensions().x;
    }

    /// \brief Ends the path, and adds its \p radiance to the film.
    /// \pre hasPath()
    KIRA_DEVICE __forceinline__ void commit(flux::Spectrum const &radiance) noexcept {
        accumRadiance(pathIndex_, radiance);
        state_ = State::Idle;
    }

private:
    // NVCC generates a slower launch when the state is a bool.
    enum class State { Idle, Running };

    State state_{State::Idle};
    bool surfaceHitsExhausted_{};
    flux::OptixPathIndex pathIndex_{};
};

KIRA_DEVICE __forceinline__ void accumDepth(flux::OptixPathIndex pathIndex, float depth) noexcept {
    auto const &batch{optixLaunchParams.batch};
    batch.film.accumulate<flux::DepthChannel>(
        optixLaunchParams.getPathSample(pathIndex).pixel,
        flux::Vec2f{depth, 1.0F} * batch.getSampleWeight()
    );
}

/// \brief Sets the IDs of a pixel. Only the first path of the pixel has an effect.
KIRA_DEVICE __forceinline__ void
setIds(flux::OptixPathIndex pathIndex, flux::Primitive::Impl const &primitive) noexcept {
    auto const sample = optixLaunchParams.getPathSample(pathIndex);
    if (sample.accumSampleIndex != 0)
        return;

    auto const &film{optixLaunchParams.batch.film};
    film.set<flux::ObjectIdChannel>(sample.pixel, primitive.objectId);
    film.set<flux::InstanceIdChannel>(sample.pixel, primitive.instanceId);
}
} // namespace

extern "C" __global__ void __miss__empty() {} // NOLINT

extern "C" __global__ void __raygen__path() { // NOLINT
    auto const &params{optixLaunchParams};
    Lane lane{};
    flux::PathState path;

    // Every lane reaches the same two traversals in an iteration. A lane without a ray traces with
    // a zero mask.
    for (;;) {
        // (1) Camera
        if (lane.tryClaimCameraPath())
            path = startPath<flux::PathState>(lane.getPathIndex());

        // (2) Intersection
        bool const hasRay{lane.hasPath()};
        if (!hasRay && !lane.mayResume())
            return;

        auto ray{hasRay ? path.getRay() : flux::Ray{.origin = {}, .direction = {0.0F, 0.0F, 1.0F}}};
        flux::OptixContext::Impl::Hit hit;
        unsigned int const mask{hasRay ? static_cast<unsigned int>(path.visibility) : 0U};
        bool hasHit{params.scene.intersect(ray, hit, params.shaderReorder, mask)};

        // (3) First hit
        if (hasHit && path.depth == 0) {
            auto const pathIndex{lane.getPathIndex()};
            accumDepth(pathIndex, params.camera.getDepth(ray(hit.preliminary.distance)));
            setIds(pathIndex, params.scene.table.getPrimitive(hit.primitiveIndex));
        }

        // (4) Free flight
        if (hasHit)
            ray.maxDistance = hit.preliminary.distance;
        float scatterDistance{};
        bool const hasScatter{
            hasRay && params.integrator.sampleMediumScatter(
                          path, params.scene.worldMedium, ray, scatterDistance
                      )
        };

        // (5) Miss
        if (hasRay && !hasHit && !hasScatter) {
            params.integrator.onMiss<OptixEvaluator>(path, params.scene);

            // A lane that may resume commits the path here, to shade another one in this iteration.
            // Any other lane leaves that to stage (10). NVCC generates a slower launch if every
            // miss commits here.
            if (lane.mayResume())
                lane.commit(path.radiance);
        }

        // (6) Suspension
        if (hasHit && !hasScatter && shouldSuspend(path, hit)) {
            bool const mayTakePath{lane.suspend(path, hit)};
            if (!mayTakePath)
                return;
        }

        // (7) Resumption
        if (!lane.hasPath()) {
            hasHit = lane.tryResume(path, hit);
            if (hasHit)
                ray = path.getRay();
        }

        // (8) Shading
        flux::ShadowRay shadowRay{};
        if (hasScatter || hasHit) {
            // (8.1) Interaction
            flux::MediumInteraction mediumIntr;
            flux::SurfaceInteraction surfaceIntr;
            if (hasScatter)
                mediumIntr = params.scene.worldMedium.makeInteraction(ray, scatterDistance);
            else
                surfaceIntr = params.scene.makeSurfaceInteraction(ray, hit);

            // (8.2) Light sampling
            flux::Vec3f const u{path.sampler.get3D(flux::SampleUse::Light, path.depth)};
            auto const light{flux::sampleDirectLight<OptixEvaluator>(
                params.scene, params.edfDispatcher,                                //
                hasScatter ? mediumIntr.getLightCtx() : surfaceIntr.getLightCtx(), //
                u.x(), {u.y(), u.z()}
            )};

            // (8.3) Scattering
            if (hasScatter)
                shadowRay = params.integrator.onMediumScatter(path, mediumIntr, light);
            else
                shadowRay = params.integrator.onSurfaceHit<OptixEvaluator>(
                    path, params.scene,                          //
                    params.bsdfDispatcher, params.edfDispatcher, //
                    surfaceIntr, light
                );
            shadowRay.Ld = shadowRay.Ld * params.scene.worldMedium.transmittance(shadowRay.ray);

            // (8.4) Russian roulette
            if (path.active)
                params.integrator.russianRoulette(path);
        }

        // (9) Visibility
        bool const hasShadowRay{shadowRay.Ld.norm2() != 0.0F};
        unsigned int const shadowMask{
            hasShadowRay ? static_cast<unsigned int>(flux::RayVisibility::Secondary) : 0U
        };
        bool const isVisible{params.scene.isVisible(shadowRay.ray, shadowMask)};
        if (hasShadowRay && isVisible)
            path.radiance = path.radiance + shadowRay.Ld;

        // (10) Completion
        if (lane.hasPath() && !path.active)
            lane.commit(path.radiance);
    }
}
