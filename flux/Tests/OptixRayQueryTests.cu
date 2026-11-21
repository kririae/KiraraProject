#include <optix_types.h>

#include <cstdint>

#include "OptixRayQueryTestTypes.h"
#include "flux/Core/Ray.h"
#include "flux/Optix/OptixRayQuery.cuh"
#include "flux/Scene/SceneTable.h"
#include "flux/Shading/Interaction.h"

extern "C" __global__ void testIntersectAndVisibility(
    OptixTraversableHandle const *traversables, flux::SceneTable table, flux::Ray const *rays,
    unsigned int const *visibilityMasks, std::uint32_t count,
    flux::test::IntersectOutput *intersectOut, std::uint32_t *visibleOut
) {
    auto const index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count)
        return;

    auto const ray = rays[index];
    auto const traversable = traversables[index];
    auto const mask = visibilityMasks[index];

    flux::SurfaceInteraction surface{};
    auto const hit = flux::optix::intersect(traversable, table, ray, surface, mask);
    intersectOut[index] = {
        .hit = hit ? 1U : 0U,
        .surface = surface,
        .distance = hit ? (surface.position - ray.origin).norm() : 0.0F,
    };
    visibleOut[index] = flux::optix::isVisible(traversable, ray, mask) ? 1U : 0U;
}

extern "C" __global__ void testCandidateModes(
    OptixTraversableHandle traversable, flux::Ray ray, flux::test::CandidateModeOutput *outputs
) {
    auto const mode = threadIdx.x;
    if (mode >= 4U || blockIdx.x != 0U)
        return;

    auto query = flux::optix::RayQuery::trace(traversable, ray, 255U, OPTIX_RAY_FLAG_NONE);
    flux::test::CandidateModeOutput result{};
    while (query.proceed()) {
        ++result.candidateCount;
        if (!query.isCandidateTriangle())
            result.hadNonTriangleCandidate = 1U;
        auto const candidateId = query.getCandidateInstanceId();
        if (candidateId == 20U) {
            result.sawTargetCandidate = 1U;
            result.candidateIntersection = query.getCandidateIntersection();
        }
        switch (mode) {
        case 0U:
            if (candidateId == 20U)
                query.commitTriangleHit();
            break;
        case 1U: query.commitTriangleHit(); break;
        case 2U: break;
        case 3U:
            query.commitTriangleHit();
            query.abort();
            break;
        }
    }

    result.hasCommitted = query.hasCommittedHit() ? 1U : 0U;
    if (result.hasCommitted != 0U) {
        result.committedInstanceId = query.getCommittedInstanceId();
        result.committedIntersection = query.getCommittedIntersection();
    }
    outputs[mode] = result;
}
