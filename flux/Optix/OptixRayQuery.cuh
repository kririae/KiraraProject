#pragma once

#include <cuda_runtime_api.h>
#include <optix_types.h>

#include <array>
#include <cstdint>

#include "flux/Core/Math.h"
#include "flux/Core/MathUtils.h"
#include "flux/Core/Ray.h"
#include "flux/Optix/OptixInteraction.cuh"
#include "flux/Scene/Geometry.h"
#include "flux/Scene/GeometryImpl.h"
#include "flux/Scene/SceneTable.h"
#include "flux/Shading/Interaction.h"
#include "kira/Compiler.h"

namespace flux {
namespace detail {
#if defined(__CUDA_ARCH__)
[[nodiscard]] KIRA_DEVICE KIRA_FORCEINLINE unsigned int rqTrace(
    OptixTraversableHandle traversable, Ray const &ray, unsigned int visibilityMask,
    unsigned int rayFlags
) noexcept {
    unsigned int query{};
    asm volatile(
        "call (%0), _optix_rayquery_trace, (%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12);"
        : "=r"(query)
        : "r"(rayFlags), "r"(0U), "l"(traversable), "r"(visibilityMask), "f"(ray.origin.x()),
          "f"(ray.origin.y()), "f"(ray.origin.z()), "f"(ray.minDistance), "f"(ray.direction.x()),
          "f"(ray.direction.y()), "f"(ray.direction.z()), "f"(ray.maxDistance)
    );
    return query;
}

#define FLUX_RQ_U32(fnName, symbol)                                                                \
    [[nodiscard]] KIRA_DEVICE KIRA_FORCEINLINE unsigned int fnName(unsigned int query) noexcept {  \
        unsigned int value{};                                                                      \
        asm volatile("call (%0), " #symbol ", (%1);" : "=r"(value) : "r"(query));                  \
        return value;                                                                              \
    }

#define FLUX_RQ_F32(fnName, symbol)                                                                \
    [[nodiscard]] KIRA_DEVICE KIRA_FORCEINLINE float fnName(unsigned int query) noexcept {         \
        float value{};                                                                             \
        asm volatile("call (%0), " #symbol ", (%1);" : "=f"(value) : "r"(query));                  \
        return value;                                                                              \
    }

#define FLUX_RQ_VOID(fnName, symbol)                                                               \
    KIRA_DEVICE KIRA_FORCEINLINE void fnName(unsigned int query) noexcept {                        \
        asm volatile("call (), " #symbol ", (%0);" ::"r"(query));                                  \
    }

#define FLUX_RQ_F32X4(fnName, symbol)                                                              \
    [[nodiscard]] KIRA_DEVICE KIRA_FORCEINLINE float4 fnName(unsigned int query) noexcept {        \
        float4 row{};                                                                              \
        asm volatile("call (%0, %1, %2, %3), " #symbol ", (%4);"                                   \
                     : "=f"(row.x), "=f"(row.y), "=f"(row.z), "=f"(row.w)                          \
                     : "r"(query));                                                                \
        return row;                                                                                \
    }
#else
[[nodiscard]] KIRA_DEVICE KIRA_FORCEINLINE unsigned int
rqTrace(OptixTraversableHandle, Ray const &, unsigned int, unsigned int) noexcept {
    return 0U;
}

#define FLUX_RQ_U32(fnName, symbol)                                                                \
    [[nodiscard]] KIRA_DEVICE KIRA_FORCEINLINE unsigned int fnName(unsigned int) noexcept {        \
        return 0U;                                                                                 \
    }

#define FLUX_RQ_F32(fnName, symbol)                                                                \
    [[nodiscard]] KIRA_DEVICE KIRA_FORCEINLINE float fnName(unsigned int) noexcept { return 0.0F; }

#define FLUX_RQ_VOID(fnName, symbol)                                                               \
    KIRA_DEVICE KIRA_FORCEINLINE void fnName(unsigned int) noexcept {}

#define FLUX_RQ_F32X4(fnName, symbol)                                                              \
    [[nodiscard]] KIRA_DEVICE KIRA_FORCEINLINE float4 fnName(unsigned int) noexcept { return {}; }
#endif

FLUX_RQ_U32(rqProceed, _optix_rayquery_proceed)
FLUX_RQ_VOID(rqAbort, _optix_rayquery_abort)
FLUX_RQ_VOID(rqCommitTriangleHit, _optix_rayquery_commit_triangle_hit)

FLUX_RQ_U32(rqIsCandidateNonOpaqueTriangle, _optix_rayquery_candidate_type_is_non_opaque_triangle)
FLUX_RQ_U32(rqIsCommittedTriangleHit, _optix_rayquery_committed_status_is_triangle_hit)

FLUX_RQ_F32(rqGetCandidateTriangleRayT, _optix_rayquery_get_candidate_triangle_ray_t)
FLUX_RQ_F32(
    rqGetCandidateTriangleBarycentricsU, _optix_rayquery_get_candidate_triangle_barycentrics_u
)
FLUX_RQ_F32(
    rqGetCandidateTriangleBarycentricsV, _optix_rayquery_get_candidate_triangle_barycentrics_v
)
FLUX_RQ_U32(rqGetCandidatePrimitiveIndex, _optix_rayquery_get_candidate_primitive_index)
FLUX_RQ_U32(rqGetCandidateInstanceId, _optix_rayquery_get_candidate_instance_id)

FLUX_RQ_F32(rqGetCommittedRayTMax, _optix_rayquery_get_committed_ray_tmax)
FLUX_RQ_F32(
    rqGetCommittedTriangleBarycentricsU, _optix_rayquery_get_committed_triangle_barycentrics_u
)
FLUX_RQ_F32(
    rqGetCommittedTriangleBarycentricsV, _optix_rayquery_get_committed_triangle_barycentrics_v
)
FLUX_RQ_U32(rqGetCommittedPrimitiveIndex, _optix_rayquery_get_committed_primitive_index)
FLUX_RQ_U32(rqGetCommittedInstanceId, _optix_rayquery_get_committed_instance_id)

FLUX_RQ_F32X4(rqGetCommittedObjectToWorldRow0, _optix_rayquery_get_committed_object_to_world_row_0)
FLUX_RQ_F32X4(rqGetCommittedObjectToWorldRow1, _optix_rayquery_get_committed_object_to_world_row_1)
FLUX_RQ_F32X4(rqGetCommittedObjectToWorldRow2, _optix_rayquery_get_committed_object_to_world_row_2)

FLUX_RQ_F32X4(rqGetCommittedWorldToObjectRow0, _optix_rayquery_get_committed_world_to_object_row_0)
FLUX_RQ_F32X4(rqGetCommittedWorldToObjectRow1, _optix_rayquery_get_committed_world_to_object_row_1)
FLUX_RQ_F32X4(rqGetCommittedWorldToObjectRow2, _optix_rayquery_get_committed_world_to_object_row_2)

#undef FLUX_RQ_U32
#undef FLUX_RQ_F32
#undef FLUX_RQ_VOID
#undef FLUX_RQ_F32X4
} // namespace detail

namespace optix {
/// \brief Inline ray-query handle for triangle geometry under a single-level IAS.
///
/// \c RayQuery::trace initializes the query without traversing, so callers must drive
/// \c while (query.proceed()) {} even with \c OPTIX_RAY_FLAG_DISABLE_ANYHIT before querying
/// committed hit state.
class RayQuery final {
public:
    RayQuery(RayQuery const &) = delete;
    RayQuery &operator=(RayQuery const &) = delete;

    /// \brief Initializes a ray query against \p traversable without starting traversal.
    ///
    /// \pre \p traversable is a top-level IAS handle.
    [[nodiscard]] KIRA_DEVICE KIRA_FORCEINLINE static RayQuery trace(
        OptixTraversableHandle traversable, Ray const &ray, unsigned int visibilityMask = 255U,
        unsigned int rayFlags = OPTIX_RAY_FLAG_NONE
    ) noexcept {
        return RayQuery{detail::rqTrace(traversable, ray, visibilityMask, rayFlags)};
    }

    /// \brief Advances traversal to the next non-opaque candidate.
    [[nodiscard]] KIRA_DEVICE KIRA_FORCEINLINE bool proceed() noexcept {
        return detail::rqProceed(handle_) != 0U;
    }

    /// \brief Stops traversal while preserving any committed hit.
    KIRA_DEVICE KIRA_FORCEINLINE void abort() noexcept { detail::rqAbort(handle_); }

    /// \brief Accepts the current triangle candidate as the closest hit so far.
    ///
    /// \pre \c proceed() returned \c true for the current step and \c isCandidateTriangle() holds.
    KIRA_DEVICE KIRA_FORCEINLINE void commitTriangleHit() noexcept {
        detail::rqCommitTriangleHit(handle_);
    }

    [[nodiscard]] KIRA_DEVICE KIRA_FORCEINLINE bool isCandidateTriangle() const noexcept {
        return detail::rqIsCandidateNonOpaqueTriangle(handle_) != 0U;
    }

    [[nodiscard]] KIRA_DEVICE KIRA_FORCEINLINE bool hasCommittedHit() const noexcept {
        return detail::rqIsCommittedTriangleHit(handle_) != 0U;
    }

    /// \brief Returns the ray distance, barycentrics, and triangle index of the candidate.
    ///
    /// \pre \c proceed() returned \c true for the current step and \c isCandidateTriangle() holds.
    [[nodiscard]] KIRA_DEVICE KIRA_FORCEINLINE PreliminaryIntersection
    getCandidateIntersection() const noexcept {
        return {
            .distance = detail::rqGetCandidateTriangleRayT(handle_),
            .coordinates =
                {
                    detail::rqGetCandidateTriangleBarycentricsU(handle_),
                    detail::rqGetCandidateTriangleBarycentricsV(handle_),
                },
            .elementIndex = detail::rqGetCandidatePrimitiveIndex(handle_),
        };
    }

    /// \brief Returns the instance ID of the current candidate.
    ///
    /// \pre \c proceed() returned \c true for the current step and \c isCandidateTriangle() holds.
    [[nodiscard]] KIRA_DEVICE KIRA_FORCEINLINE std::uint32_t
    getCandidateInstanceId() const noexcept {
        return detail::rqGetCandidateInstanceId(handle_);
    }

    /// \brief Returns the ray distance, barycentrics, and triangle index of the committed hit.
    ///
    /// \pre \c hasCommittedHit() holds.
    [[nodiscard]] KIRA_DEVICE KIRA_FORCEINLINE PreliminaryIntersection
    getCommittedIntersection() const noexcept {
        return {
            .distance = detail::rqGetCommittedRayTMax(handle_),
            .coordinates =
                {
                    detail::rqGetCommittedTriangleBarycentricsU(handle_),
                    detail::rqGetCommittedTriangleBarycentricsV(handle_),
                },
            .elementIndex = detail::rqGetCommittedPrimitiveIndex(handle_),
        };
    }

    /// \brief Returns the instance ID of the committed hit.
    ///
    /// \pre \c hasCommittedHit() holds.
    [[nodiscard]] KIRA_DEVICE KIRA_FORCEINLINE std::uint32_t
    getCommittedInstanceId() const noexcept {
        return detail::rqGetCommittedInstanceId(handle_);
    }

    /// \brief Returns the three rows of the row-major 3x4 object-to-world affine transform.
    ///
    /// \pre \c hasCommittedHit() holds.
    [[nodiscard]] KIRA_DEVICE KIRA_FORCEINLINE std::array<float4, 3>
    getCommittedObjectToWorldRows() const noexcept {
        return {
            detail::rqGetCommittedObjectToWorldRow0(handle_),
            detail::rqGetCommittedObjectToWorldRow1(handle_),
            detail::rqGetCommittedObjectToWorldRow2(handle_),
        };
    }

    /// \brief Returns the three rows of the row-major 3x4 world-to-object affine transform.
    ///
    /// \pre \c hasCommittedHit() holds.
    [[nodiscard]] KIRA_DEVICE KIRA_FORCEINLINE std::array<float4, 3>
    getCommittedWorldToObjectRows() const noexcept {
        return {
            detail::rqGetCommittedWorldToObjectRow0(handle_),
            detail::rqGetCommittedWorldToObjectRow1(handle_),
            detail::rqGetCommittedWorldToObjectRow2(handle_),
        };
    }

private:
    explicit KIRA_DEVICE KIRA_FORCEINLINE RayQuery(unsigned int handle) noexcept
        : handle_(handle) {}

    unsigned int const handle_;
};

/// \brief Finds the closest triangle hit for \p ray against \p traversable.
///
/// Returns false when \p traversable or \p visibilityMask is zero, or when the ray misses.
[[nodiscard]] KIRA_DEVICE KIRA_FORCEINLINE bool intersect(
    OptixTraversableHandle traversable, SceneTable const &table, Ray const &ray,
    SurfaceInteraction &surface, unsigned int visibilityMask = 255U
) noexcept {
    if (!traversable || visibilityMask == 0U)
        return false;

    auto query = RayQuery::trace(
        traversable, ray, visibilityMask,
        OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT
    );
    while (query.proceed()) {}
    if (!query.hasCommittedHit())
        return false;

    auto const primitiveIndex = query.getCommittedInstanceId();
    auto const &primitive = table.getPrimitive(primitiveIndex);
    auto const &geometry = table.getGeometry(primitive.geometryIndex);
    auto const preliminary = query.getCommittedIntersection();
    auto const worldToObject = query.getCommittedWorldToObjectRows();
    auto const objectToWorld = query.getCommittedObjectToWorldRows();
    surface = makeSurfaceInteraction(
        geometry, preliminary, primitiveIndex, objectToWorld.data(), worldToObject.data()
    );
    return true;
}

/// \brief Returns whether \p ray reaches its endpoint without hitting a visible triangle.
///
/// Returns true when \p traversable or \p visibilityMask is zero.
[[nodiscard]] KIRA_DEVICE KIRA_FORCEINLINE bool isVisible(
    OptixTraversableHandle traversable, Ray const &ray, unsigned int visibilityMask = 255U
) noexcept {
    if (!traversable || visibilityMask == 0U)
        return true;

    auto query = RayQuery::trace(
        traversable, ray, visibilityMask,
        OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT
    );
    while (query.proceed()) {}
    return !query.hasCommittedHit();
}
} // namespace optix
} // namespace flux
