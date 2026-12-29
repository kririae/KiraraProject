#pragma once

#include <optix_device.h>

#include <cstdint>

#include "flux/Core/MathUtils.h"
#include "flux/Optix/OptixContext.h"
#include "flux/Optix/OptixInteraction.cuh"
#include "flux/Scene/GeometryImpl.h"
#include "flux/Scene/LightSampling.h"
#include "flux/Shading/EDF.h"

#if defined(FLUX_USE_RAY_QUERY)
#include "flux/Optix/OptixRayQuery.cuh"
#endif

namespace flux {
KIRA_DEVICE inline bool OptixContext::Impl::intersect(
    Ray const &ray, Hit &hit, bool shaderReorder, unsigned int mask
) const noexcept {
#if defined(FLUX_USE_RAY_QUERY)
    bool hasHit{false};
    std::uint32_t primitiveIndex{};
    if (traversable && mask != 0U) {
        auto query{optix::RayQuery::trace(
            traversable, ray, mask,
            OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT
        )};
        while (query.proceed()) {}

        hasHit = query.hasCommittedHit();
        if (hasHit) {
            primitiveIndex = query.getCommittedInstanceId();
            hit.preliminary = query.getCommittedIntersection();
        }
    }
#else
    // A branch around a traversal would give every continuation its own copy of the loop.
    // clang-format off
    optixTraverse(
        /* handle =          */ traversable,
        /* rayOrigin =       */ make_float3(ray.origin.x(), ray.origin.y(), ray.origin.z()),
        /* rayDirection =    */ make_float3(ray.direction.x(), ray.direction.y(), ray.direction.z()),
        /* tmin =            */ ray.minDistance,
        /* tmax =            */ ray.maxDistance,
        /* rayTime =         */ 0.0F,
        /* visibilityMask =  */ mask,
        /* rayFlags =        */ OPTIX_RAY_FLAG_DISABLE_ANYHIT |
                               OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
        /* sbtOffset =       */ 0,
        /* sbtStride =       */ 1,
        /* missSbtIndex =    */ 0);
    // clang-format on

    bool const hasHit{optixHitObjectIsHit()};
    std::uint32_t const primitiveIndex{hasHit ? optixHitObjectGetInstanceId() : 0U};
#endif

    if (shaderReorder) {
        // A miss reorders too. A branch around a reorder would also give every continuation its own
        // copy of the loop.
        //
        // Sort by the SBT record, then by the slot of a shader BSDF. Everything else hints 0.
        unsigned int hint{0U};
        if (hasHit) {
            auto const &primitive = table.getPrimitive(primitiveIndex);
            if (primitive.hasBSDF())
                hint = getShaderBSDFSlot(primitive.getBSDFIndex());
        }
        optixReorder(hint, shaderBSDFSlotBits);
    }

    if (!hasHit)
        return false;

#if !defined(FLUX_USE_RAY_QUERY)
    auto const barycentrics = optixHitObjectGetTriangleBarycentrics();
    hit.preliminary = {
        .distance = optixHitObjectGetRayTmax(),
        .coordinates = {barycentrics.x, barycentrics.y},
        .elementIndex = optixHitObjectGetPrimitiveIndex(),
    };
#endif
    hit.primitiveIndex = primitiveIndex;
    return true;
}

[[nodiscard]] inline KIRA_DEVICE SurfaceInteraction
OptixContext::Impl::makeSurfaceInteraction(Ray const &ray, Hit const &hit) const noexcept {
    auto const &prim = table.getPrimitive(hit.primitiveIndex);
    auto const &geom = table.getGeometry(prim.getGeometryIndex());
    auto const *worldToObject = optixGetInstanceInverseTransformFromHandle(
        optixGetInstanceTraversableFromIAS(traversable, instanceIndices[hit.primitiveIndex])
    );

    return flux::optix::makeSurfaceInteraction(
        /* geometry=       */ geom,
        /* preliminary=    */ hit.preliminary,
        /* primitiveIndex= */ hit.primitiveIndex,
        /* ray=            */ ray,
        /* transformNormalToWorld= */
        [&](flux::Vec3f const &normal) { return transformTransposeVec(worldToObject, normal); }
    );
}

[[nodiscard]] inline KIRA_DEVICE std::uint32_t
OptixContext::Impl::getShaderBSDFSlot(std::uint32_t bsdfIndex) const noexcept {
    return shaderBSDFBindings[bsdfIndex].slot;
}

KIRA_DEVICE inline bool
OptixContext::Impl::isVisible(Ray const &ray, unsigned int mask) const noexcept {
#if defined(FLUX_USE_RAY_QUERY)
    return optix::isVisible(traversable, ray, mask);
#else
    // clang-format off
    optixTraverse(
        /* handle =          */ traversable,
        /* rayOrigin =       */ make_float3(ray.origin.x(), ray.origin.y(), ray.origin.z()),
        /* rayDirection =    */ make_float3(ray.direction.x(), ray.direction.y(), ray.direction.z()),
        /* tmin =            */ ray.minDistance,
        /* tmax =            */ ray.maxDistance,
        /* rayTime =         */ 0.0F,
        /* visibilityMask =  */ mask,
        /* rayFlags =        */ OPTIX_RAY_FLAG_DISABLE_ANYHIT |
                               OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT |
                               OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT,
        /* sbtOffset =       */ 0,
        /* sbtStride =       */ 1,
        /* missSbtIndex =    */ 0);
    // clang-format on
    return !optixHitObjectIsHit();
#endif
}

KIRA_DEVICE inline Vec3f OptixContext::Impl::transformPointToWorld(
    std::uint32_t primitiveIndex, Vec3f const &point
) const noexcept {
    auto const instance =
        optixGetInstanceTraversableFromIAS(traversable, instanceIndices[primitiveIndex]);
    auto const *transform = optixGetInstanceTransformFromHandle(instance);
    return transformPoint(transform, point);
}

KIRA_DEVICE inline Vec3f OptixContext::Impl::transformNormalToWorld(
    std::uint32_t primitiveIndex, Vec3f const &normal
) const noexcept {
    auto const instance =
        optixGetInstanceTraversableFromIAS(traversable, instanceIndices[primitiveIndex]);
    auto const *transform = optixGetInstanceInverseTransformFromHandle(instance);
    return transformTransposeVec(transform, normal);
}

KIRA_DEVICE inline Vec3f OptixContext::Impl::transformNormalToObject(
    std::uint32_t primitiveIndex, Vec3f const &normal
) const noexcept {
    auto const instance =
        optixGetInstanceTraversableFromIAS(traversable, instanceIndices[primitiveIndex]);
    auto const *transform = optixGetInstanceTransformFromHandle(instance);
    return transformTransposeVec(transform, normal);
}

} // namespace flux
