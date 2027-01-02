#pragma once

#include <embree4/rtcore.h>

#include <algorithm>

#include "flux/Core/MathUtils.h"
#include "flux/Embree/EmbreeContext.h"
#include "flux/Scene/GeometryImpl.h"

namespace flux {
namespace detail {
[[nodiscard]] inline RTCRay makeRay(Ray const &ray, RayVisibility visibility) noexcept {
    RTCRay result{};
    result.org_x = ray.origin.x();
    result.org_y = ray.origin.y();
    result.org_z = ray.origin.z();
    result.tnear = ray.minDistance;
    result.dir_x = ray.direction.x();
    result.dir_y = ray.direction.y();
    result.dir_z = ray.direction.z();
    result.time = 0.0F;
    result.tfar = ray.maxDistance;
    result.mask = static_cast<unsigned int>(visibility);
    return result;
}
} // namespace detail

inline bool
EmbreeContext::Impl::intersect(Ray const &ray, Hit &hit, RayVisibility visibility) const noexcept {
    if (!scene)
        return false;

    RTCRayHit rayHit{};
    rayHit.ray = detail::makeRay(ray, visibility);
    rayHit.hit.geomID = RTC_INVALID_GEOMETRY_ID;
    std::ranges::fill(rayHit.hit.instID, RTC_INVALID_GEOMETRY_ID);

    rtcIntersect1(scene, &rayHit);
    if (rayHit.hit.geomID == RTC_INVALID_GEOMETRY_ID)
        return false;

    hit = {
        .preliminary =
            {
                .distance = rayHit.ray.tfar,
                .coordinates = {rayHit.hit.u, rayHit.hit.v},
                .elementIndex = rayHit.hit.primID,
            },
        .primitiveIndex = rayHit.hit.instID[0],
    };
    return true;
}

inline bool EmbreeContext::Impl::isVisible(Ray const &ray) const noexcept {
    if (!scene)
        return true;

    auto visibilityRay{detail::makeRay(ray, RayVisibility::Secondary)};
    rtcOccluded1(scene, &visibilityRay);
    return visibilityRay.tfar >= 0.0F;
}

inline SurfaceInteraction
EmbreeContext::Impl::makeSurfaceInteraction(Ray const &ray, Hit const &hit) const noexcept {
    auto const &primitive = table.getPrimitive(hit.primitiveIndex);
    auto const &geometry = table.getGeometry(primitive.geometryIndex);
    auto const geomIntr = geometry.computeInteraction(hit.preliminary);
    auto const &normalTransform = normalTransforms[hit.primitiveIndex];
    // A parameterization gradient maps a position offset to a uv offset, so it is a covector
    // and transforms by the inverse transpose, exactly like a normal.
    auto const uvGradU = transformVec(normalTransform.data(), geomIntr.uvGradU);
    auto const uvGradV = transformVec(normalTransform.data(), geomIntr.uvGradV);
    auto const geometricNormal =
        transformVec(normalTransform.data(), geomIntr.geometricNormal).normalize();
    auto const shadingNormal =
        transformVec(normalTransform.data(), geomIntr.shadingNormal).normalize();
    return {
        .position = ray(hit.preliminary.distance),
        .distance = hit.preliminary.distance,
        .geometricNormal = geometricNormal,
        .shadingNormal = faceForward(shadingNormal, geometricNormal),
        .uv = geomIntr.uv,
        .uvGradU = uvGradU,
        .uvGradV = uvGradV,
        .primitiveIndex = hit.primitiveIndex,
        .elementIndex = hit.preliminary.elementIndex,
    };
}
} // namespace flux
