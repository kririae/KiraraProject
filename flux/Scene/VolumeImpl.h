#pragma once

#include <algorithm>

#include "flux/Scene/Volume.h"

namespace flux {
namespace detail {
[[nodiscard]] KIRA_HOST_DEVICE inline Ray clipRay(Bounds3f const &bounds, Ray ray) noexcept {
    if (!bounds.intersect(ray.origin, ray.direction, ray.minDistance, ray.maxDistance))
        ray.minDistance = ray.maxDistance = 0.0F;
    return ray;
}
} // namespace detail

KIRA_HOST_DEVICE inline Ray BoxVolume::Impl::clipRay(Ray const &volumeRay) noexcept {
    return detail::clipRay({.lower = Vec3f{0.0F}, .upper = Vec3f{1.0F}}, volumeRay);
}

KIRA_HOST_DEVICE inline Ray GridVolume::Impl::clipRay(Ray const &volumeRay) const noexcept {
    return detail::clipRay(bounds, volumeRay);
}

KIRA_HOST_DEVICE inline float GridVolume::Impl::sample(
    Accessor const &accessor, Vec3f const &volumePosition, Vec3f const &u
) const noexcept {
    // Stochastic filtering picks one of the eight neighbors with its trilinear weight.
    auto const voxel = nanovdb::Coord::Floor(volumePosition + u);
    return std::clamp(accessor.getValue(voxel), 0.0F, maxValue);
}
} // namespace flux
