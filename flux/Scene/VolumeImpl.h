#pragma once

#include <cmath>

#include "flux/Scene/Volume.h"

namespace flux {
KIRA_HOST_DEVICE inline void BoxVolume::Impl::intersect(
    Vec3f const &origin, Vec3f const &direction, float &minDistance, float &maxDistance
) const noexcept {
    for (int axis{0}; axis < 3; ++axis) {
        if (direction[axis] == 0.0F) {
            if (origin[axis] < 0.0F || origin[axis] > 1.0F)
                maxDistance = minDistance;
            continue;
        }

        float const lower{-origin[axis] / direction[axis]};
        float const upper{(1.0F - origin[axis]) / direction[axis]};
        minDistance = std::fmax(minDistance, std::fmin(lower, upper));
        maxDistance = std::fmin(maxDistance, std::fmax(lower, upper));
    }
    maxDistance = std::fmax(minDistance, maxDistance);
}
} // namespace flux
