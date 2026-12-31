#pragma once

#include <algorithm>

#include "flux/Scene/Volume.h"

namespace flux {
KIRA_HOST_DEVICE inline float GridVolume::Impl::sample(
    Accessor const &accessor, Vec3f const &volumePosition, Vec3f const &u
) const noexcept {
    // Stochastic filtering picks one of the eight neighbors with its trilinear weight.
    auto const voxel = nanovdb::Coord::Floor(volumePosition + u);
    return std::clamp(accessor.getValue(voxel), 0.0F, maxValue);
}
} // namespace flux
