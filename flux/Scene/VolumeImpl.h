#pragma once

#include <algorithm>

#include "flux/Sampling/SamplerImpl.h"
#include "flux/Scene/Volume.h"

namespace flux {
KIRA_HOST_DEVICE inline float GridVolume::Impl::sample(
    Accessor const &accessor, Vec3f const &volumePosition, Vec3f const &u
) const noexcept {
    // Stochastic filtering picks one of the eight neighbors with its trilinear weight.
    auto const voxel = nanovdb::Coord::Floor(volumePosition + u);
    return std::clamp(accessor.getValue(voxel), 0.0F, maxValue);
}

KIRA_HOST_DEVICE inline Vec3f Volume::Impl::eval3f(Vec3f const &volumePosition) const noexcept {
    if (type == VolumeType::Constant)
        return storage.constant;
    if (!bounds.contains(volumePosition))
        return Vec3f{0.0F};
    if (type == VolumeType::Box)
        return Vec3f{1.0F};

    auto sampler = IndependentSampler::Impl::fromSeed(
        hashFloats(volumePosition.x(), volumePosition.y(), volumePosition.z())
    );
    GridVolume::Impl const &grid{storage.grid};
    return Vec3f{grid.sample(grid.getAccessor(), volumePosition, sampler.get3D())};
}
} // namespace flux
