#pragma once

#include <algorithm>

#include "flux/Sampling/SamplerImpl.h"
#include "flux/Scene/Volume.h"

namespace flux {
template <typename T>
KIRA_HOST_DEVICE inline auto GridVolume::Impl<T>::sample(
    Accessor const &accessor, Vec3f const &volumePosition, Vec3f const &u
) const noexcept -> Value {
    // Stochastic filtering picks one of the eight neighbors with its trilinear weight.
    auto const voxel = nanovdb::Coord::Floor(volumePosition + u);
    auto const value = accessor.getValue(voxel);
    if constexpr (std::is_same_v<Value, float>)
        return std::max(value, 0.0F);
    else
        return Spectrum{value[0], value[1], value[2]}.max(0.0F);
}

KIRA_HOST_DEVICE inline Vec3f Volume::Impl::eval3f(Vec3f const &volumePosition) const noexcept {
    auto sampler = IndependentSampler::Impl::fromSeed(
        hashFloats(volumePosition.x(), volumePosition.y(), volumePosition.z())
    );
    return eval3f(volumePosition, sampler.get3D());
}

KIRA_HOST_DEVICE inline Vec3f
Volume::Impl::eval3f(Vec3f const &volumePosition, Vec3f const &uFilter) const noexcept {
    if (type == VolumeType::Constant)
        return storage.constant;
    if (!bounds.contains(volumePosition))
        return Vec3f{0.0F};
    if (type == VolumeType::Box)
        return Vec3f{1.0F};

    return dispatch([&](auto const &grid) {
        return Vec3f{grid.sample(grid.getAccessor(), volumePosition, uFilter)};
    });
}
} // namespace flux
