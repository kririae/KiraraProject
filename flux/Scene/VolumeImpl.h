#pragma once

#include <algorithm>
#include <cmath>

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

namespace detail {
/// \brief Returns the Rec. 709 color of a black body at \p T kelvin, up to a constant factor.
///
/// Each channel is Planck's law at one wavelength: 628, 539, and 436 nm. ADR 0009 gives the error.
[[nodiscard]] KIRA_HOST_DEVICE inline Spectrum blackbody(float T) noexcept {
    auto const planck = [T](float a, float b) { return a / std::expm1(b / T); };
    return {planck(0.5989F, 22910.0F), planck(1.0F, 26693.0F), planck(2.7639F, 32999.0F)};
}
} // namespace detail

KIRA_HOST_DEVICE inline Spectrum BlackbodyVolume::Impl::toColor(float voxel) const noexcept {
    // The temperature below which a black body gives no visible light.
    constexpr float minKelvin{500.0F};
    float const T{hottest + slope * (voxel - hottestVoxel)};
    if (voxel == 0.0F || T < minKelvin)
        return Spectrum{0.0F};
    return scale * detail::blackbody(T);
}

KIRA_HOST_DEVICE inline Vec3f Volume::Impl::toColor(Vec3f const &voxel) const noexcept {
    return isBlackbody ? blackbody.toColor(voxel.hmax()) : voxel;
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

    return toColor(dispatch([&](auto const &grid) {
        return Vec3f{grid.sample(grid.getAccessor(), volumePosition, uFilter)};
    }));
}
} // namespace flux
