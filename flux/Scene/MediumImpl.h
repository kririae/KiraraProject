#pragma once

#include <cmath>

#include "flux/Core/MathUtils.h"
#include "flux/Sampling/Warp.h"
#include "flux/Scene/Medium.h"

namespace flux {
KIRA_HOST_DEVICE inline Ray Medium::Impl::clipRay(Bounds3f const &bounds, Ray ray) const noexcept {
    Vec3f const origin{transformPoint(worldToVolume.data(), ray.origin)};
    Vec3f const direction{transformAffineVec(worldToVolume.data(), ray.direction)};
    if (!bounds.intersect(origin, direction, ray.minDistance, ray.maxDistance))
        ray.minDistance = ray.maxDistance = 0.0F;
    return ray;
}

KIRA_HOST_DEVICE inline Spectrum Medium::Impl::transmittance(float length) const noexcept {
    return (-(sigmaA + sigmaS) * length).exp();
}

KIRA_HOST_DEVICE inline Spectrum Medium::Impl::transmittance(Ray const &ray) const noexcept {
    return density.dispatch([&](auto const &volume) { return transmittance(volume, ray); });
}

KIRA_HOST_DEVICE inline FreeFlightSample Medium::Impl::sampleFreeFlight(
    Ray const &ray, Spectrum const &throughput, float uChannel, float uDistance
) const noexcept {
    return density.dispatch([&](auto const &volume) {
        return sampleFreeFlight(volume, ray, throughput, uChannel, uDistance);
    });
}

KIRA_HOST_DEVICE inline Spectrum
Medium::Impl::transmittance(ConstantVolume, Ray const &ray) const noexcept {
    return transmittance(ray.maxDistance - ray.minDistance);
}

KIRA_HOST_DEVICE inline Spectrum
Medium::Impl::transmittance(BoxVolume::Impl const &box, Ray const &ray) const noexcept {
    return transmittance(ConstantVolume{}, clipRay(box.getBounds(), ray));
}

KIRA_HOST_DEVICE inline FreeFlightSample Medium::Impl::sampleFreeFlight(
    ConstantVolume, //
    Ray const &ray, Spectrum const &throughput, float uChannel, float uDistance
) const noexcept {
    Spectrum const sigmaT{sigmaA + sigmaS};
    float const rayLength{ray.maxDistance - ray.minDistance};

    Spectrum const channelWeights{throughput.abs()};
    Spectrum const channelProbs{channelWeights / channelWeights.hsum()};
    std::uint32_t const channel{sampleDiscrete(channelWeights, uChannel)};

    // The flight scatters where it has crossed this optical depth.
    float const opticalDepth{-std::log1p(-uDistance)};
    if (opticalDepth < sigmaT[channel] * rayLength) {
        float const flightLength{opticalDepth / sigmaT[channel]};
        Spectrum const Tr{transmittance(flightLength)};
        float const pdf{channelProbs.dot(sigmaT * Tr)};
        float const distance{ray.minDistance + flightLength};
        return {
            .scatters = true,
            .weight = sigmaS * Tr / pdf,
            .intr = {.position = ray(distance), .distance = distance, .phase = phase},
        };
    }

    Spectrum const Tr{transmittance(rayLength)};
    float const prob{channelProbs.dot(Tr)};
    return {.scatters = false, .weight = Tr / prob};
}

KIRA_HOST_DEVICE inline FreeFlightSample Medium::Impl::sampleFreeFlight(
    BoxVolume::Impl const &box, //
    Ray const &ray, Spectrum const &throughput, float uChannel, float uDistance
) const noexcept {
    return sampleFreeFlight(
        ConstantVolume{}, clipRay(box.getBounds(), ray), throughput, uChannel, uDistance
    );
}
} // namespace flux
