#pragma once

#include <cmath>

#include "flux/Sampling/Warp.h"
#include "flux/Shading/Medium.h"

namespace flux {
KIRA_HOST_DEVICE inline Spectrum Medium::Impl::transmittance(float length) const noexcept {
    return (-(sigmaA + sigmaS) * length).exp();
}

KIRA_HOST_DEVICE inline Spectrum Medium::Impl::transmittance(Ray const &ray) const noexcept {
    return transmittance(ray.maxDistance - ray.minDistance);
}

KIRA_HOST_DEVICE inline FreeFlightSample Medium::Impl::sampleFreeFlight(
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
            .intr = {.position = ray(distance), .distance = distance},
        };
    }

    Spectrum const Tr{transmittance(rayLength)};
    float const prob{channelProbs.dot(Tr)};
    return {.scatters = false, .weight = Tr / prob};
}
} // namespace flux
