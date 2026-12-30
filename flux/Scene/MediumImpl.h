#pragma once

#include <cmath>

#include "flux/Core/MathUtils.h"
#include "flux/Sampling/SamplerImpl.h"
#include "flux/Sampling/Warp.h"
#include "flux/Scene/Medium.h"
#include "flux/Scene/VolumeImpl.h"

namespace flux {
KIRA_HOST_DEVICE inline Ray Medium::Impl::toVolumeSpace(Ray const &worldRay) const noexcept {
    Ray volumeRay{worldRay};
    volumeRay.origin = transformPoint(worldToVolume.data(), worldRay.origin);
    volumeRay.direction = transformAffineVec(worldToVolume.data(), worldRay.direction);
    return volumeRay;
}

KIRA_HOST_DEVICE inline Spectrum Medium::Impl::transmittance(float length) const noexcept {
    return (-(sigmaA + sigmaS) * length).exp();
}

KIRA_HOST_DEVICE inline Spectrum Medium::Impl::transmittance(Ray const &worldRay) const noexcept {
    return density.dispatch([&](auto const &volume) { return transmittance(volume, worldRay); });
}

KIRA_HOST_DEVICE inline FreeFlightSample Medium::Impl::sampleFreeFlight(
    Ray const &worldRay, Spectrum const &throughput, Vec2f const &u
) const noexcept {
    return density.dispatch([&](auto const &volume) {
        return sampleFreeFlight(volume, worldRay, throughput, u);
    });
}

template <typename VolumeImpl>
KIRA_HOST_DEVICE Spectrum
Medium::Impl::transmittance(VolumeImpl const &volume, Ray const &worldRay) const noexcept {
    Ray const volumeRay{volume.clipRay(toVolumeSpace(worldRay))};

    if constexpr (VolumeImpl::isConstant) {
        return transmittance(volumeRay.maxDistance - volumeRay.minDistance);
    } else {
        auto const accessor = volume.getAccessor();
        Spectrum const sigmaT{sigmaA + sigmaS};
        float const majorant{sigmaT.hmax() * volume.maxValue};
        auto sampler = IndependentSampler::Impl::fromSeed(hashFloats(
            worldRay.origin.x(), worldRay.origin.y(), worldRay.origin.z(), //
            worldRay.direction.x(), worldRay.direction.y(), worldRay.direction.z()
        ));

        // Ratio tracking keeps the fraction of light that survives each tentative collision.
        Spectrum Tr{1.0F};
        float distance{volumeRay.minDistance};
        for (int i{0}; i < maxCollisions; ++i) {
            float const opticalDepth{-std::log1p(-sampler.get1D())};
            if (opticalDepth >= majorant * (volumeRay.maxDistance - distance))
                break;
            distance += opticalDepth / majorant;

            float const sampledDensity{
                volume.sample(accessor, volumeRay(distance), sampler.get3D())
            };
            Tr = Tr * (Spectrum{1.0F} - sigmaT * sampledDensity / majorant);
        }
        return Tr;
    }
}

template <typename VolumeImpl>
KIRA_HOST_DEVICE FreeFlightSample Medium::Impl::sampleFreeFlight(
    VolumeImpl const &volume, //
    Ray const &worldRay, Spectrum const &throughput, Vec2f const &u
) const noexcept {
    Ray const volumeRay{volume.clipRay(toVolumeSpace(worldRay))};
    Spectrum const sigmaT{sigmaA + sigmaS};
    Spectrum const channelWeights{throughput.abs()};
    Spectrum const channelProbs{channelWeights / channelWeights.hsum()};

    if constexpr (VolumeImpl::isConstant) {
        float const rayLength{volumeRay.maxDistance - volumeRay.minDistance};
        std::uint32_t const channel{sampleDiscrete(channelWeights, u.x())};

        // The flight scatters where it has crossed this optical depth.
        float const opticalDepth{-std::log1p(-u.y())};
        if (opticalDepth < sigmaT[channel] * rayLength) {
            float const flightLength{opticalDepth / sigmaT[channel]};
            Spectrum const Tr{transmittance(flightLength)};
            float const pdf{channelProbs.dot(sigmaT * Tr)};
            float const distance{volumeRay.minDistance + flightLength};
            return {
                .scatters = true,
                .weight = sigmaS * Tr / pdf,
                .intr = {.position = worldRay(distance), .distance = distance, .phase = phase},
            };
        }

        Spectrum const Tr{transmittance(rayLength)};
        float const prob{channelProbs.dot(Tr)};
        return {.scatters = false, .weight = Tr / prob};
    } else {
        auto const accessor = volume.getAccessor();
        float const majorant{sigmaT.hmax() * volume.maxValue};
        auto sampler = IndependentSampler::Impl::fromSeed(hashFloats(u.x(), u.y()));

        // Spectral tracking with history-aware probabilities (Kutz et al., 2017, Eq. 30-33).
        float uCollision{u.x()};
        float uDistance{u.y()};
        Spectrum weight{1.0F};
        float distance{volumeRay.minDistance};
        for (int i{0}; i < maxCollisions; ++i) {
            float const opticalDepth{-std::log1p(-uDistance)};
            if (opticalDepth >= majorant * (volumeRay.maxDistance - distance))
                break;
            distance += opticalDepth / majorant;

            float const sampledDensity{
                volume.sample(accessor, volumeRay(distance), sampler.get3D())
            };
            Spectrum const realWeight{weight * (sigmaT * sampledDensity / majorant)};
            float const realProb{channelProbs.dot(realWeight) / channelProbs.dot(weight)};

            // A real collision absorbs or scatters. The weight keeps the scattered part.
            if (uCollision < realProb)
                return {
                    .scatters = true,
                    .weight = weight * (sigmaS * sampledDensity / majorant) / realProb,
                    .intr = {.position = worldRay(distance), .distance = distance, .phase = phase},
                };

            // A null collision continues with the light that did not collide.
            weight = (weight - realWeight) / (1.0F - realProb);
            uCollision = sampler.get1D();
            uDistance = sampler.get1D();
        }
        return {.scatters = false, .weight = weight};
    }
}
} // namespace flux
