#pragma once

#include <cmath>

#include "flux/Core/MathUtils.h"
#include "flux/Sampling/SamplerImpl.h"
#include "flux/Sampling/Warp.h"
#include "flux/Scene/Medium.h"
#include "flux/Scene/VolumeImpl.h"

namespace flux {
/// \brief Iterates over the tentative collisions along a ray.
class CollisionIterator {
public:
    /// \param sigmaMaj Majorant of the extinction along the ray.
    KIRA_HOST_DEVICE CollisionIterator(Ray const &ray, float sigmaMaj) noexcept
        : sigmaMaj_(sigmaMaj), distance_(ray.minDistance), maxDistance_(ray.maxDistance) {}

    /// \brief Moves to the next collision, or returns false if there is none.
    ///
    /// \pre \p u is uniform in \f$[0,1)\f$.
    [[nodiscard]] KIRA_HOST_DEVICE bool advance(float u) noexcept {
        float const tau{-std::log1p(-u)};
        if (count_ == maxCount || tau >= sigmaMaj_ * (maxDistance_ - distance_))
            return false;
        distance_ += tau / sigmaMaj_;
        ++count_;
        return true;
    }

    /// \pre The last \c advance returned true.
    [[nodiscard]] KIRA_HOST_DEVICE float getDistance() const noexcept { return distance_; }

private:
    /// Most collisions along one ray. The rest of the ray counts as empty.
    static constexpr int maxCount{4096};

    float sigmaMaj_;
    float distance_;
    float maxDistance_;
    int count_{0};
};

KIRA_HOST_DEVICE inline Spectrum Medium::Impl::transmittance(Ray const &worldRay) const noexcept {
    if (sigmaT.hmax() == 0.0F)
        return Spectrum{1.0F};

    Ray const volumeRay{clipToDensity(worldRay)};
    if (density.type == VolumeType::FloatGrid)
        return ratioTracking(density.storage.floatGrid, volumeRay);
    if (density.type == VolumeType::Vec3fGrid)
        return ratioTracking(density.storage.vec3fGrid, volumeRay);
    return transmittance(volumeRay.maxDistance - volumeRay.minDistance);
}

KIRA_HOST_DEVICE inline MediumInteraction
Medium::Impl::makeInteraction(Ray const &worldRay, float distance) const noexcept {
    Vec3f const position{worldRay(distance)};
    Vec3f const albedoPosition{transformPoint(worldToAlbedo.data(), position)};
    return {
        .position = position,
        .distance = distance,
        .phase = phase,
        .albedo = albedo.eval3f(albedoPosition).min(1.0F),
    };
}

KIRA_HOST_DEVICE inline FreeFlightSample Medium::Impl::sampleFreeFlight(
    Ray const &worldRay, Spectrum const &throughput, Vec2f const &u
) const noexcept {
    if (sigmaT.hmax() == 0.0F)
        return {.scatters = false, .weight = Spectrum{1.0F}};

    Ray const volumeRay{clipToDensity(worldRay)};
    Spectrum const pRgb{throughput.abs() / throughput.abs().hsum()};

    if (density.type == VolumeType::FloatGrid)
        return spectralTracking(density.storage.floatGrid, volumeRay, pRgb, u);
    if (density.type == VolumeType::Vec3fGrid)
        return spectralTracking(density.storage.vec3fGrid, volumeRay, pRgb, u);
    return sampleHomogeneousFlight(volumeRay, pRgb, u);
}

KIRA_HOST_DEVICE inline Ray Medium::Impl::clipToDensity(Ray const &worldRay) const noexcept {
    if (density.type == VolumeType::Constant)
        return worldRay;

    Ray volumeRay{worldRay};
    volumeRay.origin = transformPoint(worldToDensity.data(), worldRay.origin);
    volumeRay.direction = transformAffineVec(worldToDensity.data(), worldRay.direction);

    if (!density.bounds.intersect(
            volumeRay.origin, volumeRay.direction, volumeRay.minDistance, volumeRay.maxDistance
        ))
        volumeRay.minDistance = volumeRay.maxDistance = 0.0F;
    return volumeRay;
}

KIRA_HOST_DEVICE inline Spectrum Medium::Impl::transmittance(float length) const noexcept {
    return (-sigmaT * length).exp();
}

KIRA_HOST_DEVICE inline FreeFlightSample Medium::Impl::sampleHomogeneousFlight(
    Ray const &volumeRay, Spectrum const &pRgb, Vec2f const &u
) const noexcept {
    std::uint32_t const c{sampleDiscrete(pRgb, u.x())};
    float const tau{-std::log1p(-u.y())};

    float const sMax{volumeRay.maxDistance - volumeRay.minDistance};
    if (tau >= sigmaT[c] * sMax) {
        Spectrum const Tr{transmittance(sMax)};
        float const p{pRgb.dot(Tr)};
        return {.scatters = false, .weight = Tr / p};
    }

    float const s{tau / sigmaT[c]};
    Spectrum const Tr{transmittance(s)};
    float const pdf{pRgb.dot(sigmaT * Tr)};
    return {
        .scatters = true,
        .weight = sigmaT * Tr / pdf,
        .distance = volumeRay.minDistance + s,
    };
}

template <typename Grid>
KIRA_HOST_DEVICE Spectrum
Medium::Impl::ratioTracking(Grid const &grid, Ray const &volumeRay) const noexcept {
    auto const accessor = grid.getAccessor();
    float const sigmaMaj{(sigmaT * grid.maxValue).hmax()};
    CollisionIterator collisionIter{volumeRay, sigmaMaj};
    auto sampler = IndependentSampler::Impl::fromSeed(hashFloats(
        volumeRay.origin.x(), volumeRay.origin.y(), volumeRay.origin.z(), //
        volumeRay.direction.x(), volumeRay.direction.y(), volumeRay.direction.z()
    ));

    // Ratio tracking from Novák, Selle, and Jarosz, "Residual Ratio Tracking for Estimating
    // Attenuation in Participating Media", ACM TOG (SIGGRAPH Asia 2014).
    Spectrum Tr{1.0F};
    while (collisionIter.advance(sampler.get1D())) {
        float const t{collisionIter.getDistance()};
        auto const d = grid.sample(accessor, volumeRay(t), sampler.get3D());
        Tr = Tr * (1.0F - sigmaT * d / sigmaMaj);
    }

    return Tr;
}

template <typename Grid>
KIRA_HOST_DEVICE FreeFlightSample Medium::Impl::spectralTracking(
    Grid const &grid, Ray const &volumeRay, Spectrum const &pRgb, Vec2f u
) const noexcept {
    auto const accessor = grid.getAccessor();
    float const sigmaMaj{(sigmaT * grid.maxValue).hmax()};
    CollisionIterator collisionIter{volumeRay, sigmaMaj};
    auto sampler = IndependentSampler::Impl::fromSeed(hashFloats(u.x(), u.y()));

    // Spectral tracking with history-aware probabilities from Kutz, Habel, Li, and Novák,
    // "Spectral and Decomposition Tracking for Rendering Heterogeneous Volumes", ACM TOG
    // (SIGGRAPH 2017).
    Spectrum w{1.0F};
    while (collisionIter.advance(u.y())) {
        float const t{collisionIter.getDistance()};
        auto const d = grid.sample(accessor, volumeRay(t), sampler.get3D());

        Spectrum const wT{w * (sigmaT * d / sigmaMaj)};
        float const pT{pRgb.dot(wT) / pRgb.dot(w)};
        if (u.x() < pT)
            return {.scatters = true, .weight = wT / pT, .distance = t};

        w = (w - wT) / (1.0F - pT);
        u = sampler.get2D();
    }

    return {.scatters = false, .weight = w};
}
} // namespace flux
