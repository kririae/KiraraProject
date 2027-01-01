#pragma once

#include <cmath>

#include "flux/Core/MathUtils.h"
#include "flux/Sampling/SamplerImpl.h"
#include "flux/Sampling/Warp.h"
#include "flux/Scene/MajorantGrid.h"
#include "flux/Scene/Medium.h"
#include "flux/Scene/VolumeImpl.h"

namespace flux {
/// \brief A part of a ray on which one majorant bounds the extinction.
///
/// It starts where the previous one ends.
struct MajorantSegment {
    float tMax{};
    float sigmaMaj{};
};

/// \brief Iterates over the segments of a ray through a majorant grid.
class MajorantIterator {
public:
    /// \param sigmaT Largest extinction of a channel, for a density of one.
    /// \pre \p ray is in the space of the voxels, and inside the bounds of the grid.
    KIRA_HOST_DEVICE
    MajorantIterator(MajorantGrid const &grid, Ray const &ray, float sigmaT) noexcept
        : grid_(grid), ray_(grid.toBrickSpace(ray)), sigmaT_(sigmaT),
          segment_{.tMax = ray.minDistance} {
        float const margin{1.0F / static_cast<float>(4 << grid.log2BrickWidth)};
        for (int axis{0}; axis < 3; ++axis) {
            float const slope{avoidZero(ray_.direction[axis])};
            bool const forward{slope > 0.0F};
            invDirection_[axis] = 1.0F / slope;
            exitCorner_[axis] = forward ? 1.0F : 0.0F;
            exitMargin_[axis] = forward ? margin : -margin;
        }
    }

    /// \brief Moves to the next segment, or returns false at the end of the ray.
    [[nodiscard]] KIRA_HOST_DEVICE bool advance() noexcept {
        float const t{segment_.tMax};
        if (t >= ray_.maxDistance)
            return false;

        auto const brick = grid_.getBrick(ray_(t));
        float const value{grid_.values[grid_.getIndex(brick)]};

        // An empty brick extends to its empty cube.
        float const side{std::max(1.0F, -value)};
        nanovdb::Vec3f const lower{brick & -static_cast<int>(side)};
        Vec3f const exit{Vec3f{lower[0], lower[1], lower[2]} + exitCorner_ * side + exitMargin_};
        float const tExit{((exit - ray_.origin) * invDirection_).hmin()};

        segment_ = {
            .tMax = std::min(ray_.maxDistance, tExit),
            .sigmaMaj = sigmaT_ * std::max(0.0F, value),
        };
        return true;
    }

    /// \brief Returns the current segment, which is empty before the first \c advance.
    [[nodiscard]] KIRA_HOST_DEVICE MajorantSegment const &getSegment() const noexcept {
        return segment_;
    }

private:
    MajorantGrid grid_;
    Ray ray_;
    float sigmaT_;
    Vec3f invDirection_;
    /// The corner of a unit cube where the faces that the ray can leave through meet.
    Vec3f exitCorner_;
    /// Moves the end of a segment slightly past the face.
    Vec3f exitMargin_;
    MajorantSegment segment_;
};

/// \brief Iterates over the tentative collisions along a ray.
class CollisionIterator {
public:
    KIRA_HOST_DEVICE explicit CollisionIterator(MajorantIterator const &iter) noexcept
        : iter_(iter), t_(iter.getSegment().tMax) {}

    /// \brief Moves to the next collision, or returns false if there is none.
    ///
    /// \pre \p u is uniform in \f$[0,1)\f$.
    [[nodiscard]] KIRA_HOST_DEVICE bool advance(float u) noexcept {
        float tau{-std::log(1.0F - u)};
        while (numSteps_++ < maxSteps) {
            auto const &[tMax, sigmaMaj] = iter_.getSegment();
            float const tauToEnd{sigmaMaj * (tMax - t_)};
            if (tau < tauToEnd) {
                t_ += tau / sigmaMaj;
                return true;
            }

            tau -= tauToEnd;
            t_ = tMax;
            if (!iter_.advance())
                return false;
        }

        return false;
    }

    /// \pre The last \c advance returned true.
    [[nodiscard]] KIRA_HOST_DEVICE float getDistance() const noexcept { return t_; }
    /// \pre The last \c advance returned true.
    [[nodiscard]] KIRA_HOST_DEVICE float getSigmaMaj() const noexcept {
        return iter_.getSegment().sigmaMaj;
    }

private:
    /// The part of a ray beyond this many steps counts as empty.
    static constexpr int maxSteps{8192};

    MajorantIterator iter_;
    float t_;
    int numSteps_{0};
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
    float const tau{-std::log(1.0F - u.y())};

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

namespace detail {
[[nodiscard]] KIRA_HOST_DEVICE inline Ray makeTrackingRay(Ray const &ray) noexcept {
    return {
        .origin = ray(ray.minDistance),
        .direction = ray.direction,
        .maxDistance = ray.maxDistance - ray.minDistance,
    };
}
} // namespace detail

template <typename Grid>
KIRA_HOST_DEVICE Spectrum
Medium::Impl::ratioTracking(Grid const &grid, Ray const &volumeRay) const noexcept {
    auto const accessor = grid.getAccessor();
    Ray const trackingRay{detail::makeTrackingRay(volumeRay)};
    CollisionIterator collisionIter{MajorantIterator{majorantGrid, trackingRay, sigmaT.hmax()}};
    auto sampler = IndependentSampler::Impl::fromSeed(hashFloats(
        volumeRay.origin.x(), volumeRay.origin.y(), volumeRay.origin.z(), //
        volumeRay.direction.x(), volumeRay.direction.y(), volumeRay.direction.z()
    ));

    // Ratio tracking from Novák, Selle, and Jarosz, "Residual Ratio Tracking for Estimating
    // Attenuation in Participating Media", ACM TOG (SIGGRAPH Asia 2014).
    Spectrum Tr{1.0F};
    constexpr float rouletteThreshold{0.65F};
    float const cutoff{sampler.get1D() * rouletteThreshold};
    while (collisionIter.advance(sampler.get1D())) {
        float const s{collisionIter.getDistance()};
        float const sigmaMaj{collisionIter.getSigmaMaj()};
        auto const d = grid.sample(accessor, trackingRay(s), sampler.get3D());
        Spectrum const sigmaN{Spectrum{sigmaMaj} - sigmaT * d};
        Spectrum const ratio{sigmaN / sigmaMaj};
        Tr = Tr * ratio;
        if (Tr.hmax() <= cutoff)
            return Spectrum{0.0F};
    }

    // The loop keeps the ray with probability min(1, peak / rouletteThreshold).
    float const peak{Tr.hmax()};
    if (peak < rouletteThreshold)
        return (Tr / peak) * rouletteThreshold;
    return Tr;
}

template <typename Grid>
KIRA_HOST_DEVICE FreeFlightSample Medium::Impl::spectralTracking(
    Grid const &grid, Ray const &volumeRay, Spectrum const &pRgb, Vec2f u
) const noexcept {
    auto const accessor = grid.getAccessor();
    Ray const trackingRay{detail::makeTrackingRay(volumeRay)};
    CollisionIterator collisionIter{MajorantIterator{majorantGrid, trackingRay, sigmaT.hmax()}};
    auto sampler = IndependentSampler::Impl::fromSeed(hashFloats(u.x(), u.y()));

    // Spectral tracking with history-aware probabilities from Kutz, Habel, Li, and Novák,
    // "Spectral and Decomposition Tracking for Rendering Heterogeneous Volumes", ACM TOG
    // (SIGGRAPH 2017).
    Spectrum w{1.0F};
    while (collisionIter.advance(u.y())) {
        float const s{collisionIter.getDistance()};
        float const sigmaMaj{collisionIter.getSigmaMaj()};
        auto const d = grid.sample(accessor, trackingRay(s), sampler.get3D());

        Spectrum const wT{w * (sigmaT * d / sigmaMaj)};
        float const pT{pRgb.dot(wT) / pRgb.dot(w)};
        if (u.x() < pT)
            return {.scatters = true, .weight = wT / pT, .distance = volumeRay.minDistance + s};

        w = (w - wT) / (1.0F - pT);
        u = sampler.get2D();
    }

    return {.scatters = false, .weight = w};
}
} // namespace flux
