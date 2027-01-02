#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

#include "flux/Core/MathUtils.h"
#include "flux/Sampling/SamplerImpl.h"
#include "flux/Sampling/Warp.h"
#include "flux/Scene/MajorantGrid.h"
#include "flux/Scene/Medium.h"
#include "flux/Scene/VolumeImpl.h"

namespace flux {
/// \brief A part of a ray with one majorant.
struct MajorantSegment {
    float tMin{};
    float tMax{};
    float majorant{};
};

/// \brief Iterates over the segments of a ray through a majorant grid.
class MajorantIterator {
public:
    /// The part of a ray beyond this many steps counts as empty.
    static constexpr int maxSteps{8192};

    /// \param scale Factor on the bounds of the grid.
    /// \pre \p ray is in the space of the voxels, and inside the bounds of the grid.
    KIRA_HOST_DEVICE
    MajorantIterator(MajorantGrid const &grid, Ray const &ray, float scale) noexcept
        : grid_(grid), ray_(grid.toBrickSpace(ray)), scale_(scale),
          segment_{.tMin = ray.minDistance, .tMax = ray.minDistance} {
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
            .tMin = t,
            .tMax = std::min(ray_.maxDistance, tExit),
            .majorant = scale_ * std::max(0.0F, value),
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
    float scale_;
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
        while (numSteps_++ < MajorantIterator::maxSteps) {
            auto const &segment = iter_.getSegment();
            float const tauToEnd{segment.majorant * (segment.tMax - t_)};
            if (tau < tauToEnd) {
                t_ += tau / segment.majorant;
                return true;
            }

            tau -= tauToEnd;
            t_ = segment.tMax;
            if (!iter_.advance())
                return false;
        }

        return false;
    }

    /// \pre The last \c advance returned true.
    [[nodiscard]] KIRA_HOST_DEVICE float getDistance() const noexcept { return t_; }
    /// \pre The last \c advance returned true.
    [[nodiscard]] KIRA_HOST_DEVICE float getSigmaMaj() const noexcept {
        return iter_.getSegment().majorant;
    }

private:
    MajorantIterator iter_;
    float t_;
    int numSteps_{0};
};

namespace detail {
/// \brief Transforms a ray to the space of a volume, and clips it to the bounds.
///
/// Distances stay in world units. A constant volume does not change the ray.
[[nodiscard]] KIRA_HOST_DEVICE inline Ray clipToVolume(
    Volume::Impl const &volume, std::array<float, 12> const &worldToVolume, Ray const &worldRay
) noexcept {
    if (volume.type == VolumeType::Constant)
        return worldRay;

    Ray volumeRay{worldRay};
    volumeRay.origin = transformPoint(worldToVolume.data(), worldRay.origin);
    volumeRay.direction = transformAffineVec(worldToVolume.data(), worldRay.direction);

    if (!volume.bounds.intersect(
            volumeRay.origin, volumeRay.direction, volumeRay.minDistance, volumeRay.maxDistance
        ))
        volumeRay.minDistance = volumeRay.maxDistance = 0.0F;
    return volumeRay;
}

[[nodiscard]] KIRA_HOST_DEVICE inline Ray makeTrackingRay(Ray const &ray) noexcept {
    return {
        .origin = ray(ray.minDistance),
        .direction = ray.direction,
        .maxDistance = ray.maxDistance - ray.minDistance,
    };
}

/// \brief A point x on a flight, sampled in proportion to the emission majorant.
///
/// The flight scatters at y. The rate q is that of x in the balance heuristic.
struct EmissionDistanceSample {
    /// Distance to x.
    float sx{};

    /// Zero if the flight meets no emission.
    float qx{};

    /// \c qx over the PDF of x.
    float wx{};

    /// Zero if the flight does not scatter in the emission.
    float qy{};
};

/// \param sEnd Length of the flight, which may exceed that of \p ray.
/// \pre \p ray starts at zero, and its length times each majorant is finite. \p u is uniform in
/// \f$[0,1)\f$.
[[nodiscard]] KIRA_HOST_DEVICE inline EmissionDistanceSample
sampleEmissionDistance(MajorantGrid const &grid, Ray const &ray, float sEnd, float u) noexcept {
    MajorantIterator iter{grid, ray, 1.0F};
    EmissionDistanceSample sample{};
    MajorantSegment segmentX{};
    // The integral of the majorant m so far.
    float P{0.0F};
    float Mx{1.0F};

    bool scatters{false};
    for (int step{0}; step < MajorantIterator::maxSteps && !scatters && iter.advance(); ++step) {
        auto segment = iter.getSegment();
        scatters = sEnd < segment.tMax;
        float const m{segment.majorant};
        if (m == 0.0F)
            continue;

        // M is the integral of m over the ray, if m kept its value from here on. So q is the same
        // everywhere in the segment.
        float const M{P + m * (ray.maxDistance - segment.tMin)};
        float const q{std::max(m / M, std::numeric_limits<float>::min())};
        if (scatters)
            sample.qy = q;

        // Weighted reservoir sampling. Either branch leaves u uniform.
        segment.tMax = std::min(segment.tMax, sEnd);
        float const dP{m * (segment.tMax - segment.tMin)};
        P += dP;
        float const uP{u * P};
        if (uP < dP) {
            segmentX = segment;
            Mx = M;
            sample.qx = q;
            u = uP / dP;
        } else if (dP > 0.0F) {
            u = (uP - dP) / (P - dP);
        }
    }

    // The end of the segment belongs to the next one, which has another q.
    float const sx{segmentX.tMin + u * (segmentX.tMax - segmentX.tMin)};
    sample.sx = std::min(sx, std::nextafter(segmentX.tMax, segmentX.tMin));
    // P now covers the flight, so the PDF of x is m / P.
    sample.wx = P / Mx;
    return sample;
}
} // namespace detail

KIRA_HOST_DEVICE inline Spectrum Medium::Impl::transmittance(Ray const &worldRay) const noexcept {
    if (sigmaT.hmax() == 0.0F)
        return Spectrum{1.0F};

    Ray const volumeRay{detail::clipToVolume(density, worldToDensity, worldRay)};
    if (density.isGrid()) {
        auto const sampler = IndependentSampler::Impl::fromSeed(hashFloats(
            volumeRay.origin.x(), volumeRay.origin.y(), volumeRay.origin.z(), //
            volumeRay.direction.x(), volumeRay.direction.y(), volumeRay.direction.z()
        ));
        return density.dispatch([&](auto const &grid) {
            return ratioTracking(grid, volumeRay, sampler);
        });
    }
    return transmittance(volumeRay.maxDistance - volumeRay.minDistance);
}

KIRA_HOST_DEVICE inline MediumSample Medium::Impl::sampleFreeFlight(
    Ray const &worldRay, Spectrum const &throughput, Vec2f const &u
) const noexcept {
    if (sigmaT.hmax() == 0.0F)
        return {.scatters = false, .weight = Spectrum{1.0F}};

    Ray const volumeRay{detail::clipToVolume(density, worldToDensity, worldRay)};
    Spectrum const pRgb{throughput.abs() / throughput.abs().hsum()};

    if (density.isGrid()) {
        auto const sampler = IndependentSampler::Impl::fromSeed(hashFloats(u.x(), u.y()));
        return density.dispatch([&](auto const &grid) {
            return spectralTracking(grid, volumeRay, pRgb, u, sampler);
        });
    }
    return sampleHomogeneousFlight(volumeRay, pRgb, u);
}

KIRA_HOST_DEVICE inline Spectrum Medium::Impl::sampleEmission(
    Ray const &worldRay, MediumSample const &mediumSample, float u, Vec3f const &uFilter
) const noexcept {
    Ray const emissionRay{detail::clipToVolume(emission, worldToEmission, worldRay)};
    Ray const ray{detail::makeTrackingRay(emissionRay)};
    float const sEnd{
        mediumSample.scatters ? mediumSample.distance - emissionRay.minDistance : ray.maxDistance
    };
    if (ray.maxDistance <= 0.0F || sEnd < 0.0F)
        return Spectrum{0.0F};

    // The majorant m of a constant emission is one.
    float const q{1.0F / ray.maxDistance};
    float const P{std::min(sEnd, ray.maxDistance)};
    auto const [sx, qx, wx, qy] =
        emission.isGrid() ? detail::sampleEmissionDistance(emissionMajorantGrid, ray, sEnd, u)
                          : detail::EmissionDistanceSample{
                                .sx = u * P,
                                .qx = q,
                                .wx = P * q,
                                .qy = sEnd < ray.maxDistance ? q : 0.0F,
                            };

    // The balance heuristic combines x with y, whose rate is the extinction.
    Spectrum L{};
    if (qx > 0.0F) {
        // No flight scatters outside the clipped ray.
        Ray const densityRay{detail::clipToVolume(density, worldToDensity, worldRay)};
        float const t{emissionRay.minDistance + sx};
        Spectrum sigma{};
        if (t >= densityRay.minDistance && t < densityRay.maxDistance)
            sigma = sigmaT * density.eval3f(densityRay(t), uFilter);
        Spectrum const Lx{emissionScale * emission.eval3f(ray(sx), uFilter)};
        L = Lx * wx / (Spectrum{qx} + sigma);
    }
    if (qy > 0.0F) {
        Vec3f const uy{density.isGrid() ? mediumSample.uFilter : uFilter};
        Spectrum const Ly{emissionScale * emission.eval3f(ray(sEnd), uy)};
        L = L + Ly / (Spectrum{qy} + sigmaT * mediumSample.density);
    }
    return L;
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

KIRA_HOST_DEVICE inline Spectrum Medium::Impl::transmittance(float length) const noexcept {
    return (-sigmaT * length).exp();
}

KIRA_HOST_DEVICE inline MediumSample Medium::Impl::sampleHomogeneousFlight(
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
        .density = Spectrum{1.0F},
    };
}

template <typename Grid>
KIRA_HOST_DEVICE Spectrum Medium::Impl::ratioTracking(
    Grid const &grid, Ray const &volumeRay, IndependentSampler::Impl sampler
) const noexcept {
    auto const accessor = grid.getAccessor();
    Ray const trackingRay{detail::makeTrackingRay(volumeRay)};
    CollisionIterator collisionIter{
        MajorantIterator{densityMajorantGrid, trackingRay, sigmaT.hmax()}
    };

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
KIRA_HOST_DEVICE MediumSample Medium::Impl::spectralTracking(
    Grid const &grid, Ray const &volumeRay, Spectrum const &pRgb, Vec2f const &u,
    IndependentSampler::Impl sampler
) const noexcept {
    auto const accessor = grid.getAccessor();
    Ray const trackingRay{detail::makeTrackingRay(volumeRay)};
    CollisionIterator collisionIter{
        MajorantIterator{densityMajorantGrid, trackingRay, sigmaT.hmax()}
    };

    // Spectral tracking with history-aware probabilities from Kutz, Habel, Li, and Novák,
    // "Spectral and Decomposition Tracking for Rendering Heterogeneous Volumes", ACM TOG
    // (SIGGRAPH 2017).
    //
    // The flight passes every candidate so far with probability pRgb.dot(w), which only decreases.
    // It scatters where that falls below one cutoff.
    Spectrum w{1.0F};
    float const cutoff{1.0F - u.x()};
    float uDistance{u.y()};
    while (collisionIter.advance(uDistance)) {
        float const s{collisionIter.getDistance()};
        float const sigmaMaj{collisionIter.getSigmaMaj()};
        Vec3f const uFilter{sampler.get3D()};
        auto const d = grid.sample(accessor, trackingRay(s), uFilter);

        Spectrum const wT{w * (sigmaT * d / sigmaMaj)};
        float const pT{pRgb.dot(wT)};
        w = w - wT;
        if (pT > 0.0F && pRgb.dot(w) < cutoff)
            return {
                .scatters = true,
                .weight = wT / pT,
                .distance = volumeRay.minDistance + s,
                .density = Spectrum{d},
                .uFilter = uFilter,
            };

        uDistance = sampler.get1D();
    }

    return {.scatters = false, .weight = w / pRgb.dot(w)};
}
} // namespace flux
