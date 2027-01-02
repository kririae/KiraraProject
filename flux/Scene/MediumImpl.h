#pragma once

#include <cmath>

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
        float const margin{1.0F / static_cast<float>(64 << grid.log2BrickWidth)};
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

/// \brief A distance sampled in proportion to the emission majorant.
struct EmissionDistanceSample {
    float s{};
    /// Reciprocal of the PDF. Zero if the ray meets no emission.
    float invPdf{};
};

/// \pre \p ray starts at zero. \p u is uniform in \f$[0,1)\f$.
[[nodiscard]] KIRA_HOST_DEVICE inline EmissionDistanceSample
sampleEmissionDistance(MajorantGrid const &grid, Ray const &ray, float u) noexcept {
    MajorantIterator iter{grid, ray, 1.0F};
    MajorantSegment sampledSegment{};
    // The integral of the majorant so far.
    float P{0.0F};

    for (int step{0}; step < MajorantIterator::maxSteps && iter.advance(); ++step) {
        auto const &segment = iter.getSegment();
        float const dP{segment.majorant * (segment.tMax - segment.tMin)};
        if (dP == 0.0F)
            continue;

        // Weighted reservoir sampling. Either branch leaves u uniform.
        P += dP;
        float const uP{u * P};
        if (uP < dP) {
            sampledSegment = segment;
            u = uP / dP;
        } else {
            u = (uP - dP) / (P - dP);
        }
    }

    if (P == 0.0F)
        return {};
    return {
        .s = sampledSegment.tMin + u * (sampledSegment.tMax - sampledSegment.tMin),
        .invPdf = P / sampledSegment.majorant,
    };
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
    Ray const &worldRay, MediumSample const &mediumSample, float u
) const noexcept {
    Ray flightRay{worldRay};
    if (mediumSample.scatters)
        flightRay.maxDistance = mediumSample.distance;

    Ray const ray{
        detail::makeTrackingRay(detail::clipToVolume(emission, worldToEmission, flightRay))
    };
    auto const [s, invPdf] =
        emission.isGrid()
            ? detail::sampleEmissionDistance(emissionMajorantGrid, ray, u)
            : detail::EmissionDistanceSample{.s = u * ray.maxDistance, .invPdf = ray.maxDistance};
    if (invPdf == 0.0F)
        return Spectrum{0.0F};
    return emissionScale * emission.eval3f(ray(s)) * invPdf;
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
    Grid const &grid, Ray const &volumeRay, Spectrum const &pRgb, Vec2f u,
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
