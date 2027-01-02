#pragma once

#include <array>
#include <cstdint>
#include <type_traits>

#include "flux/Core/EnumFlags.h"
#include "flux/Core/Math.h"
#include "flux/Core/MathUtils.h"
#include "flux/Core/Ray.h"
#include "flux/Sampling/Sampler.h"
#include "flux/Scene/MajorantGrid.h"
#include "flux/Scene/RenderObject.h"
#include "flux/Scene/Volume.h"
#include "flux/Shading/Interaction.h"
#include "flux/Shading/PhaseFunction.h"
#include "kira/Compiler.h"

namespace flux {
/// \brief A sample of a free flight, which either scatters or reaches the end of the ray.
struct MediumSample {
    bool scatters{};

    /// Factor for the throughput, without the albedo and the phase function.
    Spectrum weight{};

    /// Distance along the ray. Valid only if \c scatters.
    float distance{};

    /// Density where the flight scatters. Valid only if \c scatters.
    Spectrum density{};

    /// The filter draw that found \c density. Valid only if \c scatters and the density is a grid.
    Vec3f uFilter{};
};

/// \brief A participating medium, which absorbs, scatters, and emits light.
///
/// The extinction at a point is \c sigma_t times the density. The radiance that the medium emits
/// per world unit is \c emission_scale times the emission, whatever the density.
///
/// \par Properties
/// - \c sigma_t: optional number or RGB extinction in inverse world units, defaults to 1.
/// - \c albedo: optional Volume, the fraction of the extinction that scatters, defaults to 0.75.
/// - \c g: optional asymmetry of the phase function, between -1 and 1, defaults to 0.
/// - \c density: optional Volume other than a \c BlackbodyVolume, defaults to 1.
/// - \c emission: optional Volume, defaults to 0.
/// - \c emission_scale: optional number or RGB factor on the emission, defaults to 1.
/// - \c transform: optional row-major 3x4 matrix from the coordinates of the medium to the world.
class Medium final : public RenderObject {
    friend class TXContext;

public:
    struct Impl;

    /// \brief Properties of a medium that a setter can change.
    ///
    /// One bit per setter. A setter records its bit only when the value changes.
    enum class DirtyBits : std::uint32_t {
        None = 0,
        SigmaT = 1U << 0U,
        Albedo = 1U << 1U,
        G = 1U << 2U,
        Density = 1U << 3U,
        Transform = 1U << 4U,
        Emission = 1U << 5U,
        EmissionScale = 1U << 6U,
    };

    [[nodiscard]] Spectrum const &getSigmaT() const noexcept { return sigmaT_; }
    void setSigmaT(Spectrum const &sigmaT);

    [[nodiscard]] Ref<Volume const> const &getAlbedo() const noexcept { return albedo_; }
    /// \pre The volume is not null and belongs to the same Context.
    void setAlbedo(Ref<Volume const> albedo);

    [[nodiscard]] float getG() const noexcept { return g_; }
    void setG(float g);

    [[nodiscard]] Ref<Volume const> const &getDensity() const noexcept { return density_; }
    /// \pre The volume is not null, belongs to the same Context, and is no \c BlackbodyVolume.
    void setDensity(Ref<Volume const> density);

    [[nodiscard]] Ref<Volume const> const &getEmission() const noexcept { return emission_; }
    /// \pre The volume is not null and belongs to the same Context.
    void setEmission(Ref<Volume const> emission);

    [[nodiscard]] Spectrum const &getEmissionScale() const noexcept { return emissionScale_; }
    void setEmissionScale(Spectrum const &scale);

    /// \brief Returns the row-major transform from the coordinates of the medium to the world.
    [[nodiscard]] std::array<float, 12> const &getTransform() const noexcept { return transform_; }
    void setTransform(std::array<float, 12> const &transform) {
        setIfDifferent(transform_, makeInvertible(transform), DirtyBits::Transform);
    }

    /// \brief Chooses the brick width for the majorant grid of the density.
    [[nodiscard]] int computeDensityLog2BrickWidth() const noexcept;

    /// Brick width for the majorant grid of the emission.
    static constexpr int emissionLog2BrickWidth{3};

    /// \brief Returns an Impl that refers to the arrays of its arguments.
    ///
    /// \pre \p density, \p albedo, and \p emission are the Impls of the volumes of this medium.
    /// \pre Each majorant grid bounds its volume if that is a grid.
    [[nodiscard]] Impl makeImpl(
        Volume::Impl const &density, MajorantGrid const &densityMajorantGrid,
        Volume::Impl const &albedo, //
        Volume::Impl const &emission, MajorantGrid const &emissionMajorantGrid
    ) const noexcept;

private:
    Medium(TXContext &tx, kira::Properties const &props);

    void replaceVolume(Ref<Volume const> &property, Ref<Volume const> volume, DirtyBits bits);

    Spectrum sigmaT_{1.0F};
    Ref<Volume const> albedo_;
    float g_{};
    Ref<Volume const> density_;
    Ref<Volume const> emission_;
    Spectrum emissionScale_{1.0F};
    std::array<float, 12> transform_{
        1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F,
    };
};

/// \brief The medium that render kernels read.
struct Medium::Impl {
    /// RGB extinction in inverse world units, for a density of one.
    Spectrum sigmaT{};

    HGPhaseFunction phase{};

    /// A constant density is one here, with its value in \c sigmaT.
    Volume::Impl density{};

    /// Used only if \c density is a grid.
    MajorantGrid densityMajorantGrid{};

    /// Values above one count as one.
    Volume::Impl albedo{};

    /// Radiance per world unit, for an emission of one.
    Spectrum emissionScale{};

    /// A constant emission is one here, with its value in \c emissionScale.
    Volume::Impl emission{};

    /// Used only if \c emission is a grid.
    MajorantGrid emissionMajorantGrid{};

    /// Row-major 3x4 matrices from the world to the space of each volume.
    std::array<float, 12> worldToDensity{};
    std::array<float, 12> worldToAlbedo{};
    std::array<float, 12> worldToEmission{};

public:
    /// \brief Returns the fraction of light that crosses the medium along \p worldRay.
    ///
    /// For a grid, it is an estimate whose random numbers follow from \p worldRay.
    ///
    /// \pre The distances of \p worldRay are finite.
    [[nodiscard]] KIRA_HOST_DEVICE Spectrum transmittance(Ray const &worldRay) const noexcept;

    /// \brief Samples where a flight along \p worldRay scatters.
    ///
    /// \p throughput is that of the path before the flight. The sum of the magnitudes of
    /// its channels does not grow over the flight.
    ///
    /// \pre The distances of \p worldRay are finite. \p throughput has a nonzero channel. \p u is
    /// uniform in \f$[0,1)^2\f$.
    [[nodiscard]] KIRA_HOST_DEVICE MediumSample sampleFreeFlight(
        Ray const &worldRay, Spectrum const &throughput, Vec2f const &u
    ) const noexcept;

    [[nodiscard]] KIRA_HOST_DEVICE bool isEmissive() const noexcept {
        return emissionScale.hmax() > 0.0F;
    }

    /// \brief Estimates the radiance that the medium emits along the sampled flight.
    ///
    /// Its product with the throughput of the path after the flight is unbiased on average over
    /// flights.
    ///
    /// \pre \p mediumSample comes from \c sampleFreeFlight for \p worldRay. \p u and
    /// \p uFilter are uniform in \f$[0,1)\f$ and \f$[0,1)^3\f$.
    [[nodiscard]] KIRA_HOST_DEVICE Spectrum sampleEmission(
        Ray const &worldRay, MediumSample const &mediumSample, float u, Vec3f const &uFilter
    ) const noexcept;

    [[nodiscard]] KIRA_HOST_DEVICE MediumInteraction
    makeInteraction(Ray const &worldRay, float distance) const noexcept;

private:
    /// \brief Returns the transmittance where the density is one.
    [[nodiscard]] KIRA_HOST_DEVICE Spectrum transmittance(float length) const noexcept;

    /// \brief Samples a free flight where the density is one.
    ///
    /// \param pRgb Probability of sampling the distance from each channel.
    [[nodiscard]] KIRA_HOST_DEVICE MediumSample sampleHomogeneousFlight(
        Ray const &volumeRay, Spectrum const &pRgb, Vec2f const &u
    ) const noexcept;

    template <typename Grid>
    [[nodiscard]] KIRA_HOST_DEVICE MediumSample spectralTracking(
        Grid const &grid, Ray const &volumeRay, Spectrum const &pRgb, Vec2f const &u,
        IndependentSampler::Impl sampler
    ) const noexcept;
    template <typename Grid>
    [[nodiscard]] KIRA_HOST_DEVICE Spectrum ratioTracking(
        Grid const &grid, Ray const &volumeRay, IndependentSampler::Impl sampler
    ) const noexcept;
};

template <> inline constexpr bool isEnumFlags<Medium::DirtyBits> = true;

static_assert(std::is_standard_layout_v<Medium::Impl>);
static_assert(std::is_trivially_copyable_v<Medium::Impl>);
} // namespace flux
