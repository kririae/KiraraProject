#pragma once

#include <array>
#include <cstdint>
#include <type_traits>

#include "flux/Core/EnumFlags.h"
#include "flux/Core/Math.h"
#include "flux/Core/Ray.h"
#include "flux/Scene/RenderObject.h"
#include "flux/Scene/Volume.h"
#include "flux/Shading/Interaction.h"
#include "flux/Shading/PhaseFunction.h"
#include "kira/Compiler.h"

namespace flux {
/// \brief A sampled flight along a ray, which either scatters or reaches the end of the ray.
struct FreeFlightSample {
    bool scatters{};

    /// Factor for the throughput, without the albedo and the phase function.
    Spectrum weight{};

    /// Distance along the ray. Valid only if \c scatters.
    float distance{};
};

/// \brief A participating medium, which absorbs and scatters light.
///
/// The extinction at a point is \c sigma_t times the density.
///
/// \par Properties
/// - \c sigma_t: optional RGB extinction coefficient in inverse world units, defaults to 1.
/// - \c albedo: optional RGB fraction of the extinction that scatters, defaults to 0.75.
/// - \c g: optional asymmetry of the phase function, between -1 and 1, defaults to 0.
/// - \c density: optional inline Volume. Without it, the density is one everywhere.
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
    };

    [[nodiscard]] Spectrum const &getSigmaT() const noexcept { return sigmaT_; }
    void setSigmaT(Spectrum const &sigmaT);

    [[nodiscard]] Spectrum const &getAlbedo() const noexcept { return albedo_; }
    void setAlbedo(Spectrum const &albedo);

    [[nodiscard]] float getG() const noexcept { return g_; }
    void setG(float g);

    /// \brief Returns the density, or an empty reference if it is one everywhere.
    [[nodiscard]] Ref<Volume const> getDensity() const noexcept { return density_; }

    /// \pre \p density is empty or belongs to the same Context.
    void setDensity(Ref<Volume const> density);

    /// \brief Returns the row-major transform from the coordinates of the medium to the world.
    [[nodiscard]] std::array<float, 12> const &getTransform() const noexcept { return transform_; }
    void setTransform(std::array<float, 12> const &transform) {
        setIfDifferent(transform_, transform, DirtyBits::Transform);
    }

    [[nodiscard]] Impl getImpl() const noexcept;

private:
    Medium(TXContext &tx, kira::Properties const &props);

    Spectrum sigmaT_{};
    Spectrum albedo_{};
    float g_{};
    Ref<Volume const> density_;
    std::array<float, 12> transform_{
        1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F,
    };
};

/// \brief The medium that render kernels read.
struct Medium::Impl {
    /// RGB extinction in inverse world units, for a density of one.
    Spectrum sigmaT{};

    /// Fraction of the extinction that scatters.
    Spectrum albedo{};

    HGPhaseFunction phase{};

    /// One everywhere by default.
    Volume::Impl density{};

    /// Row-major 3x4 matrix from the world to the space in which \c density is looked up.
    std::array<float, 12> worldToVolume{};

public:
    /// \brief Returns the fraction of light that crosses the medium along \p worldRay.
    ///
    /// For a grid, it is an estimate whose random numbers follow from \p worldRay.
    ///
    /// \pre The distances of \p worldRay are finite.
    [[nodiscard]] KIRA_HOST_DEVICE Spectrum transmittance(Ray const &worldRay) const noexcept;

    [[nodiscard]] KIRA_HOST_DEVICE MediumInteraction
    makeInteraction(Ray const &worldRay, float distance) const noexcept;

    /// \brief Samples where a flight along \p worldRay scatters.
    ///
    /// \p throughput is that of the path before the flight. The sum of the magnitudes of
    /// its channels does not grow over the flight.
    ///
    /// \pre The distances of \p worldRay are finite. \p throughput has a nonzero channel. \p u is
    /// uniform in \f$[0,1)^2\f$.
    [[nodiscard]] KIRA_HOST_DEVICE FreeFlightSample sampleFreeFlight(
        Ray const &worldRay, Spectrum const &throughput, Vec2f const &u
    ) const noexcept;

private:
    /// \brief Transforms a ray to the space of the density, and clips it to the bounds.
    ///
    /// Distances stay in world units. A constant density does not change the ray.
    [[nodiscard]] KIRA_HOST_DEVICE Ray toVolumeSpace(Ray const &worldRay) const noexcept;

    /// \brief Returns the transmittance where the density is one.
    [[nodiscard]] KIRA_HOST_DEVICE Spectrum transmittance(float length) const noexcept;

    /// \brief Samples a free flight where the density is one.
    ///
    /// \param pRgb Probability of sampling the distance from each channel.
    [[nodiscard]] KIRA_HOST_DEVICE FreeFlightSample sampleHomogeneousFlight(
        Ray const &volumeRay, Spectrum const &pRgb, Vec2f const &u
    ) const noexcept;

    [[nodiscard]] KIRA_HOST_DEVICE FreeFlightSample spectralTracking(
        GridVolume::Impl const &grid, Ray const &volumeRay, Spectrum const &pRgb, Vec2f u
    ) const noexcept;
    [[nodiscard]] KIRA_HOST_DEVICE Spectrum
    ratioTracking(GridVolume::Impl const &grid, Ray const &volumeRay) const noexcept;
};

template <> inline constexpr bool isEnumFlags<Medium::DirtyBits> = true;

static_assert(std::is_standard_layout_v<Medium::Impl>);
static_assert(std::is_trivially_copyable_v<Medium::Impl>);
} // namespace flux
