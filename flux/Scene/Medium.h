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

    /// Factor that the flight applies to the throughput. At a scatter it includes the scattering
    /// coefficient, but not the phase function.
    Spectrum weight{};

    /// Meaningful only if \c scatters.
    MediumInteraction intr{};
};

/// \brief A participating medium, which gives each point of the world its coefficients.
///
/// The density at a point multiplies both coefficients. Where it is zero, the medium is vacuum.
///
/// \par Properties
/// - \c sigma_a: optional nonnegative RGB absorption coefficient in inverse world units.
/// - \c sigma_s: optional nonnegative RGB scattering coefficient in inverse world units.
/// - \c g: optional asymmetry of the phase function, between -1 and 1.
/// - \c density: optional inline Volume. Without it, the density is one everywhere.
/// - \c transform: optional row-major 3x4 matrix from the coordinates of the density to the world.
///
/// Both coefficients and \c g default to zero.
class Medium final : public RenderObject {
    friend class TXContext;

public:
    struct Impl;

    /// \brief Properties of a medium that a setter can change.
    ///
    /// One bit per setter. A setter records its bit only when the value changes.
    enum class DirtyBits : std::uint32_t {
        None = 0,
        SigmaA = 1U << 0U,
        SigmaS = 1U << 1U,
        G = 1U << 2U,
        Density = 1U << 3U,
        Transform = 1U << 4U,
    };

    [[nodiscard]] Spectrum const &getSigmaA() const noexcept { return sigmaA_; }

    void setSigmaA(Spectrum const &sigmaA);

    [[nodiscard]] Spectrum const &getSigmaS() const noexcept { return sigmaS_; }

    void setSigmaS(Spectrum const &sigmaS);

    [[nodiscard]] float getG() const noexcept { return g_; }

    void setG(float g);

    /// \brief Returns the density, or an empty reference if it is one everywhere.
    [[nodiscard]] Ref<Volume const> getDensity() const noexcept { return density_; }

    /// \pre \p density is empty or belongs to the same Context.
    void setDensity(Ref<Volume const> density);

    /// \brief Returns the row-major transform from the coordinates of the density to the world.
    [[nodiscard]] std::array<float, 12> const &getTransform() const noexcept { return transform_; }

    void setTransform(std::array<float, 12> const &transform) {
        setIfDifferent(transform_, transform, DirtyBits::Transform);
    }

    [[nodiscard]] Impl getImpl() const noexcept;

private:
    Medium(TXContext &tx, kira::Properties const &props);

    Spectrum sigmaA_{};
    Spectrum sigmaS_{};
    float g_{};
    Ref<Volume const> density_;
    std::array<float, 12> transform_{
        1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F,
    };
};

/// \brief The medium that render kernels read.
struct Medium::Impl {
    /// RGB absorption coefficient in inverse world units.
    Spectrum sigmaA{};

    /// RGB scattering coefficient in inverse world units.
    Spectrum sigmaS{};

    HGPhaseFunction phase{};

    Volume::Impl density{};

    /// \brief Row-major 3x4 matrix.
    std::array<float, 12> worldToVolume{};

public:
    /// \brief Returns the fraction of light that crosses the medium along \p ray.
    ///
    /// \pre The distances of \p ray are finite.
    [[nodiscard]] KIRA_HOST_DEVICE Spectrum transmittance(Ray const &ray) const noexcept;

    /// \brief Samples where a flight along \p ray scatters.
    ///
    /// \p throughput is that of the path before the flight. The channel that samples the distance
    /// is chosen by the share of its magnitude. The sum of the magnitudes does not grow over the
    /// flight.
    ///
    /// \pre The distances of \p ray are finite. \p throughput has a nonzero channel. \p uChannel
    /// and \p uDistance are uniform in \f$[0,1)\f$.
    [[nodiscard]] KIRA_HOST_DEVICE FreeFlightSample sampleFreeFlight(
        Ray const &ray, Spectrum const &throughput, float uChannel, float uDistance
    ) const noexcept;

private:
    /// \brief Shortens \p ray to its part inside \p bounds, which are in the coordinates of the
    /// density.
    [[nodiscard]] KIRA_HOST_DEVICE Ray clipRay(Bounds3f const &bounds, Ray ray) const noexcept;

    /// \brief Returns the transmittance over \p length where the density is one.
    [[nodiscard]] KIRA_HOST_DEVICE Spectrum transmittance(float length) const noexcept;

    [[nodiscard]] KIRA_HOST_DEVICE Spectrum
    transmittance(ConstantVolume, Ray const &ray) const noexcept;

    [[nodiscard]] KIRA_HOST_DEVICE Spectrum
    transmittance(BoxVolume::Impl const &box, Ray const &ray) const noexcept;

    [[nodiscard]] KIRA_HOST_DEVICE FreeFlightSample sampleFreeFlight(
        ConstantVolume, //
        Ray const &ray, Spectrum const &throughput, float uChannel, float uDistance
    ) const noexcept;

    [[nodiscard]] KIRA_HOST_DEVICE FreeFlightSample sampleFreeFlight(
        BoxVolume::Impl const &box, //
        Ray const &ray, Spectrum const &throughput, float uChannel, float uDistance
    ) const noexcept;
};

template <> inline constexpr bool isEnumFlags<Medium::DirtyBits> = true;

static_assert(std::is_standard_layout_v<Medium::Impl>);
static_assert(std::is_trivially_copyable_v<Medium::Impl>);
} // namespace flux
