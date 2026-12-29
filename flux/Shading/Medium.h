#pragma once

#include <cstdint>
#include <type_traits>

#include "flux/Core/EnumFlags.h"
#include "flux/Core/Math.h"
#include "flux/Core/Ray.h"
#include "flux/Scene/RenderObject.h"
#include "flux/Shading/Interaction.h"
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

/// \brief A homogeneous participating medium.
///
/// A medium without absorption and scattering is vacuum.
///
/// \par Properties
/// - \c sigma_a: optional nonnegative RGB absorption coefficient in inverse world units.
/// - \c sigma_s: optional nonnegative RGB scattering coefficient in inverse world units.
///
/// Both coefficients default to zero.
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
    };

    [[nodiscard]] Spectrum const &getSigmaA() const noexcept { return sigmaA_; }

    void setSigmaA(Spectrum const &sigmaA);

    [[nodiscard]] Spectrum const &getSigmaS() const noexcept { return sigmaS_; }

    void setSigmaS(Spectrum const &sigmaS);

    [[nodiscard]] Impl getImpl() const noexcept;

private:
    Medium(TXContext &tx, kira::Properties const &props);

    Spectrum sigmaA_{};
    Spectrum sigmaS_{};
};

/// \brief The medium that render kernels read.
struct Medium::Impl {
    /// RGB absorption coefficient in inverse world units.
    Spectrum sigmaA{};

    /// RGB scattering coefficient in inverse world units.
    Spectrum sigmaS{};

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
    [[nodiscard]] KIRA_HOST_DEVICE Spectrum transmittance(float length) const noexcept;
};

template <> inline constexpr bool isEnumFlags<Medium::DirtyBits> = true;

static_assert(std::is_standard_layout_v<Medium::Impl>);
static_assert(std::is_trivially_copyable_v<Medium::Impl>);
} // namespace flux
