#pragma once

#include <algorithm>
#include <cmath>
#include <numbers>

#include "flux/Core/MathUtils.h"
#include "flux/Shading/Frame.h"
#include "kira/Compiler.h"

namespace flux {
/// \brief A direction sampled from a phase function.
struct PhaseFunctionSample {
    Vec3f wi{};

    /// Solid-angle PDF of \c wi, and also the value of the phase function.
    float pdf{};
};

/// \brief The Henyey-Greenstein phase function.
///
/// \c wo and \c wi are unit vectors that point away from the scatter.
struct HGPhaseFunction {
    /// Largest magnitude of \c g.
    static constexpr float maxG{0.99F};

    /// Mean cosine of the angle between the directions before and after a scatter. Zero is
    /// isotropic, and a positive value scatters forward.
    float g{};

public:
    /// \brief Returns the value, which is also the solid-angle PDF of \c sample.
    [[nodiscard]] KIRA_HOST_DEVICE float eval(Vec3f const &wo, Vec3f const &wi) const noexcept {
        return eval(wo.dot(wi));
    }

    /// \pre Both components of \p u are uniform in \f$[0,1)\f$.
    [[nodiscard]] KIRA_HOST_DEVICE PhaseFunctionSample
    sample(Vec3f const &wo, Vec2f const &u) const noexcept {
        float cosTheta;
        if (std::abs(g) < 1.0e-3F) {
            cosTheta = 1.0F - 2.0F * u.x();
        } else {
            float const ratio{(1.0F - g * g) / (1.0F + g - 2.0F * g * u.x())};
            cosTheta = -(1.0F + g * g - ratio * ratio) / (2.0F * g);
        }

        float const sinTheta{std::sqrt(std::max(0.0F, 1.0F - cosTheta * cosTheta))};
        float sinPhi;
        float cosPhi;
        sinCos(2.0F * std::numbers::pi_v<float> * u.y(), sinPhi, cosPhi);

        return {
            .wi = Frame{wo}.toWorld({sinTheta * cosPhi, sinTheta * sinPhi, cosTheta}),
            .pdf = eval(cosTheta),
        };
    }

private:
    /// \brief Returns the value for the cosine of the angle between \c wo and \c wi.
    [[nodiscard]] KIRA_HOST_DEVICE float eval(float cosTheta) const noexcept {
        constexpr float inverse4Pi{0.25F * std::numbers::inv_pi_v<float>};
        float const denominator{1.0F + g * g + 2.0F * g * cosTheta};
        return inverse4Pi * (1.0F - g * g) / (denominator * std::sqrt(denominator));
    }
};
} // namespace flux
