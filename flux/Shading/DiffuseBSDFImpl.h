#pragma once

#include <numbers>

#include "flux/Core/MathUtils.h"
#include "flux/Sampling/Warp.h"
#include "flux/Shading/BSDF.h"

namespace flux {
template <typename Evaluator>
KIRA_HOST_DEVICE inline BSDFResult DiffuseBSDF::Impl::execute(
    ShadingContext const &ctx, Vec3f const &wo, Vec3f const &wi, bool eval,
    [[maybe_unused]] float u1, Vec2f const &u2
) const noexcept {
    if (wo.z() <= 0.0F)
        return {};

    auto const value = saturate(R.template eval3f<Evaluator>(ctx.texture));
    auto result = BSDFResult{};
    if (eval && wi.z() > 0.0F) {
        constexpr auto inversePi = std::numbers::inv_pi_v<float>;
        result.evaluation = {
            .value = value * (wi.z() * inversePi),
            .pdf = cosineHemispherePdf(wi),
        };
    }

    auto const sampledWi = cosineSampleHemisphere(u2);
    result.sample = {
        .weight = value,
        .wi = sampledWi,
        .pdf = cosineHemispherePdf(sampledWi),
        .eta = 1.0F,
        .lobe = BSDFLobe::DiffuseReflection,
    };
    return result;
}

template <typename Evaluator>
KIRA_HOST_DEVICE inline BSDFGuideSample DiffuseBSDF::Impl::sampleGuide(
    ShadingContext const &ctx, Vec3f const &wo, float, Vec2f const &
) const noexcept {
    if (wo.z() <= 0.0F)
        return {};
    return {.guide = {.diffuseAlbedo = saturate(R.template eval3f<Evaluator>(ctx.texture))}};
}
} // namespace flux
