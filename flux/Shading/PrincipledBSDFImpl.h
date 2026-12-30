#pragma once

/// \file flux/Shading/PrincipledBSDFImpl.h
/// \brief Disney/Burley Principled BSDF implementation.
///
/// Directions point away from the surface and use a shading-local frame whose
/// normal is the positive z axis. The implementation follows these papers:
/// - Burley, "Physically-Based Shading at Disney", SIGGRAPH 2012 Courses.
/// - Burley, "Extending the Disney BRDF to a BSDF with Integrated Subsurface Scattering",
///   SIGGRAPH 2015 Courses.
/// - Walter, Marschner, Li, and Torrance, "Microfacet Models for Refraction through Rough
///   Surfaces", EGSR 2007, for rough transmission.

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

#include "flux/Core/MathUtils.h"
#include "flux/Sampling/Warp.h"
#include "flux/Shading/BSDF.h"
#include "flux/Shading/Fresnel.h"
#include "flux/Shading/Microfacet.h"

namespace flux::principled {
struct Parameters {
    Spectrum baseColor;       // (1)
    float roughness;          // (2)
    float metallic;           // (3)
    float specTrans;          // (4)
    float specTint;           // (5)
    float sheen;              // (6)
    float sheenTint;          // (7)
    float flatness;           // (8)
    float clearcoat;          // (9)
    float clearcoatRoughness; // (10)
    float eta;                // (11)
};

struct LobeWeights {
    float diffuse{};
    float clearcoat{};
    float specular{};
};

/// The main microfacet term is one sampling family. Reflection and
/// transmission are selected from the sampled normal using exact Fresnel.
[[nodiscard]] KIRA_HOST_DEVICE inline LobeWeights
lobeWeights(bool frontSide, float brdfWeight, float bsdfWeight, float clearcoat) noexcept {
    if (!frontSide) {
        if (bsdfWeight > 0.0F)
            return {.specular = 1.0F};
        return {};
    }

    auto result = LobeWeights{
        .diffuse = brdfWeight,
        .clearcoat = 0.25F * clearcoat,
        .specular = 1.0F,
    };
    auto const total = result.diffuse + result.clearcoat + result.specular;
    result.diffuse /= total;
    result.clearcoat /= total;
    result.specular /= total;
    return result;
}

struct SpecularWeights {
    float reflection{};
    float transmission{};
};

/// Splits the main GGX family after sampling its normal. The two weights sum
/// to one whenever that family is active.
[[nodiscard]] KIRA_HOST_DEVICE inline SpecularWeights
specularWeights(bool frontSide, float bsdfWeight, float F) noexcept {
    if (bsdfWeight == 0.0F)
        return frontSide ? SpecularWeights{.reflection = 1.0F} : SpecularWeights{};
    if (!frontSide)
        return {.reflection = F, .transmission = 1.0F - F};

    auto const transmission = bsdfWeight * (1.0F - F);
    return {.reflection = 1.0F - transmission, .transmission = transmission};
}

[[nodiscard]] KIRA_HOST_DEVICE inline float gtr1(Vec3f const &m, float alpha) noexcept {
    if (m.z() <= 0.0F)
        return 0.0F;
    if (alpha >= 0.9999F)
        return std::numbers::inv_pi_v<float>;

    auto const alpha2 = alpha * alpha;
    auto const denom =
        std::numbers::pi_v<float> * std::log(alpha2) * (1.0F + (alpha2 - 1.0F) * m.z() * m.z());
    auto const value = (alpha2 - 1.0F) / denom;
    return value * m.z() > 1.0e-20F ? value : 0.0F;
}

[[nodiscard]] KIRA_HOST_DEVICE inline Vec3f sampleGTR1(Vec2f const &u, float alpha) noexcept {
    auto const cosTheta2 = [&] {
        if (alpha >= 0.9999F)
            return 1.0F - u.y();
        auto const alpha2 = alpha * alpha;
        return (1.0F - std::pow(alpha2, 1.0F - u.y())) / (1.0F - alpha2);
    }();
    auto const sinTheta = std::sqrt(std::max(0.0F, 1.0F - cosTheta2));
    auto const cosTheta = std::sqrt(std::max(0.0F, cosTheta2));
    auto const phi = 2.0F * std::numbers::pi_v<float> * u.x();
    return {std::cos(phi) * sinTheta, std::sin(phi) * sinTheta, cosTheta};
}

[[nodiscard]] KIRA_HOST_DEVICE inline float clearcoatG1(Vec3f const &v) noexcept {
    constexpr auto alpha = 0.25F;
    auto const tanTheta2 = (1.0F - v.z() * v.z()) / (v.z() * v.z());
    return 2.0F / (1.0F + std::sqrt(1.0F + alpha * alpha * tanTheta2));
}

[[nodiscard]] KIRA_HOST_DEVICE inline Spectrum principledFresnel(
    Parameters const &params, bool frontSide, float F, float cosTheta, float bsdfWeight
) noexcept {
    if (!frontSide)
        return Spectrum{bsdfWeight * F};

    auto result = schlick(params.baseColor, cosTheta) * params.metallic;

    if (params.specTint > 0.0F) {
        auto const lum = luminance(params.baseColor);
        auto const tint = lum > 0.0F ? params.baseColor / lum : Spectrum{1.0F};
        auto const r0 = (params.eta - 1.0F) / (params.eta + 1.0F);
        result = result +
                 schlick(tint * (r0 * r0), cosTheta) * ((1.0F - params.metallic) * params.specTint);
    }

    return result + Spectrum{(1.0F - params.metallic) * (1.0F - params.specTint) * F};
}

/// \brief The Principled lobes at one hit for one outgoing direction.
struct Scattering {
    Parameters params;
    Vec3f wo;
    float mainAlpha;
    float clearcoatAlpha;
    bool frontSide{wo.z() > 0.0F};
    float etaNext{frontSide ? params.eta : 1.0F / params.eta};
    float brdfWeight{(1.0F - params.metallic) * (1.0F - params.specTrans)};
    float bsdfWeight{(1.0F - params.metallic) * params.specTrans};
    LobeWeights lobes{lobeWeights(frontSide, brdfWeight, bsdfWeight, params.clearcoat)};
    GGXDistribution ggx{mainAlpha};

public:
    [[nodiscard]] KIRA_HOST_DEVICE bool canScatter() const noexcept {
        return wo.z() != 0.0F && (frontSide || bsdfWeight != 0.0F);
    }

    [[nodiscard]] KIRA_HOST_DEVICE BSDFEvaluation evalAndPdf(Vec3f const &wi) const noexcept;
    [[nodiscard]] KIRA_HOST_DEVICE BSDFResult
    execute(Vec3f const &wi, bool eval, float u1, Vec2f const &u2) const noexcept;
    [[nodiscard]] KIRA_HOST_DEVICE BSDFGuide computeGuide() const noexcept;

private:
    /// \brief Samples a direction. A continuous sample has neither a weight nor a PDF yet.
    [[nodiscard]] KIRA_HOST_DEVICE BSDFSample
    sampleDirection(float u1, Vec2f const &u2) const noexcept;

    [[nodiscard]] KIRA_HOST_DEVICE Spectrum sheenColor() const noexcept {
        auto const lum = luminance(params.baseColor);
        auto const tint = lum > 0.0F ? params.baseColor / lum : Spectrum{1.0F};
        return Spectrum{1.0F} + (tint - Spectrum{1.0F}) * params.sheenTint;
    }
};

KIRA_HOST_DEVICE inline BSDFEvaluation Scattering::evalAndPdf(Vec3f const &wi) const noexcept {
    auto const cosWo = wo.z();
    auto const cosWi = wi.z();
    if (cosWo == 0.0F || cosWi == 0.0F)
        return {};

    auto const geometry = makeMicrofacetGeometry(wo, wi, etaNext);
    if (!geometry.valid)
        return {};

    auto const F = std::get<0>(fresnelDielectric(std::abs(geometry.woDotM), etaNext));
    auto const specular = specularWeights(frontSide, bsdfWeight, F);
    auto const D = ggx.eval(geometry.m);
    auto const G1 = ggx.smithG1(wo);
    auto const G = G1 * ggx.smithG1(wi);
    auto const microfacetPdf =
        G1 * D * std::abs(geometry.woDotM) / std::abs(cosWo) * geometry.dMdWi;

    auto result = BSDFEvaluation{};

    if (geometry.reflection) {
        auto const Fr =
            principledFresnel(params, frontSide, F, std::abs(geometry.woDotM), bsdfWeight);
        result.value = result.value + Fr * (D * G / (4.0F * std::abs(cosWo)));
        result.pdf += lobes.specular * specular.reflection * microfacetPdf;
    } else if (specular.transmission > 0.0F) {
        auto const denom = geometry.wiDotM + geometry.woDotM / etaNext;
        auto const factor = (1.0F - F) * D * G *
                            std::abs(geometry.wiDotM * geometry.woDotM / (cosWo * denom * denom)) /
                            (etaNext * etaNext);
        result.value = result.value + params.baseColor.sqrt() * (bsdfWeight * factor);
        result.pdf += lobes.specular * specular.transmission * microfacetPdf;
    }

    if (!geometry.reflection || !frontSide)
        return result;

    // GTR1 clearcoat uses a fixed GGX masking roughness.
    if (params.clearcoat > 0.0F) {
        auto const Dc = gtr1(geometry.m, clearcoatAlpha);
        auto const Fc = schlick(0.04F, std::abs(geometry.woDotM));
        auto const Gc = clearcoatG1(wo) * clearcoatG1(wi);
        result.value =
            result.value + Spectrum{0.25F * params.clearcoat * Fc * Dc * Gc * std::abs(cosWi)};
        result.pdf += lobes.clearcoat * Dc * geometry.m.z() * geometry.dMdWi;
    }

    if (brdfWeight <= 0.0F)
        return result;

    // Burley diffuse includes retro-reflection and the optional fake-subsurface term.
    auto const woWeight = schlickWeight(std::abs(cosWo));
    auto const wiWeight = schlickWeight(std::abs(cosWi));
    auto const wiDotM = geometry.m.dot(wi);
    auto const retro = 2.0F * params.roughness * wiDotM * wiDotM;
    auto const diffuse = (1.0F - 0.5F * woWeight) * (1.0F - 0.5F * wiWeight);
    auto const retroReflection =
        retro * (woWeight + wiWeight + woWeight * wiWeight * (retro - 1.0F));
    auto diffuseShape = diffuse + retroReflection;

    if (params.flatness > 0.0F) {
        auto const fss90 = 0.5F * retro;
        auto const fssWo = 1.0F + (fss90 - 1.0F) * woWeight;
        auto const fssWi = 1.0F + (fss90 - 1.0F) * wiWeight;
        auto const subsurface =
            1.25F * (fssWo * fssWi * (1.0F / (std::abs(cosWo) + std::abs(cosWi)) - 0.5F) + 0.5F);
        diffuseShape += (subsurface - diffuseShape) * params.flatness;
    }

    result.value = result.value + params.baseColor * (brdfWeight * std::abs(cosWi) *
                                                      std::numbers::inv_pi_v<float> * diffuseShape);
    result.pdf += lobes.diffuse * cosineHemispherePdf(wi);

    if (params.sheen > 0.0F) {
        result.value =
            result.value + sheenColor() * (params.sheen * (1.0F - params.metallic) *
                                           schlickWeight(std::abs(wiDotM)) * std::abs(cosWi));
    }

    return result;
}

KIRA_HOST_DEVICE inline BSDFSample
Scattering::sampleDirection(float u1, Vec2f const &u2) const noexcept {
    auto wi = Vec3f{};
    auto lobe = BSDFLobe::None;
    auto sampleEta = 1.0F;

    if (u1 < lobes.diffuse) {
        wi = cosineSampleHemisphere(u2);
        lobe = BSDFLobe::DiffuseReflection;
    } else if (u1 < lobes.diffuse + lobes.clearcoat) {
        wi = reflect(wo, sampleGTR1(u2, clearcoatAlpha));
        lobe = BSDFLobe::GlossyReflection;
    } else {
        // Reflection and transmission share one sampled GGX normal.
        auto const orientedWo = frontSide ? wo : -wo;
        auto const sampledM = ggx.sample(orientedWo, u2);
        auto const m = frontSide ? sampledM : -sampledM;
        auto const [F, cosThetaT, invEta] = fresnelDielectric(std::abs(wo.dot(m)), etaNext);
        auto const weights = specularWeights(frontSide, bsdfWeight, F);
        auto const uSpecular = (u1 - lobes.diffuse - lobes.clearcoat) / lobes.specular;

        if (uSpecular < weights.transmission) {
            if (etaNext == 1.0F) {
                auto const transmissionProb = lobes.specular * weights.transmission;
                return {
                    .weight = params.baseColor.sqrt() * (bsdfWeight / transmissionProb),
                    .wi = -wo,
                    .pdf = transmissionProb,
                    .eta = 1.0F,
                    .lobe = BSDFLobe::DeltaTransmission,
                };
            }
            wi = refract(wo, m, cosThetaT, invEta);
            sampleEta = etaNext;
            lobe = BSDFLobe::GlossyTransmission;
        } else {
            wi = reflect(wo, m);
            lobe = BSDFLobe::GlossyReflection;
        }
    }

    return {.wi = wi, .eta = sampleEta, .lobe = lobe};
}

KIRA_HOST_DEVICE inline BSDFResult
Scattering::execute(Vec3f const &wi, bool eval, float u1, Vec2f const &u2) const noexcept {
    auto result = BSDFResult{.sample = sampleDirection(u1, u2)};
    auto &sample = result.sample;

    // Pass 0 evaluates the light, and pass 1 the sampled direction. The loop body holds the only
    // copy of evalAndPdf in the kernel.
    int const end{sample.isDelta() ? 1 : 2};
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
    for (int pass{eval ? 0 : 1}; pass < end; ++pass) {
        Vec3f const direction{pass == 0 ? wi : sample.wi};
        auto const evaluation = evalAndPdf(direction);
        if (pass == 0) {
            result.evaluation = evaluation;
        } else if (evaluation.pdf <= 0.0F) {
            sample = {};
        } else {
            sample.weight = evaluation.value / evaluation.pdf;
            sample.pdf = evaluation.pdf;
        }
    }
    return result;
}

[[nodiscard]] KIRA_HOST_DEVICE inline float computeGuideDiffuseWeight(float alpha) noexcept {
    auto const t = saturate(alpha / 0.15F);
    return t * t * (3.0F - 2.0F * t);
}

/// \brief Fits the hemispherical integral of the Schlick sheen weight times the incoming cosine.
[[nodiscard]] KIRA_HOST_DEVICE inline float sheenAlbedo(float cosWo) noexcept {
    auto const t = 1.0F - cosWo;
    return 0.00026F + t * (0.00632F + t * (0.02941F + t * (0.02421F + t * 0.02828F)));
}

KIRA_HOST_DEVICE inline BSDFGuide Scattering::computeGuide() const noexcept {
    auto const cosWo = std::abs(wo.z());
    auto const F = std::get<0>(fresnelDielectric(cosWo, etaNext));
    auto const reflection = saturate(principledFresnel(params, frontSide, F, cosWo, bsdfWeight));
    auto const transmission = bsdfWeight > 0.0F
                                  ? saturate(params.baseColor.sqrt() * (bsdfWeight * (1.0F - F)))
                                  : Spectrum{};
    auto const reflectionWeight = computeGuideDiffuseWeight(mainAlpha);
    auto const transmissionWeight = etaNext == 1.0F ? 0.0F : reflectionWeight;
    auto diffuse = reflection * reflectionWeight + transmission * transmissionWeight;
    auto specular =
        reflection * (1.0F - reflectionWeight) + transmission * (1.0F - transmissionWeight);

    if (frontSide && params.clearcoat > 0.0F) {
        auto const coat = Spectrum{saturate(0.25F * params.clearcoat * schlick(0.04F, cosWo))};
        auto const coatWeight = computeGuideDiffuseWeight(clearcoatAlpha);
        diffuse = diffuse + coat * coatWeight;
        specular = specular + coat * (1.0F - coatWeight);
    }
    if (frontSide && brdfWeight > 0.0F) {
        diffuse = diffuse + saturate(params.baseColor * brdfWeight);
        if (params.sheen > 0.0F)
            diffuse = diffuse +
                      sheenColor() * (params.sheen * (1.0F - params.metallic) * sheenAlbedo(cosWo));
    }

    return {.diffuseAlbedo = saturate(diffuse), .specularAlbedo = saturate(specular)};
}

template <typename Evaluator>
[[nodiscard]] KIRA_HOST_DEVICE inline Scattering makeScattering(
    PrincipledBSDF::Impl const &bsdf, ShadingContext const &ctx, Vec3f const &wo
) noexcept {
    auto const params = Parameters{
        .baseColor = saturate(bsdf.baseColor.template eval3f<Evaluator>(ctx.texture)), // (1)
        .roughness = saturate(bsdf.roughness.template eval1f<Evaluator>(ctx.texture)), // (2)
        .metallic = saturate(bsdf.metallic.template eval1f<Evaluator>(ctx.texture)),   // (3)
        .specTrans = saturate(bsdf.specTrans.template eval1f<Evaluator>(ctx.texture)), // (4)
        .specTint = saturate(bsdf.specTint.template eval1f<Evaluator>(ctx.texture)),   // (5)
        .sheen = saturate(bsdf.sheen.template eval1f<Evaluator>(ctx.texture)),         // (6)
        .sheenTint = saturate(bsdf.sheenTint.template eval1f<Evaluator>(ctx.texture)), // (7)
        .flatness = saturate(bsdf.flatness.template eval1f<Evaluator>(ctx.texture)),   // (8)
        .clearcoat = saturate(bsdf.clearcoat.template eval1f<Evaluator>(ctx.texture)), // (9)
        .clearcoatRoughness =
            saturate(bsdf.clearcoatRoughness.template eval1f<Evaluator>(ctx.texture)), // (10)
        .eta = std::max(bsdf.eta, std::numeric_limits<float>::denorm_min()),           // (11)
    };
    return {
        .params = params,
        .wo = wo,
        .mainAlpha = std::max(params.roughness * params.roughness, ctx.minMicrofacetAlpha),
        .clearcoatAlpha =
            std::max(0.001F + 0.099F * params.clearcoatRoughness, ctx.minMicrofacetAlpha),
    };
}
} // namespace flux::principled

namespace flux {
template <typename Evaluator>
KIRA_HOST_DEVICE inline BSDFResult PrincipledBSDF::Impl::execute(
    ShadingContext const &ctx, Vec3f const &wo, Vec3f const &wi, bool eval, float u1,
    Vec2f const &u2
) const noexcept {
    auto const scattering = principled::makeScattering<Evaluator>(*this, ctx, wo);
    if (!scattering.canScatter())
        return {};

    return scattering.execute(wi, eval, u1, u2);
}

template <typename Evaluator>
KIRA_HOST_DEVICE inline BSDFGuideSample PrincipledBSDF::Impl::sampleGuide(
    ShadingContext const &ctx, Vec3f const &wo, float u1, Vec2f const &u2
) const noexcept {
    auto const scattering = principled::makeScattering<Evaluator>(*this, ctx, wo);
    if (!scattering.canScatter())
        return {};

    auto const guide = scattering.computeGuide();
    return {
        .guide = guide,
        .continuation = guide.specularAlbedo.hmax() > 0.0F
                            ? scattering.execute({}, false, u1, u2).sample
                            : BSDFSample{},
    };
}
} // namespace flux
