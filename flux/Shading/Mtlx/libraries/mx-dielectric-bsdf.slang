#include "mx-prelude.slang"
#include "mx-ggx-refraction-sampler.slang"

static const int scatterModeR = 0;
static const int scatterModeT = 1;
static const int scatterModeRT = 2;

/// \brief MaterialX's \c dielectric_bsdf.
///
/// The microfacet BTDF is that of Walter, Marschner, Li, and Torrance, "Microfacet Models for
/// Refraction through Rough Surfaces", EGSR 2007.
public struct DielectricBSDF<let ScatterMode : int> : IBSDF
{
    public float weight;
    public float3 tint;
    public float ior;
    public float2 alpha;
    public bool retroreflective;
    public float thinfilmThickness;
    public float thinfilmIor;
    public float3 n;
    public float3 x;
    public float3 ng;
    public int distribution;

    /// The index of refraction across the surface from \p wo over that on its side.
    float eta(float3 wo) { return dot(wo, ng) >= 0.0 ? ior : 1.0 / ior; }

    static const bool transmits = ScatterMode != scatterModeR;

    /// The direction that the reflection is sampled and evaluated from.
    float3 view(float3 nf, float3 wo) { return retroreflective ? reflect(-wo, nf) : wo; }

    GGXRefractionSampler refractionSampler(float3 nf, float3 wo)
    {
        return GGXRefractionSampler.make(nf, x, alpha, eta(wo), ScatterMode == scatterModeRT);
    }

    /// Reflection evaluation and PDF for non-transmitting modes.
    BSDFEvaluation evalReflectionAndPdf(float3 nf, float3 wo, float3 wi)
    {
        let v = view(nf, wo);
        let nDotV = clamp(dot(nf, v), M_FLOAT_EPS, 1.0);
        let nDotL = clamp(dot(nf, wi), M_FLOAT_EPS, 1.0);
        let sampler = GGXReflectionSampler.make(nf, x, alpha);
        let h = normalize(wi + v);
        let vDotH = clamp(dot(v, h), M_FLOAT_EPS, 1.0);
        let D = mx_ggx_NDF(sampler.toLocal(h), alpha);
        let inv4NdotV = 0.25 / nDotV;
        let pdf = sampler.reflectionPdf(v, nDotV, D);

        if (weight < M_FLOAT_EPS)
            return {float3(0.0), pdf};

        let fd = mx_init_fresnel_dielectric(eta(wo), thinfilmThickness, thinfilmIor);
        let F = mx_compute_fresnel(vDotH, fd);
        let avgAlpha = mx_average_alpha(alpha);
        let G = mx_ggx_smith_G2(nDotL, nDotV, avgAlpha);
        let comp = mx_ggx_energy_compensation(nDotV, avgAlpha, F);
        let response = (D * inv4NdotV) * F * G * comp * max(tint, 0.0) * weight;
        return {response, pdf};
    }

    public BSDFEvaluation evalAndPdf(float3 wo, float3 wi)
    {
        let nf = mx_forward_facing_normal(n, wo);
        if (!transmits)
        {
            if (dot(nf, wi) <= 0.0)
                return {float3(0.0), 0.0};

            return evalReflectionAndPdf(nf, wo, wi);
        }

        let e = eta(wo);
        if (e == 1.0)
            return {float3(0.0), 0.0};

        let sampler = GGXRefractionSampler.make(nf, x, alpha, e, ScatterMode == scatterModeRT);
        let nDotV = clamp(dot(nf, wo), M_FLOAT_EPS, 1.0);
        if (dot(nf, wi) > 0.0)
        {
            let h = normalize(wo + wi);
            let rawVDotH = dot(wo, h);
            let D = mx_ggx_NDF(sampler.visible.toLocal(h), alpha);
            let inv4NdotV = 0.25 / nDotV;
            let pdf = sampler.reflectionProb(rawVDotH) * D * sampler.visible.maskingG1(wo) * inv4NdotV;

            if (weight < M_FLOAT_EPS || ScatterMode == scatterModeT)
                return {float3(0.0), pdf};

            let vDotH = clamp(rawVDotH, M_FLOAT_EPS, 1.0);
            let fd = mx_init_fresnel_dielectric(e, thinfilmThickness, thinfilmIor);
            let F = mx_compute_fresnel(vDotH, fd);
            let avgAlpha = mx_average_alpha(alpha);
            let nDotL = clamp(dot(nf, wi), M_FLOAT_EPS, 1.0);
            let G = mx_ggx_smith_G2(nDotL, nDotV, avgAlpha);
            let comp = mx_ggx_energy_compensation(nDotV, avgAlpha, F);
            let response = (D * inv4NdotV) * F * G * comp * max(tint, 0.0) * weight;
            return {response, pdf};
        }

        let geometry = sampler.refraction(wo, wi);
        if (!geometry.valid)
            return {float3(0.0), 0.0};

        let D = mx_ggx_NDF(sampler.visible.toLocal(geometry.h), alpha);
        let transmitted = 1.0 - sampler.reflectionProb(geometry.vDotH);
        let pdf = transmitted * (D * sampler.visible.maskingG1(wo) * geometry.vDotH / nDotV) *
                  geometry.dHdWi;

        if (weight < M_FLOAT_EPS)
            return {float3(0.0), pdf};

        let nDotL = clamp(-dot(nf, wi), M_FLOAT_EPS, 1.0);
        let G = mx_ggx_smith_G2(nDotL, nDotV, mx_average_alpha(alpha));
        let radianceScale = 1.0 / (sampler.eta * sampler.eta);
        let response = max(tint, 0.0) * weight * transmitted * D * G * geometry.vDotH / nDotV *
                       geometry.dHdWi * radianceScale;
        return {response, pdf};
    }

    public BSDFDirectionSample sampleDirection(float3 wo, float u1, float2 u2)
    {
        let nf = mx_forward_facing_normal(n, wo);
        if (transmits)
        {
            if (eta(wo) == 1.0)
            {
                let value = weight < M_FLOAT_EPS ? float3(0.0) : max(tint, 0.0) * weight;
                return {-wo, 1.0, BSDFLobe.DeltaTransmission, {value, 1.0}};
            }
            return refractionSampler(nf, wo).sample(wo, u1, u2);
        }

        let sampler = GGXReflectionSampler.make(nf, x, alpha);
        let wi = sampler.sample(view(nf, wo), u2);
        if (dot(nf, wi) <= 0.0)
            return {float3(0.0, 0.0, 1.0), 1.0, BSDFLobe.None};
        return {wi, 1.0, BSDFLobe.GlossyReflection};
    }

    float insideReflectance(float3 nf, float3 wo)
    {
        let nDotV = clamp(dot(nf, wo), M_FLOAT_EPS, 1.0);
        return weight * mx_fresnel_dielectric(nDotV, eta(wo));
    }

    /// From the inside, the reflected energy is the exact Fresnel reflectance, not MaterialX's fit.
    public float3 throughput(float3 wo)
    {
        if (ScatterMode == scatterModeT)
            return float3(1.0);

        let nf = mx_forward_facing_normal(n, wo);
        if (dot(wo, ng) >= 0.0)
        {
            if (weight < M_FLOAT_EPS)
                return float3(1.0);

            let v = view(nf, wo);
            let nDotV = clamp(dot(nf, v), M_FLOAT_EPS, 1.0);
            let vDotH = clamp(dot(v, normalize(nf + v)), M_FLOAT_EPS, 1.0);
            let e = eta(wo);
            let fd = mx_init_fresnel_dielectric(e, thinfilmThickness, thinfilmIor);
            let F0 = mx_ior_to_f0(e);
            let avgAlpha = mx_average_alpha(alpha);
            let F = mx_compute_fresnel(vDotH, fd);
            let comp = mx_ggx_energy_compensation(nDotV, avgAlpha, F);
            let dirAlbedo = mx_ggx_dir_albedo(nDotV, avgAlpha, F0, 1.0) * comp;
            return saturate(1.0 - dirAlbedo * weight);
        }

        return float3(saturate(1.0 - insideReflectance(nf, wo)));
    }

    public BSDFGuide computeGuide(float3 wo)
    {
        let avgAlpha = mx_average_alpha(alpha);
        let clampedTint = saturate(tint);
        if (transmits)
        {
            let albedo = weight < M_FLOAT_EPS ? float3(0.0) : clampedTint * saturate(weight);
            if (eta(wo) == 1.0)
                return {float3(0.0), albedo};
            return makeRoughnessGuide(albedo, avgAlpha);
        }

        if (dot(wo, ng) >= 0.0)
            return makeRoughnessGuide(clampedTint * (1.0 - throughput(wo)), avgAlpha);

        let nf = mx_forward_facing_normal(n, wo);
        return makeRoughnessGuide(clampedTint * saturate(insideReflectance(nf, wo)), avgAlpha);
    }
};

public DielectricBSDF<ScatterMode> makeDielectricBSDF<let ScatterMode : int>(
    float weight, float3 tint, float ior, float2 roughness, bool retroreflective,
    float thinfilmThickness, float thinfilmIor, float3 n, float3 x, float3 ng, int distribution)
{
    return {weight,
            tint,
            ior,
            makeGGXAlpha(roughness),
            retroreflective && ScatterMode == scatterModeR,
            thinfilmThickness,
            thinfilmIor,
            n,
            x,
            ng,
            distribution};
}
