#include "mx-prelude.slang"
#include "mx-ggx-reflection-sampler.slang"

/// \brief The reflection of MaterialX's \c mx_generalized_schlick_bsdf.
public struct GeneralizedSchlickBSDF : IBSDF
{
    public float weight;
    public float3 color0;
    public float3 color82;
    public float3 color90;
    public float exponent;
    public float2 alpha;
    public bool retroreflective;
    public float thinfilmThickness;
    public float thinfilmIor;
    public float3 n;
    public float3 x;
    public int distribution;
    public int scatterMode;

    /// The direction that the lobe is sampled and evaluated from.
    float3 view(float3 nf, float3 wo) { return retroreflective ? reflect(-wo, nf) : wo; }

    /// \brief Zero for a \p wi on the other side of the facing normal from \p wo.
    public BSDFEvaluation evalAndPdf(float3 wo, float3 wi)
    {
        let nf = mx_forward_facing_normal(n, wo);
        if (dot(nf, wi) <= 0.0)
            return {float3(0.0), 0.0};

        let v = view(nf, wo);
        let nDotV = clamp(dot(nf, v), M_FLOAT_EPS, 1.0);
        let nDotL = clamp(dot(nf, wi), M_FLOAT_EPS, 1.0);
        let sampler = GGXReflectionSampler.make(nf, x, alpha);
        let h = normalize(wi + v);
        let vDotH = clamp(dot(v, h), M_FLOAT_EPS, 1.0);
        let D = mx_ggx_NDF(sampler.toLocal(h), alpha);
        let inv4NdotV = 0.25 / nDotV;
        let pdf = sampler.reflectionPdf(v, nDotV, D);

        if (weight < M_FLOAT_EPS || scatterMode == 1)
            return {float3(0.0), pdf};

        let safeColor0 = max(color0, 0.0);
        let safeColor82 = max(color82, 0.0);
        let safeColor90 = max(color90, 0.0);
        let fd = mx_init_fresnel_schlick(
            safeColor0, safeColor82, safeColor90, exponent, thinfilmThickness, thinfilmIor);
        let F = mx_compute_fresnel(vDotH, fd);
        let avgAlpha = mx_average_alpha(alpha);
        let G = mx_ggx_smith_G2(nDotL, nDotV, avgAlpha);
        let comp = mx_ggx_energy_compensation(nDotV, avgAlpha, F);
        let response = (D * inv4NdotV) * F * G * comp * weight;
        return {response, pdf};
    }

    public BSDFDirectionSample sampleDirection(float3 wo, float u1, float2 u2)
    {
        let nf = mx_forward_facing_normal(n, wo);
        let wi = GGXReflectionSampler.make(nf, x, alpha).sample(view(nf, wo), u2);
        if (dot(nf, wi) <= 0.0)
            return {float3(0.0, 0.0, 1.0), 1.0, BSDFLobe.None};
        return {wi, 1.0, BSDFLobe.GlossyReflection};
    }

    /// Directional albedo before \c weight scaling.
    float3 directionalAlbedo(float3 wo)
    {
        let nf = mx_forward_facing_normal(n, wo);
        let v = view(nf, wo);
        let nDotV = clamp(dot(nf, v), M_FLOAT_EPS, 1.0);
        let vDotH = clamp(dot(v, normalize(nf + v)), M_FLOAT_EPS, 1.0);
        let safeColor0 = max(color0, 0.0);
        let safeColor82 = max(color82, 0.0);
        let safeColor90 = max(color90, 0.0);
        let fd = mx_init_fresnel_schlick(
            safeColor0, safeColor82, safeColor90, exponent, thinfilmThickness, thinfilmIor);
        let avgAlpha = mx_average_alpha(alpha);
        let F = mx_compute_fresnel(vDotH, fd);
        let comp = mx_ggx_energy_compensation(nDotV, avgAlpha, F);
        return mx_ggx_dir_albedo(nDotV, avgAlpha, safeColor0, safeColor90) * comp;
    }

    public float3 throughput(float3 wo)
    {
        if (weight < M_FLOAT_EPS || scatterMode == 1)
            return float3(1.0);

        let avgDirAlbedo = dot(directionalAlbedo(wo), float3(1.0 / 3.0));
        return saturate(float3(1.0 - avgDirAlbedo * weight));
    }

    public BSDFGuide computeGuide(float3 wo)
    {
        if (weight < M_FLOAT_EPS || scatterMode == 1)
            return {float3(0.0), float3(0.0)};

        let albedo = directionalAlbedo(wo) * saturate(weight);
        return makeRoughnessGuide(albedo, mx_average_alpha(alpha));
    }
};

public GeneralizedSchlickBSDF makeGeneralizedSchlickBSDF(
    float weight, float3 color0, float3 color82, float3 color90, float exponent, float2 roughness,
    bool retroreflective, float thinfilmThickness, float thinfilmIor, float3 n, float3 x,
    int distribution, int scatterMode)
{
    return {weight,
            color0,
            color82,
            color90,
            exponent,
            makeGGXAlpha(roughness),
            retroreflective,
            thinfilmThickness,
            thinfilmIor,
            n,
            x,
            distribution,
            scatterMode};
}
