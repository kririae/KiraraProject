import flux_material;
import flux_context;
import shader;

__target_intrinsic(cuda, "flux::OptixBSDFSample") struct OptixBSDFSample
{
    __target_intrinsic(cuda, "weight") float3 weight;
    __target_intrinsic(cuda, "wi") float3 wi;
    __target_intrinsic(cuda, "pdf") float pdf;
    __target_intrinsic(cuda, "eta") float eta;
    __target_intrinsic(cuda, "lobe") uint lobe;
};

OptixBSDFSample toOptixSample(BSDFSample value)
{
    OptixBSDFSample converted;
    converted.weight = value.weight;
    converted.wi = value.wi;
    converted.pdf = value.pdf;
    converted.eta = value.eta;
    converted.lobe = uint(value.lobe);
    return converted;
}

__target_intrinsic(cuda, "flux::OptixBSDFResult") struct OptixBSDFResult
{
    __target_intrinsic(cuda, "evaluation.value") float3 evaluationValue;
    __target_intrinsic(cuda, "evaluation.pdf") float evaluationPdf;
    __target_intrinsic(cuda, "sample") OptixBSDFSample sample;
};

__target_intrinsic(cuda, "flux::OptixGuideResult") struct OptixGuideResult
{
    __target_intrinsic(cuda, "guide.diffuseAlbedo") float3 diffuseAlbedo;
    __target_intrinsic(cuda, "guide.specularAlbedo") float3 specularAlbedo;
    __target_intrinsic(cuda, "continuation") OptixBSDFSample continuation;
};

[CudaDeviceExport]
OptixBSDFResult fluxExecuteBSDF(
    uint* words, ShadingContext ctx, float3 wo, float3 wi, bool eval, float u1, float2 u2)
{
    let result = execute(makeBSDF(words, ctx), wo, wi, eval, u1, u2);
    OptixBSDFResult converted;
    converted.evaluationValue = result.evaluation.value;
    converted.evaluationPdf = result.evaluation.pdf;
    converted.sample = toOptixSample(result.sample);
    return converted;
}

[CudaDeviceExport]
OptixGuideResult fluxSampleGuide(
    uint* words, ShadingContext ctx, float3 wo, float u1, float2 u2)
{
    let bsdf = makeBSDF(words, ctx);
    let guide = bsdf.computeGuide(wo);
    OptixGuideResult converted;
    converted.diffuseAlbedo = guide.diffuseAlbedo;
    converted.specularAlbedo = guide.specularAlbedo;
    BSDFSample continuation = {};
    if (any(guide.specularAlbedo > 0.0))
        continuation = execute(bsdf, wo, float3(0.0), false, u1, u2).sample;
    converted.continuation = toOptixSample(continuation);
    return converted;
}

[CudaDeviceExport]
float3 fluxEvaluateEDF(uint* words, ShadingContext ctx, float3 wo)
{
    return makeEDF(words, ctx).evaluate(fluxToShadingFrame(ctx, wo));
}
