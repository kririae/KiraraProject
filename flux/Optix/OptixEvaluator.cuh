#pragma once

#include <optix_device.h>

#include "flux/Optix/OptixImageTexture.cuh"
#include "flux/Optix/OptixLaunchParams.cuh"
#include "flux/Optix/OptixShaderCallable.h"
#include "flux/Shading/BSDF.h"

namespace {
struct OptixEvaluator {
    [[nodiscard]] KIRA_DEVICE static flux::Vec4f evalImageTexture(
        std::uint32_t index, flux::Vec2f uv, flux::Vec2f const &duvdx, flux::Vec2f const &duvdy
    ) noexcept {
        auto const &texture = optixLaunchParams.callable.imageTextures.getTexture(index);
        auto const value = texture.apply(texture.sample(
            make_float2(uv.x(), uv.y()), make_float2(duvdx.x(), duvdx.y()),
            make_float2(duvdy.x(), duvdy.y())
        ));
        return {value.x, value.y, value.z, value.w};
    }

    /// \brief Runs the callable of the shader EDF at EDF index \p index.
    [[nodiscard]] KIRA_DEVICE static flux::Spectrum evaluateShaderEDF(
        std::uint32_t index, flux::Vec2f const &uv, flux::Vec3f const &normal, flux::Vec3f const &wo
    ) noexcept {
        auto const binding = optixLaunchParams.scene.shaderEDFBindings[index];
        auto const radiance =
            optixDirectCall<float3, unsigned int, unsigned int, float2, float3, float3>(
                binding.slot, binding.wordOffset, binding.textureOffset,
                make_float2(uv.x(), uv.y()), make_float3(normal.x(), normal.y(), normal.z()),
                make_float3(wo.x(), wo.y(), wo.z())
            );
        return {radiance.x, radiance.y, radiance.z};
    }

    /// \brief Runs the callable of the shader BSDF at BSDF index \p index.
    [[nodiscard]] KIRA_DEVICE static flux::BSDFResult executeShaderBSDF(
        std::uint32_t index, flux::ShadingContext const &ctx, flux::Vec3f const &wo,
        flux::Vec3f const &wi, bool eval, float u1, flux::Vec2f const &u2
    ) noexcept {
        auto const binding = optixLaunchParams.scene.shaderBSDFBindings[index];
        auto const result = optixDirectCall<
            flux::OptixBSDFResult, unsigned int, flux::OptixShadingContext, float3, float3, bool,
            float, float2>(
            binding.slot, binding.wordOffset, makeOptixShadingContext(ctx, binding.textureOffset),
            make_float3(wo.x(), wo.y(), wo.z()), make_float3(wi.x(), wi.y(), wi.z()), eval, u1,
            make_float2(u2.x(), u2.y())
        );
        return {
            .evaluation =
                {.value =
                     {result.evaluation.value.x, result.evaluation.value.y,
                      result.evaluation.value.z},
                 .pdf = result.evaluation.pdf},
            .sample = toBSDFSample(result.sample),
        };
    }

    [[nodiscard]] KIRA_DEVICE static flux::BSDFGuideSample sampleShaderGuide(
        std::uint32_t index, flux::ShadingContext const &ctx, flux::Vec3f const &wo, float u1,
        flux::Vec2f const &u2
    ) noexcept {
        auto const binding = optixLaunchParams.scene.shaderBSDFBindings[index];
        auto const result = optixDirectCall<
            flux::OptixGuideResult, unsigned int, flux::OptixShadingContext, float3, float, float2>(
            binding.slot, binding.wordOffset, makeOptixShadingContext(ctx, binding.textureOffset),
            make_float3(wo.x(), wo.y(), wo.z()), u1, make_float2(u2.x(), u2.y())
        );
        auto const diffuse = result.guide.diffuseAlbedo;
        auto const specular = result.guide.specularAlbedo;
        return {
            .guide =
                {.diffuseAlbedo = {diffuse.x, diffuse.y, diffuse.z},
                 .specularAlbedo = {specular.x, specular.y, specular.z}},
            .continuation = toBSDFSample(result.continuation),
        };
    }

private:
    [[nodiscard]] KIRA_DEVICE static flux::OptixShadingContext
    makeOptixShadingContext(flux::ShadingContext const &ctx, std::uint32_t textureOffset) noexcept {
        return flux::OptixShadingContext{
            .uv = make_float2(ctx.texture.uv.x(), ctx.texture.uv.y()),
            .duvdx = make_float2(ctx.texture.duvdx.x(), ctx.texture.duvdx.y()),
            .duvdy = make_float2(ctx.texture.duvdy.x(), ctx.texture.duvdy.y()),
            .normal = make_float3(ctx.normal.x(), ctx.normal.y(), ctx.normal.z()),
            .tangent = make_float3(ctx.tangent.x(), ctx.tangent.y(), ctx.tangent.z()),
            .geometricNormal = make_float3(
                ctx.geometricNormal.x(), ctx.geometricNormal.y(), ctx.geometricNormal.z()
            ),
            .textureOffset = textureOffset,
            .minMicrofacetAlpha = ctx.minMicrofacetAlpha,
        };
    }

    [[nodiscard]] KIRA_DEVICE static flux::BSDFSample
    toBSDFSample(flux::OptixBSDFSample const &sample) noexcept {
        return {
            .weight = {sample.weight.x, sample.weight.y, sample.weight.z},
            .wi = {sample.wi.x, sample.wi.y, sample.wi.z},
            .pdf = sample.pdf,
            .eta = sample.eta,
            .lobe = static_cast<flux::BSDFLobe>(sample.lobe)
        };
    }
};
} // namespace
