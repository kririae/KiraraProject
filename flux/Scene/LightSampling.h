#pragma once

#include <cmath>
#include <cstdint>

#include "flux/Scene/EnvMapLightImpl.h"
#include "flux/Scene/GeometryImpl.h"
#include "flux/Scene/Primitive.h"
#include "flux/Shading/EDF.h"
#include "flux/Shading/Interaction.h"

namespace flux {
namespace detail {
/// \brief Returns the world-space interaction that \p geomIntr describes on primitive
/// \p primitiveIndex.
///
/// A parameterization gradient is a covector, so it transforms like a normal.
template <typename Scene>
[[nodiscard]] KIRA_HOST_DEVICE KIRA_FORCEINLINE SurfaceInteraction makeSurfaceInteraction(
    Scene const &scene, std::uint32_t primitiveIndex, GeometryInteraction const &geomIntr
) noexcept {
    auto const geometricNormal =
        scene.transformNormalToWorld(primitiveIndex, geomIntr.geometricNormal).normalize();
    return {
        .position = scene.transformPointToWorld(primitiveIndex, geomIntr.position),
        .geometricNormal = geometricNormal,
        .shadingNormal = faceForward(
            scene.transformNormalToWorld(primitiveIndex, geomIntr.shadingNormal).normalize(),
            geometricNormal
        ),
        .uv = geomIntr.uv,
        .uvGradU = scene.transformNormalToWorld(primitiveIndex, geomIntr.uvGradU),
        .uvGradV = scene.transformNormalToWorld(primitiveIndex, geomIntr.uvGradV),
        .primitiveIndex = primitiveIndex,
        .elementIndex = geomIntr.elementIndex,
    };
}

/// \brief Returns the factor by which primitive \p primIndex scales the area of the surface at a
/// point with the world-space unit normal \p worldNormal.
///
/// A density over geometry-space area divided by it is the density over world-space area.
template <typename Scene>
[[nodiscard]] KIRA_HOST_DEVICE KIRA_FORCEINLINE float
computeAreaScale(Scene const &scene, std::uint32_t primIndex, Vec3f const &worldNormal) noexcept {
    return scene.lights.primVolumeScales[primIndex] /
           scene.transformNormalToObject(primIndex, worldNormal).norm();
}

/// \brief Samples primitive \p primIndex, which \p scene holds as a light.
///
/// The pdf of the sample is the true density over solid angle at the context position, given that
/// the light is selected. \c pdfDirectLight returns it for a hit at the same point, times the
/// probability of the selection. The radiance of the sample
/// is the radiance that a hit at the sampled point computes toward the same direction. Both
/// reconstruct the point with \c Geometry::Impl::computeInteraction and evaluate the EDF at it
/// with \p edfDispatcher and zero texture derivatives. MIS weights the two strategies by their
/// densities, so it is unbiased only while both hold.
template <typename Evaluator, typename Scene>
[[nodiscard]] KIRA_HOST_DEVICE KIRA_FORCEINLINE DirectLightSample samplePrimLight(
    Scene const &scene, EDF::Dispatcher const &edfDispatcher, LightSamplingContext const &ctx,
    std::uint32_t primIndex, Vec2f const &u
) noexcept {
    auto const &prim = scene.table.getPrimitive(primIndex);
    auto const &geometry = scene.table.getGeometry(prim.getGeometryIndex());
    auto const geomSample = geometry.sample(u);
    if (geomSample.pdf <= 0.0F)
        return {};

    auto const intr = makeSurfaceInteraction(
        scene, primIndex,
        geometry.computeInteraction(
            {.coordinates = geomSample.coordinates, .elementIndex = geomSample.elementIndex}
        )
    );
    auto const &p = intr.position;
    auto const &n = intr.geometricNormal;
    auto const d = p - ctx.position;
    auto const dist2 = d.norm2();
    if (!(dist2 > 0.0F))
        return {};

    auto const dist = std::sqrt(dist2);
    auto const wi = d / dist;
    auto const cosLight = std::abs(n.dot(-wi));
    auto const areaScale = computeAreaScale(scene, primIndex, n);
    if (!(cosLight > 0.0F) || !(areaScale > 0.0F))
        return {};

    // Convert the geometry-space area density to world-space solid angle.
    return {
        .radiance =
            edfDispatcher.evaluate<Evaluator>(scene.table.getEDF(prim.getEDFIndex()), intr, -wi),
        .wi = wi,
        .position = p,
        .normal = n,
        .pdf = geomSample.pdf / areaScale * dist2 / cosLight,
        .type = LightType::Primitive,
    };
}
} // namespace detail

template <typename Evaluator, typename Scene>
[[nodiscard]] KIRA_HOST_DEVICE KIRA_FORCEINLINE DirectLightSample sampleDirectLight(
    Scene const &scene, EDF::Dispatcher const &edfDispatcher, LightSamplingContext const &ctx,
    float uSelect, Vec2f const &uLight
) noexcept {
    auto const [light, selectPmf]{scene.lightSampler.sample(ctx, uSelect)};
    if (selectPmf <= 0.0F)
        return {};

    DirectLightSample sample{};
    if (light.type == LightType::Point && scene.lightSampler.hasLights(LightType::Point))
        sample = scene.lights.points[light.index].sampleDirect(ctx);
    else if (light.type == LightType::Primitive)
        sample = detail::samplePrimLight<Evaluator>(scene, edfDispatcher, ctx, light.index, uLight);
    else if (light.type == LightType::Distant && scene.lightSampler.hasLights(LightType::Distant))
        sample = scene.lights.distantLights[light.index].sampleDirect(uLight);
    else if (light.type == LightType::EnvMap && scene.lightSampler.hasLights(LightType::EnvMap))
        sample = scene.lights.envMap->template sampleDirect<Evaluator>(ctx, uLight);
    sample.pdf *= selectPmf;
    return sample;
}

/// \brief Returns the density with which \c sampleDirectLight samples \p intr.
template <typename Scene>
[[nodiscard]] KIRA_HOST_DEVICE float pdfDirectLight(
    Scene const &scene, LightSamplingContext const &ctx, SurfaceInteraction const &intr
) noexcept {
    auto const primIndex = intr.primitiveIndex;
    auto const selectPmf =
        scene.lightSampler.pmf(ctx, {.type = LightType::Primitive, .index = primIndex});
    if (!(selectPmf > 0.0F))
        return 0.0F;

    auto const d = intr.position - ctx.position;
    auto const dist2 = d.norm2();
    if (!(dist2 > 0.0F))
        return 0.0F;

    auto const wi = d / std::sqrt(dist2);
    auto const cosLight = std::abs(intr.geometricNormal.dot(-wi));
    auto const areaScale = detail::computeAreaScale(scene, primIndex, intr.geometricNormal);
    if (!(cosLight > 0.0F) || !(areaScale > 0.0F))
        return 0.0F;

    // Convert the geometry-space area density to world-space solid angle.
    auto const &prim = scene.table.getPrimitive(primIndex);
    auto const condPdf = scene.table.getGeometry(prim.getGeometryIndex()).pdf(intr.elementIndex) /
                         areaScale * dist2 / cosLight;
    return selectPmf * condPdf;
}

/// \brief Returns the density with which \c sampleDirectLight samples the environment map in the
/// direction \p wi.
/// \pre \p scene has an environment map.
template <typename Scene>
[[nodiscard]] KIRA_HOST_DEVICE float
pdfDirectLight(Scene const &scene, LightSamplingContext const &ctx, Vec3f const &wi) noexcept {
    float const selectPmf{scene.lightSampler.pmf(ctx, {.type = LightType::EnvMap})};
    return selectPmf * scene.lights.envMap->pdf(wi);
}

} // namespace flux
