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
/// \brief Returns the world-space interaction that \p interaction describes on primitive
/// \p primitiveIndex.
///
/// A parameterization gradient is a covector, so it transforms like a normal.
template <typename Scene>
[[nodiscard]] KIRA_HOST_DEVICE KIRA_FORCEINLINE SurfaceInteraction makeSurfaceInteraction(
    Scene const &scene, std::uint32_t primitiveIndex, GeometryInteraction const &interaction
) noexcept {
    auto const geometricNormal =
        scene.transformNormalToWorld(primitiveIndex, interaction.geometricNormal).normalize();
    return {
        .position = scene.transformPointToWorld(primitiveIndex, interaction.position),
        .geometricNormal = geometricNormal,
        .shadingNormal = faceForward(
            scene.transformNormalToWorld(primitiveIndex, interaction.shadingNormal).normalize(),
            geometricNormal
        ),
        .uv = interaction.uv,
        .uvGradU = scene.transformNormalToWorld(primitiveIndex, interaction.uvGradU),
        .uvGradV = scene.transformNormalToWorld(primitiveIndex, interaction.uvGradV),
        .primitiveIndex = primitiveIndex,
        .elementIndex = interaction.elementIndex,
    };
}

/// \brief Returns the factor by which primitive \p primIndex scales the area of the surface at a
/// point with the world-space unit normal \p worldNormal.
///
/// A density over geometry-space area divided by it is the density over world-space area.
template <typename Scene>
[[nodiscard]] KIRA_HOST_DEVICE KIRA_FORCEINLINE float
computeAreaScale(Scene const &scene, std::uint32_t primIndex, Vec3f const &worldNormal) noexcept {
    return scene.lightSampler.table.primVolumeScales[primIndex] /
           scene.transformNormalToObject(primIndex, worldNormal).norm();
}

/// \brief Samples primitive \p primIndex, which \p scene holds as a light.
///
/// The PDF of the sample is the density over solid angle at the reference point, given that the
/// primitive was selected. The radiance of the sample is the one that a hit at the sampled point
/// emits toward the reference point.
template <typename Evaluator, typename Scene>
[[nodiscard]] KIRA_HOST_DEVICE KIRA_FORCEINLINE DirectLightSample samplePrimLight(
    Scene const &scene, LightSamplingContext const &ctx, std::uint32_t primIndex, Vec2f const &u
) noexcept {
    auto const &prim = scene.table.getPrimitive(primIndex);
    auto const &geometry = scene.table.getGeometry(prim.getGeometryIndex());
    auto const geomSample = geometry.sample(u);
    if (geomSample.pdf <= 0.0F)
        return {};

    auto const isect = makeSurfaceInteraction(
        scene, primIndex,
        geometry.computeInteraction(
            {.coordinates = geomSample.coordinates, .elementIndex = geomSample.elementIndex}
        )
    );
    auto const &p = isect.position;
    auto const &n = isect.geometricNormal;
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

    auto const &edf = scene.table.getEDF(prim.getEDFIndex());

    // Convert the geometry-space area density to world-space solid angle.
    return {
        .radiance = scene.table.edfDispatcher.template evaluate<Evaluator>(edf, isect, -wi),
        .wi = wi,
        .position = p,
        .normal = n,
        .pdf = geomSample.pdf / areaScale * dist2 / cosLight,
        .type = LightType::Primitive,
    };
}
} // namespace detail

/// \brief Samples a light, and the radiance from it. The PDF includes the selection of the light.
template <typename Evaluator, typename Scene>
[[nodiscard]] KIRA_HOST_DEVICE KIRA_FORCEINLINE DirectLightSample
sampleDirectLight(Scene const &scene, LightSamplingContext const &ctx, Vec3f const &u) noexcept {
    auto const uPoint = Vec2f{u.y(), u.z()};
    auto const selected = scene.lightSampler.sample(ctx, u.x());
    if (selected.pmf <= 0.0F)
        return {};

    auto const light = selected.light;
    auto const &lights = scene.lightSampler.table;

    DirectLightSample sample{};
    if (light.type == LightType::Point)
        sample = lights.points[light.index].sampleDirect(ctx);
    else if (light.type == LightType::Primitive)
        sample = detail::samplePrimLight<Evaluator>(scene, ctx, light.index, uPoint);
    else if (scene.lightSampler.hasEnvMap)
        sample = lights.envMap->template sampleDirect<Evaluator>(ctx, uPoint);

    sample.pdf *= selected.pmf;
    return sample;
}

/// \brief Returns the PDF with which \c sampleDirectLight samples the point \p isect of a light.
template <typename Scene>
[[nodiscard]] KIRA_HOST_DEVICE inline float pdfDirectLight(
    Scene const &scene, LightSamplingContext const &ctx, SurfaceInteraction const &isect
) noexcept {
    auto const primIndex = isect.primitiveIndex;
    auto const selectPmf =
        scene.lightSampler.pmf(ctx, {.type = LightType::Primitive, .index = primIndex});
    if (!(selectPmf > 0.0F))
        return 0.0F;

    auto const d = isect.position - ctx.position;
    auto const dist2 = d.norm2();
    if (!(dist2 > 0.0F))
        return 0.0F;

    auto const wi = d / std::sqrt(dist2);
    auto const cosLight = std::abs(isect.geometricNormal.dot(-wi));
    auto const areaScale = detail::computeAreaScale(scene, primIndex, isect.geometricNormal);
    if (!(cosLight > 0.0F) || !(areaScale > 0.0F))
        return 0.0F;

    // Convert the geometry-space area density to world-space solid angle.
    auto const &prim = scene.table.getPrimitive(primIndex);
    auto const condPdf = scene.table.getGeometry(prim.getGeometryIndex()).pdf(isect.elementIndex) /
                         areaScale * dist2 / cosLight;
    return selectPmf * condPdf;
}

} // namespace flux
