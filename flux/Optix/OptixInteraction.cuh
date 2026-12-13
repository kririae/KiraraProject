#pragma once

#include <cstdint>

#include "flux/Core/Math.h"
#include "flux/Core/Ray.h"
#include "flux/Scene/Geometry.h"
#include "flux/Shading/Interaction.h"
#include "kira/Compiler.h"

namespace flux::optix {
/// \brief Reconstructs a world-space interaction for an OptiX hit.
///
/// Geometry reconstructs the hit in geometry space, and \p transformNormalToWorld maps
/// geometry-space normals and covectors to world space.
template <typename GeometryImpl, typename TransformNormalFn>
[[nodiscard]] KIRA_DEVICE inline SurfaceInteraction makeSurfaceInteraction(
    GeometryImpl const &geometry, PreliminaryIntersection const &preliminary,
    std::uint32_t primitiveIndex, Ray const &ray, TransformNormalFn &&transformNormalToWorld
) noexcept {
    auto const geometryInteraction = geometry.computeInteraction(preliminary);

    // A parameterization gradient maps a position offset to a uv offset, so it is a covector
    // and transforms by the inverse transpose, exactly like a normal.
    auto const uvGradU = transformNormalToWorld(geometryInteraction.uvGradU);
    auto const uvGradV = transformNormalToWorld(geometryInteraction.uvGradV);
    auto const geometricNormal =
        transformNormalToWorld(geometryInteraction.geometricNormal).normalize();
    auto const shadingNormal =
        transformNormalToWorld(geometryInteraction.shadingNormal).normalize();

    return {
        .position = ray.origin + ray.direction * preliminary.distance,
        .geometricNormal = geometricNormal,
        .shadingNormal = faceForward(shadingNormal, geometricNormal),
        .uv = geometryInteraction.uv,
        .uvGradU = uvGradU,
        .uvGradV = uvGradV,
        .primitiveIndex = primitiveIndex,
        .elementIndex = geometryInteraction.elementIndex,
    };
}
} // namespace flux::optix
