#pragma once

#include <cstdint>

#include "flux/Core/Math.h"
#include "flux/Core/MathUtils.h"
#include "flux/Scene/Geometry.h"
#include "flux/Shading/Interaction.h"
#include "kira/Compiler.h"

namespace flux::optix {
/// \brief Reconstructs a world-space interaction for an OptiX hit.
template <typename GeometryImpl>
[[nodiscard]] KIRA_DEVICE inline SurfaceInteraction makeSurfaceInteraction(
    GeometryImpl const &geometry, PreliminaryIntersection const &preliminary,
    std::uint32_t primitiveIndex, float4 const *objectToWorld, float4 const *worldToObject
) noexcept {
    auto const geomIntr = geometry.computeInteraction(preliminary);

    // A parameterization gradient maps a position offset to a uv offset, so it is a covector
    // and transforms by the inverse transpose, exactly like a normal.
    auto const uvGradU = transformTransposeVec(worldToObject, geomIntr.uvGradU);
    auto const uvGradV = transformTransposeVec(worldToObject, geomIntr.uvGradV);
    auto const normal = transformTransposeVec(worldToObject, geomIntr.geometricNormal);
    float const scale{1.0F / normal.norm()};
    auto const geometricNormal = normal * scale;
    auto const shadingNormal =
        transformTransposeVec(worldToObject, geomIntr.shadingNormal).normalize();

    return {
        .position = transformPoint(objectToWorld, geomIntr.position),
        .distance = preliminary.distance,
        .geometricNormal = geometricNormal,
        .normalOffset = geomIntr.normalOffset * scale,
        .shadingNormal = faceForward(shadingNormal, geometricNormal),
        .uv = geomIntr.uv,
        .uvGradU = uvGradU,
        .uvGradV = uvGradV,
        .primitiveIndex = primitiveIndex,
        .elementIndex = geomIntr.elementIndex,
    };
}
} // namespace flux::optix
