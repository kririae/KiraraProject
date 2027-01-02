#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "flux/Core/Math.h"
#include "flux/Core/Ray.h"
#include "flux/Core/RayFootprint.h"
#include "flux/Scene/Light.h"
#include "flux/Scene/Texture.h"
#include "flux/Shading/Frame.h"
#include "flux/Shading/PhaseFunction.h"
#include "kira/Compiler.h"

namespace flux {
/// \brief Returns \p n, negated if it points away from the hemisphere of \p reference.
[[nodiscard]] KIRA_HOST_DEVICE inline Vec3f
faceForward(Vec3f const &n, Vec3f const &reference) noexcept {
    return n.dot(reference) < 0.0F ? -n : n;
}

/// \brief The data that shading reads at a point on a surface.
///
/// Positions and normals use world space.
struct SurfaceInteraction {
    /// World-space position of the point.
    Vec3f position{};

    /// Distance from the origin of the ray that hit the point, or zero if light sampling chose it.
    float distance{};

    /// World-space normal defined by Geometry.
    Vec3f geometricNormal{};

    /// Minimum ray offset along the geometric normal in world space.
    float normalOffset{};

    /// World-space normal used for shading, in the hemisphere of \c geometricNormal.
    Vec3f shadingNormal{};

    /// Surface parameterization; zero is the fallback value.
    Vec2f uv{};

    /// Gradient of \c uv.x() with respect to world-space position, or zero without texture
    /// coordinates.
    ///
    /// A world-space offset \p dp maps to a \c uv offset of
    /// \c {dp.dot(uvGradU), dp.dot(uvGradV)}.
    Vec3f uvGradU{};

    /// Gradient of \c uv.y() with respect to world-space position, or zero without texture
    /// coordinates.
    Vec3f uvGradV{};

    /// Primitive index assigned by Context.
    std::uint32_t primitiveIndex{};

    /// Element index within the primitive's geometry.
    std::uint32_t elementIndex{};

public:
    [[nodiscard]] KIRA_HOST_DEVICE LightSamplingContext getLightCtx() const noexcept {
        return {.position = position, .normal = geometricNormal};
    }

    /// \brief Spawns a semi-infinite ray along \p direction.
    [[nodiscard]] KIRA_HOST_DEVICE Ray spawnRay(Vec3f const &direction) const noexcept {
        return {
            .origin = offsetRayOrigin(position, geometricNormal, direction, normalOffset),
            .direction = direction,
        };
    }

    [[nodiscard]] KIRA_HOST_DEVICE Ray
    spawnRayTo(Vec3f const &target, Vec3f const &targetNormal) const noexcept {
        return flux::spawnRayTo(position, geometricNormal, target, targetNormal, normalOffset);
    }
};

static_assert(std::is_standard_layout_v<SurfaceInteraction>);
static_assert(std::is_trivially_copyable_v<SurfaceInteraction>);

/// \brief The data that shading reads at a medium scatter.
struct MediumInteraction {
    /// World-space position of the point.
    Vec3f position{};

    /// Distance from the origin of the ray to the point.
    float distance{};

    HGPhaseFunction phase{};
    Spectrum albedo{};

public:
    [[nodiscard]] KIRA_HOST_DEVICE LightSamplingContext getLightCtx() const noexcept {
        return {.position = position};
    }
};

/// \brief The surface point that a BSDF is executed at.
struct ShadingContext {
    Vec3f position{};

    /// The shading normal, which determines the shading frame as in \c Frame.
    Vec3f normal{};

    /// The unit vector orthogonal to \c normal in which \c uv.x() grows.
    Vec3f tangent{};

    /// The normal that Geometry defines, which tells the two sides of the surface apart.
    Vec3f geometricNormal{};

    TextureEvalContext texture{};

    /// Scalar lower bound applied to microfacet alpha.
    float minMicrofacetAlpha{};
};

/// \brief Returns the tangent of the shading context at a surface point.
///
/// \pre \p normal is normalized.
[[nodiscard]] KIRA_HOST_DEVICE inline Vec3f
computeShadingTangent(Vec3f const &normal, Vec3f const &uvGradU) noexcept {
    constexpr auto degenerate = 1.0e-10F;
    auto const projected = uvGradU - normal * uvGradU.dot(normal);
    auto const length2 = projected.norm2();
    if (length2 > degenerate * uvGradU.norm2())
        return projected / std::sqrt(length2);
    return Frame{normal}.getTangent();
}

/// \brief Returns the shading context at \p intr.
///
/// \p footprint is projected to the plane of \p intr.
[[nodiscard]] KIRA_HOST_DEVICE inline ShadingContext makeShadingContext(
    SurfaceInteraction const &intr, Vec3f const &direction, RayFootprint const &footprint,
    float minMicrofacetAlpha
) noexcept {
    auto dpdx = Vec3f{};
    auto dpdy = Vec3f{};
    footprint.project(direction, intr.geometricNormal, dpdx, dpdy);
    return {
        .position = intr.position,
        .normal = intr.shadingNormal,
        .tangent = computeShadingTangent(intr.shadingNormal, intr.uvGradU),
        .geometricNormal = intr.geometricNormal,
        .texture =
            {
                .uv = intr.uv,
                .duvdx = {dpdx.dot(intr.uvGradU), dpdx.dot(intr.uvGradV)},
                .duvdy = {dpdy.dot(intr.uvGradU), dpdy.dot(intr.uvGradV)},
            },
        .minMicrofacetAlpha = minMicrofacetAlpha,
    };
}

static_assert(std::is_standard_layout_v<ShadingContext>);
static_assert(std::is_trivially_copyable_v<ShadingContext>);
} // namespace flux
