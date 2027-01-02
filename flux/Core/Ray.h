#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "flux/Core/EnumFlags.h"
#include "flux/Core/Math.h"
#include "kira/Compiler.h"

namespace flux {
/// \brief Camera rays keep their class through delta scatters.
/// Shadow rays and paths after a non-delta scatter share secondary visibility.
enum class RayVisibility : std::uint8_t {
    None = 0,
    Camera = 1,
    Secondary = 2,
    All = Camera | Secondary,
};

template <> inline constexpr bool isEnumFlags<RayVisibility> = true;

/// \brief Fraction of its length by which a visibility ray stops before its end.
inline constexpr float shadowEpsilon = 1.0e-6F;

/// \brief The points from \c minDistance to \c maxDistance along a direction.
struct Ray {
    Vec3f origin;

    /// Unit in world space, or zero for an empty ray. In another space it may have any length, and
    /// distances along the ray stay in world units.
    Vec3f direction;

    float minDistance{0.0F};

    float maxDistance{std::numeric_limits<float>::max()};

public:
    /// \brief Returns the point at \p distance.
    [[nodiscard]] KIRA_HOST_DEVICE Vec3f operator()(float distance) const noexcept {
        return origin + direction * distance;
    }
};

/// \brief Offsets a surface point to avoid self-intersection.
[[nodiscard]] KIRA_HOST_DEVICE inline Vec3f offsetRayOrigin(
    Vec3f const &p, Vec3f const &n, Vec3f const &d, float normalOffset = 0.0F
) noexcept {
    constexpr float absolute{0x1p-16F};
    constexpr float relative{8.0F * std::numeric_limits<float>::epsilon()};
    float const offset{std::max(normalOffset, absolute + relative * p.abs().hmax())};
    return p + n * (d.dot(n) >= 0.0F ? offset : -offset);
}

/// \brief Spawns a visibility ray from \p position to \p target.
///
/// A zero normal leaves its endpoint in place.
[[nodiscard]] KIRA_HOST_DEVICE inline Ray spawnRayTo(
    Vec3f const &position, Vec3f const &normal, Vec3f const &target, Vec3f const &targetNormal,
    float normalOffset = 0.0F
) noexcept {
    auto const initialD = target - position;
    auto origin = offsetRayOrigin(position, normal, initialD, normalOffset);
    auto d = offsetRayOrigin(target, targetNormal, origin - target) - origin;
    if (d.dot(initialD) <= 0.0F) {
        origin = position + initialD * 0.5F;
        d = target - origin;
    }
    auto const dist2 = d.norm2();
    if (dist2 == 0.0F)
        return {.origin = origin, .direction = {}, .maxDistance = 0.0F};

    auto const dist = std::sqrt(dist2);
    return {
        .origin = origin,
        .direction = d / dist,
        .maxDistance = dist * (1.0F - shadowEpsilon),
    };
}
} // namespace flux
