#pragma once

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "flux/Core/Math.h"
#include "kira/Compiler.h"

namespace flux {
/// \brief Camera rays keep their class through delta events.
/// Shadow rays and paths after a non-delta scatter share secondary visibility.
enum class RayVisibility : std::uint8_t {
    Camera = 1,
    Secondary = 2,
    All = Camera | Secondary,
};

/// \brief Fraction of its length by which a visibility ray stops before its end.
inline constexpr float shadowEpsilon = 1.0e-6F;

/// \brief The points from \c minDistance to \c maxDistance along a direction.
struct Ray {
    Vec3f origin;

    /// Unit direction, or zero for an empty ray.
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
///
/// The normal is oriented toward \p d. The integer offset follows
/// "A Fast and Robust Method for Avoiding Self-Intersection" by Wächter and
/// Binder.
[[nodiscard]] KIRA_HOST_DEVICE inline Vec3f
offsetRayOrigin(Vec3f const &p, Vec3f const &n, Vec3f const &d) noexcept {
    constexpr float origin = 1.0F / 32.0F;
    constexpr float floatScale = 1.0F / 65536.0F;
    constexpr float intScale = 256.0F;

    auto const fn = d.dot(n) >= 0.0F ? n : -n;
    auto po = p;
    for (std::size_t i = 0; i < 3; ++i) {
        if (std::abs(p[i]) < origin) {
            po[i] = p[i] + floatScale * fn[i];
            continue;
        }

        auto const offset = static_cast<std::int32_t>(intScale * fn[i]);
#if defined(__CUDA_ARCH__)
        auto const bits = __float_as_int(p[i]);
        po[i] = __int_as_float(bits + (p[i] < 0.0F ? -offset : offset));
#else
        auto const bits = std::bit_cast<std::int32_t>(p[i]);
        po[i] = std::bit_cast<float>(bits + (p[i] < 0.0F ? -offset : offset));
#endif
    }
    return po;
}

/// \brief Spawns a visibility ray from \p position to \p target.
///
/// A zero normal leaves its endpoint in place.
[[nodiscard]] KIRA_HOST_DEVICE inline Ray spawnRayTo(
    Vec3f const &position, Vec3f const &normal, Vec3f const &target, Vec3f const &targetNormal
) noexcept {
    auto const initialD = target - position;
    if (initialD.norm2() == 0.0F)
        return {.origin = position, .direction = {}, .maxDistance = 0.0F};

    auto origin = offsetRayOrigin(position, normal, initialD);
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
