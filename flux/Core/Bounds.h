#pragma once

#include <cmath>
#include <limits>
#include <type_traits>

#include "flux/Core/Math.h"
#include "kira/Compiler.h"

namespace flux {
/// \brief An axis-aligned box in 3D.
///
/// The default box is empty.
struct Bounds3f {
    Vec3f lower{std::numeric_limits<float>::max()};
    Vec3f upper{std::numeric_limits<float>::lowest()};

public:
    [[nodiscard]] bool operator==(Bounds3f const &) const = default;

    KIRA_HOST_DEVICE void extend(Vec3f point) noexcept {
        lower = lower.min(point);
        upper = upper.max(point);
    }

    KIRA_HOST_DEVICE void extend(Bounds3f const &box) noexcept {
        lower = lower.min(box.lower);
        upper = upper.max(box.upper);
    }

    [[nodiscard]] KIRA_HOST_DEVICE Vec3f getCenter() const noexcept {
        return (lower + upper) * 0.5F;
    }

    [[nodiscard]] KIRA_HOST_DEVICE Vec3f getDiagonal() const noexcept { return upper - lower; }

    [[nodiscard]] KIRA_HOST_DEVICE float getSurfaceArea() const noexcept {
        auto const diagonal = getDiagonal();
        return 2.0F * (diagonal.x() * diagonal.y() + diagonal.y() * diagonal.z() +
                       diagonal.z() * diagonal.x());
    }

    [[nodiscard]] KIRA_HOST_DEVICE Vec3f offset(Vec3f point) const noexcept {
        return (point - lower) / (upper - lower);
    }

    [[nodiscard]] KIRA_HOST_DEVICE bool contains(Vec3f const &point) const noexcept {
        return (point - lower).hmin() >= 0.0F && (upper - point).hmin() >= 0.0F;
    }

    /// \brief Shortens an interval of distances along a ray to its part inside the box.
    ///
    /// The resulting interval is valid only if the function returns true.
    [[nodiscard]] KIRA_HOST_DEVICE bool intersect(
        Vec3f const &origin, Vec3f const &direction, float &minDistance, float &maxDistance
    ) const noexcept {
        for (int axis{0}; axis < 3; ++axis) {
            // As zero_fix in Embree: a tiny number stands for zero.
            float const slope{std::fabs(direction[axis]) < 1e-18F ? 1e-18F : direction[axis]};

            float const entry{slope < 0.0F ? upper[axis] : lower[axis]};
            float const exit{slope < 0.0F ? lower[axis] : upper[axis]};
            minDistance = std::fmax(minDistance, (entry - origin[axis]) / slope);
            maxDistance = std::fmin(maxDistance, (exit - origin[axis]) / slope);
        }
        return minDistance <= maxDistance;
    }
};

/// \brief A cone of directions: those within an angle of an axis.
///
/// The default cone is the whole sphere.
struct DirectionCone {
    /// Unit axis.
    Vec3f axis{0.0F, 0.0F, 1.0F};
    /// Cosine of the largest angle between the axis and a direction of the cone.
    float cosTheta{-1.0F};

public:
    [[nodiscard]] bool operator==(DirectionCone const &) const = default;

    void extend(DirectionCone const &cone) noexcept;
};

static_assert(std::is_standard_layout_v<Bounds3f>);
static_assert(std::is_trivially_copyable_v<Bounds3f>);
static_assert(std::is_standard_layout_v<DirectionCone>);
static_assert(std::is_trivially_copyable_v<DirectionCone>);
} // namespace flux
