#include "flux/Core/Bounds.h"

#include <algorithm>
#include <cmath>
#include <numbers>

#include "flux/Core/MathUtils.h"

namespace flux {
void DirectionCone::extend(DirectionCone const &cone) noexcept {
    constexpr auto pi = std::numbers::pi_v<float>;

    auto const theta = std::acos(std::clamp(cosTheta, -1.0F, 1.0F));
    auto const otherTheta = std::acos(std::clamp(cone.cosTheta, -1.0F, 1.0F));
    auto const thetaBetween = angleBetween(axis, cone.axis);
    if (std::min(thetaBetween + otherTheta, pi) <= theta)
        return;
    if (std::min(thetaBetween + theta, pi) <= otherTheta) {
        *this = cone;
        return;
    }

    auto const mergedTheta = (theta + thetaBetween + otherTheta) * 0.5F;
    auto const rotationAxis = cross(axis, cone.axis);
    if (mergedTheta >= pi || !(rotationAxis.norm2() > 0.0F)) {
        *this = DirectionCone{};
        return;
    }

    auto const rotation = mergedTheta - theta;
    auto const normal = rotationAxis.normalize();
    axis = (axis * std::cos(rotation) + cross(normal, axis) * std::sin(rotation)).normalize();
    cosTheta = std::cos(mergedTheta);
}
} // namespace flux
