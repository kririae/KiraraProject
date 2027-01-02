#pragma once

/// \file flux/Core/MathUtils.h
/// \brief Small math utilities shared by host and device code.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>

#include "flux/Core/Math.h"
#include "kira/Compiler.h"

namespace flux {
/// \brief Returns the first index whose value is greater than \p value.
///
/// \pre \p values addresses \p size elements sorted in ascending order.
/// \return \p size when no such element exists.
template <typename T, typename U>
[[nodiscard]] KIRA_HOST_DEVICE inline std::size_t
upperBoundIndex(T const *values, std::size_t size, U const &value) noexcept {
    if (size == 0)
        return 0;

    auto length = size;
    std::size_t begin = 0;
#if defined(__CUDA_ARCH__)
    constexpr auto numBits = sizeof(unsigned long long) * 8;
    auto step = std::size_t{1} << (numBits - __clzll(length) - 1);
#else
    auto step = std::bit_floor(length);
#endif

    // Shar's branchless binary search handles a non-power-of-two tail first.
    // https://probablydance.com/2023/04/27/beautiful-branchless-binary-search/
    if (step != length && !(value < values[step])) {
        length -= step + 1;
        if (length == 0)
            return size;
#if defined(__CUDA_ARCH__)
        step = length == 1 ? 1 : std::size_t{1} << (numBits - __clzll(length - 1));
#else
        step = std::bit_ceil(length);
#endif
        begin = size - step;
    }
    for (step /= 2; step != 0; step /= 2)
        if (!(value < values[begin + step]))
            begin += step;

    return begin + static_cast<std::size_t>(!(value < values[begin]));
}

[[nodiscard]] KIRA_HOST_DEVICE constexpr float luminance(Spectrum const &value) noexcept {
    return 0.2126F * value.x() + 0.7152F * value.y() + 0.0722F * value.z();
}

/// \brief Returns \p value, or a tiny positive number if it is close to zero.
[[nodiscard]] KIRA_HOST_DEVICE inline float avoidZero(float value) noexcept {
    // As zero_fix in Embree.
    return std::fabs(value) < 1e-18F ? 1e-18F : value;
}

/// \brief Bounds \p value to \f$[0,1]\f$.
[[nodiscard]] KIRA_HOST_DEVICE constexpr float saturate(float value) noexcept {
    return std::clamp(value, 0.0F, 1.0F);
}

/// \brief Bounds each channel of \p value to \f$[0,1]\f$.
[[nodiscard]] KIRA_HOST_DEVICE constexpr Spectrum saturate(Spectrum const &value) noexcept {
    return value.max(0.0F).min(1.0F);
}

KIRA_HOST_DEVICE inline void sinCos(float angle, float &sinValue, float &cosValue) noexcept {
#if defined(__CUDA_ARCH__)
    __sincosf(angle, &sinValue, &cosValue);
#else
    sinValue = std::sin(angle);
    cosValue = std::cos(angle);
#endif
}

/// \brief Returns the cross product of two three-dimensional vectors.
[[nodiscard]] KIRA_HOST_DEVICE constexpr Vec3f cross(Vec3f const &lhs, Vec3f const &rhs) noexcept {
    return {
        lhs.y() * rhs.z() - lhs.z() * rhs.y(),
        lhs.z() * rhs.x() - lhs.x() * rhs.z(),
        lhs.x() * rhs.y() - lhs.y() * rhs.x(),
    };
}

[[nodiscard]] KIRA_HOST_DEVICE inline float angleBetween(Vec3f const &a, Vec3f const &b) noexcept {
    return 2.0F * std::atan2((a - b).norm(), (a + b).norm());
}

/// \brief Returns an invertible transform close to a row-major 3x4 affine transform.
[[nodiscard]] std::array<float, 12> makeInvertible(std::array<float, 12> const &transform);

/// \brief Transforms a point by a row-major 3x4 affine transform.
///
/// \pre \p transform addresses 12 floats.
[[nodiscard]] KIRA_HOST_DEVICE inline Vec3f
transformPoint(float const *transform, Vec3f const &point) noexcept {
    return {
        transform[0] * point.x() + transform[1] * point.y() + transform[2] * point.z() +
            transform[3],
        transform[4] * point.x() + transform[5] * point.y() + transform[6] * point.z() +
            transform[7],
        transform[8] * point.x() + transform[9] * point.y() + transform[10] * point.z() +
            transform[11],
    };
}

/// \brief Transforms a point by three affine-transform rows.
template <typename Row>
    requires requires(Row const &row) {
        row.x;
        row.y;
        row.z;
        row.w;
    }
[[nodiscard]] KIRA_HOST_DEVICE inline Vec3f
transformPoint(Row const *transform, Vec3f const &point) noexcept {
    return {
        transform[0].x * point.x() + transform[0].y * point.y() + transform[0].z * point.z() +
            transform[0].w,
        transform[1].x * point.x() + transform[1].y * point.y() + transform[1].z * point.z() +
            transform[1].w,
        transform[2].x * point.x() + transform[2].y * point.y() + transform[2].z * point.z() +
            transform[2].w,
    };
}

/// \brief Transforms a vector by a row-major 3x3 transform.
///
/// \pre \p transform addresses 9 floats.
[[nodiscard]] KIRA_HOST_DEVICE inline Vec3f
transformVec(float const *transform, Vec3f const &vector) noexcept {
    return {
        transform[0] * vector.x() + transform[1] * vector.y() + transform[2] * vector.z(),
        transform[3] * vector.x() + transform[4] * vector.y() + transform[5] * vector.z(),
        transform[6] * vector.x() + transform[7] * vector.y() + transform[8] * vector.z(),
    };
}

/// \brief Transforms a vector by the linear part of a row-major 3x4 affine transform.
///
/// \pre \p transform addresses 12 floats.
[[nodiscard]] KIRA_HOST_DEVICE inline Vec3f
transformAffineVec(float const *transform, Vec3f const &vector) noexcept {
    return {
        transform[0] * vector.x() + transform[1] * vector.y() + transform[2] * vector.z(),
        transform[4] * vector.x() + transform[5] * vector.y() + transform[6] * vector.z(),
        transform[8] * vector.x() + transform[9] * vector.y() + transform[10] * vector.z(),
    };
}

template <typename Row>
    requires requires(Row const &row) {
        row.x;
        row.y;
        row.z;
    }
[[nodiscard]] KIRA_HOST_DEVICE inline Vec3f
transformVec(Row const *transform, Vec3f const &vector) noexcept {
    return {
        transform[0].x * vector.x() + transform[0].y * vector.y() + transform[0].z * vector.z(),
        transform[1].x * vector.x() + transform[1].y * vector.y() + transform[1].z * vector.z(),
        transform[2].x * vector.x() + transform[2].y * vector.y() + transform[2].z * vector.z(),
    };
}

/// \brief Multiplies a vector by the transpose of a row-major 3x3 transform.
///
/// \pre \p transform addresses 9 floats.
[[nodiscard]] KIRA_HOST_DEVICE inline Vec3f
transformTransposeVec(float const *transform, Vec3f const &vector) noexcept {
    return {
        transform[0] * vector.x() + transform[3] * vector.y() + transform[6] * vector.z(),
        transform[1] * vector.x() + transform[4] * vector.y() + transform[7] * vector.z(),
        transform[2] * vector.x() + transform[5] * vector.y() + transform[8] * vector.z(),
    };
}

/// \brief Multiplies a vector by the transpose of three transform rows.
template <typename Row>
    requires requires(Row const &row) {
        row.x;
        row.y;
        row.z;
    }
[[nodiscard]] KIRA_HOST_DEVICE inline Vec3f
transformTransposeVec(Row const *transform, Vec3f const &vector) noexcept {
    return {
        transform[0].x * vector.x() + transform[1].x * vector.y() + transform[2].x * vector.z(),
        transform[0].y * vector.x() + transform[1].y * vector.y() + transform[2].y * vector.z(),
        transform[0].z * vector.x() + transform[1].z * vector.y() + transform[2].z * vector.z(),
    };
}
} // namespace flux
