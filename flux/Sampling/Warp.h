#pragma once

/// \file flux/Sampling/Warp.h
/// \brief Maps from uniform samples to directions, points, and indices, and their densities.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>

#include "flux/Core/Math.h"
#include "flux/Core/MathUtils.h"
#include "kira/Compiler.h"

namespace flux {
/// \brief Maps one uniform variate to triangle barycentric coordinates.
///
/// Uses the Basu-Owen recursive triangle subdivision.
/// \pre \p sample is in \f$[0,1)\f$.
/// \see https://pharr.org/matt/blog/2019/02/27/triangle-sampling-1
[[nodiscard]] KIRA_HOST_DEVICE inline Vec2f lowDiscrepancySampleTriangle(float sample) noexcept {
    auto fixed = static_cast<std::uint32_t>(sample * 4294967296.0F);
    float x = 0.0F;
    float y = 0.0F;
    float width = 0.5F;

#if defined(__CUDA_ARCH__)
#pragma unroll 8
#endif
    for (std::uint32_t index = 0; index < 16; ++index) {
        auto const bits = fixed >> 30;
        auto const flip = (bits & 3U) == 0;
        y += ((bits & 1U) == 0) * width;
        x += ((bits & 2U) == 0) * width;
        width *= flip ? -0.5F : 0.5F;
        fixed <<= 2;
    }
    return {x + width / 3.0F, y + width / 3.0F};
}

/// \brief Maps a uniform square sample to a uniform point on the unit disk.
///
/// \param sample Point in the half-open unit square.
/// \return Point inside the unit disk.
[[nodiscard]] KIRA_HOST_DEVICE inline Vec2f uniformSampleDisk(Vec2f const &sample) noexcept {
    auto const offset = sample * 2.0F - Vec2f{1.0F, 1.0F};
    if (offset.x() == 0.0F && offset.y() == 0.0F)
        return {};

    constexpr auto piOverFour = std::numbers::pi_v<float> * 0.25F;
    constexpr auto piOverTwo = std::numbers::pi_v<float> * 0.5F;
    float radius;
    float angle;
    if (std::abs(offset.x()) > std::abs(offset.y())) {
        radius = offset.x();
        angle = piOverFour * offset.y() / offset.x();
    } else {
        radius = offset.y();
        angle = piOverTwo - piOverFour * offset.x() / offset.y();
    }

    return Vec2f{std::cos(angle), std::sin(angle)} * radius;
}

/// \brief Maps a uniform square sample to a cosine-weighted hemisphere.
///
/// The local positive z axis is the hemisphere pole.
[[nodiscard]] KIRA_HOST_DEVICE inline Vec3f cosineSampleHemisphere(Vec2f const &sample) noexcept {
    auto const disk = uniformSampleDisk(sample);
    auto const z = std::sqrt(std::max(0.0F, 1.0F - disk.norm2()));
    return {disk.x(), disk.y(), z};
}

/// \brief Maps a uniform square sample to the unit sphere.
[[nodiscard]] KIRA_HOST_DEVICE inline Vec3f uniformSampleSphere(Vec2f const &sample) noexcept {
    auto const z = 1.0F - 2.0F * sample.y();
    auto const radius = std::sqrt(std::max(0.0F, 1.0F - z * z));
    auto const phi = 2.0F * std::numbers::pi_v<float> * sample.x();
    float sinPhi;
    float cosPhi;
    sinCos(phi, sinPhi, cosPhi);
    return {radius * cosPhi, radius * sinPhi, z};
}

/// \brief Returns the solid-angle PDF of cosine-weighted hemisphere sampling.
[[nodiscard]] KIRA_HOST_DEVICE inline float cosineHemispherePdf(Vec3f const &direction) noexcept {
    constexpr auto inversePi = std::numbers::inv_pi_v<float>;
    return std::max(direction.z(), 0.0F) * inversePi;
}

/// \brief Samples an index with a probability proportional to its weight.
///
/// Never returns an index without weight.
/// \pre \p weights are nonnegative with a positive sum. \p sample is in \f$[0,1)\f$.
[[nodiscard]] KIRA_HOST_DEVICE inline std::uint32_t
sampleDiscrete(Vec3f const &weights, float sample) noexcept {
    Vec3f const cdf{
        weights.x(),
        weights.x() + weights.y(),
        weights.x() + weights.y() + weights.z(),
    };
    float const target{sample * cdf.z()};
    if (target < cdf.x())
        return 0;
    return target < cdf.y() ? 1 : 2;
}
} // namespace flux
