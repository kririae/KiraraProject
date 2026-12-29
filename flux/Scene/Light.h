#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "flux/Core/EnumFlags.h"
#include "flux/Core/Math.h"
#include "flux/Sampling/Warp.h"
#include "flux/Scene/RenderObject.h"
#include "flux/Shading/Frame.h"
#include "kira/Compiler.h"

namespace flux {
/// \brief Identifies a concrete light implementation.
enum class LightType : std::uint8_t {
    Point,
    Primitive,
    EnvMap,
    Distant,
    Count,
};

/// \brief Bit mask of concrete light implementations.
using LightTypeMask = std::uint32_t;

static_assert(
    static_cast<std::uint8_t>(LightType::Count) < std::numeric_limits<LightTypeMask>::digits
);

[[nodiscard]] constexpr LightTypeMask lightTypeBit(LightType type) noexcept {
    return LightTypeMask{1} << static_cast<std::uint8_t>(type);
}

/// \brief Identifies one concrete light in a backend scene.
struct LightHandle {
    LightType type{};
    /// Index within the light type, or the primitive index for an emissive surface.
    std::uint32_t index{};

    [[nodiscard]] friend bool operator==(LightHandle const &, LightHandle const &) = default;
};

/// \brief Result of selecting one light.
struct SampledLight {
    LightHandle light{};
    /// A zero PMF marks an invalid selection.
    float pmf{};
};

/// \brief Path vertex data used to select and sample lights.
struct LightSamplingContext {
    /// World-space receiving position.
    Vec3f position{};
    /// World-space geometric normal, or zero if the position is not on a surface.
    Vec3f normal{};
};

/// \brief Result of sampling incident radiance from one selected light.
///
/// A zero PDF marks an invalid sample. Scene sampling includes light selection in \c pdf.
struct DirectLightSample {
    /// Incident radiance along \c wi.
    Spectrum radiance{};
    /// World-space direction from the receiving position toward the light.
    Vec3f wi{};
    /// World-space target for Point and Primitive samples.
    Vec3f position{};
    /// World-space geometric normal of the light's surface at \c position, or zero for a point
    /// light.
    Vec3f normal{};
    /// Solid-angle density, or discrete mass for a delta light.
    float pdf{};
    /// Whether the light has no competing BSDF or phase function sample.
    bool delta{};
    LightType type{LightType::Point};

    [[nodiscard]] KIRA_HOST_DEVICE bool isInfLight() const noexcept {
        return type == LightType::EnvMap || type == LightType::Distant;
    }
};

/// \brief Host-side base for lights.
class Light : public RenderObject {
protected:
    Light(TXContext &tx, LightType type);

public:
    [[nodiscard]] LightType getType() const noexcept { return type_; }
    [[nodiscard]] bool isRoot() const noexcept override { return true; }

private:
    LightType type_;
};

/// \brief Isotropic point light with RGB radiant intensity.
///
/// \par Properties
/// - \c position: optional world-space Vec3f position; defaults to zero.
/// - \c intensity: optional nonnegative RGB radiant intensity; defaults to one.
class PointLight final : public Light {
    friend class TXContext;

public:
    struct Impl;

    /// \brief Properties of a point light that a setter can change.
    ///
    /// One bit per setter. A setter records its bit only when the value changes.
    enum class DirtyBits : std::uint32_t {
        None = 0,
        Position = 1U << 0U,
        Intensity = 1U << 1U,
    };

    /// World-space light position.
    [[nodiscard]] Vec3f const &getPosition() const noexcept { return position_; }

    /// Sets the world-space light position.
    void setPosition(Vec3f const &position);

    /// RGB radiant intensity.
    [[nodiscard]] Spectrum const &getIntensity() const noexcept { return intensity_; }

    /// Sets the RGB radiant intensity.
    void setIntensity(Spectrum const &intensity);

    [[nodiscard]] Impl getImpl() const noexcept;
    [[nodiscard]] float estimatePower() const noexcept;

private:
    PointLight(TXContext &tx, kira::Properties const &props);

    Vec3f position_{};
    Spectrum intensity_{1.0F, 1.0F, 1.0F};
};

struct PointLight::Impl {
    /// World-space light position.
    Vec3f position{};
    /// RGB radiant intensity.
    Spectrum intensity{};

public:
    /// \brief Samples incident radiance at \p ctx.
    ///
    /// A point light has one discrete direction, so a valid sample has unit
    /// conditional mass and \c delta set. A coincident receiving position
    /// produces an invalid sample.
    [[nodiscard]] KIRA_HOST_DEVICE DirectLightSample
    sampleDirect(LightSamplingContext const &ctx) const noexcept;
};

KIRA_HOST_DEVICE inline DirectLightSample
PointLight::Impl::sampleDirect(LightSamplingContext const &ctx) const noexcept {
    auto const d = position - ctx.position;
    auto const dist2 = d.norm2();
    if (!(dist2 > 0.0F))
        return {};

    auto const dist = std::sqrt(dist2);
    return {
        .radiance = intensity / dist2,
        .wi = d / dist,
        .position = position,
        .pdf = 1.0F,
        .delta = true,
        .type = LightType::Point,
    };
}

template <> inline constexpr bool isEnumFlags<PointLight::DirtyBits> = true;

/// \brief Distant source with uniform irradiance across the scene.
///
/// \par Properties
/// - \c direction points along the travel of light in world space.
/// - \c irradiance is the RGB irradiance at normal incidence for each sampled direction.
/// - \c angle is the full angular diameter in degrees, from 0 to 180.
class DistantLight final : public Light {
    friend class TXContext;

public:
    struct Impl;

    enum class DirtyBits : std::uint32_t {
        None = 0,
        Direction = 1U << 0U,
        Irradiance = 1U << 1U,
        Angle = 1U << 2U,
    };

    /// \brief Returns the unit vector along which light travels.
    [[nodiscard]] Vec3f const &getDirection() const noexcept { return direction_; }
    void setDirection(Vec3f const &direction);

    [[nodiscard]] Spectrum const &getIrradiance() const noexcept { return irradiance_; }
    void setIrradiance(Spectrum const &irradiance);

    [[nodiscard]] float getAngle() const noexcept { return angle_; }
    void setAngle(float degrees);

    [[nodiscard]] Impl getImpl() const noexcept;
    [[nodiscard]] float estimatePower(float sceneRadius) const noexcept;

private:
    DistantLight(TXContext &tx, kira::Properties const &props);

    Vec3f direction_{0.0F, -1.0F, 0.0F};
    Spectrum irradiance_{1.0F, 1.0F, 1.0F};
    float angle_{};
};

struct DistantLight::Impl {
    Vec3f direction;
    Spectrum irradiance;
    float oneMinusCosHalfAngle;

    /// \brief Averages the full irradiance over directions uniform in solid angle.
    ///
    /// Only direct sampling reaches this light. Its conditional mass stays one
    /// even when the cone has a positive opening angle.
    [[nodiscard]] KIRA_HOST_DEVICE DirectLightSample sampleDirect(Vec2f const &u) const noexcept;
};

KIRA_HOST_DEVICE inline DirectLightSample
DistantLight::Impl::sampleDirect(Vec2f const &u) const noexcept {
    Vec3f wi{-direction};
    if (oneMinusCosHalfAngle > 0.0F) {
        // The squared disk radius is uniform. Keep 1 - cos(theta) for narrow cones.
        Vec2f const disk{uniformSampleDisk(u)};
        float const offset{disk.norm2() * oneMinusCosHalfAngle};
        float const scale{std::sqrt(oneMinusCosHalfAngle * (2.0F - offset))};
        wi = Frame{wi}.toWorld({disk.x() * scale, disk.y() * scale, 1.0F - offset});
    }
    return {
        .radiance = irradiance,
        .wi = wi,
        .pdf = 1.0F,
        .delta = true,
        .type = LightType::Distant,
    };
}

template <> inline constexpr bool isEnumFlags<DistantLight::DirtyBits> = true;

static_assert(std::is_standard_layout_v<DirectLightSample>);
static_assert(std::is_trivially_copyable_v<DirectLightSample>);
static_assert(std::is_standard_layout_v<LightHandle>);
static_assert(std::is_trivially_copyable_v<LightHandle>);
static_assert(std::is_standard_layout_v<SampledLight>);
static_assert(std::is_trivially_copyable_v<SampledLight>);
static_assert(std::is_standard_layout_v<LightSamplingContext>);
static_assert(std::is_trivially_copyable_v<LightSamplingContext>);
static_assert(std::is_standard_layout_v<PointLight::Impl>);
static_assert(std::is_trivially_copyable_v<PointLight::Impl>);
static_assert(std::is_standard_layout_v<DistantLight::Impl>);
static_assert(std::is_trivially_copyable_v<DistantLight::Impl>);
} // namespace flux
