#include "flux/Scene/Light.h"

#include <algorithm>
#include <cmath>
#include <numbers>

#include "flux/Core/Logging.h"
#include "flux/Core/MathUtils.h"

namespace flux {
namespace {
[[nodiscard]] Spectrum boundEmission(Spectrum value, char const *property) {
    for (auto &component : value)
        if (component < 0.0F) {
            LogWarn("{} component {} is negative, using 0", property, component);
            component = 0.0F;
        }
    return value;
}
} // namespace

Light::Light(TXContext &tx, LightType type) : RenderObject(tx), type_(type) {}

PointLight::PointLight(TXContext &tx, kira::Properties const &props) : Light(tx, LightType::Point) {
    position_ = props.use_or<Vec3f>("position", position_);
    setIntensity(props.use_or<Spectrum>("intensity", intensity_));
}

void PointLight::setPosition(Vec3f const &position) {
    setIfDifferent(position_, position, DirtyBits::Position);
}

void PointLight::setIntensity(Spectrum const &intensity) {
    setIfDifferent(
        intensity_, boundEmission(intensity, "PointLight: intensity"), DirtyBits::Intensity
    );
}

PointLight::Impl PointLight::getImpl() const noexcept {
    return {
        .position = position_,
        .intensity = intensity_,
    };
}

float PointLight::estimatePower() const noexcept {
    return 4.0F * std::numbers::pi_v<float> * luminance(intensity_);
}

DistantLight::DistantLight(TXContext &tx, kira::Properties const &props)
    : Light(tx, LightType::Distant) {
    setDirection(props.use_or<Vec3f>("direction", direction_));
    setIrradiance(props.use_or<Spectrum>("irradiance", irradiance_));
    setAngle(props.use_or<float>("angle", angle_));
}

void DistantLight::setDirection(Vec3f const &direction) {
    if (direction == direction_)
        return;
    float const length{direction.norm()};
    if (length == 0.0F) {
        LogWarn("DistantLight: direction is zero, keeping the previous direction");
        return;
    }

    setIfDifferent(direction_, Vec3f{direction / length}, DirtyBits::Direction);
}

void DistantLight::setIrradiance(Spectrum const &irradiance) {
    setIfDifferent(
        irradiance_, boundEmission(irradiance, "DistantLight: irradiance"), DirtyBits::Irradiance
    );
}

void DistantLight::setAngle(float degrees) {
    float const bounded{std::clamp(degrees, 0.0F, 180.0F)};
    if (degrees != bounded)
        LogWarn("DistantLight: invalid angle {}, using {}", degrees, bounded);
    setIfDifferent(angle_, bounded, DirtyBits::Angle);
}

DistantLight::Impl DistantLight::getImpl() const noexcept {
    float const sinQuarterAngle{std::sin(angle_ * (std::numbers::pi_v<float> / 720.0F))};
    return {
        .direction = direction_,
        .irradiance = irradiance_,
        .oneMinusCosHalfAngle = 2.0F * sinQuarterAngle * sinQuarterAngle,
    };
}

float DistantLight::estimatePower(float sceneRadius) const noexcept {
    return std::numbers::pi_v<float> * sceneRadius * sceneRadius * luminance(irradiance_);
}
} // namespace flux
