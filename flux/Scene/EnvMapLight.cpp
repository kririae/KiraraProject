#include "flux/Scene/EnvMapLight.h"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>

#include "flux/Core/Logging.h"
#include "flux/Scene/TXContext.h"
#include "flux/Shading/Texture.h"

namespace flux {
namespace {
using Matrix = Eigen::Matrix<float, 3, 3, Eigen::RowMajor>;

[[nodiscard]] std::array<float, 9> makeRotation(Vec3f const &degrees) {
    auto const radians = degrees * (std::numbers::pi_v<float> / 180.0F);
    auto const cx = std::cos(radians.x());
    auto const sx = std::sin(radians.x());
    auto const cy = std::cos(radians.y());
    auto const sy = std::sin(radians.y());
    auto const cz = std::cos(radians.z());
    auto const sz = std::sin(radians.z());
    Matrix const rotateX{{1.0F, 0.0F, 0.0F}, {0.0F, cx, sx}, {0.0F, -sx, cx}};
    Matrix const rotateY{{cy, 0.0F, -sy}, {0.0F, 1.0F, 0.0F}, {sy, 0.0F, cy}};
    Matrix const rotateZ{{cz, sz, 0.0F}, {-sz, cz, 0.0F}, {0.0F, 0.0F, 1.0F}};
    Matrix const rotation = (rotateX * rotateY * rotateZ).transpose();

    std::array<float, 9> result{};
    std::copy_n(rotation.data(), result.size(), result.begin());
    return result;
}

void clampScale(Spectrum &scale) {
    for (auto &component : scale)
        if (component < 0.0F) {
            LogWarn("EnvMapLight: scale component {} is negative, using 0", component);
            component = 0.0F;
        }
}
} // namespace

EnvMapLight::EnvMapLight(TXContext &tx, kira::Properties const &props)
    : Light(tx, LightType::EnvMap),
      texture_(Texture::resolve(tx, props, "texture", Spectrum{1.0F, 1.0F, 1.0F})) {
    if (auto const image = texture_.dynamicCast<ImageTexture const>();
        image && !image->getTiles().empty())
        throw std::invalid_argument("EnvMapLight: texture must not be a UDIM image");
    if (props.is_type_of<float>("scale"))
        scale_ = Spectrum{props.use<float>("scale")};
    else
        scale_ = props.use_or<Spectrum>("scale", scale_);
    rotation_ = makeRotation(props.use_or<Vec3f>("rotation", Vec3f{}));
    clampScale(scale_);
}

void EnvMapLight::setTexture(Ref<Texture const> texture) {
    if (!texture)
        throw std::invalid_argument("EnvMapLight: texture must not be null");
    if (!getContext() || texture->getContext() != getContext())
        throw std::invalid_argument("EnvMapLight: texture belongs to another context");
    if (auto const image = texture.dynamicCast<ImageTexture const>();
        image && !image->getTiles().empty())
        throw std::invalid_argument("EnvMapLight: texture must not be a UDIM image");
    setIfDifferent(texture_, texture, DirtyBits::Texture);
}

void EnvMapLight::setScale(Spectrum const &scale) {
    // Compare the clamped value, which is what the light stores.
    auto clamped = scale;
    clampScale(clamped);
    setIfDifferent(scale_, clamped, DirtyBits::Scale);
}

void EnvMapLight::setRotation(std::array<float, 9> const &rotation) {
    setIfDifferent(rotation_, rotation, DirtyBits::Rotation);
}

EnvMapLight::Impl EnvMapLight::getImpl(Distribution2D distribution) const {
    Matrix const basis{{0.0F, 0.0F, 1.0F}, {-1.0F, 0.0F, 0.0F}, {0.0F, 1.0F, 0.0F}};
    Matrix const worldToEnv = basis * Eigen::Map<Matrix const>{rotation_.data()}.transpose();

    auto result = Impl{
        .texture = texture_->getImpl(),
        .distribution = distribution,
        .scale = scale_,
        .worldToEnv = {},
    };
    std::copy_n(worldToEnv.data(), result.worldToEnv.size(), result.worldToEnv.begin());
    return result;
}

float EnvMapLight::estimatePower(float sceneRadius, float luminanceIntegral) const noexcept {
    return std::numbers::pi_v<float> * sceneRadius * sceneRadius * luminanceIntegral;
}
} // namespace flux
