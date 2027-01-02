#include "flux/Scene/Medium.h"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "flux/Core/Logging.h"
#include "flux/Scene/TXContext.h"
#include "kira/Anyhow.h"

namespace flux {
namespace {
using Affine = Eigen::Transform<float, 3, Eigen::AffineCompact, Eigen::RowMajor>;

[[nodiscard]] Affine toAffine(std::array<float, 12> const &transform) {
    return Affine{Eigen::Map<Affine::MatrixType const>{transform.data()}};
}

[[nodiscard]] std::array<float, 12> invertAffine(Affine const &volumeToWorld) {
    std::array<float, 12> worldToVolume{};
    Eigen::Map<Affine::MatrixType>{worldToVolume.data()} = volumeToWorld.inverse().matrix();
    return worldToVolume;
}

[[nodiscard]] Spectrum boundFactor(std::string_view name, Spectrum factor) {
    for (auto &component : factor) {
        float const bounded{std::clamp(component, 0.0F, std::numeric_limits<float>::max())};
        if (bounded != component)
            LogWarn("Medium: {} component {} is out of range, using {}", name, component, bounded);
        component = bounded;
    }
    return factor;
}

void warnAlbedo(Volume const &albedo) {
    float const activeMax{albedo.getActiveMax().hmax()};
    if (activeMax > 1.0F)
        LogWarn("Medium: albedo may reach {}, using 1 where it is larger", activeMax);
}

[[nodiscard]] float boundG(float g) {
    float const bounded{std::clamp(g, -HGPhaseFunction::maxG, HGPhaseFunction::maxG)};
    if (bounded != g)
        LogWarn("Medium: g {} is out of range, using {}", g, bounded);
    return bounded;
}

/// \brief Moves the value of a constant volume into \p factor.
void foldConstant(Volume::Impl &volume, Spectrum &factor) {
    if (volume.type != VolumeType::Constant)
        return;
    factor = factor * volume.storage.constant;
    volume.storage.constant = Spectrum{1.0F};
}
} // namespace

Medium::Medium(TXContext &tx, kira::Properties const &props)
    : RenderObject(tx), albedo_(Volume::resolve(tx, props, "albedo", Spectrum{0.75F})),
      g_(boundG(props.use_or<float>("g", 0.0F))),
      density_(Volume::resolve(tx, props, "density", Spectrum{1.0F})),
      emission_(Volume::resolve(tx, props, "emission", Spectrum{0.0F})) {
    if (density_.dynamicCast<BlackbodyVolume const>()) {
        LogWarn("Medium: a blackbody volume cannot be a density, using 0");
        density_ = tx.create<ConstantVolume>(Spectrum{0.0F});
    }
    if (props.contains("sigma_t"))
        sigmaT_ = boundFactor("sigma_t", useSpectrum(props, "sigma_t"));
    if (props.contains("emission_scale"))
        emissionScale_ = boundFactor("emission_scale", useSpectrum(props, "emission_scale"));
    warnAlbedo(*albedo_);

    if (props.contains("transform")) {
        auto const values = props.use_array_view("transform");
        if (values.size() != transform_.size())
            throw kira::Anyhow("Medium: transform requires 12 row-major matrix elements");
        for (std::size_t index = 0; index < transform_.size(); ++index)
            transform_[index] = values.get<float>(index);
        transform_ = makeInvertible(transform_);
    }
}

void Medium::setSigmaT(Spectrum const &sigmaT) {
    setIfDifferent(sigmaT_, boundFactor("sigma_t", sigmaT), DirtyBits::SigmaT);
}

void Medium::setAlbedo(Ref<Volume const> albedo) {
    bool const changes{albedo != albedo_};
    replaceVolume(albedo_, std::move(albedo), DirtyBits::Albedo);
    if (changes)
        warnAlbedo(*albedo_);
}

void Medium::setG(float g) { setIfDifferent(g_, boundG(g), DirtyBits::G); }

void Medium::setDensity(Ref<Volume const> density) {
    replaceVolume(density_, std::move(density), DirtyBits::Density);
}

void Medium::setEmission(Ref<Volume const> emission) {
    replaceVolume(emission_, std::move(emission), DirtyBits::Emission);
}

void Medium::setEmissionScale(Spectrum const &scale) {
    setIfDifferent(emissionScale_, boundFactor("emission_scale", scale), DirtyBits::EmissionScale);
}

void Medium::replaceVolume(Ref<Volume const> &property, Ref<Volume const> volume, DirtyBits bits) {
    if (!volume)
        throw std::invalid_argument("Medium: volume must not be null");
    if (!getContext() || volume->getContext() != getContext())
        throw std::invalid_argument("Medium: volume belongs to another context");
    setIfDifferent(property, volume, bits);
}

int Medium::computeDensityLog2BrickWidth() const noexcept {
    Affine const densityToWorld{toAffine(transform_) * toAffine(density_->getTransform())};
    float const voxelVolume{std::abs(densityToWorld.linear().determinant())};
    float const voxelTau{std::cbrt(voxelVolume) * (sigmaT_ * density_->getActiveMax()).hmax()};

    // 8 / sqrt(voxelTau), rounded to a power of two between 8 and 32.
    return voxelTau > 0.5F ? 3 : voxelTau > 0.125F ? 4 : 5;
}

Medium::Impl Medium::makeImpl(
    Volume::Impl const &density, MajorantGrid const &densityMajorantGrid,
    Volume::Impl const &albedo, //
    Volume::Impl const &emission, MajorantGrid const &emissionMajorantGrid
) const noexcept {
    Affine const mediumToWorld{toAffine(transform_)};
    Impl impl{
        .sigmaT = sigmaT_,
        .phase = {.g = g_},
        .density = density,
        .densityMajorantGrid = densityMajorantGrid,
        .albedo = albedo,
        .emissionScale = emissionScale_,
        .emission = emission,
        .emissionMajorantGrid = emissionMajorantGrid,
        .worldToDensity = invertAffine(mediumToWorld * toAffine(density_->getTransform())),
        .worldToAlbedo = invertAffine(mediumToWorld * toAffine(albedo_->getTransform())),
        .worldToEmission = invertAffine(mediumToWorld * toAffine(emission_->getTransform())),
    };

    foldConstant(impl.density, impl.sigmaT);
    foldConstant(impl.emission, impl.emissionScale);
    return impl;
}
} // namespace flux
