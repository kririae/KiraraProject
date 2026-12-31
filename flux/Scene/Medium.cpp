#include "flux/Scene/Medium.h"

#include <Eigen/Geometry>
#include <algorithm>
#include <limits>
#include <stdexcept>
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

[[nodiscard]] std::array<float, 12>
makeWorldToVolume(Affine const &mediumToWorld, std::array<float, 12> const &volumeToMedium) {
    Affine const volumeToWorld{mediumToWorld * toAffine(volumeToMedium)};
    std::array<float, 12> worldToVolume{};
    Eigen::Map<Affine::MatrixType>{worldToVolume.data()} = volumeToWorld.inverse().matrix();
    return worldToVolume;
}

[[nodiscard]] Spectrum boundSigmaT(Spectrum sigmaT) {
    for (auto &component : sigmaT) {
        float const bounded{std::clamp(component, 0.0F, std::numeric_limits<float>::max())};
        if (bounded != component)
            LogWarn("Medium: sigma_t component {} is out of range, using {}", component, bounded);
        component = bounded;
    }
    return sigmaT;
}

void warnAlbedo(Volume const &albedo) {
    float const maxValue{albedo.getImpl().getMaxValue()};
    if (maxValue > 1.0F)
        LogWarn("Medium: albedo reaches {}, using 1 where it is larger", maxValue);
}

[[nodiscard]] float boundG(float g) {
    float const bounded{std::clamp(g, -HGPhaseFunction::maxG, HGPhaseFunction::maxG)};
    if (bounded != g)
        LogWarn("Medium: g {} is out of range, using {}", g, bounded);
    return bounded;
}
} // namespace

Medium::Medium(TXContext &tx, kira::Properties const &props)
    : RenderObject(tx), albedo_(Volume::resolve(tx, props, "albedo", Spectrum{0.75F})),
      g_(boundG(props.use_or<float>("g", 0.0F))),
      density_(Volume::resolve(tx, props, "density", Spectrum{1.0F})) {
    if (props.contains("sigma_t"))
        sigmaT_ = boundSigmaT(useSpectrum(props, "sigma_t"));
    warnAlbedo(*albedo_);

    if (props.contains("transform")) {
        auto const values = props.use_array_view("transform");
        if (values.size() != transform_.size())
            throw kira::Anyhow("Medium: transform requires 12 row-major matrix elements");
        for (std::size_t index = 0; index < transform_.size(); ++index)
            transform_[index] = values.get<float>(index);
    }
}

void Medium::setSigmaT(Spectrum const &sigmaT) {
    setIfDifferent(sigmaT_, boundSigmaT(sigmaT), DirtyBits::SigmaT);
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

void Medium::replaceVolume(Ref<Volume const> &property, Ref<Volume const> volume, DirtyBits bits) {
    if (!volume)
        throw std::invalid_argument("Medium: volume must not be null");
    if (!getContext() || volume->getContext() != getContext())
        throw std::invalid_argument("Medium: volume belongs to another context");
    setIfDifferent(property, volume, bits);
}

Medium::Impl Medium::getImpl() const noexcept {
    Affine const mediumToWorld{toAffine(transform_)};
    // A medium that the transform flattens fills no space.
    if (mediumToWorld.linear().determinant() == 0.0F)
        return {};

    Impl impl{
        .sigmaT = sigmaT_,
        .phase = {.g = g_},
        .density = density_->getImpl(),
        .albedo = albedo_->getImpl(),
        .worldToDensity = makeWorldToVolume(mediumToWorld, density_->getTransform()),
        .worldToAlbedo = makeWorldToVolume(mediumToWorld, albedo_->getTransform()),
    };

    if (impl.density.type == VolumeType::Constant) {
        impl.sigmaT = impl.sigmaT * impl.density.storage.constant;
        impl.density.storage.constant = Spectrum{1.0F};
    }
    return impl;
}
} // namespace flux
