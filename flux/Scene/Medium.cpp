#include "flux/Scene/Medium.h"

#include <Eigen/Geometry>
#include <algorithm>
#include <limits>
#include <stdexcept>

#include "flux/Core/Logging.h"
#include "flux/Scene/TXContext.h"
#include "kira/Anyhow.h"

namespace flux {
namespace {
[[nodiscard]] Spectrum boundSpectrum(char const *name, Spectrum value, float max) {
    for (auto &component : value) {
        float const bounded{std::clamp(component, 0.0F, max)};
        if (bounded != component)
            LogWarn("Medium: {} component {} is out of range, using {}", name, component, bounded);
        component = bounded;
    }
    return value;
}

[[nodiscard]] Spectrum boundSigmaT(Spectrum const &sigmaT) {
    return boundSpectrum("sigma_t", sigmaT, std::numeric_limits<float>::max());
}

[[nodiscard]] Spectrum boundAlbedo(Spectrum const &albedo) {
    return boundSpectrum("albedo", albedo, 1.0F);
}

[[nodiscard]] float boundG(float g) {
    float const bounded{std::clamp(g, -HGPhaseFunction::maxG, HGPhaseFunction::maxG)};
    if (bounded != g)
        LogWarn("Medium: g {} is out of range, using {}", g, bounded);
    return bounded;
}
} // namespace

Medium::Medium(TXContext &tx, kira::Properties const &props)
    : RenderObject(tx), albedo_(boundAlbedo(props.use_or<Spectrum>("albedo", Spectrum{0.75F}))),
      g_(boundG(props.use_or<float>("g", 0.0F))),
      density_(Volume::resolve(tx, props, "density", Spectrum{1.0F})) {
    if (props.contains("sigma_t"))
        sigmaT_ = boundSigmaT(useSpectrum(props, "sigma_t"));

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

void Medium::setAlbedo(Spectrum const &albedo) {
    setIfDifferent(albedo_, boundAlbedo(albedo), DirtyBits::Albedo);
}

void Medium::setG(float g) { setIfDifferent(g_, boundG(g), DirtyBits::G); }

void Medium::setDensity(Ref<Volume const> density) {
    if (!density)
        throw std::invalid_argument("Medium: density must not be null");
    if (!getContext() || density->getContext() != getContext())
        throw std::invalid_argument("Medium: density belongs to another context");
    setIfDifferent(density_, density, DirtyBits::Density);
}

Medium::Impl Medium::getImpl() const noexcept {
    Impl impl{
        .sigmaT = sigmaT_,
        .albedo = albedo_,
        .phase = {.g = g_},
        .density = density_->getImpl(),
    };
    if (impl.density.type == VolumeType::Constant) {
        impl.sigmaT = impl.sigmaT * impl.density.storage.constant;
        impl.density.storage.constant = Spectrum{1.0F};
    }

    using Affine = Eigen::Transform<float, 3, Eigen::AffineCompact, Eigen::RowMajor>;
    auto const toAffine = [](std::array<float, 12> const &transform) {
        return Affine{Eigen::Map<Affine::MatrixType const>{transform.data()}};
    };
    Affine const volumeToWorld{toAffine(transform_) * toAffine(density_->getTransform())};
    // A medium that the transform flattens fills no space.
    if (volumeToWorld.linear().determinant() == 0.0F)
        return {};
    Eigen::Map<Affine::MatrixType>{impl.worldToVolume.data()} = volumeToWorld.inverse().matrix();
    return impl;
}
} // namespace flux
