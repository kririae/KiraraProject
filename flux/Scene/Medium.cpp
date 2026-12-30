#include "flux/Scene/Medium.h"

#include <Eigen/Geometry>
#include <algorithm>
#include <stdexcept>

#include "flux/Core/Logging.h"
#include "flux/Scene/TXContext.h"
#include "kira/Anyhow.h"

namespace flux {
namespace {
[[nodiscard]] Spectrum boundCoefficient(char const *name, Spectrum coefficient) {
    for (auto &component : coefficient)
        if (component < 0.0F) {
            LogWarn("Medium: {} component {} is negative, using 0", name, component);
            component = 0.0F;
        }
    return coefficient;
}

[[nodiscard]] float boundG(float g) {
    float const bounded{std::clamp(g, -HGPhaseFunction::maxG, HGPhaseFunction::maxG)};
    if (bounded != g)
        LogWarn("Medium: g {} is out of range, using {}", g, bounded);
    return bounded;
}
} // namespace

Medium::Medium(TXContext &tx, kira::Properties const &props)
    : RenderObject(tx),
      sigmaA_(boundCoefficient("sigma_a", props.use_or<Spectrum>("sigma_a", Spectrum{}))),
      sigmaS_(boundCoefficient("sigma_s", props.use_or<Spectrum>("sigma_s", Spectrum{}))),
      g_(boundG(props.use_or<float>("g", 0.0F))) {
    if (props.contains("density"))
        density_ = tx.create<Volume>(props.use_view("density"));

    if (props.contains("transform")) {
        auto const values = props.use_array_view("transform");
        if (values.size() != transform_.size())
            throw kira::Anyhow("Medium: transform requires 12 row-major matrix elements");
        for (std::size_t index = 0; index < transform_.size(); ++index)
            transform_[index] = values.get<float>(index);
    }
}

void Medium::setSigmaA(Spectrum const &sigmaA) {
    setIfDifferent(sigmaA_, boundCoefficient("sigma_a", sigmaA), DirtyBits::SigmaA);
}

void Medium::setSigmaS(Spectrum const &sigmaS) {
    setIfDifferent(sigmaS_, boundCoefficient("sigma_s", sigmaS), DirtyBits::SigmaS);
}

void Medium::setG(float g) { setIfDifferent(g_, boundG(g), DirtyBits::G); }

void Medium::setDensity(Ref<Volume const> density) {
    if (density && (!getContext() || density->getContext() != getContext()))
        throw std::invalid_argument("Medium: density belongs to another context");
    setIfDifferent(density_, density, DirtyBits::Density);
}

Medium::Impl Medium::getImpl() const noexcept {
    Impl impl{.sigmaA = sigmaA_, .sigmaS = sigmaS_, .phase = {.g = g_}};
    if (!density_)
        return impl;
    impl.density = density_->getImpl();

    using Affine = Eigen::Transform<float, 3, Eigen::AffineCompact, Eigen::RowMajor>;
    auto const toAffine = [](std::array<float, 12> const &transform) {
        return Affine{Eigen::Map<Affine::MatrixType const>{transform.data()}};
    };
    Affine const volumeToWorld{toAffine(transform_) * toAffine(density_->getTransform())};
    // A density that the transform flattens fills no space.
    if (volumeToWorld.linear().determinant() == 0.0F)
        return {};
    Eigen::Map<Affine::MatrixType>{impl.worldToVolume.data()} = volumeToWorld.inverse().matrix();
    return impl;
}
} // namespace flux
