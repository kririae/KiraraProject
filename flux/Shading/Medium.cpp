#include "flux/Shading/Medium.h"

#include <Eigen/Geometry>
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
} // namespace

Medium::Medium(TXContext &tx, kira::Properties const &props)
    : RenderObject(tx),
      sigmaA_(boundCoefficient("sigma_a", props.use_or<Spectrum>("sigma_a", Spectrum{}))),
      sigmaS_(boundCoefficient("sigma_s", props.use_or<Spectrum>("sigma_s", Spectrum{}))) {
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

void Medium::setDensity(Ref<Volume const> density) {
    if (density && (!getContext() || density->getContext() != getContext()))
        throw std::invalid_argument("Medium: density belongs to another context");
    setIfDifferent(density_, density, DirtyBits::Density);
}

Medium::Impl Medium::getImpl() const noexcept {
    using Affine = Eigen::Transform<float, 3, Eigen::AffineCompact, Eigen::RowMajor>;

    Impl impl{.sigmaA = sigmaA_, .sigmaS = sigmaS_};
    if (density_)
        impl.density = density_->getImpl();

    Affine volumeToWorld;
    volumeToWorld.matrix() = Eigen::Map<Affine::MatrixType const>{transform_.data()};
    Eigen::Map<Affine::MatrixType>{impl.worldToVolume.data()} = volumeToWorld.inverse().matrix();
    return impl;
}
} // namespace flux
