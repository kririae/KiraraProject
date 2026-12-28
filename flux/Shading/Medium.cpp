#include "flux/Shading/Medium.h"

#include "flux/Core/Logging.h"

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
      sigmaS_(boundCoefficient("sigma_s", props.use_or<Spectrum>("sigma_s", Spectrum{}))) {}

void Medium::setSigmaA(Spectrum const &sigmaA) {
    setIfDifferent(sigmaA_, boundCoefficient("sigma_a", sigmaA), DirtyBits::SigmaA);
}

void Medium::setSigmaS(Spectrum const &sigmaS) {
    setIfDifferent(sigmaS_, boundCoefficient("sigma_s", sigmaS), DirtyBits::SigmaS);
}

Medium::Impl Medium::getImpl() const noexcept { return {.sigmaA = sigmaA_, .sigmaS = sigmaS_}; }
} // namespace flux
