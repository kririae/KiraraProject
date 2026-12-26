#pragma once

#include <pxr/imaging/hd/light.h>

#include "flux/Core/Object.h"

namespace flux {
class Context;
class DistantLight;
} // namespace flux

/// \brief A Hydra distant light that renders as a distant light of the Context.
class HdFLuxDistantLight final : public pxr::HdLight {
public:
    explicit HdFLuxDistantLight(pxr::SdfPath const &id);
    ~HdFLuxDistantLight() override;

    void Sync(
        pxr::HdSceneDelegate *sceneDelegate, pxr::HdRenderParam *renderParam,
        pxr::HdDirtyBits *dirtyBits
    ) override;

    pxr::HdDirtyBits GetInitialDirtyBitsMask() const override;

    void Finalize(pxr::HdRenderParam *renderParam) override;

private:
    void syncLight(flux::Context &context, pxr::HdSceneDelegate &sceneDelegate);
    void removeLight(flux::Context &context);

    /// Null while the Context holds no light of this prim.
    flux::Ref<flux::DistantLight> light_;
};
