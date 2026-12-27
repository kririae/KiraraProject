#include "flux/Hydra/RayVisibility.h"

#include <pxr/base/tf/staticTokens.h>

PXR_NAMESPACE_USING_DIRECTIVE

namespace {
// clang-format off
TF_DEFINE_PRIVATE_TOKENS(
    Tokens,
    ((renderLightGeometry, "inputs:karma:light:renderlightgeo"))
);
// clang-format on
} // namespace

flux::RayVisibility HdFLuxGetLightRayVisibility(HdSceneDelegate &sceneDelegate, SdfPath const &id) {
    auto const seenByCamera =
        sceneDelegate.GetLightParamValue(id, Tokens->renderLightGeometry).GetWithDefault(false);
    return seenByCamera ? flux::RayVisibility::All : flux::RayVisibility::Secondary;
}
