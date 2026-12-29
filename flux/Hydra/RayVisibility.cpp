#include "flux/Hydra/RayVisibility.h"

#include <pxr/base/tf/diagnostic.h>
#include <pxr/base/tf/staticTokens.h>
#include <pxr/base/tf/stringUtils.h>
#include <pxr/base/vt/value.h>

PXR_NAMESPACE_USING_DIRECTIVE

namespace {
// clang-format off
TF_DEFINE_PRIVATE_TOKENS(
    Tokens,
    ((renderLightGeometry, "inputs:karma:light:renderlightgeo"))
    ((renderVisibility, "karma:object:rendervisibility"))
);
// clang-format on
} // namespace

flux::RayVisibility HdFLuxGetLightRayVisibility(HdSceneDelegate &sceneDelegate, SdfPath const &id) {
    auto const seenByCamera =
        sceneDelegate.GetLightParamValue(id, Tokens->renderLightGeometry).GetWithDefault(false);
    return seenByCamera ? flux::RayVisibility::All : flux::RayVisibility::Secondary;
}

flux::RayVisibility HdFLuxGetMeshRayVisibility(HdSceneDelegate &sceneDelegate, SdfPath const &id) {
    auto const value = sceneDelegate.Get(id, Tokens->renderVisibility);
    if (value.IsEmpty())
        return flux::RayVisibility::All;

    // The value holds a std::string or a TfToken.
    auto const text = TfStringify(value);
    if (text == "*")
        return flux::RayVisibility::All;
    if (text == "-primary")
        return flux::RayVisibility::Secondary;
    // Karma's primary is only the rays that leave the camera. Camera also covers the rays that
    // continue from them through delta scatters.
    if (text == "primary")
        return flux::RayVisibility::Camera;

    TF_WARN(
        "%s: hdFLux does not support the %s \"%s\", so every ray sees the mesh", id.GetText(),
        Tokens->renderVisibility.GetText(), text.c_str()
    );
    return flux::RayVisibility::All;
}
