#include "flux/Hydra/DistantLight.h"

#include <pxr/base/gf/vec3d.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/imaging/hd/changeTracker.h>
#include <pxr/imaging/hd/sceneDelegate.h>

#include <cmath>
#include <exception>
#include <numbers>

#include "flux/Hydra/LightEmission.h"
#include "flux/Hydra/RenderParam.h"
#include "flux/Scene/Context.h"
#include "flux/Scene/Light.h"
#include "kira/Properties.h"

PXR_NAMESPACE_USING_DIRECTIVE

namespace {
/// Returns the irradiance at normal incidence of a UsdLux distant light that spans \p angle
/// degrees.
[[nodiscard]] flux::Spectrum
computeIrradiance(flux::Spectrum const &emission, float angle, bool normalize) {
    // theta is half of the angle, and this is the sine of theta / 2.
    auto const sinHalfTheta = std::sin(angle * (std::numbers::pi_v<float> / 720.0F));
    auto const sin2HalfTheta = sinHalfTheta * sinHalfTheta;
    if (normalize)
        return emission / (1.0F - sin2HalfTheta);
    if (angle == 0.0F)
        return emission;
    return emission * (4.0F * std::numbers::pi_v<float> * sin2HalfTheta);
}
} // namespace

HdFLuxDistantLight::HdFLuxDistantLight(SdfPath const &id) : HdLight(id) {}

HdFLuxDistantLight::~HdFLuxDistantLight() = default;

void HdFLuxDistantLight::Sync(
    HdSceneDelegate *sceneDelegate, HdRenderParam *renderParam, HdDirtyBits *dirtyBits
) {
    auto &param = *static_cast<HdFLuxRenderParam *>(renderParam);

    try {
        syncLight(*param.GetContext(), *sceneDelegate);
    } catch (std::exception const &error) { TF_WARN("%s: %s", GetId().GetText(), error.what()); }

    *dirtyBits &= ~AllDirty;
}

HdDirtyBits HdFLuxDistantLight::GetInitialDirtyBitsMask() const { return AllDirty; }

void HdFLuxDistantLight::Finalize(HdRenderParam *renderParam) {
    removeLight(*static_cast<HdFLuxRenderParam *>(renderParam)->GetContext());
}

void HdFLuxDistantLight::syncLight(flux::Context &context, HdSceneDelegate &sceneDelegate) {
    auto const &id = GetId();
    if (!sceneDelegate.GetVisible(id)) {
        removeLight(context);
        return;
    }
    if (!light_)
        light_ = context.create<flux::DistantLight>(kira::Properties{});

    auto const direction = sceneDelegate.GetTransform(id).TransformDir(GfVec3d{0.0, 0.0, -1.0});
    light_->setDirection(
        {static_cast<float>(direction[0]), static_cast<float>(direction[1]),
         static_cast<float>(direction[2])}
    );

    light_->setAngle(
        sceneDelegate.GetLightParamValue(id, HdLightTokens->angle).GetWithDefault(0.53F)
    );
    auto const normalize =
        sceneDelegate.GetLightParamValue(id, HdLightTokens->normalize).GetWithDefault(false);
    light_->setIrradiance(computeIrradiance(
        HdFLuxComputeLightEmission(sceneDelegate, id), light_->getAngle(), normalize
    ));
}

void HdFLuxDistantLight::removeLight(flux::Context &context) {
    if (!light_)
        return;

    context.remove(light_->getContextId());
    light_.reset();
}
