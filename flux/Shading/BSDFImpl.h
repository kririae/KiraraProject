#pragma once

#include "flux/Shading/BSDF.h"
#include "flux/Shading/DiffuseBSDFImpl.h"
#include "flux/Shading/PrincipledBSDFImpl.h"

namespace flux {
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4702)
#endif

template <typename Function>
KIRA_HOST_DEVICE inline auto
BSDF::Dispatcher::dispatch(BSDF::Impl const &bsdf, Function const &function) const noexcept {
    auto selectedType = bsdf.type;
    if (types == bsdfTypeBit(BSDFType::Diffuse))
        selectedType = BSDFType::Diffuse;
    else if (types == bsdfTypeBit(BSDFType::Principled))
        selectedType = BSDFType::Principled;
    else if (types == bsdfTypeBit(BSDFType::Shader))
        selectedType = BSDFType::Shader;

    if (selectedType == BSDFType::Diffuse)
        return function(bsdf.storage.diffuse);
    else if (selectedType == BSDFType::Principled)
        return function(bsdf.storage.principled);
    else if (selectedType == BSDFType::Shader)
        return function(bsdf.storage.shader);
    KIRA_UNREACHABLE();
}

#ifdef _MSC_VER
#pragma warning(pop)
#endif

template <typename Evaluator>
KIRA_HOST_DEVICE inline BSDFResult BSDF::Dispatcher::execute(
    BSDF::Impl const &bsdf, ShadingContext const &ctx, Vec3f const &wo, Vec3f const &wi, bool eval,
    float u1, Vec2f const &u2
) const noexcept {
    return dispatch(bsdf, [&](auto const &model) {
        return model.template execute<Evaluator>(ctx, wo, wi, eval, u1, u2);
    });
}

template <typename Evaluator>
KIRA_HOST_DEVICE inline BSDFGuideSample BSDF::Dispatcher::sampleGuide(
    BSDF::Impl const &bsdf, ShadingContext const &ctx, Vec3f const &wo, float u1, Vec2f const &u2
) const noexcept {
    return dispatch(bsdf, [&](auto const &model) {
        return model.template sampleGuide<Evaluator>(ctx, wo, u1, u2);
    });
}
} // namespace flux
