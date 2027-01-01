#include "flux/Scene/SceneTableData.h"

#include <array>
#include <cstddef>

#include "flux/Scene/Context.h"
#include "flux/Scene/Geometry.h"
#include "flux/Shading/BSDF.h"
#include "flux/Shading/EDF.h"

namespace flux {
void SceneTableData::build(Context const &context) {
    clear();

    auto const contextPrims = context.getObjects<Primitive>();
    auto const contextBSDFs = context.getObjects<BSDF>();
    auto const contextEDFs = context.getObjects<EDF>();

    // Fill each table with empty entries, then place each object's entry at its index.
    primitives.assign(context.getIndexLimit<Primitive>(), Primitive::Impl{});
    primTransforms.assign(primitives.size(), std::array<float, 12>{});
    primRayVisibility.assign(primitives.size(), RayVisibility::None);
    geomSamplingMask.assign(context.getIndexLimit<Geometry>(), false);

    for (auto const &primitive : contextPrims) {
        auto const index = context.getIndex<Primitive>(primitive->getContextId());
        primitives[index] = primitive->getImpl();
        primTransforms[index] = primitive->getTransform();
        primRayVisibility[index] = primitive->getRayVisibility();

        // NOTE(zike): actually this should be computed inside syncGeometry(), but to avoid
        // traversing the primitives again, we just compute it here.
        if (primitive->isDirectLightCandidate())
            geomSamplingMask[primitives[index].geometryIndex] = true;
    }

    bsdfs.assign(context.getIndexLimit<BSDF>(), BSDF::Impl{});
    for (auto const &bsdf : contextBSDFs)
        bsdfs[context.getIndex<BSDF>(bsdf->getContextId())] = bsdf->getImpl();

    edfs.assign(context.getIndexLimit<EDF>(), EDF::Impl{});
    for (auto const &edf : contextEDFs)
        edfs[context.getIndex<EDF>(edf->getContextId())] = edf->getImpl();
}

void SceneTableData::clear() noexcept {
    primitives.clear();
    primTransforms.clear();
    primRayVisibility.clear();
    geomSamplingMask.clear();
    bsdfs.clear();
    edfs.clear();
}
} // namespace flux
