#pragma once

#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/vt/types.h>
#include <pxr/imaging/hd/mesh.h>

#include <cstddef>
#include <vector>

#include "flux/Core/Object.h"
#include "flux/Core/Ray.h"

namespace flux {
class Context;
class Primitive;
class TriangleMesh;
} // namespace flux

/// \brief A Hydra mesh that renders as triangles, once per instance.
class HdFLuxMesh final : public pxr::HdMesh {
public:
    explicit HdFLuxMesh(pxr::SdfPath const &id);
    ~HdFLuxMesh() override;

    pxr::HdDirtyBits GetInitialDirtyBitsMask() const override;

    void Sync(
        pxr::HdSceneDelegate *sceneDelegate, pxr::HdRenderParam *renderParam,
        pxr::HdDirtyBits *dirtyBits, pxr::TfToken const &reprToken
    ) override;

    void Finalize(pxr::HdRenderParam *renderParam) override;

protected:
    void _InitRepr(pxr::TfToken const &reprToken, pxr::HdDirtyBits *dirtyBits) override;

    pxr::HdDirtyBits _PropagateDirtyBits(pxr::HdDirtyBits bits) const override;

private:
    void truncatePrimitives(flux::Context &context, std::size_t count);

    /// Null if the mesh has no triangles, or its topology or points are invalid.
    flux::Ref<flux::TriangleMesh const> geometry_;

    pxr::GfMatrix4d transform_{1.0};

    flux::RayVisibility rayVisibility_{flux::RayVisibility::All};

    pxr::VtMatrix4dArray instanceTransforms_;

    std::vector<flux::Ref<flux::Primitive>> primitives_;
};
