#pragma once

#include <pxr/base/vt/types.h>
#include <pxr/imaging/hd/instancer.h>
#include <pxr/imaging/hd/renderIndex.h>

/// \brief A Hydra instancer that gives each of its prototypes the transforms of its instances.
///
/// Each member array holds its builtin instance primvar as of the last sync, or is empty when
/// that primvar is absent or of a type that hdFLux does not read. The instancer owns no FLux
/// object.
class HdFLuxInstancer final : public pxr::HdInstancer {
public:
    HdFLuxInstancer(pxr::HdSceneDelegate *sceneDelegate, pxr::SdfPath const &id);

    void Sync(
        pxr::HdSceneDelegate *sceneDelegate, pxr::HdRenderParam *renderParam,
        pxr::HdDirtyBits *dirtyBits
    ) override;

    /// \brief Returns the transform of each instance of \p prototypeId, with the instances of the
    /// parent instancers.
    ///
    /// The prototype's own transform applies before each one. A hidden instancer anywhere
    /// in the chain yields no instances.
    [[nodiscard]] pxr::VtMatrix4dArray
    ComputeInstanceTransforms(pxr::SdfPath const &prototypeId) const;

private:
    bool visible_{true};

    pxr::VtVec3dArray translations_;
    pxr::VtQuatdArray rotations_;
    pxr::VtVec3dArray scales_;
    pxr::VtMatrix4dArray transforms_;
};

/// \brief Returns the transforms that the instancer \p instancerId gives the prim \p prototypeId,
/// or one identity when \p instancerId is empty.
///
/// It syncs the instancer and its parents first.
[[nodiscard]] pxr::VtMatrix4dArray HdFLuxComputeInstanceTransforms(
    pxr::HdRenderIndex &renderIndex, pxr::SdfPath const &instancerId,
    pxr::SdfPath const &prototypeId
);
