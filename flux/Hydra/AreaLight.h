#pragma once

#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/types.h>
#include <pxr/imaging/hd/light.h>

#include <cstddef>
#include <variant>
#include <vector>

#include "flux/Core/Object.h"

namespace flux {
class ConstantEDF;
class Context;
class Primitive;
class TriangleMesh;
} // namespace flux

/// \brief A Hydra area light with one emissive primitive per instance.
///
/// Instances share the shape mesh. With \c normalize, each instance divides its radiance by
/// its own world area when that area is positive.
class HdFLuxAreaLight final : public pxr::HdLight {
public:
    /// \pre \p type is \c rectLight, \c diskLight, \c sphereLight, or \c cylinderLight.
    HdFLuxAreaLight(pxr::SdfPath const &id, pxr::TfToken const &type);
    ~HdFLuxAreaLight() override;

    void Sync(
        pxr::HdSceneDelegate *sceneDelegate, pxr::HdRenderParam *renderParam,
        pxr::HdDirtyBits *dirtyBits
    ) override;

    pxr::HdDirtyBits GetInitialDirtyBitsMask() const override;

    void Finalize(pxr::HdRenderParam *renderParam) override;

private:
    struct Instance {
        flux::Ref<flux::ConstantEDF> edf;
        flux::Ref<flux::Primitive> primitive;
    };

    struct RectSpec {
        float width{};
        float height{};
        friend bool operator==(RectSpec const &, RectSpec const &) = default;
    };

    struct DiskSpec {
        float radius{};
        friend bool operator==(DiskSpec const &, DiskSpec const &) = default;
    };

    struct SphereSpec {
        float radius{};
        friend bool operator==(SphereSpec const &, SphereSpec const &) = default;
    };

    struct CylinderSpec {
        float radius{};
        float length{};
        friend bool operator==(CylinderSpec const &, CylinderSpec const &) = default;
    };

    using ShapeSpec = std::variant<RectSpec, DiskSpec, SphereSpec, CylinderSpec>;

    [[nodiscard]] ShapeSpec getShapeSpec(pxr::HdSceneDelegate &sceneDelegate) const;
    [[nodiscard]] static flux::Ref<flux::TriangleMesh>
    createShapeMesh(flux::Context &context, ShapeSpec const &shapeSpec);

    void truncateInstances(flux::Context &context, std::size_t count);

    /// Null until a sync builds the shape.
    flux::Ref<flux::TriangleMesh const> geometry_;

    /// The shape of \c geometry_. Its type is the type of the light.
    ShapeSpec shapeSpec_;

    pxr::VtMatrix4dArray instanceTransforms_;

    std::vector<Instance> instances_;
};
