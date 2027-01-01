#include "flux/Hydra/Mesh.h"

#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/base/tf/staticTokens.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/types.h>
#include <pxr/base/vt/value.h>
#include <pxr/imaging/hd/changeTracker.h>
#include <pxr/imaging/hd/meshTopology.h>
#include <pxr/imaging/hd/meshUtil.h>
#include <pxr/imaging/hd/renderIndex.h>
#include <pxr/imaging/hd/sceneDelegate.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/pxOsd/tokens.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

#include "flux/Core/HostBuffer.h"
#include "flux/Core/Math.h"
#include "flux/Hydra/Instancer.h"
#include "flux/Hydra/Material.h"
#include "flux/Hydra/RayVisibility.h"
#include "flux/Hydra/RenderParam.h"
#include "flux/Hydra/Transform.h"
#include "flux/Scene/Context.h"
#include "flux/Scene/Primitive.h"
#include "flux/Scene/TriangleMesh.h"
#include "flux/Shading/BSDF.h"
#include "flux/Shading/EDF.h"
#include "kira/Anyhow.h"

PXR_NAMESPACE_USING_DIRECTIVE

namespace {
// clang-format off
TF_DEFINE_PRIVATE_TOKENS(
    Tokens,
    (st)
);
// clang-format on

constexpr HdDirtyBits geometryDirtyBits{
    HdChangeTracker::DirtyPoints | HdChangeTracker::DirtyNormals | HdChangeTracker::DirtyPrimvar |
    HdChangeTracker::DirtyTopology
};

using IndexBuffer = flux::Shared<flux::HostBuffer<flux::Vec3u>>;

/// The buffer has spare capacity. It is null if \p values is empty.
template <typename Element, typename Array>
[[nodiscard]] flux::Shared<flux::HostBuffer<Element>> toHostBuffer(Array const &values) {
    static_assert(sizeof(Element) == sizeof(typename Array::value_type));

    if (values.empty())
        return nullptr;

    auto buffer = std::make_shared<flux::HostBuffer<Element>>();
    buffer->resize(values.size(), values.size() + 1);
    std::memcpy(buffer->data(), values.cdata(), values.size() * sizeof(Element));
    return buffer;
}

template <typename Function>
[[nodiscard]] IndexBuffer makeIndexBuffer(std::size_t triangleCount, Function const &makeIndices) {
    auto buffer = std::make_shared<flux::HostBuffer<flux::Vec3u>>();
    buffer->resize(triangleCount);

    auto *const indices = buffer->data();
    for (std::size_t triangle = 0; triangle < triangleCount; ++triangle)
        indices[triangle] = makeIndices(triangle);
    return buffer;
}

[[nodiscard]] std::optional<HdInterpolation>
findInterpolation(HdSceneDelegate &sceneDelegate, SdfPath const &id, TfToken const &name) {
    static constexpr std::array interpolations{
        HdInterpolationConstant, HdInterpolationUniform,     HdInterpolationVarying,
        HdInterpolationVertex,   HdInterpolationFaceVarying,
    };

    auto const found = std::ranges::find_if(interpolations, [&](HdInterpolation interpolation) {
        auto const descriptors = sceneDelegate.GetPrimvarDescriptors(id, interpolation);
        return std::ranges::any_of(descriptors, [&](HdPrimvarDescriptor const &descriptor) {
            return descriptor.name == name;
        });
    });
    if (found == interpolations.end())
        return std::nullopt;
    return *found;
}

/// \brief Returns the triangles of mesh \p id, or nothing if it has none.
///
/// \throw kira::Anyhow If the topology is invalid, or refers to a point that does not exist.
[[nodiscard]] std::optional<flux::TriangleMesh::Data>
triangulateMesh(HdSceneDelegate &sceneDelegate, SdfPath const &id) {
    auto const topology = sceneDelegate.GetMeshTopology(id);
    auto const &faceVertexCounts = topology.GetFaceVertexCounts();
    auto const &faceVertexIndices = topology.GetFaceVertexIndices();
    if (std::ranges::any_of(faceVertexCounts, [](int count) { return count < 0; }) ||
        std::reduce(faceVertexCounts.begin(), faceVertexCounts.end(), std::size_t{}) !=
            faceVertexIndices.size())
        throw kira::Anyhow("The face vertex counts do not match the face vertex indices");

    // The corners of each triangle, as positions in faceVertexIndices.
    IndexBuffer corners;
    VtIntArray primitiveParams;
    {
        VtIntArray positions(faceVertexIndices.size());
        std::iota(positions.begin(), positions.end(), 0);
        HdMeshTopology const sequential{
            topology.GetScheme(),      topology.GetOrientation(), faceVertexCounts, positions,
            topology.GetHoleIndices(),
        };
        VtVec3iArray triangles;
        HdMeshUtil{&sequential, id}.ComputeTriangleIndices(&triangles, &primitiveParams);
        corners = toHostBuffer<flux::Vec3u>(triangles);
    }

    auto const points = sceneDelegate.Get(id, HdTokens->points).GetWithDefault<VtVec3fArray>();
    if (points.empty() || !corners)
        return std::nullopt;

    flux::TriangleMesh::Data data;
    data.vertices = toHostBuffer<flux::Vec3f>(points);
    data.triangles = makeIndexBuffer(corners->size(), [&](std::size_t triangle) {
        auto const &corner = corners->data()[triangle];
        return flux::Vec3u{
            static_cast<std::uint32_t>(faceVertexIndices[corner[0U]]),
            static_cast<std::uint32_t>(faceVertexIndices[corner[1U]]),
            static_cast<std::uint32_t>(faceVertexIndices[corner[2U]]),
        };
    });

    // A primvar that does not fit the mesh counts as absent, and both outputs stay empty.
    auto const readPrimvar =
        [&]<typename Array>(TfToken const &name, Array &values, IndexBuffer &indices) {
        auto const interpolation = findInterpolation(sceneDelegate, id, name);
        if (!interpolation)
            return;

        std::size_t count{};
        switch (*interpolation) {
        case HdInterpolationConstant:
            count = 1;
            indices = makeIndexBuffer(corners->size(), [](std::size_t) { return flux::Vec3u{0U}; });
            break;
        case HdInterpolationUniform:
            count = faceVertexCounts.size();
            indices = makeIndexBuffer(corners->size(), [&](std::size_t triangle) {
                return flux::Vec3u{
                    static_cast<std::uint32_t>(HdMeshUtil::DecodeFaceIndexFromCoarseFaceParam(
                        primitiveParams.AsConst()[triangle]
                    ))
                };
            });
            break;
        case HdInterpolationFaceVarying:
            count = faceVertexIndices.size();
            indices = corners;
            break;
        default: count = points.size(); break;
        }

        auto const value = sceneDelegate.Get(id, name);
        if (!value.IsHolding<Array>() || value.GetArraySize() != count) {
            TF_WARN(
                "%s: the primvar %s must hold %zu values in %s, not %zu in %s", id.GetText(),
                name.GetText(), count, VtValue{Array{}}.GetTypeName().c_str(), value.GetArraySize(),
                value.GetTypeName().c_str()
            );
            indices = nullptr;
            return;
        }
        values = value.UncheckedGet<Array>();
    };

    {
        VtVec3fArray normals;
        readPrimvar(HdTokens->normals, normals, data.normalIndices);
        data.normals = toHostBuffer<flux::Vec3f>(normals);
    }
    {
        VtVec2fArray texCoords;
        readPrimvar(Tokens->st, texCoords, data.texCoordIndices);
        data.texCoords = toHostBuffer<flux::Vec2f>(texCoords);
    }

    flux::TriangleMesh::checkIndices(data);

    auto const scheme = topology.GetScheme();
    if (!data.normals && scheme != PxOsdOpenSubdivTokens->none &&
        scheme != PxOsdOpenSubdivTokens->bilinear)
        data.normals =
            flux::TriangleMesh::computeVertexNormals(data.vertices->span(), data.triangles->span());
    return data;
}

[[nodiscard]] HdFLuxMaterial const *
findMaterial(HdSceneDelegate &sceneDelegate, SdfPath const &materialId) {
    return static_cast<HdFLuxMaterial const *>(
        sceneDelegate.GetRenderIndex().GetSprim(HdPrimTypeTokens->material, materialId)
    );
}
} // namespace

HdFLuxMesh::HdFLuxMesh(SdfPath const &id) : HdMesh(id) {}

HdFLuxMesh::~HdFLuxMesh() = default;

HdDirtyBits HdFLuxMesh::GetInitialDirtyBitsMask() const {
    return HdChangeTracker::Clean | HdChangeTracker::InitRepr | HdChangeTracker::DirtyPoints |
           HdChangeTracker::DirtyNormals | HdChangeTracker::DirtyPrimvar |
           HdChangeTracker::DirtyTopology | HdChangeTracker::DirtyTransform |
           HdChangeTracker::DirtyVisibility | HdChangeTracker::DirtyMaterialId |
           HdChangeTracker::DirtyInstancer | HdChangeTracker::DirtyInstanceIndex;
}

void HdFLuxMesh::Sync(
    HdSceneDelegate *sceneDelegate, HdRenderParam *renderParam, HdDirtyBits *dirtyBits,
    TfToken const &
) {
    auto const &id = GetId();
    auto &param = *static_cast<HdFLuxRenderParam *>(renderParam);

    _UpdateInstancer(sceneDelegate, dirtyBits);

    if (HdChangeTracker::IsTransformDirty(*dirtyBits, id))
        transform_ = sceneDelegate->GetTransform(id);
    if (HdChangeTracker::IsVisibilityDirty(*dirtyBits, id))
        _UpdateVisibility(sceneDelegate, dirtyBits);
    if ((*dirtyBits & HdChangeTracker::DirtyPrimvar) != 0)
        rayVisibility_ = HdFLuxGetMeshRayVisibility(*sceneDelegate, id);

    if ((*dirtyBits & HdChangeTracker::DirtyMaterialId) != 0)
        SetMaterialId(sceneDelegate->GetMaterialId(id));

    if (HdChangeTracker::IsInstancerDirty(*dirtyBits, id) ||
        HdChangeTracker::IsInstanceIndexDirty(*dirtyBits, id))
        instanceTransforms_ =
            HdFLuxComputeInstanceTransforms(sceneDelegate->GetRenderIndex(), GetInstancerId(), id);

    auto const context = param.GetContext();
    try {
        if ((*dirtyBits & geometryDirtyBits) != 0) {
            auto data = triangulateMesh(*sceneDelegate, id);
            geometry_ = data ? context->create<flux::TriangleMesh>(std::move(*data))
                             : flux::Ref<flux::TriangleMesh>{};
        }

        auto const count = geometry_ ? instanceTransforms_.size() : 0;
        truncatePrimitives(*context, count);
        primitives_.reserve(count);

        auto const *const material = findMaterial(*sceneDelegate, GetMaterialId());
        auto const synced = material && material->GetBSDF();
        auto const bsdf = synced ? material->GetBSDF() : param.GetFallbackBSDF();
        auto const edf = synced ? material->GetEDF() : nullptr;
        auto const instanced = !GetInstancerId().IsEmpty();
        for (std::size_t i = 0; i < count; ++i) {
            if (i == primitives_.size())
                primitives_.push_back(context->create<flux::Primitive>(geometry_));

            auto &primitive = *primitives_[i];
            primitive.setGeometry(geometry_);
            primitive.setTransform(HdFLuxToTransform(transform_ * instanceTransforms_[i]));
            primitive.setRayVisibility(IsVisible() ? rayVisibility_ : flux::RayVisibility::None);
            primitive.setBSDF(bsdf);
            primitive.setEDF(edf);
            primitive.setObjectId(GetPrimId());
            primitive.setInstanceId(instanced ? static_cast<std::int32_t>(i) : -1);
        }
    } catch (std::exception const &error) {
        TF_WARN("%s: %s", id.GetText(), error.what());
        geometry_.reset();
        truncatePrimitives(*context, 0);
    }

    *dirtyBits &= ~HdChangeTracker::AllSceneDirtyBits;
}

void HdFLuxMesh::Finalize(HdRenderParam *renderParam) {
    truncatePrimitives(*static_cast<HdFLuxRenderParam *>(renderParam)->GetContext(), 0);
}

void HdFLuxMesh::truncatePrimitives(flux::Context &context, std::size_t count) {
    while (primitives_.size() > count) {
        context.remove(primitives_.back()->getContextId());
        primitives_.pop_back();
    }
}

void HdFLuxMesh::_InitRepr(TfToken const &reprToken, HdDirtyBits *) {
    auto const found = std::ranges::find_if(_reprs, _ReprComparator(reprToken));
    if (found == _reprs.end())
        _reprs.emplace_back(reprToken, HdReprSharedPtr());
}

HdDirtyBits HdFLuxMesh::_PropagateDirtyBits(HdDirtyBits bits) const { return bits; }
