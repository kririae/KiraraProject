#include "flux/Hydra/Mesh.h"

#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/base/tf/staticTokens.h>
#include <pxr/base/vt/array.h>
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
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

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

PXR_NAMESPACE_USING_DIRECTIVE

namespace {
// clang-format off
TF_DEFINE_PRIVATE_TOKENS(
    Tokens,
    (st)
);
// clang-format on

template <typename Element, typename Array>
[[nodiscard]] flux::Shared<flux::HostBuffer<Element>> toHostBuffer(Array const &vectors) {
    static_assert(sizeof(Element) == sizeof(typename Array::value_type));

    if (vectors.empty())
        return nullptr;

    auto buffer = std::make_shared<flux::HostBuffer<Element>>();
    buffer->resize(vectors.size(), vectors.size() + 1);
    std::memcpy(buffer->data(), vectors.cdata(), vectors.size() * sizeof(Element));
    return buffer;
}

[[nodiscard]] flux::Shared<flux::HostBuffer<flux::Vec3u>>
toHostBuffer(VtVec3iArray const &indices) {
    if (indices.empty())
        return nullptr;

    auto buffer = std::make_shared<flux::HostBuffer<flux::Vec3u>>();
    buffer->resize(indices.size());
    std::ranges::transform(indices, buffer->data(), [](GfVec3i const &triangle) {
        return flux::Vec3u{
            static_cast<std::uint32_t>(triangle[0]), static_cast<std::uint32_t>(triangle[1]),
            static_cast<std::uint32_t>(triangle[2])
        };
    });
    return buffer;
}

struct Triangulation {
    flux::Shared<flux::HostBuffer<flux::Vec3u>> triangles;
    VtIntArray primitiveParams;
};

[[nodiscard]] Triangulation triangulate(HdMeshTopology const &topology, SdfPath const &id) {
    auto const &counts = topology.GetFaceVertexCounts();
    if (std::reduce(counts.begin(), counts.end(), std::size_t{}) !=
        topology.GetFaceVertexIndices().size())
        throw std::invalid_argument("The face vertex counts do not match the face vertex indices");

    VtVec3iArray indices;
    Triangulation triangulation;
    HdMeshUtil{&topology, id}.ComputeTriangleIndices(&indices, &triangulation.primitiveParams);
    triangulation.triangles = toHostBuffer(indices);
    return triangulation;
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

template <typename Element> struct IndexedPrimvar {
    flux::Shared<flux::HostBuffer<Element>> values;
    flux::Shared<flux::HostBuffer<flux::Vec3u>> indices;
};

template <typename Element, typename Array>
[[nodiscard]] IndexedPrimvar<Element> toIndexedPrimvar(
    TfToken const &name, flux::TriangleMesh::Data const &data, VtValue const &value,
    HdInterpolation interpolation, HdMeshTopology const &topology,
    VtIntArray const &primitiveParams, SdfPath const &id
) {
    if (!value.IsHolding<Array>())
        throw std::invalid_argument(
            "The primvar " + name.GetString() + " does not hold " + VtValue{Array{}}.GetTypeName()
        );
    auto const &values = value.UncheckedGet<Array>();

    std::size_t count{};
    VtVec3iArray indices;
    switch (interpolation) {
    case HdInterpolationConstant:
        count = 1;
        indices = VtVec3iArray(data.triangles->size(), GfVec3i{0});
        break;
    case HdInterpolationUniform:
        count = static_cast<std::size_t>(topology.GetNumFaces());
        indices.resize(primitiveParams.size());
        std::ranges::transform(primitiveParams, indices.begin(), [](int param) {
            return GfVec3i{HdMeshUtil::DecodeFaceIndexFromCoarseFaceParam(param)};
        });
        break;
    case HdInterpolationFaceVarying: {
        auto const &faceVertexIndices = topology.GetFaceVertexIndices();
        count = faceVertexIndices.size();

        VtIntArray sequence(faceVertexIndices.size());
        std::iota(sequence.begin(), sequence.end(), 0);
        HdMeshTopology const sequential{
            topology.GetScheme(),           topology.GetOrientation(),
            topology.GetFaceVertexCounts(), sequence,
            topology.GetHoleIndices(),
        };
        VtIntArray unusedParams;
        HdMeshUtil{&sequential, id}.ComputeTriangleIndices(&indices, &unusedParams);
        break;
    }
    case HdInterpolationVertex:
    case HdInterpolationVarying:
    default: count = data.vertices->size(); break;
    }

    if (values.size() != count)
        throw std::invalid_argument(
            "The primvar " + name.GetString() + " has " + std::to_string(values.size()) +
            " values, but its interpolation needs " + std::to_string(count)
        );

    return {toHostBuffer<Element>(values), toHostBuffer(indices)};
}

[[nodiscard]] flux::TriangleMesh::Data makeMeshData(
    HdSceneDelegate &sceneDelegate, SdfPath const &id, HdMeshTopology const &topology,
    flux::Shared<flux::HostBuffer<flux::Vec3f>> const &points,
    flux::Shared<flux::HostBuffer<flux::Vec3u>> const &triangles, VtIntArray const &primitiveParams
) {
    flux::TriangleMesh::Data data;
    data.vertices = points;
    data.triangles = triangles;

    auto const normalsInterpolation = findInterpolation(sceneDelegate, id, HdTokens->normals);
    if (normalsInterpolation) {
        auto indexed = toIndexedPrimvar<flux::Vec3f, VtVec3fArray>(
            HdTokens->normals, data, sceneDelegate.Get(id, HdTokens->normals),
            *normalsInterpolation, topology, primitiveParams, id
        );
        data.normals = std::move(indexed.values);
        data.normalIndices = std::move(indexed.indices);
    }

    if (auto const stInterpolation = findInterpolation(sceneDelegate, id, Tokens->st)) {
        auto indexed = toIndexedPrimvar<flux::Vec2f, VtVec2fArray>(
            Tokens->st, data, sceneDelegate.Get(id, Tokens->st), *stInterpolation, topology,
            primitiveParams, id
        );
        data.texCoords = std::move(indexed.values);
        data.texCoordIndices = std::move(indexed.indices);
    }

    flux::TriangleMesh::checkIndices(data);

    auto const scheme = topology.GetScheme();
    if (!normalsInterpolation && scheme != PxOsdOpenSubdivTokens->none &&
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

    try {
        auto const context = param.GetContext();

        auto const pointsDirty = HdChangeTracker::IsPrimvarDirty(*dirtyBits, id, HdTokens->points);
        auto const topologyDirty = HdChangeTracker::IsTopologyDirty(*dirtyBits, id);
        auto const normalsDirty =
            HdChangeTracker::IsPrimvarDirty(*dirtyBits, id, HdTokens->normals);
        auto const stDirty = HdChangeTracker::IsPrimvarDirty(*dirtyBits, id, Tokens->st);

        if (pointsDirty)
            points_ = toHostBuffer<flux::Vec3f>(
                sceneDelegate->Get(id, HdTokens->points).GetWithDefault<VtVec3fArray>()
            );
        if (topologyDirty) {
            auto topology = GetMeshTopology(sceneDelegate);
            auto triangulation = triangulate(topology, id);
            topology_ = std::move(topology);
            triangles_ = std::move(triangulation.triangles);
            trianglePrimitiveParams_ = std::move(triangulation.primitiveParams);
        }

        if (!points_ || !triangles_) {
            geometry_.reset();
        } else if (pointsDirty || topologyDirty || normalsDirty || stDirty || !geometry_) {
            auto data = makeMeshData(
                *sceneDelegate, id, topology_, points_, triangles_, trianglePrimitiveParams_
            );
            geometry_ = context->create<flux::TriangleMesh>(std::move(data));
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
    } catch (std::exception const &error) { TF_WARN("%s: %s", id.GetText(), error.what()); }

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
