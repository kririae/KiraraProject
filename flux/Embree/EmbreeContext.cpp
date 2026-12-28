#include "flux/Embree/EmbreeContext.h"

#include <Eigen/Core>
#include <Eigen/LU>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <utility>

#include "flux/Core/Logging.h"
#include "flux/Core/MathUtils.h"
#include "flux/Embree/EmbreeUtils.h"
#include "flux/Scene/Context.h"
#include "flux/Scene/GeometryImpl.h"
#include "flux/Scene/LightSamplingImpl.h"
#include "flux/Scene/LightTableData.h"
#include "flux/Scene/TriangleMeshImpl.h"
#include "flux/Shading/EDF.h"
#include "kira/Anyhow.h"
#include "kira/Assertions.h"
#include "kira/SmallVector.h"

namespace flux {
namespace {
/// \brief Returns whether a visible primitive of \p context has a \c ShaderBSDF.
[[nodiscard]] bool hasVisibleShaderBSDF(Context const &context) {
    return std::ranges::any_of(context.getObjects<Primitive>(), [](auto const &primitive) {
        auto const bsdf = primitive->getBSDF();
        return primitive->isVisible() && bsdf && bsdf->getType() == BSDFType::Shader;
    });
}

/// \brief Returns whether a visible primitive of \p context has a \c ShaderEDF.
[[nodiscard]] bool hasVisibleShaderEDF(Context const &context) {
    return std::ranges::any_of(context.getObjects<Primitive>(), [](auto const &primitive) {
        auto const edf = primitive->getEDF();
        return primitive->isVisible() && edf && edf->getType() == EDFType::Shader;
    });
}

static_assert(sizeof(Vec3f) == 3 * sizeof(float));
static_assert(sizeof(Vec3u) == 3 * sizeof(std::uint32_t));

[[nodiscard]] RTCRay makeRay(Ray const &ray, RayVisibility visibility) noexcept {
    RTCRay result{};
    result.org_x = ray.origin.x();
    result.org_y = ray.origin.y();
    result.org_z = ray.origin.z();
    result.tnear = ray.minDistance;
    result.dir_x = ray.direction.x();
    result.dir_y = ray.direction.y();
    result.dir_z = ray.direction.z();
    result.time = 0.0F;
    result.tfar = ray.maxDistance;
    result.mask = static_cast<unsigned int>(visibility);
    return result;
}

class EmbreeGeometryHandle final : private Noncopyable {
public:
    explicit EmbreeGeometryHandle(RTCGeometry geometry) noexcept : geometry_(geometry) {}
    ~EmbreeGeometryHandle() {
        if (geometry_)
            rtcReleaseGeometry(geometry_);
    }

    [[nodiscard]] RTCGeometry get() const noexcept { return geometry_; }

private:
    RTCGeometry geometry_;
};

/// \brief Returns the inverse-transpose of the linear part of \p transform.
///
/// \throw kira::Anyhow If \p transform is singular.
[[nodiscard]] std::array<float, 9> makeNormalTransform(std::array<float, 12> const &transform) {
    using AffineTransform = Eigen::Matrix<float, 3, 4, Eigen::RowMajor>;
    using NormalMatrix = Eigen::Matrix<float, 3, 3, Eigen::RowMajor>;

    Eigen::Map<AffineTransform const> objectToWorld(transform.data());
    Eigen::Matrix3f const linear = objectToWorld.leftCols<3>();
    if (linear.determinant() == 0.0F)
        throw kira::Anyhow("EmbreeContext: transform is singular");

    std::array<float, 9> result{};
    Eigen::Map<NormalMatrix> normalTransform(result.data());
    normalTransform = linear.inverse().transpose();
    return result;
}
} // namespace

EmbreeContext::EmbreeContext(EmptyState, Context &context) noexcept : context_(context) {}

EmbreeContext::EmbreeContext(Context &context) : EmbreeContext(EmptyState{}, context) {
    device_ = rtcNewDevice(nullptr);
    embreeCheck(device_);
    if (!device_)
        throw kira::Anyhow("EmbreeContext: failed to create an Embree device");
}

EmbreeContext::~EmbreeContext() {
    reset();
    if (device_)
        rtcReleaseDevice(device_);
}

void EmbreeContext::reset() noexcept {
    if (scene_)
        rtcReleaseScene(scene_);
    scene_ = nullptr;
    for (auto const &geometry : geometries_)
        if (geometry.scene)
            rtcReleaseScene(geometry.scene);
    geometries_.clear();
    geometryImpls_.clear();
    table_.clear();
    normalTransforms_.clear();
    imageTexturePool_.clear();
    lightSampler_.clear();
}

void EmbreeContext::sync() {
    if (hasVisibleShaderBSDF(context_))
        throw kira::Anyhow("EmbreeContext: shader BSDFs do not run here yet");
    if (hasVisibleShaderEDF(context_))
        throw kira::Anyhow("EmbreeContext: shader EDFs do not run here yet");
    rebuild();
}

void EmbreeContext::rebuild() try {
    reset();

    table_.build(context_);
    imageTexturePool_.build(context_);

    // Size both arrays once, so no later step moves an entry. Every live mesh
    // gets an entry, whether or not a visible primitive references it. Holes keep
    // their default entry and Impl.
    geometries_.resize(context_.getIndexLimit<Geometry>());
    geometryImpls_.resize(context_.getIndexLimit<Geometry>());
    auto const idsToPair = getOneSidedLightGeometryIds(context_);
    for (auto const &mesh : context_.getObjects<TriangleMesh>()) {
        auto const index = context_.getIndex<Geometry>(mesh->getContextId());

        // Hold the arrays that the child scene and the Impl read. Pairing reorders the
        // triangles, so it comes before anything that depends on an element index.
        auto paired = idsToPair.contains(mesh->getContextId())
                          ? TriangleMesh::pairOppositeTriangles(mesh->getData())
                          : TriangleMesh::PairedData{.data = mesh->getData()};
        auto &entry = geometries_[index];
        entry.data = std::move(paired.data);

        // Build the triangle selection distribution.
        auto impl = TriangleMesh::makeImpl(entry.data, mesh->getSurfaceArea());
        auto distribution = TriangleMesh::computeSamplingDistribution(impl);
        entry.areaBins = std::move(distribution.areaBins);
        entry.areaPDF = std::move(distribution.areaPDF);

        // Publish the Impl with the distribution.
        impl.numPairedTriangles = paired.numPairedTriangles;
        impl.triangleAreaBins = entry.areaBins.data();
        impl.triangleAreaPDF = entry.areaPDF.data();
        impl.surfaceArea =
            distribution.areaCDF.empty() ? impl.surfaceArea : distribution.areaCDF.back();
        geometryImpls_[index] = impl;
    }

    // Skip holes, whose transforms are unused.
    normalTransforms_.resize(table_.primitives.size());
    for (std::size_t index = 0; index < table_.primitives.size(); ++index)
        if (!table_.primitives[index].isHole())
            normalTransforms_[index] = makeNormalTransform(table_.transforms[index]);

    for (std::size_t index = 0; index < geometries_.size(); ++index) {
        auto &entry = geometries_[index];
        if (!entry.data.vertices)
            continue;

        RTCScene childScene = rtcNewScene(device_);
        embreeCheck(device_);
        entry.scene = childScene;
        rtcSetSceneBuildQuality(childScene, RTC_BUILD_QUALITY_HIGH);
        embreeCheck(device_);

        EmbreeGeometryHandle geometry(rtcNewGeometry(device_, RTC_GEOMETRY_TYPE_TRIANGLE));
        embreeCheck(device_);
        auto const &vertices = *entry.data.vertices;
        auto const &triangles = *entry.data.triangles;

        // Embree reads 16 bytes from the last RTC_FORMAT_FLOAT3 vertex, and pads a buffer from
        // rtcSetNewGeometryBuffer, as its documentation says.
        if (vertices.capacity() > vertices.size()) {
            rtcSetSharedGeometryBuffer(
                geometry.get(), RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3, vertices.data(), 0,
                sizeof(Vec3f), vertices.size()
            );
            embreeCheck(device_);
        } else {
            auto *padded = rtcSetNewGeometryBuffer(
                geometry.get(), RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3, sizeof(Vec3f),
                vertices.size()
            );
            embreeCheck(device_);
            std::memcpy(padded, vertices.data(), vertices.size() * sizeof(Vec3f));
        }
        rtcSetSharedGeometryBuffer(
            geometry.get(), RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, triangles.data(), 0,
            sizeof(Vec3u), triangles.size()
        );
        embreeCheck(device_);
        rtcSetGeometryMask(geometry.get(), static_cast<unsigned int>(RayVisibility::All));
        embreeCheck(device_);
        rtcCommitGeometry(geometry.get());
        embreeCheck(device_);
        rtcAttachGeometryByID(childScene, geometry.get(), 0);
        embreeCheck(device_);
        rtcCommitScene(childScene);
        embreeCheck(device_);
    }

    // Instance each mesh scene into the top-level scene. Explicit geometry IDs
    // make Embree hit IDs identical to primitive indices, and a hole has no ID.
    scene_ = rtcNewScene(device_);
    embreeCheck(device_);
    rtcSetSceneBuildQuality(scene_, RTC_BUILD_QUALITY_HIGH);
    embreeCheck(device_);
    std::size_t numVisible = 0;
    for (std::size_t index = 0; index < table_.primitives.size(); ++index) {
        if (table_.primitives[index].isHole())
            continue;

        ++numVisible;
        EmbreeGeometryHandle instance(rtcNewGeometry(device_, RTC_GEOMETRY_TYPE_INSTANCE));
        embreeCheck(device_);
        rtcSetGeometryInstancedScene(
            instance.get(), geometries_[table_.primitives[index].getGeometryIndex()].scene
        );
        embreeCheck(device_);
        rtcSetGeometryMask(
            instance.get(), static_cast<unsigned int>(table_.primitives[index].visibility)
        );
        embreeCheck(device_);
        rtcSetGeometryTransform(
            instance.get(), 0, RTC_FORMAT_FLOAT3X4_ROW_MAJOR, table_.transforms[index].data()
        );
        embreeCheck(device_);
        rtcCommitGeometry(instance.get());
        embreeCheck(device_);
        rtcAttachGeometryByID(scene_, instance.get(), static_cast<unsigned int>(index));
        embreeCheck(device_);
    }
    rtcCommitScene(scene_);
    embreeCheck(device_);

    auto sceneRadius = 1.0F;
    if (numVisible > 0) {
        RTCBounds bounds{};
        rtcGetSceneBounds(scene_, &bounds);
        embreeCheck(device_);
        sceneRadius =
            Vec3f{
                bounds.upper_x - bounds.lower_x,
                bounds.upper_y - bounds.lower_y,
                bounds.upper_z - bounds.lower_z,
            }
                .norm() *
            0.5F;
    }
    lightSampler_.build(context_, imageTexturePool_.getImpl(), sceneRadius);
    LogDebug(
        "EmbreeContext: built {} geometries and {} visible primitives",
        std::ranges::count_if(
            geometries_, [](auto const &entry) { return entry.scene != nullptr; }
        ),
        numVisible
    );
} catch (...) {
    reset();
    throw;
}

EmbreeContext::Impl EmbreeContext::getImpl() const noexcept {
    return {
        .scene = scene_,
        .table =
            {
                .geometries = geometryImpls_.data(),
                .primitives = table_.primitives.data(),
                .bsdfs = table_.bsdfs.data(),
                .edfs = table_.edfs.data(),
            },
        .transforms = table_.transforms.data(),
        .normalTransforms = normalTransforms_.data(),
        .imageTexturePool = imageTexturePool_.getImpl(),
        .lightSampler = lightSampler_.getImpl(),
    };
}

bool EmbreeContext::Impl::intersect(
    Ray const &ray, Hit &hit, RayVisibility visibility
) const noexcept {
    if (!scene)
        return false;

    RTCRayHit rayHit{};
    rayHit.ray = makeRay(ray, visibility);
    rayHit.hit.geomID = RTC_INVALID_GEOMETRY_ID;
    std::ranges::fill(rayHit.hit.instID, RTC_INVALID_GEOMETRY_ID);

    rtcIntersect1(scene, &rayHit);
    if (rayHit.hit.geomID == RTC_INVALID_GEOMETRY_ID)
        return false;

    hit = {
        .preliminary =
            {
                .distance = rayHit.ray.tfar,
                .coordinates = {rayHit.hit.u, rayHit.hit.v},
                .elementIndex = rayHit.hit.primID,
            },
        .geometricNormal = {rayHit.hit.Ng_x, rayHit.hit.Ng_y, rayHit.hit.Ng_z},
        .primitiveIndex = rayHit.hit.instID[0],
    };
    return true;
}

bool EmbreeContext::Impl::isVisible(Ray const &ray) const noexcept {
    if (!scene)
        return true;

    auto visibilityRay{makeRay(ray, RayVisibility::Secondary)};
    rtcOccluded1(scene, &visibilityRay);
    return visibilityRay.tfar >= 0.0F;
}

SurfaceInteraction
EmbreeContext::Impl::makeSurfaceInteraction(Ray const &ray, Hit const &hit) const noexcept {
    auto const &primitive = table.getPrimitive(hit.primitiveIndex);
    auto const &geometry = table.getGeometry(primitive.getGeometryIndex());
    auto const geometryInteraction = geometry.computeInteraction(hit.preliminary);
    auto const shadingNormal =
        geometry.interpolateShadingNormal(hit.preliminary, hit.geometricNormal);
    auto const &normalTransform = normalTransforms[hit.primitiveIndex];
    // A parameterization gradient maps a position offset to a uv offset, so it is a covector
    // and transforms by the inverse transpose, exactly like a normal.
    auto const uvGradU = transformVec(normalTransform.data(), geometryInteraction.uvGradU);
    auto const uvGradV = transformVec(normalTransform.data(), geometryInteraction.uvGradV);
    auto const geometricNormal =
        transformVec(normalTransform.data(), hit.geometricNormal).normalize();
    return {
        .position = ray.origin + ray.direction * hit.preliminary.distance,
        .geometricNormal = geometricNormal,
        .shadingNormal = faceForward(
            transformVec(normalTransform.data(), shadingNormal).normalize(), geometricNormal
        ),
        .uv = geometryInteraction.uv,
        .uvGradU = uvGradU,
        .uvGradV = uvGradV,
        .primitiveIndex = hit.primitiveIndex,
        .elementIndex = hit.preliminary.elementIndex,
    };
}

float EmbreeContext::Impl::pdfDirectLight(
    LightSamplingContext const &ctx, SurfaceInteraction const &isect
) const noexcept {
    return flux::pdfDirectLight(*this, ctx, isect);
}

} // namespace flux
