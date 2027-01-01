#include <cuda_runtime_api.h>
#include <gtest/gtest.h>
#include <optix_types.h>

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include "OptixRayQueryTestTypes.h"
#include "TestUtils.h"
#include "flux/Core/Ray.h"
#include "flux/Optix/CudaUtils.h"
#include "flux/Optix/DeletionQueue.h"
#include "flux/Optix/DeviceBuffer.h"
#include "flux/Optix/OptixComputePipeline.h"
#include "flux/Optix/OptixDeviceSession.h"
#include "flux/Optix/OptixGeometryPool.h"
#include "flux/Optix/OptixIas.h"
#include "flux/Optix/OptixUtils.h"
#include "flux/Scene/Context.h"
#include "flux/Scene/Geometry.h"
#include "flux/Scene/Primitive.h"
#include "flux/Scene/SceneTable.h"
#include "flux/Scene/SceneTableData.h"
#include "flux/Scene/TriangleMesh.h"
#include "flux/Tests/OptixRayQueryIRFiles.inc"

namespace {
/// Uploads a host \c Context's triangle meshes and visible primitives into an OptiX IAS +
/// \c SceneTable for ray-query tests.
class RayQueryTestScene final {
public:
    RayQueryTestScene(flux::OptixDeviceSession const &session, flux::Context const &context)
        : session_(session), cudaContextGuard_(std::in_place, session.getPrimaryContext()),
          deletionQueue_(session.getStream()),
          geometryPool_(session.get(), deletionQueue_, session.getMemoryPool()),
          geometries_(session.getStream(), session.getMemoryPool()),
          primitives_(session.getStream(), session.getMemoryPool()),
          ias_(deletionQueue_, session.getMemoryPool()) {
        auto const meshes = context.getObjects<flux::TriangleMesh>();
        std::vector<flux::OptixGeometryPool::MeshDesc> meshDescs;
        meshDescs.reserve(meshes.size());
        for (auto const &mesh : meshes) {
            bool const needsAreaDistribution = false;
            meshDescs.push_back({
                .mesh = mesh,
                .withAreaDistribution = needsAreaDistribution,
            });
        }
        geometryPool_.add(meshDescs);

        std::vector<flux::Geometry::Impl> hostGeometries(context.getIndexLimit<flux::Geometry>());
        std::vector<OptixTraversableHandle> gases(hostGeometries.size(), {});
        for (auto const &mesh : meshes) {
            auto const id = mesh->getContextId();
            auto const index = context.getIndex<flux::Geometry>(id);
            hostGeometries[index] = geometryPool_.getImpl(id);
            gases[index] = geometryPool_.getGas(id);
        }
        geometries_.copyFromHost(hostGeometries, deletionQueue_);

        flux::SceneTableData tableData;
        tableData.build(context);
        primitives_.copyFromHost(tableData.primitives, deletionQueue_);

        std::vector<flux::OptixIas::InstanceDesc> instances;
        for (std::size_t index = 0; index < tableData.primitives.size(); ++index) {
            auto const visibility{tableData.primRayVisibility[index]};
            if (!flux::any(visibility))
                continue;
            auto const &primitive = tableData.primitives[index];
            instances.push_back({
                .primitiveIndex = static_cast<std::uint32_t>(index),
                .gas = gases.at(primitive.geometryIndex),
                .transform = tableData.primTransforms[index],
                .visibility = visibility,
            });
        }
        ias_.build(session.get(), instances);
        flux::cudaCheck(cudaStreamSynchronize(session.getStream()));
        cudaContextGuard_.reset();
    }

    RayQueryTestScene(RayQueryTestScene const &) = delete;
    RayQueryTestScene &operator=(RayQueryTestScene const &) = delete;

    ~RayQueryTestScene() {
        cudaContextGuard_.emplace(session_.getPrimaryContext(), std::nothrow);
        flux::cudaCheck<false>(cudaStreamSynchronize(session_.getStream()));
    }

    [[nodiscard]] OptixTraversableHandle getTraversable() const noexcept {
        return ias_.getHandle();
    }

    [[nodiscard]] flux::SceneTable getTable() const noexcept {
        return {
            .geometries = geometries_.data(),
            .primitives = primitives_.data(),
        };
    }

private:
    flux::OptixDeviceSession const &session_;
    std::optional<flux::CudaContextGuard> cudaContextGuard_;
    flux::DeletionQueue deletionQueue_;
    flux::OptixGeometryPool geometryPool_;
    flux::DeviceBuffer<flux::Geometry::Impl> geometries_;
    flux::DeviceBuffer<flux::Primitive::Impl> primitives_;
    flux::OptixIas ias_;
};

[[nodiscard]] flux::Ref<flux::Primitive>
createPrimitive(flux::Context &context, flux::TriangleMesh const &mesh) {
    kira::Properties properties;
    properties.set("geometry_ctx_id", static_cast<std::int64_t>(mesh.getContextId()));
    return context.create<flux::Primitive>(properties);
}

void expectVec3Near(flux::Vec3f const &actual, flux::Vec3f const &expected, float tolerance) {
    EXPECT_NEAR(actual.x(), expected.x(), tolerance);
    EXPECT_NEAR(actual.y(), expected.y(), tolerance);
    EXPECT_NEAR(actual.z(), expected.z(), tolerance);
}
} // namespace

TEST(OptixRayQueryTests, IntersectReconstructsTransformedInteractionAndVisibility) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    flux::OptixDeviceSession const session{0};
    if (!(session.supportsComputePipeline() && session.supportsRayQuery()))
        GTEST_SKIP() << "OptiX compute pipelines or ray queries are unsupported by this driver";

    auto context = flux::Context::create();
    // Triangle 0 is a decoy away from the ray. Triangle 1 is the tested triangle so elementIndex
    // is nonzero.
    auto mesh = context->create<flux::TriangleMesh>(flux::TriangleMesh::Data{
        .vertices = flux::test::sharedBuffer(
            flux::Vec3f{0.0F, 0.0F, 0.0F}, flux::Vec3f{2.0F, 0.0F, 0.0F},
            flux::Vec3f{0.0F, 2.0F, 0.0F}, flux::Vec3f{100.0F, 0.0F, 0.0F},
            flux::Vec3f{102.0F, 0.0F, 0.0F}, flux::Vec3f{100.0F, 2.0F, 0.0F}
        ),
        .triangles = flux::test::sharedBuffer(flux::Vec3u{3, 4, 5}, flux::Vec3u{0, 1, 2}),
        .normals = flux::test::sharedBuffer(
            flux::Vec3f{3.0F, 0.0F, 4.0F}, flux::Vec3f{0.0F, 0.0F, 10.0F},
            flux::Vec3f{0.0F, 0.0F, 1.0F}, flux::Vec3f{0.0F, 1.0F, 0.0F}
        ),
        .normalIndices = flux::test::sharedBuffer(flux::Vec3u{3, 3, 3}, flux::Vec3u{2, 0, 1}),
        .texCoords = flux::test::sharedBuffer(
            flux::Vec2f{0.0F, 0.0F}, flux::Vec2f{4.0F, 0.0F}, flux::Vec2f{0.0F, 4.0F},
            flux::Vec2f{9.0F, 9.0F}
        ),
        .texCoordIndices = flux::test::sharedBuffer(flux::Vec3u{3, 3, 3}, flux::Vec3u{0, 1, 2}),
    });

    // The only instance has primitive index 1.
    auto hidden = createPrimitive(*context, *mesh);
    hidden->setRayVisibility(flux::RayVisibility::None);
    auto primitive = createPrimitive(*context, *mesh);
    // Non-uniform scale (2, 4, 8), 90-degree Z rotation, and translation (10, 20, 30).
    primitive->setTransform({
        0.0F,
        -4.0F,
        0.0F,
        10.0F, //
        2.0F,
        0.0F,
        0.0F,
        20.0F, //
        0.0F,
        0.0F,
        8.0F,
        30.0F, //
    });

    RayQueryTestScene const scene{session, *context};
    flux::OptixComputePipeline const pipeline{session, flux::test::rayQueryIRFiles.front().second};

    auto const traversable = scene.getTraversable();
    std::array<OptixTraversableHandle, 6> const hostTraversables{
        traversable, traversable, OptixTraversableHandle{}, traversable, traversable, traversable,
    };
    // Ray 0 hits triangle 1 at barycentrics (u = 0.25, v = 0.5), world point (6, 21, 30), t = 5.
    std::array<flux::Ray, 6> const hostRays{
        flux::Ray{.origin = {6.0F, 21.0F, 35.0F}, .direction = {0.0F, 0.0F, -1.0F}},
        flux::Ray{.origin = {6.0F, 21.0F, 35.0F}, .direction = {0.0F, 0.0F, -1.0F}},
        flux::Ray{.origin = {6.0F, 21.0F, 35.0F}, .direction = {0.0F, 0.0F, -1.0F}},
        flux::Ray{.origin = {6.0F, 21.0F, 35.0F}, .direction = {0.0F, 0.0F, 1.0F}},
        flux::Ray{
            .origin = {6.0F, 21.0F, 35.0F},
            .direction = {0.0F, 0.0F, -1.0F},
            .maxDistance = 4.0F,
        },
        flux::Ray{
            .origin = {6.0F, 21.0F, 35.0F},
            .direction = {0.0F, 0.0F, -1.0F},
            .minDistance = 6.0F,
        },
    };
    std::array<unsigned int, 6> const hostMasks{255U, 0U, 255U, 255U, 255U, 255U};

    flux::CudaContextGuard const guard(session.getPrimaryContext());
    flux::DeviceBuffer<OptixTraversableHandle> deviceTraversables(
        session.getStream(), session.getMemoryPool()
    );
    flux::DeviceBuffer<flux::Ray> deviceRays(session.getStream(), session.getMemoryPool());
    flux::DeviceBuffer<unsigned int> deviceMasks(session.getStream(), session.getMemoryPool());
    flux::DeviceBuffer<flux::test::IntersectOutput> deviceIntersectOut(
        session.getStream(), session.getMemoryPool()
    );
    flux::DeviceBuffer<std::uint32_t> deviceVisibleOut(
        session.getStream(), session.getMemoryPool()
    );
    deviceTraversables.copyFromHostAndWait(hostTraversables);
    deviceRays.copyFromHostAndWait(hostRays);
    deviceMasks.copyFromHostAndWait(hostMasks);
    deviceIntersectOut.resize(hostRays.size());
    deviceVisibleOut.resize(hostRays.size());

    auto const *traversablesPtr = deviceTraversables.data();
    auto table = scene.getTable();
    auto const *raysPtr = deviceRays.data();
    auto const *masksPtr = deviceMasks.data();
    auto count = static_cast<std::uint32_t>(hostRays.size());
    auto *intersectPtr = deviceIntersectOut.data();
    auto *visiblePtr = deviceVisibleOut.data();
    std::array<void *, 7> args{
        static_cast<void *>(&traversablesPtr), &table, static_cast<void *>(&raysPtr),
        static_cast<void *>(&masksPtr),        &count, static_cast<void *>(&intersectPtr),
        static_cast<void *>(&visiblePtr),
    };
    pipeline.launch("testIntersectAndVisibility", dim3{1, 1, 1}, dim3{8, 1, 1}, args);

    std::array<flux::test::IntersectOutput, 6> intersectOut{};
    std::array<std::uint32_t, 6> visibleOut{};
    deviceIntersectOut.copyToHost(intersectOut);
    deviceVisibleOut.copyToHost(visibleOut);

    // Hit case: float32 RT-core matrix inversion and normalization introduce ~1e-6 rounding.
    ASSERT_EQ(intersectOut[0].hit, 1U);
    constexpr float tolerance{1.0e-5F};
    EXPECT_NEAR(intersectOut[0].distance, 5.0F, tolerance);
    expectVec3Near(intersectOut[0].surface.position, {6.0F, 21.0F, 30.0F}, tolerance);
    EXPECT_NEAR(intersectOut[0].surface.uv.x(), 1.0F, tolerance);
    EXPECT_NEAR(intersectOut[0].surface.uv.y(), 2.0F, tolerance);
    expectVec3Near(intersectOut[0].surface.uvGradU, {0.0F, 1.0F, 0.0F}, tolerance);
    expectVec3Near(intersectOut[0].surface.uvGradV, {-0.5F, 0.0F, 0.0F}, tolerance);
    expectVec3Near(intersectOut[0].surface.geometricNormal, {0.0F, 0.0F, 1.0F}, tolerance);
    expectVec3Near(
        intersectOut[0].surface.shadingNormal, flux::Vec3f{0.0F, 12.0F, 25.0F}.normalize(),
        tolerance
    );
    EXPECT_EQ(intersectOut[0].surface.primitiveIndex, 1U);
    EXPECT_EQ(intersectOut[0].surface.elementIndex, 1U);
    EXPECT_EQ(visibleOut[0], 0U);

    // Zero visibility mask, zero traversable, miss ray, short maxDistance, and minDistance past
    // the hit all miss / stay visible.
    for (std::size_t index = 1; index < hostRays.size(); ++index) {
        SCOPED_TRACE(index);
        EXPECT_EQ(intersectOut[index].hit, 0U);
        EXPECT_EQ(visibleOut[index], 1U);
    }
}

TEST(OptixRayQueryTests, HandlesNonOpaqueCandidateCommitRejectAndAbort) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    flux::OptixDeviceSession const session{0};
    if (!(session.supportsComputePipeline() && session.supportsRayQuery()))
        GTEST_SKIP() << "OptiX compute pipelines or ray queries are unsupported by this driver";

    auto context = flux::Context::create();
    auto mesh = context->create<flux::TriangleMesh>(flux::TriangleMesh::Data{
        .vertices = flux::test::sharedBuffer(
            flux::Vec3f{0.0F, 0.0F, 0.0F}, flux::Vec3f{1.0F, 0.0F, 0.0F},
            flux::Vec3f{0.0F, 1.0F, 0.0F}
        ),
        .triangles = flux::test::sharedBuffer(flux::Vec3u{0, 1, 2}),
    });

    // The front and back triangles have primitive indices 10 and 20.
    for (int i = 0; i < 10; ++i)
        createPrimitive(*context, *mesh)->setRayVisibility(flux::RayVisibility::None);
    auto front = createPrimitive(*context, *mesh);
    front->setTransform({
        1.0F,
        0.0F,
        0.0F,
        0.0F, //
        0.0F,
        1.0F,
        0.0F,
        0.0F, //
        0.0F,
        0.0F,
        1.0F,
        1.0F, //
    });
    for (int i = 11; i < 20; ++i)
        createPrimitive(*context, *mesh)->setRayVisibility(flux::RayVisibility::None);
    auto back = createPrimitive(*context, *mesh);

    RayQueryTestScene const scene{session, *context};
    flux::OptixComputePipeline const pipeline{session, flux::test::rayQueryIRFiles.front().second};

    flux::CudaContextGuard const guard(session.getPrimaryContext());
    flux::DeviceBuffer<flux::test::CandidateModeOutput> deviceOutputs(
        session.getStream(), session.getMemoryPool()
    );
    deviceOutputs.resize(4);

    auto traversable = scene.getTraversable();
    flux::Ray ray{.origin = {0.25F, 0.5F, 5.0F}, .direction = {0.0F, 0.0F, -1.0F}};
    auto *outputsPtr = deviceOutputs.data();
    std::array<void *, 3> args{&traversable, &ray, static_cast<void *>(&outputsPtr)};
    pipeline.launch("testCandidateModes", dim3{1, 1, 1}, dim3{4, 1, 1}, args);

    std::array<flux::test::CandidateModeOutput, 4> outputs{};
    deviceOutputs.copyToHost(outputs);

    for (auto const &output : outputs)
        EXPECT_EQ(output.hadNonTriangleCandidate, 0U);

    // Mode 0: reject front (ID 10), commit back (ID 20).
    EXPECT_EQ(outputs[0].candidateCount, 2U);
    EXPECT_EQ(outputs[0].sawTargetCandidate, 1U);
    EXPECT_EQ(outputs[0].candidateIntersection.distance, 5.0F);
    EXPECT_EQ(outputs[0].candidateIntersection.coordinates, (flux::Vec2f{0.25F, 0.5F}));
    EXPECT_EQ(outputs[0].candidateIntersection.elementIndex, 0U);
    EXPECT_EQ(outputs[0].hasCommitted, 1U);
    EXPECT_EQ(outputs[0].committedInstanceId, 20U);
    EXPECT_EQ(outputs[0].committedIntersection.distance, 5.0F);
    EXPECT_EQ(outputs[0].committedIntersection.coordinates, (flux::Vec2f{0.25F, 0.5F}));
    EXPECT_EQ(outputs[0].committedIntersection.elementIndex, 0U);

    // Mode 1: commit all candidates, keeping the closest front hit (ID 10).
    EXPECT_EQ(outputs[1].hasCommitted, 1U);
    EXPECT_EQ(outputs[1].committedInstanceId, 10U);
    EXPECT_EQ(outputs[1].committedIntersection.distance, 4.0F);
    EXPECT_EQ(outputs[1].committedIntersection.coordinates, (flux::Vec2f{0.25F, 0.5F}));
    EXPECT_EQ(outputs[1].committedIntersection.elementIndex, 0U);

    // Mode 2: reject all candidates -> miss.
    EXPECT_EQ(outputs[2].candidateCount, 2U);
    EXPECT_EQ(outputs[2].hasCommitted, 0U);

    // Mode 3: commit first candidate and abort() -> traversal stops after 1 candidate.
    EXPECT_EQ(outputs[3].candidateCount, 1U);
    EXPECT_EQ(outputs[3].hasCommitted, 1U);
    EXPECT_TRUE(outputs[3].committedInstanceId == 10U || outputs[3].committedInstanceId == 20U);
    float const expectedT = outputs[3].committedInstanceId == 10U ? 4.0F : 5.0F;
    EXPECT_EQ(outputs[3].committedIntersection.distance, expectedT);
    EXPECT_EQ(outputs[3].committedIntersection.coordinates, (flux::Vec2f{0.25F, 0.5F}));
    EXPECT_EQ(outputs[3].committedIntersection.elementIndex, 0U);
}
