#include <cuda_runtime_api.h>
#include <gtest/gtest.h>
#include <optix_stubs.h>

#include <array>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "TestUtils.h"
#include "flux/Core/ResolvedPath.h"
#include "flux/Optix/CudaUtils.h"
#include "flux/Optix/OptixGeometryPool.h"
#include "flux/Optix/OptixUtils.h"
#include "flux/Scene/Context.h"
#include "flux/Scene/TriangleMesh.h"

namespace {
using flux::Ref;
using flux::TriangleMesh;

[[nodiscard]] kira::Properties meshProperties(std::string const &name) {
    kira::Properties properties;
    properties.set("path", flux::u8string(std::filesystem::path(FLUX_TEST_FIXTURES_DIR) / name));
    return properties;
}

/// Owns a CUDA stream and an OptiX context for one test.
class Device {
public:
    Device() : Device(EmptyState{}) {
        flux::cudaCheck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        flux::optixCheck(optixInit());
        OptixDeviceContextOptions options{};
        flux::optixCheck(optixDeviceContextCreate(nullptr, &options, &context));
    }
    Device(Device const &) = delete;
    Device &operator=(Device const &) = delete;
    ~Device() {
        if (context)
            flux::optixCheck<false>(optixDeviceContextDestroy(context));
        if (stream)
            flux::cudaCheck<false>(cudaStreamDestroy(stream));
    }

    cudaStream_t stream{};
    OptixDeviceContext context{};

private:
    struct EmptyState {};

    explicit Device(EmptyState) noexcept {}
};

/// Requires the device array \p got to hold the \p count elements of the host array \p want, and
/// to be null exactly when \p want is. Reads \p got on \p stream.
template <typename T>
void expectArray(
    char const *name, T const *got, T const *want, std::size_t count, cudaStream_t stream
) {
    SCOPED_TRACE(name);
    ASSERT_EQ(got == nullptr, want == nullptr);
    if (!want)
        return;
    std::vector<T> data(count);
    flux::cudaCheck(
        cudaMemcpyAsync(data.data(), got, count * sizeof(T), cudaMemcpyDeviceToHost, stream)
    );
    flux::cudaCheck(cudaStreamSynchronize(stream));
    EXPECT_EQ(std::memcmp(data.data(), want, count * sizeof(T)), 0);
}

/// Requires the device Impl to hold the arrays of \p mesh, paired as the host Impl pairs them.
/// Reads the device arrays on \p stream.
void expectSameMesh(
    flux::Geometry::Impl const &device, TriangleMesh const &mesh, cudaStream_t stream
) {
    auto const &got = cuda::std::get<TriangleMesh::Impl>(device);
    auto const distribution = mesh.computeAreaDistribution();
    auto const want = mesh.makeImpl(distribution);
    ASSERT_TRUE(device.hasAreaDistribution());
    ASSERT_EQ(got.numVertices, want.numVertices);
    ASSERT_EQ(got.numTriangles, want.numTriangles);
    expectArray("vertices", got.vertices, want.vertices, want.numVertices, stream);
    expectArray("triangles", got.triangles, want.triangles, want.numTriangles, stream);
    expectArray("normals", got.normals, want.normals, mesh.getNormals().size(), stream);
    expectArray("normalIndices", got.normalIndices, want.normalIndices, want.numTriangles, stream);
    expectArray("texCoords", got.texCoords, want.texCoords, mesh.getTexCoords().size(), stream);
    expectArray(
        "texCoordIndices", got.texCoordIndices, want.texCoordIndices, want.numTriangles, stream
    );

    expectArray(
        "bins", got.triangleAreaBins, want.triangleAreaBins, distribution.bins.size(), stream
    );
    expectArray("pdfs", got.triangleAreaPDF, want.triangleAreaPDF, distribution.pdf.size(), stream);
}
} // namespace

TEST(OptixGeometryPoolTests, AddsAndRemovesMeshesInBatches) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    Device device;
    auto context = flux::Context::create();
    std::array<Ref<TriangleMesh const>, 3> const meshes{
        context->create<TriangleMesh>(meshProperties("Triangle.obj")),
        context->create<TriangleMesh>(meshProperties("IndexedTriangle.obj")),
        context->create<TriangleMesh>(TriangleMesh::Data{
            .vertices = flux::test::sharedBuffer(flux::Vec3f{}),
            .triangles = flux::test::sharedBuffer(flux::Vec3u{0, 0, 0}),
        }),
    };
    auto const plain = meshes[0]->getContextId();
    auto const indexed = meshes[1]->getContextId();

    flux::DeletionQueue deletionQueue(device.stream);
    flux::OptixGeometryPool pool(
        device.context, deletionQueue, flux::test::getCurrentCudaMemoryPool()
    );
    pool.add(meshes);
    EXPECT_TRUE(pool.contains(plain));
    EXPECT_TRUE(pool.contains(indexed));
    EXPECT_EQ(pool.getIds().size(), meshes.size());
    EXPECT_NE(pool.getGas(plain), OptixTraversableHandle{});
    EXPECT_NE(pool.getGas(indexed), OptixTraversableHandle{});
    for (auto const &mesh : meshes) {
        EXPECT_FALSE(pool.hasAreaDistribution(mesh->getContextId()));
        pool.addAreaDistribution(*mesh);
        EXPECT_TRUE(pool.hasAreaDistribution(mesh->getContextId()));
        expectSameMesh(pool.getImpl(mesh->getContextId()), *mesh, device.stream);
    }

    auto const gas = pool.getGas(plain);
    pool.removeAreaDistribution(plain);
    EXPECT_FALSE(pool.hasAreaDistribution(plain));
    EXPECT_TRUE(pool.hasAreaDistribution(indexed));
    auto const disabled = pool.getImpl(plain);
    EXPECT_FALSE(disabled.hasAreaDistribution());
    auto const &mesh = cuda::std::get<TriangleMesh::Impl>(disabled);
    EXPECT_EQ(mesh.triangleAreaBins, nullptr);
    EXPECT_EQ(mesh.triangleAreaPDF, nullptr);
    pool.addAreaDistribution(*meshes[0]);
    expectSameMesh(pool.getImpl(plain), *meshes[0], device.stream);
    EXPECT_EQ(pool.getGas(plain), gas);

    std::array const removed{plain};
    pool.remove(removed);
    EXPECT_FALSE(pool.contains(plain));
    EXPECT_FALSE(pool.hasAreaDistribution(plain));
    EXPECT_TRUE(pool.contains(indexed));
    EXPECT_THROW((void)pool.getImpl(plain), std::out_of_range);
    EXPECT_THROW((void)pool.getGas(plain), std::out_of_range);
    flux::cudaCheck(cudaStreamSynchronize(device.stream));
}
