#include <cuda.h>
#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <utility>

#include "OptixComputePipelineTestIr.h"
#include "SceneUtils.h"
#include "TestUtils.h"
#include "flux/Optix/DeviceBuffer.h"
#include "flux/Optix/OptixAccumulationBuffer.h"
#include "flux/Optix/OptixComputePipeline.h"
#include "flux/Optix/OptixDeviceSession.h"
#include "flux/Optix/OptixHandler.h"
#include "flux/Optix/OptixUtils.h"
#include "flux/Scene/Camera.h"
#include "flux/Scene/Context.h"
#include "kira/Anyhow.h"

namespace {
[[nodiscard]] CUcontext getCurrentContext() {
    CUcontext current = nullptr;
    flux::cuCheck(cuCtxGetCurrent(&current));
    return current;
}

/// Exercises every public operation of the session, the handler, and the buffer that touches CUDA.
/// After each operation, the current context of the calling thread must be \p expected.
void expectOperationsLeaveCurrentContext(CUcontext expected) {
    auto context = flux::Context::create();
    flux::test::setActiveDefaults(*context);
    auto camera = flux::Camera::create();

    auto session = std::make_unique<flux::OptixDeviceSession>(0);
    EXPECT_EQ(getCurrentContext(), expected);

    if (session->supportsComputePipeline()) {
        auto computePipeline = std::make_unique<flux::OptixComputePipeline>(
            *session, flux::test::getOptixComputePipelineTestIr()
        );
        EXPECT_EQ(getCurrentContext(), expected);

        std::uint32_t const symbolInput{17U};
        computePipeline->copyToSymbolAsync(
            "gSymbolValue", std::as_bytes(std::span{&symbolInput, 1})
        );
        EXPECT_EQ(getCurrentContext(), expected);

        flux::DeviceBuffer<std::uint32_t> symbolOutput(
            session->getStream(), session->getMemoryPool()
        );
        {
            flux::CudaContextGuard const guard(session->getPrimaryContext());
            symbolOutput.resize(1);
        }
        auto *symbolOutputPtr = symbolOutput.data();
        std::array<void *, 1> args{static_cast<void *>(&symbolOutputPtr)};
        computePipeline->launch("readSymbolValue", dim3{1, 1, 1}, dim3{1, 1, 1}, args);
        EXPECT_EQ(getCurrentContext(), expected);

        std::uint32_t symbolRoundTrip{};
        computePipeline->copyFromSymbolAsync(
            "gSymbolValue", std::as_writable_bytes(std::span{&symbolRoundTrip, 1})
        );
        EXPECT_EQ(getCurrentContext(), expected);

        computePipeline.reset();
        EXPECT_EQ(getCurrentContext(), expected);

        {
            flux::CudaContextGuard const guard(session->getPrimaryContext());
            symbolOutput.clear();
        }
    }

    auto handler = std::make_unique<flux::OptixHandler>(*session, context);
    EXPECT_EQ(getCurrentContext(), expected);

    handler->sync();
    EXPECT_EQ(getCurrentContext(), expected);

    auto buffer = std::make_unique<flux::OptixAccumulationBuffer>(
        *session, flux::FilmSpec{flux::Vec2u{1, 1}, flux::FilmChannels::All}
    );
    EXPECT_EQ(getCurrentContext(), expected);

    EXPECT_NO_THROW(handler->render(*camera, *buffer, 2));
    EXPECT_EQ(getCurrentContext(), expected);

    flux::Film film{flux::FilmSpec{flux::Vec2u{1, 1}, flux::FilmChannels::All}};
    EXPECT_NO_THROW(buffer->download(film));
    EXPECT_EQ(getCurrentContext(), expected);

    buffer->clear();
    EXPECT_NO_THROW(handler->render(*camera, *buffer, 2));
    buffer.reset();
    EXPECT_EQ(getCurrentContext(), expected);

    handler.reset();
    EXPECT_EQ(getCurrentContext(), expected);

    session.reset();
    EXPECT_EQ(getCurrentContext(), expected);
}
} // namespace

TEST(OptixDeviceSessionTests, RetainsDeviceStorageInAPrivatePool) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    cudaMemPool_t original{};
    flux::cudaCheck(cudaDeviceGetMemPool(&original, 0));
    flux::OptixDeviceSession const session{0};
    flux::CudaContextGuard const guard(session.getPrimaryContext());
    cudaMemPool_t current{};
    flux::cudaCheck(cudaDeviceGetMemPool(&current, 0));
    EXPECT_EQ(original, current);
    ASSERT_NE(session.getMemoryPool(), current);

    std::uint64_t threshold{};
    flux::cudaCheck(cudaMemPoolGetAttribute(
        session.getMemoryPool(), cudaMemPoolAttrReleaseThreshold, &threshold
    ));
    EXPECT_EQ(threshold, std::numeric_limits<std::uint64_t>::max());

    flux::DeviceBuffer<float> source{session.getStream(), session.getMemoryPool()};
    flux::DeviceBuffer<float> buffer{session.getStream(), current};
    buffer = std::move(source);
    buffer.resize(16, cudaStreamPerThread);
    flux::cudaCheck(cudaStreamSynchronize(buffer.getStream()));
    CUmemoryPool owner{};
    flux::cuCheck(cuPointerGetAttribute(
        &owner, CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE, flux::devicePointer(buffer.data())
    ));
    EXPECT_EQ(owner, session.getMemoryPool());
}

TEST(OptixDeviceSessionTests, LeavesNoCurrentContextWhenCallerHadNone) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    flux::cuCheck(cuInit(0));
    flux::cuCheck(cuCtxSetCurrent(nullptr));
    ASSERT_EQ(getCurrentContext(), nullptr);

    expectOperationsLeaveCurrentContext(nullptr);
}

TEST(OptixDeviceSessionTests, RestoresACallerCreatedContext) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    flux::cuCheck(cuInit(0));
    CUdevice device{};
    flux::cuCheck(cuDeviceGet(&device, 0));
    CUcontext callerContext = nullptr;
#if CUDA_VERSION >= 13000
    flux::cuCheck(cuCtxCreate(&callerContext, nullptr, 0, device));
#else
    flux::cuCheck(cuCtxCreate(&callerContext, 0, device));
#endif
    ASSERT_EQ(getCurrentContext(), callerContext);

    expectOperationsLeaveCurrentContext(callerContext);

    // The handler never owned the caller's context, so it is still valid and current here.
    EXPECT_EQ(getCurrentContext(), callerContext);
    flux::cuCheck(cuCtxDestroy(callerContext));
    flux::cuCheck(cuCtxSetCurrent(nullptr));
}

TEST(OptixDeviceSessionTests, RejectsADeviceOrdinalOutsideTheDeviceRange) {
    if (!flux::test::hasCudaDevice())
        GTEST_SKIP() << "No CUDA device is available";

    int deviceCount = 0;
    flux::cuCheck(cuInit(0));
    flux::cuCheck(cuDeviceGetCount(&deviceCount));
    flux::cuCheck(cuCtxSetCurrent(nullptr));
    EXPECT_THROW((void)flux::OptixDeviceSession(deviceCount), kira::Anyhow);
    EXPECT_THROW((void)flux::OptixDeviceSession(-1), kira::Anyhow);
    EXPECT_EQ(getCurrentContext(), nullptr);
}
