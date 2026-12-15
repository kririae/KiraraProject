#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "OptixComputePipelineTestIr.h"
#include "TestUtils.h"
#include "flux/Optix/DeviceBuffer.h"
#include "flux/Optix/OptixComputePipeline.h"
#include "flux/Optix/OptixDeviceSession.h"
#include "flux/Optix/OptixUtils.h"
#include "kira/Anyhow.h"

namespace {
class ScopedCudaStream final {
public:
    explicit ScopedCudaStream(CUcontext primaryContext) : primaryContext_(primaryContext) {
        flux::CudaContextGuard const guard(primaryContext_);
        flux::cudaCheck(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    }

    ScopedCudaStream(ScopedCudaStream const &) = delete;
    ScopedCudaStream &operator=(ScopedCudaStream const &) = delete;

    ~ScopedCudaStream() {
        if (!stream_)
            return;
        flux::CudaContextGuard const guard(primaryContext_, std::nothrow);
        flux::cudaCheck<false>(cudaStreamSynchronize(stream_));
        flux::cudaCheck<false>(cudaStreamDestroy(stream_));
    }

    [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }

private:
    CUcontext primaryContext_{};
    cudaStream_t stream_{};
};
} // namespace

TEST(OptixComputePipelineTests, RejectsInvalidConstructionAndCallArguments) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    flux::OptixDeviceSession const session{0};
    auto const ir = flux::test::getOptixComputePipelineTestIr();

    EXPECT_THROW((void)flux::OptixComputePipeline(session, {}), std::invalid_argument);
    for (int const badRegisterCount : {-1, 31}) {
        SCOPED_TRACE(badRegisterCount);
        EXPECT_THROW(
            (void)flux::OptixComputePipeline(session, ir, {.maxRegisterCount = badRegisterCount}),
            std::invalid_argument
        );
    }

    if (!session.supportsComputePipeline()) {
        EXPECT_THROW((void)flux::OptixComputePipeline(session, ir), kira::Anyhow);
        GTEST_SKIP() << "OptiX compute pipelines are unsupported by this driver";
    }

    {
        flux::OptixComputePipeline const pipeline(session, ir, {.maxRegisterCount = 32});
        std::array<std::byte, 4> const sourceBytes{};
        std::array<std::byte, 4> destinationBytes{};

        for (char const *badName : {static_cast<char const *>(nullptr), ""}) {
            EXPECT_THROW(
                pipeline.launch(badName, dim3{1, 1, 1}, dim3{1, 1, 1}), std::invalid_argument
            );
            EXPECT_THROW(pipeline.copyToSymbolAsync(badName, sourceBytes), std::invalid_argument);
            EXPECT_THROW(
                pipeline.copyFromSymbolAsync(badName, destinationBytes), std::invalid_argument
            );
        }
    }

    {
        flux::OptixDeviceSession const invalidIrSession{0};
        std::array<char, 16> const invalidIr{'n', 'o', 't', '-', 'o', 'p',
                                             't', 'i', 'x', '-', 'i', 'r'};
        EXPECT_THROW((void)flux::OptixComputePipeline(invalidIrSession, invalidIr), kira::Anyhow);
    }
}

TEST(OptixComputePipelineTests, CopiesSymbolsAndSkipsEmptySpansAndGrids) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    flux::OptixDeviceSession const session{0};
    if (!session.supportsComputePipeline())
        GTEST_SKIP() << "OptiX compute pipelines are unsupported by this driver";

    flux::OptixComputePipeline const pipeline(session, flux::test::getOptixComputePipelineTestIr());

    // Overwrite elements [1, 2] of gSymbolBuffer while keeping [0] and [3] untouched.
    std::array<std::uint32_t, 2> const patch{111U, 222U};
    pipeline.copyToSymbolAsync(
        "gSymbolBuffer", std::as_bytes(std::span{patch}), sizeof(std::uint32_t)
    );
    pipeline.copyToSymbolAsync("gSymbolBuffer", std::span<std::byte const>{}, 0);
    pipeline.copyFromSymbolAsync("gSymbolBuffer", std::span<std::byte>{}, 0);

    flux::CudaContextGuard const guard(session.getPrimaryContext());
    flux::DeviceBuffer<std::uint32_t> deviceOutput(session.getStream(), session.getMemoryPool());
    deviceOutput.resize(4);
    flux::DeviceBuffer<std::uint32_t> sentinel(session.getStream(), session.getMemoryPool());
    std::array<std::uint32_t, 1> const initialSentinel{123U};
    sentinel.copyFromHostAndWait(initialSentinel);

    auto *outputPtr = deviceOutput.data();
    std::uint32_t addend{5U};
    std::array<void *, 2> writeArgs{static_cast<void *>(&outputPtr), &addend};
    pipeline.launch("writeSymbolAndOffset", dim3{1, 1, 1}, dim3{1, 1, 1}, writeArgs);

    auto *sentinelPtr = sentinel.data();
    std::uint32_t overwriteValue{999U};
    std::array<void *, 2> sentinelArgs{static_cast<void *>(&sentinelPtr), &overwriteValue};
    for (dim3 const emptyGrid : {dim3{0, 1, 1}, dim3{1, 0, 1}, dim3{1, 1, 0}})
        pipeline.launch("writeSentinel", emptyGrid, dim3{1, 1, 1}, sentinelArgs);

    std::array<std::uint32_t, 4> hostSymbol{};
    pipeline.copyFromSymbolAsync("gSymbolBuffer", std::as_writable_bytes(std::span{hostSymbol}));
    std::array<std::uint32_t, 2> hostTailSymbol{};
    pipeline.copyFromSymbolAsync(
        "gSymbolBuffer", std::as_writable_bytes(std::span{hostTailSymbol}),
        2 * sizeof(std::uint32_t)
    );

    std::array<std::uint32_t, 4> hostOutput{};
    deviceOutput.copyToHost(hostOutput);
    std::array<std::uint32_t, 1> hostSentinel{};
    sentinel.copyToHost(hostSentinel);
    flux::cudaCheck(cudaStreamSynchronize(session.getStream()));

    EXPECT_EQ(hostOutput, (std::array<std::uint32_t, 4>{15U, 116U, 227U, 45U}));
    EXPECT_EQ(hostSymbol, (std::array<std::uint32_t, 4>{10U, 111U, 222U, 444U}));
    EXPECT_EQ(hostTailSymbol, (std::array<std::uint32_t, 2>{222U, 444U}));
    EXPECT_EQ(hostSentinel[0], 123U);
}

TEST(OptixComputePipelineTests, LaunchesAndCopiesOnExplicitStreamWithDynamicSharedMemory) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    flux::OptixDeviceSession const session{0};
    if (!session.supportsComputePipeline())
        GTEST_SKIP() << "OptiX compute pipelines are unsupported by this driver";

    flux::OptixComputePipeline const pipeline(session, flux::test::getOptixComputePipelineTestIr());
    ScopedCudaStream const explicitStream{session.getPrimaryContext()};

    flux::CudaContextGuard const guard(session.getPrimaryContext());
    std::uint32_t count{1024U};
    constexpr std::uint32_t blockSize{256U};
    constexpr std::uint32_t sharedMemoryBytes{1024U * sizeof(std::uint32_t)};

    flux::DeviceBuffer<std::uint32_t> deviceInput(explicitStream.get(), session.getMemoryPool());
    flux::DeviceBuffer<std::uint32_t> deviceOutput(explicitStream.get(), session.getMemoryPool());
    deviceInput.resize(count);
    deviceOutput.resize(1);

    std::vector<std::uint32_t> hostInput(count, 1U);
    deviceInput.copyFromHostAndWait(hostInput);

    auto const *inputPtr = deviceInput.data();
    auto *outputPtr = deviceOutput.data();
    std::array<void *, 3> args{
        static_cast<void *>(&inputPtr), &count, static_cast<void *>(&outputPtr)
    };
    std::array<std::uint32_t, 2> hostPatch{100U, 200U};
    std::uint32_t hostSymbolResult{};

    flux::cudaCheck(cudaStreamBeginCapture(explicitStream.get(), cudaStreamCaptureModeGlobal));
    pipeline.copyToSymbolAsync(
        "gSymbolBuffer", std::as_bytes(std::span{hostPatch}), sizeof(std::uint32_t),
        explicitStream.get()
    );
    pipeline.launch(
        "sumDynamicSharedWithSymbol", dim3{1, 1, 1}, dim3{blockSize, 1, 1}, args, sharedMemoryBytes,
        explicitStream.get()
    );
    pipeline.copyFromSymbolAsync(
        "gSymbolBuffer", std::as_writable_bytes(std::span{&hostSymbolResult, 1}),
        3 * sizeof(std::uint32_t), explicitStream.get()
    );
    cudaGraph_t graph{};
    flux::cudaCheck(cudaStreamEndCapture(explicitStream.get(), &graph));

    std::size_t nodeCount{};
    flux::cudaCheck(cudaGraphGetNodes(graph, nullptr, &nodeCount));
    ASSERT_EQ(nodeCount, 3U);
    std::vector<cudaGraphNode_t> nodes(nodeCount);
    flux::cudaCheck(cudaGraphGetNodes(graph, nodes.data(), &nodeCount));

    std::size_t memcpyNodeCount{};
    std::size_t kernelNodeCount{};
    for (auto const node : nodes) {
        cudaGraphNodeType nodeType{};
        flux::cudaCheck(cudaGraphNodeGetType(node, &nodeType));
        if (nodeType == cudaGraphNodeTypeMemcpy)
            ++memcpyNodeCount;
        else if (nodeType == cudaGraphNodeTypeKernel)
            ++kernelNodeCount;
    }
    EXPECT_EQ(memcpyNodeCount, 2U);
    EXPECT_EQ(kernelNodeCount, 1U);

    cudaGraphExec_t graphExec{};
    flux::cudaCheck(cudaGraphInstantiate(&graphExec, graph, 0ULL));

    flux::cudaCheck(cudaGraphLaunch(graphExec, explicitStream.get()));
    std::array<std::uint32_t, 1> firstOutput{};
    deviceOutput.copyToHost(firstOutput, explicitStream.get());
    flux::cudaCheck(cudaStreamSynchronize(explicitStream.get()));
    EXPECT_EQ(firstOutput[0], 154624U);
    EXPECT_EQ(hostSymbolResult, 154624U);

    hostPatch = {300U, 500U};
    std::fill(hostInput.begin(), hostInput.end(), 2U);
    deviceInput.copyFromHostAndWait(hostInput);

    flux::cudaCheck(cudaGraphLaunch(graphExec, explicitStream.get()));
    std::array<std::uint32_t, 1> secondOutput{};
    deviceOutput.copyToHost(secondOutput, explicitStream.get());
    flux::cudaCheck(cudaStreamSynchronize(explicitStream.get()));
    EXPECT_EQ(secondOutput[0], 411648U);
    EXPECT_EQ(hostSymbolResult, 411648U);

    flux::cudaCheck(cudaGraphExecDestroy(graphExec));
    flux::cudaCheck(cudaGraphDestroy(graph));
}
