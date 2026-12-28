#include "flux/Optix/OptixComputePipeline.h"

#include <optix_types.h>

#include <array>
#include <cstddef>
#include <new>
#include <stdexcept>

#include "flux/Optix/CudaUtils.h"
#include "flux/Optix/OptixDeviceSession.h"
#include "flux/Optix/OptixRayQueryStubs.h"
#include "flux/Optix/OptixUtils.h"
#include "kira/Anyhow.h"

namespace flux {
struct OptixComputePipeline::pImpl final {
    pImpl(
        OptixDeviceSession const &deviceSession, std::span<char const> ir,
        OptixComputePipelineSpec spec
    );
    ~pImpl();

    void symbolMemcpyAsync(
        char const *symbolName, void *hostMemory, std::size_t sizeInBytes,
        std::size_t offsetInBytes, OptixPipelineSymbolMemcpyKind kind, cudaStream_t stream
    ) const;

    /// Outlives the pipeline. Its stream orders destruction.
    OptixDeviceSession const &session;

    /// Null, or a compiled OptiX compute pipeline on \c session.
    detail::OptixComputePipelineHandle pipeline{};
};

OptixComputePipeline::pImpl::pImpl(
    OptixDeviceSession const &deviceSession, std::span<char const> ir, OptixComputePipelineSpec spec
)
    : session(deviceSession) {
    if (ir.empty())
        throw std::invalid_argument("OptixComputePipeline: OptiX IR must not be empty");
    if (spec.maxRegisterCount < 0 || (spec.maxRegisterCount > 0 && spec.maxRegisterCount < 32))
        throw std::invalid_argument(
            "OptixComputePipeline: maxRegisterCount must be 0 or at least 32"
        );
    if (!session.supportsComputePipeline())
        throw kira::Anyhow(
            "OptixComputePipeline: device session does not support compute pipelines"
        );

    CudaContextGuard const guard(session.getPrimaryContext());

    detail::OptixComputePipelineOptionsAbi const options{
        .maxRegisterCount = spec.maxRegisterCount,
    };
    std::array<char, 4096> log{};
    std::size_t logSize = log.size();
    // clang-format off
    auto const result = detail::optixExtComputePipelineCreate(
        /* context =       */ session.get(),
        /* pipeline =      */ &pipeline,
        /* input =         */ ir.data(),
        /* inputSize =     */ ir.size(),
        /* options =       */ &options,
        /* logString =     */ log.data(),
        /* logStringSize = */ &logSize);
    // clang-format on
    optixCheck(result, log, logSize);
}

OptixComputePipeline::pImpl::~pImpl() {
    if (!pipeline)
        return;

    CudaContextGuard const guard(session.getPrimaryContext(), std::nothrow);
    cudaCheck<false>(cudaStreamSynchronize(session.getStream()));
    optixCheck<false>(detail::optixComputePipelineDestroy(pipeline));
}

void OptixComputePipeline::pImpl::symbolMemcpyAsync(
    char const *symbolName, void *hostMemory, std::size_t sizeInBytes, std::size_t offsetInBytes,
    OptixPipelineSymbolMemcpyKind kind, cudaStream_t stream
) const {
    if (!symbolName || *symbolName == '\0')
        throw std::invalid_argument("OptixComputePipeline: symbol name must not be empty");
    if (sizeInBytes == 0)
        return;

    CudaContextGuard const guard(session.getPrimaryContext());
    optixCheck(
        detail::optixComputePipelineSymbolMemcpyAsync(
            pipeline, symbolName, hostMemory, sizeInBytes, offsetInBytes, kind, stream
        )
    );
}

OptixComputePipeline::OptixComputePipeline(
    OptixDeviceSession const &session, std::span<char const> ir, OptixComputePipelineSpec spec
)
    : pImpl_(std::make_unique<pImpl>(session, ir, spec)) {}

OptixComputePipeline::~OptixComputePipeline() = default;

void OptixComputePipeline::launch(
    char const *functionName, dim3 grid, dim3 block, std::span<void *const> kernelArgs,
    std::uint32_t sharedMemoryBytes
) const {
    launch(functionName, grid, block, kernelArgs, sharedMemoryBytes, pImpl_->session.getStream());
}

void OptixComputePipeline::launch(
    char const *functionName, dim3 grid, dim3 block, std::span<void *const> kernelArgs,
    std::uint32_t sharedMemoryBytes, cudaStream_t stream
) const {
    if (!functionName || *functionName == '\0')
        throw std::invalid_argument("OptixComputePipeline: function name must not be empty");
    if (grid.x == 0 || grid.y == 0 || grid.z == 0)
        return;

    auto const &impl = *pImpl_;
    detail::OptixComputePipelineLaunchParamsAbi const launchParams{
        .functionName = functionName,
        .gridDimX = grid.x,
        .gridDimY = grid.y,
        .gridDimZ = grid.z,
        .blockDimX = block.x,
        .blockDimY = block.y,
        .blockDimZ = block.z,
        .sharedMemBytes = sharedMemoryBytes,
        .reserved = 0U,
        .stream = stream,
        .kernelParams = kernelArgs.empty() ? nullptr : const_cast<void **>(kernelArgs.data()),
        .extra = nullptr,
    };

    CudaContextGuard const guard(impl.session.getPrimaryContext());
    optixCheck(detail::optixComputePipelineLaunch(impl.pipeline, &launchParams));
}

void OptixComputePipeline::copyToSymbolAsync(
    char const *symbolName, std::span<std::byte const> source, std::size_t offsetInBytes
) const {
    copyToSymbolAsync(symbolName, source, offsetInBytes, pImpl_->session.getStream());
}

void OptixComputePipeline::copyToSymbolAsync(
    char const *symbolName, std::span<std::byte const> source, std::size_t offsetInBytes,
    cudaStream_t stream
) const {
    pImpl_->symbolMemcpyAsync(
        symbolName, const_cast<void *>(static_cast<void const *>(source.data())), source.size(),
        offsetInBytes, OPTIX_PIPELINE_SYMBOL_MEMCPY_KIND_FROM_HOST, stream
    );
}

void OptixComputePipeline::copyFromSymbolAsync(
    char const *symbolName, std::span<std::byte> destination, std::size_t offsetInBytes
) const {
    copyFromSymbolAsync(symbolName, destination, offsetInBytes, pImpl_->session.getStream());
}

void OptixComputePipeline::copyFromSymbolAsync(
    char const *symbolName, std::span<std::byte> destination, std::size_t offsetInBytes,
    cudaStream_t stream
) const {
    pImpl_->symbolMemcpyAsync(
        symbolName, static_cast<void *>(destination.data()), destination.size(), offsetInBytes,
        OPTIX_PIPELINE_SYMBOL_MEMCPY_KIND_TO_HOST, stream
    );
}
} // namespace flux
