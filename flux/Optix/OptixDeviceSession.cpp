#include "flux/Optix/OptixDeviceSession.h"

#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#include <algorithm>
#include <limits>
#include <mutex>
#include <string_view>

#include "flux/Core/Logging.h"
#include "flux/Optix/CudaUtils.h"
#include "flux/Optix/OptixMegaKernelModule.h"
#include "flux/Optix/OptixRayQueryStubs.h"
#include "flux/Optix/OptixUtils.h"
#include "kira/Anyhow.h"

namespace flux {
namespace {
/// \brief Initializes the official OptiX table and probes ray-query extensions once per process.
[[nodiscard]] detail::RayQueryExtensionSupport initOptixOnce() {
    static std::once_flag onceFlag;
    static OptixResult initResult{OPTIX_SUCCESS};
    static detail::RayQueryExtensionSupport extensionSupport{};
    std::call_once(onceFlag, [] {
        void *libraryHandle{nullptr};
        initResult = optixInitWithHandle(&libraryHandle);
        if (initResult == OPTIX_SUCCESS)
            extensionSupport = detail::probeRayQueryExtensions(libraryHandle);
    });
    optixCheck(initResult);
    return extensionSupport;
}

[[nodiscard]] bool enableRayQuery(OptixDeviceContext context) {
    auto const result = detail::optixRayQuerySetEnable(context, 1);
    if (result == OPTIX_ERROR_NOT_SUPPORTED || result == OPTIX_ERROR_UNSUPPORTED_ABI_VERSION)
        return false;
    optixCheck(result);
    return true;
}

[[nodiscard]] OptixDeviceContext
tryCreateRaygenContext(detail::RayQueryExtensionSupport const &support) {
    if (!support.createRaygenContext)
        return nullptr;

    OptixDeviceContextOptions options{};
    OptixDeviceContext context{};
    auto result = support.createRaygenContext(nullptr, &options, &context);
    if (result == OPTIX_SUCCESS) {
        result = detail::optixRayQuerySetEnable(context, 1);
        if (result == OPTIX_SUCCESS)
            return context;
        optixCheck(optixDeviceContextDestroy(context));
    }
    LogDebug("OptixDeviceSession: raygen queries unavailable ({})", optixGetErrorName(result));
    return nullptr;
}

/// \brief Estimates how many megakernel threads \p properties keeps resident.
[[nodiscard]] std::uint32_t estimateResidentThreads(cudaDeviceProp const &properties) noexcept {
    auto const perSM = std::min(
        properties.maxThreadsPerMultiProcessor,
        static_cast<int>(properties.regsPerMultiprocessor / megakernelMaxRegisterCount)
    );
    return static_cast<std::uint32_t>(properties.multiProcessorCount) *
           static_cast<std::uint32_t>(std::max(perSM, 1));
}
} // namespace

OptixDeviceSession::OptixDeviceSession(int deviceOrdinal) : OptixDeviceSession(EmptyState{}) {
    cuCheck(cuInit(0));
    int deviceCount = 0;
    cuCheck(cuDeviceGetCount(&deviceCount));
    if (deviceCount == 0)
        throw kira::Anyhow("OptixDeviceSession: no CUDA device is available");
    if (deviceOrdinal < 0 || deviceOrdinal >= deviceCount)
        throw kira::Anyhow(
            "OptixDeviceSession: CUDA device {} is outside [0, {})", deviceOrdinal, deviceCount
        );

    CUdevice device{};
    cuCheck(cuDeviceGet(&device, deviceOrdinal));
    cuCheck(cuDevicePrimaryCtxRetain(&primaryContext_, device));
    device_ = device;

    CudaContextGuard const guard(primaryContext_);
    cudaDeviceProp deviceProperties{};
    cudaCheck(cudaGetDeviceProperties(&deviceProperties, deviceOrdinal));
    LogInfo(
        "OptixDeviceSession: using CUDA device {} ('{}')", deviceOrdinal, deviceProperties.name
    );
    estimatedResidentThreads_ = estimateResidentThreads(deviceProperties);
    cudaCheck(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));

    cudaMemPoolProps props{};
    props.allocType = cudaMemAllocationTypePinned;
    props.location = {cudaMemLocationTypeDevice, deviceOrdinal};
    cudaCheck(cudaMemPoolCreate(&memoryPool_, &props));
    std::uint64_t threshold{std::numeric_limits<std::uint64_t>::max()};
    cudaCheck(cudaMemPoolSetAttribute(memoryPool_, cudaMemPoolAttrReleaseThreshold, &threshold));

    auto const support = initOptixOnce();
    computePipelineSupported_ = support.computePipeline;

    context_ = tryCreateRaygenContext(support);
    if (context_) {
        rayQuerySupported_ = true;
        rayQueryInRaygen_ = true;
    } else {
        OptixDeviceContextOptions options{};
        optixCheck(optixDeviceContextCreate(nullptr, &options, &context_));
        if (support.rayQuery)
            rayQuerySupported_ = enableRayQuery(context_);
    }

    optixCheck(optixDeviceContextSetLogCallback(
        context_, +[](unsigned int level, char const *tag, char const *message, void *) {
        auto text = std::string_view{message};
        while (text.ends_with('\n'))
            text.remove_suffix(1);
        if (text.empty())
            return;

        // A failed build call returns its compiler errors through its log buffer, and the
        // exception it raises carries them, so logging them here would report them twice.
        // Compiler warnings reach only this callback: a successful build discards the buffer.
        if (level <= 2 && std::string_view{tag} == "COMPILER")
            return;

        switch (level) {
        case 1:
        case 2: LogError("OptiX [{}]: {}", tag, text); break;
        case 3: LogWarn("OptiX [{}]: {}", tag, text); break;
        default: LogDebug("OptiX [{}]: {}", tag, text); break;
        }
    }, nullptr, 4
    ));
}

OptixDeviceSession::~OptixDeviceSession() {
    if (!primaryContext_)
        return;

    {
        CudaContextGuard const guard(primaryContext_, std::nothrow);
        if (stream_)
            cudaCheck<false>(cudaStreamSynchronize(stream_));
        if (context_)
            optixCheck<false>(optixDeviceContextDestroy(context_));
        if (memoryPool_)
            cudaCheck<false>(cudaMemPoolDestroy(memoryPool_));
        if (stream_)
            cudaCheck<false>(cudaStreamDestroy(stream_));
    }
    cuCheck<false>(cuDevicePrimaryCtxRelease(device_));
}
} // namespace flux
