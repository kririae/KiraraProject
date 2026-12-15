#pragma once

#include <cuda.h>
#include <optix_function_table.h>
#include <optix_types.h>

#include <cstddef>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN 1
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace flux::detail {
inline constexpr int optixComputePipelineAbiVersion{18001};
inline constexpr int optixRayQueryAbiVersion{19001};

struct OptixComputePipeline_t; // NOLINT(readability-identifier-naming)
using OptixComputePipelineHandle = OptixComputePipeline_t *;

struct OptixComputePipelineOptionsAbi {
    int maxRegisterCount{};
};
static_assert(sizeof(OptixComputePipelineOptionsAbi) == 4);

struct OptixComputePipelineLaunchParamsAbi {
    char const *functionName{};
    unsigned int gridDimX{};
    unsigned int gridDimY{};
    unsigned int gridDimZ{};
    unsigned int blockDimX{};
    unsigned int blockDimY{};
    unsigned int blockDimZ{};
    unsigned int sharedMemBytes{};
    unsigned int reserved{};
    CUstream stream{};
    void **kernelParams{};
    void **extra{};
};
static_assert(sizeof(OptixComputePipelineLaunchParamsAbi) == 64);
static_assert(offsetof(OptixComputePipelineLaunchParamsAbi, stream) == 0x28);
static_assert(offsetof(OptixComputePipelineLaunchParamsAbi, kernelParams) == 0x30);
static_assert(offsetof(OptixComputePipelineLaunchParamsAbi, extra) == 0x38);

struct OptixComputePipelineFunctionTable {
    OptixResult (*optixExtComputePipelineCreate)(
        OptixDeviceContext context, OptixComputePipelineHandle *pipeline, char const *input,
        std::size_t inputSize, OptixComputePipelineOptionsAbi const *options, char *logString,
        std::size_t *logStringSize
    ){};
    OptixResult (*optixComputePipelineDestroy)(OptixComputePipelineHandle pipeline){};
    OptixResult (*optixComputePipelineLaunch)(
        OptixComputePipelineHandle pipeline, OptixComputePipelineLaunchParamsAbi const *launchParams
    ){};
    OptixResult (*optixComputePipelineSymbolMemcpyAsync)(
        OptixComputePipelineHandle pipeline, char const *name, void *mem, std::size_t sizeInBytes,
        std::size_t offsetInBytes, OptixPipelineSymbolMemcpyKind kind, CUstream stream
    ){};
};
static_assert(sizeof(OptixComputePipelineFunctionTable) == 32);

struct OptixRayQueryFunctionTable {
    OptixResult (*optixRayQuerySetEnable)(OptixDeviceContext context, int enable){};
    OptixResult (*optixRayQueryGetEnable)(OptixDeviceContext context, unsigned int *enable){};
};
static_assert(sizeof(OptixRayQueryFunctionTable) == 16);

inline OptixComputePipelineFunctionTable computePipelineTable{};
inline OptixRayQueryFunctionTable rayQueryTable{};

struct RayQueryExtensionSupport {
    bool computePipeline{};
    bool rayQuery{};
    decltype(OptixFunctionTable::optixDeviceContextCreate) createRaygenContext{};
};

/// \brief Probes the optional OptiX entry points without replacing the SDK function table.
[[nodiscard]] inline RayQueryExtensionSupport
probeRayQueryExtensions(void *optixLibraryHandle) noexcept {
    if (!optixLibraryHandle) {
        computePipelineTable = {};
        rayQueryTable = {};
        return {};
    }

#ifdef _WIN32
    auto *symbol = reinterpret_cast<void *>(
        GetProcAddress(static_cast<HMODULE>(optixLibraryHandle), "optixQueryFunctionTable")
    );
#else
    void *symbol = dlsym(optixLibraryHandle, "optixQueryFunctionTable");
#endif
    if (!symbol) {
        computePipelineTable = {};
        rayQueryTable = {};
        return {};
    }

    auto *query = reinterpret_cast<OptixQueryFunctionTable_t *>(symbol);
    RayQueryExtensionSupport support{};

    OptixComputePipelineFunctionTable probedCompute{};
    if (query(
            optixComputePipelineAbiVersion, 0, nullptr, nullptr, &probedCompute,
            sizeof(probedCompute)
        ) == OPTIX_SUCCESS &&
        probedCompute.optixExtComputePipelineCreate && probedCompute.optixComputePipelineDestroy &&
        probedCompute.optixComputePipelineLaunch &&
        probedCompute.optixComputePipelineSymbolMemcpyAsync) {
        computePipelineTable = probedCompute;
        support.computePipeline = true;
    } else {
        computePipelineTable = {};
    }

    OptixRayQueryFunctionTable probedRayQuery{};
    if (query(
            optixRayQueryAbiVersion, 0, nullptr, nullptr, &probedRayQuery, sizeof(probedRayQuery)
        ) == OPTIX_SUCCESS &&
        probedRayQuery.optixRayQuerySetEnable && probedRayQuery.optixRayQueryGetEnable) {
        rayQueryTable = probedRayQuery;
        support.rayQuery = true;

        // The OptiX 9.1 context accepts queries in compute pipelines. Raygen also needs the
        // experimental context creation entry. All other calls use the SDK table.
        if constexpr (OPTIX_ABI_VERSION == 118 && sizeof(OptixFunctionTable) == 480) {
            OptixFunctionTable table{};
            if (query(122, 0, nullptr, nullptr, &table, sizeof(table)) == OPTIX_SUCCESS)
                support.createRaygenContext = table.optixDeviceContextCreate;
        }
    } else {
        rayQueryTable = {};
    }

    return support;
}

[[nodiscard]] inline OptixResult
optixRayQuerySetEnable(OptixDeviceContext context, int enable) noexcept {
    return rayQueryTable.optixRayQuerySetEnable(context, enable);
}

[[nodiscard]] inline OptixResult optixExtComputePipelineCreate(
    OptixDeviceContext context, OptixComputePipelineHandle *pipeline, char const *input,
    std::size_t inputSize, OptixComputePipelineOptionsAbi const *options, char *logString,
    std::size_t *logStringSize
) noexcept {
    return computePipelineTable.optixExtComputePipelineCreate(
        context, pipeline, input, inputSize, options, logString, logStringSize
    );
}

[[nodiscard]] inline OptixResult
optixComputePipelineDestroy(OptixComputePipelineHandle pipeline) noexcept {
    return computePipelineTable.optixComputePipelineDestroy(pipeline);
}

[[nodiscard]] inline OptixResult optixComputePipelineLaunch(
    OptixComputePipelineHandle pipeline, OptixComputePipelineLaunchParamsAbi const *launchParams
) noexcept {
    return computePipelineTable.optixComputePipelineLaunch(pipeline, launchParams);
}

[[nodiscard]] inline OptixResult optixComputePipelineSymbolMemcpyAsync(
    OptixComputePipelineHandle pipeline, char const *name, void *mem, std::size_t sizeInBytes,
    std::size_t offsetInBytes, OptixPipelineSymbolMemcpyKind kind, CUstream stream
) noexcept {
    return computePipelineTable.optixComputePipelineSymbolMemcpyAsync(
        pipeline, name, mem, sizeInBytes, offsetInBytes, kind, stream
    );
}
} // namespace flux::detail
