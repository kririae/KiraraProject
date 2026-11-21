#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "flux/Core/Object.h"

namespace flux {
class OptixDeviceSession;

/// \brief Options that specialize an \c OptixComputePipeline.
struct OptixComputePipelineSpec {
    /// Maximum registers per thread. Zero uses the driver default, and nonzero values must be at
    /// least 32.
    int maxRegisterCount{};

    [[nodiscard]] bool operator==(OptixComputePipelineSpec const &) const = default;
};

/// \brief Owns a compiled OptiX compute pipeline and launches its CUDA kernels.
///
/// Public operations do not need a current CUDA context.
/// They leave the current CUDA context of the calling thread unchanged.
///
/// \warning Destroy the pipeline before its session, and synchronize any work launched on streams
/// other than \c session.getStream() before destruction.
class OptixComputePipeline final : private Noncopyable {
public:
    /// \brief Compiles \p ir into a compute pipeline on \p session.
    ///
    /// \throw std::invalid_argument If \p ir is empty, or \c spec.maxRegisterCount is negative or
    /// in \c [1, 31].
    /// \throw kira::Anyhow If \p session lacks compute-pipeline support or OptiX rejects \p ir.
    OptixComputePipeline(
        OptixDeviceSession const &session, std::span<char const> ir,
        OptixComputePipelineSpec spec = {}
    );

    ~OptixComputePipeline();

    /// \brief Launches \p functionName on the stream of the session.
    ///
    /// An empty grid returns without launching.
    ///
    /// \throw std::invalid_argument If \p functionName is null or empty.
    /// \throw kira::Anyhow If OptiX rejects the launch.
    void launch(
        char const *functionName, dim3 grid, dim3 block, std::span<void *const> kernelArgs = {},
        std::uint32_t sharedMemoryBytes = 0
    ) const;

    /// \brief Launches \p functionName on \p stream.
    ///
    /// An empty grid returns without launching.
    ///
    /// \throw std::invalid_argument If \p functionName is null or empty.
    /// \throw kira::Anyhow If OptiX rejects the launch.
    void launch(
        char const *functionName, dim3 grid, dim3 block, std::span<void *const> kernelArgs,
        std::uint32_t sharedMemoryBytes, cudaStream_t stream
    ) const;

    /// \brief Copies \p source into device symbol \p symbolName on the stream of the session.
    ///
    /// An empty \p source returns without copying.
    ///
    /// \pre \p source remains valid until the stream of the session finishes the copy.
    /// \throw std::invalid_argument If \p symbolName is null or empty.
    /// \throw kira::Anyhow If OptiX rejects the copy.
    void copyToSymbolAsync(
        char const *symbolName, std::span<std::byte const> source, std::size_t offsetInBytes = 0
    ) const;

    /// \brief Copies \p source into device symbol \p symbolName on \p stream.
    ///
    /// An empty \p source returns without copying.
    ///
    /// \pre \p source remains valid until \p stream finishes the copy.
    /// \throw std::invalid_argument If \p symbolName is null or empty.
    /// \throw kira::Anyhow If OptiX rejects the copy.
    void copyToSymbolAsync(
        char const *symbolName, std::span<std::byte const> source, std::size_t offsetInBytes,
        cudaStream_t stream
    ) const;

    /// \brief Copies from device symbol \p symbolName into \p destination on the stream of the
    /// session.
    ///
    /// An empty \p destination returns without copying.
    ///
    /// \pre \p destination remains valid until the stream of the session finishes the copy.
    /// \throw std::invalid_argument If \p symbolName is null or empty.
    /// \throw kira::Anyhow If OptiX rejects the copy.
    void copyFromSymbolAsync(
        char const *symbolName, std::span<std::byte> destination, std::size_t offsetInBytes = 0
    ) const;

    /// \brief Copies from device symbol \p symbolName into \p destination on \p stream.
    ///
    /// An empty \p destination returns without copying.
    ///
    /// \pre \p destination remains valid until \p stream finishes the copy.
    /// \throw std::invalid_argument If \p symbolName is null or empty.
    /// \throw kira::Anyhow If OptiX rejects the copy.
    void copyFromSymbolAsync(
        char const *symbolName, std::span<std::byte> destination, std::size_t offsetInBytes,
        cudaStream_t stream
    ) const;

private:
    struct pImpl;
    std::unique_ptr<pImpl> pImpl_;
};
} // namespace flux
