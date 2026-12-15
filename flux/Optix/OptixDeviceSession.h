#pragma once

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <optix_types.h>

#include <cstdint>

#include "flux/Core/Object.h"

namespace flux {
/// \brief The CUDA device, stream, and OptiX device context that resources use.
///
/// Rendering again after a CUDA failure takes a new session.
///
/// Never changes the calling thread's current context. A resource that uses the stream must be
/// destroyed before the session, with \c getPrimaryContext() current.
class OptixDeviceSession final : private Noncopyable {
public:
    /// \brief Opens a session on CUDA device \p deviceOrdinal.
    /// \throw kira::Anyhow If:
    /// - \p deviceOrdinal is outside [0, device count), or
    /// - CUDA or OptiX fails.
    explicit OptixDeviceSession(int deviceOrdinal);

    /// \brief Waits for the work queued on the stream, then closes the session.
    ~OptixDeviceSession();

    /// \brief Returns the owned OptiX device context.
    [[nodiscard]] OptixDeviceContext get() const noexcept { return context_; }

    /// \brief Returns the stream used by every dependent resource.
    [[nodiscard]] cudaStream_t getStream() const noexcept { return stream_; }

    /// \brief Returns the private pool for this session's device buffers.
    [[nodiscard]] cudaMemPool_t getMemoryPool() const noexcept { return memoryPool_; }

    /// \brief Returns the estimated number of megakernel threads the device keeps resident.
    [[nodiscard]] std::uint32_t getEstimatedResidentThreads() const noexcept {
        return estimatedResidentThreads_;
    }

    /// \brief Returns the retained primary context of the device.
    [[nodiscard]] CUcontext getPrimaryContext() const noexcept { return primaryContext_; }

    /// \brief Returns whether OptiX compute pipelines are available.
    [[nodiscard]] bool supportsComputePipeline() const noexcept {
        return computePipelineSupported_;
    }

    /// \brief Returns whether the ray query extension is enabled on the device context.
    [[nodiscard]] bool supportsRayQuery() const noexcept { return rayQuerySupported_; }

    /// \brief Returns whether the device context supports ray queries in ray generation programs.
    [[nodiscard]] bool supportsRayQueryInRaygen() const noexcept { return rayQueryInRaygen_; }

private:
    struct EmptyState {};

    explicit OptixDeviceSession(EmptyState) noexcept {}

    /// Null, or the primary context of \c device_ with one reference held by this session.
    CUcontext primaryContext_{};
    CUdevice device_{};

    /// Null, or a non-blocking stream in \c primaryContext_.
    cudaStream_t stream_{};
    cudaMemPool_t memoryPool_{};

    /// Null, or an OptiX device context in \c primaryContext_ that reports through the FLux log.
    OptixDeviceContext context_{};
    std::uint32_t estimatedResidentThreads_{};
    bool computePipelineSupported_{};
    bool rayQuerySupported_{};
    bool rayQueryInRaygen_{};
};
} // namespace flux
