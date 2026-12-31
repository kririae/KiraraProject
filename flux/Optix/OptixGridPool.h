#pragma once

#include <cuda_runtime_api.h>
#include <nanovdb/NanoVDB.h>

#include <cstddef>
#include <unordered_map>

#include "flux/Core/Object.h"
#include "flux/Optix/CudaUtils.h"
#include "flux/Optix/DeviceBuffer.h"

namespace flux {
class Context;

/// \brief Device grids of grid assets, by GridAsset ID.
///
/// A grid asset is immutable and an ID never repeats, so an entry stays valid until it is removed.
/// Work is ordered on one CUDA stream. Mutation is single-threaded, so callers provide external
/// synchronization.
class OptixGridPool final : private Noncopyable, private CudaStreamMixin {
public:
    OptixGridPool(cudaStream_t stream, cudaMemPool_t pool) noexcept
        : CudaStreamMixin(stream), pool_(pool) {}

    /// \brief Makes the pool hold exactly the grids of the live volumes.
    /// \throw kira::Anyhow If CUDA fails.
    void sync(Context const &context);

    /// \brief Returns the device address of the grid for asset \p id.
    /// \throw std::out_of_range If the grid is absent.
    [[nodiscard]] nanovdb::GridData const *getGridData(std::size_t id) const;

private:
    cudaMemPool_t pool_;
    std::unordered_map<std::size_t, DeviceBuffer<std::byte>> entries_;
};
} // namespace flux
