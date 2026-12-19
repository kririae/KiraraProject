#pragma once

#include <cuda_runtime_api.h>

#include <memory>
#include <vector>

#include "flux/Core/Object.h"
#include "flux/Optix/DeletionQueue.h"
#include "flux/Optix/DeviceBuffer.h"
#include "flux/Optix/OptixImagePool.h"
#include "flux/Optix/OptixImageTexture.h"
#include "flux/Optix/OptixTextureObject.h"

namespace flux {
class Context;

/// \brief Device image texture table and backing CUDA images for OptiX.
///
/// Images are memoized by \c ImageAsset ID. Texture objects and device lookup tables are rebuilt
/// on each \c sync. Mutation is single-threaded.
class OptixImageTexturePool final : private Noncopyable {
public:
    OptixImageTexturePool(DeletionQueue &deletionQueue, cudaMemPool_t memoryPool) noexcept
        : deletionQueue_{deletionQueue}, imagePool_{deletionQueue},
          imageTextures_{deletionQueue.getStream(), memoryPool},
          udimTileIndices_{deletionQueue.getStream(), memoryPool} {}

    ~OptixImageTexturePool();

    /// \brief Synchronizes live image assets and rebuilds the device texture and UDIM tables.
    void sync(Context const &context);

    /// \brief Returns the device view of the synced texture tables.
    [[nodiscard]] OptixImageTextureTable getImpl() const noexcept {
        return {
            .textures = imageTextures_.data(),
            .udimTileIndices = udimTileIndices_.data(),
        };
    }

private:
    struct ZeroSentinel;

    /// \brief Lazily creates a private 1x1 zero-valued CUDA texture for missing UDIM slots.
    [[nodiscard]] cudaTextureObject_t getOrCreateZeroSentinel();

    DeletionQueue &deletionQueue_;
    OptixImagePool imagePool_;
    std::shared_ptr<ZeroSentinel const> zeroSentinel_;

    /// Texture objects of the current table, declared after \c imagePool_ to destroy before the
    /// CUDA arrays they sample.
    std::vector<CudaTextureObject> textureObjects_;
    DeviceBuffer<OptixImageTexture> imageTextures_;
    DeviceBuffer<unsigned int> udimTileIndices_;
};
} // namespace flux
