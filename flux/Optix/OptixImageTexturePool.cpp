#include "flux/Optix/OptixImageTexturePool.h"

#include <cstddef>
#include <cstdint>
#include <unordered_set>
#include <utility>
#include <vector>

#include "flux/Optix/OptixUtils.h"
#include "flux/Scene/Context.h"
#include "flux/Scene/ImageAsset.h"
#include "flux/Scene/Udim.h"
#include "flux/Shading/Texture.h"
#include "kira/SmallVector.h"

namespace flux {
struct OptixImageTexturePool::ZeroSentinel final : private Noncopyable {
    cudaMipmappedArray_t array{};
    CudaTextureObject texture;

    ZeroSentinel() = default;
    ~ZeroSentinel() {
        texture = {};
        if (array)
            cudaCheck<false>(cudaFreeMipmappedArray(array));
    }
};

OptixImageTexturePool::~OptixImageTexturePool() {
    if (!textureObjects_.empty())
        deletionQueue_.deleteLater(
            std::make_shared<std::vector<CudaTextureObject>>(std::move(textureObjects_))
        );
    if (zeroSentinel_)
        deletionQueue_.deleteLater(std::move(zeroSentinel_));
}

cudaTextureObject_t OptixImageTexturePool::getOrCreateZeroSentinel() {
    if (zeroSentinel_)
        return zeroSentinel_->texture.get();

    auto sentinel = std::make_shared<ZeroSentinel>();
    auto const channelDesc = cudaCreateChannelDesc(8, 0, 0, 0, cudaChannelFormatKindUnsigned);
    cudaCheck(cudaMallocMipmappedArray(&sentinel->array, &channelDesc, cudaExtent{1, 1, 0}, 1));

    cudaArray_t level0{};
    cudaCheck(cudaGetMipmappedArrayLevel(&level0, sentinel->array, 0));
    auto const zeroByte = std::make_shared<unsigned char>(0);
    cudaCheck(cudaMemcpy2DToArrayAsync(
        level0, 0, 0, zeroByte.get(), 1, 1, 1, cudaMemcpyHostToDevice, deletionQueue_.getStream()
    ));
    deletionQueue_.deleteLater(std::move(zeroByte));

    auto const image = OptixImage{
        .array = sentinel->array,
        .componentType = ImageComponentType::UNorm8,
        .colorSpace = ImageColorSpace::Linear,
        .numLevels = 1,
        .componentCount = 1,
    };
    sentinel->texture = createTextureObject(
        image, {ImageTextureAddressMode::Clamp, ImageTextureAddressMode::Clamp},
        ImageTextureFilterMode::Point
    );
    auto const handle = sentinel->texture.get();
    zeroSentinel_ = std::move(sentinel);
    return handle;
}

void OptixImageTexturePool::sync(Context const &context) {
    // Queued launches may still sample the old texture objects.
    if (!textureObjects_.empty())
        deletionQueue_.deleteLater(
            std::make_shared<std::vector<CudaTextureObject>>(std::move(textureObjects_))
        );

    auto const textures = context.getObjects<ImageTexture>();
    std::unordered_set<std::size_t> live;
    kira::SmallVector<Ref<ImageAsset const>> added;
    auto const registerAsset = [&](Ref<ImageAsset const> const &asset) {
        if (live.insert(asset->getId()).second && !imagePool_.contains(asset->getId()))
            added.push_back(asset);
    };

    auto totalTiles = std::size_t{};
    for (auto const &texture : textures) {
        auto const tiles = texture->getTiles();
        if (tiles.empty()) {
            registerAsset(texture->getImageAsset());
            continue;
        }
        totalTiles += tiles.size();
        for (auto const &tile : tiles)
            registerAsset(tile.asset);
    }

    std::vector<std::size_t> removed;
    for (auto const id : imagePool_.getIds())
        if (!live.contains(id))
            removed.push_back(id);
    imagePool_.remove(removed);
    imagePool_.add({added.data(), added.size()});

    auto const makeEntry =
        [&](ImageAsset const &asset, ImageTextureAddressModes const &addressModes,
            ImageTextureFilterMode filterMode, ImageComponentMapping componentMapping,
            Vec4f const &scale, Vec4f const &bias) -> OptixImageTexture {
        auto const image = imagePool_.getImpl(asset.getId());
        auto const filtered =
            textureObjects_.emplace_back(createTextureObject(image, addressModes, filterMode))
                .get();
        auto point = filtered;
        if (filterMode != ImageTextureFilterMode::Point)
            point = textureObjects_
                        .emplace_back(
                            createTextureObject(image, addressModes, ImageTextureFilterMode::Point)
                        )
                        .get();
        return {
            .texture = filtered,
            .pointTexture = point,
            .componentMapping = componentMapping,
            .componentCount = image.componentCount,
            .udimSlotCount = 0,
            .udimSlotOffset = 0,
            .scale = {scale.x(), scale.y(), scale.z(), scale.w()},
            .bias = {bias.x(), bias.y(), bias.z(), bias.w()},
        };
    };

    // Layout of hostImageTextures:
    // - [0, indexLimit): primary texture entries (single images or UDIM headers with udimSlotCount)
    // - [zeroTileIndex]: one shared zero-scaled sentinel entry, present when totalTiles > 0
    // - [zeroTileIndex + 1, ...): concrete per-tile entries indexed by hostUdimTileIndices
    //
    // Invariant: hostUdimTileIndices[0] == zeroTileIndex and every UDIM header has
    // udimSlotOffset >= 1.
    auto const hasUdim = totalTiles > 0U;
    auto const extraEntries = totalTiles + (hasUdim ? 1U : 0U);
    textureObjects_.reserve(2 * (textures.size() + extraEntries));
    std::vector<OptixImageTexture> hostImageTextures(context.getIndexLimit<ImageTexture>());
    hostImageTextures.reserve(hostImageTextures.size() + extraEntries);
    std::vector<unsigned int> hostUdimTileIndices;
    auto zeroTileIndex = 0U;
    if (hasUdim) {
        auto const zeroHandle = getOrCreateZeroSentinel();
        zeroTileIndex = static_cast<unsigned int>(hostImageTextures.size());
        hostImageTextures.push_back({
            .texture = zeroHandle,
            .pointTexture = zeroHandle,
            .componentMapping = {},
            .componentCount = 1,
            .udimSlotCount = 0,
            .udimSlotOffset = 0,
            .scale = {0.0F, 0.0F, 0.0F, 0.0F},
            .bias = {0.0F, 0.0F, 0.0F, 0.0F},
        });
        hostUdimTileIndices.push_back(zeroTileIndex);
    }

    for (auto const &texture : textures) {
        auto const index = context.getIndex<ImageTexture>(texture->getContextId());
        auto const &addressModes = texture->getAddressModes();
        auto const filterMode = texture->getFilterMode();
        auto const &scale = texture->getScale();
        auto const &bias = texture->getBias();
        auto const tiles = texture->getTiles();
        if (tiles.empty()) {
            hostImageTextures[index] = makeEntry(
                *texture->getImageAsset(), addressModes, filterMode, texture->getComponentMapping(),
                scale, bias
            );
            continue;
        }

        auto const slotOffset = static_cast<unsigned int>(hostUdimTileIndices.size());
        auto const slotCount = tiles.back().tileId - udimMinTileId + 1U;
        hostUdimTileIndices.resize(hostUdimTileIndices.size() + slotCount, zeroTileIndex);
        for (auto const &tile : tiles) {
            auto const tileIndex = static_cast<unsigned int>(hostImageTextures.size());
            hostImageTextures.push_back(makeEntry(
                *tile.asset, addressModes, filterMode, texture->getComponentMapping(*tile.asset),
                scale, bias
            ));
            hostUdimTileIndices[slotOffset + (tile.tileId - udimMinTileId)] = tileIndex;
        }
        hostImageTextures[index] = {
            .texture = {},
            .pointTexture = {},
            .componentMapping = {},
            .componentCount = 0,
            .udimSlotCount = static_cast<unsigned short>(slotCount),
            .udimSlotOffset = slotOffset,
            .scale = {},
            .bias = {},
        };
    }

    imageTextures_.copyFromHost(
        {hostImageTextures.data(), hostImageTextures.size()}, deletionQueue_
    );
    udimTileIndices_.copyFromHost(
        {hostUdimTileIndices.data(), hostUdimTileIndices.size()}, deletionQueue_
    );
}
} // namespace flux
