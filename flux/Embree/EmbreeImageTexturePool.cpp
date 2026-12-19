#include "flux/Embree/EmbreeImageTexturePool.h"

#include <OpenImageIO/texture.h>

#include <cmath>
#include <utility>

#include "flux/Core/RayFootprint.h"
#include "flux/Scene/Context.h"
#include "flux/Scene/ImageAssetPImpl.h"
#include "flux/Scene/Udim.h"
#include "flux/Shading/Texture.h"

namespace flux {
namespace {
constexpr auto udimMissingTile = ~std::uint32_t{};
} // namespace

struct EmbreeImageTexturePool::Entry {
    Ref<ImageAsset const> asset;
    OIIO::TextureOpt options;
    std::uint8_t sampleComponentCount{};
    std::uint8_t orientation{};
    std::uint16_t udimSlotCount{};
    std::uint32_t udimSlotOffset{};
    ImageComponentMapping componentMapping;
    Vec4f scale;
    Vec4f bias;

    /// \brief Returns the value of \p texel.
    [[nodiscard]] Vec4f apply(Vec4f const &texel) const noexcept {
        auto const mapped =
            componentMapping.apply<Vec4f>(texel.x(), texel.y(), texel.z(), texel.w());
        return mapped * scale + bias;
    }
};

EmbreeImageTexturePool::EmbreeImageTexturePool() = default;
EmbreeImageTexturePool::~EmbreeImageTexturePool() = default;

void EmbreeImageTexturePool::build(Context const &context) {
    auto const textures = context.getObjects<ImageTexture>();
    auto const addressMode = [](ImageTextureAddressMode mode) {
        switch (mode) {
        case ImageTextureAddressMode::Wrap: return OIIO::Tex::Wrap::Periodic;
        case ImageTextureAddressMode::Clamp: return OIIO::Tex::Wrap::Clamp;
        case ImageTextureAddressMode::Mirror: return OIIO::Tex::Wrap::Mirror;
        case ImageTextureAddressMode::Border: return OIIO::Tex::Wrap::Black;
        }
        KIRA_UNREACHABLE();
    };

    auto const makeEntry =
        [&](Ref<ImageAsset const> const &asset, ImageTextureAddressModes const &addressModes,
            ImageTextureFilterMode filterMode, ImageComponentMapping componentMapping,
            Vec4f const &scale, Vec4f const &bias) -> Entry {
        auto options = OIIO::TextureOpt{};
        auto const [sMode, tMode] = transposesAxes(asset->pImpl_->orientation)
                                        ? std::pair{addressModes[1], addressModes[0]}
                                        : std::pair{addressModes[0], addressModes[1]};
        options.swrap = addressMode(sMode);
        options.twrap = addressMode(tMode);
        options.mipmode = OIIO::Tex::MipMode::Aniso;
        options.anisotropic = RayFootprint::maxAnisotropy;
        options.interpmode = filterMode == ImageTextureFilterMode::Linear
                                 ? OIIO::Tex::InterpMode::Bilinear
                                 : OIIO::Tex::InterpMode::Closest;
        // OIIO converts color components before filtering.
        options.colortransformid = asset->pImpl_->colorTransformId;

        auto sampleComponentCount = asset->pImpl_->fileComponentCount;
        // Request RGBA for RGB images so OIIO filters the added alpha. Border
        // mode blends it with zero outside the image.
        if (sampleComponentCount == 3) {
            options.fill = 1.0F;
            sampleComponentCount = 4;
        }

        return {
            .asset = asset,
            .options = options,
            .sampleComponentCount = sampleComponentCount,
            .orientation = asset->pImpl_->orientation,
            .udimSlotCount = 0,
            .udimSlotOffset = 0,
            .componentMapping = componentMapping,
            .scale = scale,
            .bias = bias,
        };
    };

    auto totalTiles = std::size_t{};
    for (auto const &texture : textures)
        totalTiles += texture->getTiles().size();

    // Single images occupy [0, indexLimit). UDIM headers live in that same range with
    // udimSlotCount > 0 and index into udimTileIndices_, whose entries point to concrete per-tile
    // entries appended after indexLimit or hold udimMissingTile for absent tiles.
    textures_.clear();
    udimTileIndices_.clear();
    textures_.reserve(context.getIndexLimit<ImageTexture>() + totalTiles);
    textures_.resize(context.getIndexLimit<ImageTexture>());

    for (auto const &texture : textures) {
        auto const index = context.getIndex<ImageTexture>(texture->getContextId());
        auto const &addressModes = texture->getAddressModes();
        auto const filterMode = texture->getFilterMode();
        auto const &scale = texture->getScale();
        auto const &bias = texture->getBias();
        auto const tiles = texture->getTiles();
        if (tiles.empty()) {
            textures_[index] = makeEntry(
                texture->getImageAsset(), addressModes, filterMode, texture->getComponentMapping(),
                scale, bias
            );
            continue;
        }

        auto const slotOffset = static_cast<std::uint32_t>(udimTileIndices_.size());
        auto const slotCount = tiles.back().tileId - udimMinTileId + 1U;
        udimTileIndices_.resize(udimTileIndices_.size() + slotCount, udimMissingTile);
        for (auto const &tile : tiles) {
            auto const tileIndex = static_cast<std::uint32_t>(textures_.size());
            textures_.push_back(makeEntry(
                tile.asset, addressModes, filterMode, texture->getComponentMapping(*tile.asset),
                scale, bias
            ));
            udimTileIndices_[slotOffset + (tile.tileId - udimMinTileId)] = tileIndex;
        }
        textures_[index] = {
            .asset = {},
            .options = {},
            .sampleComponentCount = 0,
            .orientation = 1,
            .udimSlotCount = static_cast<std::uint16_t>(slotCount),
            .udimSlotOffset = slotOffset,
            .componentMapping = {},
            .scale = {},
            .bias = {},
        };
    }
}

void EmbreeImageTexturePool::clear() noexcept {
    textures_.clear();
    udimTileIndices_.clear();
}

Vec4f EmbreeImageTexturePool::Impl::eval4f(
    std::uint32_t index, Vec2f uv, Vec2f duvdx, Vec2f duvdy
) const noexcept {
    return eval4f(index, uv, duvdx, duvdy, false);
}

Vec4f EmbreeImageTexturePool::Impl::evalPoint4f(std::uint32_t index, Vec2f uv) const noexcept {
    return eval4f(index, uv, {}, {}, true);
}

EmbreeImageTexturePool::Entry const *
EmbreeImageTexturePool::Impl::findTexture(std::uint32_t index, Vec2f &uv) const noexcept {
    auto const &entry = textures[index];
    if (entry.udimSlotCount == 0U)
        return &entry;

    auto const fx = std::floor(uv.x());
    auto const fy = std::floor(uv.y());
    // Negated comparisons also reject NaN and guard the float-to-uint32 conversion below.
    if (!(fx >= 0.0F && fx < static_cast<float>(udimColumns)) ||
        !(fy >= 0.0F && fy < static_cast<float>(udimRows)))
        return nullptr;

    auto const slot = static_cast<std::uint32_t>(fy) * udimColumns + static_cast<std::uint32_t>(fx);
    if (slot >= entry.udimSlotCount)
        return nullptr;

    auto const tileIndex = udimTileIndices[entry.udimSlotOffset + slot];
    if (tileIndex == udimMissingTile)
        return nullptr;

    uv.x() -= fx;
    uv.y() -= fy;
    return &textures[tileIndex];
}

Vec4f EmbreeImageTexturePool::Impl::eval4f(
    std::uint32_t index, Vec2f uv, Vec2f duvdx, Vec2f duvdy, bool point
) const noexcept {
    auto const *texture = findTexture(index, uv);
    if (!texture)
        return Vec4f{};

    // Map oriented FLux UVs to the file coordinates used by OIIO.
    auto const orientGradient = [&](Vec2f &gradient) {
        switch (texture->orientation) {
        case 1: break;
        case 2: gradient.x() = -gradient.x(); break;
        case 3: gradient = -gradient; break;
        case 4: gradient.y() = -gradient.y(); break;
        case 5: gradient = Vec2f{-gradient.y(), -gradient.x()}; break;
        case 6: gradient = Vec2f{-gradient.y(), gradient.x()}; break;
        case 7: std::swap(gradient.x(), gradient.y()); break;
        case 8: gradient = Vec2f{gradient.y(), -gradient.x()}; break;
        default: KIRA_UNREACHABLE();
        }
    };
    switch (texture->orientation) {
    case 1: break;
    case 2: uv.x() = 1.0F - uv.x(); break;
    case 3: uv = Vec2f{1.0F - uv.x(), 1.0F - uv.y()}; break;
    case 4: uv.y() = 1.0F - uv.y(); break;
    case 5: uv = Vec2f{1.0F - uv.y(), 1.0F - uv.x()}; break;
    case 6: uv = Vec2f{1.0F - uv.y(), uv.x()}; break;
    case 7: std::swap(uv.x(), uv.y()); break;
    case 8: uv = Vec2f{uv.y(), 1.0F - uv.x()}; break;
    default: KIRA_UNREACHABLE();
    }
    orientGradient(duvdx);
    orientGradient(duvdy);

    auto options = texture->options;
    if (point)
        options.interpmode = OIIO::Tex::InterpMode::Closest;
    auto const sampled = texture->asset->pImpl_->sample(
        std::move(options), uv, duvdx, duvdy, texture->sampleComponentCount
    );
    return texture->apply(sampled);
}
} // namespace flux
