#pragma once

/// \file flux/Optix/OptixImageTexture.cuh
/// \brief The device sampling of image textures.
///
/// Includes only headers that NVRTC compiles: no kira and no standard library header.

#include "flux/Optix/OptixImageTexture.h"
#include "flux/Scene/Udim.h"

namespace flux {
__device__ inline float4
OptixImageTexture::sample(float2 uv, float2 duvdx, float2 duvdy) const noexcept {
    return tex2DGrad<float4>(texture, uv.x, uv.y, duvdx, duvdy);
}

__device__ inline float4 OptixImageTexture::samplePoint(float2 uv) const noexcept {
    auto value = float4{};
    if (componentCount == 1) {
        value.x = tex2D<float>(pointTexture, uv.x, uv.y);
    } else if (componentCount == 2) {
        auto const stored = tex2D<float2>(pointTexture, uv.x, uv.y);
        value.x = stored.x;
        value.y = stored.y;
    } else {
        value = tex2D<float4>(pointTexture, uv.x, uv.y);
    }
    return value;
}

namespace detail {
/// \brief Resolves \p index to a concrete texture and translates \p uv into [0, 1) tile
/// coordinates for UDIM entries.
///
/// Single-image entries have \c udimSlotCount == 0 and return directly. UDIM entries map
/// \c (floor(u), floor(v)) into the flat Mari grid (10 columns by 900 rows, tiles 1001..9999).
/// Unordered float comparisons evaluate to false on NaN and infinity, selecting global slot 0
/// (the shared zero-scaled sentinel) without branching.
[[nodiscard]] __device__ inline OptixImageTexture const &
resolveTexture(OptixImageTextureTable const &table, unsigned int index, float2 &uv) noexcept {
    auto const slotCount = static_cast<unsigned int>(table.textures[index].udimSlotCount);
    if (slotCount != 0U) {
        auto const tx = __float2int_rd(uv.x);
        auto const ty = __float2int_rd(uv.y);
        auto const slot =
            static_cast<unsigned int>(ty) * udimColumns + static_cast<unsigned int>(tx);
        auto const valid = (uv.x >= 0.0F) & (uv.x < static_cast<float>(udimColumns)) &
                           (uv.y >= 0.0F) & (uv.y < static_cast<float>(udimRows)) &
                           (slot < slotCount);
        uv.x -= static_cast<float>(tx);
        uv.y -= static_cast<float>(ty);
        auto const slotOffset = table.textures[index].udimSlotOffset;
        auto const tableSlot = valid ? (slotOffset + slot) : 0U;
        index = table.udimTileIndices[tableSlot];
    }
    return table.textures[index];
}
} // namespace detail

__device__ inline float4 OptixImageTextureTable::eval4f(
    unsigned int index, float2 uv, float2 duvdx, float2 duvdy
) const noexcept {
    auto const &texture = detail::resolveTexture(*this, index, uv);
    return texture.apply(texture.sample(uv, duvdx, duvdy));
}

__device__ inline float4
OptixImageTextureTable::evalPoint4f(unsigned int index, float2 uv) const noexcept {
    auto const &texture = detail::resolveTexture(*this, index, uv);
    return texture.apply(texture.samplePoint(uv));
}
} // namespace flux
