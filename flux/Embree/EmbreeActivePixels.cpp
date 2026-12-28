#include "flux/Embree/EmbreeActivePixels.h"

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <ranges>
#include <span>

#include "flux/Scene/AdaptiveSampling.h"

namespace flux {
namespace {
[[nodiscard]] bool hasUnconvergedNeighbor(
    std::span<std::uint8_t const> unconverged, std::size_t width, std::size_t height, std::size_t x,
    std::size_t y
) noexcept {
    std::size_t const minX{x > 0 ? x - 1 : std::size_t{0}};
    std::size_t const maxX{std::min(x + 1, width - 1)};
    std::size_t const minY{y > 0 ? y - 1 : std::size_t{0}};
    std::size_t const maxY{std::min(y + 1, height - 1)};
    for (std::size_t ny{minY}; ny <= maxY; ++ny) {
        std::span<std::uint8_t const> const row{
            unconverged.subspan(ny * width + minX, maxX - minX + 1)
        };
        if (std::ranges::any_of(row, [](std::uint8_t flag) { return flag != 0U; }))
            return true;
    }
    return false;
}
} // namespace

EmbreeActivePixels::EmbreeActivePixels(Vec2u resolution) : resolution_(resolution) {
    auto const pixelCount = static_cast<std::size_t>(resolution.x()) * resolution.y();
    mask_.assign(pixelCount, std::uint8_t{1U});
    unconverged_.assign(pixelCount, std::uint8_t{0U});
}

void EmbreeActivePixels::activateAll() { std::ranges::fill(mask_, std::uint8_t{1U}); }

std::uint64_t EmbreeActivePixels::retireConverged(
    Spectrum const *classAColor, Spectrum const *classBColor, float noiseThreshold
) {
    std::size_t const width{resolution_.x()};
    std::size_t const height{resolution_.y()};
    tbb::blocked_range<std::size_t> const pixels{0, width * height};

    tbb::parallel_for(pixels, [&](tbb::blocked_range<std::size_t> const &range) {
        for (std::size_t index{range.begin()}; index != range.end(); ++index) {
            bool const isUnconverged{
                mask_[index] != 0U &&
                !isPixelConverged(classAColor[index], classBColor[index], noiseThreshold)
            };
            unconverged_[index] = isUnconverged ? std::uint8_t{1U} : std::uint8_t{0U};
        }
    });

    std::span<std::uint8_t const> const unconverged{unconverged_.data(), unconverged_.size()};
    auto const dilate = [&](tbb::blocked_range<std::size_t> const &range, std::uint64_t count) {
        for (std::size_t index{range.begin()}; index != range.end(); ++index) {
            if (mask_[index] == 0U)
                continue;
            bool const keep{
                hasUnconvergedNeighbor(unconverged, width, height, index % width, index / width)
            };
            mask_[index] = keep ? std::uint8_t{1U} : std::uint8_t{0U};
            count += keep ? 1U : 0U;
        }
        return count;
    };
    return tbb::parallel_reduce(pixels, std::uint64_t{0}, dilate, std::plus<>{});
}
} // namespace flux
