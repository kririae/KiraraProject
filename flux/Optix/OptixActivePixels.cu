#include <cstddef>
#include <cstdint>
#include <cub/device/device_select.cuh>
#include <cuda/iterator>

#include "flux/Optix/CudaUtils.h"
#include "flux/Optix/KernelUtils.cuh"
#include "flux/Optix/OptixActivePixels.h"
#include "flux/Scene/AdaptiveSampling.h"

namespace flux {
namespace {
struct MarkUnconverged {
    Spectrum const *classAColor;
    Spectrum const *classBColor;
    std::uint8_t const *mask;
    std::uint8_t *unconverged;
    float noiseThreshold;

    KIRA_DEVICE void operator()(std::size_t index) const noexcept {
        bool const isUnconverged{
            mask[index] != 0U &&
            !isPixelConverged(classAColor[index], classBColor[index], noiseThreshold)
        };
        unconverged[index] = isUnconverged ? 1U : 0U;
    }
};

struct DilateMask {
    std::uint8_t const *unconverged;
    std::uint8_t *mask;
    std::uint32_t width;
    std::uint32_t height;

    [[nodiscard]] KIRA_DEVICE bool
    rowHasUnconverged(std::uint32_t y, std::uint32_t minX, std::uint32_t maxX) const noexcept {
        std::uint8_t const *const row{unconverged + static_cast<std::size_t>(y) * width};
        for (std::uint32_t x{minX}; x <= maxX; ++x)
            if (row[x] != 0U)
                return true;
        return false;
    }

    [[nodiscard]] KIRA_DEVICE bool
    hasUnconvergedNeighbor(std::uint32_t x, std::uint32_t y) const noexcept {
        std::uint32_t const minX{x > 0 ? x - 1 : 0U};
        std::uint32_t const maxX{x + 1 < width ? x + 1 : width - 1};
        std::uint32_t const minY{y > 0 ? y - 1 : 0U};
        std::uint32_t const maxY{y + 1 < height ? y + 1 : height - 1};
        for (std::uint32_t ny{minY}; ny <= maxY; ++ny)
            if (rowHasUnconverged(ny, minX, maxX))
                return true;
        return false;
    }

    KIRA_DEVICE void operator()(std::size_t index) const noexcept {
        if (mask[index] == 0U)
            return;

        auto const x = static_cast<std::uint32_t>(index % width);
        auto const y = static_cast<std::uint32_t>(index / width);
        if (!hasUnconvergedNeighbor(x, y))
            mask[index] = 0U;
    }
};
} // namespace

OptixActivePixels::OptixActivePixels(OptixDeviceSession const &session, Vec2u resolution)
    : session_(session), resolution_(resolution) {
    auto const pixelCount = static_cast<std::size_t>(resolution.x()) * resolution.y();
    mask_.resize(pixelCount);
    unconverged_.resize(pixelCount);
    indices_.resize(pixelCount);
    count_.resize(1);
}

void OptixActivePixels::activateAll() {
    cudaCheck(cudaMemsetAsync(mask_.data(), 1, mask_.size(), session_.getStream()));
}

std::uint64_t OptixActivePixels::retireConverged(
    Spectrum const *classAColor, Spectrum const *classBColor, float noiseThreshold
) {
    auto const stream = session_.getStream();
    auto const pixelCount = mask_.size();

    launchLinearKernel(
        pixelCount,
        MarkUnconverged{
            .classAColor = classAColor,
            .classBColor = classBColor,
            .mask = mask_.data(),
            .unconverged = unconverged_.data(),
            .noiseThreshold = noiseThreshold,
        },
        stream
    );
    launchLinearKernel(
        pixelCount,
        DilateMask{
            .unconverged = unconverged_.data(),
            .mask = mask_.data(),
            .width = resolution_.x(),
            .height = resolution_.y(),
        },
        stream
    );

    DeviceBuffer<std::byte> scratch{stream, session_.getMemoryPool()};
    launchCub(scratch, [&](void *storage, std::size_t &bytes) {
        return cub::DeviceSelect::Flagged(
            storage, bytes, cuda::counting_iterator<std::uint32_t>{0U}, mask_.data(),
            indices_.data(), count_.data(), static_cast<std::int64_t>(pixelCount), stream
        );
    });

    std::uint32_t count{};
    count_.copyToHost({&count, 1}, stream);
    return count;
}
} // namespace flux
