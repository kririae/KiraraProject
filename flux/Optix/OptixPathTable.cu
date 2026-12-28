#include <cstddef>
#include <cstdint>
#include <cub/device/device_radix_sort.cuh>

#include "flux/Optix/KernelUtils.cuh"
#include "flux/Optix/OptixPathTable.h"

namespace flux {
namespace {
struct Iota {
    std::uint32_t *values;

    KIRA_DEVICE void operator()(std::size_t index) const noexcept {
        values[index] = static_cast<std::uint32_t>(index);
    }
};
} // namespace

OptixPathTable::OptixPathTable(cudaStream_t stream, cudaMemPool_t pool, std::uint32_t capacity)
    : packets_(stream, pool), sortKeys_(stream, pool), count_(stream, pool) {
    packets_.resize(ColumnCount * std::size_t{capacity});
    sortKeys_.resize(capacity);
    count_.resize(1);
    clear();
}

void OptixPathTable::clear() { count_.zero(); }

std::uint32_t OptixPathTable::getCount() {
    std::uint32_t count{};
    count_.copyToHost({&count, 1});
    return count;
}

DeviceBuffer<std::uint32_t>
OptixPathTable::argsort(std::uint32_t count, unsigned int keyBits) const {
    auto const stream = sortKeys_.getStream();
    auto const pool = sortKeys_.getMemoryPool();

    DeviceBuffer<std::uint32_t> indices{stream, pool};
    indices.resize(count);
    launchLinearKernel(count, Iota{indices.data()}, stream);

    DeviceBuffer<std::uint32_t> sortedKeys{stream, pool};
    DeviceBuffer<std::uint32_t> sortedIndices{stream, pool};
    DeviceBuffer<std::byte> scratch{stream, pool};
    sortedKeys.resize(count);
    sortedIndices.resize(count);
    launchCub(scratch, [&](void *storage, std::size_t &bytes) {
        return cub::DeviceRadixSort::SortPairs(
            storage, bytes, sortKeys_.data(), sortedKeys.data(), indices.data(),
            sortedIndices.data(), count, 0, keyBits, stream
        );
    });
    return sortedIndices;
}

OptixPathTable::Impl OptixPathTable::getImpl() noexcept {
    return {
        .packets = packets_.data(),
        .sortKeys = sortKeys_.data(),
        .count = count_.data(),
        .capacity = static_cast<std::uint32_t>(sortKeys_.size()),
    };
}
} // namespace flux
