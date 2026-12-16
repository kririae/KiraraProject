#include "flux/Optix/OptixPathTable.h"

namespace flux {
OptixPathTable::OptixPathTable(cudaStream_t stream, cudaMemPool_t pool, std::uint32_t capacity)
    : packets_(stream, pool), count_(stream, pool) {
    packets_.resize(ColumnCount * std::size_t{capacity});
    count_.resize(1);
    clear();
}

void OptixPathTable::clear() { count_.zero(); }

std::uint32_t OptixPathTable::getCount() {
    std::uint32_t count{};
    count_.copyToHost({&count, 1});
    return count;
}

OptixPathTable::Impl OptixPathTable::getImpl() noexcept {
    return {
        .packets = packets_.data(),
        .count = count_.data(),
        .capacity = static_cast<std::uint32_t>(packets_.size() / ColumnCount),
    };
}
} // namespace flux
