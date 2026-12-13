#pragma once

#include "flux/Optix/OptixPathTable.h"

namespace flux {
KIRA_DEVICE inline std::uint32_t OptixPathTable::Impl::append(
    std::uint32_t pathIndex, PathState const &state, OptixContext::Impl::Hit const &hit
) const noexcept {
    // CUDA and OptiX emitted one atomic per participating warp in the sm_86 append benchmark.
    std::uint32_t const slot{atomicAdd(count, 1U)};
    store(slot, pathIndex, state, hit);
    return slot;
}
} // namespace flux
