#pragma once

#include "flux/Optix/OptixPathTable.h"

namespace flux {
KIRA_DEVICE inline std::uint32_t OptixPathTable::Impl::append(
    std::uint32_t pathIndex, PathState const &state, OptixContext::Impl::Hit const &hit,
    std::uint32_t sortKey
) const noexcept {
    // CUDA and OptiX emitted one atomic per participating warp in the sm_86 append benchmark.
    std::uint32_t const slot{atomicAdd(count, 1U)};
    at(SamplerState, slot) = Packet{.sampler = state.sampler.storage}; // (1)
    at(Ray, slot) = Packet{
        .ray = {.direction = state.rayDirection, .directionPdf = state.rayDirectionPdf}
    }; // (2)
    at(Segment, slot) = Packet{
        .segment = {.prevPosition = state.prevPosition, .distance = hit.preliminary.distance}
    }; // (3)
    at(PrevVertex, slot) = Packet{
        .prevVertex = {
            .normal = state.prevNormal,
            .delta = state.prevDelta,
            .visibility = state.visibility,
            .active = state.active
        }
    }; // (4)
    at(Throughput, slot) =
        Packet{.throughput = {.value = state.throughput, .eta = state.eta}}; // (5)
    at(Radiance, slot) =
        Packet{.radiance = {.value = state.radiance, .pathIndex = pathIndex}}; // (6)
    at(Path, slot) = Packet{
        .path = {
            .footprint = state.footprint,
            .depth = state.depth,
            .regularization = state.regularization
        }
    }; // (7)
    at(Hit, slot) = Packet{
        .hit = {
            .coordinates = hit.preliminary.coordinates,
            .elementIndex = hit.preliminary.elementIndex,
            .primitiveIndex = hit.primitiveIndex
        }
    }; // (8)
    sortKeys[slot] = sortKey;
    return slot;
}
} // namespace flux
