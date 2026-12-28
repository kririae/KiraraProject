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
        .ray = {.direction = state.rayDirection, .primitiveIndex = hit.primitiveIndex}
    }; // (2)
    at(Vertex, slot) = Packet{
        .vertex = {.position = state.prevLightCtx.position, .prevBSDFPdf = state.prevBSDFPdf}
    }; // (3)
    at(Surface, slot) = Packet{
        .surface = {.normal = state.prevLightCtx.normal, .regularization = state.regularization}
    };                                                                                       // (4)
    at(Weight, slot) = Packet{.weight = {.throughput = state.throughput, .eta = state.eta}}; // (5)
    at(Color, slot) = Packet{.color = {.radiance = state.radiance, .pathIndex = pathIndex}}; // (6)
    at(Path, slot) = Packet{
        .path = {
            .footprint = state.footprint,
            .depth = state.depth,
            .active = state.active,
            .prevDelta = state.prevDelta,
            .visibility = state.visibility
        }
    }; // (7)
    at(Preliminary, slot) = Packet{.preliminary = hit.preliminary}; // (8)
    sortKeys[slot] = sortKey;
    return slot;
}
} // namespace flux
