#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "flux/Core/Object.h"
#include "flux/Integrator/PathIntegrator.h"
#include "flux/Optix/DeviceBuffer.h"
#include "flux/Optix/OptixContext.h"
#include "kira/Compiler.h"

namespace flux {
/// \brief Owns device storage for paths suspended between intersection and shading.
class OptixPathTable final : private Noncopyable {
public:
    struct Impl;

    /// \brief Creates an empty table with room for \p capacity paths on \p stream.
    /// \pre The stream and pool outlive the table. The stream orders all uses of its storage.
    OptixPathTable(cudaStream_t stream, cudaMemPool_t pool, std::uint32_t capacity);

    /// \brief Resets the append count on the table's stream without touching the slots.
    void clear();

    /// \brief Waits for pending appends on the table's stream and returns their count.
    [[nodiscard]] std::uint32_t getCount();

    /// \brief Returns a writable view of the table.
    [[nodiscard]] Impl getImpl() noexcept;

private:
    enum Column : std::uint8_t {
        SamplerState,
        Ray,
        Vertex,
        Surface,
        Weight,
        Color,
        Path,
        Preliminary,
        ColumnCount
    };

    union alignas(16) Packet {
        Sampler::Impl::Storage sampler; // (1)
        struct {
            Vec3f direction;
            std::uint32_t primitiveIndex;
        } ray; // (2)
        struct {
            Vec3f position;
            float prevBSDFPdf;
        } vertex; // (3)
        struct {
            Vec3f normal;
            PathRegularization regularization;
        } surface; // (4)
        struct {
            Spectrum throughput;
            float eta;
        } weight; // (5)
        struct {
            Spectrum radiance;
            std::uint32_t pathIndex;
        } color; // (6)
        struct {
            PackedRayFootprint footprint;
            std::uint32_t depth;
            bool active;
            bool prevDelta;
            RayVisibility visibility;
        } path;                              // (7)
        PreliminaryIntersection preliminary; // (8)
    };

    static_assert(sizeof(Packet) == 16);
    DeviceBuffer<Packet> packets_;
    DeviceBuffer<std::uint32_t> count_;
};

/// \brief Views a table of paths with one contiguous column per packet.
///
/// Each access requires slot < capacity. A writer needs exclusive access to the slot.
/// Finish storing a path before reading it and finish all reads before reusing the slot.
struct OptixPathTable::Impl {
    Packet *packets{};
    /// Number of slots reserved by append(). Read it after all producers finish.
    std::uint32_t *count{};
    std::uint32_t capacity{};

private:
    [[nodiscard]] KIRA_DEVICE Packet &at(Column column, std::uint32_t slot) const noexcept {
        return packets[std::size_t{column} * capacity + slot];
    }

    // NVCC emitted 128-bit loads on sm_86 when the whole packet was read by value.
    [[nodiscard]] KIRA_DEVICE Packet read(Column column, std::uint32_t slot) const noexcept {
        return at(column, slot);
    }

public:
    /// \brief Appends a path and returns its zero-based slot.
    /// \pre All producers together append at most capacity paths between clears.
    /// \pre \p hit is the intersection of the ray from \p state with the launch scene.
    [[nodiscard]] KIRA_DEVICE std::uint32_t append(
        std::uint32_t pathIndex, PathState const &state, OptixContext::Impl::Hit const &hit
    ) const noexcept;

    /// \brief Stores a path at a given slot without changing the append count.
    /// \pre \p hit is the intersection of the ray from \p state with the launch scene.
    KIRA_DEVICE void store(
        std::uint32_t slot, std::uint32_t pathIndex, PathState const &state,
        OptixContext::Impl::Hit const &hit
    ) const noexcept {
        at(SamplerState, slot) = Packet{.sampler = state.sampler.storage}; // (1)
        at(Ray, slot) = Packet{
            .ray = {.direction = state.rayDirection, .primitiveIndex = hit.primitiveIndex}
        }; // (2)
        at(Vertex, slot) = Packet{
            .vertex = {.position = state.prevLightCtx.position, .prevBSDFPdf = state.prevBSDFPdf}
        }; // (3)
        at(Surface, slot) = Packet{
            .surface = {.normal = state.prevLightCtx.normal, .regularization = state.regularization}
        }; // (4)
        at(Weight, slot) =
            Packet{.weight = {.throughput = state.throughput, .eta = state.eta}}; // (5)
        at(Color, slot) =
            Packet{.color = {.radiance = state.radiance, .pathIndex = pathIndex}}; // (6)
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
    }

    /// \brief Restores a path, its full launch path index and its unshaded hit.
    /// \pre \p samplerType is the sampler type used when storing this path.
    [[nodiscard]] KIRA_DEVICE PathState load(
        std::uint32_t slot, SamplerType samplerType, std::uint32_t &pathIndex,
        OptixContext::Impl::Hit &hit
    ) const noexcept {
        auto const sampler = read(SamplerState, slot).sampler;        // (1)
        auto const ray = read(Ray, slot).ray;                         // (2)
        auto const vertex = read(Vertex, slot).vertex;                // (3)
        auto const surface = read(Surface, slot).surface;             // (4)
        auto const weight = read(Weight, slot).weight;                // (5)
        auto const color = read(Color, slot).color;                   // (6)
        auto const path = read(Path, slot).path;                      // (7)
        auto const preliminary = read(Preliminary, slot).preliminary; // (8)

        pathIndex = color.pathIndex;
        hit = {.preliminary = preliminary, .primitiveIndex = ray.primitiveIndex};
        return {
            .sampler = {.type = samplerType, .storage = sampler},
            .rayDirection = ray.direction,
            .radiance = color.radiance,
            .throughput = weight.throughput,
            .eta = weight.eta,
            .prevLightCtx = {.position = vertex.position, .normal = surface.normal},
            .prevBSDFPdf = vertex.prevBSDFPdf,
            .regularization = surface.regularization,
            .footprint = path.footprint,
            .depth = path.depth,
            .active = path.active,
            .prevDelta = path.prevDelta,
            .visibility = path.visibility,
        };
    }
};

static_assert(std::is_trivially_copyable_v<OptixPathTable::Impl>);
} // namespace flux
