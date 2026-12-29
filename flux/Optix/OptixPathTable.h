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

    /// \brief Returns the slots of the first \p count paths in the order of their sort keys.
    ///
    /// \param keyBits Number of low bits to compare.
    /// \pre \p count and \p keyBits are positive, and the table holds at least \p count paths.
    /// \throw kira::Anyhow If CUDA cannot enqueue the operation.
    [[nodiscard]] DeviceBuffer<std::uint32_t>
    argsort(std::uint32_t count, unsigned int keyBits) const;

    /// \brief Returns a writable view of the table.
    [[nodiscard]] Impl getImpl() noexcept;

private:
    enum Column : std::uint8_t {
        SamplerState,
        Ray,
        Segment,
        PrevVertex,
        Throughput,
        Radiance,
        Path,
        Hit,
        ColumnCount
    };

    union alignas(16) Packet {
        Sampler::Impl::Storage sampler; // (1)
        struct {
            Vec3f direction;
            float directionPdf;
        } ray; // (2)
        struct {
            Vec3f prevPosition;
            float distance;
        } segment; // (3)
        struct {
            Vec3f normal;
            bool delta;
            RayVisibility visibility;
            bool active;
        } prevVertex; // (4)
        struct {
            Spectrum value;
            float eta;
        } throughput; // (5)
        struct {
            Spectrum value;
            std::uint32_t pathIndex;
        } radiance; // (6)
        struct {
            PackedRayFootprint footprint;
            std::uint32_t depth;
            PathRegularization regularization;
        } path; // (7)
        struct {
            Vec2f coordinates;
            std::uint32_t elementIndex;
            std::uint32_t primitiveIndex;
        } hit; // (8)
    };

    static_assert(sizeof(Packet) == 16);
    DeviceBuffer<Packet> packets_;
    DeviceBuffer<std::uint32_t> sortKeys_;
    DeviceBuffer<std::uint32_t> count_;
};

/// \brief Views a table of paths with one contiguous column per packet.
///
/// Each access requires slot < capacity. A writer needs exclusive access to the slot.
/// Finish storing a path before reading it and finish all reads before reusing the slot.
struct OptixPathTable::Impl {
    Packet *packets{};
    std::uint32_t *sortKeys{};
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
        std::uint32_t pathIndex, PathState const &state, OptixContext::Impl::Hit const &hit,
        std::uint32_t sortKey
    ) const noexcept;

    /// \brief Restores a path, its path index and its unshaded hit.
    /// \pre \p samplerType is the sampler type used when storing this path.
    [[nodiscard]] KIRA_DEVICE PathState load(
        std::uint32_t slot, SamplerType samplerType, std::uint32_t &pathIndex,
        OptixContext::Impl::Hit &hit
    ) const noexcept {
        auto const sampler = read(SamplerState, slot).sampler;     // (1)
        auto const ray = read(Ray, slot).ray;                      // (2)
        auto const segment = read(Segment, slot).segment;          // (3)
        auto const prevVertex = read(PrevVertex, slot).prevVertex; // (4)
        auto const throughput = read(Throughput, slot).throughput; // (5)
        auto const radiance = read(Radiance, slot).radiance;       // (6)
        auto const path = read(Path, slot).path;                   // (7)
        auto const intersection = read(Hit, slot).hit;             // (8)

        pathIndex = radiance.pathIndex;
        hit = {
            .preliminary =
                {
                    .distance = segment.distance,
                    .coordinates = intersection.coordinates,
                    .elementIndex = intersection.elementIndex,
                },
            .primitiveIndex = intersection.primitiveIndex,
        };
        return {
            .sampler = {.type = samplerType, .storage = sampler},
            .radiance = radiance.value,
            .throughput = throughput.value,
            .eta = throughput.eta,
            .regularization = path.regularization,
            .depth = path.depth,
            .prevPosition = segment.prevPosition,
            .prevNormal = prevVertex.normal,
            .rayDirection = ray.direction,
            .footprint = path.footprint,
            .rayDirectionPdf = ray.directionPdf,
            .prevDelta = prevVertex.delta,
            .visibility = prevVertex.visibility,
            .active = prevVertex.active,
        };
    }
};

static_assert(std::is_trivially_copyable_v<OptixPathTable::Impl>);
} // namespace flux
