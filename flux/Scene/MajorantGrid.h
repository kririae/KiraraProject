#pragma once

#include <nanovdb/NanoVDB.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <type_traits>
#include <vector>

#include "flux/Core/Bounds.h"
#include "flux/Core/Math.h"
#include "kira/Compiler.h"

namespace flux {
class GridAsset;

/// \brief An upper bound on the values of a grid in each brick of voxels.
///
/// A bound covers its brick and one voxel past each face.
struct MajorantGrid {
    int log2BrickWidth{};
    std::array<int, 3> minBrick{};
    std::array<int, 3> brickCount{};

    /// One array per channel, with X varying fastest.
    ///
    /// For an empty brick, the first array holds -n, where n is the side in bricks of an empty cube
    /// that contains it. n is a power of two, and the cube starts at a multiple of n from
    /// \c minBrick.
    float const *values{};

    /// Offset in floats to the next channel, zero for a scalar grid.
    std::size_t channelStride{};

public:
    /// \brief Returns the index of \p brick in \c values.
    [[nodiscard]] KIRA_HOST_DEVICE std::size_t
    getIndex(nanovdb::Coord const &brick) const noexcept {
        auto const local = brick - nanovdb::Coord{minBrick[0], minBrick[1], minBrick[2]};
        auto const row = static_cast<std::size_t>(local[2]) * brickCount[1] + local[1];
        return row * brickCount[0] + local[0];
    }

    /// \brief Returns the brick of the voxel nearest to a point.
    [[nodiscard]] KIRA_HOST_DEVICE nanovdb::Coord getBrick(Vec3f const &position) const noexcept {
        auto brick = nanovdb::Coord::Floor(position + Vec3f{0.5F}) >> log2BrickWidth;
        for (int axis{0}; axis < 3; ++axis)
            brick[axis] =
                std::clamp(brick[axis], minBrick[axis], minBrick[axis] + brickCount[axis] - 1);
        return brick;
    }

    [[nodiscard]] KIRA_HOST_DEVICE Spectrum
    getMajorant(nanovdb::Coord const &brick) const noexcept {
        auto const *entry = values + getIndex(brick);
        float const first{std::max(0.0F, entry[0])};
        if (channelStride == 0)
            return Spectrum{first};
        return {first, entry[channelStride], entry[2 * channelStride]};
    }

    /// \brief Returns a box around \p brick in which its majorant holds.
    ///
    /// The box extends a quarter voxel past each face of the brick, or of its empty cube.
    [[nodiscard]] KIRA_HOST_DEVICE Bounds3f
    getTraversalBounds(nanovdb::Coord const &brick) const noexcept {
        int const side{static_cast<int>(std::max(1.0F, -values[getIndex(brick)]))};
        auto const local = brick - nanovdb::Coord{minBrick[0], minBrick[1], minBrick[2]};
        auto const first = brick - (local & (side - 1));
        nanovdb::Vec3f const voxel{first << log2BrickWidth};
        Vec3f const firstVoxelCenter{voxel[0], voxel[1], voxel[2]};
        float const width{static_cast<float>(side << log2BrickWidth)};
        return {
            .lower = firstVoxelCenter - Vec3f{0.75F},
            .upper = firstVoxelCenter + Vec3f{width - 0.25F},
        };
    }
};

/// \brief A majorant grid in host memory.
struct MajorantGridData {
    int log2BrickWidth{};
    std::array<int, 3> minBrick{};
    std::array<int, 3> brickCount{};
    std::vector<float> values;
    std::size_t channelStride{};
};

[[nodiscard]] MajorantGridData buildMajorantGrid(GridAsset const &asset, int log2BrickWidth);

/// \pre \p values points to the values of \p data, or to a copy of them.
[[nodiscard]] MajorantGrid
makeMajorantGrid(MajorantGridData const &data, float const *values) noexcept;

static_assert(std::is_standard_layout_v<MajorantGrid>);
static_assert(std::is_trivially_copyable_v<MajorantGrid>);
} // namespace flux
