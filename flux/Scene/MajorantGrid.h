#pragma once

#include <nanovdb/NanoVDB.h>

#include <algorithm>
#include <array>
#include <type_traits>
#include <vector>

#include "flux/Core/Math.h"
#include "flux/Core/Ray.h"
#include "kira/Compiler.h"

namespace flux {
class GridAsset;

/// \brief An upper bound on the values of a grid in each brick of voxels.
///
/// A bound covers every channel, in its brick and one voxel past it on each side.
struct MajorantGrid {
    int log2BrickWidth{};

    /// Brick zero of this grid, in the grid of bricks that starts at voxel zero.
    std::array<int, 3> minBrick{};

    std::array<int, 3> brickCount{};

    /// The bound of each brick, with X varying fastest.
    ///
    /// An empty brick holds -n, where n is the side in bricks of an empty cube that contains it. n
    /// is a power of two, and the cube starts at a multiple of n.
    float const *values{};

public:
    /// \brief Maps a ray from the space of the voxels to one in which brick \c i spans
    /// \f$[i, i+1)\f$.
    ///
    /// Faces lie halfway between voxel centers. At a point of a brick, or up to half a voxel
    /// outside it, trilinear interpolation reads only voxels that its bound covers.
    [[nodiscard]] KIRA_HOST_DEVICE Ray toBrickSpace(Ray ray) const noexcept {
        float const scale{1.0F / static_cast<float>(1 << log2BrickWidth)};
        Vec3f const firstBrick{
            static_cast<float>(minBrick[0]), static_cast<float>(minBrick[1]),
            static_cast<float>(minBrick[2])
        };
        ray.origin = (ray.origin + Vec3f{0.5F}) * scale - firstBrick;
        ray.direction = ray.direction * scale;
        return ray;
    }

    /// \brief Returns the brick nearest to a point.
    [[nodiscard]] KIRA_HOST_DEVICE nanovdb::Coord getBrick(Vec3f const &position) const noexcept {
        auto brick = nanovdb::Coord::Floor(position);
        for (int axis{0}; axis < 3; ++axis)
            brick[axis] = std::clamp(brick[axis], 0, brickCount[axis] - 1);
        return brick;
    }

    /// \brief Returns the index of \p brick in \c values.
    [[nodiscard]] KIRA_HOST_DEVICE int getIndex(nanovdb::Coord const &brick) const noexcept {
        return (brick[2] * brickCount[1] + brick[1]) * brickCount[0] + brick[0];
    }
};

/// \brief A majorant grid in host memory.
struct MajorantGridData {
    int log2BrickWidth{};
    std::array<int, 3> minBrick{};
    std::array<int, 3> brickCount{};
    std::vector<float> values;
};

[[nodiscard]] MajorantGridData buildMajorantGrid(GridAsset const &asset, int log2BrickWidth);

/// \pre \p values points to the values of \p data, or to a copy of them.
[[nodiscard]] MajorantGrid
makeMajorantGrid(MajorantGridData const &data, float const *values) noexcept;

static_assert(std::is_standard_layout_v<MajorantGrid>);
static_assert(std::is_trivially_copyable_v<MajorantGrid>);
} // namespace flux
