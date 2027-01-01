#include "flux/Scene/MajorantGrid.h"

#include <tbb/parallel_for.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <type_traits>
#include <utility>

#include "flux/Scene/GridAsset.h"

namespace flux {
namespace {
using nanovdb::Coord;
using nanovdb::CoordBBox;

template <typename T> using Accessor = nanovdb::ReadAccessor<T, 2>;

/// \pre \p voxels spans the leaf along Z.
[[nodiscard]] float maxFullRows(nanovdb::NanoLeaf<float> const &leaf, CoordBBox const &voxels) {
    constexpr int width{nanovdb::NanoLeaf<float>::DIM};
    std::array<float, width> maxima{};
    for (int x{voxels.min()[0]}; x <= voxels.max()[0]; ++x) {
        for (int y{voxels.min()[1]}; y <= voxels.max()[1]; ++y) {
            auto const offset = leaf.CoordToOffset({x, y, voxels.min()[2]});
            for (int i{0}; i < width; ++i)
                maxima[i] = std::max(maxima[i], leaf.getValue(offset + i));
        }
    }
    return *std::max_element(maxima.begin(), maxima.end());
}

/// \pre \p voxels is inside \p leaf.
template <typename T>
[[nodiscard]] nanovdb::Vec3f
computeMajorant(nanovdb::NanoLeaf<T> const &leaf, CoordBBox const &voxels) {
    int const rowLength{voxels.dim()[2]};
    if constexpr (std::is_same_v<T, float>) {
        if (rowLength == nanovdb::NanoLeaf<T>::DIM)
            return nanovdb::Vec3f{maxFullRows(leaf, voxels)};
    }

    T majorant{0.0F};
    for (int x{voxels.min()[0]}; x <= voxels.max()[0]; ++x) {
        for (int y{voxels.min()[1]}; y <= voxels.max()[1]; ++y) {
            auto const offset = leaf.CoordToOffset({x, y, voxels.min()[2]});
            for (int i{0}; i < rowLength; ++i)
                if constexpr (std::is_same_v<T, float>)
                    majorant = std::max(majorant, leaf.getValue(offset + i));
                else
                    majorant.maxComponent(leaf.getValue(offset + i));
        }
    }
    return nanovdb::Vec3f{majorant};
}

template <typename T>
[[nodiscard]] nanovdb::Vec3f computeMajorant(Accessor<T> const &accessor, CoordBBox const &voxels) {
    using Leaf = nanovdb::NanoLeaf<T>;

    nanovdb::Vec3f majorant{0.0F};
    CoordBBox const leaves{voxels.min() >> Leaf::LOG2DIM, voxels.max() >> Leaf::LOG2DIM};
    for (auto const &index : leaves) {
        auto leafVoxels = CoordBBox::createCube(index << Leaf::LOG2DIM, Leaf::DIM);
        if (auto const *leaf = accessor.probeLeaf(leafVoxels.min())) {
            leafVoxels.intersect(voxels);
            majorant.maxComponent(computeMajorant(*leaf, leafVoxels));
        } else {
            // A tile or the background, with one value for all the voxels.
            majorant.maxComponent(nanovdb::Vec3f{accessor.getValue(leafVoxels.min())});
        }
    }

    return majorant;
}

void markEmptyCube(float *values, Coord const &size, Coord const &first, int side) {
    auto end = first.offsetBy(side);
    end.minComponent(size);
    int const length{end[0] - first[0]};
    auto const row = [&](int y, int z) {
        return values + (static_cast<std::size_t>(z) * size[1] + y) * size[0] + first[0];
    };

    for (int z{first[2]}; z < end[2]; ++z) {
        for (int y{first[1]}; y < end[1]; ++y) {
            auto const *begin = row(y, z);
            if (std::any_of(begin, begin + length, [](float value) { return value >= 0.0F; }))
                return;
        }
    }

    for (int z{first[2]}; z < end[2]; ++z)
        for (int y{first[1]}; y < end[1]; ++y)
            std::fill_n(row(y, z), length, -static_cast<float>(side));
}

/// \brief Merges each aligned 2x2x2 group of empty cubes into one, from single bricks up.
void mergeEmptyBricks(float *values, Coord const &size) {
    for (int side{2}; side <= 64; side *= 2) {
        int const rows{(size[1] + side - 1) / side};
        int const planes{(size[2] + side - 1) / side};
        auto const count = static_cast<std::size_t>(rows) * planes;
        tbb::parallel_for(std::size_t{0}, count, [&](std::size_t index) {
            int const y{static_cast<int>(index % rows) * side};
            int const z{static_cast<int>(index / rows) * side};
            for (int x{0}; x < size[0]; x += side)
                markEmptyCube(values, size, {x, y, z}, side);
        });
    }
}

template <typename T>
[[nodiscard]] MajorantGridData
buildMajorantGrid(nanovdb::NanoGrid<T> const &grid, CoordBBox const &voxels, int log2BrickWidth) {
    CoordBBox const bricks{voxels.min() >> log2BrickWidth, voxels.max() >> log2BrickWidth};
    auto const &origin = bricks.min();
    auto const size = bricks.dim();
    MajorantGrid const layout{
        .log2BrickWidth = log2BrickWidth,
        .minBrick = {origin[0], origin[1], origin[2]},
        .brickCount = {size[0], size[1], size[2]},
    };
    constexpr int channels{std::is_same_v<T, float> ? 1 : 3};
    auto const numBricks = static_cast<std::size_t>(bricks.volume());
    std::vector<float> values(numBricks * channels);

    tbb::parallel_for(bricks, [&](CoordBBox const &range) {
        Accessor<T> const accessor{grid};
        for (auto const &brick : range) {
            auto const brickVoxels =
                CoordBBox::createCube(brick << log2BrickWidth, 1 << log2BrickWidth);
            auto const majorant = computeMajorant<T>(accessor, brickVoxels.expandBy(1));
            auto const index = layout.getIndex(brick);
            values[index] = majorant.max() > 0.0F ? majorant[0] : -1.0F;
            if constexpr (channels == 3) {
                values[index + numBricks] = majorant[1];
                values[index + 2 * numBricks] = majorant[2];
            }
        }
    });

    mergeEmptyBricks(values.data(), size);
    return {
        .log2BrickWidth = log2BrickWidth,
        .minBrick = layout.minBrick,
        .brickCount = layout.brickCount,
        .values = std::move(values),
        .channelStride = channels == 1 ? 0 : numBricks,
    };
}
} // namespace

MajorantGridData buildMajorantGrid(GridAsset const &asset, int log2BrickWidth) {
    return asset.dispatch([&](auto const &grid) {
        return buildMajorantGrid(grid, asset.getPaddedBounds(), log2BrickWidth);
    });
}

MajorantGrid makeMajorantGrid(MajorantGridData const &data, float const *values) noexcept {
    return {
        .log2BrickWidth = data.log2BrickWidth,
        .minBrick = data.minBrick,
        .brickCount = data.brickCount,
        .values = values,
        .channelStride = data.channelStride,
    };
}
} // namespace flux
