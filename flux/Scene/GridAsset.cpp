#include "flux/Scene/GridAsset.h"

#include <nanovdb/tools/GridStats.h>

#include <atomic>
#include <cstdint>
#include <utility>

#include "flux/IO/NanoVDB.h"

namespace flux {
namespace {
std::atomic_size_t nextGridAssetId{};

/// \brief The minimum and maximum of each channel, not of the vector length.
class ChannelExtrema final : public nanovdb::tools::Extrema<nanovdb::Vec3f> {
public:
    void add(nanovdb::Vec3f const &value, std::uint64_t /*count*/ = 1) {
        mMin.vector.minComponent(value);
        mMax.vector.maxComponent(value);
    }

    void add(ChannelExtrema const &other) {
        mMin.vector.minComponent(other.min());
        mMax.vector.maxComponent(other.max());
    }
};

/// \brief Computes the statistics of a grid unless its file holds them.
template <typename T> void addMissingStats(nanovdb::NanoGrid<T> &grid) {
    if (!grid.hasBBox() || !grid.hasMinMax())
        nanovdb::tools::updateGridStats(&grid, nanovdb::tools::StatsMode::MinMax);
}
} // namespace

GridAsset::GridAsset(nanovdb::HostBuffer buffer)
    : id_{nextGridAssetId.fetch_add(1, std::memory_order_relaxed)}, buffer_{std::move(buffer)} {}

Ref<GridAsset const> GridAssetPool::getOrCreate(GridAssetSpec const &spec) {
    return assets_.acquire(spec, [&] {
        auto handle = readNanoVDB(spec.resolvedPath, spec.gridName, fileSystem_);
        // TODO: Consider fusing the leaf scans for GridStats and brick majorants.
        if (auto *const floatGrid = handle.grid<float>())
            addMissingStats(*floatGrid);
        else if (auto *const fp8Grid = handle.grid<nanovdb::Fp8>())
            addMissingStats(*fp8Grid);
        else if (auto *const fp16Grid = handle.grid<nanovdb::Fp16>())
            addMissingStats(*fp16Grid);
        else
            nanovdb::tools::GridStats<nanovdb::Vec3fGrid, ChannelExtrema>{}.update(
                *handle.grid<nanovdb::Vec3f>()
            );
        return Ref<GridAsset const>{new GridAsset(std::move(handle.buffer()))};
    });
}

void GridAssetPool::collectGarbage() {
    assets_.prune([](Ref<GridAsset const> const &asset) { return asset.getRefCount() > 1; });
}
} // namespace flux
