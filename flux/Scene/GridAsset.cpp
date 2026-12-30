#include "flux/Scene/GridAsset.h"

#include <nanovdb/tools/GridStats.h>

#include <atomic>
#include <utility>

#include "flux/IO/NanoVDB.h"

namespace flux {
namespace {
std::atomic_size_t nextGridAssetId{};
} // namespace

GridAsset::GridAsset(nanovdb::HostBuffer buffer)
    : id_{nextGridAssetId.fetch_add(1, std::memory_order_relaxed)}, buffer_{std::move(buffer)} {}

Ref<GridAsset const> GridAssetPool::getOrCreate(GridAssetSpec const &spec) {
    return assets_.acquire(spec, [&] {
        auto handle = readNanoVDB(spec.resolvedPath, spec.gridName, fileSystem_);
        nanovdb::tools::updateGridStats(handle.grid<float>(), nanovdb::tools::StatsMode::MinMax);
        return Ref<GridAsset const>{new GridAsset(std::move(handle.buffer()))};
    });
}

void GridAssetPool::collectGarbage() {
    assets_.prune([](Ref<GridAsset const> const &asset) { return asset.getRefCount() > 1; });
}
} // namespace flux
