#include "flux/Optix/OptixGridPool.h"

#include <nanovdb/NanoVDB.h>

#include <utility>

#include "flux/Scene/Context.h"
#include "flux/Scene/GridAsset.h"
#include "flux/Scene/Volume.h"

namespace flux {
void OptixGridPool::sync(Context const &context) {
    std::unordered_map<std::size_t, Ref<GridAsset const>> live;
    for (auto const &volume : context.getObjects<GridVolume>())
        live.try_emplace(volume->getGridAsset()->getId(), volume->getGridAsset());

    std::erase_if(entries_, [&](auto const &entry) { return !live.contains(entry.first); });
    for (auto const &[id, asset] : live) {
        if (entries_.contains(id))
            continue;

        DeviceBuffer<std::byte> gridData{getStream(), pool_};
        gridData.copyFromHostAndWait(asset->getBytes());
        auto const *grid = reinterpret_cast<nanovdb::GridData const *>(gridData.data());
        auto const impl = GridVolume::makeImpl(*asset, grid);
        entries_.try_emplace(id, Entry{.gridData = std::move(gridData), .impl = impl});
    }
}
} // namespace flux
