#include "flux/Optix/OptixGridPool.h"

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
        auto const [iterator, inserted] = entries_.try_emplace(id, getStream(), pool_);
        if (inserted)
            iterator->second.copyFromHostAndWait(asset->getBytes());
    }
}

nanovdb::GridData const *OptixGridPool::getGridData(std::size_t id) const {
    return reinterpret_cast<nanovdb::GridData const *>(entries_.at(id).data());
}
} // namespace flux
