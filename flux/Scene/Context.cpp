#include "flux/Scene/Context.h"

#include "flux/Integrator/PathIntegrator.h"
#include "flux/Sampling/Sampler.h"
#include "flux/Scene/EnvMapLight.h"
#include "flux/Scene/Medium.h"

namespace flux {
Ref<Context> Context::create(std::unique_ptr<FileSystem const> fileSystem) {
    return Ref<Context>{new Context{std::move(fileSystem)}};
}

Context::Context(std::unique_ptr<FileSystem const> fileSystem)
    : fileSystem_{std::move(fileSystem)}, gridAssetPool_{fileSystem_.get()},
      imageAssetPool_{fileSystem_.get()} {}

Context::~Context() {
    for (auto &entry : objects_)
        entry.second->context_ = nullptr;
}

void Context::commit(TXContext &&tx) {
    if (&tx.context_ != this)
        throw std::invalid_argument("Context: the transaction is not of this context");
    std::scoped_lock const lock(mutex_);

    // Validate every map before merging any, so a failure leaves them unchanged.
    for (std::size_t kind = 0; kind < numIndexedKinds; ++kind)
        indices_[kind].validateMerge(tx.indices_[kind]);
    objects_.reserve(objects_.size() + tx.objects_.size());

    // Stage the added IDs and reserve room for them while allocation may still throw.
    std::unordered_set<std::size_t> added;
    for (auto const &entry : tx.objects_)
        added.insert(entry.first);
    addedIds_.reserve(addedIds_.size() + added.size());

    for (std::size_t kind = 0; kind < numIndexedKinds; ++kind)
        indices_[kind].mergeValidated(std::move(tx.indices_[kind]));
    for (auto const &entry : tx.objects_)
        entry.second->context_ = this;
    objects_.merge(tx.objects_);
    addedIds_.merge(added);
    bumpVersion();
}

void Context::remove(std::size_t contextId) {
    std::scoped_lock const lock(mutex_);
    auto const iterator = objects_.find(contextId);
    if (iterator == objects_.end())
        throw std::out_of_range("Context: object ID is out of range");
    if (!iterator->second->isRoot())
        throw std::invalid_argument("Context: only a root object can be removed");

    // Find the active roles while the object is still in the scene.
    auto const isIntegrator = activeIntegrator_ && activeIntegrator_->getContextId() == contextId;
    auto const isSampler = activeSampler_ && activeSampler_->getContextId() == contextId;
    auto const isEnvMap = activeEnvMap_ && activeEnvMap_->getContextId() == contextId;
    reclaim(contextId);

    // Empty the active slots that held it. This cannot throw.
    if (isIntegrator) {
        activeIntegrator_.reset();
        markDirty(DirtyBits::ActiveIntegrator);
    }
    if (isSampler) {
        activeSampler_.reset();
        markDirty(DirtyBits::ActiveSampler);
    }
    if (isEnvMap) {
        activeEnvMap_.reset();
        markDirty(DirtyBits::ActiveEnvMap);
    }
}

void Context::markDirty(DirtyBits bits) noexcept {
    dirtyBits_ = dirtyBits_ | bits;
    bumpVersion();
}

void Context::reclaim(std::size_t contextId) {
    auto const iterator = objects_.find(contextId);

    // Record the removal first, which can throw.
    removedIds_.insert(contextId);
    bumpVersion();

    // Unlist the object, so the removed set is the only change tracked for it. Its index entry
    // stays until \c clearDirty.
    auto &object = *iterator->second;
    dirtiedIds_.erase(contextId);
    addedIds_.erase(contextId);
    object.dirtyMask_ = 0;
    object.context_ = nullptr;

    // Drop the context's reference last, which may destroy the object and release its references.
    objects_.erase(iterator);
}

void Context::collectGarbage() {
    std::vector<std::size_t> garbage;
    do {
        garbage.clear();
        for (auto const &[contextId, object] : objects_)
            if (!object->isRoot() && object->getRefCount() == 1)
                garbage.push_back(contextId);

        // Sort by ID, because the hash map's iteration order is unspecified.
        std::ranges::sort(garbage);

        // Removing an object releases its references, so the next round sees the result.
        for (auto const contextId : garbage)
            reclaim(contextId);
    } while (!garbage.empty());

    gridAssetPool_.collectGarbage();
    imageAssetPool_.collectGarbage();
    shaderAssetPool_.collectGarbage();
}

void Context::setActiveIntegrator(Ref<PathIntegrator const> integrator) {
    // Check the owner under the lock, which \c remove holds while it clears the owner.
    std::scoped_lock const lock(mutex_);
    if (integrator && integrator->getContext() != this)
        throw std::invalid_argument("Context: integrator is not in this context");
    if (activeIntegrator_ == integrator)
        return;
    activeIntegrator_ = std::move(integrator);
    markDirty(DirtyBits::ActiveIntegrator);
}

void Context::setActiveSampler(Ref<Sampler const> sampler) {
    // Check the owner under the lock, which \c remove holds while it clears the owner.
    std::scoped_lock const lock(mutex_);
    if (sampler && sampler->getContext() != this)
        throw std::invalid_argument("Context: sampler is not in this context");
    if (activeSampler_ == sampler)
        return;
    activeSampler_ = std::move(sampler);
    markDirty(DirtyBits::ActiveSampler);
}

void Context::setActiveEnvMap(Ref<EnvMapLight const> envMap) {
    // Check the owner under the lock, which \c remove holds while it clears the owner.
    std::scoped_lock const lock(mutex_);
    if (envMap && envMap->getContext() != this)
        throw std::invalid_argument("Context: environment map is not in this context");
    if (activeEnvMap_ == envMap)
        return;
    activeEnvMap_ = std::move(envMap);
    markDirty(DirtyBits::ActiveEnvMap);
}

void Context::setWorldMedium(Ref<Medium const> medium) {
    std::scoped_lock const lock(mutex_);
    if (medium && medium->getContext() != this)
        throw std::invalid_argument("Context: medium is not in this context");
    if (worldMedium_ == medium)
        return;
    worldMedium_ = std::move(medium);
    markDirty(DirtyBits::WorldMedium);
}

Ref<PathIntegrator const> Context::getActiveIntegrator() const { return activeIntegrator_; }

Ref<Sampler const> Context::getActiveSampler() const { return activeSampler_; }

Ref<EnvMapLight const> Context::getActiveEnvMap() const { return activeEnvMap_; }

Ref<Medium const> Context::getWorldMedium() const { return worldMedium_; }

void Context::clearDirty() {
    // Zero the masks. The sets are exact, so every ID is in the scene.
    for (auto const id : dirtiedIds_)
        objects_.at(id)->dirtyMask_ = 0;

    // Erase the index of each removed object. The object is gone, so find the map that holds its
    // ID. Sorting makes the order in which later objects reuse the indices independent of hash
    // order.
    std::vector<std::size_t> removed(removedIds_.begin(), removedIds_.end());
    std::ranges::sort(removed);
    for (auto const id : removed)
        for (auto &indices : indices_)
            if (indices.entries_.contains(id))
                (void)indices.erase(id);

    // Drop the tracked changes.
    dirtiedIds_.clear();
    addedIds_.clear();
    removedIds_.clear();
    dirtyBits_ = DirtyBits::None;
    clearedVersion_ = getVersion();
}
} // namespace flux
