#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "flux/Core/EnumFlags.h"
#include "flux/Core/FileSystem.h"
#include "flux/Scene/ContextIndexMap.h"
#include "flux/Scene/GridAsset.h"
#include "flux/Scene/ImageAsset.h"
#include "flux/Scene/ShaderAsset.h"
#include "flux/Scene/TXContext.h"
#include "kira/SmallVector.h"

namespace flux {
class PathIntegrator;
class Sampler;
class BSDF;
class EDF;
class ImageTexture;
class EnvMapLight;
class Medium;

/// \brief Owns the host-side objects in a FLux scene.
///
/// A root is a type that no other object references, such as \c Primitive. The host removes a
/// root with \c remove. A dependent, such as \c BSDF, leaves when \c collectGarbage finds that
/// only the context references it. A removed object keeps its index until \c clearDirty.
///
/// The version changes whenever the scene changes, so a runtime that synced a version has nothing
/// to do while the version stays the same. The context also tracks the changes since the last
/// \c clearDirty: the IDs of objects added, dirtied, and removed, and the dirty bits. They serve
/// an incremental consumer, which must follow \c getClearedVersion.
class Context final : public Object {
    friend class TXContext;
    friend class ContextObject;

public:
    /// \brief Changes to the context itself, as opposed to changes to one object.
    ///
    /// An active-object setter records its bit only when the active object changes.
    enum class DirtyBits : std::uint32_t {
        None = 0,
        ActiveIntegrator = 1U << 0U,
        ActiveSampler = 1U << 1U,
        ActiveEnvMap = 1U << 2U,
        WorldMedium = 1U << 3U,
    };

public:
    // Construction and destruction.

    [[nodiscard]] static Ref<Context>
    create(std::unique_ptr<FileSystem const> fileSystem = nullptr);

    /// \brief Releases the context's ownership of its objects.
    ~Context() override;

public:
    // Edits, callable at any time.

    template <IsConfigurableObject T, typename... Args>
    [[nodiscard]] Ref<T> create(Args &&...args) {
        auto tx = transaction();
        auto object = tx.create<T>(std::forward<Args>(args)...);
        commit(std::move(tx));
        return object;
    }

    /// \pre The context outlives every use of the transaction.
    [[nodiscard]] TXContext transaction(ResolvedPath anchor = {}) {
        return TXContext{*this, std::move(anchor)};
    }

    /// \brief Adds every object of the transaction to the scene, or none of them if it throws.
    ///
    /// \throw std::invalid_argument If another context opened the transaction.
    /// \throw std::length_error If a kind of object has used every index.
    void commit(TXContext &&tx);

    /// \brief Gets object \p contextId as \c T.
    ///
    /// \pre The object is a \c T.
    ///
    /// \throw std::out_of_range if the ID is unknown.
    template <IsContextObject T> [[nodiscard]] Ref<T> get(std::size_t contextId) {
        std::scoped_lock const lock(mutex_);
        auto const iterator = objects_.find(contextId);
        if (iterator == objects_.end())
            throw std::out_of_range("Context: object ID is out of range");

        auto object = iterator->second.template dynamicCast<T>();
        if (!object)
            throw std::invalid_argument("Context: object has the wrong type");
        return object;
    }

    /// \brief Gets object \p contextId as a const \c T.
    ///
    /// \pre The object is a \c T.
    ///
    /// \throw std::out_of_range if the ID is unknown.
    template <IsContextObject T> [[nodiscard]] Ref<T const> get(std::size_t contextId) const {
        std::scoped_lock const lock(mutex_);
        auto const iterator = objects_.find(contextId);
        if (iterator == objects_.end())
            throw std::out_of_range("Context: object ID is out of range");

        auto object = iterator->second.template dynamicCast<T const>();
        if (!object)
            throw std::invalid_argument("Context: object has the wrong type");
        return object;
    }

    /// \brief Removes root object \p contextId from the scene at once.
    ///
    /// The object keeps living while the host holds a reference, but it has no owner. If it is
    /// the active integrator, sampler, or environment map, that slot becomes empty. An exception
    /// leaves the context unchanged.
    ///
    /// An edit to the object afterwards records no change. The host may still read or release it.
    ///
    /// \pre The object is a root. No edit to it runs concurrently.
    ///
    /// \throw std::out_of_range if the ID is unknown.
    void remove(std::size_t contextId);

    /// \brief Makes \p integrator the active integrator, or none if it is empty.
    ///
    /// \pre \p integrator is empty or belongs to this context.
    void setActiveIntegrator(Ref<PathIntegrator const> integrator);

    /// \brief Makes \p sampler the active sampler, or none if it is empty.
    ///
    /// \pre \p sampler is empty or belongs to this context.
    void setActiveSampler(Ref<Sampler const> sampler);

    /// \brief Makes \p envMap the active environment map, or none if it is empty.
    ///
    /// \pre \p envMap is empty or belongs to this context.
    void setActiveEnvMap(Ref<EnvMapLight const> envMap);

    /// \brief Makes \p medium the medium that fills the world, or vacuum if it is empty.
    ///
    /// \pre \p medium is empty or belongs to this context.
    void setWorldMedium(Ref<Medium const> medium);

public:
    // Quiet point.

    /// \brief Removes every dependent that only this context references, then every asset that
    ///        only its pool holds.
    ///
    /// Repeats until a round removes nothing, because removing an object releases its
    /// references to others. Every round scans every dependent, which is deliberate: tracking
    /// which dependents lost a reference would put a record into every \c Ref release.
    void collectGarbage();

public:
    // Sync-time reads.

    /// \brief Returns every context object that is a \c T or derives from it.
    ///
    /// Results are ordered by context ID.
    template <IsContextObject T> [[nodiscard]] kira::SmallVector<Ref<T const>> getObjects() const {
        if constexpr (IsIndexedObject<T>)
            return getIndexedObjects<T>(getMap<T>());

        kira::SmallVector<Ref<T const>> result;
        for (auto const &entry : objects_)
            if (auto typed = entry.second.template dynamicCast<T const>())
                result.push_back(std::move(typed));

        std::ranges::sort(result, {}, [](auto const &object) { return object->getContextId(); });
        return result;
    }

    /// \brief Returns the number of objects owned by this context.
    [[nodiscard]] std::size_t getNumContextObjects() const noexcept { return objects_.size(); }

    /// \brief Returns the index assigned to \p contextId in the map of \c T's kind.
    ///
    /// A removed object keeps its index until \c clearDirty.
    ///
    /// \throw std::out_of_range If \p contextId is not in that map.
    template <IsIndexedObject T>
    [[nodiscard]] ContextIndexMap::Index getIndex(std::size_t contextId) const {
        return getMap<T>().getIndex(contextId);
    }

    /// \brief Returns the index assigned to \p contextId in the map of \c T's kind, or nothing.
    template <IsIndexedObject T>
    [[nodiscard]] std::optional<ContextIndexMap::Index> findIndex(std::size_t contextId) const {
        auto const &entries = getMap<T>().entries_;
        auto const iterator = entries.find(contextId);
        if (iterator == entries.end())
            return std::nullopt;
        return iterator->second;
    }

    /// \brief Returns one past the largest index ever assigned in the map of \c T's kind.
    template <IsIndexedObject T>
    [[nodiscard]] ContextIndexMap::Index getIndexLimit() const noexcept {
        return getMap<T>().getIndexLimit();
    }

    /// \brief Returns the active integrator, or an empty reference.
    [[nodiscard]] Ref<PathIntegrator const> getActiveIntegrator() const;

    /// \brief Returns the active sampler, or an empty reference.
    [[nodiscard]] Ref<Sampler const> getActiveSampler() const;

    /// \brief Returns the active environment map, or an empty reference.
    [[nodiscard]] Ref<EnvMapLight const> getActiveEnvMap() const;

    /// \brief Returns the medium that fills the world, or an empty reference for vacuum.
    [[nodiscard]] Ref<Medium const> getWorldMedium() const;

    /// \brief Returns the context changes since the last \c clearDirty.
    [[nodiscard]] DirtyBits getDirtyBits() const noexcept { return dirtyBits_; }

    /// \brief Returns the IDs of objects added since the last \c clearDirty.
    [[nodiscard]] std::unordered_set<std::size_t> const &getAddedIds() const noexcept {
        return addedIds_;
    }

    /// \brief Returns the IDs of objects dirtied since the last \c clearDirty.
    [[nodiscard]] std::unordered_set<std::size_t> const &getDirtiedIds() const noexcept {
        return dirtiedIds_;
    }

    /// \brief Returns the IDs of objects removed since the last \c clearDirty.
    [[nodiscard]] std::unordered_set<std::size_t> const &getRemovedIds() const noexcept {
        return removedIds_;
    }

    /// \brief Returns the scene version.
    ///
    /// Every change to the scene increases it, so equal versions mean an equal scene. A change may
    /// increase it more than once, and \c clearDirty does not change it.
    [[nodiscard]] std::uint64_t getVersion() const noexcept {
        return version_.load(std::memory_order_relaxed);
    }

    /// \brief Returns the version at the last \c clearDirty.
    ///
    /// The tracked changes cover every change made after this version. A consumer that last
    /// synced an older version cannot rely on them, and must compare against the live objects.
    [[nodiscard]] std::uint64_t getClearedVersion() const noexcept { return clearedVersion_; }

public:
    // Change tracking boundary.

    /// \brief Zeroes the bits of every dirtied object, erases the index of every removed object,
    ///        empties the three sets, and clears the context bits.
    ///
    /// Stores the current version as the cleared version, and leaves the version unchanged. An
    /// exception leaves the tracked changes in place, so a later call can finish the clear.
    void clearDirty();

public:
    // Resources.

    [[nodiscard]] GridAssetPool &getGridAssetPool() noexcept { return gridAssetPool_; }
    [[nodiscard]] ImageAssetPool &getImageAssetPool() noexcept { return imageAssetPool_; }
    [[nodiscard]] ShaderAssetPool &getShaderAssetPool() noexcept { return shaderAssetPool_; }

private:
    explicit Context(std::unique_ptr<FileSystem const> fileSystem);

    [[nodiscard]] std::size_t allocateId() noexcept {
        return nextId_.fetch_add(1, std::memory_order_relaxed);
    }

    /// \brief Records that the scene changed.
    void bumpVersion() noexcept { version_.fetch_add(1, std::memory_order_relaxed); }

    /// \brief Records a change to the context's own state, such as an active slot.
    void markDirty(DirtyBits bits) noexcept;

    /// \brief Removes object \p contextId from the scene and records it as removed.
    ///
    /// An exception leaves the context unchanged.
    ///
    /// \pre The object is in \c objects_.
    void reclaim(std::size_t contextId);

    template <IsIndexedObject T> [[nodiscard]] ContextIndexMap const &getMap() const noexcept {
        return indices_[static_cast<std::size_t>(T::indexedKind)];
    }

    /// \brief Returns the objects of \p indices that are a \c T, ordered by ID.
    ///
    /// A \c T below the kind's base class selects only part of the map. A removed object
    /// keeps its entry until \c clearDirty and is skipped.
    template <IsContextObject T>
    [[nodiscard]] kira::SmallVector<Ref<T const>>
    getIndexedObjects(ContextIndexMap const &indices) const {
        kira::SmallVector<Ref<T const>> result;
        result.reserve(indices.size());
        for (auto const &[contextId, unused] : indices.entries_)
            if (auto const iterator = objects_.find(contextId); iterator != objects_.end())
                if (auto typed = iterator->second.template dynamicCast<T const>())
                    result.push_back(std::move(typed));
        return result;
    }

    mutable std::mutex mutex_;

    std::unordered_map<std::size_t, Ref<ContextObject>> objects_;
    std::array<ContextIndexMap, numIndexedKinds> indices_;
    Ref<PathIntegrator const> activeIntegrator_;
    Ref<Sampler const> activeSampler_;
    Ref<EnvMapLight const> activeEnvMap_;
    Ref<Medium const> worldMedium_;
    std::unique_ptr<FileSystem const> fileSystem_;
    GridAssetPool gridAssetPool_;
    ImageAssetPool imageAssetPool_;
    ShaderAssetPool shaderAssetPool_;
    /// Next context ID. Transactions on different threads allocate IDs concurrently.
    std::atomic_size_t nextId_{0};

    /// IDs of objects created since the last \c clearDirty and still in the scene. A created object
    /// is born clean, so it enters \c dirtiedIds_ only when a setter changes it.
    ///
    /// Every ID in this set and in \c dirtiedIds_ is in \c objects_. A removed ID appears only in
    /// \c removedIds_.
    std::unordered_set<std::size_t> addedIds_;

    /// IDs of objects that recorded a bit since the last \c clearDirty and are still in the scene.
    /// An object enters when its first bit is recorded.
    std::unordered_set<std::size_t> dirtiedIds_;

    /// IDs of objects removed since the last \c clearDirty. Each ID keeps its index entry until
    /// then.
    std::unordered_set<std::size_t> removedIds_;
    DirtyBits dirtyBits_{DirtyBits::None};

    /// Scene version. Setters bump it concurrently without the lock.
    std::atomic_uint64_t version_{0};

    /// Version at the last \c clearDirty.
    std::uint64_t clearedVersion_{0};
};

template <> inline constexpr bool isEnumFlags<Context::DirtyBits> = true;
} // namespace flux
