#pragma once

#include <nanovdb/HostBuffer.h>
#include <nanovdb/NanoVDB.h>

#include <cstddef>
#include <functional>
#include <span>
#include <string>

#include "flux/Core/ConcurrentPool.h"
#include "flux/Core/Object.h"
#include "flux/Core/ResolvedPath.h"

namespace flux {
class FileSystem;

struct GridAssetSpec {
    ResolvedPath resolvedPath;
    std::string gridName;

    [[nodiscard]] friend bool operator==(GridAssetSpec const &, GridAssetSpec const &) = default;
};

/// \brief An immutable NanoVDB grid.
///
/// Each node with active values stores their bounds, and the minimum and maximum of each channel.
class GridAsset final : public RefCountedBase<GridAsset> {
    friend class GridAssetPool;

public:
    /// \brief Returns the ID of this asset. IDs never repeat.
    [[nodiscard]] std::size_t getId() const noexcept { return id_; }

    [[nodiscard]] nanovdb::Map const &getMap() const noexcept {
        return buffer_.data<nanovdb::GridData const>()->mMap;
    }
    [[nodiscard]] std::span<std::byte const> getBytes() const noexcept {
        return {buffer_.data<std::byte>(), buffer_.size()};
    }

    /// \brief Calls a function with the typed grid.
    template <typename Function> auto dispatch(Function const &function) const {
        auto const type = buffer_.data<nanovdb::GridData const>()->mGridType;
        if (type == nanovdb::GridType::Float)
            return function(*buffer_.data<nanovdb::FloatGrid const>());
        if (type == nanovdb::GridType::Fp8)
            return function(*buffer_.data<nanovdb::Fp8Grid const>());
        if (type == nanovdb::GridType::Fp16)
            return function(*buffer_.data<nanovdb::Fp16Grid const>());
        return function(*buffer_.data<nanovdb::Vec3fGrid const>());
    }

    /// \brief Returns the active voxel bounds expanded by one voxel on each side.
    [[nodiscard]] nanovdb::CoordBBox getPaddedBounds() const {
        return dispatch([](auto const &grid) { return grid.indexBBox().expandBy(1); });
    }

private:
    explicit GridAsset(nanovdb::HostBuffer buffer);

    std::size_t id_;
    nanovdb::HostBuffer buffer_;
};

/// \brief Shares a named grid within one context.
class GridAssetPool {
public:
    explicit GridAssetPool(FileSystem const *fileSystem = nullptr) noexcept
        : fileSystem_{fileSystem} {}

    /// \brief Returns the shared asset for \p spec.
    /// \throw kira::Anyhow If the grid cannot be read.
    [[nodiscard]] Ref<GridAsset const> getOrCreate(GridAssetSpec const &spec);

    /// \brief Drops assets referenced only by this pool.
    /// \pre No call to \c getOrCreate runs concurrently.
    void collectGarbage();

private:
    struct SpecHash {
        [[nodiscard]] std::size_t operator()(GridAssetSpec const &spec) const noexcept {
            auto const pathHash{std::hash<std::string>{}(spec.resolvedPath.getPathString())};
            return pathHash * 31U + std::hash<std::string>{}(spec.gridName);
        }
    };

    FileSystem const *fileSystem_;
    ConcurrentPool<GridAssetSpec, Ref<GridAsset const>, SpecHash> assets_;
};
} // namespace flux
