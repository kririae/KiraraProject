#include "flux/Scene/Volume.h"

#include <algorithm>
#include <string>

#include "flux/Core/Logging.h"
#include "flux/Core/ResolvedPath.h"
#include "flux/Scene/GridAsset.h"
#include "flux/Scene/TXContext.h"
#include "kira/Anyhow.h"

namespace flux {
Volume::~Volume() = default;

std::array<float, 12> Volume::getTransform() const noexcept {
    return {1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F};
}

float Volume::Impl::getMaxValue() const noexcept {
    if (type == VolumeType::Constant)
        return storage.constant.hmax();
    if (type == VolumeType::Box)
        return 1.0F;
    return storage.grid.maxValue;
}

Ref<Volume> Volume::create(TXContext &tx, kira::Properties const &props) {
    auto const type = props.use<std::string>("type");
    if (type == "constant")
        return tx.create<ConstantVolume>(useSpectrum(props, "value"));
    if (type == "box")
        return tx.create<BoxVolume>();
    if (type == "grid")
        return tx.create<GridVolume>(props);
    throw kira::Anyhow("Volume: unsupported type '{}'", type);
}

Ref<Volume const> Volume::resolve(
    TXContext &tx, kira::Properties const &parent, std::string_view name,
    Spectrum const &defaultValue
) {
    if (!parent.contains(name))
        return tx.create<ConstantVolume>(defaultValue);
    if (parent.is_type_of<kira::Properties>(name))
        return tx.create<Volume>(parent.use_view(name));
    return tx.create<ConstantVolume>(useSpectrum(parent, name));
}

ConstantVolume::ConstantVolume(TXContext &tx, Spectrum const &value)
    : Volume(tx), value_(value.max(0.0F)) {
    if (value.hmin() < 0.0F)
        LogWarn("ConstantVolume: the value has negative channels, using 0");
}

Volume::Impl ConstantVolume::getImpl() const noexcept {
    return {.type = VolumeType::Constant, .storage = {.constant = value_}};
}

Volume::Impl BoxVolume::getImpl() const noexcept {
    return {.type = VolumeType::Box, .bounds = {.lower = Vec3f{0.0F}, .upper = Vec3f{1.0F}}};
}

GridVolume::GridVolume(TXContext &tx, kira::Properties const &props) : Volume(tx) {
    GridAssetSpec const spec{
        .resolvedPath =
            ResolvedPath{createIdentifier(props.use<std::string>("path"), tx.getAnchor())},
        .gridName = props.use_or<std::string>("grid", "density"),
    };
    gridAsset_ = tx.getGridAssetPool().getOrCreate(spec);
    if (gridAsset_->getGrid().tree().root().minimum() < 0.0F)
        LogWarn(
            "GridVolume: grid '{}' of '{}' has negative values, using 0", spec.gridName,
            spec.resolvedPath.getPathString()
        );
}

GridVolume::~GridVolume() = default;

Volume::Impl GridVolume::getImpl() const noexcept {
    auto const &grid = gridAsset_->getGrid();
    // The filter reaches one voxel past the active ones.
    auto const bounds = grid.indexBBox().expandBy(1);
    nanovdb::Vec3f const lower{bounds.min()};
    nanovdb::Vec3f const upper{bounds.max()};
    return {
        .type = VolumeType::Grid,
        .bounds =
            {.lower = {lower[0], lower[1], lower[2]}, .upper = {upper[0], upper[1], upper[2]}},
        .storage = {
            .grid = {.grid = &grid, .maxValue = std::max(grid.tree().root().maximum(), 0.0F)}
        },
    };
}

std::array<float, 12> GridVolume::getTransform() const noexcept {
    auto const &map = gridAsset_->getGrid().map();
    auto const &m = map.mMatF;
    auto const &t = map.mVecF;
    return {m[0], m[1], m[2], t[0], m[3], m[4], m[5], t[1], m[6], m[7], m[8], t[2]};
}
} // namespace flux
