#include "flux/Scene/Volume.h"

#include <algorithm>
#include <string>
#include <type_traits>

#include "flux/Core/Logging.h"
#include "flux/Core/ResolvedPath.h"
#include "flux/Scene/GridAsset.h"
#include "flux/Scene/TXContext.h"
#include "kira/Anyhow.h"

namespace flux {
namespace {
[[nodiscard]] Vec3f toVec3f(nanovdb::Vec3f const &value) { return {value[0], value[1], value[2]}; }
} // namespace

Volume::~Volume() = default;

std::array<float, 12> Volume::getTransform() const noexcept {
    return {1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F};
}

float Volume::Impl::getMaxValue() const noexcept {
    if (type == VolumeType::Constant)
        return storage.constant.hmax();
    if (type == VolumeType::Box)
        return 1.0F;
    return type == VolumeType::FloatGrid ? storage.floatGrid.maxValue
                                         : storage.vec3fGrid.maxValue.hmax();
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
    auto const minValue = gridAsset_->dispatch([](auto const &grid) {
        return nanovdb::Vec3f{grid.tree().root().minimum()}.min();
    });
    if (minValue < 0.0F)
        LogWarn(
            "GridVolume: grid '{}' of '{}' has negative values, using 0", spec.gridName,
            spec.resolvedPath.getPathString()
        );
}

GridVolume::~GridVolume() = default;

Volume::Impl GridVolume::getImpl() const noexcept {
    return gridAsset_->dispatch([&](auto const &grid) { return makeImpl(*gridAsset_, &grid); });
}

Volume::Impl GridVolume::makeImpl(GridAsset const &asset, nanovdb::GridData const *grid) noexcept {
    return asset.dispatch([&]<typename T>(nanovdb::NanoGrid<T> const &hostGrid) -> Volume::Impl {
        // The filter reaches one voxel past the active ones.
        auto const indexBounds = hostGrid.indexBBox().expandBy(1);
        Bounds3f const bounds{
            .lower = toVec3f(nanovdb::Vec3f{indexBounds.min()}),
            .upper = toVec3f(nanovdb::Vec3f{indexBounds.max()}),
        };

        auto const maxValue = hostGrid.tree().root().maximum();
        auto const *typedGrid = static_cast<nanovdb::NanoGrid<T> const *>(grid);
        if constexpr (std::is_same_v<T, float>)
            return {
                .type = VolumeType::FloatGrid,
                .bounds = bounds,
                .storage = {.floatGrid = {.grid = typedGrid, .maxValue = std::max(maxValue, 0.0F)}},
            };
        else
            return {
                .type = VolumeType::Vec3fGrid,
                .bounds = bounds,
                .storage = {
                    .vec3fGrid = {.grid = typedGrid, .maxValue = toVec3f(maxValue).max(0.0F)}
                },
            };
    });
}

std::array<float, 12> GridVolume::getTransform() const noexcept {
    auto const &matF = gridAsset_->getMap().mMatF;
    auto const &vecF = gridAsset_->getMap().mVecF;
    return {
        matF[0], matF[1], matF[2], vecF[0], //
        matF[3], matF[4], matF[5], vecF[1], //
        matF[6], matF[7], matF[8], vecF[2],
    };
}
} // namespace flux
