#include "flux/Scene/Volume.h"

#include <algorithm>
#include <array>
#include <string>
#include <string_view>
#include <type_traits>

#include "flux/Core/Logging.h"
#include "flux/Core/MathUtils.h"
#include "flux/Core/ResolvedPath.h"
#include "flux/Scene/GridAsset.h"
#include "flux/Scene/TXContext.h"
#include "flux/Scene/VolumeImpl.h"
#include "kira/Anyhow.h"

namespace flux {
namespace {
[[nodiscard]] Vec3f toVec3f(nanovdb::Vec3f const &value) { return {value[0], value[1], value[2]}; }

[[nodiscard]] std::array<float, 2> usePair(kira::Properties const &props, std::string_view name) {
    auto const values = props.use_array_view(name);
    if (values.size() != 2)
        throw kira::Anyhow("BlackbodyVolume: {} requires two numbers", name);
    return {values.get<float>(0), values.get<float>(1)};
}
} // namespace

Volume::~Volume() = default;

std::array<float, 12> Volume::getTransform() const noexcept {
    return {1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F};
}

Ref<Volume> Volume::create(TXContext &tx, kira::Properties const &props) {
    auto const type = props.use<std::string>("type");
    if (type == "constant")
        return tx.create<ConstantVolume>(useSpectrum(props, "value"));
    if (type == "box")
        return tx.create<BoxVolume>();
    if (type == "grid")
        return tx.create<GridVolume>(props);
    if (type == "blackbody")
        return tx.create<BlackbodyVolume>(props);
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
    return gridAsset_->dispatch([&](auto const &grid) { return makeImpl(&grid); });
}

Volume::Impl GridVolume::makeImpl(nanovdb::GridData const *grid) const noexcept {
    auto const paddedBounds = gridAsset_->getPaddedBounds();
    Bounds3f const bounds{
        .lower = toVec3f(nanovdb::Vec3f{paddedBounds.min()}),
        .upper = toVec3f(nanovdb::Vec3f{paddedBounds.max()}),
    };

    return gridAsset_->dispatch([&]<typename T>(nanovdb::NanoGrid<T> const &) -> Volume::Impl {
        auto const *typedGrid = static_cast<nanovdb::NanoGrid<T> const *>(grid);
        if constexpr (std::is_same_v<T, float>)
            return {
                .type = VolumeType::FloatGrid,
                .bounds = bounds,
                .storage = {.floatGrid = {.grid = typedGrid}},
            };
        else if constexpr (std::is_same_v<T, nanovdb::Fp8>)
            return {
                .type = VolumeType::Fp8Grid,
                .bounds = bounds,
                .storage = {.fp8Grid = {.grid = typedGrid}},
            };
        else if constexpr (std::is_same_v<T, nanovdb::Fp16>)
            return {
                .type = VolumeType::Fp16Grid,
                .bounds = bounds,
                .storage = {.fp16Grid = {.grid = typedGrid}},
            };
        else
            return {
                .type = VolumeType::Vec3fGrid,
                .bounds = bounds,
                .storage = {.vec3fGrid = {.grid = typedGrid}},
            };
    });
}

Spectrum GridVolume::getActiveMax() const noexcept {
    return getImpl().toColor(gridAsset_->dispatch([](auto const &grid) {
        return toVec3f(nanovdb::Vec3f{grid.tree().root().maximum()}).max(0.0F);
    }));
}

std::array<float, 12> GridVolume::getTransform() const noexcept {
    auto const &matF = gridAsset_->getMap().mMatF;
    auto const &vecF = gridAsset_->getMap().mVecF;
    std::array<float, 12> const transform{
        matF[0], matF[1], matF[2], vecF[0], //
        matF[3], matF[4], matF[5], vecF[1], //
        matF[6], matF[7], matF[8], vecF[2],
    };
    return makeInvertible(transform);
}

BlackbodyVolume::BlackbodyVolume(TXContext &tx, kira::Properties const &props)
    : GridVolume(tx, props) {
    constexpr float minHottest{1000.0F};
    auto const kelvin = usePair(props, "kelvin");
    auto const range = props.contains("range") ? usePair(props, "range") : std::array{0.0F, 1.0F};
    float const hottest{std::max(kelvin[1], minHottest)};
    if (hottest != kelvin[1])
        LogWarn("BlackbodyVolume: {} K is too cold to scale by, using {} K", kelvin[1], hottest);
    float const coldest{std::min(kelvin[0], hottest)};
    if (coldest != kelvin[0])
        LogWarn("BlackbodyVolume: kelvin falls from {} K, using {} K", kelvin[0], coldest);
    bool const rises{range[0] < range[1]};
    if (!rises)
        LogWarn("BlackbodyVolume: range does not rise, using {} K for every voxel", hottest);

    impl_ = {
        .hottest = hottest,
        .hottestVoxel = range[1],
        .slope = rises ? (hottest - coldest) / (range[1] - range[0]) : 0.0F,
        .scale = 1.0F / luminance(detail::blackbody(hottest)),
    };
}

Volume::Impl BlackbodyVolume::makeImpl(nanovdb::GridData const *grid) const noexcept {
    auto impl = GridVolume::makeImpl(grid);
    impl.isBlackbody = true;
    impl.blackbody = impl_;
    return impl;
}
} // namespace flux
