#pragma once

#include <nanovdb/NanoVDB.h>

#include <array>
#include <cstdint>
#include <string_view>
#include <type_traits>

#include "flux/Core/Bounds.h"
#include "flux/Core/Math.h"
#include "flux/Scene/RenderObject.h"
#include "kira/Compiler.h"
#include "kira/Properties.h"

namespace flux {
class GridAsset;

enum class VolumeType : std::uint8_t {
    Constant,
    Box,
    FloatGrid,
    Fp8Grid,
    Fp16Grid,
    Vec3fGrid,
};

/// \brief A nonnegative field in local coordinates.
class Volume : public RenderObject {
    friend class TXContext;

protected:
    explicit Volume(TXContext &tx) : RenderObject(tx) {}

public:
    struct Impl;

    ~Volume() override;

    /// \brief Creates a volume from a property.
    ///
    /// A number or a color gives a ConstantVolume. A table selects a volume by its \c type.
    ///
    /// \param defaultValue Constant value if the property is missing.
    [[nodiscard]] static Ref<Volume const> resolve(
        TXContext &tx, kira::Properties const &parent, std::string_view name,
        Spectrum const &defaultValue
    );

    /// \brief Returns the field, with any grid in host memory.
    [[nodiscard]] virtual Impl getImpl() const noexcept = 0;

    /// \brief Returns the maximum of each channel over active values.
    [[nodiscard]] virtual Spectrum getActiveMax() const noexcept = 0;

    /// \brief Returns the row-major 3x4 transform from volume space to the medium, by default the
    /// identity.
    [[nodiscard]] virtual std::array<float, 12> getTransform() const noexcept;

private:
    [[nodiscard]] static Ref<Volume> create(TXContext &tx, kira::Properties const &props);
};

/// \brief A field with one value everywhere.
///
/// \par Properties
/// - \c value: number or RGB color.
class ConstantVolume final : public Volume {
    friend class TXContext;

public:
    [[nodiscard]] Volume::Impl getImpl() const noexcept override;
    [[nodiscard]] Spectrum getActiveMax() const noexcept override { return value_; }

private:
    ConstantVolume(TXContext &tx, Spectrum const &value);

    Spectrum value_;
};

/// \brief A field that is one inside the unit cube and zero outside.
class BoxVolume final : public Volume {
    friend class TXContext;

public:
    [[nodiscard]] Volume::Impl getImpl() const noexcept override;
    [[nodiscard]] Spectrum getActiveMax() const noexcept override { return Spectrum{1.0F}; }

private:
    explicit BoxVolume(TXContext &tx) : Volume(tx) {}
};

/// \brief A trilinearly filtered field of voxels, which is zero outside the grid.
///
/// In volume space, the voxels lie at integer points. The transform of the NanoVDB file maps that
/// space to the medium.
///
/// \par Properties
/// - \c path: NanoVDB file.
/// - \c grid: optional name of a grid in the file, defaults to \c density.
class GridVolume : public Volume {
    friend class TXContext;

public:
    template <typename T> struct Impl;

    ~GridVolume() override;

    [[nodiscard]] Ref<GridAsset const> const &getGridAsset() const noexcept { return gridAsset_; }

    [[nodiscard]] Volume::Impl getImpl() const noexcept override;

    /// \pre \p grid points to the grid of this volume, or to a copy of it.
    [[nodiscard]] virtual Volume::Impl makeImpl(nanovdb::GridData const *grid) const noexcept;

    [[nodiscard]] Spectrum getActiveMax() const noexcept override;

    [[nodiscard]] std::array<float, 12> getTransform() const noexcept override;

protected:
    GridVolume(TXContext &tx, kira::Properties const &props);

private:
    Ref<GridAsset const> gridAsset_;
};

template <typename T> struct GridVolume::Impl {
    using Value = std::conditional_t<std::is_same_v<T, nanovdb::Vec3f>, Spectrum, float>;

    using Accessor = nanovdb::ReadAccessor<T, 1, 2>;

    nanovdb::NanoGrid<T> const *grid{};

public:
    [[nodiscard]] KIRA_HOST_DEVICE Accessor getAccessor() const noexcept { return Accessor{*grid}; }

    /// \brief Returns the value of one voxel, or zero if it is negative.
    ///
    /// For uniform \p u in \f$[0,1)^3\f$, the expected value is the trilinear interpolation of the
    /// clamped voxels at \p volumePosition.
    ///
    /// \pre \p volumePosition is inside the bounds of the volume.
    [[nodiscard]] KIRA_HOST_DEVICE inline Value
    sample(Accessor const &accessor, Vec3f const &volumePosition, Vec3f const &u) const noexcept;
};

/// \brief The light of black bodies, whose temperatures are the voxels of a grid.
///
/// The luminance is one at the second temperature of \c kelvin, and follows that of a black body
/// at the others. A voxel of zero gives no light.
///
/// \par Properties
/// - \c path, \c grid: as for \c GridVolume.
/// - \c kelvin: two rising temperatures. Others follow from the voxels linearly.
/// - \c range: optional rising voxel values at the two temperatures, defaults to 0 and 1.
class BlackbodyVolume final : public GridVolume {
    friend class TXContext;

public:
    struct Impl {
        /// The second temperature of \c kelvin, and the voxel value that has it.
        float hottest{};
        float hottestVoxel{};

        /// Increase of the temperature per unit of a voxel. Not negative.
        float slope{};

        /// Factor on \c detail::blackbody.
        float scale{};

        friend bool operator==(Impl const &, Impl const &) = default;

        /// \brief Returns the color of a voxel. No channel falls where \p voxel rises.
        [[nodiscard]] KIRA_HOST_DEVICE inline Spectrum toColor(float voxel) const noexcept;
    };

    [[nodiscard]] Volume::Impl makeImpl(nanovdb::GridData const *grid) const noexcept override;

private:
    BlackbodyVolume(TXContext &tx, kira::Properties const &props);

    Impl impl_;
};

struct Volume::Impl {
    VolumeType type{VolumeType::Constant};

    /// The field is zero outside. Unused for a constant.
    Bounds3f bounds{};

    union Storage {
        Spectrum constant;
        GridVolume::Impl<float> floatGrid;
        GridVolume::Impl<nanovdb::Fp8> fp8Grid;
        GridVolume::Impl<nanovdb::Fp16> fp16Grid;
        GridVolume::Impl<nanovdb::Vec3f> vec3fGrid;
    } storage{.constant = Spectrum{1.0F}};

    /// Whether \c blackbody maps the voxels.
    bool isBlackbody{};
    BlackbodyVolume::Impl blackbody{};

public:
    /// \brief Returns the color that a voxel stands for. No channel falls where \p voxel rises.
    [[nodiscard]] KIRA_HOST_DEVICE inline Vec3f toColor(Vec3f const &voxel) const noexcept;

    /// \brief Returns the value at a point as a color.
    ///
    /// For a grid, it is a random estimate that depends only on the position.
    [[nodiscard]] KIRA_HOST_DEVICE inline Vec3f eval3f(Vec3f const &volumePosition) const noexcept;

    /// \brief Returns the value at a point as a color.
    ///
    /// For a grid, it is an estimate whose random numbers are \p uFilter.
    ///
    /// \pre \p uFilter is uniform in \f$[0,1)^3\f$.
    [[nodiscard]] KIRA_HOST_DEVICE inline Vec3f
    eval3f(Vec3f const &volumePosition, Vec3f const &uFilter) const noexcept;

    [[nodiscard]] KIRA_HOST_DEVICE bool isGrid() const noexcept {
        return type != VolumeType::Constant && type != VolumeType::Box;
    }

    /// \brief Calls a function with the typed grid, which holds the voxels before \c toColor.
    /// \pre The field is a grid.
    template <typename Function>
    KIRA_HOST_DEVICE auto dispatch(Function const &function) const noexcept {
        if (type == VolumeType::FloatGrid)
            return function(storage.floatGrid);
        if (type == VolumeType::Fp8Grid)
            return function(storage.fp8Grid);
        if (type == VolumeType::Fp16Grid)
            return function(storage.fp16Grid);
        return function(storage.vec3fGrid);
    }
};

static_assert(std::is_standard_layout_v<Volume::Impl>);
static_assert(std::is_trivially_copyable_v<Volume::Impl>);
} // namespace flux
