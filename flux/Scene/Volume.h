#pragma once

#include <nanovdb/NanoVDB.h>

#include <array>
#include <cstdint>
#include <type_traits>

#include "flux/Core/Bounds.h"
#include "flux/Core/Ray.h"
#include "flux/Scene/RenderObject.h"
#include "kira/Compiler.h"
#include "kira/Properties.h"

namespace flux {
class GridAsset;

enum class VolumeType : std::uint8_t {
    Constant,
    Box,
    Grid,
};

/// \brief A scalar field in local coordinates.
class Volume : public RenderObject {
    friend class TXContext;

protected:
    explicit Volume(TXContext &tx) : RenderObject(tx) {}

public:
    struct Impl;

    ~Volume() override;

    [[nodiscard]] virtual Impl getImpl() const noexcept = 0;

    /// \brief Returns the row-major 3x4 transform from volume space to the medium, by default the
    /// identity.
    [[nodiscard]] virtual std::array<float, 12> getTransform() const noexcept;

private:
    [[nodiscard]] static Ref<Volume> create(TXContext &tx, kira::Properties const &props);
};

/// \brief A field that is one inside the unit cube and zero outside.
class BoxVolume final : public Volume {
    friend class TXContext;

public:
    struct Impl;

    [[nodiscard]] Volume::Impl getImpl() const noexcept override;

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
/// - \c grid: optional name of a float grid in the file, defaults to \c density.
class GridVolume final : public Volume {
    friend class TXContext;

public:
    struct Impl;

    ~GridVolume() override;

    [[nodiscard]] Ref<GridAsset const> const &getGridAsset() const noexcept { return gridAsset_; }

    /// \brief Returns the field over the grid in host memory.
    [[nodiscard]] Volume::Impl getImpl() const noexcept override;

    [[nodiscard]] std::array<float, 12> getTransform() const noexcept override;

private:
    GridVolume(TXContext &tx, kira::Properties const &props);

    Ref<GridAsset const> gridAsset_;
};

/// \brief A field that is one everywhere.
struct ConstantVolume {
    /// Whether the field is one everywhere inside its bounds.
    static constexpr bool isConstant{true};

    /// \brief Shortens \p volumeRay to its part inside the bounds of the field.
    [[nodiscard]] KIRA_HOST_DEVICE static Ray clipRay(Ray const &volumeRay) noexcept {
        return volumeRay;
    }
};

struct BoxVolume::Impl {
    static constexpr bool isConstant{true};

    [[nodiscard]] KIRA_HOST_DEVICE static inline Ray clipRay(Ray const &volumeRay) noexcept;
};

struct GridVolume::Impl {
    static constexpr bool isConstant{false};

    /// Remembers the upper internal node of the last lookup.
    using Accessor = nanovdb::ReadAccessor<float, 2>;

    nanovdb::FloatGrid const *grid{};

    /// Bounds outside which the field is zero.
    Bounds3f bounds{};

    /// Largest active value, or zero if all are negative.
    float maxValue{};

public:
    [[nodiscard]] KIRA_HOST_DEVICE inline Ray clipRay(Ray const &volumeRay) const noexcept;

    [[nodiscard]] KIRA_HOST_DEVICE Accessor getAccessor() const noexcept { return Accessor{*grid}; }

    /// \brief Returns the value of one voxel, clamped to \f$[0,\text{maxValue}]\f$.
    ///
    /// For uniform \p u in \f$[0,1)^3\f$, the expected value is the trilinear interpolation of the
    /// clamped voxels at \p volumePosition.
    ///
    /// \pre \p volumePosition is inside \c bounds.
    [[nodiscard]] KIRA_HOST_DEVICE inline float
    sample(Accessor const &accessor, Vec3f const &volumePosition, Vec3f const &u) const noexcept;
};

struct Volume::Impl {
    VolumeType type{VolumeType::Constant};

    union Storage {
        ConstantVolume constant;
        BoxVolume::Impl box;
        GridVolume::Impl grid;
    } storage{.constant = {}};

public:
    template <typename Function>
    KIRA_HOST_DEVICE auto dispatch(Function const &function) const noexcept {
        if (type == VolumeType::Constant)
            return function(storage.constant);
        if (type == VolumeType::Box)
            return function(storage.box);
        return function(storage.grid);
    }
};

static_assert(std::is_standard_layout_v<Volume::Impl>);
static_assert(std::is_trivially_copyable_v<Volume::Impl>);
} // namespace flux
