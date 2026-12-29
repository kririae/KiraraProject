#pragma once

#include <cuda/std/variant>
#include <type_traits>
#include <utility>

#include "flux/Core/Math.h"
#include "flux/Scene/RenderObject.h"
#include "kira/Compiler.h"
#include "kira/Properties.h"

namespace flux {
/// \brief A scalar field in local coordinates.
class Volume : public RenderObject {
    friend class TXContext;

protected:
    explicit Volume(TXContext &tx) : RenderObject(tx) {}

public:
    struct Impl;

    [[nodiscard]] virtual Impl getImpl() const noexcept = 0;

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

/// \brief A field that is one everywhere.
struct ConstantVolume {};

struct BoxVolume::Impl {
    /// \brief Shortens an interval of distances along a ray to its part inside the unit cube.
    ///
    /// The interval has length zero if no part lies inside. \p direction may have any length, or be
    /// zero.
    KIRA_HOST_DEVICE void intersect(
        Vec3f const &origin, Vec3f const &direction, float &minDistance, float &maxDistance
    ) const noexcept;
};

struct Volume::Impl : cuda::std::variant<ConstantVolume, BoxVolume::Impl> {
    using Base = cuda::std::variant<ConstantVolume, BoxVolume::Impl>;
    using Base::Base;

public:
    template <typename Function>
    KIRA_HOST_DEVICE decltype(auto) dispatch(Function &&function) const noexcept {
        return cuda::std::visit(std::forward<Function>(function), static_cast<Base const &>(*this));
    }
};

static_assert(std::is_standard_layout_v<Volume::Impl>);
static_assert(std::is_trivially_copyable_v<Volume::Impl>);
} // namespace flux
