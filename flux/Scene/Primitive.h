#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>

#include "flux/Core/Bounds.h"
#include "flux/Core/EnumFlags.h"
#include "flux/Core/Ray.h"
#include "flux/Scene/RenderObject.h"
#include "kira/Compiler.h"
#include "kira/Properties.h"

namespace flux {
class BSDF;
class EDF;
class Geometry;

/// \brief Places geometry and its shading models in a scene.
///
/// Geometry is required. An empty BSDF or EDF reference removes that binding.
/// All bound objects must belong to the same Context as the primitive.
///
/// The transform is a row-major 3x4 object-to-world matrix. Object and instance
/// IDs are host labels, may repeat, and default to -1.
///
/// Properties accept inline geometry, BSDF and EDF definitions or references
/// by \c geometry_ctx_id, \c bsdf_ctx_id and \c edf_ctx_id. The \c visibility
/// property selects "none", "camera", "secondary" or "all" (default).
class Primitive final : public RenderObject {
    friend class TXContext;

public:
    struct Impl;

    enum class DirtyBits : std::uint32_t { // NOLINT
        None = 0,
        Geometry = 1U << 0U,
        BSDF = 1U << 1U,
        EDF = 1U << 2U,
        Transform = 1U << 3U,
        Visibility = 1U << 4U,
        ObjectId = 1U << 5U,
        InstanceId = 1U << 6U,
    };

    static constexpr IndexedKind indexedKind = IndexedKind::Primitive;

    ~Primitive() override;

    [[nodiscard]] std::optional<IndexedKind> getIndexedKind() const noexcept override {
        return indexedKind;
    }

    [[nodiscard]] bool isRoot() const noexcept override { return true; }

    [[nodiscard]] Ref<Geometry const> getGeometry() const noexcept;
    void setGeometry(Ref<Geometry const> geometry);

    [[nodiscard]] Ref<BSDF const> getBSDF() const noexcept;
    void setBSDF(Ref<BSDF const> bsdf);

    [[nodiscard]] Ref<EDF const> getEDF() const noexcept;
    void setEDF(Ref<EDF const> edf);

    [[nodiscard]] std::array<float, 12> const &getTransform() const noexcept { return transform_; }
    void setTransform(std::array<float, 12> const &transform) {
        setIfDifferent(transform_, transform, DirtyBits::Transform);
    }

    [[nodiscard]] RayVisibility getRayVisibility() const noexcept { return rayVisibility_; }
    void setRayVisibility(RayVisibility visibility) {
        setIfDifferent(rayVisibility_, visibility, DirtyBits::Visibility);
    }

    [[nodiscard]] std::int32_t getObjectId() const noexcept { return objectId_; }
    void setObjectId(std::int32_t objectId) {
        setIfDifferent(objectId_, objectId, DirtyBits::ObjectId);
    }

    [[nodiscard]] std::int32_t getInstanceId() const noexcept { return instanceId_; }
    void setInstanceId(std::int32_t instanceId) {
        setIfDifferent(instanceId_, instanceId, DirtyBits::InstanceId);
    }

    [[nodiscard]] Bounds3f getWorldBounds() const noexcept;
    [[nodiscard]] DirectionCone getWorldNormalBounds() const noexcept;

    /// \brief Resolves bindings to indices in the owning Context.
    ///
    /// \pre Call only during sync.
    [[nodiscard]] Impl getImpl() const;

private:
    Primitive(TXContext &tx, kira::Properties const &props);
    Primitive(TXContext &tx, Ref<Geometry const> geometry);

    Ref<Geometry const> geometry_;
    Ref<BSDF const> bsdf_;
    Ref<EDF const> edf_;

    std::array<float, 12> transform_{
        1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F,
    };
    RayVisibility rayVisibility_{RayVisibility::All};

    std::int32_t objectId_{-1};
    std::int32_t instanceId_{-1};
};

/// \brief Scene table indices and host labels for one primitive.
///
/// The entry omits an EDF known to emit nothing.
struct Primitive::Impl {
    static constexpr std::uint32_t invalidBSDFIndex = std::numeric_limits<std::uint32_t>::max();
    static constexpr std::uint32_t invalidEDFIndex = std::numeric_limits<std::uint32_t>::max();

    std::uint32_t geometryIndex{};
    std::uint32_t bsdfIndex{invalidBSDFIndex};
    std::uint32_t edfIndex{invalidEDFIndex};

    std::int32_t objectId{-1};
    std::int32_t instanceId{-1};

    [[nodiscard]] KIRA_HOST_DEVICE std::uint32_t getGeometryIndex() const noexcept {
        return geometryIndex;
    }

    [[nodiscard]] KIRA_HOST_DEVICE bool hasBSDF() const noexcept {
        return bsdfIndex != invalidBSDFIndex;
    }
    [[nodiscard]] KIRA_HOST_DEVICE std::uint32_t getBSDFIndex() const noexcept { return bsdfIndex; }

    [[nodiscard]] KIRA_HOST_DEVICE bool hasEDF() const noexcept {
        return edfIndex != invalidEDFIndex;
    }
    [[nodiscard]] KIRA_HOST_DEVICE std::uint32_t getEDFIndex() const noexcept { return edfIndex; }
};

template <> inline constexpr bool isEnumFlags<Primitive::DirtyBits> = true;

static_assert(std::is_standard_layout_v<Primitive::Impl>);
static_assert(std::is_trivially_copyable_v<Primitive::Impl>);
} // namespace flux
