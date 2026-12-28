#pragma once

#include <cstdint>
#include <optional>
#include <type_traits>

#include "flux/Core/Bounds.h"
#include "flux/Core/Math.h"
#include "flux/Scene/RenderObject.h"

namespace flux {
/// \brief Identifies a concrete geometry implementation.
enum class GeometryType : std::uint8_t {
    TriangleMesh,
    Count,
};

/// \brief Traversal result needed to reconstruct a surface intersection.
///
/// Coordinates are interpreted by the concrete geometry. For a triangle mesh,
/// they are the weights of the second and third vertices reported by OptiX.
struct PreliminaryIntersection {
    /// Ray parameter at the reported hit.
    float distance{};

    /// Geometry-defined coordinates reported by traversal.
    Vec2f coordinates{};

    /// Element index within the concrete geometry.
    std::uint32_t elementIndex{};
};

/// \brief Geometry-space data reconstructed at a surface hit.
struct GeometryInteraction {
    /// Geometry-space hit position.
    Vec3f position{};

    /// Geometry-space normal derived from the underlying surface.
    Vec3f geometricNormal{};

    /// Geometry-space normal used to initialize shading.
    Vec3f shadingNormal{};

    /// Surface parameterization, or zero when the geometry has no texture coordinates.
    Vec2f uv{};

    /// Gradient of \c uv.x() with respect to geometry-space position, or zero without
    /// texture coordinates.
    ///
    /// A geometry-space offset \p dp maps to a \c uv.x() offset of \c dp.dot(uvGradU).
    Vec3f uvGradU{};

    /// Gradient of \c uv.y() with respect to geometry-space position, or zero without
    /// texture coordinates.
    Vec3f uvGradV{};

    /// Element index within the concrete geometry.
    std::uint32_t elementIndex{};
};

/// \brief A point that geometry chose on its surface, with an area density.
///
/// The point is described as a traversal describes a hit, so \c Geometry::Impl::computeInteraction
/// reconstructs the interaction at the point from \c coordinates and \c elementIndex.
struct GeometrySample {
    /// Geometry-defined coordinates, as in \c PreliminaryIntersection.
    Vec2f coordinates{};

    /// Element index within the concrete geometry.
    std::uint32_t elementIndex{};

    /// Density of the point under area sampling, with respect to geometry-space area.
    float pdf{};

    /// Ratio of \c pdf to the density that drew the point.
    float weight{1.0F};
};

/// \brief Host-side base for geometry stored in a scene.
class Geometry : public RenderObject {
    friend class TXContext;

protected:
    /// \brief Creates geometry of \p type in \p tx.
    Geometry(TXContext &tx, GeometryType type);

public:
    struct Impl;

    /// Kind whose index map holds geometries.
    static constexpr IndexedKind indexedKind = IndexedKind::Geometry;

    /// \brief Returns the concrete geometry type.
    [[nodiscard]] GeometryType getType() const noexcept { return type_; }

    [[nodiscard]] std::optional<IndexedKind> getIndexedKind() const noexcept override {
        return indexedKind;
    }

    /// \brief Returns the geometry-space surface area.
    [[nodiscard]] virtual float getSurfaceArea() const noexcept = 0;

    [[nodiscard]] virtual Bounds3f getBounds() const noexcept = 0;

    [[nodiscard]] virtual DirectionCone getNormalBounds() const noexcept = 0;

private:
    [[nodiscard]] static Ref<Geometry> create(TXContext &tx, kira::Properties const &props);

    GeometryType type_;
};

static_assert(std::is_standard_layout_v<PreliminaryIntersection>);
static_assert(std::is_trivially_copyable_v<PreliminaryIntersection>);
static_assert(std::is_standard_layout_v<GeometryInteraction>);
static_assert(std::is_trivially_copyable_v<GeometryInteraction>);
static_assert(std::is_standard_layout_v<GeometrySample>);
static_assert(std::is_trivially_copyable_v<GeometrySample>);
} // namespace flux
