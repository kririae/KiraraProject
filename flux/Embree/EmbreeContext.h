#pragma once

#include <embree4/rtcore.h>

#include <array>
#include <cstdint>
#include <vector>

#include "flux/Core/MathUtils.h"
#include "flux/Core/Object.h"
#include "flux/Core/Ray.h"
#include "flux/Embree/EmbreeImageTexturePool.h"
#include "flux/Embree/EmbreeLightSampler.h"
#include "flux/Scene/GeometryImpl.h"
#include "flux/Scene/Primitive.h"
#include "flux/Scene/SceneTable.h"
#include "flux/Scene/SceneTableData.h"
#include "flux/Scene/TriangleMesh.h"
#include "flux/Shading/Interaction.h"
#include "kira/SmallVector.h"

namespace flux {
class Context;

/// \brief Owns the Embree scene built from one host \c Context.
///
/// Call \c sync from one thread. Traversal supports concurrent calls after sync.
class EmbreeContext final : private Noncopyable {
public:
    struct Impl;

    /// \brief Embree intersection result.
    struct Hit {
        /// Geometry-space intersection data.
        PreliminaryIntersection preliminary;

        /// Unnormalized geometry-space normal reported by Embree.
        Vec3f geometricNormal;

        /// Primitive index assigned by Context.
        std::uint32_t primitiveIndex;
    };

    /// \brief Creates an empty scene and its Embree device.
    ///
    /// \p context is borrowed and must outlive this object.
    explicit EmbreeContext(Context &context);
    ~EmbreeContext();

    /// Rebuilding clears the current scene first, so a failed sync leaves this context unusable.
    /// A scene with a visible \c ShaderBSDF or \c ShaderEDF, which this backend does not run yet,
    /// throws before the scene is cleared.
    ///
    /// \throws kira::Anyhow
    void sync();

    [[nodiscard]] Impl getImpl() const noexcept;

private:
    struct EmptyState {};

    /// \brief Per-geometry state built during sync.
    struct GeometryEntry {
        /// Shared arrays that the child scene and the geometry \c Impl read.
        TriangleMesh::Data data;

        /// Alias table selecting a triangle by geometry-space area.
        kira::SmallVector<AliasBin, 0> areaBins;

        /// Geometry-space area density of each triangle.
        kira::SmallVector<float, 0> areaPDF;

        /// Instanced child scene.
        RTCScene scene{};
    };

    EmbreeContext(EmptyState, Context &context) noexcept;
    void reset() noexcept;
    void rebuild();

    /// Host \c Context borrowed from the owning handler.
    Context &context_;

    /// Scene tables built from the host \c Context.
    SceneTableData table_;

    /// Embree device retained across scene rebuilds.
    RTCDevice device_{};

    /// Current top-level instance scene.
    RTCScene scene_{};

    /// Entries indexed by the geometry indices assigned by Context. An index that
    /// no visible primitive references keeps a default entry without a scene.
    std::vector<GeometryEntry> geometries_;

    /// Geometry-space views of the entry arrays, indexed like \c geometries_. An
    /// unreferenced index holds a default value.
    std::vector<Geometry::Impl> geometryImpls_;

    /// World-space normal transforms indexed by primitive index. A hole holds zeros.
    std::vector<std::array<float, 9>> normalTransforms_;

    /// Image textures used by BSDFs.
    EmbreeImageTexturePool imageTexturePool_;

    EmbreeLightSampler lightSampler_;
};

/// \brief Embree scene used during rendering.
///
/// EmbreeContext keeps the referenced memory and handles valid until its next
/// sync.
struct EmbreeContext::Impl {
    /// Current top-level Embree scene.
    RTCScene scene{};

    /// Scene tables in host memory.
    SceneTable table{};

    /// Object-to-world transforms indexed by primitive index.
    std::array<float, 12> const *transforms{};

    /// World-space normal transforms indexed by primitive index.
    std::array<float, 9> const *normalTransforms{};

    EmbreeImageTexturePool::Impl imageTexturePool{};

    LightSampler lightSampler{};

public:
    /// \brief Finds the closest instance visible to \p ray under \p visibility.
    [[nodiscard]] bool intersect(Ray const &ray, Hit &hit, RayVisibility visibility) const noexcept;

    /// \brief Returns whether the shadow ray reaches its endpoint without obstruction.
    [[nodiscard]] bool isVisible(Ray const &ray) const noexcept;

    /// \brief Returns the world-space interaction at \p hit.
    [[nodiscard]] SurfaceInteraction
    makeSurfaceInteraction(Ray const &ray, Hit const &hit) const noexcept;

    /// \brief Maps a geometry-space point through primitive \p primitiveIndex.
    [[nodiscard]] Vec3f
    transformPointToWorld(std::uint32_t primitiveIndex, Vec3f const &point) const noexcept {
        return transformPoint(transforms[primitiveIndex].data(), point);
    }

    /// \brief Maps a world-space point to the geometry space of primitive \p primitiveIndex.
    [[nodiscard]] Vec3f
    transformPointToObject(std::uint32_t primitiveIndex, Vec3f const &point) const noexcept {
        auto const &m = transforms[primitiveIndex];
        auto const offset = point - Vec3f{m[3], m[7], m[11]};
        return transformTransposeVec(normalTransforms[primitiveIndex].data(), offset);
    }

    /// \brief Maps a geometry-space normal through primitive \p primitiveIndex.
    [[nodiscard]] Vec3f
    transformNormalToWorld(std::uint32_t primitiveIndex, Vec3f const &normal) const noexcept {
        return transformVec(normalTransforms[primitiveIndex].data(), normal);
    }

    /// \brief Maps a world-space normal to the geometry space of primitive \p primitiveIndex.
    [[nodiscard]] Vec3f
    transformNormalToObject(std::uint32_t primitiveIndex, Vec3f const &normal) const noexcept {
        auto const &m = transforms[primitiveIndex];
        return {
            m[0] * normal.x() + m[4] * normal.y() + m[8] * normal.z(),
            m[1] * normal.x() + m[5] * normal.y() + m[9] * normal.z(),
            m[2] * normal.x() + m[6] * normal.y() + m[10] * normal.z(),
        };
    }

    /// \brief Returns the \c DirectLightSample::pdf of \p isect from \p ctx.
    ///
    /// The PDF includes light selection.
    [[nodiscard]] float
    pdfDirectLight(LightSamplingContext const &ctx, SurfaceInteraction const &isect) const noexcept;
};

static_assert(std::is_standard_layout_v<EmbreeContext::Impl>);
static_assert(std::is_trivially_copyable_v<EmbreeContext::Impl>);
} // namespace flux
