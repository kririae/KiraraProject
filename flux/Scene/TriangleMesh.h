#pragma once

#include <array>
#include <filesystem>
#include <span>
#include <type_traits>

#include "flux/Core/Bounds.h"
#include "flux/Core/HostBuffer.h"
#include "flux/Core/Math.h"
#include "flux/Sampling/AliasTable.h"
#include "flux/Scene/Geometry.h"
#include "kira/Compiler.h"
#include "kira/SmallVector.h"

namespace flux {
/// \brief Host indexed triangle mesh.
///
/// A mesh is built either from shared host arrays or from the OBJ or PLY file
/// named by the \c path property. TriangleMesh shares its host arrays with
/// whoever built it, and each backend builds its geometry from them.
///
/// From a file, PLY polygons are triangulated, and complete vertex normals and
/// texture coordinates are imported. Missing or incomplete normals are generated.
/// Missing or incomplete texture coordinates are ignored.
class TriangleMesh final : public Geometry {
    friend class TXContext;

public:
    struct Impl;

    /// \brief Shared host arrays a triangle mesh is built from.
    ///
    /// \c triangles indexes \c vertices. Present \c normals are indexed by
    /// \c normalIndices, or by \c triangles when those are absent; \c texCoords
    /// and \c texCoordIndices pair with \c triangles the same way. An index
    /// array whose attribute array is absent is not a mesh.
    ///
    /// \c vertices and \c triangles are required. Each other array is optional,
    /// and absent when its handle is null or its buffer is empty.
    struct Data {
        /// Geometry-space vertex positions, nonempty.
        Shared<HostBuffer<Vec3f>> vertices;

        /// Zero-based vertex indices of each triangle, nonempty.
        Shared<HostBuffer<Vec3u>> triangles;

        /// Geometry-space shading normals.
        Shared<HostBuffer<Vec3f>> normals;

        /// Normal indices of each triangle.
        Shared<HostBuffer<Vec3u>> normalIndices;

        /// Texture coordinates.
        Shared<HostBuffer<Vec2f>> texCoords;

        /// Texture-coordinate indices of each triangle.
        Shared<HostBuffer<Vec3u>> texCoordIndices;
    };

    /// \brief Returns angle-weighted vertex normals, one per vertex of \p vertices.
    ///
    /// \pre Every index in \p triangles addresses \p vertices.
    [[nodiscard]] static Shared<HostBuffer<Vec3f>>
    computeVertexNormals(std::span<Vec3f const> vertices, std::span<Vec3u const> triangles);

    /// \brief The arrays of a mesh, with its paired triangles first.
    struct PairedData {
        Data data;

        /// \c Impl::numPairedTriangles of a mesh of \c data.
        std::uint32_t numPairedTriangles{};
    };

    /// \brief Pairs triangles of \p data that face opposite ways.
    ///
    /// Unpaired triangles keep their order. The result shares the vertices and attributes of
    /// \p data. Area sampling of the result can have more error under a stratified sampler than
    /// area sampling of \p data.
    ///
    /// \pre Each index array of \p data is null or has one entry per triangle, and every index
    ///      addresses its array.
    [[nodiscard]] static PairedData pairOppositeTriangles(Data const &data);

    /// \brief Checks that every index in \p data addresses its array.
    ///
    /// Construction does not check indices, so a caller that did not produce
    /// \p data itself calls this first. Reporting the source of \p data is left
    /// to that caller, which knows it.
    ///
    /// \throw kira::Anyhow If \p data has no vertices or no triangles, an index
    ///        is out of range, or an index array is nonempty and does not have
    ///        one entry per triangle.
    static void checkIndices(Data const &data);

    /// \brief Returns the shared arrays the mesh was built from.
    ///
    /// \c vertices and \c triangles are never null. Another handle is null
    /// exactly when its array is absent.
    [[nodiscard]] Data const &getData() const noexcept { return data_; }

    /// \brief Returns geometry-space vertex positions.
    [[nodiscard]] std::span<Vec3f const> getVertices() const noexcept {
        return view(data_.vertices);
    }

    /// \brief Returns zero-based vertex indices for each triangle.
    [[nodiscard]] std::span<Vec3u const> getTriangles() const noexcept {
        return view(data_.triangles);
    }

    /// \brief Returns geometry-space shading normals, or an empty span when absent.
    [[nodiscard]] std::span<Vec3f const> getNormals() const noexcept { return view(data_.normals); }

    /// \brief Returns face-varying normal indices.
    ///
    /// An empty span with nonempty normals means the vertex indices also index
    /// the normals.
    [[nodiscard]] std::span<Vec3u const> getNormalIndices() const noexcept {
        return view(data_.normalIndices);
    }

    /// \brief Returns texture coordinates, or an empty span when absent.
    [[nodiscard]] std::span<Vec2f const> getTexCoords() const noexcept {
        return view(data_.texCoords);
    }

    /// \brief Returns face-varying texture-coordinate indices.
    ///
    /// An empty span with nonempty texture coordinates means the vertex indices
    /// also index the texture coordinates.
    [[nodiscard]] std::span<Vec3u const> getTexCoordIndices() const noexcept {
        return view(data_.texCoordIndices);
    }

    /// \brief Returns an Impl that refers to the host mesh arrays.
    [[nodiscard]] Impl getImpl() const noexcept;

    /// \brief Returns an Impl that refers to the arrays of \p data.
    ///
    /// \p surfaceArea is the total geometry-space area of the mesh. The Impl
    /// holds no handle, so \p data must outlive it.
    [[nodiscard]] static Impl makeImpl(Data const &data, float surfaceArea) noexcept;

    /// \brief Per-triangle arrays for selecting a triangle by area.
    struct SamplingDistribution {
        kira::SmallVector<float, 0> areaCDF;
        /// Alias table of the distribution that \c areaCDF describes, empty when the area is zero.
        kira::SmallVector<AliasBin, 0> areaBins;
        kira::SmallVector<float, 0> areaPDF;
    };

    /// \brief Computes the triangle-selection distribution for \p mesh.
    [[nodiscard]] static SamplingDistribution computeSamplingDistribution(Impl const &mesh);

    [[nodiscard]] float getSurfaceArea() const noexcept override { return surfaceArea_; }

    [[nodiscard]] Bounds3f getBounds() const noexcept override { return bounds_; }

    [[nodiscard]] DirectionCone getNormalBounds() const noexcept override { return normalBounds_; }

private:
    /// \brief Builds a mesh from shared host arrays.
    ///
    /// \pre Every index in \p data addresses its array, which
    ///      \c checkIndices establishes.
    /// \throw kira::Anyhow If \p data has no vertices or no triangles, or holds
    ///        more vertices or triangles than a mesh can address.
    TriangleMesh(TXContext &tx, Data &&data);

    /// \brief Builds a mesh from the file named by the \c path property.
    ///
    /// \throw kira::Anyhow If the file cannot be read.
    TriangleMesh(TXContext &tx, kira::Properties const &props);

    /// \brief Returns the elements of \p buffer, or an empty span when it is null.
    template <typename T>
    [[nodiscard]] static std::span<T const> view(Shared<HostBuffer<T>> const &buffer) noexcept {
        return buffer ? buffer->span() : std::span<T const>{};
    }

    Data data_;
    float surfaceArea_{};
    Bounds3f bounds_;
    DirectionCone normalBounds_;
};

/// \brief Indexed triangle mesh used during rendering.
///
/// The backend keeps the referenced arrays valid until it rebuilds the scene.
struct TriangleMesh::Impl {
    /// Array of geometry-space vertex positions.
    Vec3f const *vertices{};

    /// Array of zero-based triangle vertex indices.
    Vec3u const *triangles{};

    /// Array of geometry-space vertex normals, or null when absent.
    Vec3f const *normals{};

    /// Per-triangle normal indices, valid whenever \c normals is non-null.
    Vec3u const *normalIndices{};

    /// Array of texture coordinates, or null when absent.
    Vec2f const *texCoords{};

    /// Per-triangle texture-coordinate indices, valid whenever \c texCoords is non-null.
    Vec3u const *texCoordIndices{};

    /// Number of elements in \c vertices.
    std::uint32_t numVertices{};

    /// Number of elements in \c triangles.
    std::uint32_t numTriangles{};

    /// Triangles \c 2k and \c 2k+1 form a pair while both are below this count.
    std::uint32_t numPairedTriangles{};

    /// Alias table selecting a triangle by geometry-space area, or null when unavailable.
    AliasBin const *triangleAreaBins{};

    /// Geometry-space area densities, or null when unavailable.
    float const *triangleAreaPDF{};

    /// Total geometry-space surface area.
    float surfaceArea{};

public:
    [[nodiscard]] KIRA_HOST_DEVICE inline float
    getTriangleArea(std::uint32_t triangle) const noexcept;

    /// \brief Interpolates the shading normal, or returns \p geometricNormal.
    [[nodiscard]] KIRA_HOST_DEVICE inline Vec3f interpolateShadingNormal(
        PreliminaryIntersection const &preliminary, Vec3f const &geometricNormal
    ) const noexcept;

    /// \brief Interpolates \p cornerNormals at \p coordinates, or returns \p geometricNormal
    ///        when the result has no direction.
    [[nodiscard]] KIRA_HOST_DEVICE static inline Vec3f interpolateShadingNormal(
        std::array<Vec3f, 3> const &cornerNormals, Vec2f const &coordinates,
        Vec3f const &geometricNormal
    ) noexcept;

    /// \brief Reconstructs a geometry-space interaction from \p preliminary.
    ///
    /// \pre \p preliminary names a valid, non-degenerate triangle.
    [[nodiscard]] KIRA_HOST_DEVICE inline GeometryInteraction
    computeInteraction(PreliminaryIntersection const &preliminary) const noexcept;

    /// \brief Samples the surface with respect to geometry-space area.
    [[nodiscard]] KIRA_HOST_DEVICE inline GeometrySample sample(Vec2f const &sample) const noexcept;

    /// \brief Samples like \c sample, then applies the triangle pairs.
    ///
    /// A draw from a pair of which exactly one triangle faces the geometry-space point
    /// \p receiver returns that triangle. Any other draw is that of \c sample.
    [[nodiscard]] KIRA_HOST_DEVICE inline GeometrySample
    sampleWithPairs(Vec2f const &sample, Vec3f const &receiver) const noexcept;

    /// \brief Returns the geometry-space area density used by \c sample.
    [[nodiscard]] KIRA_HOST_DEVICE inline float pdf(std::uint32_t triangle) const noexcept;
};

static_assert(std::is_standard_layout_v<TriangleMesh::Impl>);
static_assert(std::is_trivially_copyable_v<TriangleMesh::Impl>);

namespace optix {
/// OptiX alias for TriangleMesh::Impl.
using TriangleMesh = ::flux::TriangleMesh::Impl;
} // namespace optix
} // namespace flux
