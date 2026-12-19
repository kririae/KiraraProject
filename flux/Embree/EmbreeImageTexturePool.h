#pragma once

#include <cstdint>
#include <vector>

#include "flux/Core/Math.h"
#include "flux/Core/Object.h"

namespace flux {
class Context;

/// \brief Evaluates image textures for Embree.
class EmbreeImageTexturePool final : private Noncopyable {
private:
    struct Entry;

public:
    /// \brief Evaluates image textures during an Embree render.
    struct Impl {
        Entry const *textures{};
        std::uint32_t const *udimTileIndices{};

        /// \brief Samples image texture \p index at UV coordinates, resolving UDIM tiles.
        /// \pre \p index refers to an entry built by \c EmbreeImageTexturePool.
        [[nodiscard]] Vec4f
        eval4f(std::uint32_t index, Vec2f uv, Vec2f duvdx, Vec2f duvdy) const noexcept;

        /// \brief Samples image texture \p index with point filtering, resolving UDIM tiles.
        /// \pre \p index refers to an entry built by \c EmbreeImageTexturePool.
        [[nodiscard]] Vec4f evalPoint4f(std::uint32_t index, Vec2f uv) const noexcept;

    private:
        [[nodiscard]] Entry const *findTexture(std::uint32_t index, Vec2f &uv) const noexcept;

        [[nodiscard]] Vec4f
        eval4f(std::uint32_t index, Vec2f uv, Vec2f duvdx, Vec2f duvdy, bool point) const noexcept;
    };

    EmbreeImageTexturePool();
    ~EmbreeImageTexturePool();

    /// \brief Rebuilds the image texture entries in \p context.
    ///
    /// After this function throws, call \c build again before rendering.
    void build(Context const &context);
    void clear() noexcept;

    /// \brief Returns the image texture evaluator used during rendering.
    ///
    /// The result remains valid until the next \c build or \c clear.
    [[nodiscard]] Impl getImpl() const noexcept {
        return {
            .textures = textures_.data(),
            .udimTileIndices = udimTileIndices_.data(),
        };
    }

private:
    std::vector<Entry> textures_;
    std::vector<std::uint32_t> udimTileIndices_;
};

static_assert(std::is_standard_layout_v<EmbreeImageTexturePool::Impl>);
static_assert(std::is_trivially_copyable_v<EmbreeImageTexturePool::Impl>);
} // namespace flux
