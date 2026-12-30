#pragma once

#include <array>
#include <concepts>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

#include "flux/Core/Math.h"
#include "flux/Scene/ImageAsset.h"
#include "flux/Scene/RenderObject.h"
#include "kira/Compiler.h"

namespace flux {
/// \brief Coordinates and gradients for one texture lookup.
struct TextureEvalContext {
    Vec2f uv{};
    Vec2f duvdx{};
    Vec2f duvdy{};
};

enum class TextureType : std::uint8_t {
    Constant,
    Image,
    Count,
};

enum class ImageTextureAddressMode : std::uint8_t {
    Wrap,
    Clamp,
    Mirror,
    Border,
};

/// \brief Address modes of the u and v axes, in that order.
using ImageTextureAddressModes = std::array<ImageTextureAddressMode, 2>;

enum class ImageTextureFilterMode : std::uint8_t {
    Linear,
    Point,
};

/// \brief Defines all texture evaluation methods for \p Derived.
///
/// \p Derived implements \c eval4f_. It may also implement \c eval1f_,
/// \c eval2f_, or \c eval3f_. Missing methods use a method with more components.
template <typename Derived> class TextureMixin {
private:
    [[nodiscard]] KIRA_HOST_DEVICE Derived const &derived_() const noexcept {
        return *static_cast<Derived const *>(this);
    }

public:
    [[nodiscard]] KIRA_HOST_DEVICE float eval1f(TextureEvalContext const &ctx) const noexcept {
        if constexpr (requires(Derived const &texture) {
                          { texture.eval1f_(ctx) } -> std::same_as<float>;
                      })
            return derived_().eval1f_(ctx);
        else
            return eval2f(ctx).x();
    }

    [[nodiscard]] KIRA_HOST_DEVICE Vec2f eval2f(TextureEvalContext const &ctx) const noexcept {
        if constexpr (requires(Derived const &texture) {
                          { texture.eval2f_(ctx) } -> std::same_as<Vec2f>;
                      })
            return derived_().eval2f_(ctx);
        else {
            auto const value = eval3f(ctx);
            return {value.x(), value.y()};
        }
    }

    [[nodiscard]] KIRA_HOST_DEVICE Vec3f eval3f(TextureEvalContext const &ctx) const noexcept {
        if constexpr (requires(Derived const &texture) {
                          { texture.eval3f_(ctx) } -> std::same_as<Vec3f>;
                      })
            return derived_().eval3f_(ctx);
        else {
            auto const value = eval4f(ctx);
            return {value.x(), value.y(), value.z()};
        }
    }

    [[nodiscard]] KIRA_HOST_DEVICE Vec4f eval4f(TextureEvalContext const &ctx) const noexcept {
        return derived_().eval4f_(ctx);
    }
};

/// \brief Host-side base for texture data.
class Texture : public RenderObject {
    friend class TXContext;

protected:
    explicit Texture(TXContext &tx) : RenderObject(tx) {}

public:
    struct Impl;

    [[nodiscard]] virtual Impl getImpl() const = 0;

    /// \brief Creates and registers the texture stored at \p name.
    ///
    /// Scalars broadcast to RGB. Colors keep their channels. Inline tables
    /// select a concrete texture type. The resulting texture belongs to \p tx.
    ///
    /// \pre \p parent contains \p name.
    [[nodiscard]] static Ref<Texture const>
    resolve(TXContext &tx, kira::Properties const &parent, std::string_view name);

    /// \brief Creates and registers the texture stored at \p name with a scalar fallback.
    ///
    /// The property follows the conversion rules of the required overload.
    /// \param defaultValue Scalar fallback stored in a constant texture.
    [[nodiscard]] static Ref<Texture const> resolve(
        TXContext &tx, kira::Properties const &parent, std::string_view name, float defaultValue
    );

    /// \brief Creates and registers the texture stored at \p name with a color fallback.
    ///
    /// The property follows the conversion rules of the required overload.
    /// \param defaultValue Color fallback stored in a constant texture.
    [[nodiscard]] static Ref<Texture const> resolve(
        TXContext &tx, kira::Properties const &parent, std::string_view name,
        Spectrum const &defaultValue
    );

private:
    [[nodiscard]] static Ref<Texture> create(TXContext &tx, kira::Properties const &props);
};

/// \brief Texture with one RGB value at every surface interaction.
class ConstantTexture final : public Texture {
    friend class TXContext;

public:
    struct Impl;

    [[nodiscard]] Spectrum const &getValue() const noexcept { return value_; }
    [[nodiscard]] Texture::Impl getImpl() const override;

private:
    ConstantTexture(TXContext &tx, kira::Properties const &props);

    Spectrum value_;
};

struct ImageTextureSpec {
    ImageAssetSpec image;
    ImageTextureAddressModes addressModes{
        ImageTextureAddressMode::Wrap, ImageTextureAddressMode::Wrap
    };
    ImageTextureFilterMode filterMode{ImageTextureFilterMode::Linear};

    [[nodiscard]] friend bool
    operator==(ImageTextureSpec const &, ImageTextureSpec const &) = default;
};

/// \brief Image-based texture.
///
/// Color components are converted before filtering and component mapping.
/// Alpha keeps its stored value. A path containing \c <UDIM> discovers matching Mari tiles
/// (1001..9999), clamps both axes per tile, and maps each tile independently.
///
/// \par Properties
/// - \c path: required name of the image, or a \c <UDIM> pattern. An empty name means no image.
/// - \c color_space: optional \c linear, \c srgb, or \c auto, defaults to \c linear. \c auto
///   is the color space that \c ImageAssetPool::chooseColorSpace returns for each image or tile.
/// - \c address_mode: optional \c wrap, \c clamp, \c mirror, or \c border, defaults to \c wrap.
///   Ignored for \c <UDIM> textures, which always clamp per tile.
/// - \c address_mode_u and \c address_mode_v: optional address mode of one axis, defaults to
///   \c address_mode.
/// - \c filter_mode: optional \c linear or \c point, defaults to \c linear.
/// - \c component_mapping: optional four selectors of \c x, \c y, \c z, \c w, \c 0, and \c 1,
///   defaults to the default mapping of the image or of each UDIM tile. An explicit mapping on a
///   UDIM texture is validated against every discovered tile.
/// - \c scale and \c bias: optional RGBA vectors, default to 1 and 0.
class ImageTexture final : public Texture {
    friend class TXContext;

public:
    struct Impl;

    /// Kind whose index map holds image textures.
    static constexpr IndexedKind indexedKind = IndexedKind::ImageTexture;

    [[nodiscard]] std::optional<IndexedKind> getIndexedKind() const noexcept override {
        return indexedKind;
    }

    /// \brief Single image asset, or null when \c getTiles is non-empty.
    [[nodiscard]] Ref<ImageAsset const> const &getImageAsset() const noexcept {
        return imageAsset_;
    }

    /// \brief Discovered UDIM tiles sorted ascending by \c tileId, empty for single images or
    /// unmatched UDIM patterns.
    [[nodiscard]] std::span<ImageAssetTile const> getTiles() const noexcept { return tiles_; }
    [[nodiscard]] ImageTextureAddressModes const &getAddressModes() const noexcept {
        return addressModes_;
    }
    [[nodiscard]] ImageTextureFilterMode getFilterMode() const noexcept { return filterMode_; }

    /// \brief Returns the component mapping of a single-image texture.
    /// \pre \c getImageAsset is non-null.
    [[nodiscard]] ImageComponentMapping getComponentMapping() const noexcept {
        return getComponentMapping(*imageAsset_);
    }

    /// \brief Returns the component mapping applied to \p asset (either the explicit override or
    /// \p asset's default mapping).
    [[nodiscard]] ImageComponentMapping
    getComponentMapping(ImageAsset const &asset) const noexcept {
        return componentMappingOverride_.value_or(asset.getDefaultComponentMapping());
    }

    [[nodiscard]] Vec4f const &getScale() const noexcept { return scale_; }
    [[nodiscard]] Vec4f const &getBias() const noexcept { return bias_; }
    [[nodiscard]] Texture::Impl getImpl() const override;

private:
    ImageTexture(TXContext &tx, kira::Properties const &props);
    ImageTexture(TXContext &tx, ImageTextureSpec const &spec);

    Ref<ImageAsset const> imageAsset_;
    std::vector<ImageAssetTile> tiles_;
    ImageTextureAddressModes addressModes_{
        ImageTextureAddressMode::Wrap, ImageTextureAddressMode::Wrap
    };
    ImageTextureFilterMode filterMode_{ImageTextureFilterMode::Linear};
    std::optional<ImageComponentMapping> componentMappingOverride_;
    Vec4f scale_{1.0F};
    Vec4f bias_{0.0F};
};

struct ConstantTexture::Impl : TextureMixin<Impl> {
    KIRA_HOST_DEVICE explicit Impl(Spectrum const &value = {}) noexcept : value(value) {}

    Spectrum value;

    [[nodiscard]] KIRA_HOST_DEVICE Vec4f eval4f_(TextureEvalContext const &) const noexcept {
        return {value.x(), value.y(), value.z(), 1.0F};
    }
};

struct ImageTexture::Impl {
    std::uint32_t imageTextureIndex;
};

struct Texture::Impl {
    TextureType type{TextureType::Constant};

    union Storage {
        ConstantTexture::Impl constant;
        ImageTexture::Impl image;
    } storage{.constant = ConstantTexture::Impl{Spectrum{0.0F}}};

    template <typename Evaluator>
    [[nodiscard]] KIRA_HOST_DEVICE float eval1f(TextureEvalContext const &ctx) const noexcept {
        return eval4f<Evaluator>(ctx).x();
    }

    template <typename Evaluator>
    [[nodiscard]] KIRA_HOST_DEVICE Vec2f eval2f(TextureEvalContext const &ctx) const noexcept {
        auto const value = eval4f<Evaluator>(ctx);
        return {value.x(), value.y()};
    }

    template <typename Evaluator>
    [[nodiscard]] KIRA_HOST_DEVICE Vec3f eval3f(TextureEvalContext const &ctx) const noexcept {
        auto const value = eval4f<Evaluator>(ctx);
        return {value.x(), value.y(), value.z()};
    }

    template <typename Evaluator>
    [[nodiscard]] KIRA_HOST_DEVICE Vec4f eval4f(TextureEvalContext const &ctx) const noexcept {
        if (type == TextureType::Constant)
            return storage.constant.eval4f(ctx);
        if (type == TextureType::Image)
            return Evaluator::evalImageTexture(
                storage.image.imageTextureIndex, ctx.uv, ctx.duvdx, ctx.duvdy
            );
        KIRA_UNREACHABLE();
    }
};

static_assert(std::is_standard_layout_v<TextureEvalContext>);
static_assert(std::is_trivially_copyable_v<TextureEvalContext>);
static_assert(std::is_standard_layout_v<ConstantTexture::Impl>);
static_assert(std::is_trivially_copyable_v<ConstantTexture::Impl>);
static_assert(std::is_standard_layout_v<ImageTexture::Impl>);
static_assert(std::is_trivially_copyable_v<ImageTexture::Impl>);
static_assert(std::is_standard_layout_v<Texture::Impl>);
static_assert(std::is_trivially_copyable_v<Texture::Impl>);
} // namespace flux
