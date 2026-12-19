#include "flux/Shading/Texture.h"

#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "flux/Core/FileSystem.h"
#include "flux/Core/Logging.h"
#include "flux/Core/ResolvedPath.h"
#include "flux/Scene/Context.h"
#include "flux/Scene/ImageAsset.h"
#include "flux/Scene/TXContext.h"
#include "kira/Anyhow.h"

namespace flux {
namespace {
/// Parses the address mode that the property \p property sets, which defaults to \c address_mode.
[[nodiscard]] ImageTextureAddressMode
parseAddressMode(kira::Properties const &props, std::string_view property) {
    auto const both = props.use_or<std::string>("address_mode", "wrap");
    auto const value = props.use_or<std::string>(property, both);
    if (value == "wrap")
        return ImageTextureAddressMode::Wrap;
    if (value == "clamp")
        return ImageTextureAddressMode::Clamp;
    if (value == "mirror")
        return ImageTextureAddressMode::Mirror;
    if (value == "border")
        return ImageTextureAddressMode::Border;
    throw kira::Anyhow("ImageTexture: unsupported address mode '{}'", value);
}

[[nodiscard]] ImageTextureFilterMode parseFilterMode(kira::Properties const &props) {
    auto const value = props.use_or<std::string>("filter_mode", "linear");
    if (value == "linear")
        return ImageTextureFilterMode::Linear;
    if (value == "point")
        return ImageTextureFilterMode::Point;
    throw kira::Anyhow("ImageTexture: unsupported filter mode '{}'", value);
}

[[nodiscard]] ImageComponentMapping parseComponentMapping(std::string_view value) {
    if (value.size() != 4)
        throw kira::Anyhow("ImageTexture: component mapping must contain four selectors");
    auto const parseSource = [](char source) {
        switch (source) {
        case 'x': return ImageComponentSource::X;
        case 'y': return ImageComponentSource::Y;
        case 'z': return ImageComponentSource::Z;
        case 'w': return ImageComponentSource::W;
        case '0': return ImageComponentSource::Zero;
        case '1': return ImageComponentSource::One;
        default: throw kira::Anyhow("ImageTexture: invalid component mapping '{}'", source);
        }
    };
    return {
        .r = parseSource(value[0]),
        .g = parseSource(value[1]),
        .b = parseSource(value[2]),
        .a = parseSource(value[3]),
    };
}

[[nodiscard]] ImageTextureSpec parseSpec(TXContext const &tx, kira::Properties const &props) {
    auto identifier = createIdentifier(props.use<std::string>("path"), tx.getAnchor());
    auto const colorSpace = props.use_or<std::string>("color_space", "linear");
    auto imageColorSpace = std::string{linearRec709};
    if (colorSpace == "auto")
        imageColorSpace = autoColorSpace;
    else if (colorSpace == "srgb")
        imageColorSpace = srgbTexture;
    else if (colorSpace != "linear")
        throw kira::Anyhow("ImageTexture: unsupported color space '{}'", colorSpace);
    return {
        .image =
            {.resolvedPath = ResolvedPath{std::move(identifier)},
             .colorSpace = std::move(imageColorSpace)},
        .addressModes =
            {parseAddressMode(props, "address_mode_u"), parseAddressMode(props, "address_mode_v")},
        .filterMode = parseFilterMode(props),
    };
}
} // namespace

Ref<Texture> Texture::create(TXContext &tx, kira::Properties const &props) {
    auto const type = props.use_or<std::string>("type", "constant");
    if (type == "constant")
        return tx.create<ConstantTexture>(props);
    if (type == "image")
        return tx.create<ImageTexture>(props);
    throw kira::Anyhow("Texture: type must be 'constant' or 'image', got '{}'", type);
}

Ref<Texture const>
Texture::resolve(TXContext &tx, kira::Properties const &parent, std::string_view name) {
    kira::Properties props;
    if (parent.is_type_of<float>(name))
        props.set("value", parent.use<float>(name));
    else if (parent.is_type_of<Spectrum>(name))
        props.set("value", parent.use<Spectrum>(name));
    else if (parent.is_type_of<kira::Properties>(name))
        return tx.create<Texture>(parent.use_view(name));
    else if (parent.contains(name))
        throw kira::Anyhow("Texture: '{}' must be a scalar, color, or inline table", name);
    else
        throw kira::Anyhow("Texture: expected property '{}'", name);
    return tx.create<ConstantTexture>(props);
}

Ref<Texture const> Texture::resolve(
    TXContext &tx, kira::Properties const &parent, std::string_view name, float defaultValue
) {
    if (parent.contains(name))
        return resolve(tx, parent, name);
    kira::Properties defaults;
    defaults.set(name, defaultValue);
    return resolve(tx, defaults, name);
}

Ref<Texture const> Texture::resolve(
    TXContext &tx, kira::Properties const &parent, std::string_view name,
    Spectrum const &defaultValue
) {
    if (parent.contains(name))
        return resolve(tx, parent, name);
    kira::Properties defaults;
    defaults.set(name, defaultValue);
    return resolve(tx, defaults, name);
}

ConstantTexture::ConstantTexture(TXContext &tx, kira::Properties const &props) : Texture(tx) {
    if (props.is_type_of<float>("value"))
        value_ = Spectrum{props.use<float>("value")};
    else
        value_ = props.use<Spectrum>("value");
}

Texture::Impl ConstantTexture::getImpl() const {
    return {
        .type = TextureType::Constant,
        .storage = {.constant = Impl{value_}},
    };
}

ImageTexture::ImageTexture(TXContext &tx, ImageTextureSpec const &spec)
    : Texture(tx), addressModes_(spec.addressModes), filterMode_(spec.filterMode) {
    auto &pool = tx.getImageAssetPool();
    if (!isUdimPath(spec.image.resolvedPath)) {
        imageAsset_ = pool.getOrCreate(spec.image);
        return;
    }

    tiles_ = pool.getOrCreateUdimTiles(spec.image);
    if (tiles_.empty()) {
        LogWarn(
            "ImageTexture: '{}' matched no UDIM tiles", spec.image.resolvedPath.getPathString()
        );
        imageAsset_ = pool.getOrCreate({});
        return;
    }

    // UDIM tiles clamp both axes per tile, and imageAsset_ stays null while tiles_ is non-empty.
    addressModes_ = {ImageTextureAddressMode::Clamp, ImageTextureAddressMode::Clamp};
}

ImageTexture::ImageTexture(TXContext &tx, kira::Properties const &props)
    : ImageTexture(tx, parseSpec(tx, props)) {
    scale_ = props.use_or<Vec4f>("scale", scale_);
    bias_ = props.use_or<Vec4f>("bias", bias_);
    if (!props.contains("component_mapping"))
        return;

    auto const mapping = parseComponentMapping(props.use<std::string>("component_mapping"));
    if (tiles_.empty()) {
        if (!mapping.isValid(imageAsset_->getComponentCount()))
            throw kira::Anyhow("ImageTexture: component mapping references a missing component");
    } else {
        for (auto const &tile : tiles_)
            if (!mapping.isValid(tile.asset->getComponentCount()))
                throw kira::Anyhow(
                    "ImageTexture: component mapping references a missing component"
                );
    }
    componentMappingOverride_ = mapping;
}

Texture::Impl ImageTexture::getImpl() const {
    return {
        .type = TextureType::Image,
        .storage = {
            .image = {.imageTextureIndex = getContext()->getIndex<ImageTexture>(getContextId())}
        },
    };
}
} // namespace flux
