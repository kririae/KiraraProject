#include <MaterialXCore/Document.h>
#include <MaterialXFormat/XmlIo.h>
#include <gtest/gtest.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/value.h>
#include <pxr/imaging/hd/material.h>
#include <pxr/imaging/hd/materialNetwork2Interface.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hdMtlx/hdMtlx.h>
#include <pxr/usd/sdf/assetPath.h>

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "flux/Hydra/MaterialXXml.h"
#include "flux/Shading/Mtlx/MtlxShaderGenerator.h"

#ifndef FLUX_MATERIALX_DIR
#error "FLUX_MATERIALX_DIR must name the MaterialX library root"
#endif

PXR_NAMESPACE_USING_DIRECTIVE

namespace mx = MaterialX;

namespace {
SdfAssetPath makeResolvedAsset(std::string const &path) { return SdfAssetPath{path, path}; }

void setTypedParam(
    HdMaterialNode2 &node, TfToken const &name, VtValue value, TfToken const &typeName
) {
    node.parameters[name] = std::move(value);
    node.parameters[TfToken{"typeName:" + name.GetString()}] = VtValue{typeName};
}

HdMaterialNode2 &addNode(HdMaterialNetwork2 &network, char const *path, char const *nodeTypeId) {
    auto &node = network.nodes[SdfPath{path}];
    node.nodeTypeId = TfToken{nodeTypeId};
    return node;
}

void validateMaterialX(HdFLuxMaterialXXml const &result) {
    auto document = mx::createDocument();
    document->importLibrary(HdMtlxStdLibraries());
    mx::readFromXmlString(document, result.xml);
    std::string message;
    EXPECT_TRUE(document->validate(&message)) << message << "\n" << result.xml;
}

flux::MtlxShaderGenerator const &getShaderGenerator() {
    static flux::MtlxShaderGenerator const generator{std::filesystem::path{FLUX_MATERIALX_DIR}};
    return generator;
}

std::optional<flux::ShaderInstance> generateShader(HdFLuxMaterialXXml const &result) {
    auto generation = getShaderGenerator().generate(result.xml, result.surfaceMaterialName, {});
    return std::move(generation.instance);
}

flux::ImageTextureSpec const *
findTextureBySuffix(flux::ShaderInstance const &instance, std::string_view suffix) {
    for (auto const &spec : instance.textures)
        if (spec.image.resolvedPath.getPathString().ends_with(suffix))
            return &spec;
    return nullptr;
}
} // namespace

TEST(MaterialXXmlTests, TranslatesTypedUsdPreviewSurfaceTexturesNormalsAndRgbToFloat) {
    HdMaterialNetwork2 network;

    auto &primvar = addNode(network, "/Mat/Primvar", "UsdPrimvarReader_float2");
    setTypedParam(primvar, TfToken{"varname"}, VtValue{TfToken{"st"}}, TfToken{"token"});

    auto &transform = addNode(network, "/Mat/Transform", "UsdTransform2d");
    transform.inputConnections[TfToken{"in"}] = {{SdfPath{"/Mat/Primvar"}, TfToken{"result"}}};

    auto &diffuseTexture = addNode(network, "/Mat/DiffuseTexture", "UsdUVTexture");
    setTypedParam(
        diffuseTexture, TfToken{"file"}, VtValue{makeResolvedAsset("/tmp/diffuse.png")},
        TfToken{"asset"}
    );
    setTypedParam(diffuseTexture, TfToken{"wrapS"}, VtValue{TfToken{"repeat"}}, TfToken{"token"});
    setTypedParam(diffuseTexture, TfToken{"wrapT"}, VtValue{TfToken{"clamp"}}, TfToken{"token"});
    setTypedParam(
        diffuseTexture, TfToken{"sourceColorSpace"}, VtValue{TfToken{"sRGB"}}, TfToken{"token"}
    );
    setTypedParam(
        diffuseTexture, TfToken{"fallback"}, VtValue{GfVec4f{0.0F, 0.0F, 0.0F, 1.0F}},
        TfToken{"float4"}
    );
    diffuseTexture.inputConnections[TfToken{"st"}] = {
        {SdfPath{"/Mat/Transform"}, TfToken{"result"}}
    };

    auto &normalTexture = addNode(network, "/Mat/NormalTexture", "UsdUVTexture");
    setTypedParam(
        normalTexture, TfToken{"file"}, VtValue{makeResolvedAsset("/tmp/normal.png")},
        TfToken{"asset"}
    );
    setTypedParam(normalTexture, TfToken{"wrapS"}, VtValue{TfToken{"mirror"}}, TfToken{"token"});
    setTypedParam(normalTexture, TfToken{"wrapT"}, VtValue{TfToken{"black"}}, TfToken{"token"});
    setTypedParam(
        normalTexture, TfToken{"scale"}, VtValue{GfVec4f{2.0F, 2.0F, 2.0F, 1.0F}}, TfToken{"float4"}
    );
    setTypedParam(
        normalTexture, TfToken{"bias"}, VtValue{GfVec4f{-1.0F, -1.0F, -1.0F, 0.0F}},
        TfToken{"float4"}
    );
    setTypedParam(
        normalTexture, TfToken{"sourceColorSpace"}, VtValue{TfToken{"raw"}}, TfToken{"token"}
    );
    normalTexture.inputConnections[TfToken{"st"}] = {{SdfPath{"/Mat/Primvar"}, TfToken{"result"}}};

    auto &roughTexture = addNode(network, "/Mat/RoughTexture", "UsdUVTexture");
    setTypedParam(
        roughTexture, TfToken{"file"}, VtValue{makeResolvedAsset("/tmp/rough.png")},
        TfToken{"asset"}
    );
    setTypedParam(
        roughTexture, TfToken{"wrapS"}, VtValue{TfToken{"useMetadata"}}, TfToken{"token"}
    );
    setTypedParam(
        roughTexture, TfToken{"wrapT"}, VtValue{std::string{"repeat"}}, TfToken{"string"}
    );

    auto &surface = addNode(network, "/Mat/Surface", "UsdPreviewSurface");
    setTypedParam(
        surface, TfToken{"opacityMode"}, VtValue{TfToken{"transparent"}}, TfToken{"token"}
    );
    setTypedParam(surface, TfToken{"useSpecularWorkflow"}, VtValue{false}, TfToken{"bool"});
    surface.inputConnections[TfToken{"diffuseColor"}] = {
        {SdfPath{"/Mat/DiffuseTexture"}, TfToken{"rgb"}}
    };
    surface.inputConnections[TfToken{"normal"}] = {{SdfPath{"/Mat/NormalTexture"}, TfToken{"rgb"}}};
    surface.inputConnections[TfToken{"roughness"}] = {
        {SdfPath{"/Mat/RoughTexture"}, TfToken{"rgb"}}
    };
    network.terminals[HdMaterialTerminalTokens->surface] = {
        SdfPath{"/Mat/Surface"}, TfToken{"surface"}
    };

    auto const xml = HdFLuxToMaterialXXml(network, SdfPath{"/Mat"});
    ASSERT_TRUE(xml.has_value());
    validateMaterialX(*xml);

    auto const instance = generateShader(*xml);
    ASSERT_TRUE(instance.has_value()) << xml->xml;
    ASSERT_EQ(instance->textures.size(), 3U);

    auto const *diffuse = findTextureBySuffix(*instance, "/tmp/diffuse.png");
    ASSERT_NE(diffuse, nullptr);
    EXPECT_EQ(diffuse->image.colorSpace, "srgb_texture");
    EXPECT_EQ(diffuse->addressModes[0], flux::ImageTextureAddressMode::Wrap);
    EXPECT_EQ(diffuse->addressModes[1], flux::ImageTextureAddressMode::Clamp);

    auto const *normal = findTextureBySuffix(*instance, "/tmp/normal.png");
    ASSERT_NE(normal, nullptr);
    EXPECT_EQ(normal->image.colorSpace, "lin_rec709");
    EXPECT_EQ(normal->addressModes[0], flux::ImageTextureAddressMode::Mirror);
    EXPECT_EQ(normal->addressModes[1], flux::ImageTextureAddressMode::Border);

    auto const *rough = findTextureBySuffix(*instance, "/tmp/rough.png");
    ASSERT_NE(rough, nullptr);
    EXPECT_EQ(rough->image.colorSpace, "auto");
    EXPECT_EQ(rough->addressModes[0], flux::ImageTextureAddressMode::Wrap);
    EXPECT_EQ(rough->addressModes[1], flux::ImageTextureAddressMode::Wrap);
}

TEST(MaterialXXmlTests, NormalizesHydraConsolidatedFileColorSpacesAndEncodedFlags) {
    HdMaterialNetwork2 network;

    auto &srgbTexture = addNode(network, "/Mat/SrgbTexture", "UsdUVTexture");
    srgbTexture.parameters[TfToken{"file"}] = VtValue{makeResolvedAsset("/tmp/srgb.png")};

    auto &rawTexture = addNode(network, "/Mat/RawTexture", "UsdUVTexture");
    rawTexture.parameters[TfToken{"file"}] = VtValue{makeResolvedAsset("/tmp/raw.png")};

    auto &acesTexture = addNode(network, "/Mat/AcesTexture", "UsdUVTexture");
    acesTexture.parameters[TfToken{"file"}] = VtValue{makeResolvedAsset("/tmp/aces.png")};
    acesTexture.parameters[TfToken{"sourceColorSpace"}] = VtValue{TfToken{"raw"}};

    HdMaterialNetwork2Interface networkInterface{SdfPath{"/Mat"}, &network};
    auto setColorSpace = [&](char const *nodePath, char const *colorSpace) {
        auto const nodeToken = TfToken{nodePath};
        auto data = networkInterface.GetNodeParameterData(nodeToken, TfToken{"file"});
        data.colorSpace = TfToken{colorSpace};
        networkInterface.SetNodeParameterData(nodeToken, TfToken{"file"}, data);
    };
    setColorSpace("/Mat/SrgbTexture", "sRGB");
    setColorSpace("/Mat/RawTexture", "raw");
    setColorSpace("/Mat/AcesTexture", "acescg");

    auto &surface = addNode(network, "/Mat/Surface", "UsdPreviewSurface");
    setTypedParam(surface, TfToken{"opacityMode"}, VtValue{TfToken{"presence"}}, TfToken{"token"});
    setTypedParam(surface, TfToken{"useSpecularWorkflow"}, VtValue{true}, TfToken{"bool"});
    setTypedParam(
        surface, TfToken{"normal"}, VtValue{GfVec3f{0.0F, 0.0F, 1.0F}}, TfToken{"normal3f"}
    );
    surface.inputConnections[TfToken{"diffuseColor"}] = {
        {SdfPath{"/Mat/SrgbTexture"}, TfToken{"rgba"}}
    };
    surface.inputConnections[TfToken{"roughness"}] = {{SdfPath{"/Mat/RawTexture"}, TfToken{"r"}}};
    surface.inputConnections[TfToken{"emissiveColor"}] = {
        {SdfPath{"/Mat/AcesTexture"}, TfToken{"rgb"}}
    };
    network.terminals[HdMaterialTerminalTokens->surface] = {
        SdfPath{"/Mat/Surface"}, TfToken{"surface"}
    };

    auto const xml = HdFLuxToMaterialXXml(network, SdfPath{"/Mat"});
    ASSERT_TRUE(xml.has_value());
    validateMaterialX(*xml);
    EXPECT_NE(
        xml->xml.find(R"(<input name="opacityMode" type="integer" value="1" />)"), std::string::npos
    ) << xml->xml;
    EXPECT_NE(
        xml->xml.find(R"(<input name="useSpecularWorkflow" type="integer" value="1" />)"),
        std::string::npos
    ) << xml->xml;

    auto const instance = generateShader(*xml);
    ASSERT_TRUE(instance.has_value()) << xml->xml;
    ASSERT_EQ(instance->textures.size(), 3U);

    auto const *srgb = findTextureBySuffix(*instance, "/tmp/srgb.png");
    ASSERT_NE(srgb, nullptr);
    EXPECT_EQ(srgb->image.colorSpace, "srgb_texture");

    auto const *raw = findTextureBySuffix(*instance, "/tmp/raw.png");
    ASSERT_NE(raw, nullptr);
    EXPECT_EQ(raw->image.colorSpace, "lin_rec709");

    auto const *aces = findTextureBySuffix(*instance, "/tmp/aces.png");
    ASSERT_NE(aces, nullptr);
    EXPECT_EQ(aces->image.colorSpace, "acescg");
}

TEST(MaterialXXmlTests, FallsBackOnUnknownOpacityModeWrapModeAndColorSpace) {
    HdMaterialNetwork2 network;

    auto &texture = addNode(network, "/Mat/Texture", "UsdUVTexture");
    texture.parameters[TfToken{"file"}] = VtValue{makeResolvedAsset("/tmp/fallback.png")};
    texture.parameters[TfToken{"wrapS"}] = VtValue{TfToken{"unknownWrap"}};
    texture.parameters[TfToken{"sourceColorSpace"}] = VtValue{std::string{"unknownSpace"}};

    auto &surface = addNode(network, "/Mat/Surface", "UsdPreviewSurface");
    surface.parameters[TfToken{"opacityMode"}] = VtValue{std::string{"unknownMode"}};
    surface.inputConnections[TfToken{"diffuseColor"}] = {{SdfPath{"/Mat/Texture"}, TfToken{"rgb"}}};
    network.terminals[HdMaterialTerminalTokens->surface] = {
        SdfPath{"/Mat/Surface"}, TfToken{"surface"}
    };

    auto const xml = HdFLuxToMaterialXXml(network, SdfPath{"/Mat"});
    ASSERT_TRUE(xml.has_value());
    validateMaterialX(*xml);
    EXPECT_NE(
        xml->xml.find(R"(<input name="opacityMode" type="integer" value="0" />)"), std::string::npos
    ) << xml->xml;

    auto const instance = generateShader(*xml);
    ASSERT_TRUE(instance.has_value()) << xml->xml;
    ASSERT_EQ(instance->textures.size(), 1U);
    EXPECT_EQ(instance->textures.front().image.colorSpace, "auto");
    EXPECT_EQ(instance->textures.front().addressModes[0], flux::ImageTextureAddressMode::Wrap);
}

TEST(MaterialXXmlTests, DoesNotSynthesizeFileParameterWhenAbsent) {
    HdMaterialNetwork2 network;

    auto &texture = addNode(network, "/Mat/Texture", "UsdUVTexture");
    texture.parameters[TfToken{"sourceColorSpace"}] = VtValue{TfToken{"raw"}};

    auto &surface = addNode(network, "/Mat/Surface", "UsdPreviewSurface");
    surface.inputConnections[TfToken{"diffuseColor"}] = {{SdfPath{"/Mat/Texture"}, TfToken{"rgb"}}};
    network.terminals[HdMaterialTerminalTokens->surface] = {
        SdfPath{"/Mat/Surface"}, TfToken{"surface"}
    };

    auto const xml = HdFLuxToMaterialXXml(network, SdfPath{"/Mat"});
    ASSERT_TRUE(xml.has_value());
    validateMaterialX(*xml);
    EXPECT_EQ(xml->xml.find("colorspace="), std::string::npos);
}

TEST(MaterialXXmlTests, AvoidsAdapterNameCollisionsWithExistingNodes) {
    HdMaterialNetwork2 network;

    // Existing relative node whose leaf MaterialX name is "flux_adapter_0".
    auto &existing = addNode(network, "flux_adapter_0", "UsdUVTexture");
    existing.parameters[TfToken{"file"}] = VtValue{makeResolvedAsset("/tmp/normal.png")};
    existing.parameters[TfToken{"sourceColorSpace"}] = VtValue{TfToken{"raw"}};

    auto &surface = addNode(network, "Surface", "UsdPreviewSurface");
    surface.inputConnections[TfToken{"normal"}] = {{SdfPath{"flux_adapter_0"}, TfToken{"rgb"}}};
    network.terminals[HdMaterialTerminalTokens->surface] = {SdfPath{"Surface"}, TfToken{"surface"}};

    auto const xml = HdFLuxToMaterialXXml(network, SdfPath{"/Mat"});
    ASSERT_TRUE(xml.has_value());
    validateMaterialX(*xml);
    auto const instance = generateShader(*xml);
    ASSERT_TRUE(instance.has_value()) << xml->xml;
}

TEST(MaterialXXmlTests, TranslatesUsdUVTextureFeedingAMaterialXSurface) {
    HdMaterialNetwork2 network;

    auto &texture = addNode(network, "/Mat/Texture", "UsdUVTexture");
    texture.parameters[TfToken{"file"}] = VtValue{makeResolvedAsset("/tmp/mixed.png")};
    texture.parameters[TfToken{"sourceColorSpace"}] = VtValue{TfToken{"raw"}};

    auto &bsdf = addNode(network, "/Mat/Bsdf", "ND_oren_nayar_diffuse_bsdf");
    bsdf.inputConnections[TfToken{"roughness"}] = {{SdfPath{"/Mat/Texture"}, TfToken{"rgb"}}};

    auto &surface = addNode(network, "/Mat/Surface", "ND_surface");
    surface.inputConnections[TfToken{"bsdf"}] = {{SdfPath{"/Mat/Bsdf"}, TfToken{"out"}}};
    network.terminals[HdMaterialTerminalTokens->surface] = {
        SdfPath{"/Mat/Surface"}, TfToken{"out"}
    };

    auto const xml = HdFLuxToMaterialXXml(network, SdfPath{"/Mat"});
    ASSERT_TRUE(xml.has_value());
    validateMaterialX(*xml);
    auto const instance = generateShader(*xml);
    ASSERT_TRUE(instance.has_value()) << xml->xml;
    ASSERT_EQ(instance->textures.size(), 1U);
    EXPECT_EQ(instance->textures.front().image.colorSpace, "lin_rec709");
}

TEST(MaterialXXmlTests, RenamesSurfaceOutputWhenUsdPreviewSurfaceFeedsAMaterialXNode) {
    HdMaterialNetwork2 network;

    auto &preview = addNode(network, "/Mat/Preview", "UsdPreviewSurface");
    preview.parameters[TfToken{"diffuseColor"}] = VtValue{GfVec3f{0.2F, 0.4F, 0.6F}};

    auto &dot = addNode(network, "/Mat/Dot", "ND_dot_surfaceshader");
    dot.inputConnections[TfToken{"in"}] = {{SdfPath{"/Mat/Preview"}, TfToken{"surface"}}};
    network.terminals[HdMaterialTerminalTokens->surface] = {SdfPath{"/Mat/Dot"}, TfToken{"out"}};

    auto const xml = HdFLuxToMaterialXXml(network, SdfPath{"/Mat"});
    ASSERT_TRUE(xml.has_value());
    validateMaterialX(*xml);
}

TEST(MaterialXXmlTests, ProducesNoXmlWhenTheSurfaceTerminalNodeIsMissing) {
    HdMaterialNetwork2 network;
    network.terminals[HdMaterialTerminalTokens->surface] = {
        SdfPath{"/Mat/Missing"}, TfToken{"surface"}
    };

    EXPECT_FALSE(HdFLuxToMaterialXXml(network, SdfPath{"/Mat"}).has_value());
}
