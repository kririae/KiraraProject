#include <MaterialXCore/Document.h>
#include <MaterialXCore/Value.h>
#include <MaterialXFormat/Util.h>
#include <MaterialXGenShader/GenContext.h>
#include <MaterialXGenShader/ShaderGraph.h>
#include <MaterialXGenSlang/SlangShaderGenerator.h>
#include <fmt/format.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <regex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "flux/Optix/SlangCompiler.h"
#include "flux/Shading/Mtlx/FLuxShaderGraphRefactor.h"
#include "flux/Shading/Mtlx/MtlxShaderGenerator.h"
#include "kira/Anyhow.h"

namespace {
/// \brief A material whose two diffuse lobes mix.
constexpr auto mixedDocument = R"mtlx(<?xml version="1.0"?>
<materialx version="1.39">
  <oren_nayar_diffuse_bsdf name="fg" type="BSDF">
    <input name="color" type="color3" value="0.8, 0.2, 0.2" />
    <input name="roughness" type="float" value="0.3" />
  </oren_nayar_diffuse_bsdf>
  <oren_nayar_diffuse_bsdf name="bg" type="BSDF">
    <input name="color" type="color3" value="0.2, 0.2, 0.8" />
    <input name="roughness" type="float" value="0.5" />
  </oren_nayar_diffuse_bsdf>
  <mix name="m" type="BSDF">
    <input name="fg" type="BSDF" nodename="fg" />
    <input name="bg" type="BSDF" nodename="bg" />
    <input name="mix" type="float" value="0.25" />
  </mix>
  <surface name="s" type="surfaceshader">
    <input name="bsdf" type="BSDF" nodename="m" />
  </surface>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="s" />
  </surfacematerial>
</materialx>)mtlx";

/// \brief The same material, with the foreground of the mix left unconnected.
constexpr auto unconnectedDocument = R"mtlx(<?xml version="1.0"?>
<materialx version="1.39">
  <oren_nayar_diffuse_bsdf name="bg" type="BSDF">
    <input name="color" type="color3" value="0.2, 0.2, 0.8" />
  </oren_nayar_diffuse_bsdf>
  <mix name="m" type="BSDF">
    <input name="bg" type="BSDF" nodename="bg" />
    <input name="mix" type="float" value="0.25" />
  </mix>
  <surface name="s" type="surfaceshader">
    <input name="bsdf" type="BSDF" nodename="m" />
  </surface>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="s" />
  </surfacematerial>
</materialx>)mtlx";

/// \brief A material whose color is the image \p file.
[[nodiscard]] std::string imageDocument(std::string const &file) {
    return fmt::format(
        R"mtlx(<?xml version="1.0"?>
<materialx version="1.39">
  <image name="tex" type="color3">
    <input name="file" type="filename" value="{}" />
  </image>
  <oren_nayar_diffuse_bsdf name="fg" type="BSDF">
    <input name="color" type="color3" nodename="tex" />
  </oren_nayar_diffuse_bsdf>
  <surface name="s" type="surfaceshader">
    <input name="bsdf" type="BSDF" nodename="fg" />
  </surface>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="s" />
  </surfacematerial>
</materialx>)mtlx",
        file
    );
}

/// \brief A material whose image gets its file from a constant, which MaterialX elides.
constexpr auto constantFileDocument = R"mtlx(<?xml version="1.0"?>
<materialx version="1.39">
  <constant name="path" type="filename">
    <input name="value" type="filename" value="a.png" />
  </constant>
  <image name="tex" type="color3">
    <input name="file" type="filename" nodename="path" />
  </image>
  <oren_nayar_diffuse_bsdf name="fg" type="BSDF">
    <input name="color" type="color3" nodename="tex" />
  </oren_nayar_diffuse_bsdf>
  <surface name="s" type="surfaceshader">
    <input name="bsdf" type="BSDF" nodename="fg" />
  </surface>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="s" />
  </surfacematerial>
</materialx>)mtlx";

/// \brief A material whose roughness is a float image of an sRGB file.
constexpr auto dataImageDocument = R"mtlx(<?xml version="1.0"?>
<materialx version="1.39">
  <image name="tex" type="float">
    <input name="file" type="filename" value="a.png" colorspace="srgb_texture" />
  </image>
  <oren_nayar_diffuse_bsdf name="fg" type="BSDF">
    <input name="roughness" type="float" nodename="tex" />
  </oren_nayar_diffuse_bsdf>
  <surface name="s" type="surfaceshader">
    <input name="bsdf" type="BSDF" nodename="fg" />
  </surface>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="s" />
  </surfacematerial>
</materialx>)mtlx";

/// \brief A material whose image node sets every input that a texture reads.
constexpr auto imageSettingsDocument = R"mtlx(<?xml version="1.0"?>
<materialx version="1.39">
  <image name="tex" type="color3">
    <input name="file" type="filename" value="a.png" colorspace="srgb_texture" />
    <input name="uaddressmode" type="string" value="clamp" />
    <input name="vaddressmode" type="string" value="mirror" />
    <input name="filtertype" type="string" value="closest" />
    <input name="default" type="color3" value="0.25, 0.5, 0.75" />
  </image>
  <oren_nayar_diffuse_bsdf name="fg" type="BSDF">
    <input name="color" type="color3" nodename="tex" />
  </oren_nayar_diffuse_bsdf>
  <surface name="s" type="surfaceshader">
    <input name="bsdf" type="BSDF" nodename="fg" />
  </surface>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="s" />
  </surfacematerial>
</materialx>)mtlx";

/// \brief A material that mixes two surfaces, with the inputs \p fg and \p bg. Either surface
/// may read the EDF \c white or \c black.
[[nodiscard]] std::string mixedSurfaceDocument(std::string const &fg, std::string const &bg) {
    return fmt::format(
        R"mtlx(<?xml version="1.0"?>
<materialx version="1.39">
  <uniform_edf name="white" type="EDF">
    <input name="color" type="color3" value="1, 1, 1" />
  </uniform_edf>
  <uniform_edf name="black" type="EDF">
    <input name="color" type="color3" value="0, 0, 0" />
  </uniform_edf>
  <surface name="a" type="surfaceshader">
    {}
  </surface>
  <surface name="b" type="surfaceshader">
    {}
  </surface>
  <mix name="m" type="surfaceshader">
    <input name="fg" type="surfaceshader" nodename="a" />
    <input name="bg" type="surfaceshader" nodename="b" />
    <input name="mix" type="float" value="0.25" />
  </mix>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="m" />
  </surfacematerial>
</materialx>)mtlx",
        fg, bg
    );
}

/// \brief The part of a backend that the generated source needs.
constexpr auto contextSource = R"slang(
public struct ShadingContext
{
    public float3 normal;
    public float2 uv;
};

public float3 fluxGetWorldNormal(ShadingContext ctx) { return ctx.normal; }

public float3 fluxGetWorldTangent(ShadingContext ctx) { return float3(1.0, 0.0, 0.0); }

public float3 fluxGetWorldGeometricNormal(ShadingContext ctx) { return ctx.normal; }

public float fluxGetMinMicrofacetAlpha(ShadingContext ctx) { return 0.0; }

public float2 fluxGetTexCoord(ShadingContext ctx) { return ctx.uv; }

public float4 fluxSampleTexture(ShadingContext ctx, uint slot, float2 uv)
{
    return float4(uv, float(slot), 1.0);
}

public float3 fluxToShadingFrame(ShadingContext ctx, float3 v)
{
    let n = ctx.normal;
    let t = abs(n.z) < 0.999 ? normalize(cross(float3(0.0, 0.0, 1.0), n)) : float3(1.0, 0.0, 0.0);
    return float3(dot(v, t), dot(v, cross(n, t)), dot(v, n));
}
)slang";

/// \brief The entry of a backend, which calls the generated \c makeBSDF.
constexpr auto entrySource = R"slang(
import flux_material;
import flux_context;
import shader;

[CudaDeviceExport]
public BSDFResult entry(
    uint* words, ShadingContext ctx, float3 wo, float3 wi, bool eval, float u1, float2 u2)
{
    return execute(makeBSDF(words, ctx), wo, wi, eval, u1, u2);
}
)slang";

/// \brief The entry of a backend, which calls the generated \c makeEDF.
constexpr auto edfEntrySource = R"slang(
import flux_material;
import flux_context;
import shader;

[CudaDeviceExport]
public float3 entry(uint* words, ShadingContext ctx, float3 wo)
{
    return makeEDF(words, ctx).evaluate(wo);
}
)slang";

/// \brief A material that reads a vertex color, which a rasterization pipeline provides.
constexpr auto unsupportedDocument = R"mtlx(<?xml version="1.0"?>
<materialx version="1.39">
  <geomcolor name="vertexColor" type="color3" />
  <oren_nayar_diffuse_bsdf name="fg" type="BSDF">
    <input name="color" type="color3" nodename="vertexColor" />
  </oren_nayar_diffuse_bsdf>
  <surface name="s" type="surfaceshader">
    <input name="bsdf" type="BSDF" nodename="fg" />
  </surface>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="s" />
  </surfacematerial>
</materialx>)mtlx";

/// \brief A material whose color comes from a node that a nodegraph defines, and the nodegraph
/// reads the texture coordinate and an image.
constexpr auto graphDefinedImageDocument = R"mtlx(<?xml version="1.0"?>
<materialx version="1.39">
  <nodedef name="ND_textured" node="textured" nodegroup="material">
    <output name="out" type="color3" />
  </nodedef>
  <nodegraph name="NG_textured" nodedef="ND_textured">
    <texcoord name="tc" type="vector2" />
    <image name="tex" type="color3">
      <input name="file" type="filename" value="a.png" />
      <input name="texcoord" type="vector2" nodename="tc" />
    </image>
    <output name="out" type="color3" nodename="tex" />
  </nodegraph>
  <textured name="color" type="color3" />
  <oren_nayar_diffuse_bsdf name="fg" type="BSDF">
    <input name="color" type="color3" nodename="color" />
  </oren_nayar_diffuse_bsdf>
  <surface name="s" type="surfaceshader">
    <input name="bsdf" type="BSDF" nodename="fg" />
  </surface>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="s" />
  </surfacematerial>
</materialx>)mtlx";

/// \brief A material whose roughness comes from a node that \c genslang implements, and whose color
/// comes from a node that a nodegraph implements.
constexpr auto inheritedDocument = R"mtlx(<?xml version="1.0"?>
<materialx version="1.39">
  <multiply name="roughness" type="float">
    <input name="in1" type="float" value="0.5" />
    <input name="in2" type="float" value="0.6" />
  </multiply>
  <contrast name="color" type="color3">
    <input name="in" type="color3" value="0.8, 0.2, 0.2" />
    <input name="amount" type="float" value="1.5" />
  </contrast>
  <oren_nayar_diffuse_bsdf name="fg" type="BSDF">
    <input name="color" type="color3" nodename="color" />
    <input name="roughness" type="float" nodename="roughness" />
  </oren_nayar_diffuse_bsdf>
  <surface name="s" type="surfaceshader">
    <input name="bsdf" type="BSDF" nodename="fg" />
  </surface>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="s" />
  </surfacematerial>
</materialx>)mtlx";

/// \brief A material whose weight and roughness read two outputs of a node that a nodegraph
/// defines, and the nodegraph reads two outputs of a node with several outputs.
constexpr auto multiOutputDocument = R"mtlx(<?xml version="1.0"?>
<materialx version="1.39">
  <nodedef name="ND_split" node="split" nodegroup="material">
    <input name="in" type="color3" value="0.1, 0.2, 0.3" />
    <output name="first" type="float" />
    <output name="last" type="float" />
  </nodedef>
  <nodegraph name="NG_split" nodedef="ND_split">
    <separate3 name="parts" type="multioutput">
      <input name="in" type="color3" interfacename="in" />
    </separate3>
    <output name="first" type="float" nodename="parts" output="outr" />
    <output name="last" type="float" nodename="parts" output="outb" />
  </nodegraph>
  <nodedef name="ND_extinction_only" node="extinction_only" nodegroup="material">
    <output name="out" type="color3" />
  </nodedef>
  <nodegraph name="NG_extinction_only" nodedef="ND_extinction_only">
    <artistic_ior name="metal" type="multioutput" />
    <output name="out" type="color3" nodename="metal" output="extinction" />
  </nodegraph>
  <split name="s" type="multioutput" />
  <extinction_only name="ext" type="color3" />
  <oren_nayar_diffuse_bsdf name="fg" type="BSDF">
    <input name="color" type="color3" nodename="ext" />
    <input name="weight" type="float" nodename="s" output="first" />
    <input name="roughness" type="float" nodename="s" output="last" />
  </oren_nayar_diffuse_bsdf>
  <surface name="surf" type="surfaceshader">
    <input name="bsdf" type="BSDF" nodename="fg" />
  </surface>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="surf" />
  </surfacematerial>
</materialx>)mtlx";

/// \brief A material whose mix input has a type that its definition does not hold.
constexpr auto malformedDocument = R"mtlx(<?xml version="1.0"?>
<materialx version="1.39">
  <oren_nayar_diffuse_bsdf name="fg" type="BSDF" />
  <oren_nayar_diffuse_bsdf name="bg" type="BSDF" />
  <mix name="m" type="BSDF">
    <input name="fg" type="BSDF" nodename="fg" />
    <input name="bg" type="BSDF" nodename="bg" />
    <input name="mix" type="vector2" />
  </mix>
  <surface name="s" type="surfaceshader">
    <input name="bsdf" type="BSDF" nodename="m" />
  </surface>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="s" />
  </surfacematerial>
</materialx>)mtlx";

/// \brief A material whose roughness is a triangle wave, which a library nodegraph defines with
/// the literal 0.5 and a \c modulo whose divisor is left at its default.
constexpr auto triangleWaveDocument = R"mtlx(<?xml version="1.0"?>
<materialx version="1.39">
  <trianglewave name="wave" type="float">
    <input name="in" type="float" value="0.3" />
  </trianglewave>
  <oren_nayar_diffuse_bsdf name="fg" type="BSDF">
    <input name="roughness" type="float" nodename="wave" />
  </oren_nayar_diffuse_bsdf>
  <surface name="s" type="surfaceshader">
    <input name="bsdf" type="BSDF" nodename="fg" />
  </surface>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="s" />
  </surfacematerial>
</materialx>)mtlx";

/// \brief A material whose roughness is a random float, whose library nodegraph holds a \c range
/// that leaves its \c gamma at its default.
constexpr auto randomFloatDocument = R"mtlx(<?xml version="1.0"?>
<materialx version="1.39">
  <randomfloat name="random" type="float">
    <input name="in" type="float" value="0.3" />
  </randomfloat>
  <oren_nayar_diffuse_bsdf name="fg" type="BSDF">
    <input name="roughness" type="float" nodename="random" />
  </oren_nayar_diffuse_bsdf>
  <surface name="s" type="surfaceshader">
    <input name="bsdf" type="BSDF" nodename="fg" />
  </surface>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="s" />
  </surfacematerial>
</materialx>)mtlx";

/// \brief A material whose roughness comes from a nodegraph, which multiplies its interface input
/// \p scale by the factor \p factor.
[[nodiscard]] std::string nodegraphDocument(std::string_view scale, std::string_view factor) {
    return fmt::format(
        R"mtlx(<?xml version="1.0"?>
<materialx version="1.39">
  <nodegraph name="NG">
    <input name="scale" type="float" value="{}" />
    <multiply name="product" type="float">
      <input name="in1" type="float" interfacename="scale" />
      <input name="in2" type="float" value="{}" />
    </multiply>
    <output name="out" type="float" nodename="product" />
  </nodegraph>
  <oren_nayar_diffuse_bsdf name="fg" type="BSDF">
    <input name="roughness" type="float" nodegraph="NG" output="out" />
  </oren_nayar_diffuse_bsdf>
  <surface name="s" type="surfaceshader">
    <input name="bsdf" type="BSDF" nodename="fg" />
  </surface>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="s" />
  </surfacematerial>
</materialx>)mtlx",
        scale, factor
    );
}

/// \brief A material whose surface is the node \p category, with the inputs \p inputs, and the
/// nodes \p nodes that they read.
[[nodiscard]] std::string surfaceDocument(
    std::string_view category, std::string const &inputs, std::string const &nodes = {}
) {
    return fmt::format(
        R"mtlx(<?xml version="1.0"?>
<materialx version="1.39">
  {}
  <{} name="s" type="surfaceshader">
    {}
  </{}>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="s" />
  </surfacematerial>
</materialx>)mtlx",
        nodes, category, inputs, category
    );
}

/// \brief A \c standard_surface with the inputs \p inputs, and the nodes \p nodes that they read.
[[nodiscard]] std::string
standardSurfaceDocument(std::string const &inputs, std::string const &nodes = {}) {
    return surfaceDocument("standard_surface", inputs, nodes);
}

/// \brief A \c UsdPreviewSurface with the inputs \p inputs, and the nodes \p nodes that they read.
[[nodiscard]] std::string
previewSurfaceDocument(std::string const &inputs, std::string const &nodes = {}) {
    return surfaceDocument("UsdPreviewSurface", inputs, nodes);
}

/// \brief A material whose emission uses every EDF node that the generator supports, except the
/// ones that emit nothing.
constexpr auto emissionNodesDocument = R"mtlx(<?xml version="1.0"?>
<materialx version="1.39">
  <uniform_edf name="uniform" type="EDF">
    <input name="color" type="color3" value="0.5, 0.25, 0.125" />
  </uniform_edf>
  <multiply name="scaled" type="EDF">
    <input name="in1" type="EDF" nodename="uniform" />
    <input name="in2" type="color3" value="2, 2, 2" />
  </multiply>
  <multiply name="halved" type="EDF">
    <input name="in1" type="EDF" nodename="scaled" />
    <input name="in2" type="float" value="0.5" />
  </multiply>
  <generalized_schlick_edf name="rim" type="EDF">
    <input name="color0" type="color3" value="0.1, 0.1, 0.1" />
    <input name="color90" type="color3" value="1, 1, 1" />
    <input name="base" type="EDF" nodename="halved" />
  </generalized_schlick_edf>
  <add name="sum" type="EDF">
    <input name="in1" type="EDF" nodename="rim" />
    <input name="in2" type="EDF" nodename="uniform" />
  </add>
  <mix name="blend" type="EDF">
    <input name="fg" type="EDF" nodename="sum" />
    <input name="bg" type="EDF" nodename="uniform" />
    <input name="mix" type="float" value="0.5" />
  </mix>
  <surface name="s" type="surfaceshader">
    <input name="edf" type="EDF" nodename="blend" />
  </surface>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="s" />
  </surfacematerial>
</materialx>)mtlx";

/// \brief A material whose two surfaces emit, and that lists the back one first.
constexpr auto backSurfaceDocument = R"mtlx(<?xml version="1.0"?>
<materialx version="1.39">
  <uniform_edf name="green" type="EDF">
    <input name="color" type="color3" value="0, 1, 0" />
  </uniform_edf>
  <surface name="back" type="surfaceshader">
    <input name="edf" type="EDF" nodename="green" />
  </surface>
  <uniform_edf name="red" type="EDF">
    <input name="color" type="color3" value="1, 0, 0" />
  </uniform_edf>
  <surface name="front" type="surfaceshader">
    <input name="edf" type="EDF" nodename="red" />
  </surface>
  <surfacematerial name="M" type="material">
    <input name="backsurfaceshader" type="surfaceshader" nodename="back" />
    <input name="surfaceshader" type="surfaceshader" nodename="front" />
  </surfacematerial>
</materialx>)mtlx";

/// \brief A material whose uniform emission is black.
constexpr auto blackUniformDocument = R"mtlx(<?xml version="1.0"?>
<materialx version="1.39">
  <uniform_edf name="e" type="EDF">
    <input name="color" type="color3" value="0, 0, 0" />
  </uniform_edf>
  <surface name="s" type="surfaceshader">
    <input name="edf" type="EDF" nodename="e" />
  </surface>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="s" />
  </surfacematerial>
</materialx>)mtlx";

/// \brief A material whose emission is a conical EDF.
constexpr auto conicalDocument = R"mtlx(<?xml version="1.0"?>
<materialx version="1.39">
  <conical_edf name="cone" type="EDF" />
  <surface name="s" type="surfaceshader">
    <input name="edf" type="EDF" nodename="cone" />
  </surface>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="s" />
  </surfacematerial>
</materialx>)mtlx";

constexpr auto usdPreviewSurfaceDocument = R"mtlx(<?xml version="1.0"?>
<materialx version="1.39">
  <UsdPreviewSurface name="s" type="surfaceshader" />
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="s" />
  </surfacematerial>
</materialx>)mtlx";

[[nodiscard]] flux::MtlxShaderGenerator::GenerationResult tryGenerate(std::string const &document) {
    auto const generator = flux::MtlxShaderGenerator{FLUX_MATERIALX_DIR};
    return generator.generate(document, "M", {});
}

[[nodiscard]] flux::ShaderInstance generate(std::string const &document) {
    auto result = tryGenerate(document);
    if (!result.instance)
        throw kira::Anyhow{"the generator produced no shader"};
    return *std::move(result.instance);
}

[[nodiscard]] std::string readLibrary() {
    auto const path = std::string{FLUX_SLANG_DIR} + "/flux-material.slang";
    auto stream = std::ifstream{path};
    if (!stream)
        throw kira::Anyhow{"cannot read {}", path};
    return {std::istreambuf_iterator<char>{stream}, std::istreambuf_iterator<char>{}};
}

[[nodiscard]] std::string
compile(flux::ShaderAssetSpec const &spec, std::string const &entry = entrySource) {
    auto const compiler = flux::SlangCompiler{flux::SlangCompiler::Target::CudaSource};
    auto const modules = std::vector{
        flux::SlangModule{.name = "flux_material", .source = readLibrary()},
        flux::SlangModule{.name = "flux_context", .source = contextSource},
        flux::SlangModule{.name = "shader", .source = spec.source},
        flux::SlangModule{.name = "entry", .source = entry},
    };
    return compiler.compile(modules, "entry");
}

void expectOneConcreteType(
    flux::ShaderInstance const &instance, std::string const &entry = entrySource
) {
    auto const code = compile(instance.spec, entry);

    EXPECT_EQ(code.find("AnyValue"), std::string::npos);
}
} // namespace

TEST(MtlxGeneratorTests, AFloatValueChangesTheWordsAndNotTheSource) {
    struct Row {
        char const *name;
        std::string document;
    };
    auto const rows = std::vector<Row>{
        {"an input of a node", mixedDocument},
        {"an interface input of a library nodegraph", triangleWaveDocument},
        {"an interface input of a nodegraph of the document", nodegraphDocument("0.3", "0.5")},
        {"an input of a node of a nodegraph of the document", nodegraphDocument("0.5", "0.3")},
        {"an interface input that a library nodegraph reads through a library nodegraph inside it",
         surfaceDocument(
             "open_pbr_surface",
             R"(<input name="specular_roughness_anisotropy" type="float" value="0.3" />)"
         )},
    };

    for (auto const &row : rows) {
        SCOPED_TRACE(row.name);
        auto changed = row.document;
        changed.replace(changed.find(R"("0.3)"), 4, R"("0.4)");

        auto const first = generate(row.document);
        auto const second = generate(changed);

        auto expected = first.words;
        std::ranges::replace(
            expected, std::bit_cast<std::uint32_t>(0.3F), std::bit_cast<std::uint32_t>(0.4F)
        );
        EXPECT_EQ(first.spec.source, second.spec.source);
        EXPECT_NE(second.words, first.words);
        EXPECT_EQ(second.words, expected);
    }
}

TEST(MtlxGeneratorTests, AValueThatTheDocumentDoesNotAuthorStaysInTheSource) {
    struct Row {
        char const *name;
        std::string document;
        std::vector<std::string> lines;
    };
    auto const rows = std::vector<Row>{
        {"a literal of a library nodegraph, and an input that a node of one omits",
         triangleWaveDocument,
         {R"(static const float n\d+_in2 = 0\.5;)", R"(static const float n\d+_in2 = 1;)"}},
        {"an input that a node of a nested library nodegraph omits",
         randomFloatDocument,
         {R"(static const float n\d+_high = 1;)"}},
        {"an input that a node with its own implementation omits",
         mixedDocument,
         {R"(static const float n\d+_weight = 1;)"}},
        {"an input that a node that a library nodegraph defines omits",
         inheritedDocument,
         {R"(static const float n\d+_in2 = 0\.5;)"}},
        {"an input that a node that a nodegraph of the document defines omits",
         multiOutputDocument,
         {R"(const float3 n\d+_in = float3\(0\.1, 0\.2, 0\.3\);)"}},
    };

    for (auto const &row : rows) {
        SCOPED_TRACE(row.name);
        auto const source = generate(row.document).spec.source;

        for (auto const &line : row.lines)
            EXPECT_TRUE(std::regex_search(source, std::regex{line})) << line;
    }
}

TEST(MtlxGeneratorTests, AnInputThatTheDocumentAuthorsAtItsDefaultIsAWord) {
    struct Row {
        char const *name;
        std::string document;
        std::string after;
        std::string input;
        std::string line;
    };
    auto const rows = std::vector<Row>{
        {"a node with its own implementation", mixedDocument,
         R"(<input name="roughness" type="float" value="0.3" />)",
         R"(<input name="weight" type="float" value="1" />)",
         R"(float n\d+_weight = asfloat\(words\[)"},
        {"a node that a nodegraph defines", inheritedDocument,
         R"(<input name="amount" type="float" value="1.5" />)",
         R"(<input name="pivot" type="float" value="0.5" />)",
         R"(float n\d+_in2 = asfloat\(words\[)"},
    };

    for (auto const &row : rows) {
        SCOPED_TRACE(row.name);
        auto document = row.document;
        auto const at = document.find(row.after) + row.after.size();
        document.insert(at, row.input);

        auto const source = generate(document).spec.source;

        EXPECT_TRUE(std::regex_search(source, std::regex{row.line}));
    }
}

TEST(MtlxGeneratorTests, WarnsOfAnUnreadInputOnlyIfTheDocumentAuthorsIt) {
    struct Row {
        char const *name;
        std::string document;
        std::vector<std::string> diagnostics;
    };
    auto const half = R"(<input name="opacity" type="float" value="0.5" />)";
    auto const one = R"(<constant name="one" type="float">
        <input name="value" type="float" value="1" />
    </constant>)";
    auto const rows = std::vector<Row>{
        {"no input authored", surfaceDocument("open_pbr_surface", ""), {}},
        {"explicitly opaque",
         surfaceDocument("surface", R"(<input name="opacity" type="float" value="1" />)"),
         {}},
        {"two surfaces", mixedSurfaceDocument(half, half), {"renders opaque"}},
        {"texture",
         surfaceDocument(
             "surface", R"(<input name="opacity" type="float" nodename="tex" />)",
             R"(<image name="tex" type="float">
                  <input name="file" type="filename" value="mask.png" />
                </image>)"
         ),
         {"s/opacity"}},
        {"white opacity", standardSurfaceDocument(""), {}},
        {"one channel below one",
         standardSurfaceDocument(R"(<input name="opacity" type="color3" value="1, 1, 0" />)"),
         {"renders opaque"}},
        {"constant opacity",
         surfaceDocument(
             "open_pbr_surface", R"(<input name="geometry_opacity" type="float" nodename="one" />)",
             one
         ),
         {}},
        {"opaque preview",
         previewSurfaceDocument(R"(<input name="opacity" type="float" nodename="one" />)", one),
         {}},
        {"opaque preview in presence mode",
         previewSurfaceDocument(
             R"(<input name="opacity" type="float" nodename="one" />
             <input name="opacityMode" type="integer" value="1" />
             <input name="displacement" type="float" value="0.5" />)",
             one
         ),
         {"s/displacement"}},
        {"two preview surfaces",
         R"mtlx(<?xml version="1.0"?>
<materialx version="1.39">
  <UsdPreviewSurface name="front" type="surfaceshader">
    <input name="opacity" type="float" value="0.6" />
  </UsdPreviewSurface>
  <UsdPreviewSurface name="back" type="surfaceshader">
    <input name="opacity" type="float" value="0.4" />
  </UsdPreviewSurface>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="front" />
    <input name="backsurfaceshader" type="surfaceshader" nodename="back" />
  </surfacematerial>
</materialx>)mtlx",
         {"/opacity", "backsurfaceshader"}},
        {"blended alpha",
         surfaceDocument("gltf_pbr", R"(<input name="alpha_mode" type="integer" value="2" />
             <input name="alpha" type="float" value="0.5" />)"),
         {"renders opaque"}},
        {"an unread input authored",
         surfaceDocument(
             "open_pbr_surface", R"(<input name="geometry_opacity" type="float" value="0.5" />)"
         ),
         {"opacity' is not read"}},
    };

    for (auto const &row : rows) {
        SCOPED_TRACE(row.name);
        auto const result = tryGenerate(row.document);

        ASSERT_TRUE(result.instance);
        ASSERT_EQ(result.diagnostics.size(), row.diagnostics.size());
        for (auto i = std::size_t{}; i < row.diagnostics.size(); ++i)
            EXPECT_NE(result.diagnostics[i].find(row.diagnostics[i]), std::string::npos);
    }
}

TEST(MtlxGeneratorTests, CompilesAMixedMaterialToOneConcreteType) {
    expectOneConcreteType(generate(mixedDocument));
    auto const surfaces = generate(mixedSurfaceDocument(
        R"(<input name="edf" type="EDF" nodename="white" />)",
        R"(<input name="thin_walled" type="boolean" value="true" />)"
    ));
    expectOneConcreteType(surfaces);
    expectOneConcreteType(surfaces, edfEntrySource);
}

TEST(MtlxGeneratorTests, CompilesAnUnconnectedClosureInputToOneConcreteType) {
    expectOneConcreteType(generate(unconnectedDocument));
}

TEST(MtlxGeneratorTests, CompilesTheNodesThatTheTargetInherits) {
    expectOneConcreteType(generate(inheritedDocument));
}

TEST(MtlxGeneratorTests, ANodegraphThatDefinesANodeReadsTheContextAndTheTextures) {
    auto const instance = generate(graphDefinedImageDocument);

    ASSERT_EQ(instance.textures.size(), 1U);
    EXPECT_EQ(instance.textures[0].image.resolvedPath.getPathString(), "a.png");
    expectOneConcreteType(instance);
}

TEST(MtlxGeneratorTests, GeneratesNothingForANodeThatGenfluxCannotRun) {
    auto const result = tryGenerate(unsupportedDocument);

    EXPECT_FALSE(result.instance);
    EXPECT_EQ(result.diagnostics.size(), 1U);
}

TEST(MtlxGeneratorTests, GeneratesNothingForADocumentThatMaterialXCannotBuild) {
    auto const result = tryGenerate(malformedDocument);

    EXPECT_FALSE(result.instance);
    EXPECT_EQ(result.diagnostics.size(), 1U);
}

TEST(MtlxGeneratorTests, GeneratesNothingForADocumentThatDoesNotParse) {
    auto const result = tryGenerate("<materialx");

    EXPECT_FALSE(result.instance);
    EXPECT_EQ(result.diagnostics.size(), 1U);
}

TEST(MtlxGeneratorTests, AnImageFileChangesTheTexturesAndNotTheSource) {
    auto const first = generate(imageDocument("a.png"));
    auto const second = generate(imageDocument("b.png"));

    EXPECT_EQ(first.spec.source, second.spec.source);
    ASSERT_EQ(first.textures.size(), 1U);
    ASSERT_EQ(second.textures.size(), 1U);
    EXPECT_EQ(first.textures[0].image.resolvedPath.getPathString(), "a.png");
    EXPECT_EQ(second.textures[0].image.resolvedPath.getPathString(), "b.png");
    expectOneConcreteType(first);
}

TEST(MtlxGeneratorTests, TheNameOfANodeChangesNeitherTheSourceNorTheWords) {
    struct Row {
        char const *name;
        std::string_view document;
        std::string from;
        std::string to;
    };
    auto const rows = std::to_array<Row>({
        {"the material", mixedDocument, "M", "Other"},
        {"a node", mixedDocument, "fg", "zz"},
        {"a node with an unconnected closure input", unconnectedDocument, "m", "zz"},
    });

    auto const generator = flux::MtlxShaderGenerator{FLUX_MATERIALX_DIR};
    for (auto const &row : rows) {
        SCOPED_TRACE(row.name);
        // The name of an element, or a connection to it, and not the name of an input.
        auto const reference =
            std::regex{fmt::format(R"re(((<(?!input)\w+ |node)name=)"{}")re", row.from)};
        auto const renamed = std::regex_replace(
            std::string{row.document}, reference, fmt::format(R"re($1"{}")re", row.to)
        );
        auto const material = row.from == "M" ? row.to : std::string{"M"};

        auto const first = generator.generate(std::string{row.document}, "M", {});
        auto const second = generator.generate(renamed, material, {});

        ASSERT_NE(renamed, row.document);
        ASSERT_TRUE(first.instance);
        ASSERT_TRUE(second.instance);
        EXPECT_EQ(first.instance->spec.source, second.instance->spec.source);
        EXPECT_EQ(first.instance->words, second.instance->words);
    }
}

TEST(MtlxGeneratorTests, AnImageNodeSetsTheSpecOfItsTexture) {
    auto const instance = generate(imageSettingsDocument);

    ASSERT_EQ(instance.textures.size(), 1U);
    EXPECT_EQ(
        instance.textures[0],
        (flux::ImageTextureSpec{
            .image =
                {.resolvedPath = flux::ResolvedPath{"a.png"},
                 .colorSpace = std::string{flux::srgbTexture}},
            .addressModes =
                {flux::ImageTextureAddressMode::Clamp, flux::ImageTextureAddressMode::Mirror},
            .filterMode = flux::ImageTextureFilterMode::Point,
        })
    );
}

TEST(MtlxGeneratorTests, AFileNameIsRelativeToTheDirectoryOfTheDocumentWhetherOrNotItExists) {
    auto const generator = flux::MtlxShaderGenerator{FLUX_MATERIALX_DIR};
    auto const result = generator.generate(
        imageSettingsDocument, "M", flux::ResolvedPath{"/documents/scene/scene.mtlx"}
    );

    ASSERT_TRUE(result.instance);
    ASSERT_EQ(result.instance->textures.size(), 1U);
    auto const separator = static_cast<char>(std::filesystem::path::preferred_separator);
    EXPECT_EQ(
        result.instance->textures[0].image.resolvedPath.getPathString(),
        "/documents/scene" + (separator + std::string{"a.png"})
    );
}

TEST(MtlxGeneratorTests, AFileNameWithoutABaseDirectoryPassesUnchanged) {
    auto document = std::string{imageSettingsDocument};
    document.replace(document.find("a.png"), std::string_view{"a.png"}.size(), "s3://b/a.png");

    auto const instance = generate(document);

    ASSERT_EQ(instance.textures.size(), 1U);
    EXPECT_EQ(instance.textures[0].image.resolvedPath.getPathString(), "s3://b/a.png");
}

TEST(MtlxGeneratorTests, AnImageKeepsTheColorSpaceOfItsFile) {
    auto document = std::string{imageSettingsDocument};
    document.replace(
        document.find("srgb_texture"), std::string_view{"srgb_texture"}.size(), "acescg"
    );

    auto const instance = generate(document);

    ASSERT_EQ(instance.textures.size(), 1U);
    EXPECT_EQ(instance.textures[0].image.colorSpace, "acescg");
}

TEST(MtlxGeneratorTests, AConstantFeedsTheFileOfAnImage) {
    auto const instance = generate(constantFileDocument);

    ASSERT_EQ(instance.textures.size(), 1U);
    EXPECT_EQ(instance.textures[0].image.resolvedPath.getPathString(), "a.png");
    expectOneConcreteType(instance);
}

TEST(MtlxGeneratorTests, AFloatImageIsLinearWhateverItsFileSays) {
    auto const instance = generate(dataImageDocument);

    ASSERT_EQ(instance.textures.size(), 1U);
    EXPECT_EQ(instance.textures[0].image.colorSpace, flux::linearRec709);
}

TEST(MtlxGeneratorTests, FindsTheRadianceOfAnEmissionThatNoImageFeeds) {
    struct Row {
        char const *name;
        std::string document;
        std::optional<flux::Spectrum> constantRadiance;
        bool warns;
    };
    auto const emitting = std::string{R"(<input name="edf" type="EDF" nodename="white" />)"};
    auto const dark = std::string{R"(<input name="edf" type="EDF" nodename="black" />)"};
    auto unconnected = mixedSurfaceDocument("", dark);
    auto const fg = std::string_view{R"(<input name="fg" type="surfaceshader" nodename="a" />)"};
    unconnected.erase(unconnected.find(fg), fg.size());
    auto const rows = std::vector<Row>{
        {"no emission",
         standardSurfaceDocument(R"(<input name="emission" type="float" value="0" />)"),
         flux::Spectrum{}, false},
        {"a literal emission",
         standardSurfaceDocument(
             R"(<input name="emission" type="float" value="2" />
                <input name="emission_color" type="color3" value="1, 0.5, 0" />)"
         ),
         flux::Spectrum{2.0F, 1.0F, 0.0F}, false},
        {"an image as the emission color",
         standardSurfaceDocument(
             R"(<input name="emission" type="float" value="1" />
                <input name="emission_color" type="color3" nodename="tex" />)",
             R"(<image name="tex" type="color3">
                  <input name="file" type="filename" value="a.png" />
                </image>)"
         ),
         std::nullopt, false},
        {"a black uniform EDF", blackUniformDocument, flux::Spectrum{}, false},
        {"the defaults of UsdPreviewSurface", usdPreviewSurfaceDocument, flux::Spectrum{}, false},
        {"a conical EDF", conicalDocument, flux::Spectrum{}, true},
        {"a back surface listed first", backSurfaceDocument, flux::Spectrum{1.0F, 0.0F, 0.0F},
         true},
        {"a mix whose foreground emits", mixedSurfaceDocument(emitting, dark), std::nullopt, true},
        {"a mix whose background emits", mixedSurfaceDocument(dark, emitting), std::nullopt, true},
        {"a mix whose surfaces emit nothing", mixedSurfaceDocument(dark, ""), flux::Spectrum{},
         false},
        {"a mix with an unconnected surface", unconnected, flux::Spectrum{}, false},
    };

    for (auto const &row : rows) {
        SCOPED_TRACE(row.name);
        auto const result = tryGenerate(row.document);

        ASSERT_TRUE(result.instance);
        EXPECT_EQ(result.instance->constantRadiance, row.constantRadiance);
        EXPECT_EQ(result.diagnostics.size(), row.warns ? 1U : 0U);
    }

    auto shared = mixedSurfaceDocument(emitting, "");
    auto const bg = std::string_view{R"(nodename="b")"};
    shared.replace(shared.find(bg), bg.size(), R"(nodename="a")");
    auto const result = tryGenerate(shared);
    ASSERT_TRUE(result.instance);
    EXPECT_TRUE(result.instance->spec.twoSidedEmission);
    EXPECT_EQ(result.diagnostics.size(), 1U);
}

TEST(MtlxGeneratorTests, AThinWalledSurfaceSharesNoSourceWithAClosedOne) {
    auto const closed = generate(
        surfaceDocument("surface", R"(<input name="thin_walled" type="boolean" value="false" />)")
    );
    auto const thin = generate(
        surfaceDocument("surface", R"(<input name="thin_walled" type="boolean" value="true" />)")
    );

    EXPECT_FALSE(closed.spec.twoSidedEmission);
    EXPECT_TRUE(thin.spec.twoSidedEmission);
    EXPECT_NE(closed.spec.source, thin.spec.source);
}

TEST(MtlxGeneratorTests, CompilesTheEdfNodesToOneConcreteType) {
    auto const instance = generate(emissionNodesDocument);

    EXPECT_EQ(instance.constantRadiance, std::nullopt);
    expectOneConcreteType(instance, edfEntrySource);
}

TEST(MtlxGeneratorTests, EachOutputOfAGraphDefinedNodeReadsItsOwnChannel) {
    auto const instance = generate(multiOutputDocument);

    auto const &source = instance.spec.source;
    auto first = std::smatch{};
    auto last = std::smatch{};
    ASSERT_TRUE(
        std::regex_search(source, first, std::regex{R"(static const int (n\d+)_index = 0;)"})
    );
    ASSERT_TRUE(
        std::regex_search(source, last, std::regex{R"(static const int (n\d+)_index = 2;)"})
    );
    auto const call = fmt::format(
        R"(makeOrenNayarDiffuseBSDF\({}_out, n\d+_extinction, {}_out,)", first[1].str(),
        last[1].str()
    );
    EXPECT_TRUE(std::regex_search(source, std::regex{call}));
}

TEST(MtlxGeneratorTests, APreviewSurfaceGeneratesAndWarnsOnlyOfTheInputsThatItDrops) {
    struct Row {
        char const *name;
        std::string document;
        std::optional<flux::Spectrum> constantRadiance;
        std::vector<std::string> diagnostics;
        std::size_t textures;
    };
    auto const rows = std::vector<Row>{
        {"every input authored", previewSurfaceDocument(R"(
             <input name="diffuseColor" type="color3" value="0.8, 0.2, 0.1" />
             <input name="emissiveColor" type="color3" value="1, 0.5, 0.25" />
             <input name="useSpecularWorkflow" type="integer" value="1" />
             <input name="specularColor" type="color3" value="0.5, 0.5, 0.5" />
             <input name="metallic" type="float" value="0.3" />
             <input name="roughness" type="float" value="0.4" />
             <input name="clearcoat" type="float" value="0.5" />
             <input name="clearcoatRoughness" type="float" value="0.2" />
             <input name="opacity" type="float" value="0.7" />
             <input name="ior" type="float" value="1.4" />
             <input name="normal" type="vector3" value="0.6, 0.2, 0.8" />
             <input name="displacement" type="float" value="0.1" />
             <input name="occlusion" type="float" value="0.5" />)"),
         flux::Spectrum{1.0F, 0.5F, 0.25F}, std::vector<std::string>{"s/opacity", "s/displacement"},
         0},
        {"textures through a primvar reader and a transform",
         previewSurfaceDocument(
             R"(<input name="diffuseColor" type="color3" nodename="tex" output="rgb" />
                <input name="roughness" type="float" nodename="tex" output="r" />
                <input name="metallic" type="float" nodename="tex" output="g" />)",
             R"(<UsdPrimvarReader name="st" type="vector2">
                  <input name="varname" type="string" value="st" />
                </UsdPrimvarReader>
                <UsdTransform2d name="xf" type="vector2">
                  <input name="in" type="vector2" nodename="st" />
                  <input name="rotation" type="float" value="30" />
                  <input name="scale" type="vector2" value="2, 3" />
                </UsdTransform2d>
                <UsdUVTexture name="tex" type="multioutput">
                  <input name="file" type="filename" value="a.png" colorspace="srgb_texture" />
                  <input name="st" type="vector2" nodename="xf" />
                  <input name="scale" type="color4" value="2, 2, 2, 1" />
                </UsdUVTexture>)"
         ),
         flux::Spectrum{}, std::vector<std::string>{}, 1},
    };

    for (auto const &row : rows) {
        SCOPED_TRACE(row.name);
        auto const result = tryGenerate(row.document);

        ASSERT_TRUE(result.instance);
        EXPECT_EQ(result.instance->constantRadiance, row.constantRadiance);
        ASSERT_EQ(result.diagnostics.size(), row.diagnostics.size());
        for (auto i = std::size_t{}; i < row.diagnostics.size(); ++i)
            EXPECT_NE(result.diagnostics[i].find(row.diagnostics[i]), std::string::npos);
        EXPECT_EQ(result.instance->textures.size(), row.textures);
        expectOneConcreteType(*result.instance);
        expectOneConcreteType(*result.instance, edfEntrySource);
    }
}

TEST(MtlxGeneratorTests, APreviewTextureKeepsItsColorSpaceAndTakesBlackAsABorder) {
    auto const result = tryGenerate(previewSurfaceDocument(
        R"(<input name="diffuseColor" type="color3" nodename="tex" output="rgb" />)",
        R"(<UsdUVTexture name="tex" type="multioutput">
             <input name="file" type="filename" value="a.png" colorspace="auto" />
             <input name="wrapS" type="string" value="black" />
             <input name="wrapT" type="string" value="black" />
           </UsdUVTexture>)"
    ));

    ASSERT_TRUE(result.instance);
    for (auto const &diagnostic : result.diagnostics)
        EXPECT_EQ(diagnostic.find("addressmode"), std::string::npos);
    ASSERT_EQ(result.instance->textures.size(), 1U);
    EXPECT_EQ(
        result.instance->textures[0],
        (flux::ImageTextureSpec{
            .image = {.resolvedPath = flux::ResolvedPath{"a.png"}, .colorSpace = "auto"},
            .addressModes = {
                flux::ImageTextureAddressMode::Border, flux::ImageTextureAddressMode::Border
            },
        })
    );
}

TEST(MtlxGeneratorTests, ElidesLiteralIdentitiesZeroProductsAndDeadBranches) {
    constexpr auto document = R"mtlx(<?xml version="1.0"?>
<materialx version="1.39">
  <texcoord name="tc" type="vector2" />
  <rotate2d name="rot" type="vector2">
    <input name="in" type="vector2" nodename="tc" />
    <input name="amount" type="float" value="0" />
  </rotate2d>
  <image name="liveTex" type="color3">
    <input name="file" type="filename" value="live.png" />
    <input name="texcoord" type="vector2" nodename="rot" />
  </image>
  <image name="deadTex" type="color3">
    <input name="file" type="filename" value="dead.png" />
  </image>
  <multiply name="mulOneR" type="color3">
    <input name="in1" type="color3" nodename="liveTex" />
    <input name="in2" type="color3" value="1, 1, 1" />
  </multiply>
  <multiply name="mulOneL" type="color3">
    <input name="in1" type="color3" value="1, 1, 1" />
    <input name="in2" type="color3" nodename="mulOneR" />
  </multiply>
  <add name="addZeroR" type="color3">
    <input name="in1" type="color3" nodename="mulOneL" />
    <input name="in2" type="color3" value="0, 0, 0" />
  </add>
  <add name="addZeroL" type="color3">
    <input name="in1" type="color3" value="0, 0, 0" />
    <input name="in2" type="color3" nodename="addZeroR" />
  </add>
  <subtract name="subZero" type="color3">
    <input name="in1" type="color3" nodename="addZeroL" />
    <input name="in2" type="color3" value="0, 0, 0" />
  </subtract>
  <divide name="divOne" type="color3">
    <input name="in1" type="color3" nodename="subZero" />
    <input name="in2" type="float" value="1" />
  </divide>
  <power name="powOne" type="color3">
    <input name="in1" type="color3" nodename="divOne" />
    <input name="in2" type="float" value="1" />
  </power>
  <mix name="staticMix0" type="color3">
    <input name="fg" type="color3" nodename="deadTex" />
    <input name="bg" type="color3" nodename="powOne" />
    <input name="mix" type="float" value="0" />
  </mix>
  <mix name="staticMix1" type="color3">
    <input name="fg" type="color3" nodename="staticMix0" />
    <input name="bg" type="color3" nodename="deadTex" />
    <input name="mix" type="float" value="1" />
  </mix>
  <ifgreater name="ifGtTrue" type="color3">
    <input name="value1" type="float" value="2" />
    <input name="value2" type="float" value="1" />
    <input name="in1" type="color3" nodename="staticMix1" />
    <input name="in2" type="color3" nodename="deadTex" />
  </ifgreater>
  <ifgreater name="ifGtFalse" type="color3">
    <input name="value1" type="float" value="1" />
    <input name="value2" type="float" value="2" />
    <input name="in1" type="color3" nodename="deadTex" />
    <input name="in2" type="color3" nodename="ifGtTrue" />
  </ifgreater>
  <ifgreatereq name="ifGeTrue" type="color3">
    <input name="value1" type="float" value="2" />
    <input name="value2" type="float" value="2" />
    <input name="in1" type="color3" nodename="ifGtFalse" />
    <input name="in2" type="color3" nodename="deadTex" />
  </ifgreatereq>
  <ifgreatereq name="ifGeFalse" type="color3">
    <input name="value1" type="float" value="1" />
    <input name="value2" type="float" value="2" />
    <input name="in1" type="color3" nodename="deadTex" />
    <input name="in2" type="color3" nodename="ifGeTrue" />
  </ifgreatereq>
  <ifequal name="ifEqTrue" type="color3">
    <input name="value1" type="boolean" value="true" />
    <input name="value2" type="boolean" value="true" />
    <input name="in1" type="color3" nodename="ifGeFalse" />
    <input name="in2" type="color3" nodename="deadTex" />
  </ifequal>
  <ifequal name="ifEqFalse" type="color3">
    <input name="value1" type="integer" value="1" />
    <input name="value2" type="integer" value="2" />
    <input name="in1" type="color3" nodename="deadTex" />
    <input name="in2" type="color3" nodename="ifEqTrue" />
  </ifequal>
  <image name="deadFloatTex" type="float">
    <input name="file" type="filename" value="zeroed.png" />
  </image>
  <multiply name="zeroOut" type="float">
    <input name="in1" type="float" nodename="deadFloatTex" />
    <input name="in2" type="float" value="0" />
  </multiply>
  <oren_nayar_diffuse_bsdf name="d" type="BSDF">
    <input name="color" type="color3" nodename="ifEqFalse" />
    <input name="roughness" type="float" nodename="zeroOut" />
  </oren_nayar_diffuse_bsdf>
  <surface name="s" type="surfaceshader">
    <input name="bsdf" type="BSDF" nodename="d" />
  </surface>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="s" />
  </surfacematerial>
</materialx>)mtlx";

    auto const instance = generate(document);
    auto const makeBsdfPos = instance.spec.source.find("public IBSDF makeBSDF");
    ASSERT_NE(makeBsdfPos, std::string::npos);
    auto const body = instance.spec.source.substr(makeBsdfPos);

    ASSERT_EQ(instance.textures.size(), 1U);
    EXPECT_EQ(instance.textures[0].image.resolvedPath.getPathString(), "live.png");
    EXPECT_EQ(body.find("mx_rotate2d"), std::string::npos);
    EXPECT_EQ(body.find("pow("), std::string::npos);
    EXPECT_EQ(body.find(" * "), std::string::npos);
    EXPECT_EQ(body.find(" + "), std::string::npos);
    EXPECT_EQ(body.find(" - "), std::string::npos);
    EXPECT_EQ(body.find(" / "), std::string::npos);
    EXPECT_EQ(body.find("lerp("), std::string::npos);
    EXPECT_EQ(body.find(" ? "), std::string::npos);
    EXPECT_TRUE(std::regex_search(body, std::regex{R"(static const float n\d+_roughness = 0;)"}));
    EXPECT_TRUE(
        std::regex_search(
            body, std::regex{R"(makeOrenNayarDiffuseBSDF\(n\d+_weight, n\d+_out, n\d+_roughness,)"}
        )
    );
    expectOneConcreteType(instance);
}

TEST(MtlxGeneratorTests, DefaultOpenPbrSurfaceElidesCoatFuzzMixAndUniformEdf) {
    auto const defaultSurface = generate(surfaceDocument("open_pbr_surface", ""));
    auto const coatedSurface = generate(surfaceDocument(
        "open_pbr_surface", R"(<input name="coat_weight" type="float" value="0.5" />)"
    ));

    auto const countOccurrences = [](std::string const &text, std::string_view needle) {
        std::size_t count{};
        for (auto pos = text.find(needle); pos != std::string::npos;
             pos = text.find(needle, pos + needle.size()))
            ++count;
        return count;
    };

    auto const defaultPos = defaultSurface.spec.source.find("public IBSDF makeBSDF");
    auto const coatedPos = coatedSurface.spec.source.find("public IBSDF makeBSDF");
    ASSERT_NE(defaultPos, std::string::npos);
    ASSERT_NE(coatedPos, std::string::npos);
    auto const defaultBody = defaultSurface.spec.source.substr(defaultPos);
    auto const coatedBody = coatedSurface.spec.source.substr(coatedPos);

    EXPECT_EQ(defaultSurface.constantRadiance, flux::Spectrum{});
    EXPECT_NE(defaultBody.find("return EmptyEDF();"), std::string::npos);
    EXPECT_EQ(defaultBody.find("makeUniformEDF"), std::string::npos);
    EXPECT_EQ(defaultBody.find("makeGeneralizedSchlickEDF"), std::string::npos);
    EXPECT_EQ(defaultBody.find("makeSheenBSDF"), std::string::npos);
    EXPECT_EQ(defaultBody.find("makeMixBSDF"), std::string::npos);
    EXPECT_EQ(countOccurrences(defaultBody, "makeDielectricBSDF"), 1U);
    EXPECT_EQ(countOccurrences(defaultBody, "makeLayerBSDF"), 1U);
    EXPECT_EQ(countOccurrences(coatedBody, "makeDielectricBSDF"), 2U);
    EXPECT_EQ(countOccurrences(coatedBody, "makeLayerBSDF"), 2U);
    expectOneConcreteType(defaultSurface);
}

TEST(MtlxGeneratorTests, NonEmissiveMaterialEmitsEmptyEdfAndElidesZeroColorEdf) {
    auto const black = generate(blackUniformDocument);
    EXPECT_EQ(black.constantRadiance, flux::Spectrum{});
    EXPECT_NE(black.spec.source.find("return EmptyEDF();"), std::string::npos);
    EXPECT_EQ(black.spec.source.find("makeUniformEDF"), std::string::npos);
    expectOneConcreteType(black, edfEntrySource);

    auto const zeroScaledEdf = generate(R"mtlx(<?xml version="1.0"?>
<materialx version="1.39">
  <uniform_edf name="e" type="EDF">
    <input name="color" type="color3" value="1, 1, 1" />
  </uniform_edf>
  <multiply name="z" type="EDF">
    <input name="in1" type="EDF" nodename="e" />
    <input name="in2" type="float" value="0" />
  </multiply>
  <surface name="s" type="surfaceshader">
    <input name="edf" type="EDF" nodename="z" />
  </surface>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="s" />
  </surfacematerial>
</materialx>)mtlx");
    EXPECT_EQ(zeroScaledEdf.constantRadiance, flux::Spectrum{});
    EXPECT_EQ(zeroScaledEdf.spec.source.find("makeUniformEDF"), std::string::npos);
    EXPECT_EQ(zeroScaledEdf.spec.source.find("makeMultiplyEDF"), std::string::npos);
    expectOneConcreteType(zeroScaledEdf, edfEntrySource);

    auto const darkCoated = generate(surfaceDocument(
        "open_pbr_surface",
        R"(<input name="coat_weight" type="float" value="0.5" />
           <input name="emission_luminance" type="float" value="0" />)"
    ));
    EXPECT_EQ(darkCoated.constantRadiance, flux::Spectrum{});
    EXPECT_NE(darkCoated.spec.source.find("return EmptyEDF();"), std::string::npos);
    EXPECT_EQ(darkCoated.spec.source.find("makeGeneralizedSchlickEDF"), std::string::npos);
    expectOneConcreteType(darkCoated, edfEntrySource);
}

TEST(MtlxGeneratorTests, ZeroMultipliedTopBsdfIsNotReplacedByEmptyBsdfInLayer) {
    constexpr auto document = R"mtlx(<?xml version="1.0"?>
<materialx version="1.39">
  <oren_nayar_diffuse_bsdf name="top" type="BSDF">
    <input name="color" type="color3" value="1, 1, 1" />
  </oren_nayar_diffuse_bsdf>
  <multiply name="scaled" type="BSDF">
    <input name="in1" type="BSDF" nodename="top" />
    <input name="in2" type="float" value="0" />
  </multiply>
  <oren_nayar_diffuse_bsdf name="base" type="BSDF">
    <input name="color" type="color3" value="0.8, 0.2, 0.2" />
  </oren_nayar_diffuse_bsdf>
  <layer name="l" type="BSDF">
    <input name="top" type="BSDF" nodename="scaled" />
    <input name="base" type="BSDF" nodename="base" />
  </layer>
  <surface name="s" type="surfaceshader">
    <input name="bsdf" type="BSDF" nodename="l" />
  </surface>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="s" />
  </surfacematerial>
</materialx>)mtlx";

    auto const instance = generate(document);
    auto const makeBsdfPos = instance.spec.source.find("public IBSDF makeBSDF");
    ASSERT_NE(makeBsdfPos, std::string::npos);
    auto const body = instance.spec.source.substr(makeBsdfPos);

    EXPECT_NE(body.find("makeMultiplyBSDF"), std::string::npos);
    EXPECT_NE(body.find("makeLayerBSDF"), std::string::npos);
    expectOneConcreteType(instance);
}

TEST(MtlxGeneratorTests, ZeroWeightBsdfElisionKeepsNaNWeight) {
    auto const doc = MaterialX::createDocument();
    auto const libraries = MaterialX::createDocument();
    auto const searchPath = MaterialX::FileSearchPath{FLUX_MATERIALX_DIR};
    MaterialX::loadLibraries({"libraries"}, searchPath, libraries);
    doc->setDataLibrary(libraries);

    auto const bsdfNode = doc->addNode("dielectric_bsdf", "d", "BSDF");
    auto const surfaceNode = doc->addNode("surface", "s", "surfaceshader");
    surfaceNode->setConnectedNode("bsdf", bsdfNode);

    auto const generator = MaterialX::SlangShaderGenerator::create();
    auto context = MaterialX::GenContext{generator};
    context.registerSourceCodeSearchPath(searchPath);
    auto const graph = MaterialX::ShaderGraph::create(nullptr, "s", surfaceNode, context);
    ASSERT_TRUE(graph);
    auto *dielectric = graph->getNode(bsdfNode->getNamePath());
    ASSERT_NE(dielectric, nullptr);
    dielectric->getInput("weight")->setValue(
        MaterialX::Value::createValue(std::numeric_limits<float>::quiet_NaN())
    );

    flux::ZeroWeightBsdfElisionRefactor refactor;
    EXPECT_EQ(refactor.execute(*graph, context), 0U);
    EXPECT_FALSE(dielectric->getOutput()->getConnections().empty());
}
