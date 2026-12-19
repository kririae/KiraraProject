#include "flux/Hydra/MaterialXXml.h"

#include <MaterialXCore/Definition.h>
#include <MaterialXCore/Document.h>
#include <MaterialXFormat/XmlIo.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/base/tf/staticTokens.h>
#include <pxr/base/vt/value.h>
#include <pxr/imaging/hd/material.h>
#include <pxr/imaging/hd/materialNetwork2Interface.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hdMtlx/hdMtlx.h>
#include <pxr/usd/sdf/assetPath.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "flux/Hydra/ResolvedPath.h"
#include "flux/Scene/ImageAsset.h"

PXR_NAMESPACE_USING_DIRECTIVE

namespace mx = MaterialX;

namespace {
// clang-format off
TF_DEFINE_PRIVATE_TOKENS(
    Tokens,
    (UsdPreviewSurface)
    (UsdUVTexture)
    (UsdTransform2d)
    (UsdPrimvarReader_float2)
    (ND_UsdPreviewSurface_surfaceshader)
    (ND_UsdUVTexture)
    (ND_UsdTransform2d)
    (ND_UsdPrimvarReader_vector2)
    (file)
    (in)
    (opacityMode)
    (out)
    (result)
    (sourceColorSpace)
    (useSpecularWorkflow)
    (varname)
    (wrapS)
    (wrapT)
);
// clang-format on

enum class UsdNodeKind : std::uint8_t {
    PreviewSurface,
    UVTexture,
    Transform2d,
    PrimvarReader,
};

struct UsdNodeMapping {
    UsdNodeKind kind;
    TfToken mtlxNodeTypeId;
};

using TranslatedNodeMap = std::unordered_map<SdfPath, UsdNodeKind, SdfPath::Hash>;

[[nodiscard]] std::optional<UsdNodeMapping> findUsdNodeMapping(TfToken const &nodeTypeId) {
    if (nodeTypeId == Tokens->UsdPreviewSurface)
        return UsdNodeMapping{
            UsdNodeKind::PreviewSurface, Tokens->ND_UsdPreviewSurface_surfaceshader
        };
    if (nodeTypeId == Tokens->UsdUVTexture)
        return UsdNodeMapping{UsdNodeKind::UVTexture, Tokens->ND_UsdUVTexture};
    if (nodeTypeId == Tokens->UsdTransform2d)
        return UsdNodeMapping{UsdNodeKind::Transform2d, Tokens->ND_UsdTransform2d};
    if (nodeTypeId == Tokens->UsdPrimvarReader_float2)
        return UsdNodeMapping{UsdNodeKind::PrimvarReader, Tokens->ND_UsdPrimvarReader_vector2};
    return std::nullopt;
}

[[nodiscard]] std::optional<std::string> findString(VtValue const &value) {
    if (value.IsHolding<TfToken>())
        return value.UncheckedGet<TfToken>().GetString();
    if (value.IsHolding<std::string>())
        return value.UncheckedGet<std::string>();
    return std::nullopt;
}

[[nodiscard]] int translateOpacityMode(std::string const &value, SdfPath const &materialPath) {
    if (value == "transparent")
        return 0;
    if (value == "presence")
        return 1;
    TF_WARN(
        "%s: unknown UsdPreviewSurface opacityMode '%s', using transparent", materialPath.GetText(),
        value.c_str()
    );
    return 0;
}

[[nodiscard]] std::string
translateWrapMode(std::string const &value, TfToken const &inputName, SdfPath const &materialPath) {
    if (value == "repeat")
        return "periodic";
    if (value == "black" || value == "clamp" || value == "mirror")
        return value;
    TF_WARN(
        "%s: unsupported UsdUVTexture %s '%s', using periodic", materialPath.GetText(),
        inputName.GetText(), value.c_str()
    );
    return "periodic";
}

[[nodiscard]] std::optional<TfToken> findUsdColorSpace(std::string_view value) {
    if (value == "raw")
        return TfToken{std::string{flux::linearRec709}};
    if (value == "sRGB")
        return TfToken{std::string{flux::srgbTexture}};
    if (value == "auto")
        return TfToken{std::string{flux::autoColorSpace}};
    return std::nullopt;
}

[[nodiscard]] TfToken
translateSourceColorSpace(VtValue const &parameterValue, SdfPath const &materialPath) {
    auto const fallback = TfToken{std::string{flux::autoColorSpace}};
    auto const value = findString(parameterValue);
    if (!value)
        return fallback;
    if (auto const mapped = findUsdColorSpace(*value))
        return *mapped;
    TF_WARN(
        "%s: unknown UsdUVTexture sourceColorSpace '%s', using auto", materialPath.GetText(),
        value->c_str()
    );
    return fallback;
}

void translatePreviewSurfaceParameters(HdMaterialNode2 &node, SdfPath const &materialPath) {
    if (auto const it = node.parameters.find(Tokens->opacityMode); it != node.parameters.end()) {
        if (auto const mode = findString(it->second))
            it->second = VtValue{translateOpacityMode(*mode, materialPath)};
    }

    if (auto const it = node.parameters.find(Tokens->useSpecularWorkflow);
        it != node.parameters.end() && it->second.IsHolding<bool>())
        it->second = VtValue{static_cast<int>(it->second.UncheckedGet<bool>())};
}

void translateUVTextureParameters(
    HdMaterialNode2 &node, SdfPath const &nodePath, SdfPath const &materialPath,
    HdMaterialNetwork2 &network
) {
    for (auto const &wrapKey : {Tokens->wrapS, Tokens->wrapT}) {
        auto const it = node.parameters.find(wrapKey);
        if (it == node.parameters.end())
            continue;
        if (auto const value = findString(it->second))
            it->second = VtValue{translateWrapMode(*value, wrapKey, materialPath)};
    }

    auto sourceColorSpace = TfToken{std::string{flux::autoColorSpace}};
    if (auto const it = node.parameters.find(Tokens->sourceColorSpace);
        it != node.parameters.end()) {
        sourceColorSpace = translateSourceColorSpace(it->second, materialPath);
        node.parameters.erase(it);
    }

    if (!node.parameters.contains(Tokens->file))
        return;

    // Hydra 2.0 UsdImagingDataSourceMaterial folds inputs:sourceColorSpace into colorSpace:file as
    // literal USD tokens ("raw", "sRGB", "auto"). Normalize those tokens, preserve explicit OCIO
    // color spaces, and stamp sourceColorSpace when colorSpace:file is empty.
    HdMaterialNetwork2Interface networkInterface{materialPath, &network};
    auto const nodeName = nodePath.GetAsToken();
    auto parameterData = networkInterface.GetNodeParameterData(nodeName, Tokens->file);
    auto const resolvedColorSpace = parameterData.colorSpace.IsEmpty()
                                        ? sourceColorSpace
                                        : findUsdColorSpace(parameterData.colorSpace.GetString())
                                              .value_or(parameterData.colorSpace);
    if (resolvedColorSpace == parameterData.colorSpace)
        return;
    parameterData.colorSpace = resolvedColorSpace;
    networkInterface.SetNodeParameterData(nodeName, Tokens->file, parameterData);
}

void translatePrimvarReaderParameters(HdMaterialNode2 &node) {
    auto const it = node.parameters.find(Tokens->varname);
    if (it != node.parameters.end() && it->second.IsHolding<TfToken>())
        it->second = VtValue{it->second.UncheckedGet<TfToken>().GetString()};
}

/// \brief Removes Hydra \c typeName:* parameter metadata so MaterialX nodedef types apply.
void stripTypeNameMetadata(HdMaterialNode2 &node) {
    std::erase_if(node.parameters, [](auto const &entry) {
        return SdfPath::StripPrefixNamespace(entry.first.GetString(), "typeName").second;
    });
}

[[nodiscard]] TranslatedNodeMap
translateUsdNodes(HdMaterialNetwork2 &network, SdfPath const &materialPath) {
    TranslatedNodeMap translatedKinds;

    for (auto &[path, node] : network.nodes) {
        auto const mapping = findUsdNodeMapping(node.nodeTypeId);
        if (!mapping)
            continue;

        node.nodeTypeId = mapping->mtlxNodeTypeId;
        translatedKinds.emplace(path, mapping->kind);
        stripTypeNameMetadata(node);
        switch (mapping->kind) {
        case UsdNodeKind::PreviewSurface:
            translatePreviewSurfaceParameters(node, materialPath);
            break;
        case UsdNodeKind::UVTexture:
            translateUVTextureParameters(node, path, materialPath, network);
            break;
        case UsdNodeKind::PrimvarReader: translatePrimvarReaderParameters(node); break;
        case UsdNodeKind::Transform2d: break;
        }
    }
    return translatedKinds;
}

[[nodiscard]] TfToken remapUpstreamOutput(UsdNodeKind kind, TfToken const &outputName) {
    if ((kind == UsdNodeKind::PrimvarReader || kind == UsdNodeKind::Transform2d) &&
        outputName == Tokens->result)
        return Tokens->out;
    if (kind == UsdNodeKind::PreviewSurface && outputName == HdMaterialTerminalTokens->surface)
        return Tokens->out;
    return outputName;
}

/// \brief Returns the standard-library nodedef for \p nodeTypeId without mutating \p stdLibraries.
[[nodiscard]] mx::ConstNodeDefPtr
findStdNodeDef(mx::DocumentPtr const &stdLibraries, TfToken const &nodeTypeId) {
    return stdLibraries->getNodeDef(HdMtlxGetNodeDefName(nodeTypeId.GetString()));
}

[[nodiscard]] mx::ConstOutputPtr
findNodeOutput(mx::ConstNodeDefPtr const &nodeDef, TfToken const &outputName) {
    if (!outputName.IsEmpty())
        return nodeDef->getActiveOutput(outputName.GetString());
    auto const outputs = nodeDef->getActiveOutputs();
    return outputs.size() == 1 ? outputs.front() : nullptr;
}

[[nodiscard]] TfToken findTypeAdapter(
    mx::ConstNodeDefPtr const &sourceDef, TfToken const &upstreamOutputName,
    mx::ConstNodeDefPtr const &targetDef, TfToken const &inputName,
    mx::DocumentPtr const &stdLibraries
) {
    auto const sourceOutput = findNodeOutput(sourceDef, upstreamOutputName);
    auto const targetInput = targetDef->getActiveInput(inputName.GetString());
    if (!sourceOutput || !targetInput)
        return {};

    auto const &sourceType = sourceOutput->getType();
    auto const &targetType = targetInput->getType();
    if (sourceType == targetType)
        return {};

    auto const convertId = TfToken{"ND_convert_" + sourceType + "_" + targetType};
    if (findStdNodeDef(stdLibraries, convertId))
        return convertId;

    if (targetType != "float")
        return {};

    auto const extractId = TfToken{"ND_extract_" + sourceType};
    auto const extractDef = findStdNodeDef(stdLibraries, extractId);
    if (!extractDef)
        return {};
    auto const extractOut = extractDef->getActiveOutput(Tokens->out.GetString());
    return extractOut && extractOut->getType() == "float" ? extractId : TfToken{};
}

/// \brief Rewrites upstream outputs and inserts convert or extract nodes for mismatched types on
/// connections touching translated USD nodes.
void adaptUsdConnections(
    HdMaterialNetwork2 &network, TranslatedNodeMap const &translatedKinds,
    SdfPath const &materialPath, mx::DocumentPtr const &stdLibraries
) {
    // Invariant: usedNames holds HdMtlxCreateNameFromPath for every existing and pending node.
    auto const basePath = materialPath.IsPrimPath() ? materialPath : SdfPath::AbsoluteRootPath();
    std::unordered_set<std::string> usedNames;
    usedNames.reserve(network.nodes.size());
    for (auto const &[path, _] : network.nodes)
        usedNames.insert(HdMtlxCreateNameFromPath(path));

    std::vector<std::pair<SdfPath, HdMaterialNode2>> pending;
    std::size_t nextIndex{0};
    auto const addAdapter = [&](TfToken const &adapterType, HdMaterialConnection2 const &source) {
        for (;;) {
            auto candidate =
                basePath.AppendChild(TfToken{"flux_adapter_" + std::to_string(nextIndex++)});
            auto mxName = HdMtlxCreateNameFromPath(candidate);
            if (!usedNames.insert(std::move(mxName)).second)
                continue;
            HdMaterialNode2 adapter;
            adapter.nodeTypeId = adapterType;
            adapter.inputConnections[Tokens->in] = {source};
            pending.emplace_back(candidate, std::move(adapter));
            return candidate;
        }
    };

    auto const adaptConnection = [&](HdMaterialConnection2 &connection,
                                     HdMaterialNode2 const &targetNode, bool targetTranslated,
                                     TfToken const &inputName) {
        auto const sourceKindIt = translatedKinds.find(connection.upstreamNode);
        auto const sourceTranslated = sourceKindIt != translatedKinds.end();
        if (sourceTranslated)
            connection.upstreamOutputName =
                remapUpstreamOutput(sourceKindIt->second, connection.upstreamOutputName);

        if (!targetTranslated && !sourceTranslated)
            return;

        auto const sourceIt = network.nodes.find(connection.upstreamNode);
        if (sourceIt == network.nodes.end())
            return;

        auto const sourceDef = findStdNodeDef(stdLibraries, sourceIt->second.nodeTypeId);
        auto const targetDef = findStdNodeDef(stdLibraries, targetNode.nodeTypeId);
        if (!sourceDef || !targetDef)
            return;

        auto const adapterType = findTypeAdapter(
            sourceDef, connection.upstreamOutputName, targetDef, inputName, stdLibraries
        );
        if (!adapterType.IsEmpty())
            connection = {addAdapter(adapterType, connection), Tokens->out};
    };

    auto const adaptNode = [&](SdfPath const &nodePath, HdMaterialNode2 &node) {
        auto const targetTranslated = translatedKinds.contains(nodePath);
        for (auto &[inputName, connections] : node.inputConnections)
            for (auto &connection : connections)
                adaptConnection(connection, node, targetTranslated, inputName);
    };

    for (auto &[nodePath, node] : network.nodes)
        adaptNode(nodePath, node);

    for (auto &[path, node] : pending)
        network.nodes.emplace(std::move(path), std::move(node));
}

HdMaterialNetwork2 resolveAssetPaths(HdMaterialNetwork2 network, SdfPath const &materialPath) {
    for (auto &[path, node] : network.nodes) {
        for (auto &[name, value] : node.parameters) {
            if (!value.IsHolding<SdfAssetPath>())
                continue;

            value = SdfAssetPath{
                HdFLuxGetResolvedPath(value.UncheckedGet<SdfAssetPath>(), materialPath)
            };
        }
    }
    return network;
}

void translateUsdPreviewNetwork(
    HdMaterialNetwork2 &network, SdfPath const &materialPath, mx::DocumentPtr const &stdLibraries
) {
    auto const translatedKinds = translateUsdNodes(network, materialPath);
    if (translatedKinds.empty())
        return;
    adaptUsdConnections(network, translatedKinds, materialPath, stdLibraries);
}
} // namespace

std::optional<HdFLuxMaterialXXml>
HdFLuxToMaterialXXml(HdMaterialNetwork2 const &network, SdfPath const &materialPath) {
    auto const terminal = network.terminals.find(HdMaterialTerminalTokens->surface);
    if (terminal == network.terminals.end())
        return std::nullopt;

    auto const &terminalPath = terminal->second.upstreamNode;
    if (!network.nodes.contains(terminalPath)) {
        TF_WARN(
            "%s: surface terminal node '%s' is missing from Hydra network", materialPath.GetText(),
            terminalPath.GetText()
        );
        return std::nullopt;
    }

    auto const &stdLibraries = HdMtlxStdLibraries();
    auto resolved = resolveAssetPaths(network, materialPath);
    translateUsdPreviewNetwork(resolved, materialPath, stdLibraries);

    auto const document = HdMtlxCreateMtlxDocumentFromHdNetwork(
        resolved, resolved.nodes.at(terminalPath), terminalPath, materialPath, stdLibraries
    );
    if (!document) {
        TF_WARN(
            "%s: failed to build MaterialX document from Hydra network", materialPath.GetText()
        );
        return std::nullopt;
    }

    auto const surfaceMaterials = document->getMaterialNodes();
    if (surfaceMaterials.empty()) {
        TF_WARN("%s: MaterialX document has no surface material node", materialPath.GetText());
        return std::nullopt;
    }

    mx::XmlWriteOptions options;
    options.writeXIncludeEnable = false;
    options.elementPredicate = [](mx::ConstElementPtr const &element) {
        return !element->hasSourceUri();
    };
    return HdFLuxMaterialXXml{
        mx::writeToXmlString(document, &options), surfaceMaterials.front()->getName()
    };
}
