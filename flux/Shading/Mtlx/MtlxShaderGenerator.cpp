#include "flux/Shading/Mtlx/MtlxShaderGenerator.h"

#include <MaterialXCore/Definition.h>
#include <MaterialXCore/Document.h>
#include <MaterialXCore/Library.h>
#include <MaterialXCore/Material.h>
#include <MaterialXCore/Node.h>
#include <MaterialXCore/Types.h>
#include <MaterialXFormat/Util.h>
#include <MaterialXFormat/XmlIo.h>
#include <MaterialXGenShader/Exception.h>
#include <MaterialXGenShader/GenContext.h>
#include <MaterialXGenShader/GenOptions.h>
#include <MaterialXGenShader/Shader.h>
#include <MaterialXGenShader/ShaderGraph.h>
#include <MaterialXGenShader/ShaderStage.h>
#include <MaterialXGenShader/Syntax.h>
#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iterator>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "flux/Core/Math.h"
#include "flux/Core/ResolvedPath.h"
#include "flux/Shading/Mtlx/FLuxShaderGenerator.h"
#include "flux/Shading/Mtlx/FLuxShaderGraphRefactor.h"
#include "flux/Shading/Mtlx/FLuxSourceCodeNode.h"
#include "flux/Shading/Mtlx/MtlxLibraries.inc"
#include "kira/Anyhow.h"

namespace flux {
namespace {
/// \brief An input of a node, named by its path in the document, such as \c img/file.
///
/// \c node is null if the document has no node at the path.
struct InputPath {
    MaterialX::NodePtr node;
    std::string input;
};

[[nodiscard]] InputPath
splitInputPath(MaterialX::DocumentPtr const &document, std::string const &path) {
    auto const slash = path.rfind('/');
    if (slash == std::string::npos)
        return {};
    auto const element = document->getDescendant(path.substr(0, slash));
    return {element ? element->asA<MaterialX::Node>() : nullptr, path.substr(slash + 1)};
}

[[nodiscard]] bool isImageNodeInput(InputPath const &path) {
    return path.node && path.node->getCategory() == "image";
}

/// \brief The inputs of an image node that the texture spec consumes.
///
/// The source reads none of them.
constexpr auto imageTextureInputs =
    std::to_array<std::string_view>({"uaddressmode", "vaddressmode", "filtertype"});

[[nodiscard]] bool isImageTextureInput(InputPath const &path) {
    return isImageNodeInput(path) &&
           std::ranges::find(imageTextureInputs, path.input) != imageTextureInputs.end();
}

/// \brief The geometric property that \c geompropvalue reads, the texture coordinates.
constexpr auto texCoordProperty = std::string_view{"st"};

[[nodiscard]] bool isGeomPropInput(InputPath const &path) {
    return path.node && path.node->getCategory() == "geompropvalue" && path.input == "geomprop";
}

/// \brief Whether \p path is the \c default input of \c geompropvalue.
[[nodiscard]] bool isGeomPropDefaultInput(InputPath const &path) {
    return path.node && path.node->getCategory() == "geompropvalue" && path.input == "default";
}

/// \brief Checks that \p socket names the geometric property that \c geompropvalue reads.
///
/// \throw MaterialX::ExceptionShaderGenError if \p socket names another property.
void requireTexCoordProperty(MaterialX::ShaderGraphInputSocket const &socket) {
    auto const name = socket.getValue() ? socket.getValue()->getValueString() : std::string{};
    if (name != texCoordProperty)
        throw MaterialX::ExceptionShaderGenError{fmt::format(
            "'{}' names the geometric property '{}', and only '{}' is supported", socket.getPath(),
            name, texCoordProperty
        )};
}

/// \brief Checks that no \c geompropvalue node takes its \c geomprop from another node.
///
/// \throw MaterialX::ExceptionShaderGenError if one does.
void requireLiteralGeomProp(MaterialX::ShaderGraph const &graph) {
    for (auto const *node : graph.getNodes()) {
        auto const *input = node->getInput("geomprop");
        if (input && input->getConnection() && input->getConnection()->getNode() != &graph)
            throw MaterialX::ExceptionShaderGenError{fmt::format(
                "'{}/{}' is connected, and only a value that names the geometric property '{}' is "
                "supported",
                node->getName(), input->getName(), texCoordProperty
            )};
    }
}

/// \brief Whether the emission reads \p input.
[[nodiscard]] bool isRead(MaterialX::ShaderInput const &input) {
    auto const *impl =
        dynamic_cast<FLuxSourceCodeNode const *>(&input.getNode()->getImplementation());
    return !impl || impl->readsInput(input.getName());
}

/// \brief Whether the emission reads an input that \p socket publishes.
[[nodiscard]] bool isRead(MaterialX::ShaderGraphInputSocket const &socket) {
    return std::ranges::any_of(socket.getConnections(), [](MaterialX::ShaderInput const *input) {
        return isRead(*input);
    });
}

/// \brief Whether \p type is the type of an EDF or a VDF.
[[nodiscard]] bool isEDFOrVDF(MaterialX::TypeDesc const &type) {
    return type == MaterialX::Type::EDF || type == MaterialX::Type::VDF;
}

/// \brief Whether \p socket publishes only inputs of nodes that output an EDF or a VDF.
[[nodiscard]] bool feedsEDFOrVDF(MaterialX::ShaderGraphInputSocket const &socket) {
    return std::ranges::all_of(socket.getConnections(), [](MaterialX::ShaderInput const *input) {
        return isEDFOrVDF(input->getNode()->getOutput()->getType());
    });
}

/// \brief Appends a diagnostic for each network of VDFs that ends in an unread input.
void reportUnreadVDF(
    MaterialX::ShaderGraph const &graph, std::string const &materialName,
    std::vector<std::string> &diagnostics
) {
    for (auto const *node : graph.getNodes()) {
        if (node->getOutput()->getType() == MaterialX::Type::VDF)
            continue;
        for (auto const *input : node->getInputs())
            if (input->getType() == MaterialX::Type::VDF && input->getConnection() &&
                !isRead(*input))
                diagnostics.push_back(
                    fmt::format(
                        "MaterialX material '{}': '{}/{}' is not read", materialName,
                        node->getName(), input->getName()
                    )
                );
    }
}

[[nodiscard]] std::optional<std::size_t> wordCount(MaterialX::TypeDesc const &type) {
    if (type.getBaseType() != MaterialX::TypeDesc::BASETYPE_FLOAT)
        return std::nullopt;
    switch (type.getSize()) {
    case 1:
    case 2:
    case 3:
    case 4: return type.getSize();
    default: return std::nullopt;
    }
}

/// \brief The line that declares the variable of \p socket as the value that the words hold at
/// \p offset.
[[nodiscard]] std::string makeWordDeclaration(
    MaterialX::ShaderGenerator const &shadergen, MaterialX::ShaderGraphInputSocket const &socket,
    std::size_t count, std::size_t offset
) {
    auto const slangType = shadergen.getSyntax().getTypeName(socket.getType());
    auto value = fmt::format("asfloat(words[{}])", offset);
    if (count > 1) {
        auto const indices = std::views::iota(offset, offset + count);
        auto const components = indices | std::views::transform([](std::size_t index) {
            return fmt::format("asfloat(words[{}])", index);
        });
        value = fmt::format("{}({})", slangType, fmt::join(components, ", "));
    }
    return fmt::format("{} {} = {};", slangType, socket.getVariable(), value);
}

/// \brief The line that declares the variable of \p socket as the constant that \p socket holds.
[[nodiscard]] std::string makeConstantDeclaration(
    MaterialX::ShaderGenerator const &shadergen, MaterialX::ShaderGraphInputSocket const &socket
) {
    auto const &syntax = shadergen.getSyntax();
    auto const type = socket.getType();
    auto const literal = socket.getValue() ? syntax.getValue(type, *socket.getValue())
                                           : syntax.getDefaultValue(type);
    auto line = fmt::format("{} {}", syntax.getTypeName(type), socket.getVariable());
    if (!literal.empty()) {
        bool const isScalar{type.getSize() == 1 && !type.isClosure()};
        auto const prefix = isScalar ? "static const " : "const ";
        line = prefix + line + " = " + literal;
    }
    return line + ";";
}

template <class T>
bool appendComponents(MaterialX::Value const &value, std::vector<float> &components) {
    if (!value.isA<T>())
        return false;
    auto const &typed = value.asA<T>();
    if constexpr (std::is_same_v<T, float>)
        components.push_back(typed);
    else
        components.insert(components.end(), typed.data(), typed.data() + T::numElements());
    return true;
}

/// \brief The components of \p value, or none if its type has no float components.
[[nodiscard]] std::vector<float> getComponents(MaterialX::Value const &value) {
    auto components = std::vector<float>{};
    appendComponents<float>(value, components) ||
        appendComponents<MaterialX::Vector2>(value, components) ||
        appendComponents<MaterialX::Vector3>(value, components) ||
        appendComponents<MaterialX::Color3>(value, components) ||
        appendComponents<MaterialX::Vector4>(value, components) ||
        appendComponents<MaterialX::Color4>(value, components);
    return components;
}

/// \brief Appends the words of \p value, or \p count zeros if the socket holds no value.
void appendWords(
    MaterialX::ValuePtr const &value, std::size_t count, std::vector<std::uint32_t> &words
) {
    if (!value) {
        words.insert(words.end(), count, 0U);
        return;
    }
    auto const components = getComponents(*value);
    if (components.empty())
        throw MaterialX::ExceptionShaderGenError{
            fmt::format("no word holds the value '{}'", value->getValueString())
        };
    std::ranges::transform(components, std::back_inserter(words), [](float component) {
        return std::bit_cast<std::uint32_t>(component);
    });
}

/// \brief The image node that reads the filename that \p socket publishes.
///
/// \throw MaterialX::ExceptionShaderGenError if \p socket feeds anything but the \c file input of
/// one image node.
[[nodiscard]] MaterialX::NodePtr getImageNode(
    MaterialX::DocumentPtr const &document, MaterialX::ShaderGraphInputSocket const &socket
) {
    auto const &connections = socket.getConnections();
    if (connections.size() == 1 && connections[0]->getName() == "file") {
        auto const element = document->getDescendant(connections[0]->getNode()->getUniqueId());
        auto node = element ? element->asA<MaterialX::Node>() : nullptr;
        if (node && node->getCategory() == "image")
            return node;
    }
    throw MaterialX::ExceptionShaderGenError{fmt::format(
        "the filename '{}' feeds more than the file of one image node", socket.getPath()
    )};
}

/// \brief The string that \p node holds for the input \p name, or an empty string if the input
/// has no value.
[[nodiscard]] std::string getInputString(MaterialX::Node const &node, std::string const &name) {
    auto const value = node.getInputValue(name);
    return value ? value->getValueString() : std::string{};
}

/// \brief Appends the address mode \c black to the enums of the image nodes of \p library.
void appendBlackAddressMode(MaterialX::Document &library) {
    for (auto const &nodeDef : library.getMatchingNodeDefs("image"))
        for (auto const *name : {"uaddressmode", "vaddressmode"})
            if (auto const input = nodeDef->getInput(name))
                input->setAttribute(
                    MaterialX::ValueElement::ENUM_ATTRIBUTE,
                    input->getAttribute(MaterialX::ValueElement::ENUM_ATTRIBUTE) + ",black"
                );
}

/// \brief The attribute that marks each input whose value the document authors.
constexpr auto authoredAttribute = "fluxauthored";

/// \brief Marks each input of \p document that holds a value.
void markAuthoredInputs(MaterialX::Document &document) {
    for (auto const &element : document.traverseTree()) {
        auto const input = element->asA<MaterialX::Input>();
        if (input && input->hasValueString())
            input->setAttribute(authoredAttribute, "true");
    }
}

/// \brief Whether the document authors the value of the input at \p path.
[[nodiscard]] bool isAuthored(MaterialX::DocumentPtr const &document, std::string const &path) {
    auto const element = document->getDescendant(path);
    return element && element->hasAttribute(authoredAttribute);
}

/// \brief The texture that the image node \p node samples from the file \p file.
[[nodiscard]] ImageTextureSpec makeImageTextureSpec(
    MaterialX::Node const &node, std::string const &file, std::string const &materialName,
    std::vector<std::string> &diagnostics
) {
    auto const warn = [&](std::string const &message) {
        diagnostics.push_back(
            fmt::format(
                "MaterialX material '{}': '{}' {}", materialName, node.getNamePath(), message
            )
        );
    };

    auto spec = ImageTextureSpec{};
    spec.image.resolvedPath = ResolvedPath{file};

    // MaterialX transforms only a color output, so the other outputs are linear.
    auto const isColor = node.getType() == "color3" || node.getType() == "color4";
    auto const fileInput = node.getInput("file");
    auto const colorSpace =
        fileInput ? fileInput->getActiveColorSpace() : node.getActiveColorSpace();
    spec.image.colorSpace = isColor ? colorSpace : std::string{linearRec709};

    auto const addressMode = [&](std::string const &input) {
        auto const mode = getInputString(node, input);
        if (mode == "clamp")
            return ImageTextureAddressMode::Clamp;
        if (mode == "mirror")
            return ImageTextureAddressMode::Mirror;
        if (mode == "black")
            return ImageTextureAddressMode::Border;
        if (mode == "constant") {
            warn(fmt::format("has {} 'constant', which becomes border", input));
            return ImageTextureAddressMode::Border;
        }
        if (mode != "periodic")
            warn(fmt::format("has {} '{}', which becomes periodic", input, mode));
        return ImageTextureAddressMode::Wrap;
    };
    spec.addressModes = {addressMode("uaddressmode"), addressMode("vaddressmode")};

    auto const filter = getInputString(node, "filtertype");
    if (filter == "closest")
        spec.filterMode = ImageTextureFilterMode::Point;
    else if (filter != "linear")
        warn(fmt::format("has filtertype '{}', which becomes linear", filter));

    return spec;
}

/// \brief The nodes of the document of the category \p category that \p graph generates.
[[nodiscard]] std::vector<MaterialX::NodePtr> findNodes(
    MaterialX::DocumentPtr const &document, MaterialX::ShaderGraph const &graph,
    std::string_view category
) {
    auto found = std::vector<MaterialX::NodePtr>{};
    for (auto const *shaderNode : graph.getNodes())
        for (auto const *input : shaderNode->getInputs()) {
            auto const node = splitInputPath(document, input->getPath()).node;
            if (node && node->getCategory() == category) {
                found.push_back(node);
                break;
            }
        }
    return found;
}

/// \brief Appends a diagnostic for each \c dielectric_bsdf whose retroreflection is dropped.
void reportDroppedRetroreflection(
    MaterialX::DocumentPtr const &document, MaterialX::ShaderGraph const &graph,
    std::string const &materialName, std::vector<std::string> &diagnostics
) {
    for (auto const &node : findNodes(document, graph, "dielectric_bsdf")) {
        auto const mode = getInputString(*node, "scatter_mode");
        if (getInputString(*node, "retroreflective") == "true" && mode != "R")
            diagnostics.push_back(
                fmt::format(
                    "MaterialX material '{}': '{}' has scatter_mode '{}', which drops its "
                    "retroreflective",
                    materialName, node->getNamePath(), mode
                )
            );
    }
}

/// \brief Appends a diagnostic for each \c generalized_schlick_bsdf that has no transmission.
void reportMissingTransmission(
    MaterialX::DocumentPtr const &document, MaterialX::ShaderGraph const &graph,
    std::string const &materialName, std::vector<std::string> &diagnostics
) {
    for (auto const &node : findNodes(document, graph, "generalized_schlick_bsdf")) {
        auto const mode = getInputString(*node, "scatter_mode");
        if (mode == "T" || mode == "RT")
            diagnostics.push_back(
                fmt::format(
                    "MaterialX material '{}': '{}' has scatter_mode '{}', which has no "
                    "transmission",
                    materialName, node->getNamePath(), mode
                )
            );
    }
}

/// \brief The categories of the EDFs that the generator turns into an empty EDF.
constexpr auto unsupportedEDFs = std::to_array<std::string_view>({"conical_edf", "measured_edf"});

/// \brief Appends a diagnostic for each unsupported EDF, which emits nothing.
void reportUnsupportedEDFs(
    MaterialX::DocumentPtr const &document, MaterialX::ShaderGraph const &graph,
    std::string const &materialName, std::vector<std::string> &diagnostics
) {
    for (auto const category : unsupportedEDFs)
        for (auto const &node : findNodes(document, graph, category))
            diagnostics.push_back(
                fmt::format(
                    "MaterialX material '{}': '{}' is a {}, which emits nothing", materialName,
                    node->getNamePath(), category
                )
            );
}

[[nodiscard]] bool
isLiteral(MaterialX::ShaderGraph const &graph, MaterialX::ShaderInput const &input) {
    auto const *source = input.getConnection();
    return !source || source->getNode() == &graph;
}

[[nodiscard]] bool
isSurfaceNode(MaterialX::ShaderGraph const &graph, MaterialX::ShaderNode const &node) {
    return getDocumentNodeCategory(graph, node) == "surface";
}

[[nodiscard]] bool
mixesTwoSurfaces(MaterialX::ShaderGraph const &graph, MaterialX::ShaderNode const &node) {
    return node.getOutput()->getType() == MaterialX::Type::SURFACESHADER &&
           getDocumentNodeCategory(graph, node) == "mix" &&
           !isLiteral(graph, *node.getInput("fg")) && !isLiteral(graph, *node.getInput("bg"));
}

[[nodiscard]] bool isTwoSidedEmission(MaterialX::ShaderGraph const &graph) {
    for (auto const *node : graph.getNodes())
        if (mixesTwoSurfaces(graph, *node))
            return true;

    auto surfaces = graph.getNodes() | std::views::filter([&](MaterialX::ShaderNode const *node) {
        return isSurfaceNode(graph, *node);
    });
    if (std::ranges::distance(surfaces) != 1)
        return true;

    auto const &thinWalled = *(*surfaces.begin())->getInput("thin_walled");
    if (!isLiteral(graph, thinWalled))
        return true;
    auto const *source = thinWalled.getConnection();
    auto const value = source ? source->getValue() : thinWalled.getValue();
    return !value || !value->isA<bool>() || value->asA<bool>();
}

/// \brief The node that computes the input \p name of \p node, or null if no node does.
[[nodiscard]] MaterialX::ShaderNode const *
getSourceNode(MaterialX::ShaderNode const &node, char const *name) {
    auto const *source = node.getInput(name)->getConnection();
    return source && !source->getNode()->isAGraph() ? source->getNode() : nullptr;
}

/// \brief The value of the input \p name of \p node, or \c std::nullopt if a node computes it.
///
/// A float fills each channel.
[[nodiscard]] std::optional<Spectrum>
getLiteral(MaterialX::ShaderNode const &node, char const *name) {
    if (getSourceNode(node, name))
        return std::nullopt;

    auto const &input = *node.getInput(name);
    auto const *socket = input.getConnection();
    auto const value = socket ? socket->getValue() : input.getValue();
    if (value && value->isA<float>()) {
        auto const scalar = value->asA<float>();
        return Spectrum{scalar, scalar, scalar};
    }
    if (value && value->isA<MaterialX::Color3>()) {
        auto const &color = value->asA<MaterialX::Color3>();
        return Spectrum{color[0], color[1], color[2]};
    }
    return std::nullopt;
}

/// \brief The radiance that \p surface emits at every point in every direction, or \c std::nullopt
/// if none is found.
///
/// Without a result, the surface may emit. A node that this function does not know gives none.
/// A null \p surface emits nothing.
[[nodiscard]] std::optional<Spectrum>
findConstantRadiance(MaterialX::ShaderGraph const &graph, MaterialX::ShaderNode const *surface) {
    if (!surface)
        return Spectrum{};

    auto const surfaceCategory = getDocumentNodeCategory(graph, *surface);
    if (surfaceCategory == "mix") {
        auto const isBlack = [&](char const *name) {
            return findConstantRadiance(graph, getSourceNode(*surface, name)) == Spectrum{};
        };
        return isBlack("fg") && isBlack("bg") ? std::optional<Spectrum>{Spectrum{}} : std::nullopt;
    }
    if (surfaceCategory != "surface")
        return std::nullopt;

    auto const *edf = getSourceNode(*surface, "edf");
    if (!edf)
        return Spectrum{};

    auto const category = getDocumentNodeCategory(graph, *edf);
    if (std::ranges::find(unsupportedEDFs, category) != unsupportedEDFs.end())
        return Spectrum{};
    if (category != "uniform_edf")
        return std::nullopt;

    auto const *color = getSourceNode(*edf, "color");
    if (!color)
        return getLiteral(*edf, "color");

    // TODO: Fold literal products in a pass of FixedPointRefactor, and read only a literal here.
    if (getDocumentNodeCategory(graph, *color) != "multiply")
        return std::nullopt;

    auto const in1 = getLiteral(*color, "in1");
    auto const in2 = getLiteral(*color, "in2");
    return in1 && in2 ? std::optional<Spectrum>{*in1 * *in2} : std::nullopt;
}

[[nodiscard]] bool
isKnownOpaque(MaterialX::ShaderGraph const &graph, MaterialX::ShaderNode const &surface) {
    auto const getConstant = [&](MaterialX::ShaderNode const &node, char const *name) {
        auto const *source = getSourceNode(node, name);
        if (source && getDocumentNodeCategory(graph, *source) == "constant")
            return getLiteral(*source, "value");
        return getLiteral(node, name);
    };

    auto const *source = getSourceNode(surface, "opacity");
    if (source && getDocumentNodeCategory(graph, *source) == "extract") {
        auto const *luminance = getSourceNode(*source, "in");
        if (luminance && getDocumentNodeCategory(graph, *luminance) == "luminance") {
            auto const color = getConstant(*luminance, "in");
            auto const weights = getConstant(*luminance, "lumacoeffs");
            return color && weights && color->dot(*weights) == 1.0F;
        }
    }
    return getConstant(surface, "opacity") == Spectrum{1.0F, 1.0F, 1.0F};
}

void reportDroppedOpacity(
    MaterialX::ShaderGraph const &graph, std::string const &materialName,
    std::vector<std::string> &diagnostics
) {
    for (auto const *node : graph.getNodes()) {
        if (!isSurfaceNode(graph, *node) || isKnownOpaque(graph, *node))
            continue;
        diagnostics.push_back(
            fmt::format(
                "MaterialX material '{}': '{}/opacity' is not read, so the material renders opaque",
                materialName, node->getName()
            )
        );
        return;
    }
}

void reportConnectedThinWalled(
    MaterialX::ShaderGraph const &graph, std::string const &materialName,
    std::vector<std::string> &diagnostics
) {
    for (auto const *node : graph.getNodes())
        if (isSurfaceNode(graph, *node) && !isLiteral(graph, *node->getInput("thin_walled")))
            diagnostics.push_back(
                fmt::format(
                    "MaterialX material '{}': '{}/thin_walled' is connected, which makes the "
                    "emission two-sided",
                    materialName, node->getName()
                )
            );
}

/// \brief Appends a diagnostic for each \c mix of two surfaces.
void reportMixedSurfaces(
    MaterialX::ShaderGraph const &graph, std::string const &materialName,
    std::vector<std::string> &diagnostics
) {
    for (auto const *node : graph.getNodes())
        if (mixesTwoSurfaces(graph, *node))
            diagnostics.push_back(
                fmt::format(
                    "MaterialX material '{}': '{}' mixes two surfaces, which makes the emission "
                    "two-sided",
                    materialName, node->getName()
                )
            );
}

void reportDroppedBackSurfaceShader(
    MaterialX::ElementPtr const &material, std::string const &materialName,
    std::vector<std::string> &diagnostics
) {
    auto const node = material->asA<MaterialX::Node>();
    auto const input = node ? node->getInput("backsurfaceshader") : nullptr;
    if (input && input->getConnectedNode())
        diagnostics.push_back(
            fmt::format(
                "MaterialX material '{}': '{}' is not rendered, and makes the emission two-sided",
                materialName, input->getNamePath()
            )
        );
}

/// \brief The inputs of \c UsdPreviewSurface that the generated shader never reads, with the value
/// at which each asks for nothing.
constexpr auto unreadPreviewInputs =
    std::to_array<std::pair<std::string_view, float>>({{"opacity", 1.0F}, {"displacement", 0.0F}});

/// \brief Restores the default for a constant opaque \c UsdPreviewSurface before flattening.
///
/// Reports dropped displacement on each preview surface and dropped opacity once per material.
/// Returns whether it reported opacity.
[[nodiscard]] bool resolvePreviewInputs(
    MaterialX::ElementPtr const &material, std::string const &materialName,
    std::vector<std::string> &diagnostics
) {
    bool opacityReported{false};
    for (auto const &shader : MaterialX::getShaderNodes(material->asA<MaterialX::Node>())) {
        if (shader->getCategory() != "UsdPreviewSurface")
            continue;
        for (auto const &[name, defaultValue] : unreadPreviewInputs) {
            if (opacityReported && name == "opacity")
                continue;
            auto const input = shader->getInput(std::string{name});
            if (!input)
                continue;
            auto const source = input->getConnectedNode();
            auto const authored = source && source->getCategory() == "constant"
                                      ? source->getInputValue("value")
                                      : input->getValue();
            if (authored && authored->isA<float>() && authored->asA<float>() == defaultValue) {
                if (source && name == "opacity")
                    shader->removeInput(input->getName());
                continue;
            }
            if (name == "opacity")
                opacityReported = true;
            diagnostics.push_back(
                fmt::format(
                    "MaterialX material '{}': '{}' is not read", materialName, input->getNamePath()
                )
            );
        }
    }
    return opacityReported;
}

/// \brief Names each variable of \p graph by the index of its node in \c getNodes.
///
/// A port of the node at index k, counting from 0, is \c n<k>_<port>. An input socket takes the
/// variable of the first input that it feeds.
void setPositionalVariableNames(MaterialX::ShaderGraph &graph) {
    for (std::size_t index{0}; auto *node : graph.getNodes()) {
        for (auto *input : node->getInputs())
            input->setVariable(fmt::format("n{}_{}", index, input->getName()));
        for (auto *output : node->getOutputs())
            output->setVariable(fmt::format("n{}_{}", index, output->getName()));
        ++index;
    }
    for (auto *socket : graph.getInputSockets())
        if (!socket->getConnections().empty())
            socket->setVariable(socket->getConnections().front()->getVariable());
}

void emitEntryFunction(
    MaterialX::ShaderGenerator const &shadergen, MaterialX::GenContext &context,
    MaterialX::ShaderGraph const &graph, std::span<std::string const> declarations,
    std::string_view returnType, std::string_view name, std::string_view result,
    MaterialX::ShaderStage &stage
) {
    shadergen.emitLine(
        fmt::format("public {} {}(uint* words, ShadingContext ctx)", returnType, name), stage, false
    );
    stage.beginScope();
    for (auto const &line : declarations)
        shadergen.emitLine(line, stage, false);
    shadergen.emitFunctionCalls(graph, context, stage);
    shadergen.emitLine(
        fmt::format(
            "let material = {};", shadergen.getUpstreamResult(graph.getOutputSocket(), context)
        ),
        stage, false
    );
    shadergen.emitLine(fmt::format("return {};", result), stage, false);
    stage.endScope();
}

class IdentifierResolver final : public MaterialX::StringResolver {
public:
    explicit IdentifierResolver(ResolvedPath anchor) : anchor_{std::move(anchor)} {}

    [[nodiscard]] std::string
    resolve(std::string const &value, std::string const &type) const override {
        if (type != MaterialX::FILENAME_TYPE_STRING)
            return value;
        return createIdentifier(value, anchor_);
    }

private:
    ResolvedPath anchor_;
};

/// \brief The first node of \p graph that a nodegraph defines for \p target, or null.
///
/// A node that \p target implements itself is not one.
[[nodiscard]] MaterialX::NodePtr
findGraphDefinedNode(MaterialX::GraphElement const &graph, std::string const &target) {
    for (auto const &node : graph.getNodes()) {
        auto const implementation = node->getImplementation(target);
        if (implementation && implementation->isA<MaterialX::NodeGraph>())
            return node;
    }
    return nullptr;
}

/// \brief Replaces each node that a nodegraph defines by its network, in \p graph, and keeps the
/// output of each node that a subgraph output reads.
void flattenSubgraphs(MaterialX::GraphElement &graph, std::string const &target) {
    while (auto const node = findGraphDefinedNode(graph, target)) {
        auto const subgraph = node->getImplementation(target)->asA<MaterialX::NodeGraph>();
        auto const subgraphOutputs = subgraph->getOutputs();
        auto kept = std::vector<std::pair<MaterialX::PortElementPtr, std::string>>{};
        for (auto const &port : node->getDownstreamPorts()) {
            // A port with no output reads the first one.
            auto const name = port->getOutputString();
            auto const output = name.empty()
                                    ? (subgraphOutputs.empty() ? nullptr : subgraphOutputs[0])
                                    : subgraph->getOutput(name);
            if (output && output->hasOutputString())
                kept.emplace_back(port, output->getOutputString());
        }

        graph.flattenSubgraphs(target, [&](MaterialX::NodePtr const &candidate) {
            return candidate == node;
        });
        for (auto const &[port, output] : kept)
            port->setOutputString(output);
    }
}

/// \brief Replaces each node that a nodegraph defines by its network, in the document and in each
/// of its nodegraphs. A nodegraph of the data library stays.
void flattenGraphDefinedNodes(MaterialX::Document &document, std::string const &target) {
    flattenSubgraphs(document, target);
    for (auto const &child : document.getChildren())
        if (auto const graph = child->asA<MaterialX::NodeGraph>())
            flattenSubgraphs(*graph, target);
}
} // namespace

struct MtlxShaderGenerator::pImpl final {
    explicit pImpl(std::filesystem::path const &root);

    /// \brief Generates the shader of the material, and appends what it drops to \p diagnostics.
    ///
    /// \throw MaterialX::Exception If the content cannot be generated.
    [[nodiscard]] ShaderInstance makeInstance(
        MaterialX::DocumentPtr const &document, std::string const &materialName,
        ResolvedPath const &anchor, std::vector<std::string> &diagnostics
    ) const;

    MaterialX::FilePath mtlxRoot;
    MaterialX::DocumentPtr libraries;
    std::shared_ptr<FLuxShaderGenerator> generator;
};

static_assert(
    MATERIALX_MAJOR_VERSION == 1 && MATERIALX_MINOR_VERSION == 39 && MATERIALX_BUILD_VERSION == 5,
    "The glue code of the genflux closures calls the functions of MaterialX 1.39.5's libraries"
);

MtlxShaderGenerator::pImpl::pImpl(std::filesystem::path const &root)
    : mtlxRoot{root.string()}, libraries{MaterialX::createDocument()} {
    auto const searchPath = MaterialX::FileSearchPath{mtlxRoot};
    MaterialX::StringSet loaded;
    try {
        loaded = MaterialX::loadLibraries({"libraries"}, searchPath, libraries);
    } catch (MaterialX::Exception &error) {
        throw kira::Anyhow(
            "MtlxShaderGenerator: {} holds no libraries: {}", root.string(), error.what()
        );
    }
    if (loaded.empty())
        throw kira::Anyhow("MtlxShaderGenerator: {} holds no MaterialX libraries", root.string());
    for (auto const source : std::views::values(mtlxLibraries))
        MaterialX::readFromXmlString(libraries, std::string{source}, searchPath);
    appendBlackAddressMode(*libraries);

    generator = std::make_shared<FLuxShaderGenerator>(MaterialX::TypeSystem::create());
}

MtlxShaderGenerator::MtlxShaderGenerator(std::filesystem::path const &mtlxRoot)
    : pImpl_{std::make_unique<pImpl>(mtlxRoot)} {}

MtlxShaderGenerator::~MtlxShaderGenerator() = default;

MtlxShaderGenerator::GenerationResult MtlxShaderGenerator::generate(
    std::string const &document, std::string const &materialName, ResolvedPath const &anchor
) const {
    auto result = GenerationResult{};
    try {
        auto folders = MaterialX::FileSearchPath{};
        if (!anchor.isEmpty())
            folders.append(
                MaterialX::FilePath{u8path(anchor.getPathString()).parent_path().string()}
            );
        auto const parsed = MaterialX::createDocument();
        MaterialX::readFromXmlString(parsed, document, folders);
        auto const element = parsed->getChild(materialName);
        if (!element || element->getCategory() != "surfacematerial")
            return {};

        result.instance = pImpl_->makeInstance(parsed, materialName, anchor, result.diagnostics);
    } catch (MaterialX::Exception const &error) {
        result.diagnostics.push_back(
            fmt::format("MaterialX material '{}': {}", materialName, error.what())
        );
    }
    return result;
}

ShaderInstance MtlxShaderGenerator::pImpl::makeInstance(
    MaterialX::DocumentPtr const &document, std::string const &materialName,
    ResolvedPath const &anchor, std::vector<std::string> &diagnostics
) const {
    MaterialX::flattenFilenames(
        document, MaterialX::FileSearchPath{}, std::make_shared<IdentifierResolver>(anchor)
    );
    markAuthoredInputs(*document);
    document->setDataLibrary(libraries);

    auto message = std::string{};
    if (!document->validate(&message))
        throw MaterialX::ExceptionShaderGenError{message};
    auto const material = document->getChild(materialName);
    bool const opacityReported{resolvePreviewInputs(material, materialName, diagnostics)};
    reportDroppedBackSurfaceShader(material, materialName, diagnostics);
    flattenGraphDefinedNodes(*document, generator->getTarget());

    auto context = MaterialX::GenContext{generator};
    context.registerSourceCodeSearchPath(MaterialX::FileSearchPath{mtlxRoot});
    context.getOptions().premultipliedBsdfAdd = false;
    context.getOptions().shaderInterfaceType = MaterialX::SHADER_INTERFACE_COMPLETE;
    context.getOptions().elideConstantNodes = false;

    auto const shader = generator->createShader(materialName, material, context);
    auto &graph = shader->getGraph();
    requireLiteralGeomProp(graph);
    setPositionalVariableNames(graph);

    auto const stage = generator->makeStage();
    generator->emitLine("import flux_material;", *stage, false);
    generator->emitLine("import flux_context;", *stage, false);
    generator->emitLineBreak(*stage);
    generator->emitLibraryInclude("stdlib/genslang/lib/mx_math.slang", context, *stage);
    generator->emitLineBreak(*stage);
    generator->emitFunctionDefinitions(graph, context, *stage);

    auto declarations = std::vector<std::string>{};
    auto words = std::vector<std::uint32_t>{};
    auto textures = std::vector<ImageTextureSpec>{};
    for (auto const *socket : graph.getInputSockets()) {
        auto const path = splitInputPath(document, socket->getPath());
        if (isGeomPropInput(path)) {
            requireTexCoordProperty(*socket);
            continue;
        }
        if (!isRead(*socket)) {
            if (isAuthored(document, socket->getPath()) && !isImageTextureInput(path) &&
                !isGeomPropDefaultInput(path) && !feedsEDFOrVDF(*socket) &&
                !std::ranges::all_of(socket->getConnections(), [&](auto const *input) {
                return input->getName() == "opacity" && isSurfaceNode(graph, *input->getNode());
            }))
                diagnostics.push_back(
                    fmt::format(
                        "MaterialX material '{}': '{}' is not read", materialName, socket->getPath()
                    )
                );
            continue;
        }

        if (socket->getType() == MaterialX::Type::FILENAME) {
            auto const image = getImageNode(document, *socket);
            declarations.push_back(
                fmt::format("uint {} = {};", socket->getVariable(), textures.size())
            );
            auto const file = socket->getValue() ? socket->getValue()->getValueString() : "";
            textures.push_back(makeImageTextureSpec(*image, file, materialName, diagnostics));
            continue;
        }
        auto const count = wordCount(socket->getType());
        if (!count || !isAuthored(document, socket->getPath())) {
            declarations.push_back(makeConstantDeclaration(*generator, *socket));
            continue;
        }

        declarations.push_back(makeWordDeclaration(*generator, *socket, *count, words.size()));
        appendWords(socket->getValue(), *count, words);
    }

    reportDroppedRetroreflection(document, graph, materialName, diagnostics);
    reportMissingTransmission(document, graph, materialName, diagnostics);
    reportUnsupportedEDFs(document, graph, materialName, diagnostics);
    reportUnreadVDF(graph, materialName, diagnostics);
    if (!opacityReported)
        reportDroppedOpacity(graph, materialName, diagnostics);
    reportConnectedThinWalled(graph, materialName, diagnostics);

    emitEntryFunction(
        *generator, context, graph, declarations, "IBSDF", "makeBSDF", "material", *stage
    );
    auto const &materialNode = *graph.getOutputSocket()->getConnection()->getNode();
    auto const constantRadiance =
        findConstantRadiance(graph, getSourceNode(materialNode, "surfaceshader"));
    if (constantRadiance) {
        generator->emitLine("public IEDF makeEDF(uint* words, ShadingContext ctx)", *stage, false);
        stage->beginScope();
        generator->emitLine("return EmptyEDF();", *stage, false);
        stage->endScope();
    } else {
        reportMixedSurfaces(graph, materialName, diagnostics);
        emitEntryFunction(
            *generator, context, graph, declarations, "IEDF", "makeEDF", "material.edf", *stage
        );
    }
    generator->substituteTokens(*stage);

    return ShaderInstance{
        .spec =
            {
                .source = stage->getSourceCode(),
                .twoSidedEmission = isTwoSidedEmission(graph),
            },
        .words = std::move(words),
        .textures = std::move(textures),
        .constantRadiance = constantRadiance,
    };
}
} // namespace flux
