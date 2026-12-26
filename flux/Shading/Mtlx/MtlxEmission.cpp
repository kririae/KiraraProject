#include "flux/Shading/Mtlx/MtlxEmission.h"

#include <MaterialXCore/Types.h>
#include <MaterialXGenShader/ShaderNode.h>

#include <optional>

#include "flux/Shading/Mtlx/FLuxShaderGraphRefactor.h"

namespace flux {
namespace {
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
} // namespace

std::optional<Spectrum> findConstantRadiance(MaterialX::ShaderGraph const &graph) {
    auto const &material = *graph.getOutputSocket()->getConnection()->getNode();
    auto const *surface = getSourceNode(material, "surfaceshader");
    auto const *edf = surface ? getSourceNode(*surface, "edf") : nullptr;
    if (!edf)
        return Spectrum{};

    auto const category = getDocumentNodeCategory(graph, *edf);
    if (category == "conical_edf" || category == "measured_edf")
        return Spectrum{};
    if (category != "uniform_edf")
        return std::nullopt;

    auto const *color = getSourceNode(*edf, "color");
    if (!color)
        return getLiteral(*edf, "color");
    if (getDocumentNodeCategory(graph, *color) != "multiply")
        return std::nullopt;

    auto const in1 = getLiteral(*color, "in1");
    auto const in2 = getLiteral(*color, "in2");
    return in1 && in2 ? std::optional<Spectrum>{*in1 * *in2} : std::nullopt;
}
} // namespace flux
