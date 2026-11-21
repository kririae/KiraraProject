#include "flux/Shading/Mtlx/FLuxShaderGraphRefactor.h"

#include <MaterialXCore/Definition.h>
#include <MaterialXCore/Document.h>
#include <MaterialXCore/Types.h>
#include <MaterialXCore/Value.h>
#include <MaterialXGenShader/ShaderNode.h>
#include <MaterialXGenShader/TypeDesc.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace flux {
namespace {
using Classification = MaterialX::ShaderNode::Classification;

constexpr auto bsdfClassification = Classification::BSDF | Classification::CLOSURE;
/// The value of MaterialX's \c M_FLOAT_EPS.
constexpr auto weightEpsilon = 1e-8F;
constexpr std::size_t maxFixedPointRounds{8};
constexpr auto emptyAtZeroWeight =
    std::to_array<std::string_view>({"dielectric_bsdf", "generalized_schlick_bsdf", "sheen_bsdf"});

[[nodiscard]] bool isDisconnected(MaterialX::ShaderNode const &node, std::string const &name) {
    auto const *input = node.getInput(name);
    return !input || !input->getConnection();
}

[[nodiscard]] MaterialX::ValuePtr
getLiteralValue(MaterialX::ShaderNode const &node, std::string const &name) {
    auto const *input = node.getInput(name);
    return input && !input->getConnection() ? input->getValue() : nullptr;
}

template <class Vec> [[nodiscard]] bool allEqual(MaterialX::Value const &value, float target) {
    if (!value.isA<Vec>())
        return false;
    auto const &v = value.asA<Vec>();
    return std::all_of(v.data(), v.data() + Vec::numElements(), [target](float c) {
        return c == target;
    });
}

[[nodiscard]] bool
isLiteralMatch(MaterialX::ShaderNode const &node, std::string const &name, float target) {
    auto const val = getLiteralValue(node, name);
    if (!val)
        return false;
    if (val->isA<float>())
        return val->asA<float>() == target;
    if (val->isA<int>())
        return (target == 0.0F || target == 1.0F) && val->asA<int>() == static_cast<int>(target);
    return allEqual<MaterialX::Vector2>(*val, target) ||
           allEqual<MaterialX::Vector3>(*val, target) ||
           allEqual<MaterialX::Color3>(*val, target) ||
           allEqual<MaterialX::Vector4>(*val, target) || allEqual<MaterialX::Color4>(*val, target);
}

[[nodiscard]] MaterialX::ValuePtr makeZeroValue(MaterialX::TypeDesc type) {
    if (type == MaterialX::Type::FLOAT)
        return MaterialX::Value::createValue(0.0F);
    if (type == MaterialX::Type::INTEGER)
        return MaterialX::Value::createValue(0);
    if (type == MaterialX::Type::VECTOR2)
        return MaterialX::Value::createValue(MaterialX::Vector2{});
    if (type == MaterialX::Type::VECTOR3)
        return MaterialX::Value::createValue(MaterialX::Vector3{});
    if (type == MaterialX::Type::COLOR3)
        return MaterialX::Value::createValue(MaterialX::Color3{});
    if (type == MaterialX::Type::VECTOR4)
        return MaterialX::Value::createValue(MaterialX::Vector4{});
    return type == MaterialX::Type::COLOR4 ? MaterialX::Value::createValue(MaterialX::Color4{})
                                           : nullptr;
}

bool bypassIfSameType(
    MaterialX::ShaderGraph &graph, MaterialX::ShaderNode &node, std::string const &name
) {
    auto const *input = node.getInput(name);
    if (!input || input->getType() != node.getOutput()->getType())
        return false;
    auto const &inputs = node.getInputs();
    graph.bypass(&node, std::ranges::find(inputs, input) - inputs.begin());
    return true;
}

void setConsumersToZero(MaterialX::ShaderOutput &output, MaterialX::Value const &value) {
    for (auto *consumer : std::vector<MaterialX::ShaderInput *>{output.getConnections()}) {
        consumer->breakConnection();
        consumer->setPath({});
        consumer->setValue(value.copy(), false);
    }
}

template <class T>
[[nodiscard]] std::optional<bool>
compareTyped(std::string_view op, MaterialX::Value const &lhs, MaterialX::Value const &rhs) {
    if (!lhs.isA<T>() || !rhs.isA<T>())
        return std::nullopt;
    T const a{lhs.asA<T>()};
    T const b{rhs.asA<T>()};
    if constexpr (std::is_floating_point_v<T>)
        if (!std::isfinite(a) || !std::isfinite(b))
            return std::nullopt;
    return op == "ifgreater" ? a > b : (op == "ifgreatereq" ? a >= b : a == b);
}

[[nodiscard]] std::optional<bool>
evaluateComparison(std::string_view op, MaterialX::Value const &lhs, MaterialX::Value const &rhs) {
    if (auto const res = compareTyped<float>(op, lhs, rhs))
        return res;
    if (auto const res = compareTyped<int>(op, lhs, rhs))
        return res;
    if (op == "ifequal" && lhs.isA<bool>() && rhs.isA<bool>())
        return lhs.asA<bool>() == rhs.asA<bool>();
    return std::nullopt;
}

template <class Fn> std::size_t countEdits(MaterialX::ShaderGraph &graph, Fn &&fn) {
    std::size_t edits{};
    for (auto *node : graph.getNodes())
        if (!node->isAGraph() && node->numOutputs() == 1 &&
            !node->getOutput()->getConnections().empty() && fn(*node))
            ++edits;
    return edits;
}

bool simplifyClosureNode(
    MaterialX::ShaderGraph &graph, MaterialX::ShaderNode &node, std::string_view cat
) {
    if (cat == "multiply")
        return isLiteralMatch(node, "in2", 1.0F) && bypassIfSameType(graph, node, "in1");
    return cat == "add" && ((isDisconnected(node, "in1") && bypassIfSameType(graph, node, "in2")) ||
                            (isDisconnected(node, "in2") && bypassIfSameType(graph, node, "in1")));
}

bool simplifyConditional(
    MaterialX::ShaderGraph &graph, MaterialX::ShaderNode &node, std::string_view cat
) {
    auto const *v1 = node.getInput("value1");
    auto const *v2 = node.getInput("value2");
    if (!v1 || !v2 || v1->getType() != v2->getType() || !node.getInput("in1") ||
        !node.getInput("in2"))
        return false;

    auto const val1 = getLiteralValue(node, "value1");
    auto const val2 = getLiteralValue(node, "value2");
    auto const cond = val1 && val2 ? evaluateComparison(cat, *val1, *val2) : std::nullopt;
    return cond && bypassIfSameType(graph, node, *cond ? "in1" : "in2");
}

bool simplifyValueNode(
    MaterialX::ShaderGraph &graph, MaterialX::ShaderNode &node, std::string_view cat
) {
    if (cat == "multiply") {
        if ((isLiteralMatch(node, "in2", 1.0F) && bypassIfSameType(graph, node, "in1")) ||
            (isLiteralMatch(node, "in1", 1.0F) && bypassIfSameType(graph, node, "in2")))
            return true;
        if (!isLiteralMatch(node, "in2", 0.0F) && !isLiteralMatch(node, "in1", 0.0F))
            return false;

        auto const zero = makeZeroValue(node.getOutput()->getType());
        if (!zero)
            return false;
        setConsumersToZero(*node.getOutput(), *zero);
        return true;
    }

    if (cat == "add")
        return (isLiteralMatch(node, "in2", 0.0F) && bypassIfSameType(graph, node, "in1")) ||
               (isLiteralMatch(node, "in1", 0.0F) && bypassIfSameType(graph, node, "in2"));
    if (cat == "subtract")
        return isLiteralMatch(node, "in2", 0.0F) && bypassIfSameType(graph, node, "in1");
    if (cat == "divide" || cat == "power")
        return isLiteralMatch(node, "in2", 1.0F) && bypassIfSameType(graph, node, "in1");
    if (cat == "mix")
        return (isLiteralMatch(node, "mix", 0.0F) && bypassIfSameType(graph, node, "bg")) ||
               (isLiteralMatch(node, "mix", 1.0F) && bypassIfSameType(graph, node, "fg"));
    if (cat == "rotate2d")
        return isLiteralMatch(node, "amount", 0.0F) && bypassIfSameType(graph, node, "in");
    if (cat == "ifgreater" || cat == "ifgreatereq" || cat == "ifequal")
        return simplifyConditional(graph, node, cat);
    return false;
}

/// \brief Removes an EDF or closure whose unconnected literal color or scale is zero, or whose
/// base closure is empty.
class EmptyClosureElisionRefactor final : public MaterialX::ShaderGraphRefactor {
public:
    [[nodiscard]] std::string const &getName() const override {
        static auto const Name = std::string{"emptyClosureElision"};
        return Name;
    }

    std::size_t execute(MaterialX::ShaderGraph &graph, MaterialX::GenContext &) override {
        return countEdits(graph, [&](MaterialX::ShaderNode &node) {
            auto const cat = getDocumentNodeCategory(graph, node);
            bool empty{false};
            if (cat == "uniform_edf")
                empty = isLiteralMatch(node, "color", 0.0F);
            else if (cat == "generalized_schlick_edf")
                empty = isDisconnected(node, "base") || (isLiteralMatch(node, "color0", 0.0F) &&
                                                         isLiteralMatch(node, "color90", 0.0F));
            else if (node.hasClassification(Classification::CLOSURE) && cat == "multiply")
                empty =
                    isDisconnected(node, "in1") || (node.hasClassification(Classification::EDF) &&
                                                    isLiteralMatch(node, "in2", 0.0F));
            else if (node.hasClassification(Classification::CLOSURE | Classification::MIX))
                empty = isDisconnected(node, "fg") && isDisconnected(node, "bg");
            if (empty)
                node.getOutput()->breakConnections();
            return empty;
        });
    }
};

/// \brief Simplifies algebraic identities, zero products, zero rotations, and static conditionals
/// on unconnected literals.
class LiteralAlgebraElisionRefactor final : public MaterialX::ShaderGraphRefactor {
public:
    [[nodiscard]] std::string const &getName() const override {
        static auto const Name = std::string{"literalAlgebraElision"};
        return Name;
    }

    std::size_t execute(MaterialX::ShaderGraph &graph, MaterialX::GenContext &) override {
        return countEdits(graph, [&](MaterialX::ShaderNode &node) {
            auto const cat = getDocumentNodeCategory(graph, node);
            return node.hasClassification(Classification::CLOSURE)
                       ? simplifyClosureNode(graph, node, cat)
                       : simplifyValueNode(graph, node, cat);
        });
    }
};
} // namespace

std::string
getDocumentNodeCategory(MaterialX::ShaderGraph const &graph, MaterialX::ShaderNode const &node) {
    auto const doc = graph.getDocument();
    if (!doc)
        return {};
    if (auto const element = doc->getDescendant(node.getUniqueId()))
        return element->getCategory();
    if (node.isAGraph())
        return {};
    auto const &implName = node.getImplementation().getName();
    auto impl = implName.empty() ? nullptr : doc->getImplementation(implName);
    if (!impl && !implName.empty() && doc->hasDataLibrary())
        impl = doc->getDataLibrary()->getImplementation(implName);
    auto const nodeDef = impl ? impl->getNodeDef() : nullptr;
    return nodeDef ? nodeDef->getNodeString() : std::string{};
}

std::string const &LiteralMixElisionRefactor::getName() const {
    static auto const Name = std::string{"literalMixElision"};
    return Name;
}

std::size_t
LiteralMixElisionRefactor::execute(MaterialX::ShaderGraph &graph, MaterialX::GenContext &) {
    return countEdits(graph, [&](MaterialX::ShaderNode &node) {
        if (!node.hasClassification(Classification::CLOSURE | Classification::MIX))
            return false;
        auto const mix = getLiteralValue(node, "mix");
        return mix && mix->isA<float>() &&
               (mix->asA<float>() == 0.0F || mix->asA<float>() == 1.0F) &&
               bypassIfSameType(graph, node, mix->asA<float>() == 1.0F ? "fg" : "bg");
    });
}

std::string const &ZeroWeightBsdfElisionRefactor::getName() const {
    static auto const Name = std::string{"zeroWeightBsdfElision"};
    return Name;
}

std::size_t
ZeroWeightBsdfElisionRefactor::execute(MaterialX::ShaderGraph &graph, MaterialX::GenContext &) {
    return countEdits(graph, [&](MaterialX::ShaderNode &node) {
        if (std::ranges::find(emptyAtZeroWeight, getDocumentNodeCategory(graph, node)) ==
            emptyAtZeroWeight.end())
            return false;
        auto const weight = getLiteralValue(node, "weight");
        if (!weight || !weight->isA<float>() || !(weight->asA<float>() < weightEpsilon))
            return false;
        node.getOutput()->breakConnections();
        return true;
    });
}

std::string const &EmptyTopLayerElisionRefactor::getName() const {
    static auto const Name = std::string{"emptyTopLayerElision"};
    return Name;
}

std::size_t
EmptyTopLayerElisionRefactor::execute(MaterialX::ShaderGraph &graph, MaterialX::GenContext &) {
    return countEdits(graph, [&](MaterialX::ShaderNode &node) {
        return node.hasClassification(bsdfClassification | Classification::LAYER) &&
               isDisconnected(node, "top") && bypassIfSameType(graph, node, "base");
    });
}

std::string const &FixedPointRefactor::getName() const {
    static auto const Name = std::string{"fixedPoint"};
    return Name;
}

std::size_t
FixedPointRefactor::execute(MaterialX::ShaderGraph &graph, MaterialX::GenContext &context) {
    LiteralAlgebraElisionRefactor algebra;
    ZeroWeightBsdfElisionRefactor zeroBsdf;
    EmptyClosureElisionRefactor emptyClosure;
    EmptyTopLayerElisionRefactor emptyLayer;
    LiteralMixElisionRefactor literalMix;
    std::array<MaterialX::ShaderGraphRefactor *, 5> const passes{
        &algebra, &zeroBsdf, &emptyClosure, &emptyLayer, &literalMix,
    };

    std::size_t totalEdits{};
    for (std::size_t round{0}; round < maxFixedPointRounds; ++round) {
        std::size_t roundEdits{};
        for (auto *pass : passes)
            roundEdits += pass->execute(graph, context);
        if (roundEdits == 0)
            break;
        totalEdits += roundEdits;
        graph.removeUnusedNodes();
    }
    return totalEdits;
}
} // namespace flux
