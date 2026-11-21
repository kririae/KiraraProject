#pragma once

#include <MaterialXGenShader/GenContext.h>
#include <MaterialXGenShader/ShaderGraph.h>
#include <MaterialXGenShader/ShaderGraphRefactor.h>
#include <MaterialXGenShader/ShaderNode.h>

#include <cstddef>
#include <string>

namespace flux {
/// \brief The category of the document node or implementation that \p node comes from, or an empty
/// string.
[[nodiscard]] std::string
getDocumentNodeCategory(MaterialX::ShaderGraph const &graph, MaterialX::ShaderNode const &node);

/// \brief Replaces a closure mix whose literal mix is 0 or 1 by the closure that it selects.
class LiteralMixElisionRefactor final : public MaterialX::ShaderGraphRefactor {
public:
    [[nodiscard]] std::string const &getName() const override;
    std::size_t execute(MaterialX::ShaderGraph &graph, MaterialX::GenContext &context) override;
};

/// \brief Removes a BSDF that a literal weight below \c M_FLOAT_EPS makes empty.
class ZeroWeightBsdfElisionRefactor final : public MaterialX::ShaderGraphRefactor {
public:
    [[nodiscard]] std::string const &getName() const override;
    std::size_t execute(MaterialX::ShaderGraph &graph, MaterialX::GenContext &context) override;
};

/// \brief Replaces a layer whose top is the empty BSDF by its base.
class EmptyTopLayerElisionRefactor final : public MaterialX::ShaderGraphRefactor {
public:
    [[nodiscard]] std::string const &getName() const override;
    std::size_t execute(MaterialX::ShaderGraph &graph, MaterialX::GenContext &context) override;
};

/// \brief Runs FLux graph simplification passes to a bounded fixed point with dead-node pruning.
///
/// Simplifies algebraic identities, zero products, zero rotations, static conditionals, and empty
/// EDF and BSDF closures on unconnected literals.
class FixedPointRefactor final : public MaterialX::ShaderGraphRefactor {
public:
    [[nodiscard]] std::string const &getName() const override;
    std::size_t execute(MaterialX::ShaderGraph &graph, MaterialX::GenContext &context) override;
};
} // namespace flux
