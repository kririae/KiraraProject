#pragma once

#include <MaterialXGenShader/ShaderGraph.h>

#include <optional>

#include "flux/Core/Math.h"

namespace flux {
/// \brief The radiance that the material of \p graph emits at every point in every direction, or
/// \c std::nullopt if none is found.
///
/// \pre \p graph is the graph of a \c surfacematerial.
[[nodiscard]] std::optional<Spectrum> findConstantRadiance(MaterialX::ShaderGraph const &graph);
} // namespace flux
