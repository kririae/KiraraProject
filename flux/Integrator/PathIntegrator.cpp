#include "flux/Integrator/PathIntegrator.h"

#include <string>

#include "flux/Scene/TXContext.h"
#include "kira/Anyhow.h"

namespace flux {
namespace {
[[nodiscard]] LightSamplerType parseLightSamplerType(kira::Properties const &props) {
    auto const value = props.use_or<std::string>("light_sampler", "tree");
    if (value == "power")
        return LightSamplerType::Power;
    if (value == "tree")
        return LightSamplerType::Tree;
    throw kira::Anyhow("PathIntegrator: unsupported light sampler '{}'", value);
}
} // namespace

PathIntegrator::PathIntegrator(TXContext &tx, kira::Properties const &props)
    : RenderObject(tx),
      impl_{
          props.use_or<std::uint32_t>("max_depth", 32),
          props.use_or<std::uint32_t>("rr_depth", 2),
          props.use_or<float>("filter_glossy", 0.0F),
      },
      shaderReorder_(props.use_or<bool>("shader_reorder", false)),
      wavefront_(props.use_or<bool>("wavefront", false)),
      lightSamplerType_(parseLightSamplerType(props)) {
    auto const type = props.use_or<std::string>("type", "path");
    if (type != "path")
        throw kira::Anyhow("PathIntegrator: unsupported type '{}'", type);
    if (shaderReorder_ && wavefront_)
        throw kira::Anyhow("PathIntegrator: shader_reorder and wavefront exclude each other");
}
} // namespace flux
