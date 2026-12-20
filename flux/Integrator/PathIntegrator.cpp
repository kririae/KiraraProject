#include "flux/Integrator/PathIntegrator.h"

#include <string>

#include "flux/Core/Logging.h"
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
      chunkSize_(props.use_or<std::uint32_t>("chunk_size", 1)),
      lightSamplerType_(parseLightSamplerType(props)) {
    auto const type = props.use_or<std::string>("type", "path");
    if (type != "path")
        throw kira::Anyhow("PathIntegrator: unsupported type '{}'", type);

    if (chunkSize_ == 0) {
        LogWarn("PathIntegrator: chunk size is 0, using 1");
        chunkSize_ = 1;
    }
}
} // namespace flux
