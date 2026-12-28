#pragma once

#include <optional>

#include "flux/Core/Object.h"
#include "flux/Embree/EmbreeImageTexturePool.h"
#include "flux/Scene/LightSampler.h"
#include "flux/Scene/LightSamplerData.h"
#include "kira/SmallVector.h"

namespace flux {
class Context;

/// \brief Owns the light table and selection distributions used by Embree.
class EmbreeLightSampler final : private Noncopyable {
public:
    /// \brief Rebuilds the sampler from the lights of \p context.
    void
    build(Context const &context, EmbreeImageTexturePool::Impl imageTextures, float sceneRadius);

    void clear() noexcept;

    /// \brief Returns the sampler used for rendering.
    ///
    /// The result remains valid until the next \c build or \c clear.
    [[nodiscard]] LightSampler getImpl(LightSamplerType type) const noexcept;

    /// \brief Returns the lights that the sampler selects from.
    ///
    /// The result remains valid until the next \c build or \c clear.
    [[nodiscard]] LightTable getLightTable() const noexcept;

private:
    [[nodiscard]] float
    buildEnvMap(EnvMapLight const &envMap, EmbreeImageTexturePool::Impl imageTextures);

    LightSamplerData tableData_;
    kira::SmallVector<float, 0> envMapCDF_;
    kira::SmallVector<float, 0> envMapRows_;
    std::optional<EnvMapLight::Impl> envMap_;
};
} // namespace flux
