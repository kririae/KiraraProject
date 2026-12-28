#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <type_traits>

#include "flux/Sampling/LightDistribution.h"
#include "flux/Sampling/LightTree.h"
#include "flux/Scene/Light.h"
#include "flux/Scene/LightSamplerData.h"
#include "kira/Compiler.h"

namespace flux {
/// \brief Identifies how a \c LightSampler selects a light.
enum class LightSamplerType : std::uint8_t {
    Power,
    Tree,
};

/// \brief Light table and selection distributions read while rendering.
struct LightSampler {
    LightTable table{};

    LightHandle const *handles{};
    std::uint32_t const *primSlots{};
    std::uint32_t envMapSlot{LightSamplerData::invalidSlot};
    /// Types of the lights that can be sampled.
    LightTypeMask lightTypes{};
    LightSamplerType type{};
    LightDistribution power{};
    LightDistribution infLights{};
    LightTree tree{};
    float infLightIrradiance{};

public:
    [[nodiscard]] KIRA_HOST_DEVICE bool hasLights(LightType lightType) const noexcept {
        return (lightTypes & lightTypeBit(lightType)) != 0;
    }

    [[nodiscard]] KIRA_HOST_DEVICE SampledLight
    sample(LightSamplingContext const &ctx, float u) const noexcept {
        if (lightTypes == lightTypeBit(LightType::EnvMap))
            return {.light = {.type = LightType::EnvMap}, .pmf = 1.0F};

        float pmfValue;
        float remapped;
        auto slot = LightSamplerData::invalidSlot;
        if (type == LightSamplerType::Power) {
            slot = power.sample(u, pmfValue, remapped);
        } else {
            float const p{infLightProb(ctx)};
            float const belowOne{std::nextafter(1.0F, 0.0F)};
            if (u < p) {
                slot = infLights.sample(std::min(u / p, belowOne), pmfValue, remapped);
                pmfValue *= p;
            } else {
                float const treeSample{std::min((u - p) / (1.0F - p), belowOne)};
                slot = infLights.numLights +
                       tree.sample(ctx.position, ctx.normal, treeSample, pmfValue);
                pmfValue *= 1.0F - p;
            }
        }
        if (pmfValue <= 0.0F)
            return {};
        return {.light = handles[slot], .pmf = pmfValue};
    }

    [[nodiscard]] KIRA_HOST_DEVICE float
    pmf(LightSamplingContext const &ctx, LightHandle light) const noexcept {
        if (lightTypes == lightTypeBit(LightType::EnvMap))
            return light.type == LightType::EnvMap ? 1.0F : 0.0F;

        auto slot = LightSamplerData::invalidSlot;
        if (light.type == LightType::Primitive)
            slot = primSlots[light.index];
        else if (light.type == LightType::EnvMap)
            slot = envMapSlot;

        if (type == LightSamplerType::Power)
            return power.pmf(slot);

        float const p{infLightProb(ctx)};
        if (slot < infLights.numLights)
            return p * infLights.pmf(slot);
        return (1.0F - p) * tree.pmf(ctx.position, ctx.normal, slot - infLights.numLights);
    }

private:
    [[nodiscard]] KIRA_HOST_DEVICE float
    infLightProb(LightSamplingContext const &ctx) const noexcept {
        if (tree.numNodes == 0)
            return 1.0F;

        float const treeIrradiance{
            tree.nodes[0].lightBounds.importance(ctx.position, ctx.normal) *
            std::numbers::inv_pi_v<float>
        };
        if (treeIrradiance == 0.0F)
            return 1.0F;
        float const infLightWeight{std::min(infLightIrradiance, treeIrradiance)};
        return infLightWeight / (infLightWeight + treeIrradiance);
    }
};

static_assert(std::is_standard_layout_v<LightSampler>);
static_assert(std::is_trivially_copyable_v<LightSampler>);
} // namespace flux
