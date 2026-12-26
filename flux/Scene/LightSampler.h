#pragma once

#include <cstdint>
#include <type_traits>

#include "flux/Sampling/LightPowerDistribution.h"
#include "flux/Sampling/LightTree.h"
#include "flux/Scene/Light.h"
#include "flux/Scene/LightTableData.h"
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
    std::uint32_t envMapSlot{LightTableData::invalidSlot};
    LightSamplerType type{};
    bool isEnvMapOnly{};
    /// Whether \c table holds an environment map.
    bool hasEnvMap{};
    LightPowerDistribution power{};
    LightPowerDistribution root{};
    LightTree tree{};
    std::uint32_t firstBoundedSlot{};

public:
    [[nodiscard]] KIRA_HOST_DEVICE SampledLight
    sample(LightSamplingContext const &ctx, float u) const noexcept {
        if (isEnvMapOnly)
            return {.light = {.type = LightType::EnvMap}, .pmf = 1.0F};

        float pmfValue;
        float remapped;
        auto slot = LightTableData::invalidSlot;
        if (type == LightSamplerType::Power) {
            slot = power.sample(u, pmfValue, remapped);
        } else {
            slot = root.sample(u, pmfValue, remapped);
            if (slot == firstBoundedSlot) {
                float treePmf;
                slot = firstBoundedSlot + tree.sample(ctx.position, ctx.normal, remapped, treePmf);
                pmfValue *= treePmf;
            }
        }
        if (pmfValue <= 0.0F)
            return {};
        return {.light = handles[slot], .pmf = pmfValue};
    }

    [[nodiscard]] KIRA_HOST_DEVICE float
    pmf(LightSamplingContext const &ctx, LightHandle light) const noexcept {
        if (isEnvMapOnly)
            return light.type == LightType::EnvMap ? 1.0F : 0.0F;

        auto slot = LightTableData::invalidSlot;
        if (light.type == LightType::Primitive)
            slot = primSlots[light.index];
        else if (light.type == LightType::EnvMap)
            slot = envMapSlot;

        if (type == LightSamplerType::Power)
            return power.pmf(slot);
        if (slot < firstBoundedSlot)
            return root.pmf(slot);
        return root.pmf(firstBoundedSlot) *
               tree.pmf(ctx.position, ctx.normal, slot - firstBoundedSlot);
    }
};

static_assert(std::is_standard_layout_v<LightSampler>);
static_assert(std::is_trivially_copyable_v<LightSampler>);
} // namespace flux
