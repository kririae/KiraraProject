#pragma once

#include <cstdint>
#include <type_traits>

#include "flux/Sampling/LightPowerDistribution.h"
#include "flux/Scene/Light.h"
#include "flux/Scene/LightTableData.h"
#include "kira/Compiler.h"

namespace flux {
/// \brief Light table and selection distribution read while rendering.
struct LightSampler {
    LightTable table{};

    LightHandle const *handles{};
    std::uint32_t const *primSlots{};
    std::uint32_t envMapSlot{LightTableData::invalidSlot};
    LightPowerDistribution power{};

public:
    [[nodiscard]] KIRA_HOST_DEVICE SampledLight
    sample(LightSamplingContext const &ctx, float u) const noexcept {
        (void)ctx;
        float pmfValue;
        auto const slot = power.sample(u, pmfValue);
        if (pmfValue <= 0.0F)
            return {};
        return {.light = handles[slot], .pmf = pmfValue};
    }

    /// \brief Returns the probability that \c sample selects \p light, or zero for a
    ///        point light.
    [[nodiscard]] KIRA_HOST_DEVICE float
    pmf(LightSamplingContext const &ctx, LightHandle light) const noexcept {
        (void)ctx;
        auto slot = LightTableData::invalidSlot;
        if (light.type == LightType::Primitive)
            slot = primSlots[light.index];
        else if (light.type == LightType::EnvMap)
            slot = envMapSlot;
        return power.pmf(slot);
    }
};

static_assert(std::is_standard_layout_v<LightSampler>);
static_assert(std::is_trivially_copyable_v<LightSampler>);
} // namespace flux
