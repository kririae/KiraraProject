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

/// \brief Selects lights by their power.
struct PowerLightSampler {
    LightDistribution lights{};

public:
    /// \brief Returns the slot of the selected light.
    ///
    /// A zero \p pmfValue marks an invalid selection.
    ///
    /// \pre \p u is in \f$[0,1)\f$.
    [[nodiscard]] KIRA_HOST_DEVICE std::uint32_t
    sample(LightSamplingContext const &, float u, float &pmfValue) const noexcept {
        return lights.sample(u, pmfValue);
    }

    [[nodiscard]] KIRA_HOST_DEVICE float
    pmf(LightSamplingContext const &, LightType, std::uint32_t slot) const noexcept {
        return lights.pmf(slot);
    }
};

/// \brief Selects lights by their irradiance at a position.
///
/// The infinite lights hold the first slots, and the bounded lights the slots after them.
struct TreeLightSampler {
    LightDistribution infLights{};
    /// Irradiance that the infinite lights give together without occlusion.
    float infLightIrradiance{};
    LightTree boundedLights{};

public:
    /// \copydoc PowerLightSampler::sample
    [[nodiscard]] KIRA_HOST_DEVICE std::uint32_t
    sample(LightSamplingContext const &ctx, float u, float &pmfValue) const noexcept {
        float const infLightProb{computeInfLightProb(ctx)};
        constexpr float belowOne{0x1.fffffep-1F};
        if (u < infLightProb) {
            auto const slot{infLights.sample(std::min(u / infLightProb, belowOne), pmfValue)};
            pmfValue *= infLightProb;
            return slot;
        }

        float const boundedLightProb{1.0F - infLightProb};
        float const uTree{std::min((u - infLightProb) / boundedLightProb, belowOne)};
        auto const slot{boundedLights.sample(ctx.position, ctx.normal, uTree, pmfValue)};
        pmfValue *= boundedLightProb;
        return infLights.numLights + slot;
    }

    [[nodiscard]] KIRA_HOST_DEVICE float
    pmf(LightSamplingContext const &ctx, LightType type, std::uint32_t slot) const noexcept {
        float const infLightProb{computeInfLightProb(ctx)};
        if (type == LightType::EnvMap)
            return infLightProb * infLights.pmf(slot);
        return (1.0F - infLightProb) *
               boundedLights.pmf(ctx.position, ctx.normal, slot - infLights.numLights);
    }

private:
    [[nodiscard]] KIRA_HOST_DEVICE float
    computeInfLightProb(LightSamplingContext const &ctx) const noexcept {
        if (boundedLights.numNodes == 0)
            return 1.0F;
        if (infLightIrradiance == 0.0F)
            return 0.0F;

        float const boundedLightIrradiance{
            boundedLights.nodes[0].lightBounds.importance(ctx.position, ctx.normal) *
            std::numbers::inv_pi_v<float>
        };
        if (boundedLightIrradiance == 0.0F)
            return 1.0F;
        float const weight{std::min(infLightIrradiance, boundedLightIrradiance)};
        return weight / (weight + boundedLightIrradiance);
    }
};

/// \brief Selects one light of the scene.
struct LightSampler {
    /// Types of the lights that can be sampled.
    LightTypeMask lightTypes{};

public:
    /// Light at each slot.
    LightHandle const *handles{};
    /// Slot of each primitive, or \c LightSamplerData::invalidSlot.
    std::uint32_t const *primSlots{};
    std::uint32_t envMapSlot{LightSamplerData::invalidSlot};

public:
    LightSamplerType type{};

    union Storage {
        PowerLightSampler power;
        TreeLightSampler tree;
    } storage{.power = {}};

private:
    template <typename Function>
    KIRA_HOST_DEVICE auto dispatch(Function const &function) const noexcept {
        if (type == LightSamplerType::Power)
            return function(storage.power);
        return function(storage.tree);
    }

public:
    [[nodiscard]] KIRA_HOST_DEVICE bool hasLights(LightType lightType) const noexcept {
        return (lightTypes & lightTypeBit(lightType)) != 0;
    }

    /// \pre \p u is in \f$[0,1)\f$.
    [[nodiscard]] KIRA_HOST_DEVICE SampledLight
    sample(LightSamplingContext const &ctx, float u) const noexcept {
        if (lightTypes == lightTypeBit(LightType::EnvMap))
            return {.light = {.type = LightType::EnvMap}, .pmf = 1.0F};

        float pmfValue;
        auto const slot{dispatch([&](auto const &sampler) {
            return sampler.sample(ctx, u, pmfValue);
        })};
        if (pmfValue <= 0.0F)
            return {};
        return {.light = handles[slot], .pmf = pmfValue};
    }

    /// \pre \p light is a primitive or the environment map.
    [[nodiscard]] KIRA_HOST_DEVICE float
    pmf(LightSamplingContext const &ctx, LightHandle light) const noexcept {
        if (lightTypes == lightTypeBit(LightType::EnvMap))
            return light.type == LightType::EnvMap ? 1.0F : 0.0F;

        auto const slot{light.type == LightType::Primitive ? primSlots[light.index] : envMapSlot};
        return dispatch([&](auto const &sampler) { return sampler.pmf(ctx, light.type, slot); });
    }
};

static_assert(std::is_standard_layout_v<PowerLightSampler>);
static_assert(std::is_trivially_copyable_v<PowerLightSampler>);
static_assert(std::is_standard_layout_v<TreeLightSampler>);
static_assert(std::is_trivially_copyable_v<TreeLightSampler>);
static_assert(std::is_standard_layout_v<LightSampler>);
static_assert(std::is_trivially_copyable_v<LightSampler>);
} // namespace flux
