#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "flux/Core/Object.h"
#include "flux/Sampling/LightDistribution.h"
#include "flux/Sampling/LightTree.h"
#include "flux/Scene/EnvMapLight.h"
#include "flux/Scene/Light.h"
#include "flux/Scene/Primitive.h"

namespace flux {
class Context;
enum class LightSamplerType : std::uint8_t;
struct LightSampler;

/// \brief Per-light data read while rendering.
struct LightTable {
    /// Point lights by point-light index.
    PointLight::Impl const *points{};
    DistantLight::Impl const *distantLights{};
    /// Volume scales for direct light sampling, by primitive index.
    float const *primVolumeScales{};
    EnvMapLight::Impl const *envMap{};
};

/// \brief Host light data derived from the lights of a Context.
struct LightSamplerData final : private Noncopyable {
    static constexpr std::uint32_t invalidSlot = LightDistribution::invalidSlot;

    /// What each light is, by light identity.
    struct {
        /// Point lights in Context ID order.
        std::vector<PointLight::Impl> points;
        std::vector<DistantLight::Impl> distantLights;

        /// Volume scale of each emitter visible to secondary rays, by primitive index.
        std::vector<float> primVolumeScales;

        LightTypeMask types{};
    } lights;

    /// How a light is selected. A slot is a position in the selection distribution.
    ///
    /// The infinite lights hold the slots below \c firstBoundedSlot, and the bounded lights the
    /// slots from it.
    struct {
        /// Light at each slot. A primitive's handle index is its primitive index.
        std::vector<LightHandle> handles;

        /// Cumulative selection weight at each slot.
        std::vector<float> cdf;

        /// Alias table of the distribution that \c cdf describes.
        std::vector<AliasBin> bins;

        std::uint32_t firstBoundedSlot{};

        /// Tree over the bounded lights.
        LightTreeData tree;

        float infLightIrradiance{};
        std::vector<float> infLightCDF;

        /// Alias table of the distribution that \c infLightCDF describes.
        std::vector<AliasBin> infLightBins;

        /// Slot of each primitive by primitive index, or \c invalidSlot. A hole has none.
        std::vector<std::uint32_t> primSlots;

        /// Slot of the environment map, or \c invalidSlot.
        std::uint32_t envMapSlot{invalidSlot};
    } slots;

public:
    /// \brief Rebuilds the light data from \p context.
    ///
    /// Camera-only emitters keep their EDF without entering the sampler. At most \p maxSlots
    /// lights get a slot, and emitting primitives lose theirs first. \p maxSlots is bounded by
    /// \c LightDistribution::maxLightCount. \p envMapLumIntegral integrates luminance over
    /// solid angle and is empty when no environment map is active.
    void build(
        Context const &context, float sceneRadius, std::optional<float> envMapLumIntegral,
        std::uint32_t maxSlots = LightDistribution::maxLightCount
    );

    void clear() noexcept;

    /// \brief Returns the types of the lights in \p context that can be sampled.
    [[nodiscard]] static LightTypeMask computeLightTypes(Context const &context);

    /// The result remains valid until the next \c build or \c clear.
    [[nodiscard]] LightSampler getLightSampler(LightSamplerType type) const noexcept;
};

static_assert(std::is_standard_layout_v<LightTable>);
static_assert(std::is_trivially_copyable_v<LightTable>);
} // namespace flux
