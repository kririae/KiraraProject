#include "flux/Scene/LightSamplerData.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <numeric>

#include "flux/Core/Logging.h"
#include "flux/Scene/Context.h"
#include "flux/Scene/Geometry.h"
#include "flux/Scene/LightSampler.h"
#include "flux/Shading/EDF.h"

namespace flux {
namespace {
[[nodiscard]] bool canSample(Primitive const &primitive) {
    if (!any(primitive.getRayVisibility() & RayVisibility::Secondary))
        return false;
    auto const edf{primitive.getEDF()};
    return edf && edf->mayEmit();
}

[[nodiscard]] float computeVolumeScale(std::array<float, 12> const &t) noexcept {
    auto const rowX = Vec3f{t[0], t[1], t[2]};
    auto const rowY = Vec3f{t[4], t[5], t[6]};
    auto const rowZ = Vec3f{t[8], t[9], t[10]};
    return std::abs(rowX.dot(cross(rowY, rowZ)));
}

[[nodiscard]] float estimateEmittedPower(Primitive const &primitive, EDF const &edf) noexcept {
    auto const &t = primitive.getTransform();
    auto const x = Vec3f{t[0], t[4], t[8]}.norm();
    auto const y = Vec3f{t[1], t[5], t[9]}.norm();
    auto const z = Vec3f{t[2], t[6], t[10]}.norm();
    auto const areaScale = (x * y + x * z + y * z) / 3.0F;
    auto const numSides = edf.isTwoSided() ? 2.0F : 1.0F;
    return numSides * std::numbers::pi_v<float> * primitive.getGeometry()->getSurfaceArea() *
           areaScale * edf.estimateLuminance();
}

[[nodiscard]] LightBounds makeLightBounds(Primitive const &primitive) noexcept {
    auto const edf{primitive.getEDF()};
    return {
        .bounds = primitive.getWorldBounds(),
        .normalBounds = primitive.getWorldNormalBounds(),
        .power = estimateEmittedPower(primitive, *edf),
        .twoSided = edf->isTwoSided(),
    };
}
} // namespace

void LightSamplerData::build(
    Context const &context, float sceneRadius, std::optional<float> envMapLumIntegral,
    std::uint32_t maxSlots
) {
    clear();

    // Bound the cap. A larger one would break the CDF precision.
    maxSlots = std::min(maxSlots, LightDistribution::maxLightCount);

    lights.types = computeLightTypes(context);

    // Size the arrays.
    auto const points{context.getObjects<PointLight>()};
    auto const distantLights{context.getObjects<DistantLight>()};
    auto const contextPrimitives = context.getObjects<Primitive>();
    auto const numPrimitives = context.getIndexLimit<Primitive>();
    lights.points.reserve(points.size());
    lights.distantLights.reserve(distantLights.size());
    auto const capacity{
        points.size() + distantLights.size() + numPrimitives + envMapLumIntegral.has_value()
    };
    lights.primVolumeScales.assign(numPrimitives, 0.0F);
    slots.handles.reserve(capacity);
    slots.primSlots.assign(numPrimitives, invalidSlot);

    std::vector<float> powers;
    powers.reserve(capacity);
    std::vector<LightBounds> boundedLights;
    boundedLights.reserve(points.size() + numPrimitives);
    std::size_t numDropped = 0;
    auto const addSlot = [&](LightHandle handle, float power) {
        if (slots.handles.size() >= maxSlots) {
            ++numDropped;
            return invalidSlot;
        }

        auto const slot = static_cast<std::uint32_t>(slots.handles.size());
        slots.handles.push_back(handle);
        powers.push_back(power);
        return slot;
    };
    auto const addBoundedSlot = [&](LightHandle handle, LightBounds const &bounds) {
        auto const slot = addSlot(handle, bounds.power);
        if (slot != invalidSlot)
            boundedLights.push_back(bounds);
        return slot;
    };

    std::vector<float> irradiances;
    irradiances.reserve(distantLights.size() + envMapLumIntegral.has_value());
    if (envMapLumIntegral) {
        slots.envMapSlot = addSlot(
            {.type = LightType::EnvMap, .index = 0},
            EnvMapLight::estimatePower(sceneRadius, *envMapLumIntegral)
        );
        if (slots.envMapSlot != invalidSlot)
            irradiances.push_back(*envMapLumIntegral * 0.25F);
    }
    for (auto const &light : distantLights) {
        auto const index{static_cast<std::uint32_t>(lights.distantLights.size())};
        lights.distantLights.push_back(light->getImpl());
        auto const slot{
            addSlot({.type = LightType::Distant, .index = index}, light->estimatePower(sceneRadius))
        };
        if (slot != invalidSlot)
            irradiances.push_back(luminance(light->getIrradiance()));
    }

    slots.firstBoundedSlot = static_cast<std::uint32_t>(slots.handles.size());
    for (auto const &point : points) {
        auto const index{static_cast<std::uint32_t>(lights.points.size())};
        auto const impl{point->getImpl()};
        lights.points.push_back(impl);
        addBoundedSlot(
            {.type = LightType::Point, .index = index},
            {
                .bounds = {.lower = impl.position, .upper = impl.position},
                .normalBounds = {},
                .power = point->estimatePower(),
            }
        );
    }

    // Assign slots to primitives that are lights, in Context ID order. An emitter past
    // the cap stays reachable by BSDF sampling, where MIS weights it one.
    for (auto const &primitive : contextPrimitives) {
        if (!canSample(*primitive))
            continue;

        auto const index = context.getIndex<Primitive>(primitive->getContextId());
        lights.primVolumeScales[index] = computeVolumeScale(primitive->getTransform());
        slots.primSlots[index] = addBoundedSlot(
            {.type = LightType::Primitive, .index = index}, makeLightBounds(*primitive)
        );
    }

    // Report lights past the cap.
    if (numDropped > 0)
        LogWarn(
            "LightSamplerData: {} lights exceed the limit of {} and cannot be sampled directly",
            numDropped, maxSlots
        );

    // Build the distribution over the assigned slots.
    slots.cdf = buildLightCDF(powers);
    slots.bins.resize(slots.cdf.size());
    buildAliasTable(slots.cdf, slots.bins);

    slots.infLightIrradiance =
        static_cast<float>(std::accumulate(irradiances.begin(), irradiances.end(), 0.0));
    slots.infLightCDF = buildLightCDF(irradiances);
    slots.infLightBins.resize(slots.infLightCDF.size());
    buildAliasTable(slots.infLightCDF, slots.infLightBins);

    if (slots.infLightIrradiance == 0.0F ||
        std::ranges::any_of(boundedLights, [](auto const &light) { return light.power > 0.0F; }))
        slots.tree = buildLightTree(boundedLights);
}

void LightSamplerData::clear() noexcept {
    lights.points.clear();
    lights.distantLights.clear();
    lights.primVolumeScales.clear();
    lights.types = 0;
    slots.handles.clear();
    slots.cdf.clear();
    slots.bins.clear();
    slots.primSlots.clear();
    slots.envMapSlot = invalidSlot;
    slots.firstBoundedSlot = 0;
    slots.tree.nodes.clear();
    slots.tree.parents.clear();
    slots.tree.leaves.clear();
    slots.infLightIrradiance = 0.0F;
    slots.infLightCDF.clear();
    slots.infLightBins.clear();
}

LightTypeMask LightSamplerData::computeLightTypes(Context const &context) {
    LightTypeMask types{};
    if (context.getActiveEnvMap())
        types |= lightTypeBit(LightType::EnvMap);
    if (!context.getObjects<DistantLight>().empty())
        types |= lightTypeBit(LightType::Distant);
    if (!context.getObjects<PointLight>().empty())
        types |= lightTypeBit(LightType::Point);
    if (std::ranges::any_of(context.getObjects<Primitive>(), [](auto const &primitive) {
        return canSample(*primitive);
    }))
        types |= lightTypeBit(LightType::Primitive);
    return types;
}

LightSampler LightSamplerData::getLightSampler(LightSamplerType type) const noexcept {
    LightSampler sampler{
        .lightTypes = lights.types,
        .handles = slots.handles.data(),
        .primSlots = slots.primSlots.data(),
        .envMapSlot = slots.envMapSlot,
        .type = type,
    };
    if (type == LightSamplerType::Power)
        sampler.storage = {
            .power = {
                .lights = {
                    .cdf = slots.cdf.data(),
                    .bins = slots.bins.data(),
                    .sum = slots.cdf.empty() ? 0.0F : slots.cdf.back(),
                    .numLights = static_cast<std::uint32_t>(slots.handles.size()),
                },
            },
        };
    else
        sampler.storage = {
            .tree = {
                .infLights =
                    {
                        .cdf = slots.infLightCDF.data(),
                        .bins = slots.infLightBins.data(),
                        .sum = slots.infLightCDF.empty() ? 0.0F : slots.infLightCDF.back(),
                        .numLights = slots.firstBoundedSlot,
                    },
                .infLightIrradiance = slots.infLightIrradiance,
                .boundedLights = {
                    .nodes = slots.tree.nodes.data(),
                    .parents = slots.tree.parents.data(),
                    .leaves = slots.tree.leaves.data(),
                    .numNodes = static_cast<std::uint32_t>(slots.tree.nodes.size()),
                    .numLights = static_cast<std::uint32_t>(slots.tree.leaves.size()),
                },
            },
        };
    return sampler;
}
} // namespace flux
