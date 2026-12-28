#include "flux/Scene/LightTableData.h"

#include <algorithm>
#include <cstddef>

#include "flux/Core/Logging.h"
#include "flux/Scene/Context.h"
#include "flux/Scene/Geometry.h"
#include "flux/Scene/LightSampler.h"
#include "flux/Shading/EDF.h"

namespace flux {
std::unordered_set<std::size_t> getOneSidedLightGeometryIds(Context const &context) {
    std::unordered_set<std::size_t> ids;
    for (auto const &primitive : context.getObjects<Primitive>())
        if (primitive->isLight() && !primitive->getEDF()->isTwoSided())
            ids.insert(primitive->getGeometry()->getContextId());
    return ids;
}

void LightTableData::build(
    Context const &context, float sceneRadius, std::optional<float> envMapPower,
    std::uint32_t maxSlots
) {
    clear();

    // Bound the cap. A larger one would break the CDF precision.
    maxSlots = std::min(maxSlots, LightPowerDistribution::maxLightCount);

    // Size the arrays.
    auto const points{context.getObjects<PointLight>()};
    auto const distantLights{context.getObjects<DistantLight>()};
    auto const contextPrimitives = context.getObjects<Primitive>();
    auto const numPrimitives = context.getIndexLimit<Primitive>();
    lights.points.reserve(points.size());
    lights.distantLights.reserve(distantLights.size());
    auto const capacity{
        points.size() + distantLights.size() + numPrimitives + envMapPower.has_value()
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

    if (envMapPower)
        slots.envMapSlot = addSlot({.type = LightType::EnvMap, .index = 0}, *envMapPower);
    for (auto const &light : distantLights) {
        auto const index{static_cast<std::uint32_t>(lights.distantLights.size())};
        lights.distantLights.push_back(light->getImpl());
        addSlot({.type = LightType::Distant, .index = index}, light->estimatePower(sceneRadius));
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
        if (!primitive->isLight() || primitive->getVisibility() == RayVisibility::Camera)
            continue;

        auto const index = context.getIndex<Primitive>(primitive->getContextId());
        lights.primVolumeScales[index] = primitive->getVolumeScale();
        slots.primSlots[index] = addBoundedSlot(
            {.type = LightType::Primitive, .index = index},
            {
                .bounds = primitive->getWorldBounds(),
                .normalBounds = primitive->getWorldNormalBounds(),
                .power = primitive->estimatePower(),
                .twoSided = primitive->getEDF()->isTwoSided(),
            }
        );
    }

    // Report lights past the cap.
    if (numDropped > 0)
        LogWarn(
            "LightTableData: {} lights exceed the limit of {} and cannot be sampled directly",
            numDropped, maxSlots
        );

    // Build the distribution over the assigned slots.
    slots.cdf = buildLightPowerCDF(powers);
    slots.bins.resize(slots.cdf.size());
    buildAliasTable(slots.cdf, slots.bins);

    slots.tree = buildLightTree(boundedLights);
    std::vector<float> rootWeights(powers.begin(), powers.begin() + slots.firstBoundedSlot);
    if (!boundedLights.empty()) {
        double treePower = 0.0;
        for (auto const &light : boundedLights)
            treePower += light.power > 0.0F ? light.power : 0.0F;
        rootWeights.push_back(static_cast<float>(treePower));
    }
    slots.rootCDF = buildLightPowerCDF(rootWeights);
    slots.rootBins.resize(slots.rootCDF.size());
    buildAliasTable(slots.rootCDF, slots.rootBins);
}

void LightTableData::clear() noexcept {
    lights.points.clear();
    lights.distantLights.clear();
    lights.primVolumeScales.clear();
    slots.handles.clear();
    slots.cdf.clear();
    slots.bins.clear();
    slots.primSlots.clear();
    slots.envMapSlot = invalidSlot;
    slots.firstBoundedSlot = 0;
    slots.tree.nodes.clear();
    slots.tree.parents.clear();
    slots.tree.leaves.clear();
    slots.rootCDF.clear();
    slots.rootBins.clear();
}

LightSampler LightTableData::getLightSampler() const noexcept {
    return {
        .handles = slots.handles.data(),
        .primSlots = slots.primSlots.data(),
        .envMapSlot = slots.envMapSlot,
        .hasDistantLights = !lights.distantLights.empty(),
        .power =
            {
                .cdf = slots.cdf.data(),
                .bins = slots.bins.data(),
                .sum = slots.cdf.empty() ? 0.0F : slots.cdf.back(),
                .numLights = static_cast<std::uint32_t>(slots.handles.size()),
            },
        .root =
            {
                .cdf = slots.rootCDF.data(),
                .bins = slots.rootBins.data(),
                .sum = slots.rootCDF.empty() ? 0.0F : slots.rootCDF.back(),
                .numLights = static_cast<std::uint32_t>(slots.rootCDF.size()),
            },
        .tree =
            {
                .nodes = slots.tree.nodes.data(),
                .parents = slots.tree.parents.data(),
                .leaves = slots.tree.leaves.data(),
                .numNodes = static_cast<std::uint32_t>(slots.tree.nodes.size()),
                .numLights = static_cast<std::uint32_t>(slots.tree.leaves.size()),
            },
        .firstBoundedSlot = slots.firstBoundedSlot,
    };
}
} // namespace flux
