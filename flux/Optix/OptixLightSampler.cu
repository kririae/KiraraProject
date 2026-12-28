#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numbers>
#include <optional>
#include <utility>

#include "flux/Core/HostBuffer.h"
#include "flux/Core/MathUtils.h"
#include "flux/Optix/KernelUtils.cuh"
#include "flux/Optix/OptixImageTexture.cuh"
#include "flux/Optix/OptixLightSampler.h"
#include "flux/Optix/OptixUtils.h"
#include "flux/Sampling/Distribution2D.h"
#include "flux/Scene/Context.h"
#include "flux/Shading/Texture.h"
#include "kira/SmallVector.h"

namespace flux {
namespace {
struct SampleEnvMapWeights {
    OptixImageTextureTable imageTextures;
    std::uint32_t textureIndex;
    Spectrum scale;
    float *weights;
    Vec2u extent;

    KIRA_DEVICE void operator()(std::size_t index) const noexcept {
        auto const x = static_cast<std::uint32_t>(index % extent.x());
        auto const y = static_cast<std::uint32_t>(index / extent.x());
        auto const uv = Vec2f{
            (static_cast<float>(x) + 0.5F) / static_cast<float>(extent.x()),
            1.0F - (static_cast<float>(y) + 0.5F) / static_cast<float>(extent.y()),
        };
        auto const value = imageTextures.evalPoint4f(textureIndex, make_float2(uv.x(), uv.y()));
        auto const radiance = Spectrum{value.x, value.y, value.z} * scale;
        auto const theta = std::numbers::pi_v<float> * (static_cast<float>(y) + 0.5F) /
                           static_cast<float>(extent.y());
        weights[index] = std::max(luminance(radiance), 0.0F) * std::sin(theta);
    }
};

} // namespace

void OptixLightSampler::sync(
    Context const &context, OptixImageTextureTable imageTextures, float sceneRadius
) {
    points_.clear();
    distantLights_.clear();
    primVolumeScales_.clear();
    envMap_.clear();
    handles_.clear();
    cdf_.clear();
    bins_.clear();
    primSlots_.clear();
    infLightCDF_.clear();
    infLightBins_.clear();
    treeNodes_.clear();
    treeParents_.clear();
    treeLeaves_.clear();

    auto const envMap = context.getActiveEnvMap();
    auto const image = envMap ? envMap->getTexture().dynamicCast<ImageTexture const>() : nullptr;
    std::optional<EnvMapKey> key;
    if (image)
        key = EnvMapKey{
            .imageId = image->getImageAsset()->getId(),
            .componentMapping = image->getComponentMapping(),
            .scale = image->getScale(),
            .bias = image->getBias(),
            .envMapScale = envMap->getScale(),
        };
    // Reset before building, so that the old and the new distribution never coexist in memory.
    if (envMapDistribution_ && envMapDistribution_->key != key)
        envMapDistribution_.reset();
    if (key && !envMapDistribution_)
        envMapDistribution_ = buildEnvMapDistribution(*image, *key, imageTextures);

    std::optional<float> envMapLumIntegral;
    if (envMap)
        envMapLumIntegral =
            uploadEnvMap(*envMap, envMapDistribution_ ? &*envMapDistribution_ : nullptr);

    table_.build(context, sceneRadius, envMapLumIntegral);
    distantLights_.copyFromHost(table_.lights.distantLights, deletionQueue_);
    points_.copyFromHost(table_.lights.points, deletionQueue_);
    primVolumeScales_.copyFromHost(table_.lights.primVolumeScales, deletionQueue_);
    handles_.copyFromHost(table_.slots.handles, deletionQueue_);
    cdf_.copyFromHost(table_.slots.cdf, deletionQueue_);
    bins_.copyFromHost(table_.slots.bins, deletionQueue_);
    primSlots_.copyFromHost(table_.slots.primSlots, deletionQueue_);
    infLightCDF_.copyFromHost(table_.slots.infLightCDF, deletionQueue_);
    infLightBins_.copyFromHost(table_.slots.infLightBins, deletionQueue_);
    treeNodes_.copyFromHost(table_.slots.tree.nodes, deletionQueue_);
    treeParents_.copyFromHost(table_.slots.tree.parents, deletionQueue_);
    treeLeaves_.copyFromHost(table_.slots.tree.leaves, deletionQueue_);
}

OptixLightSampler::EnvMapDistribution OptixLightSampler::buildEnvMapDistribution(
    ImageTexture const &image, EnvMapKey const &key, OptixImageTextureTable imageTextures
) const {
    auto const extent = image.getImageAsset()->getExtent();
    auto const numPixels = static_cast<std::size_t>(extent.x()) * extent.y();
    DeviceBuffer<float> weights(getStream(), pool_);
    weights.resize(numPixels);
    launchLinearKernel(
        numPixels,
        SampleEnvMapWeights{
            .imageTextures = imageTextures,
            .textureIndex = image.getImpl().storage.image.imageTextureIndex,
            .scale = key.envMapScale,
            .weights = weights.data(),
            .extent = extent,
        },
        getStream()
    );

    kira::SmallVector<float, 0> hostWeights;
    kira::SmallVector<float, 0> hostRows;
    hostWeights.resize_for_overwrite(numPixels);
    hostRows.resize_for_overwrite(extent.y());
    weights.copyToHost({hostWeights.data(), hostWeights.size()});

    auto distribution = EnvMapDistribution{
        .key = key,
        .extent = extent,
        .weightSum = buildCDF2D(
            extent, {hostWeights.data(), hostWeights.size()}, {hostRows.data(), hostRows.size()}
        ),
        .cdf = DeviceBuffer<float>(getStream(), pool_),
        .rows = DeviceBuffer<float>(getStream(), pool_),
        .searchBounds = DeviceBuffer<std::uint16_t>(getStream(), pool_),
    };
    if (distribution.weightSum > 0.0F) {
        auto const host = Distribution2D{
            .condCDF = hostWeights.data(),
            .rowCDF = hostRows.data(),
            .extent = extent,
        };
        auto bounds = host.buildSearchBounds();
        distribution.cdf = std::move(weights);
        distribution.cdf.copyFromHost(
            std::make_shared<HostBuffer<float>>(std::move(hostWeights)), deletionQueue_
        );
        distribution.rows.copyFromHost({hostRows.data(), hostRows.size()}, deletionQueue_);
        if (!bounds.empty())
            distribution.searchBounds.copyFromHost(
                std::make_shared<HostBuffer<std::uint16_t>>(std::move(bounds)), deletionQueue_
            );
    }
    return distribution;
}

float OptixLightSampler::uploadEnvMap(
    EnvMapLight const &envMap, EnvMapDistribution const *distribution
) {
    auto lumIntegral = 0.0F;
    auto view = Distribution2D{};
    if (distribution) {
        auto const numPixels =
            static_cast<std::size_t>(distribution->extent.x()) * distribution->extent.y();
        lumIntegral = distribution->weightSum * 2.0F * std::numbers::pi_v<float> *
                      std::numbers::pi_v<float> / static_cast<float>(numPixels);
        if (distribution->weightSum > 0.0F)
            view = {
                .condCDF = distribution->cdf.data(),
                .rowCDF = distribution->rows.data(),
                .extent = distribution->extent,
                .searchBounds = distribution->searchBounds.data(),
            };
    } else {
        auto const texture = envMap.getTexture()->getImpl();
        lumIntegral = 4.0F * std::numbers::pi_v<float> *
                      std::max(luminance(texture.storage.constant.value * envMap.getScale()), 0.0F);
    }

    auto const impl = envMap.getImpl(view);
    envMap_.copyFromHost({&impl, 1}, deletionQueue_);
    return lumIntegral;
}

LightTable OptixLightSampler::getLightTable() const noexcept {
    return {
        .points = points_.data(),
        .distantLights = distantLights_.data(),
        .primVolumeScales = primVolumeScales_.data(),
        .envMap = envMap_.data(),
    };
}

LightSampler OptixLightSampler::getImpl(LightSamplerType type) const noexcept {
    LightSampler sampler{
        .lightTypes = table_.lights.types,
        .handles = handles_.data(),
        .primSlots = primSlots_.data(),
        .envMapSlot = table_.slots.envMapSlot,
        .type = type,
    };
    if (type == LightSamplerType::Power)
        sampler.storage = {
            .power = {
                .lights = {
                    .cdf = cdf_.data(),
                    .bins = bins_.data(),
                    .sum = table_.slots.cdf.empty() ? 0.0F : table_.slots.cdf.back(),
                    .numLights = static_cast<std::uint32_t>(handles_.size()),
                },
            },
        };
    else
        sampler.storage = {
            .tree = {
                .infLights =
                    {
                        .cdf = infLightCDF_.data(),
                        .bins = infLightBins_.data(),
                        .sum = table_.slots.infLightCDF.empty() ? 0.0F
                                                                : table_.slots.infLightCDF.back(),
                        .numLights = table_.slots.firstBoundedSlot,
                    },
                .infLightIrradiance = table_.slots.infLightIrradiance,
                .boundedLights = {
                    .nodes = treeNodes_.data(),
                    .parents = treeParents_.data(),
                    .leaves = treeLeaves_.data(),
                    .numNodes = static_cast<std::uint32_t>(treeNodes_.size()),
                    .numLights = static_cast<std::uint32_t>(treeLeaves_.size()),
                },
            },
        };
    return sampler;
}
} // namespace flux
