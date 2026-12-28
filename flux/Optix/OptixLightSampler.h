#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

#include "flux/Core/Object.h"
#include "flux/Optix/CudaUtils.h"
#include "flux/Optix/DeletionQueue.h"
#include "flux/Optix/DeviceBuffer.h"
#include "flux/Optix/OptixImageTexture.h"
#include "flux/Scene/LightSampler.h"
#include "flux/Scene/LightSamplerData.h"

namespace flux {
class Context;

/// \brief Owns the light table and selection distributions used by OptiX.
class OptixLightSampler final : private Noncopyable, private CudaStreamMixin {
public:
    OptixLightSampler(DeletionQueue &deletionQueue, cudaMemPool_t pool) noexcept
        : CudaStreamMixin(deletionQueue.getStream()), deletionQueue_(deletionQueue), pool_(pool) {}

    /// \brief Brings the sampler up to date with the lights of \p context.
    ///
    /// \p imageTextures is read only during the call.
    /// \pre \p imageTextures holds the image textures of \p context at their indices.
    /// \throw kira::Anyhow If CUDA fails. Then the sampler is valid only for destruction.
    void sync(Context const &context, OptixImageTextureTable imageTextures, float sceneRadius);

    /// \brief Returns the sampler used for rendering.
    ///
    /// The result remains valid until the next \c sync.
    [[nodiscard]] LightSampler getImpl(LightSamplerType type) const noexcept;

    /// \brief Returns the lights that the sampler selects from.
    ///
    /// The result remains valid until the next \c sync.
    [[nodiscard]] LightTable getLightTable() const noexcept;

private:
    /// What the sampling distribution of an image environment map depends on. Equal keys give
    /// equal distributions.
    struct EnvMapKey {
        std::size_t imageId{};
        ImageComponentMapping componentMapping;
        Vec4f scale;
        Vec4f bias;
        Spectrum envMapScale;

        friend bool operator==(EnvMapKey const &, EnvMapKey const &) = default;
    };

    /// The sampling distribution of an image environment map, and what it was built for. The CDFs
    /// are empty when the weight sum is zero.
    struct EnvMapDistribution {
        EnvMapKey key;
        Vec2u extent;
        float weightSum{};
        DeviceBuffer<float> cdf;
        DeviceBuffer<float> rows;
        DeviceBuffer<std::uint16_t> searchBounds;
    };

    /// \brief Builds the sampling distribution of \p image for \p key.
    /// \pre \p key describes \p image.
    [[nodiscard]] EnvMapDistribution buildEnvMapDistribution(
        ImageTexture const &image, EnvMapKey const &key, OptixImageTextureTable imageTextures
    ) const;

    /// \brief Uploads the environment map light, and returns its luminance integral.
    /// \param distribution The distribution of the image of \p envMap, or null if it has a
    ///        constant texture.
    [[nodiscard]] float
    uploadEnvMap(EnvMapLight const &envMap, EnvMapDistribution const *distribution);

    DeletionQueue &deletionQueue_;
    cudaMemPool_t pool_;

    // Host light tables of the last sync.
    LightSamplerData table_;

    // Per-light data.
    DeviceBuffer<PointLight::Impl> points_{getStream(), pool_};
    DeviceBuffer<DistantLight::Impl> distantLights_{getStream(), pool_};
    DeviceBuffer<float> primVolumeScales_{getStream(), pool_};
    DeviceBuffer<EnvMapLight::Impl> envMap_{getStream(), pool_};

    // After each successful sync, set iff the active environment map has an image texture, and
    // then built for its key.
    std::optional<EnvMapDistribution> envMapDistribution_;

    // The selection distribution.
    DeviceBuffer<LightHandle> handles_{getStream(), pool_};
    DeviceBuffer<float> cdf_{getStream(), pool_};
    DeviceBuffer<AliasBin> bins_{getStream(), pool_};
    DeviceBuffer<std::uint32_t> primSlots_{getStream(), pool_};
    DeviceBuffer<float> infLightCDF_{getStream(), pool_};
    DeviceBuffer<AliasBin> infLightBins_{getStream(), pool_};
    DeviceBuffer<LightTreeNode> treeNodes_{getStream(), pool_};
    DeviceBuffer<std::uint32_t> treeParents_{getStream(), pool_};
    DeviceBuffer<std::uint32_t> treeLeaves_{getStream(), pool_};
};
} // namespace flux
