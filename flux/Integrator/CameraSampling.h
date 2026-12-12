#pragma once

#include <cstdint>

#include "flux/Core/RayFootprint.h"
#include "flux/Sampling/SamplerImpl.h"
#include "flux/Scene/CameraImpl.h"

namespace flux {
/// \brief Camera ray with the sampler advanced past pixel and lens sampling.
struct CameraRaySample {
    Ray ray;
    PackedRayFootprint footprint;
    Sampler::Impl sampler;
};

[[nodiscard]] KIRA_HOST_DEVICE inline CameraRaySample sampleCameraRay(
    Camera::Impl const &camera, Sampler::Impl sampler, Vec2u const &pixel,
    std::uint64_t sampleIndex, Vec2u const &resolution, std::uint64_t targetSamples
) noexcept {
    sampler.startPixelSample(pixel, sampleIndex, resolution, targetSamples);
    auto const offset = sampler.get2D(SampleUse::Pixel, 0);
    auto const raster = Vec2f{
        static_cast<float>(pixel.x()) + offset.x(), static_cast<float>(pixel.y()) + offset.y()
    };
    auto const ray = camera.generateRay(raster, sampler.get2D(SampleUse::Lens, 0), resolution);
    return {
        .ray = ray,
        .footprint = PackedRayFootprint::pack(camera.getRayFootprint(ray.direction, resolution)),
        .sampler = sampler,
    };
}
} // namespace flux
