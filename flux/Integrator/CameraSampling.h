#pragma once

#include "flux/Core/RayFootprint.h"
#include "flux/Sampling/SamplerImpl.h"
#include "flux/Scene/CameraImpl.h"

namespace flux {
/// \brief A ray from the camera, with its footprint.
struct CameraRay {
    Ray ray;
    PackedRayFootprint footprint;
};

/// \brief Samples a ray through \p pixel.
///
/// \pre \p sampler has started a sample of \p pixel.
[[nodiscard]] KIRA_HOST_DEVICE inline CameraRay sampleCameraRay(
    Camera::Impl const &camera, Sampler::Impl &sampler, Vec2u const &pixel, Vec2u const &resolution
) noexcept {
    auto const uPixel = sampler.get2D(SampleUse::Pixel, 0);
    auto const uLens = sampler.get2D(SampleUse::Lens, 0);

    auto const raster = Vec2f{
        static_cast<float>(pixel.x()) + uPixel.x(), static_cast<float>(pixel.y()) + uPixel.y()
    };
    auto const ray = camera.generateRay(raster, uLens, resolution);
    auto const footprint = camera.getRayFootprint(ray.direction, resolution);

    return {.ray = ray, .footprint = PackedRayFootprint::pack(footprint)};
}
} // namespace flux
