#pragma once

#include "flux/Integrator/CameraSampling.h"
#include "flux/Optix/OptixLaunchParams.h"

extern "C" {
__constant__ flux::OptixLaunchParams optixLaunchParams{};
}

namespace {
/// \brief Starts \p sampler for path \p pathIndex, and samples the camera ray of the path.
[[nodiscard]] KIRA_DEVICE __forceinline__ flux::CameraRay
sampleCameraRay(std::uint32_t pathIndex, flux::Sampler::Impl &sampler) noexcept {
    auto const &params{optixLaunchParams};
    auto const sample{params.getLaunchSample(pathIndex)};
    flux::Vec2u const resolution{params.film.width, params.film.height};

    sampler = params.sampler;
    sampler.startPixelSample(sample.pixel, sample.sampleIndex, resolution, params.targetSamples);

    return flux::sampleCameraRay(params.camera, sampler, sample.pixel, resolution);
}
} // namespace
