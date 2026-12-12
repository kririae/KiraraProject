#pragma once

#include "flux/Integrator/CameraSampling.h"
#include "flux/Optix/OptixLaunchParams.h"

extern "C" {
__constant__ flux::OptixLaunchParams optixLaunchParams{};
}

namespace {
[[nodiscard]] KIRA_DEVICE __forceinline__ flux::CameraRaySample
sampleCameraRay(std::uint32_t index) noexcept {
    auto const sample = optixLaunchParams.getLaunchSample(index);
    auto const resolution =
        flux::Vec2u{optixLaunchParams.film.width, optixLaunchParams.film.height};
    return flux::sampleCameraRay(
        optixLaunchParams.camera, optixLaunchParams.sampler, sample.pixel, sample.sampleIndex,
        resolution, optixLaunchParams.targetSamples
    );
}

} // namespace
