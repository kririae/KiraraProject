#pragma once

#include "flux/Integrator/CameraSampling.h"
#include "flux/Optix/OptixLaunchParams.h"

extern "C" {
__constant__ flux::OptixLaunchParams optixLaunchParams{};
}

namespace {
[[nodiscard]] KIRA_DEVICE __forceinline__ flux::CameraRaySample
sampleCameraRay(std::uint32_t pathIndex) noexcept {
    auto const sample = optixLaunchParams.getLaunchSample(pathIndex);
    auto const resolution =
        flux::Vec2u{optixLaunchParams.film.width, optixLaunchParams.film.height};
    return flux::sampleCameraRay(
        optixLaunchParams.camera, optixLaunchParams.sampler, sample.pixel, sample.sampleIndex,
        resolution, optixLaunchParams.targetSamples
    );
}

/// \brief Returns false only when the lanes have claimed every camera path of the batch.
[[nodiscard]] KIRA_DEVICE __forceinline__ bool mayHaveCameraPath() noexcept {
    return *optixLaunchParams.nextCameraPath < optixLaunchParams.activePathCount;
}

/// \brief Claims the next camera path of the batch, or returns false when none is left.
[[nodiscard]] KIRA_DEVICE __forceinline__ bool claimCameraPath(std::uint32_t &pathIndex) noexcept {
    auto const ticket = atomicAdd(optixLaunchParams.nextCameraPath, 1ULL);
    if (ticket >= optixLaunchParams.activePathCount)
        return false;
    pathIndex = optixLaunchParams.getCameraPathIndex(static_cast<std::uint32_t>(ticket));
    return true;
}

} // namespace
