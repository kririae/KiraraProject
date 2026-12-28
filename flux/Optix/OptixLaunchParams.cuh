#pragma once

#include "flux/Optix/OptixLaunchParams.h"
#include "flux/Scene/CameraImpl.h"

extern "C" {
__constant__ flux::OptixLaunchParams optixLaunchParams{};
}

namespace {
/// \brief Returns the \p State of the path at \p pathIndex before its first traversal.
template <typename State>
[[nodiscard]] KIRA_DEVICE __forceinline__ State startPath(std::uint32_t pathIndex) noexcept {
    auto const &batch = optixLaunchParams.batch;
    auto const sample = optixLaunchParams.getPathSample(pathIndex);
    auto const resolution = flux::Vec2u{batch.film.width, batch.film.height};
    auto sampler = optixLaunchParams.sampler;
    sampler.startPixelSample(sample.pixel, sample.sampleIndex, resolution, batch.targetSamples);
    auto const cameraRay = optixLaunchParams.camera.sampleRay(sampler, sample.pixel, resolution);
    return State::fromCameraRay(cameraRay, sampler);
}

/// \brief Returns false only when the lanes have claimed every camera path of the batch.
[[nodiscard]] KIRA_DEVICE __forceinline__ bool mayHaveCameraPath() noexcept {
    return *optixLaunchParams.nextCameraPath < optixLaunchParams.batch.getPathCount();
}

/// \brief Claims the next camera path of the batch, or returns false when none is left.
[[nodiscard]] KIRA_DEVICE __forceinline__ bool claimCameraPath(std::uint32_t &pathIndex) noexcept {
    auto const ticket = atomicAdd(optixLaunchParams.nextCameraPath, 1ULL);
    if (ticket >= optixLaunchParams.batch.getPathCount())
        return false;
    pathIndex = optixLaunchParams.getCameraPathIndex(static_cast<std::uint32_t>(ticket));
    return true;
}

} // namespace
