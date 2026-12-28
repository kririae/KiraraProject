#pragma once

#include "flux/Sampling/SamplerImpl.h"
#include "flux/Sampling/Warp.h"
#include "flux/Scene/Camera.h"

namespace flux {
KIRA_HOST_DEVICE inline RayFootprint
Camera::Impl::getRayFootprint(Vec3f const &direction, Vec2u const &resolution) const noexcept {
    auto const pixelWidth = (screenWindow.top - screenWindow.bottom) * 0.5F * halfHeight /
                            static_cast<float>(resolution.y());
    auto const pinhole = RayCone{
        .angle = 2.0F * direction.dot(forward) * pixelWidth,
        .width = 0.0F,
    };
    auto lens = RayCone{};
    if (lensRadius > 0.0F) {
        lens = {
            .angle = -direction.dot(forward) * lensRadius / focalDistance,
            .width = lensRadius,
        };
    }
    return {.cones = {pinhole, lens}};
}

KIRA_HOST_DEVICE inline Ray Camera::Impl::generateRay(
    Vec2f const &rasterPosition, Vec2f const &lensSample, Vec2u const &resolution
) const noexcept {
    auto const inverseWidth = 1.0F / static_cast<float>(resolution.x());
    auto const inverseHeight = 1.0F / static_cast<float>(resolution.y());
    auto const screenX = rasterPosition.x() * inverseWidth * 2.0F - 1.0F;
    auto const screenY = 1.0F - rasterPosition.y() * inverseHeight * 2.0F;
    auto const aspect = static_cast<float>(resolution.x()) * inverseHeight;
    auto const centerX = (screenWindow.left + screenWindow.right) * 0.5F;
    auto const centerY = (screenWindow.bottom + screenWindow.top) * 0.5F;
    auto const halfExtentX = (screenWindow.right - screenWindow.left) * 0.5F;
    auto const halfExtentY = (screenWindow.top - screenWindow.bottom) * 0.5F;
    auto const windowX = centerX + halfExtentX * screenX;
    auto const windowY = centerY + halfExtentY * screenY;
    auto const unnormalizedDirection =
        forward + right * (windowX * halfHeight * aspect) + up * (windowY * halfHeight);
    auto const directionLength = unnormalizedDirection.norm();
    auto const direction = unnormalizedDirection / directionLength;

    if (lensRadius == 0.0F)
        return {
            .origin = position,
            .direction = direction,
        };

    auto const diskSample = uniformSampleDisk(lensSample) * lensRadius;
    auto const lensPosition = position + right * diskSample.x() + up * diskSample.y();
    auto const focusPoint = position + direction * (focalDistance * directionLength);

    return {
        .origin = lensPosition,
        .direction = (focusPoint - lensPosition).normalize(),
    };
}

KIRA_HOST_DEVICE inline CameraRay Camera::Impl::sampleRay(
    Sampler::Impl &sampler, Vec2u const &pixel, Vec2u const &resolution
) const noexcept {
    auto const offset = sampler.get2D(SampleUse::Pixel, 0);
    auto const raster = Vec2f{
        static_cast<float>(pixel.x()) + offset.x(), static_cast<float>(pixel.y()) + offset.y()
    };
    auto const ray = generateRay(raster, sampler.get2D(SampleUse::Lens, 0), resolution);
    return {
        .ray = ray,
        .footprint = PackedRayFootprint::pack(getRayFootprint(ray.direction, resolution)),
    };
}
} // namespace flux
