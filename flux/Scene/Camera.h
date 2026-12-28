#pragma once

#include <type_traits>

#include "flux/Core/Math.h"
#include "flux/Core/Object.h"
#include "flux/Core/Ray.h"
#include "flux/Core/RayFootprint.h"
#include "flux/Sampling/Sampler.h"
#include "kira/Compiler.h"

namespace flux {
/// \brief Part of the camera's view that a film shows.
///
/// The edges are in normalized device coordinates of the view.
/// The vertical field of view and the aspect ratio of the film define that view.
/// +x points right and +y points up.
/// The default window shows the whole view.
struct ScreenWindow {
    float left{-1.0F};
    float right{1.0F};
    float bottom{-1.0F};
    float top{1.0F};

    [[nodiscard]] bool operator==(ScreenWindow const &) const = default;
};

/// \brief Perspective camera.
///
/// \par Properties
/// - \c position: optional Vec3f camera position, defaults to \f$(0,0,0)\f$.
/// - \c look_at: optional Vec3f target, defaults to \f$(0,0,-1)\f$.
/// - \c ref_up: optional Vec3f reference up, defaults to \f$(0,1,0)\f$.
/// - \c fov: optional float vertical field of view in degrees, defaults to 60.
/// - \c lens_radius: optional float lens radius, defaults to 0.
/// - \c focal_distance: optional float focus-plane distance, defaults to 0.
class Camera final : public Object {
public:
    struct Impl;

    /// \brief Creates a camera from \p properties.
    [[nodiscard]] static Ref<Camera> create(kira::Properties const &props = {});

    /// \brief Returns the camera position in world space.
    [[nodiscard]] Vec3f const &getPosition() const noexcept { return position_; }

    /// \brief Sets the camera position in world space.
    void setPosition(Vec3f const &position) noexcept { position_ = position; }

    /// \brief Returns the world-space point observed by the camera.
    [[nodiscard]] Vec3f const &getLookAt() const noexcept { return lookAt_; }

    /// \brief Sets the world-space point observed by the camera.
    void setLookAt(Vec3f const &lookAt) noexcept { lookAt_ = lookAt; }

    /// \brief Returns the reference up direction.
    [[nodiscard]] Vec3f const &getReferenceUp() const noexcept { return referenceUp_; }

    /// \brief Sets the reference up direction.
    void setReferenceUp(Vec3f const &referenceUp) noexcept { referenceUp_ = referenceUp; }

    /// \brief Returns the vertical field of view in degrees.
    [[nodiscard]] float getVerticalFieldOfView() const noexcept { return verticalFieldOfView_; }

    /// \brief Sets the vertical field of view in degrees.
    void setVerticalFieldOfView(float degrees) noexcept;

    /// \brief Returns the screen window.
    [[nodiscard]] ScreenWindow const &getScreenWindow() const noexcept { return screenWindow_; }

    /// \brief Sets the screen window.
    void setScreenWindow(ScreenWindow const &window) noexcept { screenWindow_ = window; }

    /// \brief Returns the lens radius in world-space units.
    [[nodiscard]] float getLensRadius() const noexcept { return lensRadius_; }

    /// \brief Sets the lens radius.
    void setLensRadius(float radius);

    /// \brief Returns the distance from the lens to the focus plane in world-space units.
    [[nodiscard]] float getFocalDistance() const noexcept { return focalDistance_; }

    /// \brief Sets the distance from the lens to the focus plane.
    void setFocalDistance(float distance);

    /// \brief Returns the ray generator for the camera's current state.
    [[nodiscard]] Impl getImpl() const noexcept;

private:
    explicit Camera(kira::Properties const &props);

    Vec3f position_{0.0F, 0.0F, 0.0F};
    Vec3f lookAt_{0.0F, 0.0F, -1.0F};
    Vec3f referenceUp_{0.0F, 1.0F, 0.0F};
    float verticalFieldOfView_{60.0F};
    ScreenWindow screenWindow_;
    float lensRadius_{};
    float focalDistance_{};
};

/// \brief The first ray of a path, with its footprint at the camera.
struct CameraRay {
    Ray ray;
    PackedRayFootprint footprint;
};

/// \brief Generates rays for a perspective camera.
struct Camera::Impl {
    /// Lens position in world space.
    Vec3f position{};

    /// Normalized viewing direction.
    Vec3f forward{};

    /// Normalized horizontal camera axis.
    Vec3f right{};

    /// Normalized vertical camera axis.
    Vec3f up{};

    /// Half-height of the image plane at unit distance.
    float halfHeight{};

    ScreenWindow screenWindow{};

    /// Radius of the thin lens, or zero for a pinhole camera.
    float lensRadius{};

    /// Distance from the lens center to the focus plane.
    float focalDistance{};

public:
    /// \brief Samples a ray through \p pixel, at the pixel and lens dimensions of \p sampler.
    ///
    /// \pre \p sampler has started a sample of \p pixel.
    /// \pre Both resolution components are nonzero, and \p pixel is in range.
    [[nodiscard]] KIRA_HOST_DEVICE inline CameraRay
    sampleRay(Sampler::Impl &sampler, Vec2u const &pixel, Vec2u const &resolution) const noexcept;

    /// \brief Generates the primary ray through \p rasterPosition.
    ///
    /// \param lensSample Uniform sample in \f$[0,1)^2\f$ used by the thin
    /// lens.
    /// \pre Both resolution components are nonzero, and \p rasterPosition is
    /// inside the image's half-open bounds.
    [[nodiscard]] KIRA_HOST_DEVICE inline Ray generateRay(
        Vec2f const &rasterPosition, Vec2f const &lensSample, Vec2u const &resolution
    ) const noexcept;

    /// \brief Returns the distance of world-space \p point from the lens along the viewing
    /// direction.
    [[nodiscard]] KIRA_HOST_DEVICE float getDepth(Vec3f const &point) const noexcept {
        return (point - position).dot(forward);
    }

    /// \brief Returns the initial footprint for normalized world-space \p direction.
    /// \pre \p resolution has a nonzero height.
    [[nodiscard]] KIRA_HOST_DEVICE inline RayFootprint
    getRayFootprint(Vec3f const &direction, Vec2u const &resolution) const noexcept;

    [[nodiscard]] bool operator==(Impl const &) const = default;
};

static_assert(std::is_standard_layout_v<Camera::Impl>);
static_assert(std::is_trivially_copyable_v<Camera::Impl>);
} // namespace flux
