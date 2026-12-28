#pragma once

#include <cstdint>

#include "flux/Core/Math.h"
#include "flux/Core/Object.h"
#include "flux/Optix/DeviceBuffer.h"
#include "flux/Optix/OptixDeviceSession.h"

namespace flux {
/// \brief Tracks which pixels of an image still receive samples.
///
/// A retired pixel stays retired until \c activateAll.
///
/// \pre The primary context of the session is current for every member function, the constructor,
/// and the destructor.
class OptixActivePixels final : private Noncopyable {
public:
    /// \pre \p session outlives the object.
    OptixActivePixels(OptixDeviceSession const &session, Vec2u resolution);

    void activateAll();

    /// \brief Retires each converged pixel that has no unconverged neighbor, and returns how many
    /// pixels stay active.
    ///
    /// \see isPixelConverged
    [[nodiscard]] std::uint64_t
    retireConverged(Spectrum const *classAColor, Spectrum const *classBColor, float noiseThreshold);

    /// \brief Returns the linear indices of the pixels that the last retirement left active.
    [[nodiscard]] std::uint32_t const *getIndices() const noexcept { return indices_.data(); }

private:
    OptixDeviceSession const &session_;
    Vec2u resolution_;

    /// A flag for each pixel, which is nonzero while the pixel is active.
    DeviceBuffer<std::uint8_t> mask_{session_.getStream(), session_.getMemoryPool()};

    /// A flag for each pixel, which is nonzero if the last retirement found it active but not
    /// converged. The retirement kept these pixels and their active neighbors in \c mask_.
    DeviceBuffer<std::uint8_t> unconverged_{session_.getStream(), session_.getMemoryPool()};

    /// The linear indices of the pixels that the last retirement kept in \c mask_, and their count.
    /// \c activateAll leaves both as they are.
    DeviceBuffer<std::uint32_t> indices_{session_.getStream(), session_.getMemoryPool()};
    DeviceBuffer<std::uint32_t> count_{session_.getStream(), session_.getMemoryPool()};
};
} // namespace flux
