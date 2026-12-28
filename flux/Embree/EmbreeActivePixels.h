#pragma once

#include <cstdint>
#include <span>

#include "flux/Core/Math.h"
#include "flux/Core/Object.h"
#include "kira/SmallVector.h"

namespace flux {
/// \brief Tracks which pixels of an image still receive samples.
///
/// A retired pixel stays retired until \c activateAll.
class EmbreeActivePixels final : private Noncopyable {
public:
    explicit EmbreeActivePixels(Vec2u resolution);

    void activateAll();

    /// \brief Retires each converged pixel that has no unconverged neighbor, and returns how many
    /// pixels stay active.
    ///
    /// \see isPixelConverged
    [[nodiscard]] std::uint64_t
    retireConverged(Spectrum const *classAColor, Spectrum const *classBColor, float noiseThreshold);

    /// \brief Returns a flag for each pixel, which is nonzero while the pixel is active.
    [[nodiscard]] std::span<std::uint8_t const> getMask() const noexcept {
        return {mask_.data(), mask_.size()};
    }

private:
    Vec2u resolution_;
    kira::SmallVector<std::uint8_t, 0> mask_;
    kira::SmallVector<std::uint8_t, 0> unconverged_;
};
} // namespace flux
