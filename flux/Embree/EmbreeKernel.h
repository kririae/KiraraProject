#pragma once

#include <cstddef>

namespace flux {
struct EmbreeLaunchParams;

namespace embree {
/// \brief Renders one batch of samples of one pixel.
///
/// The caller may invoke this function concurrently for distinct indices.
/// \pre \p params is bound to the current thread.
/// \pre \p pixelIndex is less than `params.film.width * params.film.height`.
void renderPixel(EmbreeLaunchParams const &params, std::size_t pixelIndex) noexcept;
} // namespace embree
} // namespace flux
