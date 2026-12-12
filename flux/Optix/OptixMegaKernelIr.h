#pragma once

#include <span>

namespace flux {
/// \brief Returns the OptiX IR of the megakernel that flux builds.
[[nodiscard]] std::span<char const> getOptixMegaKernelIr() noexcept;

/// \brief Returns the OptiX IR for the denoising guide query.
[[nodiscard]] std::span<char const> getOptixGuideKernelIr() noexcept;
} // namespace flux
