#pragma once

#include <span>

namespace flux {
class OptixDeviceSession;

/// \brief Returns the OptiX IR of the megakernel that flux builds.
[[nodiscard]] std::span<char const> getOptixMegaKernelIR() noexcept;

/// \brief Returns the embedded path kernel that uses inline ray queries for \p session.
/// \throw kira::Anyhow If the session cannot use ray queries in ray generation programs.
[[nodiscard]] std::span<char const> getOptixRayQueryKernelIR(OptixDeviceSession const &session);

/// \brief Returns the OptiX IR for the denoising guide query.
[[nodiscard]] std::span<char const> getOptixGuideKernelIR() noexcept;
} // namespace flux
