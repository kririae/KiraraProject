#pragma once

#include <span>

namespace flux {
class OptixDeviceSession;

/// \brief Returns the OptiX IR of the megakernel that flux builds.
[[nodiscard]] std::span<char const> getOptixMegaKernelIr() noexcept;

/// \brief Returns the embedded path kernel that uses inline ray queries for \p session.
/// \throw kira::Anyhow If the session cannot use ray queries in ray generation programs.
[[nodiscard]] std::span<char const> getOptixRayQueryKernelIr(OptixDeviceSession const &session);

/// \brief Returns the OptiX IR for the denoising guide query.
[[nodiscard]] std::span<char const> getOptixGuideKernelIr() noexcept;
} // namespace flux
