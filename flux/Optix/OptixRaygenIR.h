#pragma once

#include <span>

namespace flux {
class OptixDeviceSession;

/// \brief Returns the OptiX IR of the path raygen program.
[[nodiscard]] std::span<char const> getOptixPathRaygenIR() noexcept;

/// \brief Returns the OptiX IR of the path raygen program that traverses with inline ray queries.
/// \throw kira::Anyhow If the session cannot use ray queries in ray generation programs.
[[nodiscard]] std::span<char const> getOptixPathRaygenRayQueryIR(OptixDeviceSession const &session);

/// \brief Returns the OptiX IR of the guide raygen program.
[[nodiscard]] std::span<char const> getOptixGuideRaygenIR() noexcept;
} // namespace flux
