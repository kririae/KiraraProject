#pragma once

#include <span>

namespace flux::test {
/// \brief Returns the OptiX IR compiled from OptixComputePipelineTests.cu.
[[nodiscard]] std::span<char const> getOptixComputePipelineTestIr() noexcept;
} // namespace flux::test
