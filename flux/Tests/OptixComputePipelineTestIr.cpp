#include "OptixComputePipelineTestIr.h"

#include "flux/Tests/OptixComputePipelineIrFiles.inc"

namespace flux::test {
std::span<char const> getOptixComputePipelineTestIr() noexcept {
    return computePipelineIrFiles.front().second;
}
} // namespace flux::test
