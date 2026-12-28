#include "OptixComputePipelineTestIR.h"

#include "flux/Tests/OptixComputePipelineIRFiles.inc"

namespace flux::test {
std::span<char const> getOptixComputePipelineTestIR() noexcept {
    return computePipelineIRFiles.front().second;
}
} // namespace flux::test
