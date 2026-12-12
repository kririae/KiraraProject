#include "flux/Optix/OptixMegaKernelIr.h"

#include "flux/Optix/OptixGuideKernelIrFiles.inc"
#include "flux/Optix/OptixMegaKernelIrFiles.inc"

namespace flux {
std::span<char const> getOptixMegaKernelIr() noexcept {
    return optixMegaKernelIrFiles.front().second;
}

std::span<char const> getOptixGuideKernelIr() noexcept {
    return optixGuideKernelIrFiles.front().second;
}
} // namespace flux
