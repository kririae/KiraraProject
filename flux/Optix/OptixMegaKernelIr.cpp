#include "flux/Optix/OptixMegaKernelIr.h"

#include "flux/Optix/OptixDeviceSession.h"
#include "flux/Optix/OptixGuideKernelIrFiles.inc"
#include "flux/Optix/OptixMegaKernelIrFiles.inc"
#include "flux/Optix/OptixRayQueryKernelIrFiles.inc"
#include "kira/Anyhow.h"

namespace flux {
std::span<char const> getOptixMegaKernelIr() noexcept {
    return optixMegaKernelIrFiles.front().second;
}

std::span<char const> getOptixRayQueryKernelIr(OptixDeviceSession const &session) {
    if (!session.supportsRayQueryInRaygen())
        throw kira::Anyhow("OptiX: this session does not support inline ray queries in raygen");
    return optixRayQueryKernelIrFiles.front().second;
}

std::span<char const> getOptixGuideKernelIr() noexcept {
    return optixGuideKernelIrFiles.front().second;
}
} // namespace flux
