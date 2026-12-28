#include "flux/Optix/OptixMegaKernelIR.h"

#include "flux/Optix/OptixDeviceSession.h"
#include "flux/Optix/OptixGuideKernelIRFiles.inc"
#include "flux/Optix/OptixMegaKernelIRFiles.inc"
#include "flux/Optix/OptixRayQueryKernelIRFiles.inc"
#include "kira/Anyhow.h"

namespace flux {
std::span<char const> getOptixMegaKernelIR() noexcept {
    return optixMegaKernelIRFiles.front().second;
}

std::span<char const> getOptixRayQueryKernelIR(OptixDeviceSession const &session) {
    if (!session.supportsRayQueryInRaygen())
        throw kira::Anyhow("OptiX: this session does not support inline ray queries in raygen");
    return optixRayQueryKernelIRFiles.front().second;
}

std::span<char const> getOptixGuideKernelIR() noexcept {
    return optixGuideKernelIRFiles.front().second;
}
} // namespace flux
