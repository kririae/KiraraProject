#include "flux/Optix/OptixRaygenIR.h"

#include "flux/Optix/OptixDeviceSession.h"
#include "flux/Optix/OptixGuideRaygenIRFiles.inc"
#include "flux/Optix/OptixPathRaygenIRFiles.inc"
#include "flux/Optix/OptixPathRaygenRayQueryIRFiles.inc"
#include "kira/Anyhow.h"

namespace flux {
std::span<char const> getOptixPathRaygenIR() noexcept {
    return optixPathRaygenIRFiles.front().second;
}

std::span<char const> getOptixPathRaygenRayQueryIR(OptixDeviceSession const &session) {
    if (!session.supportsRayQueryInRaygen())
        throw kira::Anyhow("OptiX: this session does not support inline ray queries in raygen");
    return optixPathRaygenRayQueryIRFiles.front().second;
}

std::span<char const> getOptixGuideRaygenIR() noexcept {
    return optixGuideRaygenIRFiles.front().second;
}
} // namespace flux
