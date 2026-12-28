#include "flux/Optix/OptixSbt.h"

#include <optix_stubs.h>

#include <vector>

#include "flux/Optix/CudaUtils.h"
#include "flux/Optix/OptixMegaKernelModule.h"
#include "flux/Optix/OptixUtils.h"

namespace flux {
void OptixSbt::build(
    OptixMegaKernelModule const &module, std::span<OptixProgramGroup const> callables
) {
    auto const numCallables = callables.size();
    std::vector<Record> records(callablesRecords + numCallables);
    optixCheck(optixSbtRecordPackHeader(module.getRaygenProgram(), &records[raygenRecord]));
    optixCheck(optixSbtRecordPackHeader(module.getMissProgram(), &records[missRecord]));

    for (std::size_t bsdf = 0; bsdf < numBSDFTypes; ++bsdf) {
        auto const bsdfType = static_cast<BSDFType>(bsdf);
        for (std::size_t geometry = 0; geometry < numGeometryTypes; ++geometry) {
            auto const geometryType = static_cast<GeometryType>(geometry);
            auto &record =
                records[hitgroupRecords + getHitgroupRecordIndex(bsdfType, geometryType)];
            optixCheck(optixSbtRecordPackHeader(module.getHitgroupProgram(geometryType), &record));
        }
    }

    for (std::size_t slot = 0; slot < numCallables; ++slot)
        optixCheck(optixSbtRecordPackHeader(callables[slot], &records[callablesRecords + slot]));

    records_.copyFromHost(records, deletionQueue_);

    table_ = {
        .raygenRecord = devicePointer(records_.data() + raygenRecord),
        .exceptionRecord = 0,
        .missRecordBase = devicePointer(records_.data() + missRecord),
        .missRecordStrideInBytes = sizeof(Record),
        .missRecordCount = 1,
        .hitgroupRecordBase = devicePointer(records_.data() + hitgroupRecords),
        .hitgroupRecordStrideInBytes = sizeof(Record),
        .hitgroupRecordCount = static_cast<unsigned int>(numHitgroupRecords),
        .callablesRecordBase =
            numCallables == 0 ? 0 : devicePointer(records_.data() + callablesRecords),
        .callablesRecordStrideInBytes = sizeof(Record),
        .callablesRecordCount = static_cast<unsigned int>(numCallables),
    };
}
} // namespace flux
