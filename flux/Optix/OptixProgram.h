#pragma once

#include <cuda_runtime_api.h>
#include <optix_types.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "flux/Core/Object.h"
#include "flux/Optix/OptixMegaKernelModule.h"
#include "flux/Optix/OptixSbt.h"
#include "flux/Optix/OptixShaderModule.h"

namespace flux {
/// \brief Owns a linked OptiX pipeline and its shader binding table.
///
/// The device context and upload stream must outlive the program.
class OptixProgram final : private Noncopyable {
public:
    /// \brief Links the groups of the modules into a pipeline.
    ///
    /// The table uploads on the stream of \p deletionQueue.
    /// \param bsdfModules Surface shaders in slot order.
    /// \param edfModules Emission shaders in slot order after the surface shaders.
    /// \pre \p megaKernelModule, each of \p bsdfModules, and each of \p edfModules are not null.
    OptixProgram(
        OptixDeviceContext deviceContext, DeletionQueue &deletionQueue, cudaMemPool_t pool,
        std::shared_ptr<OptixMegaKernelModule const> megaKernelModule,
        std::vector<std::shared_ptr<OptixShaderModule const>> bsdfModules,
        std::vector<std::shared_ptr<OptixShaderModule const>> edfModules
    );

    ~OptixProgram();

    [[nodiscard]] auto const &getMegaKernelModuleSpec() const noexcept {
        return megaKernelModule_->getSpec();
    }

    /// \pre The upload of the binding table precedes the launch on \p stream.
    void launch(
        cudaStream_t stream, CUdeviceptr params, std::size_t paramsSize, std::uint32_t size
    ) const;

    /// \brief Returns the modules of the surface callables, in slot order.
    [[nodiscard]] auto const &getBSDFModules() const noexcept { return bsdfModules_; }

    /// \brief Returns the modules whose EDF callables the program links, in EDF slot order.
    [[nodiscard]] auto const &getEDFModules() const noexcept { return edfModules_; }

private:
    struct EmptyState {};

    OptixProgram(
        EmptyState, OptixDeviceContext deviceContext, DeletionQueue &deletionQueue,
        cudaMemPool_t pool, std::shared_ptr<OptixMegaKernelModule const> megaKernelModule,
        std::vector<std::shared_ptr<OptixShaderModule const>> bsdfModules,
        std::vector<std::shared_ptr<OptixShaderModule const>> edfModules
    ) noexcept;

    void buildPipeline();

    OptixDeviceContext deviceContext_;
    std::shared_ptr<OptixMegaKernelModule const> megaKernelModule_;
    std::vector<std::shared_ptr<OptixShaderModule const>> bsdfModules_;
    std::vector<std::shared_ptr<OptixShaderModule const>> edfModules_;
    OptixPipeline pipeline_{};
    OptixSbt sbt_;
};
} // namespace flux
