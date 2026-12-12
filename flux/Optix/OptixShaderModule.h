#pragma once

#include <optix_types.h>

#include <span>

#include "flux/Core/Object.h"

namespace flux {
/// \brief Owns a shader module and its callable program groups.
///
/// The module borrows its OptiX device context, which must outlive it.
class OptixShaderModule final : private Noncopyable {
public:
    /// \brief Builds the module from \p ir, which \c OptixShaderCompiler::compile returns.
    ///
    /// \throw std::invalid_argument If \p deviceContext is null.
    /// \throw kira::Anyhow If OptiX rejects \p ir.
    OptixShaderModule(OptixDeviceContext deviceContext, std::span<char const> ir);

    ~OptixShaderModule();

    [[nodiscard]] OptixProgramGroup getBSDFProgramGroup() const noexcept { return bsdfProgram_; }

    [[nodiscard]] OptixProgramGroup getEDFProgramGroup() const noexcept { return edfProgram_; }

    [[nodiscard]] OptixProgramGroup getGuideProgramGroup() const noexcept { return guideProgram_; }

private:
    struct EmptyState {};

    explicit OptixShaderModule(EmptyState) noexcept {}

    OptixModule module_{};
    OptixProgramGroup bsdfProgram_{};
    OptixProgramGroup edfProgram_{};
    OptixProgramGroup guideProgram_{};
};
} // namespace flux
