#pragma once

#include <optix_types.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include "flux/Core/Object.h"
#include "flux/Sampling/Sampler.h"
#include "flux/Scene/Geometry.h"
#include "flux/Scene/LightSampler.h"
#include "flux/Shading/BSDF.h"
#include "flux/Shading/EDF.h"

namespace flux {
class Context;

/// Register budget the megakernel module is compiled against. Also bounds how many threads the
/// device keeps resident, which is what sizes a persistent launch.
inline constexpr unsigned int megakernelMaxRegisterCount = 160;

enum class OptixRaygen { Path, Guide };

/// \brief The entry point and specialization of an OptiX ray generation module.
struct OptixMegaKernelModuleSpec {
    SamplerType samplerType;
    LightSamplerType lightSamplerType;
    BSDFTypeMask bsdfTypes;
    EDFTypeMask edfTypes;
    bool shaderReorder;
    bool canSuspend;
    bool hasEnvMap;
    bool isEnvMapOnly{};
    bool hasDistantLights;
    std::uint32_t chunkSize;
    OptixRaygen raygen{OptixRaygen::Path};

    [[nodiscard]] bool operator==(OptixMegaKernelModuleSpec const &) const = default;
};

/// \brief Owns the megakernel module and its program groups.
///
/// The module borrows its OptiX device context, which must outlive it.
class OptixMegaKernelModule final : private Noncopyable {
public:
    /// \brief Builds the module from the OptiX IR \p ir, specialized by \p spec.
    ///
    /// The module must provide the ray generation program of \p spec and the miss program.
    OptixMegaKernelModule(
        OptixDeviceContext deviceContext, std::span<char const> ir, OptixMegaKernelModuleSpec spec
    );

    /// \brief Returns the specialization required by \p context.
    ///
    /// The active integrator and sampler must be present. Only BSDFs and EDFs referenced
    /// by visible primitives contribute to the specialization.
    [[nodiscard]] static OptixMegaKernelModuleSpec makeSpec(Context const &context);

    ~OptixMegaKernelModule();

    [[nodiscard]] OptixMegaKernelModuleSpec const &getSpec() const noexcept { return spec_; }

    /// \brief Returns every group of the module.
    [[nodiscard]] std::span<OptixProgramGroup const> getProgramGroups() const noexcept {
        return programs_;
    }

    [[nodiscard]] OptixProgramGroup getRaygenProgram() const noexcept {
        return programs_[raygenProgram];
    }

    [[nodiscard]] OptixProgramGroup getMissProgram() const noexcept {
        return programs_[missProgram];
    }

    [[nodiscard]] OptixProgramGroup getHitgroupProgram(GeometryType geometry) const noexcept {
        return programs_[hitgroupPrograms + static_cast<std::size_t>(geometry)];
    }

private:
    static constexpr std::size_t raygenProgram = 0;
    static constexpr std::size_t missProgram = raygenProgram + 1;
    static constexpr std::size_t hitgroupPrograms = missProgram + 1;
    static constexpr std::size_t numPrograms =
        hitgroupPrograms + static_cast<std::size_t>(GeometryType::Count);

    struct EmptyState {};

    OptixMegaKernelModule(
        EmptyState, OptixDeviceContext deviceContext, OptixMegaKernelModuleSpec spec
    ) noexcept;

    void buildModule(std::span<char const> ir);
    void buildProgramGroups();

    OptixDeviceContext deviceContext_;
    OptixMegaKernelModuleSpec spec_;
    OptixModule module_{};
    std::array<OptixProgramGroup, numPrograms> programs_{};
};
} // namespace flux
