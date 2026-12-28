#pragma once

#include <cuda_runtime_api.h>
#include <optix_types.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <type_traits>

#include "flux/Core/Object.h"
#include "flux/Core/Ray.h"
#include "flux/Optix/DeletionQueue.h"
#include "flux/Optix/OptixCallableLaunchParams.h"
#include "flux/Optix/OptixImageTexture.h"
#include "flux/Optix/OptixLightSampler.h"
#include "flux/Optix/OptixShaderBinding.h"
#include "flux/Scene/Geometry.h"
#include "flux/Scene/Primitive.h"
#include "flux/Scene/SceneTable.h"
#include "flux/Shading/Interaction.h"
#include "kira/Compiler.h"

namespace flux {
class Context;
class OptixHandler;
class OptixProgram;
struct OptixMegaKernelModuleSpec;

/// \brief Owns the OptiX scene built from a host \c Context.
class OptixContext final : private Noncopyable {
    friend class OptixHandler;

public:
    struct Impl;

    ~OptixContext();

private:
    /// \brief Creates an empty OptiX scene for \p context.
    ///
    /// The host \c Context, OptiX device context, pool, and deletion queue are borrowed from the
    /// owning handler and must outlive this object. All work runs on the stream of the deletion
    /// queue.
    OptixContext(
        Context &context, OptixDeviceContext deviceContext, DeletionQueue &deletionQueue,
        cudaMemPool_t memoryPool, std::span<char const> megaKernelIr
    );

    /// \brief Brings the OptiX scene up to date with the host \c Context.
    ///
    /// If sync throws, this context is valid only for destruction.
    /// \pre Launches that read this context run on the stream of the deletion queue.
    void sync();

    [[nodiscard]] OptixProgram const &getPathProgram() const noexcept;

    /// \brief Links the guide program on first use with the last synchronized shader slots.
    [[nodiscard]] OptixProgram const &getGuideProgram();

    [[nodiscard]] Impl getImpl() const noexcept;

    /// \brief Returns the part of the launch parameters that callables read.
    [[nodiscard]] OptixCallableLaunchParams getCallableLaunchParams() const noexcept;
    [[nodiscard]] OptixMegaKernelModuleSpec const &getMegaKernelModuleSpec() const noexcept;

    struct pImpl;
    std::unique_ptr<pImpl> pImpl_;
};

/// \brief OptiX scene used by device programs.
///
/// OptixContext keeps the referenced memory and handles valid for work queued on its stream
/// before its next sync.
struct OptixContext::Impl {
    struct Hit {
        PreliminaryIntersection preliminary;
        std::uint32_t primitiveIndex;
    };

    /// Top-level instance acceleration structure, or null when the scene has no instance.
    ///
    /// A traversal from a null handle misses
    /// (https://forums.developer.nvidia.com/t/how-to-use-optix-trace-a-child-instance/272378).
    OptixTraversableHandle traversable{};

    /// Instance index in the IAS of each primitive, by primitive index. A hole has
    /// no instance, and its entry is unused.
    std::uint32_t const *instanceIndices{};

    /// Scene tables in device memory.
    SceneTable table{};

    /// Shader binding of each BSDF, by BSDF index. An index without a live shader BSDF holds a
    /// zero binding.
    OptixShaderBinding const *shaderBSDFBindings{};

    /// Shader binding of each EDF, by EDF index. An index without a live shader EDF holds a zero
    /// binding.
    OptixShaderBinding const *shaderEDFBindings{};

    /// The number of bits that hold every shader slot, which is 0 for at most one slot.
    unsigned int shaderBSDFSlotBits{};

    LightSampler lightSampler{};

public:
    /// \brief Finds the closest surface hit for \p ray.
    ///
    /// Only instances whose visibility mask shares a bit with \p mask can be hit.
    /// A zero mask always misses.
    [[nodiscard]] KIRA_DEVICE bool
    intersect(Ray const &ray, Hit &hit, bool shaderReorder, unsigned int mask = 255) const noexcept;

    /// \brief Reconstructs a world-space interaction for an OptiX hit.
    ///
    /// \note The OptixContext variant of flux::optix::makeSurfaceInteraction
    [[nodiscard]] KIRA_DEVICE SurfaceInteraction
    makeSurfaceInteraction(Ray const &ray, Hit const &hit) const noexcept;

    /// \brief Returns the shader BSDF slot for the given BSDF index.
    [[nodiscard]] KIRA_DEVICE std::uint32_t
    getShaderBSDFSlot(std::uint32_t bsdfIndex) const noexcept;

    /// \brief Returns whether \p ray reaches its endpoint without obstruction.
    ///
    /// Only instances whose visibility mask shares a bit with \p mask can block \p ray. A zero
    /// \p mask visits no instance and returns true.
    [[nodiscard]] KIRA_DEVICE bool
    isVisible(Ray const &ray, unsigned int mask = 255) const noexcept;

    /// \brief Maps a geometry-space point through primitive \p primitiveIndex.
    [[nodiscard]] KIRA_DEVICE Vec3f
    transformPointToWorld(std::uint32_t primitiveIndex, Vec3f const &point) const noexcept;

    /// \brief Maps a world-space point to the geometry space of primitive \p primitiveIndex.
    [[nodiscard]] KIRA_DEVICE Vec3f
    transformPointToObject(std::uint32_t primitiveIndex, Vec3f const &point) const noexcept;

    /// \brief Maps a geometry-space normal through primitive \p primitiveIndex.
    [[nodiscard]] KIRA_DEVICE Vec3f
    transformNormalToWorld(std::uint32_t primitiveIndex, Vec3f const &normal) const noexcept;

    /// \brief Maps a world-space normal to the geometry space of primitive \p primitiveIndex.
    [[nodiscard]] KIRA_DEVICE Vec3f
    transformNormalToObject(std::uint32_t primitiveIndex, Vec3f const &normal) const noexcept;

    /// \brief Returns the \c DirectLightSample::pdf of \p isect from \p ctx.
    ///
    /// The PDF includes light selection.
    [[nodiscard]] KIRA_DEVICE float
    pdfDirectLight(LightSamplingContext const &ctx, SurfaceInteraction const &isect) const noexcept;
};

static_assert(std::is_standard_layout_v<OptixContext::Impl>);
static_assert(std::is_trivially_copyable_v<OptixContext::Impl>);

namespace optix {
/// OptiX scene used by device programs.
using Scene = ::flux::OptixContext::Impl;
} // namespace optix
} // namespace flux
