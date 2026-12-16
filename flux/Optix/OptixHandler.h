#pragma once

#include <cstdint>
#include <memory>
#include <span>

#include "flux/Core/Object.h"
#include "flux/Core/RenderStats.h"
#include "flux/Optix/OptixMegaKernelIr.h"

namespace flux {
class Camera;
class Context;
class OptixDeviceSession;
class OptixAccumulationBuffer;

/// \brief Renders a host \c Context with OptiX on one CUDA device.
///
/// Public operations do not need a current CUDA context.
/// They leave the current CUDA context of the calling thread unchanged.
///
/// \par Failure
/// An exception that escapes \c sync or \c render makes the handler failed for good.
/// Rendering again takes a new handler, and a new session if CUDA failed.
///
/// \remark Calls to a handler do not overlap, unless a function states otherwise.
class OptixHandler final : private Noncopyable {
public:
    /// \brief Creates a handler and builds its OptiX scene.
    ///
    /// \p megaKernelIr is the OptiX IR of the megakernel, which must outlive the handler.
    ///
    /// \pre \p session outlives the handler.
    /// \pre \p context is not null.
    /// \throw kira::Anyhow If the context has no active integrator or sampler, or CUDA or OptiX
    /// fails.
    OptixHandler(
        OptixDeviceSession const &session, Ref<Context> context,
        std::span<char const> megaKernelIr = getOptixMegaKernelIr()
    );

    ~OptixHandler();

    /// \brief Updates the OptiX scene from the host \c Context.
    ///
    /// Does nothing if the context version has not changed since the last sync, or once the
    /// handler has failed.
    ///
    /// \throw kira::Anyhow If the context has no active integrator or sampler, or CUDA or OptiX
    /// fails.
    void sync();

    /// \brief Returns the version of the context that the OptiX scene holds.
    ///
    /// It may overlap a render.
    [[nodiscard]] std::uint64_t getSyncedVersion() const noexcept;

    /// \brief Renders \p samples additional samples per active pixel from \p camera into \p buffer.
    ///
    /// Waits until the samples are in \p buffer.
    ///
    /// If \p samples is 0, no active pixels remain, or the handler has failed, nothing runs and
    /// \p buffer keeps its samples.
    ///
    /// Renders the scene as of the last \c sync.
    /// The context may be edited and collected while it runs.
    ///
    /// The new samples continue the sample sequence of \p buffer.
    /// If \p buffer has no samples, its old pixel values do not affect the result.
    /// A buffer with no channels still counts its samples.
    /// When adaptive sampling runs on \p buffer, convergence is evaluated once after the batch
    /// whenever \c shouldEvaluateAdaptiveSampling holds.
    ///
    /// If \c render throws, \p buffer keeps its samples or has none.
    ///
    /// \pre \p buffer was built on the session of the handler.
    /// \throw std::length_error If the pixel count of \p buffer times \p samples is more
    /// than 2^32 - 1.
    /// \throw kira::Anyhow If CUDA or OptiX fails.
    /// \return The statistics of the batch. See \c RenderStats.
    RenderStats
    render(Camera const &camera, OptixAccumulationBuffer &buffer, std::uint32_t samples);

public:
    /// \brief Sets how many threads later launches use.
    ///
    /// \pre \p waves is positive.
    void setLaunchWaves(double waves);

    /// \brief Enables or disables regrouping surface hits by shader on later renders.
    ///
    /// Disabled by default. A batch that exceeds the path table capacity streams through
    /// the same tables across launches.
    void setWavefrontEnabled(bool enabled) noexcept;

    static constexpr std::uint32_t defaultWavefrontCapacity{1U << 22U};

    /// \brief Limits each wavefront table to \p capacity suspended paths on later renders.
    ///
    /// The batch can contain more paths. The limit does not enable regrouping.
    /// \pre \p capacity is positive.
    void setWavefrontCapacity(std::uint32_t capacity);

    /// \brief Returns whether an exception has escaped \c sync or \c render.
    ///
    /// Once true, it stays true.
    [[nodiscard]] bool hasFailed() const noexcept;

    [[nodiscard]] Ref<Context> getContext() const;

private:
    struct pImpl;
    std::unique_ptr<pImpl> pImpl_;
};
} // namespace flux
