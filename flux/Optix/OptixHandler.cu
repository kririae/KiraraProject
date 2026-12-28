#include <cuda.h>
#include <cuda_runtime_api.h>
#include <optix_stubs.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cub/device/device_radix_sort.cuh>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "flux/Optix/DeletionQueue.h"
#include "flux/Optix/DeviceBuffer.h"
#include "flux/Optix/KernelUtils.cuh"
#include "flux/Optix/OptixAccumulationBufferPImpl.h"
#include "flux/Optix/OptixContext.h"
#include "flux/Optix/OptixDeviceSession.h"
#include "flux/Optix/OptixHandler.h"
#include "flux/Optix/OptixLaunchParams.h"
#include "flux/Optix/OptixMegaKernelModule.h"
#include "flux/Optix/OptixPathTable.h"
#include "flux/Optix/OptixProgram.h"
#include "flux/Optix/OptixUtils.h"
#include "flux/Sampling/Sampler.h"
#include "flux/Scene/Camera.h"
#include "flux/Scene/Context.h"
#include "flux/Scene/Film.h"
#include "kira/Anyhow.h"

namespace flux {
namespace {
[[nodiscard]] Ref<Context> requireContext(Ref<Context> context) {
    if (!context)
        throw std::invalid_argument("OptixHandler: context must not be null");
    return context;
}

struct InitializeSlots {
    std::uint32_t *slots;

    KIRA_DEVICE void operator()(std::size_t index) const noexcept {
        slots[index] = static_cast<std::uint32_t>(index);
    }
};
} // namespace

struct OptixHandler::pImpl final {
    pImpl(
        OptixDeviceSession const &session, Ref<Context> hostContext,
        std::span<char const> megaKernelIr
    );
    ~pImpl();

    /// \brief Updates the OptiX scene from the host \c Context.
    /// \pre The session's primary context is current.
    void sync();

    /// \brief Renders \p samples additional samples per active pixel from \p camera into \p buffer.
    ///
    /// \pre \p samples is nonzero.
    RenderStats
    render(Camera const &camera, OptixAccumulationBuffer::pImpl &buffer, std::uint32_t samples);

    void renderWavefront(OptixProgram const &program, OptixLaunchParams params);

    /// \brief Returns the stream shared by this backend's device resources.
    [[nodiscard]] cudaStream_t getStream() const noexcept { return session.getStream(); }

    /// \brief Returns how many threads to launch for \p workItemCount work items.
    [[nodiscard]] std::uint32_t getLaunchSize(std::uint32_t workItemCount) const noexcept {
        auto const scaled =
            static_cast<double>(session.getEstimatedResidentThreads()) * launchWaves;
        auto const threads = static_cast<std::uint32_t>(std::lround(std::max(scaled, 1.0)));
        return std::min(workItemCount, std::max(threads, 1U));
    }

    /// Host \c Context retained for the lifetime of the backend.
    Ref<Context> context;

    OptixDeviceSession const &session;

    /// Holds the session's context current while the members declared after it are constructed
    /// and destroyed, so their CUDA calls use that context. Empty whenever no \c pImpl
    /// constructor or destructor is running, so the current context never outlives a call.
    std::optional<CudaContextGuard> cudaContextGuard;

    /// Deletes objects once the stream no longer uses them. Destroyed after every member that uses
    /// it.
    DeletionQueue deletionQueue{getStream()};

    /// OptiX scene. After a failed sync it is valid only for destruction.
    OptixContext optixContext;

    /// Context version of the last successful sync, or nothing before the first.
    std::optional<std::uint64_t> syncedVersion;

    /// Active sampler, its sample offset, and the active integrator as of the last sync.
    Sampler::Impl sampler{};
    std::uint64_t sampleOffset{};
    PathIntegrator::Impl integrator;
    DeviceBuffer<OptixLaunchParams> launchParams{getStream(), session.getMemoryPool()};

    /// \brief Counts camera claim attempts after the initial lane assignment.
    DeviceBuffer<std::uint32_t> chunkCounter{getStream(), session.getMemoryPool()};
    CudaStreamTimer timer{getStream()};

    /// Threads to launch as a multiple of the estimated resident thread count.
    double launchWaves{2.0};

    std::uint32_t wavefrontCapacity{defaultWavefrontCapacity};
};

OptixHandler::pImpl::pImpl(
    OptixDeviceSession const &borrowedSession, Ref<Context> hostContext,
    std::span<char const> megaKernelIr
)
    : context(requireContext(std::move(hostContext))), session(borrowedSession),
      cudaContextGuard(std::in_place, session.getPrimaryContext()),
      optixContext(*context, session.get(), deletionQueue, session.getMemoryPool(), megaKernelIr) {
    chunkCounter.resize(1);
    sync();
    cudaContextGuard.reset();
}

OptixHandler::pImpl::~pImpl() {
    // Member destruction enqueues stream releases that need the session's context current. C++
    // destroys the members declared after cudaContextGuard first, then cudaContextGuard, which
    // pops.
    cudaContextGuard.emplace(session.getPrimaryContext(), std::nothrow);
}

void OptixHandler::pImpl::sync() {
    // An equal version means an equal scene, so the device state stands.
    auto const version = context->getVersion();
    if (syncedVersion == version)
        return;

    // Render does not touch the Context, so read what it needs here.
    auto const activeSampler = context->getActiveSampler();
    auto const activeIntegrator = context->getActiveIntegrator();
    if (!activeIntegrator)
        throw kira::Anyhow("OptixHandler: context has no active integrator");
    if (!activeSampler)
        throw kira::Anyhow("OptixHandler: context has no active sampler");
    sampler = activeSampler->getImpl();
    sampleOffset = activeSampler->getSampleOffset();
    integrator = activeIntegrator->getImpl();

    deletionQueue.deleteFinished();
    optixContext.sync();
    syncedVersion = version;
}

OptixHandler::OptixHandler(
    OptixDeviceSession const &session, Ref<Context> context, std::span<char const> megaKernelIr
)
    : pImpl_(std::make_unique<pImpl>(session, std::move(context), megaKernelIr)) {}

OptixHandler::~OptixHandler() = default;

void OptixHandler::sync() {
    CudaContextGuard const guard(pImpl_->session.getPrimaryContext());
    pImpl_->sync();
}

std::uint64_t OptixHandler::getSyncedVersion() const noexcept { return *pImpl_->syncedVersion; }

void OptixHandler::pImpl::renderWavefront(OptixProgram const &program, OptixLaunchParams params) {
    auto const stream{getStream()};
    auto const pool{session.getMemoryPool()};

    auto const capacity{std::min(params.activePathCount, wavefrontCapacity)};
    DeviceBuffer<unsigned long long> nextCameraPath{stream, pool};
    if (capacity < params.activePathCount) {
        // A lane can retire after any hit. Claim one path at a time so retirement
        // cannot discard the rest of a camera chunk.
        nextCameraPath.resize(1);
        nextCameraPath.zero();
        params.nextCameraPath = nextCameraPath.data();
        params.nextChunk = nullptr;
    } else {
        chunkCounter.zero();
    }

    auto const launch = [&](OptixPathTable &output, std::uint32_t workItems) {
        auto const width{getLaunchSize(workItems)};
        bool const drain{params.nextInputSlot && !params.nextCameraPath && width == workItems};
        params.suspendedPaths = drain ? OptixPathTable::Impl{} : output.getImpl();
        if (drain)
            params.outputKeys = nullptr;

        launchParams.copyFromHost({&params, 1}, deletionQueue);
        program.launch(stream, devicePointer(launchParams.data()), sizeof(params), width);
        if (drain)
            return 0U;

        // Retiring every lane takes a full table. Any other exit exhausts the camera
        // cursor, so a short output also bounds all subsequent waves.
        auto const count{output.getCount()};
        deletionQueue.deleteFinished();
        if (count < capacity)
            params.nextCameraPath = nullptr;
        return count;
    };

    // (1) Camera paths
    OptixPathTable first{stream, pool, capacity};
    auto const keyBits{params.scene.shaderBSDFSlotBits};
    DeviceBuffer<std::uint32_t> keys{stream, pool};
    if (keyBits != 0) {
        keys.resize(capacity);
        params.outputKeys = keys.data();
    }
    auto pending{launch(first, params.nextCameraPath ? capacity : params.chunkCount)};
    if (pending == 0)
        return;

    // (2) Storage for the remaining waves
    OptixPathTable second{stream, pool, pending};
    DeviceBuffer<unsigned long long> nextInputSlot{stream, pool};
    DeviceBuffer<std::uint32_t> slots{stream, pool};
    DeviceBuffer<std::uint32_t> order{stream, pool};
    DeviceBuffer<std::uint32_t> sortedKeys{stream, pool};
    DeviceBuffer<std::byte> scratch{stream, pool};
    nextInputSlot.resize(1);
    if (keyBits != 0) {
        slots.resize(pending);
        order.resize(pending);
        sortedKeys.resize(pending);
        launchLinearKernel(pending, InitializeSlots{slots.data()}, stream);
        params.inputOrder = order.data();
    }

    auto const sortKeys = [&] {
        if (keyBits == 0)
            return;
        launchCub(scratch, [&](void *storage, std::size_t &bytes) {
            return cub::DeviceRadixSort::SortPairs(
                storage, bytes, keys.data(), sortedKeys.data(), slots.data(), order.data(), pending,
                0, keyBits, stream
            );
        });
    };

    // (3) Resume
    params.nextChunk = nullptr;
    params.nextInputSlot = nextInputSlot.data();
    auto *input{&first};
    auto *output{&second};
    while (pending != 0) {
        sortKeys();
        nextInputSlot.zero();
        params.pathsToResume = input->getImpl();
        pending = launch(*output, pending);
        input->clear();
        std::swap(input, output);
    }
}

RenderStats OptixHandler::pImpl::render(
    Camera const &camera, OptixAccumulationBuffer::pImpl &buffer, std::uint32_t samples
) {
    if (&buffer.session != &session)
        throw std::invalid_argument("OptixHandler: buffer was built on another session");
    if (buffer.activePixelCount == 0)
        return {};

    std::uint64_t const pixelCount{buffer.getPixelCount()};
    constexpr auto maxPaths = std::numeric_limits<decltype(OptixLaunchParams::pathCount)>::max();
    if (pixelCount > maxPaths / samples)
        throw std::length_error("OptixHandler: render has more paths than the path index counts");

    CudaContextGuard const guard(session.getPrimaryContext());
    deletionQueue.deleteFinished();

    auto const &film = buffer.film;
    auto const guideBatchSize = static_cast<std::uint32_t>(
        film.getGuideSampleCount(buffer.samples + samples) -
        film.getGuideSampleCount(buffer.samples)
    );
    auto const *guides =
        film.hasGuides() && guideBatchSize > 0 ? &optixContext.getGuideProgram() : nullptr;

    timer.start();
    auto const batch = buffer.beginBatch(samples);

    auto const launch = [&](OptixProgram const &program, std::uint32_t batchSize) {
        auto const &spec = program.getMegaKernelModuleSpec();
        auto const pathCount = static_cast<std::uint32_t>(pixelCount * batchSize);
        auto const activePathCount = static_cast<std::uint32_t>(batch.activePixelCount * batchSize);
        std::uint32_t const chunkCount{
            batch.activePixels ? activePathCount : (pathCount - 1) / spec.chunkSize + 1
        };

        auto scene = optixContext.getImpl();
        scene.lightSampler.type = spec.lightSamplerType;
        scene.lightSampler.isEnvMapOnly = spec.isEnvMapOnly;

        auto launchIntegrator = integrator;
        if (spec.raygen == OptixRaygen::Path && !film.hasChannel<ColorChannel>())
            launchIntegrator.maxDepth = 0;

        auto const params = OptixLaunchParams{
            .callable = optixContext.getCallableLaunchParams(),
            .scene = scene,
            .camera = camera.getImpl(),
            .sampler = sampler,
            .integrator = launchIntegrator,
            .bsdfDispatcher = {.types = spec.bsdfTypes},
            .edfDispatcher = {.types = spec.edfTypes},
            .accumSamples = batch.accumSamples,
            .sampleOffset = sampleOffset,
            .targetSamples = buffer.targetSamples,
            .nextChunk = chunkCounter.data(),
            .classAColor = batch.classAColor,
            .activePixels = batch.activePixels,
            .film = batch.film,
            .activePixelCount = static_cast<std::uint32_t>(batch.activePixelCount),
            .activePathCount = activePathCount,
            .batchSize = batchSize,
            .pathCount = pathCount,
            .chunkSize = spec.chunkSize,
            .chunkCount = chunkCount,
            .shaderReorder = spec.shaderReorder,
            .canSuspend = spec.canSuspend,
            .hasEnvMap = spec.hasEnvMap,
        };

        if (params.canSuspend)
            return renderWavefront(program, params);

        chunkCounter.zero();
        launchParams.copyFromHost({&params, 1}, deletionQueue);
        program.launch(
            getStream(), devicePointer(launchParams.data()), sizeof(params),
            getLaunchSize(chunkCount)
        );
    };

    if (film.hasPathOutputs())
        launch(optixContext.getPathProgram(), samples);
    if (guides)
        launch(*guides, guideBatchSize);

    buffer.endBatch(batch);
    return {
        .paths = film.hasRenderOutputs() ? batch.activePixelCount * samples : 0U,
        .elapsed = timer.stop(),
    };
}

RenderStats
OptixHandler::render(Camera const &camera, OptixAccumulationBuffer &buffer, std::uint32_t samples) {
    if (samples == 0)
        return {};
    return pImpl_->render(camera, *buffer.pImpl_, samples);
}

void OptixHandler::setLaunchWaves(double waves) {
    if (!(waves > 0.0))
        throw kira::Anyhow("OptixHandler: launch waves must be positive, got {}", waves);
    pImpl_->launchWaves = waves;
}

void OptixHandler::setWavefrontCapacity(std::uint32_t capacity) {
    if (capacity == 0)
        throw std::invalid_argument("OptixHandler: wavefront capacity must be positive");
    pImpl_->wavefrontCapacity = capacity;
}

Ref<Context> OptixHandler::getContext() const { return pImpl_->context; }
} // namespace flux
