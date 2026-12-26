#include <cuda.h>
#include <cuda_runtime_api.h>
#include <optix_stubs.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <cuda/iterator>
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
#include "flux/Scene/AdaptiveSampling.h"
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

struct CombineAdaptiveColor {
    Spectrum *colors;
    Spectrum const *classAColor;
    Spectrum const *classBColor;
    std::uint32_t const *activePixels;

    KIRA_DEVICE void operator()(std::size_t index) const noexcept {
        std::size_t const pixelIndex{
            activePixels != nullptr ? static_cast<std::size_t>(activePixels[index]) : index
        };
        colors[pixelIndex] = classAColor[pixelIndex] + classBColor[pixelIndex];
    }
};

struct EvaluateAdaptiveVotes {
    Spectrum const *classAColor;
    Spectrum const *classBColor;
    std::uint8_t const *activeMask;
    std::uint8_t *votes;
    float noiseThreshold;

    KIRA_DEVICE void operator()(std::size_t index) const noexcept {
        bool const needsMore{
            activeMask[index] != 0U &&
            !isPixelConverged(classAColor[index], classBColor[index], noiseThreshold)
        };
        votes[index] = needsMore ? 1U : 0U;
    }
};

struct DilateAdaptiveMask {
    std::uint8_t const *votes;
    std::uint8_t *activeMask;
    std::uint32_t width;
    std::uint32_t height;

    [[nodiscard]] KIRA_DEVICE bool
    rowHasVote(std::uint32_t y, std::uint32_t minX, std::uint32_t maxX) const noexcept {
        std::uint8_t const *const row{votes + static_cast<std::size_t>(y) * width};
        for (std::uint32_t x{minX}; x <= maxX; ++x)
            if (row[x] != 0U)
                return true;
        return false;
    }

    [[nodiscard]] KIRA_DEVICE bool
    hasNeighborVote(std::uint32_t x, std::uint32_t y) const noexcept {
        std::uint32_t const minX{x > 0 ? x - 1 : 0U};
        std::uint32_t const maxX{x + 1 < width ? x + 1 : width - 1};
        std::uint32_t const minY{y > 0 ? y - 1 : 0U};
        std::uint32_t const maxY{y + 1 < height ? y + 1 : height - 1};
        for (std::uint32_t ny{minY}; ny <= maxY; ++ny)
            if (rowHasVote(ny, minX, maxX))
                return true;
        return false;
    }

    KIRA_DEVICE void operator()(std::size_t index) const noexcept {
        if (activeMask[index] == 0U)
            return;

        auto const x = static_cast<std::uint32_t>(index % width);
        auto const y = static_cast<std::uint32_t>(index / width);
        if (!hasNeighborVote(x, y))
            activeMask[index] = 0U;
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

    void renderWavefront(OptixLaunchParams params);

    /// \brief Evaluates convergence, updates the active mask and compacted list of \p buffer, and
    /// returns the remaining active pixel count.
    ///
    /// \pre The session's primary context is current.
    [[nodiscard]] std::uint64_t
    evaluateAdaptiveConvergence(OptixAccumulationBuffer::pImpl &buffer, std::uint64_t pixelCount);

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
    DeviceBuffer<std::byte> compactionScratch{getStream(), session.getMemoryPool()};
    CudaStreamTimer timer{getStream()};

    /// Threads to launch as a multiple of the estimated resident thread count.
    double launchWaves{2.0};

    std::uint32_t wavefrontCapacity{defaultWavefrontCapacity};

    /// Whether an exception has escaped \c sync or \c render. It is set once and never cleared.
    /// The scene may then be partly updated, so the handler does no later work.
    bool failed{};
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
    if (pImpl_->failed)
        return;
    try {
        CudaContextGuard const guard(pImpl_->session.getPrimaryContext());
        pImpl_->sync();
    } catch (...) {
        pImpl_->failed = true;
        throw;
    }
}

std::uint64_t OptixHandler::getSyncedVersion() const noexcept { return *pImpl_->syncedVersion; }

std::uint64_t OptixHandler::pImpl::evaluateAdaptiveConvergence(
    OptixAccumulationBuffer::pImpl &buffer, std::uint64_t pixelCount
) {
    launchLinearKernel(
        pixelCount,
        EvaluateAdaptiveVotes{
            .classAColor = buffer.classAColor.data(),
            .classBColor = buffer.classBColor.data(),
            .activeMask = buffer.activeMask.data(),
            .votes = buffer.votes.data(),
            .noiseThreshold = buffer.adaptiveSampling.noiseThreshold,
        },
        getStream()
    );

    launchLinearKernel(
        pixelCount,
        DilateAdaptiveMask{
            .votes = buffer.votes.data(),
            .activeMask = buffer.activeMask.data(),
            .width = buffer.film.width,
            .height = buffer.film.height,
        },
        getStream()
    );

    auto const pixelIndices = cuda::counting_iterator<std::uint32_t>{0U};
    auto const numItems = static_cast<std::int64_t>(pixelCount);
    std::size_t tempBytes{0};
    cudaCheck(
        cub::DeviceSelect::Flagged(
            nullptr, tempBytes, pixelIndices, buffer.activeMask.data(), buffer.activePixels.data(),
            buffer.activeCounter.data(), numItems, getStream()
        )
    );
    std::size_t const requiredBytes{std::max<std::size_t>(tempBytes, 1)};
    if (compactionScratch.size() < requiredBytes)
        compactionScratch.resize(requiredBytes);
    std::size_t scratchBytes{compactionScratch.size()};
    cudaCheck(
        cub::DeviceSelect::Flagged(
            compactionScratch.data(), scratchBytes, pixelIndices, buffer.activeMask.data(),
            buffer.activePixels.data(), buffer.activeCounter.data(), numItems, getStream()
        )
    );

    std::uint32_t activeCount{0};
    buffer.activeCounter.copyToHost({&activeCount, 1}, getStream());
    return activeCount;
}

void OptixHandler::pImpl::renderWavefront(OptixLaunchParams params) {
    auto const stream{getStream()};
    auto const pool{session.getMemoryPool()};
    auto const &program{optixContext.getPathProgram()};

    auto const capacity{std::min(params.activePathCount, wavefrontCapacity)};
    DeviceBuffer<unsigned long long> nextCameraPath{stream, pool};
    if (capacity < params.activePathCount) {
        // A lane can retire after any hit. Claim one path at a time so retirement
        // cannot discard the rest of a camera chunk.
        nextCameraPath.resize(1);
        nextCameraPath.zero();
        params.nextCameraPath = nextCameraPath.data();
        params.nextChunk = nullptr;
    }

    auto const launch = [&](OptixPathTable &output, std::uint32_t workItems) {
        auto const width{getLaunchSize(workItems)};
        auto &next{params.surfaceHits.next};
        bool const drain{
            params.surfaceHits.curr.nextTicket && !params.nextCameraPath && width == workItems
        };
        next.paths = drain ? OptixPathTable::Impl{} : output.getImpl();
        if (drain)
            next.sortKeys = nullptr;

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
        params.surfaceHits.next.sortKeys = keys.data();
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
        params.surfaceHits.curr.slots = order.data();
    }

    auto const sortKeys = [&] {
        if (keyBits == 0)
            return;
        std::size_t bytes{};
        cudaCheck(
            cub::DeviceRadixSort::SortPairs(
                nullptr, bytes, keys.data(), sortedKeys.data(), slots.data(), order.data(), pending,
                0, keyBits, stream
            )
        );
        auto const required{std::max<std::size_t>(bytes, 1)};
        if (scratch.size() < required)
            scratch.resize(required);
        auto available{scratch.size()};
        cudaCheck(
            cub::DeviceRadixSort::SortPairs(
                scratch.data(), available, keys.data(), sortedKeys.data(), slots.data(),
                order.data(), pending, 0, keyBits, stream
            )
        );
    };

    // (3) Resume
    params.nextChunk = nullptr;
    params.surfaceHits.curr.nextTicket = nextInputSlot.data();
    auto *input{&first};
    auto *output{&second};
    while (pending != 0) {
        sortKeys();
        nextInputSlot.zero();
        params.surfaceHits.curr.paths = input->getImpl();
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

    auto const &film = buffer.film;
    auto const cameraImpl = camera.getImpl();
    std::uint64_t const pixelCount{buffer.getPixelCount()};
    std::uint64_t const accumulatedSamples{buffer.samples};
    bool const usesAdaptive{buffer.usesAdaptiveSampling()};
    std::uint64_t const activeCount{buffer.activePixelCount};

    constexpr auto maxPaths = std::numeric_limits<decltype(OptixLaunchParams::pathCount)>::max();
    if (pixelCount > maxPaths / samples)
        throw std::length_error("OptixHandler: render has more paths than the path index counts");
    auto const pathCount = static_cast<std::uint32_t>(pixelCount * samples);
    auto const activePathCount = static_cast<std::uint32_t>(activeCount * samples);
    bool const compacted{usesAdaptive && activeCount < pixelCount};
    auto const &moduleSpec = optixContext.getMegaKernelModuleSpec();
    std::uint32_t const chunkSize{std::min(moduleSpec.chunkSize, pathCount)};
    std::uint32_t const chunkCount{compacted ? activePathCount : (pathCount - 1) / chunkSize + 1};

    CudaContextGuard const guard(session.getPrimaryContext());
    deletionQueue.deleteFinished();

    auto const *guides = film.hasGuides() ? &optixContext.getGuideProgram() : nullptr;

    timer.start();
    std::uint64_t const totalSamples{accumulatedSamples + samples};
    std::uint32_t const *const activePixels{compacted ? buffer.activePixels.data() : nullptr};
    auto const launchFilm = buffer.prepareFilm(totalSamples, activePixels);

    // The stream orders normalization, parameter upload, and OptiX work.
    chunkCounter.zero();
    auto scene = optixContext.getImpl();
    scene.table.bsdfDispatcher.types = moduleSpec.bsdfTypes;
    scene.table.edfDispatcher.types = moduleSpec.edfTypes;
    scene.lightSampler.type = moduleSpec.lightSamplerType;
    scene.lightSampler.isEnvMapOnly = moduleSpec.isEnvMapOnly;
    scene.lightSampler.hasEnvMap = moduleSpec.hasEnvMap;

    auto pathIntegrator = integrator;
    if (!film.hasChannel<ColorChannel>())
        pathIntegrator.maxDepth = 0;

    auto const params = OptixLaunchParams{
        .callable = optixContext.getCallableLaunchParams(),
        .scene = scene,
        .camera = cameraImpl,
        .sampler = sampler,
        .integrator = pathIntegrator,
        .guideMaxDepth = integrator.maxDepth,
        .accumulatedSamples = accumulatedSamples,
        .sampleOffset = sampleOffset,
        .targetSamples = buffer.targetSamples,
        .nextChunk = chunkCounter.data(),
        .classAColor = usesAdaptive ? buffer.classAColor.data() : nullptr,
        .activePixels = activePixels,
        .film = launchFilm,
        .activePixelCount = static_cast<std::uint32_t>(activeCount),
        .activePathCount = activePathCount,
        .batchSize = samples,
        .pathCount = pathCount,
        .chunkSize = moduleSpec.chunkSize,
        .chunkCount = chunkCount,
        .shaderReorder = moduleSpec.shaderReorder,
        .canSuspend = moduleSpec.canSuspend,
    };

    if (film.hasPathOutputs() && params.canSuspend)
        renderWavefront(params);

    bool const traceLocally{film.hasPathOutputs() && !params.canSuspend};
    if (traceLocally || guides) {
        launchParams.copyFromHost({&params, 1}, deletionQueue);
        auto const deviceParams = devicePointer(launchParams.data());
        if (traceLocally)
            optixContext.getPathProgram().launch(
                getStream(), deviceParams, sizeof(params), getLaunchSize(chunkCount)
            );
        if (guides)
            guides->launch(
                getStream(), deviceParams, sizeof(params), getLaunchSize(activePathCount)
            );
    }

    if (usesAdaptive) {
        launchLinearKernel(
            activeCount,
            CombineAdaptiveColor{
                .colors = film.channels.get<ColorChannel>().data,
                .classAColor = buffer.classAColor.data(),
                .classBColor = buffer.classBColor.data(),
                .activePixels = activePixels,
            },
            getStream()
        );
    }

    std::uint64_t nextActiveCount{activeCount};
    if (usesAdaptive && shouldEvaluateAdaptiveSampling(buffer.adaptiveSampling, totalSamples))
        nextActiveCount = evaluateAdaptiveConvergence(buffer, pixelCount);

    auto const elapsed = timer.stop();

    // Count the samples after all Film writes complete.
    buffer.samples = totalSamples;
    buffer.activePixelCount = nextActiveCount;
    return {
        .paths = film.hasRenderOutputs() ? activePathCount : 0U,
        .elapsed = elapsed,
    };
}

RenderStats
OptixHandler::render(Camera const &camera, OptixAccumulationBuffer &buffer, std::uint32_t samples) {
    if (pImpl_->failed || samples == 0)
        return {};
    try {
        return pImpl_->render(camera, *buffer.pImpl_, samples);
    } catch (...) {
        pImpl_->failed = true;
        throw;
    }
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

bool OptixHandler::hasFailed() const noexcept { return pImpl_->failed; }

Ref<Context> OptixHandler::getContext() const { return pImpl_->context; }
} // namespace flux
