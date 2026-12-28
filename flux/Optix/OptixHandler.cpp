#include "flux/Optix/OptixHandler.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>

#include "flux/Optix/DeletionQueue.h"
#include "flux/Optix/DeviceBuffer.h"
#include "flux/Optix/OptixAccumulationBufferPImpl.h"
#include "flux/Optix/OptixContext.h"
#include "flux/Optix/OptixDeviceSession.h"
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
} // namespace

struct OptixHandler::pImpl final {
public:
    pImpl(
        OptixDeviceSession const &session, Ref<Context> hostContext,
        std::span<char const> megaKernelIr
    );
    ~pImpl();

    Ref<Context> context;
    OptixDeviceSession const &session;

    /// Holds the session's context current while the members declared after it are constructed
    /// and destroyed, so their CUDA calls use that context. Empty whenever no \c pImpl
    /// constructor or destructor is running, so the current context never outlives a call.
    std::optional<CudaContextGuard> cudaContextGuard;

    /// Destroyed after every member that uses it.
    DeletionQueue deletionQueue{session.getStream()};

public:
    // Scene, as of the last sync.

    /// \pre The session's primary context is current.
    void sync();

    OptixContext optixContext;
    std::optional<std::uint64_t> syncedVersion;
    Sampler::Impl sampler{};
    std::uint64_t sampleOffset{};
    PathIntegrator::Impl integrator;

public:
    // Rendering.

    /// \pre The session's primary context is current.
    /// \pre \p samples is nonzero.
    RenderStats
    render(Camera const &camera, OptixAccumulationBuffer::pImpl &buffer, std::uint32_t samples);

    /// \brief Traces each path of \p batch once with \p program.
    ///
    /// If paths cannot suspend, one launch traces all of them to their ends. Otherwise each launch
    /// collects the hits at which its paths suspend, and the next launch resumes them in shader
    /// order before it takes more camera paths. The last launch collects none.
    void launch(OptixProgram const &program, Camera const &camera, OptixBatchParams const &batch);

    /// \brief Returns the parameters of one launch, which resumes and suspends \p surfaceHits.
    [[nodiscard]] OptixLaunchParams makeLaunchParams(
        OptixProgram const &program, Camera const &camera, OptixBatchParams const &batch,
        unsigned long long *nextCameraPath, OptixLaunchParams::SurfaceHits const &surfaceHits
    ) const;

    /// \brief Returns how many lanes a launch gets, which is at most \p maxLanes.
    ///
    /// \pre \p maxLanes is positive.
    [[nodiscard]] std::uint32_t computeLaunchSize(std::uint32_t maxLanes) const noexcept;

    double launchWaves{2.0};
    std::uint32_t wavefrontCapacity{defaultWavefrontCapacity};
    CudaStreamTimer timer{session.getStream()};
};

OptixHandler::pImpl::pImpl(
    OptixDeviceSession const &borrowedSession, Ref<Context> hostContext,
    std::span<char const> megaKernelIr
)
    : context(requireContext(std::move(hostContext))), session(borrowedSession),
      cudaContextGuard(std::in_place, session.getPrimaryContext()),
      optixContext(*context, session.get(), deletionQueue, session.getMemoryPool(), megaKernelIr) {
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

RenderStats OptixHandler::pImpl::render(
    Camera const &camera, OptixAccumulationBuffer::pImpl &buffer, std::uint32_t samples
) {
    if (&buffer.session != &session)
        throw std::invalid_argument("OptixHandler: buffer was built on another session");
    if (buffer.activePixelCount == 0)
        return {};

    std::uint64_t const pixelCount{buffer.getPixelCount()};
    constexpr auto maxPaths = std::numeric_limits<std::uint32_t>::max();
    if (pixelCount > maxPaths / samples)
        throw std::length_error("OptixHandler: render has more paths than the path index counts");

    deletionQueue.deleteFinished();

    auto const &film = buffer.film;
    auto const guideSamples = static_cast<std::uint32_t>(
        film.getGuideSampleCount(buffer.samples + samples) -
        film.getGuideSampleCount(buffer.samples)
    );
    auto const *guides =
        film.hasGuides() && guideSamples > 0 ? &optixContext.getGuideProgram() : nullptr;

    timer.start();
    auto const batch = buffer.beginBatch(samples);

    if (film.hasPathOutputs())
        launch(optixContext.getPathProgram(), camera, batch);
    if (guides) {
        // The guides average only the first samples of a pixel, so their batch can be smaller.
        auto guideBatch = batch;
        guideBatch.samplesPerPixel = guideSamples;
        launch(*guides, camera, guideBatch);
    }

    buffer.endBatch(batch);
    return {
        .paths = film.hasRenderOutputs() ? batch.getPathCount() : 0U,
        .elapsed = timer.stop(),
    };
}

void OptixHandler::pImpl::launch(
    OptixProgram const &program, Camera const &camera, OptixBatchParams const &batch
) {
    auto const stream = session.getStream();
    auto const pool = session.getMemoryPool();

    DeviceBuffer<unsigned long long> nextCameraPath{stream, pool};
    nextCameraPath.resize(1);
    nextCameraPath.zero();

    // The stream runs each launch before the copy that replaces its parameters.
    DeviceBuffer<OptixLaunchParams> launchParams{stream, pool};
    auto const enqueue = [&](std::uint32_t lanes, OptixLaunchParams::SurfaceHits const &hits) {
        auto const params = makeLaunchParams(program, camera, batch, nextCameraPath.data(), hits);
        launchParams.copyFromHost({&params, 1}, deletionQueue);
        program.launch(stream, devicePointer(launchParams.data()), sizeof(params), lanes);
    };

    auto const pathCount = batch.getPathCount();
    if (!program.getMegaKernelModuleSpec().canSuspend) {
        enqueue(computeLaunchSize(pathCount), {});
        return;
    }

    auto const capacity = std::min(pathCount, wavefrontCapacity);
    OptixPathTable next{stream, pool, capacity};
    enqueue(computeLaunchSize(capacity), {.next = next.getImpl()});

    // A path suspends at most once per launch, so no later launch suspends more paths than the
    // first. The second table needs only this many slots.
    auto pending = next.getCount();
    OptixPathTable curr{stream, pool, pending};
    DeviceBuffer<unsigned long long> nextTicket{stream, pool};
    nextTicket.resize(1);
    auto const keyBits = optixContext.getImpl().shaderBSDFSlotBits;
    while (pending != 0) {
        deletionQueue.deleteFinished();
        std::swap(curr, next);
        next.clear();

        // Without key bits, all keys are equal, and the null slots keep the append order.
        DeviceBuffer<std::uint32_t> slots{stream, pool};
        if (keyBits != 0)
            slots = curr.argsort(pending, keyBits);
        nextTicket.zero();
        OptixLaunchParams::SurfaceHits hits{
            .curr = {curr.getImpl(), slots.data(), nextTicket.data()}
        };

        auto const lanes = computeLaunchSize(pending);
        // Only a full table can stop the lanes before the last camera path.
        bool const mayHaveCameraPaths{capacity < pathCount && pending == capacity};
        if (!mayHaveCameraPaths && lanes == pending) {
            // Each hit has a lane of its own. Without a next table, the path ends on that lane.
            enqueue(lanes, hits);
            return;
        }

        hits.next = next.getImpl();
        enqueue(lanes, hits);
        pending = next.getCount();
    }
}

OptixLaunchParams OptixHandler::pImpl::makeLaunchParams(
    OptixProgram const &program, Camera const &camera, OptixBatchParams const &batch,
    unsigned long long *nextCameraPath, OptixLaunchParams::SurfaceHits const &surfaceHits
) const {
    auto const &spec = program.getMegaKernelModuleSpec();

    // Without color, a path ends at its primary hit, which supplies the depth and the IDs. The
    // guide program still follows a path up to the depth limit.
    auto launchIntegrator = integrator;
    if (spec.raygen == OptixRaygen::Path && !batch.film.hasChannel<ColorChannel>())
        launchIntegrator.maxDepth = 0;

    return {
        .callable = optixContext.getCallableLaunchParams(),
        .scene = optixContext.getImpl(),
        .camera = camera.getImpl(),
        .sampler = sampler,
        .sampleOffset = sampleOffset,
        .integrator = launchIntegrator,
        .bsdfDispatcher = {.types = spec.bsdfTypes},
        .edfDispatcher = {.types = spec.edfTypes},
        .hasEnvMap = spec.hasEnvMap,
        .shaderReorder = spec.shaderReorder,
        .canSuspend = spec.canSuspend,
        .batch = batch,
        .nextCameraPath = nextCameraPath,
        .surfaceHits = surfaceHits,
    };
}

std::uint32_t OptixHandler::pImpl::computeLaunchSize(std::uint32_t maxLanes) const noexcept {
    auto const lanes = std::round(session.getEstimatedResidentThreads() * launchWaves);
    return static_cast<std::uint32_t>(std::clamp(lanes, 1.0, static_cast<double>(maxLanes)));
}

RenderStats
OptixHandler::render(Camera const &camera, OptixAccumulationBuffer &buffer, std::uint32_t samples) {
    if (samples == 0)
        return {};
    CudaContextGuard const guard(pImpl_->session.getPrimaryContext());
    return pImpl_->render(camera, *buffer.pImpl_, samples);
}

void OptixHandler::setLaunchWaves(double waves) {
    if (!(waves > 0.0))
        throw std::invalid_argument("OptixHandler: launch waves must be positive");
    pImpl_->launchWaves = waves;
}

void OptixHandler::setWavefrontCapacity(std::uint32_t capacity) {
    if (capacity == 0)
        throw std::invalid_argument("OptixHandler: wavefront capacity must be positive");
    pImpl_->wavefrontCapacity = capacity;
}

Ref<Context> OptixHandler::getContext() const { return pImpl_->context; }
} // namespace flux
