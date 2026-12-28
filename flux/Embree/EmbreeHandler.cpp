#include "flux/Embree/EmbreeHandler.h"

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>

#include "flux/Embree/EmbreeAccumulationBufferPImpl.h"
#include "flux/Embree/EmbreeContext.h"
#include "flux/Embree/EmbreeLaunchParams.h"
#include "flux/Embree/EmbreeMegaKernel.h"
#include "flux/Integrator/PathIntegrator.h"
#include "flux/Scene/Camera.h"
#include "flux/Scene/Context.h"
#include "kira/Anyhow.h"

namespace flux {
namespace {
[[nodiscard]] Ref<Context> requireContext(Ref<Context> context) {
    if (!context)
        throw std::invalid_argument("EmbreeHandler: context must not be null");
    return context;
}

void renderPixelRange(
    EmbreeLaunchParams const &params, std::span<std::uint8_t const> activeMask,
    tbb::blocked_range<std::size_t> const &range
) noexcept {
    auto const scope = embree::LaunchParamsScope{params};
    for (std::size_t index{range.begin()}; index != range.end(); ++index) {
        if (!activeMask.empty() && activeMask[index] == 0U)
            continue;
        embree::runMegaKernel(params, index);
    }
}
} // namespace

struct EmbreeHandler::pImpl final {
public:
    explicit pImpl(Ref<Context> hostContext)
        : context(requireContext(std::move(hostContext))), embreeContext(*context) {
        sync();
    }

    Ref<Context> context;

public:
    // Scene, as of the last sync.

    void sync() {
        // An equal version means an equal scene, so the Embree scene stands.
        auto const version = context->getVersion();
        if (syncedVersion == version)
            return;

        // Render does not touch the Context, so read what it needs here.
        auto const activeSampler = context->getActiveSampler();
        auto const activeIntegrator = context->getActiveIntegrator();
        if (!activeIntegrator)
            throw kira::Anyhow("EmbreeHandler: context has no active integrator");
        if (!activeSampler)
            throw kira::Anyhow("EmbreeHandler: context has no active sampler");
        sampler = activeSampler->getImpl();
        sampleOffset = activeSampler->getSampleOffset();
        integrator = activeIntegrator->getImpl();
        lightSamplerType = activeIntegrator->getLightSamplerType();

        embreeContext.sync();
        syncedVersion = version;
    }

    /// The Embree scene. After a failed sync it is valid only for destruction.
    EmbreeContext embreeContext;

    /// Context version of the last successful sync, or nothing before the first.
    std::optional<std::uint64_t> syncedVersion;

    Sampler::Impl sampler{};
    std::uint64_t sampleOffset{};
    PathIntegrator::Impl integrator;
    LightSamplerType lightSamplerType{};

public:
    // Rendering.

    /// \brief Renders \p samples additional samples per active pixel from \p camera into \p buffer.
    ///
    /// \pre \p samples is nonzero.
    RenderStats
    render(Camera const &camera, EmbreeAccumulationBuffer::pImpl &buffer, std::uint32_t samples);
};

EmbreeHandler::EmbreeHandler(Ref<Context> context)
    : pImpl_(std::make_unique<pImpl>(std::move(context))) {}

EmbreeHandler::~EmbreeHandler() = default;

void EmbreeHandler::sync() { pImpl_->sync(); }

RenderStats EmbreeHandler::pImpl::render(
    Camera const &camera, EmbreeAccumulationBuffer::pImpl &buffer, std::uint32_t samples
) {
    if (buffer.activePixelCount == 0)
        return {};

    auto const start = std::chrono::steady_clock::now();
    auto const batch = buffer.beginBatch(samples);

    auto scene = embreeContext.getImpl();
    scene.lightSampler.type = lightSamplerType;
    bool const usesAdaptive{buffer.activePixels.has_value()};
    auto const params = EmbreeLaunchParams{
        .scene = scene,
        .camera = camera.getImpl(),
        .sampler = sampler,
        .integrator = integrator,
        .accumSamples = batch.accumSamples,
        .sampleOffset = sampleOffset,
        .targetSamples = buffer.targetSamples,
        .film = buffer.film,
        .classAColor = usesAdaptive ? buffer.classAColor.data() : nullptr,
        .classBColor = usesAdaptive ? buffer.classBColor.data() : nullptr,
        .samplesPerPixel = samples,
    };

    bool const rendersPaths{params.film.hasRenderOutputs()};
    if (rendersPaths) {
        auto const activeMask =
            usesAdaptive ? buffer.activePixels->getMask() : std::span<std::uint8_t const>{};
        tbb::parallel_for(
            tbb::blocked_range<std::size_t>{0, static_cast<std::size_t>(buffer.getPixelCount())},
            [&](tbb::blocked_range<std::size_t> const &range) {
            renderPixelRange(params, activeMask, range);
        }
        );
    }

    buffer.endBatch(batch);
    return {
        .paths = rendersPaths ? batch.activePixelCount * samples : 0U,
        .elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start
        ),
    };
}

RenderStats EmbreeHandler::render(
    Camera const &camera, EmbreeAccumulationBuffer &buffer, std::uint32_t samples
) {
    if (samples == 0)
        return {};
    return pImpl_->render(camera, *buffer.pImpl_, samples);
}

Ref<Context> EmbreeHandler::getContext() const { return pImpl_->context; }
} // namespace flux
