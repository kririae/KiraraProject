#include "flux/Embree/EmbreeHandler.h"

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "flux/Embree/EmbreeAccumulationBufferPImpl.h"
#include "flux/Embree/EmbreeContext.h"
#include "flux/Embree/EmbreeLaunchParams.h"
#include "flux/Embree/EmbreeMegaKernel.h"
#include "flux/Integrator/PathIntegrator.h"
#include "flux/Scene/AdaptiveSampling.h"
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

[[nodiscard]] bool hasNeighborVote(
    std::span<std::uint8_t const> votes, std::size_t width, std::size_t height, std::size_t x,
    std::size_t y
) noexcept {
    std::size_t const minX{x > 0 ? x - 1 : std::size_t{0}};
    std::size_t const maxX{std::min(x + 1, width - 1)};
    std::size_t const minY{y > 0 ? y - 1 : std::size_t{0}};
    std::size_t const maxY{std::min(y + 1, height - 1)};
    for (std::size_t ny{minY}; ny <= maxY; ++ny) {
        std::span<std::uint8_t const> const row{votes.subspan(ny * width + minX, maxX - minX + 1)};
        if (std::ranges::any_of(row, [](std::uint8_t vote) { return vote != 0U; }))
            return true;
    }
    return false;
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

struct EmbreeHandler::pImpl {
    explicit pImpl(Ref<Context> hostContext)
        : context(requireContext(std::move(hostContext))), embreeContext(*context) {
        sync();
    }

    static void clearBuffer(EmbreeAccumulationBuffer::pImpl &buffer, bool usesAdaptive) {
        buffer.storage.forEach([](auto &channel) {
            using Channel = typename std::remove_reference_t<decltype(channel)>::ChannelType;
            std::ranges::fill(channel.values, Channel::getClearValue());
        });
        if (!usesAdaptive)
            return;

        std::ranges::fill(buffer.classAColor, Spectrum{});
        std::ranges::fill(buffer.classBColor, Spectrum{});
        std::ranges::fill(buffer.activeMask, std::uint8_t{1U});
    }

    static void evaluateVoteRange(
        EmbreeAccumulationBuffer::pImpl &buffer, tbb::blocked_range<std::size_t> const &range
    ) noexcept {
        for (std::size_t index{range.begin()}; index != range.end(); ++index) {
            bool const needsMore{
                buffer.activeMask[index] != 0U &&
                !isPixelConverged(
                    buffer.classAColor[index], buffer.classBColor[index],
                    buffer.adaptiveSampling.noiseThreshold
                )
            };
            buffer.votes[index] = needsMore ? std::uint8_t{1U} : std::uint8_t{0U};
        }
    }

    [[nodiscard]] static std::uint64_t dilateMaskRange(
        EmbreeAccumulationBuffer::pImpl &buffer, std::span<std::uint8_t const> votes,
        std::size_t width, std::size_t height, tbb::blocked_range<std::size_t> const &range,
        std::uint64_t activeCount
    ) noexcept {
        for (std::size_t index{range.begin()}; index != range.end(); ++index) {
            if (buffer.activeMask[index] == 0U)
                continue;
            bool const keep{hasNeighborVote(votes, width, height, index % width, index / width)};
            buffer.activeMask[index] = keep ? std::uint8_t{1U} : std::uint8_t{0U};
            activeCount += keep ? 1U : 0U;
        }
        return activeCount;
    }

    [[nodiscard]] static std::uint64_t
    evaluateAdaptiveConvergence(EmbreeAccumulationBuffer::pImpl &buffer) {
        auto const width = static_cast<std::size_t>(buffer.film.width);
        auto const height = static_cast<std::size_t>(buffer.film.height);
        std::size_t const pixelCount{width * height};

        tbb::parallel_for(
            tbb::blocked_range<std::size_t>{0, pixelCount},
            [&](tbb::blocked_range<std::size_t> const &range) { evaluateVoteRange(buffer, range); }
        );

        std::span<std::uint8_t const> const votes{buffer.votes.data(), buffer.votes.size()};
        return tbb::parallel_reduce(
            tbb::blocked_range<std::size_t>{0, pixelCount}, std::uint64_t{0},
            [&](tbb::blocked_range<std::size_t> const &range, std::uint64_t activeCount) {
            return dilateMaskRange(buffer, votes, width, height, range, activeCount);
        }, std::plus<>{}
        );
    }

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

    /// \brief Renders \p samples additional samples per active pixel from \p camera into \p buffer.
    ///
    /// \pre \p samples is nonzero.
    RenderStats
    render(Camera const &camera, EmbreeAccumulationBuffer::pImpl &buffer, std::uint32_t samples);

    Ref<Context> context;

    /// The Embree scene. After a failed sync it is valid only for destruction.
    EmbreeContext embreeContext;

    /// Context version of the last successful sync, or nothing before the first.
    std::optional<std::uint64_t> syncedVersion;

    Sampler::Impl sampler{};
    std::uint64_t sampleOffset{};
    PathIntegrator::Impl integrator;
    LightSamplerType lightSamplerType{};

    /// Whether an exception has escaped \c sync or \c render. It is set once and never cleared.
    /// The scene may then be partly updated, so the handler does no later work.
    bool failed{};
};

EmbreeHandler::EmbreeHandler(Ref<Context> context)
    : pImpl_(std::make_unique<pImpl>(std::move(context))) {}

EmbreeHandler::~EmbreeHandler() = default;

void EmbreeHandler::sync() {
    if (pImpl_->failed)
        return;
    try {
        pImpl_->sync();
    } catch (...) {
        pImpl_->failed = true;
        throw;
    }
}

RenderStats EmbreeHandler::pImpl::render(
    Camera const &camera, EmbreeAccumulationBuffer::pImpl &buffer, std::uint32_t samples
) {
    if (buffer.activePixelCount == 0)
        return {};

    std::uint64_t const pixelCount{buffer.getPixelCount()};
    std::uint64_t const accumulatedSamples{buffer.samples};
    bool const usesAdaptive{buffer.usesAdaptiveSampling()};
    std::uint64_t const activeCount{buffer.activePixelCount};

    auto scene = embreeContext.getImpl();
    scene.lightSampler.type = lightSamplerType;
    auto const params = EmbreeLaunchParams{
        .scene = scene,
        .camera = camera.getImpl(),
        .sampler = sampler,
        .integrator = integrator,
        .accumulatedSamples = accumulatedSamples,
        .sampleOffset = sampleOffset,
        .targetSamples = buffer.targetSamples,
        .film = buffer.film,
        .classAColor = usesAdaptive ? buffer.classAColor.data() : nullptr,
        .classBColor = usesAdaptive ? buffer.classBColor.data() : nullptr,
        .batchSize = samples,
    };

    // Discard the samples before starting work. The next render zeroes partial pixels after a
    // failure.
    buffer.reset();
    auto const start = std::chrono::steady_clock::now();

    if (accumulatedSamples == 0)
        clearBuffer(buffer, usesAdaptive);

    std::uint64_t renderedPaths{0};
    if (buffer.getSpec().channels != FilmChannels::None) {
        auto const activeMask =
            usesAdaptive
                ? std::span<std::uint8_t const>{buffer.activeMask.data(), buffer.activeMask.size()}
                : std::span<std::uint8_t const>{};
        tbb::parallel_for(
            tbb::blocked_range<std::size_t>{0, static_cast<std::size_t>(pixelCount)},
            [&](tbb::blocked_range<std::size_t> const &range) {
            renderPixelRange(params, activeMask, range);
        }
        );
        renderedPaths = activeCount * samples;
    }

    std::uint64_t const totalSamples{accumulatedSamples + samples};
    std::uint64_t nextActiveCount{activeCount};
    if (usesAdaptive && shouldEvaluateAdaptiveSampling(buffer.adaptiveSampling, totalSamples))
        nextActiveCount = evaluateAdaptiveConvergence(buffer);

    auto const elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - start
    );

    // Count the samples after all Film writes complete.
    buffer.samples = totalSamples;
    buffer.activePixelCount = nextActiveCount;
    return {
        .paths = renderedPaths,
        .elapsed = elapsed,
    };
}

RenderStats EmbreeHandler::render(
    Camera const &camera, EmbreeAccumulationBuffer &buffer, std::uint32_t samples
) {
    if (pImpl_->failed || samples == 0)
        return {};
    try {
        return pImpl_->render(camera, *buffer.pImpl_, samples);
    } catch (...) {
        pImpl_->failed = true;
        throw;
    }
}

bool EmbreeHandler::hasFailed() const noexcept { return pImpl_->failed; }

Ref<Context> EmbreeHandler::getContext() const { return pImpl_->context; }
} // namespace flux
