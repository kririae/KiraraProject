#include "flux/FLux/FLuxCLI.h"

#include <argparse/argparse.hpp>
#include <filesystem>
#include <string>
#include <utility>

#include "kira/Anyhow.h"
#include "kira/Logger.h"

namespace flux {
FLuxCLIOptions parseFLuxCLI(int argc, char **argv) {
    argparse::ArgumentParser program{"flux", std::string{}, argparse::default_arguments::help};
    program.add_argument("scene").help("TOML scene file").required();
    program.add_argument("-o", "--output").help("write the color image to this EXR file");
    program.add_argument("--backend").help("render with 'optix' or 'embree'");
    program.add_argument("--spp").scan<'u', std::uint32_t>().help("override samples per pixel");
    program.add_argument("--log-level")
        .metavar("LEVEL")
        .help(
            "show logs at this level or higher: 'trace', 'debug', 'info', 'warning', or 'error'; "
            "default: 'warning'"
        );
    program.add_argument("--ray-query")
        .flag()
        .help("use inline ray queries for OptiX path and shadow rays (default: optixTraverse)");
    program.add_argument("--wavefront")
        .flag()
        .help("group OptiX surface hits by shader when multiple shader slots are available");
    program.add_argument("--wavefront-capacity")
        .scan<'u', std::uint32_t>()
        .help("maximum suspended paths per table with --wavefront");
    program.add_argument("--launch-waves")
        .scan<'g', double>()
        .help(
            "OptiX megakernel threads as a multiple of the estimated resident thread count; "
            "lanes claim the rest, default: 2"
        );
    program.add_argument("--chunk-size")
        .scan<'u', std::uint32_t>()
        .help("maximum number of consecutive camera paths an OptiX thread claims at once");
    program.add_argument("--warmup")
        .scan<'u', std::uint32_t>()
        .help("discarded warm-up renders before timed trials, default: 0");
    program.add_argument("--trials")
        .scan<'u', std::uint32_t>()
        .help("timed renders to run and log, default: 1");
    program.add_argument("--noise-threshold")
        .scan<'g', float>()
        .help("adaptive sampling noise threshold. Zero disables adaptive sampling.");
    program.add_argument("--min-samples")
        .scan<'u', std::uint32_t>()
        .help("minimum samples per pixel before adaptive sampling evaluates convergence");
    program.add_argument("--log-file").help("also append logs to this file");
    program.parse_args(argc, argv);

    FLuxCLIOptions options;
    options.scenePath = program.get<std::string>("scene");
    if (auto output = program.present<std::string>("--output"))
        options.outputPath = std::filesystem::path{std::move(*output)};
    if (auto path = program.present<std::string>("--log-file"))
        options.logFilePath = std::filesystem::path{std::move(*path)};
    options.samplesPerPixel = program.present<std::uint32_t>("--spp");

    if (auto waves = program.present<double>("--launch-waves")) {
        if (!(*waves > 0.0))
            throw kira::Anyhow("--launch-waves must be greater than zero");
        options.launchWaves = waves;
    }

    options.chunkSize = program.present<std::uint32_t>("--chunk-size");

    if (auto warmup = program.present<std::uint32_t>("--warmup"))
        options.warmupRuns = *warmup;

    if (auto trials = program.present<std::uint32_t>("--trials")) {
        if (*trials == 0)
            throw kira::Anyhow("--trials must be at least 1");
        options.trialCount = *trials;
    }

    if (auto threshold = program.present<float>("--noise-threshold")) {
        auto const candidate = AdaptiveSamplingSpec{.noiseThreshold = *threshold};
        if (!candidate.isValid())
            throw kira::Anyhow("--noise-threshold must be nonnegative");
        options.adaptiveSampling.noiseThreshold = *threshold;
    }

    if (auto minSamples = program.present<std::uint32_t>("--min-samples")) {
        auto const candidate = AdaptiveSamplingSpec{.minSamples = *minSamples};
        if (!candidate.isValid())
            throw kira::Anyhow(
                "--min-samples must be at least {}", AdaptiveSamplingSpec::minSupportedSamples
            );
        options.adaptiveSampling.minSamples = *minSamples;
    }

    if (auto backend = program.present<std::string>("--backend")) {
        if (*backend == "optix")
            options.backend = RenderBackend::Optix;
        else if (*backend == "embree")
            options.backend = RenderBackend::Embree;
        else
            throw kira::Anyhow("backend must be 'optix' or 'embree', got '{}'", *backend);
    }

    options.useRayQuery = program.get<bool>("--ray-query");
    if (options.useRayQuery && options.backend != RenderBackend::Optix)
        throw kira::Anyhow("--ray-query requires the OptiX backend");

    options.useWavefront = program.get<bool>("--wavefront");
    if (options.useWavefront && options.backend != RenderBackend::Optix)
        throw kira::Anyhow("--wavefront requires the OptiX backend");

    if (auto capacity{program.present<std::uint32_t>("--wavefront-capacity")}) {
        if (!options.useWavefront)
            throw kira::Anyhow("--wavefront-capacity requires --wavefront");
        if (*capacity == 0)
            throw kira::Anyhow("--wavefront-capacity must be greater than zero");
        options.wavefrontCapacity = capacity;
    }

    if (auto level = program.present<std::string>("--log-level")) {
        if (*level == "trace")
            options.logLevel = spdlog::level::trace;
        else if (*level == "debug")
            options.logLevel = spdlog::level::debug;
        else if (*level == "info")
            options.logLevel = spdlog::level::info;
        else if (*level == "warning")
            options.logLevel = spdlog::level::warn;
        else if (*level == "error")
            options.logLevel = spdlog::level::err;
        else
            throw kira::Anyhow(
                "log level must be 'trace', 'debug', 'info', 'warning', or 'error', got '{}'",
                *level
            );
    }

    return options;
}

void configureLogging(FLuxCLIOptions const &options) {
    if (options.logFilePath) {
        auto const &path = *options.logFilePath;
        if (auto const &parent = path.parent_path(); !parent.empty()) {
            std::error_code error;
            std::filesystem::create_directories(parent, error);
            if (error)
                throw kira::Anyhow(
                    "failed to create log directory '{}': {}", parent.string(), error.message()
                );
        }
    }

    kira::LoggerBuilder builder{"flux"};
    (void)builder.filter_level(options.logLevel);
    if (options.logFilePath)
        (void)builder.to_file(*options.logFilePath);
    auto logger = builder.init();
    logger->flush_on(spdlog::level::warn);
}
} // namespace flux
