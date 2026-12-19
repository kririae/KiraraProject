#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <string>
#include <vector>

#include "flux/Core/Logging.h"
#include "flux/FLux/FLuxCLI.h"
#include "kira/Anyhow.h"
#include "kira/detail/Logger.h"

namespace {
[[nodiscard]] flux::FLuxCLIOptions parse(std::initializer_list<char const *> arguments) {
    std::vector<std::string> storage;
    storage.reserve(arguments.size());
    for (auto const *argument : arguments)
        storage.emplace_back(argument);

    std::vector<char *> argv;
    argv.reserve(storage.size());
    for (auto &argument : storage)
        argv.push_back(argument.data());
    return flux::parseFLuxCLI(static_cast<int>(argv.size()), argv.data());
}
} // namespace

TEST(FLuxCLITests, UsesStableDefaults) {
    auto const options = parse({"flux", "scene.toml"});

    EXPECT_EQ(options.scenePath, "scene.toml");
    EXPECT_FALSE(options.outputPath);
    EXPECT_FALSE(options.logFilePath);
    EXPECT_FALSE(options.samplesPerPixel);
    EXPECT_EQ(options.warmupRuns, 0U);
    EXPECT_EQ(options.trialCount, 1U);
    EXPECT_EQ(options.adaptiveSampling, flux::AdaptiveSamplingSpec{});
    EXPECT_EQ(options.backend, flux::RenderBackend::Optix);
    EXPECT_FALSE(options.useRayQuery);
    EXPECT_FALSE(options.useWavefront);
    EXPECT_FALSE(options.wavefrontCapacity);
    EXPECT_EQ(options.logLevel, spdlog::level::warn);
}

TEST(FLuxCLITests, ParsesRenderOverrides) {
    auto const options = parse({
        "flux",
        "scene.toml",
        "--output",
        "images/result.exr",
        "--backend",
        "embree",
        "--spp",
        "16",
        "--noise-threshold",
        "0.125",
        "--min-samples",
        "4",
        "--log-level",
        "debug",
        "--log-file",
        "logs/flux.log",
    });

    EXPECT_EQ(options.outputPath, "images/result.exr");
    EXPECT_EQ(options.logFilePath, "logs/flux.log");
    EXPECT_EQ(options.samplesPerPixel, 16);
    EXPECT_EQ(options.adaptiveSampling.noiseThreshold, 0.125F);
    EXPECT_EQ(options.adaptiveSampling.minSamples, 4U);
    EXPECT_EQ(options.backend, flux::RenderBackend::Embree);
    EXPECT_EQ(options.logLevel, spdlog::level::debug);
}

TEST(FLuxCLITests, AcceptsRayQueriesOnlyWithOptix) {
    EXPECT_TRUE(parse({"flux", "scene.toml", "--ray-query"}).useRayQuery);
    EXPECT_THROW(
        (void)parse({"flux", "scene.toml", "--ray-query", "--backend", "embree"}), kira::Anyhow
    );
}

TEST(FLuxCLITests, AcceptsWavefrontWithEitherOptixTraversal) {
    EXPECT_TRUE(parse({"flux", "scene.toml", "--wavefront"}).useWavefront);
    auto const options{parse({"flux", "scene.toml", "--ray-query", "--wavefront"})};
    EXPECT_TRUE(options.useRayQuery);
    EXPECT_TRUE(options.useWavefront);
    EXPECT_THROW(
        (void)parse({"flux", "scene.toml", "--wavefront", "--backend", "embree"}), kira::Anyhow
    );
}

TEST(FLuxCLITests, AcceptsAPositiveCapacityOnlyWithWavefront) {
    auto const options{parse({"flux", "scene.toml", "--wavefront", "--wavefront-capacity", "5"})};
    EXPECT_EQ(options.wavefrontCapacity, 5U);
    EXPECT_THROW((void)parse({"flux", "scene.toml", "--wavefront-capacity", "5"}), kira::Anyhow);
    EXPECT_THROW(
        (void)parse({"flux", "scene.toml", "--wavefront", "--wavefront-capacity", "0"}),
        kira::Anyhow
    );
}

TEST(FLuxCLITests, RejectsUnknownBackend) {
    EXPECT_THROW((void)parse({"flux", "scene.toml", "--backend", "cuda"}), kira::Anyhow);
}

TEST(FLuxCLITests, RejectsUnknownLogLevel) {
    EXPECT_THROW((void)parse({"flux", "scene.toml", "--log-level", "verbose"}), kira::Anyhow);
}

TEST(FLuxCLITests, RejectsMissingLogLevel) {
    EXPECT_ANY_THROW((void)parse({"flux", "scene.toml", "--log-level"}));
}

TEST(FLuxCLITests, ConfiguresLevelAndFile) {
    auto const directory = std::filesystem::path{testing::TempDir()} / "flux-cli-logs";
    auto const path = directory / "flux.log";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    {
        std::ofstream output(path);
        output << "existing log\n";
    }

    flux::FLuxCLIOptions options;
    options.logFilePath = path;
    options.logLevel = spdlog::level::info;
#if !defined(_WIN32)
    ::testing::internal::CaptureStderr();
#endif
    flux::configureLogging(options);
    flux::LogDebug("FLuxCLITests: hidden");
    flux::LogInfo("FLuxCLITests: message");
    kira::LogFlush<"flux">();
#if !defined(_WIN32)
    auto const console = ::testing::internal::GetCapturedStderr();
    EXPECT_NE(console.find("FLuxCLITests: message"), std::string::npos);
    EXPECT_EQ(console.find("FLuxCLITests: hidden"), std::string::npos);
#endif

    {
        std::ifstream input(path);
        auto const contents = std::string{std::istreambuf_iterator<char>{input}, {}};
        EXPECT_NE(contents.find("existing log"), std::string::npos);
        EXPECT_NE(contents.find("FLuxCLITests: message"), std::string::npos);
        EXPECT_EQ(contents.find("FLuxCLITests: hidden"), std::string::npos);
    }

    spdlog::drop("flux");
    (void)kira::detail::SinkManager::GetInstance().DropAllSinks();
    std::filesystem::remove_all(directory);
}

TEST(FLuxCLITests, ParsesAZeroSampleOverride) {
    EXPECT_EQ(parse({"flux", "scene.toml", "--spp", "0"}).samplesPerPixel, 0);
}

TEST(FLuxCLITests, ParsesWarmupAndTrials) {
    auto const options = parse({"flux", "scene.toml", "--warmup", "2", "--trials", "5"});
    EXPECT_EQ(options.warmupRuns, 2U);
    EXPECT_EQ(options.trialCount, 5U);
}

TEST(FLuxCLITests, RejectsZeroTrials) {
    EXPECT_THROW((void)parse({"flux", "scene.toml", "--trials", "0"}), kira::Anyhow);
}
