#pragma once

#include <cstdint>
#include <type_traits>
#include <utility>

#include "flux/Core/EnumFlags.h"
#include "flux/Core/Math.h"
#include "flux/Scene/RenderObject.h"
#include "kira/Compiler.h"

namespace flux {
/// \brief Identifies a concrete sampler implementation.
enum class SamplerType : std::uint8_t {
    /// Independent pseudorandom sampling.
    Independent,
    /// Owen-scrambled Sobol sampling.
    Sobol,
    /// Owen-scrambled quaternary (0, 2m, 3) sampling.
    Q02M3,
    /// Screen-space Z-order Owen-scrambled quaternary (0, 2m, 3) sampling.
    Z02M3,
};

/// \brief What a sample drawn at one path vertex is used for.
///
/// A use and a vertex depth together name one set of sample dimensions. Draws with different
/// names take independent sets, so a draw keeps its dimensions whatever else a path draws.
///
/// The uses of the camera vertex come before \c Light.
enum class SampleUse : std::uint8_t {
    /// Position within the pixel, at the camera vertex.
    Pixel,
    /// Position on the lens, at the camera vertex.
    Lens,
    /// Light selection and position on the light.
    Light,
    /// BSDF lobe selection and direction.
    Bsdf,
    /// Russian roulette.
    Terminate,
    /// Free flight to the vertex.
    FreeFlight,
    /// Direction from the phase function of a medium.
    Phase,
};

/// Number of \c SampleUse values.
inline constexpr std::uint32_t sampleUseCount = 7;
static_assert(static_cast<std::uint32_t>(SampleUse::Phase) + 1 == sampleUseCount);

/// \brief Host-side sampling configuration selected by a context.
///
/// \par Properties
/// - \c sample_offset: optional integer index of the first sample in the sample sequence, defaults
///   to 0.
class Sampler : public RenderObject {
    friend class TXContext;

protected:
    Sampler(TXContext &tx, SamplerType type, kira::Properties const &props);

public:
    struct Impl;

    /// \brief Properties of a sampler that a setter can change.
    ///
    /// One bit per setter. A setter records its bit only when the value changes.
    enum class DirtyBits : std::uint32_t {
        None = 0,
        SampleOffset = 1U << 0U,
    };

    [[nodiscard]] SamplerType getType() const noexcept { return type_; }

    /// \brief Returns the sample offset.
    [[nodiscard]] std::uint64_t getSampleOffset() const noexcept { return sampleOffset_; }

    /// \brief Sets the sample offset.
    void setSampleOffset(std::uint64_t offset);

    [[nodiscard]] bool isRoot() const noexcept override { return true; }
    [[nodiscard]] Impl getImpl() const;

private:
    [[nodiscard]] static Ref<Sampler> create(TXContext &tx, kira::Properties const &props);

    SamplerType type_;
    std::uint64_t sampleOffset_{};
};

/// \brief Independent pseudorandom sampler.
class IndependentSampler final : public Sampler {
    friend class TXContext;

public:
    struct Impl;

    /// \brief Creates the concrete sampler.
    [[nodiscard]] Impl getImpl() const noexcept;

private:
    IndependentSampler(TXContext &tx, kira::Properties const &props);
};

/// \brief Independent pseudorandom sampling implementation.
///
/// Draws advance one stream in call order, so the use and depth of a draw do not affect it.
struct IndependentSampler::Impl {
    /// Current PCG state.
    std::uint64_t state;

    /// Odd PCG stream increment.
    std::uint64_t increment;

public:
    /// \brief Starts the stream that \p seed names.
    [[nodiscard]] KIRA_HOST_DEVICE static inline Impl fromSeed(std::uint64_t seed) noexcept;

    /// \brief Returns the next value of the stream, uniform in \f$[0,1)\f$.
    [[nodiscard]] KIRA_HOST_DEVICE inline float get1D() noexcept;

    /// \brief Returns the next three values of the stream.
    [[nodiscard]] KIRA_HOST_DEVICE inline Vec3f get3D() noexcept;

    /// \brief Starts the sequence for one pixel sample.
    ///
    /// \param pixel Pixel coordinate within \p resolution.
    /// \param sampleIndex Zero-based sample index for the pixel.
    /// \param resolution Image resolution.
    /// \param targetSamples Planned samples per pixel for the accumulation, or 0 if unknown.
    /// \pre Both resolution components are nonzero and \p pixel is in range.
    KIRA_HOST_DEVICE inline void startPixelSample(
        Vec2u const &pixel, std::uint64_t sampleIndex, Vec2u const &resolution,
        std::uint64_t targetSamples = 0
    ) noexcept;

    /// \brief Returns a uniformly distributed value in \f$[0,1)\f$.
    ///
    /// \param use What the sample is for.
    /// \param depth Depth of the path vertex drawing it.
    /// \pre \p depth is zero for \c SampleUse::Pixel and \c SampleUse::Lens.
    [[nodiscard]] KIRA_HOST_DEVICE inline float get1D(SampleUse use, std::uint32_t depth) noexcept;

    /// \brief Returns a uniformly distributed point in \f$[0,1)^2\f$.
    /// \copydetails get1D(SampleUse,std::uint32_t)
    [[nodiscard]] KIRA_HOST_DEVICE inline Vec2f get2D(SampleUse use, std::uint32_t depth) noexcept;

    /// \brief Returns a uniformly distributed point in \f$[0,1)^3\f$.
    /// \copydetails get1D(SampleUse,std::uint32_t)
    [[nodiscard]] KIRA_HOST_DEVICE inline Vec3f get3D(SampleUse use, std::uint32_t depth) noexcept;
};

/// \brief Owen-scrambled Sobol sampler.
///
/// Each dimension set is a shuffled, scrambled 1D, 2D, or 3D Sobol sequence, stratified within
/// itself and decorrelated from every other set. This is the padded construction of Burley,
/// "Practical Hash-based Owen Scrambling", JCGT 9(4), 2020.
///
/// A pixel takes at most \c maxSamplesPerPixel samples. Later samples repeat the points of
/// earlier ones, so the estimate stops converging but stays unbiased.
class SobolSampler final : public Sampler {
    friend class TXContext;

public:
    struct Impl;

    /// \copydoc IndependentSampler::getImpl
    [[nodiscard]] Impl getImpl() const noexcept;

private:
    SobolSampler(TXContext &tx, kira::Properties const &props);
};

/// \brief Owen-scrambled Sobol sampling implementation.
struct SobolSampler::Impl {
    /// Samples a pixel can take before its sequences repeat.
    static constexpr std::uint32_t maxSamplesPerPixel = 1U << 16U;

    /// Sample index within the pixel.
    std::uint32_t index;

    /// Per-pixel scrambling seed.
    std::uint32_t seed;

public:
    /// \copydoc IndependentSampler::Impl::startPixelSample
    KIRA_HOST_DEVICE inline void startPixelSample(
        Vec2u const &pixel, std::uint64_t sampleIndex, Vec2u const &resolution,
        std::uint64_t targetSamples = 0
    ) noexcept;

    /// \copydoc IndependentSampler::Impl::get1D(SampleUse,std::uint32_t)
    [[nodiscard]] KIRA_HOST_DEVICE inline float get1D(SampleUse use, std::uint32_t depth) noexcept;

    /// \copydoc IndependentSampler::Impl::get2D
    [[nodiscard]] KIRA_HOST_DEVICE inline Vec2f get2D(SampleUse use, std::uint32_t depth) noexcept;

    /// \copydoc IndependentSampler::Impl::get3D(SampleUse,std::uint32_t)
    [[nodiscard]] KIRA_HOST_DEVICE inline Vec3f get3D(SampleUse use, std::uint32_t depth) noexcept;
};

/// \brief Owen-scrambled quaternary (0, 2m, 3) sampler.
///
/// Each dimension set is a shuffled, Owen-scrambled 1D, 2D, or 3D sequence derived from the
/// quaternary (0, 2m, 3) construction of Ahmed, Pharr, and Huang, "Z++: Temporal, Non-Uniform,
/// and 3D Z Sampling", ACM TOG (SIGGRAPH Asia 2026). Every power-of-four prefix of a dimension set
/// forms a base-2 (0, 2m, s)-net, and different sets are decorrelated across uses, depths, and
/// pixels.
class Q02M3Sampler final : public Sampler {
    friend class TXContext;

public:
    struct Impl;

    /// \copydoc IndependentSampler::getImpl
    [[nodiscard]] Impl getImpl() const noexcept;

private:
    Q02M3Sampler(TXContext &tx, kira::Properties const &props);
};

/// \brief Owen-scrambled quaternary (0, 2m, 3) sampling implementation.
struct Q02M3Sampler::Impl {
    /// Sample index within the pixel.
    std::uint32_t index;

    /// Per-pixel scrambling seed.
    std::uint32_t seed;

public:
    /// \copydoc IndependentSampler::Impl::startPixelSample
    KIRA_HOST_DEVICE inline void startPixelSample(
        Vec2u const &pixel, std::uint64_t sampleIndex, Vec2u const &resolution,
        std::uint64_t targetSamples = 0
    ) noexcept;

    /// \copydoc IndependentSampler::Impl::get1D(SampleUse,std::uint32_t)
    [[nodiscard]] KIRA_HOST_DEVICE inline float get1D(SampleUse use, std::uint32_t depth) noexcept;

    /// \copydoc IndependentSampler::Impl::get2D
    [[nodiscard]] KIRA_HOST_DEVICE inline Vec2f get2D(SampleUse use, std::uint32_t depth) noexcept;

    /// \copydoc IndependentSampler::Impl::get3D(SampleUse,std::uint32_t)
    [[nodiscard]] KIRA_HOST_DEVICE inline Vec3f get3D(SampleUse use, std::uint32_t depth) noexcept;
};

/// \brief Screen-space Z-order Owen-scrambled quaternary (0, 2m, 3) sampler.
///
/// Packs the pixel's Morton code above its per-pixel sample index in 32 bits when a positive
/// target sample count fits with the image resolution, distributing Monte Carlo error as
/// screen-space blue noise (Ahmed and Wonka, ACM TOG 2020, and Ahmed, Pharr, and Huang, ACM TOG
/// 2026). Falls back to per-pixel white-noise Q02M3 when the target sample count is zero, the
/// sample index reaches the rounded power-of-two slot stride, or the packed index does not fit with
/// the image resolution in 32 bits.
class Z02M3Sampler final : public Sampler {
    friend class TXContext;

public:
    struct Impl;

    /// \copydoc IndependentSampler::getImpl
    [[nodiscard]] Impl getImpl() const noexcept;

private:
    Z02M3Sampler(TXContext &tx, kira::Properties const &props);
};

/// \brief Screen-space Z-order quaternary (0, 2m, 3) sampling implementation.
struct Z02M3Sampler::Impl {
    /// Packed Morton and sample index, or per-pixel sample index on white-noise fallback.
    std::uint32_t index;

    /// Zero for the shared sequence, or per-pixel scrambling seed on fallback.
    std::uint32_t seed;

public:
    /// \copydoc IndependentSampler::Impl::startPixelSample
    KIRA_HOST_DEVICE inline void startPixelSample(
        Vec2u const &pixel, std::uint64_t sampleIndex, Vec2u const &resolution,
        std::uint64_t targetSamples = 0
    ) noexcept;

    /// \copydoc IndependentSampler::Impl::get1D(SampleUse,std::uint32_t)
    [[nodiscard]] KIRA_HOST_DEVICE inline float get1D(SampleUse use, std::uint32_t depth) noexcept;

    /// \copydoc IndependentSampler::Impl::get2D
    [[nodiscard]] KIRA_HOST_DEVICE inline Vec2f get2D(SampleUse use, std::uint32_t depth) noexcept;

    /// \copydoc IndependentSampler::Impl::get3D(SampleUse,std::uint32_t)
    [[nodiscard]] KIRA_HOST_DEVICE inline Vec3f get3D(SampleUse use, std::uint32_t depth) noexcept;
};
///
/// The explicit dispatch keeps the sampler type visible to OptiX bound-value
/// specialization.
struct Sampler::Impl {
    /// Concrete implementation selected for this dispatcher.
    SamplerType type;

    /// Concrete sampler storage selected by \c type.
    union Storage {
        /// Independent sampler state.
        IndependentSampler::Impl independent;
        /// Sobol sampler state.
        SobolSampler::Impl sobol;
        /// Q02M3 sampler state.
        Q02M3Sampler::Impl q02m3;
        /// Z02M3 sampler state.
        Z02M3Sampler::Impl z02m3;
    } storage;

public:
    /// \copydoc IndependentSampler::Impl::startPixelSample
    KIRA_HOST_DEVICE inline void startPixelSample(
        Vec2u const &pixel, std::uint64_t sampleIndex, Vec2u const &resolution,
        std::uint64_t targetSamples = 0
    ) noexcept;

    /// \copydoc IndependentSampler::Impl::get1D(SampleUse,std::uint32_t)
    [[nodiscard]] KIRA_HOST_DEVICE inline float get1D(SampleUse use, std::uint32_t depth) noexcept;

    /// \copydoc IndependentSampler::Impl::get2D
    [[nodiscard]] KIRA_HOST_DEVICE inline Vec2f get2D(SampleUse use, std::uint32_t depth) noexcept;

    /// \copydoc IndependentSampler::Impl::get3D(SampleUse,std::uint32_t)
    [[nodiscard]] KIRA_HOST_DEVICE inline Vec3f get3D(SampleUse use, std::uint32_t depth) noexcept;

private:
    template <typename Function>
    KIRA_HOST_DEVICE decltype(auto) dispatch(Function &&function) noexcept {
        switch (type) {
        case SamplerType::Independent: return std::forward<Function>(function)(storage.independent);
        case SamplerType::Sobol: return std::forward<Function>(function)(storage.sobol);
        case SamplerType::Q02M3: return std::forward<Function>(function)(storage.q02m3);
        case SamplerType::Z02M3: return std::forward<Function>(function)(storage.z02m3);
        }
        KIRA_UNREACHABLE();
    }
};

template <> inline constexpr bool isEnumFlags<Sampler::DirtyBits> = true;

static_assert(std::is_standard_layout_v<IndependentSampler::Impl>);
static_assert(std::is_trivially_copyable_v<IndependentSampler::Impl>);
static_assert(std::is_standard_layout_v<SobolSampler::Impl>);
static_assert(std::is_trivially_copyable_v<SobolSampler::Impl>);
static_assert(sizeof(SobolSampler::Impl) <= sizeof(IndependentSampler::Impl));
static_assert(std::is_standard_layout_v<Q02M3Sampler::Impl>);
static_assert(std::is_trivially_copyable_v<Q02M3Sampler::Impl>);
static_assert(sizeof(Q02M3Sampler::Impl) <= sizeof(IndependentSampler::Impl));
static_assert(std::is_standard_layout_v<Z02M3Sampler::Impl>);
static_assert(std::is_trivially_copyable_v<Z02M3Sampler::Impl>);
static_assert(sizeof(Z02M3Sampler::Impl) <= sizeof(IndependentSampler::Impl));
static_assert(std::is_standard_layout_v<Sampler::Impl>);
static_assert(std::is_trivially_copyable_v<Sampler::Impl>);
static_assert(std::is_trivially_default_constructible_v<Sampler::Impl>);
} // namespace flux
