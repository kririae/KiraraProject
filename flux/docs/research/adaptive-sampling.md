# Adaptive sampling

Empirical measurements and primary-source survey for adaptive sampling in FLux (`flux/Scene/AdaptiveSampling.h`, `flux/Optix/OptixMegaKernel.cu`, `flux/Optix/OptixHandler.cu`, `flux/Embree/EmbreeMegaKernel.cpp`, `flux/Embree/EmbreeHandler.cpp`, `flux/Hydra/RenderDelegate.cpp`, `flux/Hydra/SampleSchedule.h`, and `flux/Hydra/Renderer.cpp`). Adaptive sampling splits each pixel's samples into two halves (`Class A` and `Class B`), compares the two half-estimates against `AdaptiveSamplingSpec::noiseThreshold`, and retires converged pixels from subsequent batches.

## Environment

- GPU: NVIDIA GeForce RTX 3090 (`sm_86`, 82 SMs, 6 MiB L2).
- CPU: AMD Ryzen 9 5900X (12 cores).
- Software: NVIDIA Linux driver `615.78.08`, CUDA Toolkit `13.4` (`nvcc` `V13.4.92`), OptiX `9.1.0` headers (`OPTIX_VERSION` `90100`, `OPTIX_ABI_VERSION` `118`), GCC `16.2.1`, Houdini `22.0.466` (`husk`).
- Measurement mode: all GPU runs serialized through `tools/with-gpu.sh` with `OPTIX_CACHE_MAXSIZE=0`.
- Baseline binary without adaptive sampling: built from commit `bab29f428`.
- Core scene fixtures: `flux/Tests/Fixtures/Cbox/SobolCbox.toml` (`SobolCbox`), `flux/Tests/Fixtures/Principled/SobolTransmission.toml` (`SobolTransmission`), `flux/Tests/Fixtures/VeachMIS/VeachMIS.toml` (`VeachMIS`), and `flux/Tests/Fixtures/Cbox/MtlxCbox.toml` (`MtlxCbox`).
- Production USD scene: Zero-Day `MEASURE_ONE.usd` (`960x540`, 10 MaterialX shaders, rendered through `husk -R HdFLuxRendererPlugin`).

## Reference renderer survey

Primary sources checked across the renderers listed in [architecture](../architecture.md) (OpenImageIO is an image I/O and texture library and has no path-tracing sampler):

- Blender Cycles `main` (`https://github.com/blender/blender`, `intern/cycles/kernel/film/adaptive_sampling.h`, `intern/cycles/kernel/film/light_passes.h`, `intern/cycles/kernel/sample/pattern.h`, `intern/cycles/integrator/adaptive_sampling.h`, `intern/cycles/integrator/adaptive_sampling.cpp`, `intern/cycles/scene/integrator.cpp`, and `https://docs.blender.org/manual/en/latest/render/cycles/render_settings/sampling.html`).
- Pixar RenderMan 26 (`https://rmanwiki-26.pixar.com/display/REN/Sampling+Modes`, `https://rmanwiki-26.pixar.com/display/REN/Renderer+Options`, and `https://rmanwiki-26.pixar.com/display/REN/Denoiser`).
- SideFX Karma (`https://www.sidefx.com/docs/houdini/solaris/kug/sampling.html` and `https://www.sidefx.com/docs/houdini/nodes/lop/karmarendersettings.html`).
- Autodesk Arnold (`https://help.autodesk.com/view/ARNOL/ENU/?guid=arnold_user_guide_ac_adaptive_sampling_html`).
- pbrt-v4 (`https://github.com/mmp/pbrt-v4/blob/master/src/pbrt/base/sampler.h`, `src/pbrt/cpu/integrators.cpp`, `src/pbrt/wavefront/integrator.cpp`, and `https://pbr-book.org/4ed/Sampling_and_Reconstruction/Further_Reading.html`).
- Mitsuba 3 (`https://mitsuba.readthedocs.io/en/stable/src/generated/plugins_samplers.html`, `https://mitsuba.readthedocs.io/en/stable/src/generated/plugins_integrators.html`, and `https://github.com/mitsuba-renderer/mitsuba3`).

| Renderer | Support and default | Metric and controls | Exposure, spatial filtering, and denoiser notes |
|---|---|---|---|
| Cycles `main` | Per-pixel split-buffer adaptive sampling enabled by default (`use_adaptive_sampling = true`, `adaptive_threshold = 0.01f` in `intern/cycles/scene/integrator.cpp`). `adaptive_threshold == 0.0f` selects automatic threshold `max(0.001f, 1.0f / aa_samples)` rather than disabling. `Integrator::get_adaptive_sampling` disables adaptive sampling when upscaling or DLSS denoising is active. | `film_adaptive_sampling_convergence_check` evaluates `(\|R - R_A\| + \|G - G_A\| + \|B - B_A\|) / (1e-4 + (I < 1 ? sqrt(I) : I)) < threshold`. `Integrator::get_adaptive_sampling` computes automatic `min_samples = max(4, ceilf(16.0f / powf(threshold, 0.3f)))` from the unscaled threshold when `adaptive_min_samples == 0`, then multiplies `threshold` by `5.0f`. `adaptive_step = 16`. | Scales `I` and RGB difference by `kernel_data.film.exposure / sample`. Two-pass box filter (`film_adaptive_sampling_filter_x` and `film_adaptive_sampling_filter_y`) wakes up retired pixels adjacent to active pixels, backed by `pass_sample_count`. AI denoising (`use_denoising`) runs as a separate stage. |
| Pixar RenderMan 26 | Supported (`hider:pixelvariance`, default `0.015`, `0` disables adaptive sampling) | `hider:adaptivemetric` supports `variance` (default), `contrast`, `halfbuffer` (unimplemented in XPU), `variance-v22` / `relativevariance`, and `contrast-v22`. `hider:minsamples` defaults to `sqrt(maxsamples)`. Exact equations are not published in `rmanwiki-26.pixar.com`. | Exposes `hider:darkfalloff` (default `0.025`) to de-prioritize low-luminance noise and `hider:exposurebracket` (default `[-1.0 1.0]`) for post-production exposure guidance. ML Denoiser consumes `Ci`, `a`, `sampleCount`, and per-feature `mse` AOVs, with `-a` / `--asymmetry` controlling bias-variance trade-off. |
| SideFX Karma (CPU and XPU) | Supported via `Pixel Oracle` (`Variance` default, or `Uniform`), including Karma XPU since Houdini 20.5 | `Variance` oracle compares a pixel's previous samples and adjacent pixels against `Variance Threshold`. Secondary rays use `Convergence Mode` (`Automatic` on CPU, `Path Traced` on CPU and XPU). Exact oracle equations are not published in `sidefx.com` docs. | Docs note that extreme depth of field, motion blur, fine hair, or dark regions can trigger premature stopping under `Variance` oracle, and note switching to `Uniform` when depth of field or motion blur dominates. Denoiser (`oidn` or `optix`) runs as a post-filter over `Cf` with optional albedo and normal guides. |
| Autodesk Arnold | Supported on CPU and GPU (`enable_adaptive_sampling`, default `false`) | Controls are `AA_samples` (minimum), `AA_samples_max` (maximum), and `AA_adaptive_threshold` (default `0.015`). Internal stopping equation is proprietary and unpublished. | Docs note higher memory use when combining `gaussian` pixel filter with adaptive rendering. Standalone `noice` uses per-AOV `variance` plus optional `normal`, `depth`, and `albedo` (CPU), while `denoise_optix_filter` runs GPU AI denoising. |
| pbrt-v4 | Not implemented (`Sampler` and both CPU `ImageTileIntegrator` and GPU `WavefrontPathIntegrator` use fixed `SamplesPerPixel()`) | None | Chapter 8 `Further Reading` states three reasons for omission: few algorithms are robust across all scenes, adaptive sampling couples `Sampler` and `Film`, and naive reuse of initial samples for both stopping and estimation introduces bias (Kirk and Arvo 1991) while clumped samples distort standard reconstruction filters (Mitchell 1987). |
| Mitsuba 3 | Not implemented as a built-in sampler or integrator plugin | `plugins_samplers.html` lists only fixed-count samplers (`independent`, `stratified`, `multijitter`, `orthogonal`, `ldsampler`). `SamplingIntegrator` renders uniform `sample_count`. | None built in. |

### Detailed component comparison against Dammertz et al. (2010) and Cycles

Primary sources read directly in full:

- Dammertz, Hanika, Keller, and Lensch, *A Hierarchical Automatic Stopping Condition for Monte Carlo Global Illumination* (WSCG 2010, `https://jo.dreggn.org/home/2009_stopping.pdf`, Sections 2, 2.1, 2.2, and 3.1).
- Blender Cycles `main` (`intern/cycles/kernel/film/adaptive_sampling.h`, `intern/cycles/kernel/film/light_passes.h`, `intern/cycles/kernel/sample/pattern.h`, `intern/cycles/integrator/adaptive_sampling.cpp`, and `intern/cycles/scene/integrator.cpp`).

| Component | Dammertz et al. (2010) | Cycles `main` | FLux implementation |
|---|---|---|---|
| Default enablement | Standalone stopping algorithm with user parameter `v` (`0.0002` in tests) | Enabled by default (`use_adaptive_sampling = true`, `adaptive_threshold = 0.01f`). `0.0f` selects automatic threshold. | Disabled by default (`AdaptiveSamplingSpec::noiseThreshold` zero in `flux/Scene/AdaptiveSampling.h`). |
| Sample split (`Class A` / `Class B`) | Accumulates every second rendering pass into a second buffer (`I = A/2 + B/2`) | `sample_is_class_A` in `kernel/sample/pattern.h`: 32-bit `popcount(uint(sample) & 0xaaaaaaaa) & 1` | `isAdaptiveClassASample` in `flux/Scene/AdaptiveSampling.h` (64-bit mask on buffer-local sample indices) |
| Sample-offset indexing | Not specified | Passes `buffer_sample + sample_offset` (`kernel/film/light_passes.h`) | Passes buffer-local `accumulatedSampleIndex` (`OptixMegaKernel.cu`, `EmbreeMegaKernel.cpp`) |
| Error metric | `(\|I_r - A_r\| + \|I_g - A_g\| + \|I_b - A_b\|) / sqrt(I_r + I_g + I_b)` (no `I >= 1` branch, no `1e-4` offset, no `exposure`) | `(\|R - R_A\| + \|G - G_A\| + \|B - B_A\|) / (1e-4 + (I < 1 ? sqrt(I) : I)) < threshold`, scaling user `adaptive_threshold` by `5.0f` | `isPixelConverged` in `flux/Scene/AdaptiveSampling.h` using Cycles's piecewise denominator in `float` against unscaled `AdaptiveSamplingSpec::noiseThreshold` |
| Non-finite handling | Not specified | Clamps non-finite contributions at write time (`ensure_finite` / `film_clamp_light`), with no `isfinite` check in `film_adaptive_sampling_convergence_check` | No `NaN`/`Inf` check in `isPixelConverged` (`flux/Scene/AdaptiveSampling.h`), so non-finite floats propagate unchecked |
| Exposure factor | None (`1.0`) | Scales `I` and RGB difference by `kernel_data.film.exposure / sample` | Fixed `1.0` (`Film` carries no exposure factor) |
| Minimum sample count | Implicit via whole-image block error before subdivision (`epsilon_s = 256 * epsilon_t`, Section 2.2) | `max(4, ceilf(16.0f / powf(adaptive_threshold, 0.3f)))` computed before the `5.0f` rescale when `adaptive_min_samples == 0` | Explicit `AdaptiveSamplingSpec::minSamples`, validated by `detail::checkAdaptiveSamplingSpec` in `flux/Scene/AdaptiveSampling.h` |
| Evaluation cadence | Per iteration over active axis-aligned leaf blocks | `adaptive_step = 16` (`AdaptiveSampling::need_filter` checks 0-based `sample > min_samples` and `(sample & 15) == 15`, so `min_samples = 16` first evaluates at `32 spp`) | `shouldEvaluateAdaptiveSampling` and `nextAdaptiveBatchSize` (`flux/Scene/AdaptiveSampling.h`) share `detail::firstAdaptiveEvaluationSample` and `AdaptiveSamplingSpec::defaultEvaluationStep`, evaluating first at `firstEval` (`16 spp` for `minSamples = 16`) and then at multiples of `defaultEvaluationStep` |
| Spatial filtering | Flat linear list of axis-aligned leaf blocks (`e_b = sqrt(A_b / A_i) * sum(e_p) / N`, Section 2: *"no explicit hierarchy has to be maintained"*) with monotonic splitting and termination | 3x3 two-pass box filter (`film_adaptive_sampling_filter_x` and `_y`) with neighbor wake-up of previously retired pixels | Monotonic neighbor dilation of unconverged votes without neighbor wake-up (`DilateAdaptiveMask` in `flux/Optix/OptixHandler.cu`, `EmbreeHandler::pImpl::evaluateAdaptiveConvergence` in `flux/Embree/EmbreeHandler.cpp`) |
| GPU pixel compaction | Not specified (block list over image regions) | Wavefront active-path compaction across integrator queues | Scanline-order `cub::DeviceSelect::Flagged` compaction into `activePixels` after `DilateAdaptiveMask` (`flux/Optix/OptixHandler.cu`), decoded outside `step` by `decodeActiveSlot`, `getFirstActivePath`, and `claimActivePath` (`flux/Optix/OptixMegaKernel.cu`) |
| Buffer accumulation | Main accumulation buffer plus half-pass buffer | `film_write_combined_pass` and `film_write_adaptive_buffer` in `kernel/film/light_passes.h`, plus per-pixel `pass_sample_count` | Disjoint `classAColor` and `classBColor` buffers combined into `ColorChannel` on every `render()` batch (`CombineAdaptiveColor` in `flux/Optix/OptixHandler.cu`, `flux::embree::runMegaKernel` in `flux/Embree/EmbreeMegaKernel.cpp`) |

## Literature survey

Every row below reports only claims read directly in the opened primary PDF or HTML source listed in column 1. Stopping-time bias is the systematic estimation skew caused by using the same samples to both decide when to stop and compute the pixel estimate. Stein's Unbiased Risk Estimate (`SURE`) is an analytical estimate of a filter's mean squared error computed from noisy sample variance and filter divergence without ground truth.

| Opened primary source | Metric and buffer design | Allocation, filtering, or denoiser coupling | Bias mechanism and reported constraints |
|---|---|---|---|
| Pharr, Jakob, and Humphreys, *Physically Based Rendering* (4th ed., Chapter 8 `Further Reading`, `https://pbr-book.org/4ed/Sampling_and_Reconstruction/Further_Reading.html`) | Summarizes contrast, statistical, and neural adaptive sampling families | Notes that adaptive sampling introduces coupling between `Sampler` and `Film` | Cites Kirk and Arvo (1991) for bias when initial samples are used both to decide continuation and to form the pixel estimate, and Mitchell (1987) for dense sample clumps distorting standard reconstruction filters. |
| Dammertz et al. (2010), *A Hierarchical Automatic Stopping Condition for Monte Carlo Global Illumination* (WSCG 2010, `https://jo.dreggn.org/home/2009_stopping.pdf`, Sections 2, 2.1, 2.2, and 3.1) | Half-buffer L1 RGB difference divided by `sqrt(I)` aggregated over image blocks | Maintains active axis-aligned leaf blocks in a flat linear list, splitting on the longest axis into equal-error halves below `epsilon_s = 256 * epsilon_t` and terminating below `epsilon_t` | Section 2 (Figures 2 and 3) demonstrates that isolated per-pixel stopping causes premature termination on dark pixels and missed caustics. |
| Kuznetsov, Kalantari, and Ramamoorthi (2018), *Deep Adaptive Sampling for Low Sample Count Rendering* (EGSR 2018, `https://cseweb.ucsd.edu/~viscomp/projects/dasr/paper/EGSR18_Sampling.pdf`, Sections 1, 3, 4, and 6) | First CNN predicts a normalized sampling map from a uniform 1 spp image plus albedo and normal guides for a remaining average budget of 3 spp (4 spp total) | Co-trained end-to-end with a second CNN denoiser on 700 input/reference pairs from 50 scenes | Section 6 (`Timing`) reports ~`10 ms` total on GeForce GTX 1080 Ti (`5 ms` sampling map CNN plus `5 ms` denoiser CNN). Targets biased low-sample neural reconstruction rather than unbiased convergence. |
| Hasselgren et al. (2020), *Neural Temporal Adaptive Sampling and Denoising* (EG 2020, `https://research.nvidia.com/sites/default/files/pubs/2020-05_Neural-Temporal-Adaptive/NTASAD_preprint.pdf`, Sections 2 and 3.2, Table 3) | Co-trained neural sample predictor produces a per-pixel sample map from warped denoised history and guide buffers, removing the initial uniform pass | Closed-loop recurrent temporal feedback with motion vectors and a hierarchical kernel-predicting denoiser | Table 3 on RTX 2080 Ti at `1920x1080` reports `42 ms` total (`20 ms` sample map, `21 ms` denoiser, `1 ms` kernel) for `LARGE` and `14 ms` total (`3 ms` sample map, `10 ms` denoiser, `1 ms` kernel) for `SMALL`. Section 2 notes temporal reuse breaks down at disocclusions and view-dependent shading. |
| Firmino, Frisvad, and Jensen (2022), *Progressive Denoising of Monte Carlo Rendered Images* (EG 2022, `https://people.compute.dtu.dk/jerf/papers/progdenoising_lowres.pdf`, Sections 1, 2.2, 2.3, and 4.2) | Uses `SURE` alongside raw sample variance and explicitly avoids splitting into half-sample images (Section 2.2) | Neural network predicts per-pixel mixing weight between raw Monte Carlo and pre-trained denoiser (such as OIDN) using confidence intervals so denoiser weight vanishes asymptotically | Notes deep-learning denoisers are biased and do not converge to ground truth at high spp. Reports `7 ms` denoise, `34 ms` `SURE`, and `42 ms` progressive steps (`83 ms` total) at `1920x1080`. |
| Firmino, Frisvad, and Jensen (2023), *Denoising-Aware Adaptive Sampling for Monte Carlo Ray Tracing* (SIGGRAPH 2023, `https://people.compute.dtu.dk/jerf/papers/daas_lowres.pdf`, Abstract and Sections 1 and 4) | General output-variance estimator for pre-trained deep-learning denoisers with random inputs | Iteratively updates per-pixel sample maps for existing denoisers (such as OIDN) without training a separate sampling network, and can blend with consistent progressive denoising | Targets equal-time `relMSE` of the denoised output rather than raw undenoised convergence. |

## OptiX megakernel structure without specialization

All variants below compile one unspecialized OptiX megakernel with no adaptive bound-value entries (`OptixMegaKernelModule::buildModule` in `flux/Optix/OptixMegaKernelModule.cpp`) and no C++ template specialization for adaptive sampling. Compiler metrics come from `--log-level debug` on `SobolCbox` and `MtlxCbox`. Hardware counters come from `ncu --kernel-name optixLaunch --launch-skip 1 --launch-count 1` at `64 spp` (`32 spp` per launch, `8,388,608` paths per launch).

Modes used in the tables:

- `AS_OFF`: adaptive sampling disabled (`noiseThreshold == 0.0F`).
- `AS_ON_100%`: adaptive sampling enabled with `--noise-threshold 1e-7 --min-samples 512`, so every pixel stays active for the full run (one convergence evaluation runs at sample `512` in the `512 spp` timing runs, and none runs in the `64 spp` `ncu` runs).

### Compiler and hardware-counter measurements across megakernel layouts

The intermediate rows below record experimental prototypes tested during layout exploration, including a prototype auxiliary buffer (`auxColor`) paired with direct writes to `ColorChannel`.

| Megakernel layout | Scene | Regs | Direct stack (B) | Cont. stack (B) | Cont. spills (B) | Global atomic sectors (1 launch) | Local load / store sectors (1 launch) | DRAM write (GB, 1 launch) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline `bab29f428` (no adaptive sampling) | `SobolCbox` | `102` | `0` | `96` | `252` | `22.19M` | `238.1M` / `232.9M` | `4.31` |
| Baseline `bab29f428` (no adaptive sampling) | `MtlxCbox` | `151` | `0` | `192` | `303` | `22.19M` | `333.3M` / `375.8M` | `9.00` |
| Prototype: inline `activePixels[slot]` lookup inside `shade` | `SobolCbox` | `107` | `0` | `160` | `350` | Not profiled | Not profiled | Not profiled |
| Prototype: inline `activePixels[slot]` lookup inside `shade` | `MtlxCbox` | `160` | `0` | `256` | `409` | Not profiled | Not profiled | Not profiled |
| Prototype: `pixelIndex` passed across `step` + dual `ColorChannel`/`auxColor` writes (`AS_OFF`) | `SobolCbox` | `102` | `0` | `128` | `276` | `22.19M` | `259.2M` / `248.8M` | `5.13` |
| Prototype: `pixelIndex` passed across `step` + dual `ColorChannel`/`auxColor` writes (`AS_ON_100%`) | `SobolCbox` | `102` | `0` | `128` | `276` | `32.63M` | `259.2M` / `248.8M` | `5.92` |
| Prototype: `pixelIndex` passed across `step` + disjoint `classAColor`/`classBColor` (`AS_OFF`) | `MtlxCbox` | `152` | `0` | `224` | `327` | `22.19M` | `354.4M` / `391.6M` | `9.86` |
| Prototype: `pixelIndex` passed across `step` + disjoint `classAColor`/`classBColor` (`AS_ON_100%`) | `MtlxCbox` | `152` | `0` | `224` | `327` | `22.19M` | `354.4M` / `391.6M` | `9.88` |
| Outlined `getFirstActivePath`/`claimActivePath` outside `step` + disjoint `classAColor`/`classBColor` (`AS_OFF`) | `SobolCbox` | `102` | `0` | `96` | `252` | `22.19M` | `238.1M` / `232.9M` | `4.33` |
| Outlined `getFirstActivePath`/`claimActivePath` outside `step` + disjoint `classAColor`/`classBColor` (`AS_ON_100%`) | `SobolCbox` | `102` | `0` | `96` | `252` | `22.19M` | `238.1M` / `232.9M` | `4.33` |
| Outlined `getFirstActivePath`/`claimActivePath` outside `step` + disjoint `classAColor`/`classBColor` (`AS_OFF`) | `MtlxCbox` | `151` | `0` | `192` | `303` | `22.19M` | `333.3M` / `375.8M` | `9.03` |
| Outlined `getFirstActivePath`/`claimActivePath` outside `step` + disjoint `classAColor`/`classBColor` (`AS_ON_100%`) | `MtlxCbox` | `151` | `0` | `192` | `303` | `22.19M` | `333.3M` / `375.8M` | `9.01` |

Observed hardware mechanisms:

- Dual writes to `ColorChannel` and prototype `auxColor` on `Class A` paths increase global atomic sectors from `22.19M` to `32.63M` (`+47.0%`) per `32 spp` launch on `SobolCbox` and raise `smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct` from `27.12%` to `35.76%`.
- Splitting `Class A` and `Class B` writes into disjoint `classAColor` and `classBColor` buffers with one target pointer per path matches baseline global atomic sectors (`22.19M`) and long-scoreboard stall rates (`26.37%` vs `26.59%` on `SobolCbox`, `30.62%` vs `30.89%` on `MtlxCbox`).
- Carrying `pixelIndex` across `step` crosses OptiX's 32-byte continuation stack alignment on both `SobolCbox` (`96 B` to `128 B`, `+24 B` spills) and `MtlxCbox` (`192 B` to `224 B`, `+24 B` spills), adding `+21.1M` local load sectors, `+15.8M` to `+15.9M` local store sectors, and `+0.82` to `+0.86 GB` of DRAM write traffic per `32 spp` launch.
- Decoding compacted active slots via `decodeActiveSlot` inside `__noinline__` `getFirstActivePath` and `claimActivePath` (`flux/Optix/OptixMegaKernel.cu`) outside `step` matches baseline register counts, direct stack (`0 B`), continuation stack (`96 B` and `192 B`), continuation spills (`252 B` and `303 B`), and local load/store sectors on both `AS_OFF` and `AS_ON_100%`, with DRAM write volume within `0.03 GB` (`+0.5%`) of baseline.
- A measured prototype using inline `activeMask` scanning without compaction on `SobolTransmission` (`512 spp`, `noiseThreshold = 0.05`, `minSamples = 16`, `chunk_size = 1`, `73.2%` retired paths) took `49.6 ms` without profiler overhead. Profiling that run with `nsys profile --stats=true` showed a `1.39 ms` minimum (`1.54 ms` median) `optixLaunch` duration across `32` launches because retired slots serialized `atomicAdd(nextChunk, 1U)`. Compacting `activePixels` inside `DilateAdaptiveMask` took `43.8` to `44.8 ms` on the same workload.

### Interleaved baseline, `AS_OFF`, and `AS_ON_100%` overhead

Measured at `512 spp` across 4 interleaved rounds (baseline `bab29f428`, split-buffer `AS_OFF`, and split-buffer `AS_ON_100%`) after 1 warmup round (`OPTIX_CACHE_MAXSIZE=0`), reporting medians in milliseconds.

| Scene (`512 spp`) | Baseline `bab29f428` (ms) | Split-buffer `AS_OFF` (ms) | `AS_OFF` vs baseline | Split-buffer `AS_ON_100%` (ms) | `AS_ON_100%` vs baseline |
|---|---:|---:|---:|---:|---:|
| `SobolCbox` (`512x512`) | `177.00` | `177.95` | `+0.54%` | `178.60` | `+0.90%` |
| `SobolTransmission` (`512x512`) | `90.30` | `90.90` | `+0.66%` | `91.00` | `+0.78%` |
| `VeachMIS` (`640x360`) | `162.95` | `162.85` | `-0.06%` | `164.05` | `+0.68%` |
| `MtlxCbox` (`512x512`) | `239.30` | `237.75` | `-0.65%` | `238.20` | `-0.46%` |

## Quality and runtime evaluation

Error metrics are computed in linear RGB against a `4096 spp` uniform `Sobol` reference on OptiX (`sample_offset = 0`). Each subsection states its exact timing protocol.

- `MAE`: `mean(|image - reference|)`
- `RMSE`: `sqrt(mean((image - reference)^2))`
- `RelMSE`: `mean((image - reference)^2 / (reference^2 + 1e-4))`
- `Trimmed RelMSE (0.01%)`: `RelMSE` averaged over pixel-channel entries at or below the `99.99`th percentile of per-channel relative squared error
- `sRGB 12x RMSE`: `RMSE` after multiplying linear RGB by `12.0`, clamping to `[0, 1]`, and applying the sRGB transfer curve
- `Mean bias`: `mean(image - reference)`
- `Equal-budget uniform`: uniform render at `round(adaptive_paths / pixel_count)` spp (equal path count, not equal wall time)

### Primary three-scene evaluation (`512 spp` max, `minSamples = 16`, `Sobol`)

Timings are medians of 3 interleaved rounds after 1 warmup round with `OPTIX_CACHE_MAXSIZE=0`.

| Scene | Mode | Paths (M) | Path % | Time (ms) | Speedup vs 512 | RMSE | RelMSE | Mean bias |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `SobolCbox` (`512x512`) | Uniform `512 spp` | `134.22` | `100.0%` | `176.2` | `1.00x` | `0.00233` | `0.00067` | `+4.53e-6` |
| `SobolCbox` | Adaptive `noiseThreshold = 0.05` (`183.1 spp`) | `47.99` | `35.8%` | `65.6` / `68.9` | `2.69x` | `0.00541` | `0.00268` | `-7.58e-5` |
| `SobolCbox` | Equal uniform `183 spp` | `47.97` | `35.7%` | `63.5` | `2.77x` | `0.00455` | `0.00230` | `+4.11e-6` |
| `SobolCbox` | Adaptive `noiseThreshold = 0.02` (`432.9 spp`) | `113.47` | `84.5%` | `158.6` / `158.7` | `1.11x` | `0.00264` | `0.00078` | `-8.57e-6` |
| `SobolCbox` | Equal uniform `433 spp` | `113.51` | `84.6%` | `149.8` | `1.18x` | `0.00267` | `0.00085` | `+9.25e-7` |
| `SobolTransmission` (`512x512`) | Uniform `512 spp` | `134.22` | `100.0%` | `99.4` | `1.00x` | `0.00993` | `0.01844` | `-1.38e-5` |
| `SobolTransmission` | Adaptive `noiseThreshold = 0.05` (`137.4 spp`) | `36.01` | `26.8%` | `43.8` / `49.1` | `2.27x` | `0.01004` | `0.01443` | `-3.80e-4` |
| `SobolTransmission` | Equal uniform `137 spp` | `35.91` | `26.8%` | `26.9` | `3.70x` | `0.02136` | `0.07450` | `-1.02e-5` |
| `SobolTransmission` | Adaptive `noiseThreshold = 0.02` (`202.6 spp`) | `53.12` | `39.6%` | `61.9` / `63.7` | `1.61x` | `0.00993` | `0.01486` | `-2.00e-4` |
| `SobolTransmission` | Equal uniform `203 spp` | `53.22` | `39.6%` | `37.1` | `2.68x` | `0.01707` | `0.05012` | `-1.79e-5` |
| `VeachMIS` (`640x360`) | Uniform `512 spp` | `117.96` | `100.0%` | `163.6` | `1.00x` | `0.30050` | `0.00691` | `+1.02e-4` |
| `VeachMIS` | Adaptive `noiseThreshold = 0.05` (`371.2 spp`) | `85.53` | `72.5%` | `127.8` / `128.7` | `1.28x` | `0.33089` | `0.00837` | `+4.31e-4` |
| `VeachMIS` | Equal uniform `371 spp` | `85.48` | `72.5%` | `118.3` | `1.38x` | `0.40664` | `0.01007` | `+1.20e-3` |
| `VeachMIS` | Adaptive `noiseThreshold = 0.02` (`467.9 spp`) | `107.80` | `91.4%` | `162.0` / `162.2` | `1.01x` | `0.30051` | `0.00695` | `+1.22e-4` |
| `VeachMIS` | Equal uniform `468 spp` | `107.83` | `91.4%` | `150.2` | `1.09x` | `0.32587` | `0.00777` | `+1.91e-5` |

Adaptive times are listed as `interleaved-with-full / interleaved-with-equal-uniform`. Speedup vs 512 uses the interleaved-with-full pair. Equal-budget uniform rows match path count rather than wall time and finish faster than their paired adaptive runs (`26.9 ms` vs `49.1 ms` on `SobolTransmission` at `0.05`, `37.1 ms` vs `63.7 ms` at `0.02`).

### Multi-sampler matrix (`512 spp` max, `noiseThreshold = 0.05`, `minSamples = 16`)

Variants were generated from `SobolCbox` and `SobolTransmission` by overriding `[sampler].type` in copies of each TOML file. Timings are medians of 3 interleaved rounds after 1 warmup round with `OPTIX_CACHE_MAXSIZE=0`. Every sampler is evaluated against the same `4096 spp` `Sobol` reference (`sample_offset = 0`) for each scene.

| Scene | Sampler | Path % (`avg spp`) | Uniform `512` (ms) | Adaptive (ms) | Speedup | Uniform `512` RMSE | Adaptive RMSE | Equal-budget RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `SobolCbox` | `independent` | `36.7%` (`187.7`) | `176.7` | `67.8` | `2.61x` | `0.00669` | `0.01387` | `0.01099` |
| `SobolCbox` | `sobol` | `35.8%` (`183.1`) | `182.0` | `67.2` | `2.71x` | `0.00233` | `0.00541` | `0.00455` |
| `SobolCbox` | `q02m3` | `39.3%` (`201.0`) | `180.3` | `72.5` | `2.49x` | `0.00259` | `0.00579` | `0.00439` |
| `SobolCbox` | `z02m3` | `39.8%` (`203.8`) | `187.6` | `76.4` | `2.46x` | `0.00257` | `0.00634` | `0.00443` |
| `SobolTransmission` | `independent` | `27.4%` (`140.4`) | `94.7` | `43.6` | `2.17x` | `0.01582` | `0.01651` | `0.03012` |
| `SobolTransmission` | `sobol` | `26.8%` (`137.4`) | `92.5` | `44.8` | `2.06x` | `0.00993` | `0.01004` | `0.02136` |
| `SobolTransmission` | `q02m3` | `27.7%` (`141.9`) | `98.5` | `46.1` | `2.14x` | `0.01117` | `0.01151` | `0.02148` |
| `SobolTransmission` | `z02m3` | `28.9%` (`147.7`) | `101.7` | `48.3` | `2.11x` | `0.01091` | `0.01098` | `0.02123` |

Methodological notes on the multi-sampler table:

- Because both the `sobol` runs and the `4096 spp` `Sobol` reference start at `sample_offset = 0`, `sobol` runs share their first `N` samples with the reference (`1 - N / 4096` MSE scaling against the reference, `0.875` at `512 spp`), whereas `independent`, `q02m3`, and `z02m3` are independent of the reference (`1 + N / 4096` scaling, `1.125` at `512 spp`, inflating non-`sobol` uniform `512` RMSE against that reference).
- On `SobolCbox`, `z02m3` exhibits `1.43x` higher adaptive RMSE than equal-budget uniform (`0.00634` vs `0.00443`) as unequal per-pixel sample counts and non-power-of-4 stopping points disrupt cross-pixel blue-noise net stratification.

### Radiance scaling sensitivity (`SobolCbox`, `512 spp` max, `noiseThreshold = 0.05`, `minSamples = 16`)

Light emission is scaled by `0.01x`, `1x`, and `100x`. Timings are medians of 3 interleaved rounds after 1 warmup round with `OPTIX_CACHE_MAXSIZE=0`. `Normalized RMSE` and `normalized bias` divide the linear RGB error against `scale * reference` by `scale`.

| Emission scale | Path % (`avg spp`) | Uniform `512` (ms) | Adaptive (ms) | Uniform `512` norm. RMSE | Adaptive norm. RMSE | Adaptive norm. bias |
|---:|---:|---:|---:|---:|---:|---:|
| `0.01x` | `3.1%` (`16.1`) | `184.5` | `7.8` | `0.00233` | `0.01876` | `+7.90e-5` |
| `1x` | `35.8%` (`183.1`) | `182.8` | `68.3` | `0.00233` | `0.00541` | `-7.58e-5` |
| `100x` | `71.4%` (`365.8`) | `184.3` | `135.2` | `0.00233` | `0.00374` | `-2.46e-5` |

With unit exposure in `isPixelConverged` (`flux/Scene/AdaptiveSampling.h`), scaling emission changes the stopping point:

- At `0.01x` emission, average samples drop to `16.1 spp` (`3.1%` of `512 spp`) and normalized RMSE rises `8.05x` relative to uniform `512 spp`.
- At `100x` emission, paths increase `1.99x` relative to `1x` (`71.4%` vs `35.8%`).

### Zero-Day production USD evaluation (`960x540`, `512 spp` max, `husk -R HdFLuxRendererPlugin`)

Rendered via `husk -R HdFLuxRendererPlugin` with `Sobol`, `Light Tree`, `flux:maxDepth = 8`, `flux:filterGlossy = 1.0`, `minSamples = 16`, and `OPTIX_CACHE_MAXSIZE=0`. Non-denoised timings are medians of 3 rounds with no separate discarded per-case warmup. In Round 1, equal-budget uniform runs executed sequentially after adaptive runs. Rounds 2 and 3 interleaved all cases. `flux:denoise = true` rows are single runs. The uniform `4096 spp` reference (`2,123,366,400` paths) took `22,240.7 ms`. Linear `R+G+B` intensity of the reference has mean `0.0032`, median `0.0013`, 90th percentile `0.0031`, 99th percentile `0.0276`, maximum `3.5674`, and `99.96%` of pixels below `1.0`.

| Mode | Avg spp (`Path %`) | Time (ms) | Speedup vs 512 | RelMSE | Trimmed RelMSE (`0.01%`) | sRGB `12x` RMSE | Mean bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform `512` | `512.0` (`100.0%`) | `2798.7` | `1.00x` | `0.00122` | `0.00106` | `0.0196` | `-5.84e-6` |
| `AS_ON_100%` (`1e-7`, `min=512`) | `512.0` (`100.0%`) | `2807.1` | `1.00x` | `0.01173` | `0.00107` | `0.0197` | `+4.24e-7` |
| Adaptive `0.05` | `36.0` (`7.0%`) | `269.1` | `10.40x` | `0.00268` | `0.00210` | `0.0339` | `-7.59e-5` |
| Equal uniform `36` | `36.0` (`7.0%`) | `200.8` | `13.94x` | `0.01840` | `0.01549` | `0.0434` | `+2.99e-6` |
| Adaptive `0.02` | `139.8` (`27.3%`) | `936.0` | `2.99x` | `0.00139` | `0.00119` | `0.0252` | `-7.66e-5` |
| Equal uniform `140` | `140.0` (`27.3%`) | `770.8` | `3.63x` | `0.00462` | `0.00418` | `0.0302` | `+5.74e-7` |
| Adaptive `0.01` | `348.3` (`68.0%`) | `2142.5` | `1.31x` | `0.00119` | `0.00104` | `0.0199` | `-1.46e-5` |
| Equal uniform `348` | `348.0` (`68.0%`) | `1901.8` | `1.47x` | `0.00183` | `0.00162` | `0.0223` | `+1.80e-7` |
| Adaptive `0.005` | `477.4` (`93.2%`) | `2777.0` | `1.01x` | `0.00121` | `0.00106` | `0.0194` | `-3.78e-6` |
| Equal uniform `477` | `477.0` (`93.2%`) | `2628.4` | `1.06x` | `0.00134` | `0.00116` | `0.0207` | `-2.26e-5` |
| Uniform `512` + `flux:denoise` | `512.0` (`100.0%`) | `2805.4` | `1.00x` | `0.00220` | `0.00079` | `0.0147` | `-2.17e-5` |
| Adaptive `0.02` + `flux:denoise` | `139.9` (`27.3%`) | `935.9` | `2.99x` | `0.00238` | `0.00091` | `0.0174` | `-7.06e-5` |
| Adaptive `0.01` + `flux:denoise` | `348.4` (`68.0%`) | `2127.7` | `1.32x` | `0.00204` | `0.00076` | `0.0151` | `-3.71e-5` |
| Adaptive `0.005` + `flux:denoise` | `477.4` (`93.2%`) | `2786.5` | `1.00x` | `0.00202` | `0.00076` | `0.0147` | `-2.49e-5` |

Observations on Zero-Day:

- Across separate `husk` processes, even identical `Uniform 512` runs (`Round 1` vs `Round 3`) differ across `0.0521%` of pixels (`max_diff = 1.0116`) due to run-to-run USD/Hydra scene sync ordering. `AS_ON_100%` `Round 1` caught one high-error outlier (`RelMSE = 0.01173`, `Trimmed RelMSE = 0.00107`), while `AS_ON_100%` `Round 3` matched `Uniform 512` (`RelMSE = 0.00121`, `Trimmed RelMSE = 0.00106`).
- At equal path count, `Adaptive 0.02` reduces `Trimmed RelMSE (0.01%)` by `3.51x` relative to `Equal uniform 140` (`0.00119` vs `0.00418`), while `Equal uniform 140` finishes `1.21x` faster in wall time (`770.8 ms` vs `936.0 ms`). `Adaptive 0.01` matches `Uniform 512` `Trimmed RelMSE` (`0.00104` vs `0.00106`) at `1.31x` speedup.
- Effective path throughput drops from `94.8 Mpaths/s` (`Uniform 512`) to `77.4 Mpaths/s` (`Adaptive 0.02`) and `69.4 Mpaths/s` (`Adaptive 0.05`).
- Adaptive runs exhibit negative `Mean bias` (`-7.66e-5` at `0.02`, shrinking to `-1.46e-5` at `0.01`).

#### Active-pixel compaction ordering breakdown (`960x540`, `512 spp`, unbiased integrator defaults)

Controlled 3-round interleaved comparison on Zero-Day (`960x540`, `512 spp`, `Sobol`, `Light Tree`, `flux:maxDepth = 32`, `flux:filterGlossy = 0.0`, `OPTIX_CACHE_MAXSIZE=0`, with adaptive variants using `flux:noiseThreshold = 0.02` and `flux:minSamples = 16`) separating compaction ordering, auxiliary kernel cost, and survivorship bias (remaining active pixels after easy pixels retire are inherently slower, longer-bouncing paths).

| Variant | Time (ms) | Throughput (Mpaths/s) | Throughput vs unordered |
|---|---:|---:|---:|
| Uniform `512` | `3205.2` | `82.8` | Baseline |
| Unordered warp-aggregated `atomicAdd` | `1480.7` | `67.4` | `0.0%` |
| `cub::DeviceSelect::Flagged` (scanline order) | `1451.2` | `68.8` | `+2.0%` |
| 2D Morton `cub::DeviceRadixSort::SortPairs` (Z-order curve) | `1432.5` | `69.6` | `+3.3%` |

Breakdown of the remaining throughput gap relative to uniform `512`:

- All non-raytracing stages across the 32 batches (`ScaleFilmChannels` `2.46 ms`, `CombineAdaptiveColor` `0.48 ms`, `EvaluateAdaptiveVotes` `0.42 ms`, `DilateAdaptiveMask` compaction `0.48 ms`, and `activeCounter` host readback `0.47 ms`) take `4.31 ms` total (`0.30%` of adaptive render time).
- Survivorship bias accounts for roughly `75%` to `80%` of the throughput drop from `82.8 Mpaths/s` (`Uniform 512`) to adaptive rendering, bounding the headroom available to 2D spatial reordering.

### `OptixFilmDenoiser` resolution benchmark

Standalone CUDA-event benchmark of `OptixFilmDenoiser::denoise` (`flux/Optix/OptixFilmDenoiser.h`) with `Color`, `Albedo`, `Normal`, and `DenoisedColor` channels on RTX 3090 (`OPTIX_CACHE_MAXSIZE=0`). One-time denoiser model weight initialization was warmed up before the timed loop. Each resolution reports `OptixFilmDenoiser` construction + setup latency, first invocation, steady median and min/max across 10 invocations after 3 warmups, and exact `OptixDenoiserSizes` from `optixDenoiserComputeMemoryResources` (`OPTIX_DENOISER_MODEL_KIND_AOV` with albedo and normal guides).

| Resolution | Setup (ms) | First invoke (ms) | Steady median (ms) | Steady min / max (ms) | State (MiB) | Scratch (MiB) | Total state + scratch (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `512x512` | `7.83` | `2.66` | `1.70` | `1.70` / `1.71` | `11.23` | `43.67` | `54.90` |
| `960x540` | `6.95` | `3.16` | `3.00` | `2.99` / `3.01` | `11.23` | `87.00` | `98.23` |
| `1920x1080` | `6.28` | `9.12` | `9.20` | `9.05` / `9.35` | `11.23` | `348.01` | `359.24` |
| `3840x2160` | `6.43` | `34.76` | `36.76` | `36.46` / `37.10` | `11.23` | `1392.04` | `1403.27` |

### Embree CPU vs OptiX GPU parity (`256x256`, `128 spp` max, `noiseThreshold = 0.05`, `minSamples = 16`)

Single non-interleaved run per mode verifying path-count and pixel-value parity between Embree and OptiX.

| Scene (`256x256`) | Embree uniform / adaptive (ms) | OptiX uniform / adaptive (ms) | Embree / OptiX adaptive paths | Path delta | Embree vs OptiX MAE / RMSE |
|---|---:|---:|---:|---:|---:|
| `SobolCbox` | `1562.9` / `1250.6` | `11.5` / `10.4` | `6,719,200` / `6,719,200` | `0.000%` | `1.20e-7` / `7.56e-6` |
| `SobolTransmission` | `467.8` / `311.1` | `7.1` / `5.7` | `3,563,600` / `3,563,664` | `-0.002%` | `6.72e-7` / `2.94e-5` |

## Not found

- Proprietary mathematical stopping formulas for Pixar RenderMan (`hider:adaptivemetric`, `hider:darkfalloff`, `hider:exposurebracket`), SideFX Karma (`Variance` pixel oracle and neighbor footprint), and Autodesk Arnold (`AA_adaptive_threshold`).
- Full PDF texts of Kirk and Arvo (1991), Mitchell (1987), Tamstorf and Jensen (1997), Rousselle et al. (2011, 2012), Li et al. (2012), Moon et al. (2014), Zwicker et al. (2015), and Vogels et al. (2018) were not opened directly.
- Equal-wall-time uniform comparisons at matched wall-clock budgets alongside equal-path-budget uniform comparisons on `SobolTransmission` and Zero-Day.
- Quantitative comparison of neighbor wake-up (re-activating retired pixels adjacent to unconverged pixels) vs monotonic retirement in FLux on scenes with rare fireflies or late-arriving caustics.
- Quantitative evaluation of non-unit exposure scaling, automatic `minSamples` heuristics, `4-split` estimators, or denoiser-guided adaptive stopping in FLux.
- Multi-run interleaved medians for Embree vs OptiX timing and for `flux:denoise` Zero-Day variants, full-frame `1920x1080` or `3840x2160` adaptive renders of Zero-Day, and independent-seed `Sobol` reference evaluation for the multi-sampler matrix.
- Behavior on GPU architectures other than Ampere `sm_86` (Turing `sm_75`, Ada `sm_89`, or Blackwell `sm_120`).
