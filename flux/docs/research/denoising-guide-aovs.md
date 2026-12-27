# Denoising guides on an RTX 3090

## Color-only Cbox regression

[The Cornell box](../../Tests/Fixtures/Cbox/Cbox.toml) exercises a diffuse scene that requests no guides. The performance question is whether a color render pays for deferring guide features through glass or mirrors.

In the earlier implementation at `58c4498d7`, `PathState::featureThroughput` kept three floats live across radiance and shadow traversal. In `flux/Optix/OptixMegaKernel.cu`, `shade` and `shadeMiss` read them through `hasActiveGuide`. With independent sampling, the OptiX compiler reported 128 bytes of continuation stack and 308 bytes of continuation spills at the parent `b1cc8f972`. Those figures were 160 and 347 bytes with guide continuation in the radiance loop. Median CLI render time over three runs per revision rose from 100.2 to 114.5 ms. Both builds included the earlier adaptive scheduler at `6f647e907`.

### Color-only measurements

One Nsight Systems session ran `flux scene.toml --backend optix --log-level info` at 512 × 512 and 256 samples per pixel with power light sampling and adaptive sampling disabled. The CUDA and OptiX caches were off. Eight rounds rotated and reversed the build order. The earlier baseline used its original scene with `rr_prob = 0.95`. Later revisions use the integrator's roulette rule. The table gives medians in milliseconds. The kernel columns sum eight `optixLaunch` durations per render. The CLI columns include the first CUDA library load but exclude OptiX pipeline setup.

| Build | Independent CLI | Independent kernel | Sobol CLI | Sobol kernel |
| --- | ---: | ---: | ---: | ---: |
| Earlier baseline, `ab010206c` | 107.20 | 96.11 | 97.15 | 86.90 |
| Bound value prototype on `d9f74785b` | 101.10 | 89.64 | 93.05 | 81.77 |
| Mainline baseline, `2ad2216fc` | 216.95 | 87.57 | 215.55 | 83.95 |
| [Guide integrator](../adr/0003-denoising-guide-aovs.md), `70f651c19` | 99.75 | 88.16 | 93.55 | 81.70 |

Compared with `ab010206c`, CLI render time fell by **6.95% for independent sampling and 3.71% for Sobol**. Kernel time fell by 8.27% and 5.98%. Both timers favored the guide integrator in all eight pairs for each sampler.

Relative to `2ad2216fc`, the independent kernel took 0.68% longer at the median and won four of eight pairs. The Sobol kernel took 2.67% less time and won seven pairs. Both saved images matched the mainline RGB values exactly. Relative to the bound value prototype, the guide integrator saved 1.35 ms of CLI time with independent sampling and took 0.50 ms longer with Sobol.

For independent sampling, the median wall time reported for OptiX compilation and linking was 257.65 ms at `ab010206c` and 271.45 ms at `70f651c19`. For Sobol it was 281.90 and 285.35 ms respectively. The [link timer](../../Optix/OptixContext.cpp) at `2ad2216fc` stopped before the shader binding table was built. In the guide builds, [program construction](../../Optix/OptixProgram.cpp) includes packing the records and submitting their upload. This difference also applies to the Zero-Day comparison below.

### What the two specializations remove

The bound value prototype at `d9f74785b` added two launch flags. In a separate four-round trace, both flags were false in every launch. Only the bound value entries in `OptixMegaKernelModule::buildModule` varied. Each entry lets the compiler eliminate the corresponding branches.

| Flags bound to false | Independent kernel (ms) | Sobol kernel (ms) |
| --- | ---: | ---: |
| Neither | 105.86 | 93.66 |
| `hasGuideChannels` | 93.39 | 83.17 |
| `adaptiveSampling` | 98.79 | 88.44 |
| Both | 86.29 | 81.68 |

With independent sampling, binding the guide flag alone reduced continuation spills from 339 to 300 bytes. Binding both reduced them to 284 bytes. Binding the adaptive flag as well saved a further 7.10 ms on this scheduler. The mainline scheduler differs from the one in this experiment.

### Color checks and CUDA loading

[OptixHandler](../../Optix/OptixHandler.cu) sets the radiance depth limit to zero when the film omits color. [The path kernel](../../Optix/OptixMegaKernel.cu) uses its ordinary depth checks for emission and continuation. A two-round test on independent Cbox held guide traversal separate and varied the radiance kernel. Fixing the color request at compile time removed the per-hit color checks. Median kernel time fell from 90.41 to 86.13 ms. Removing only the adaptive path and accumulation branches gave 92.26 ms in the same run.

In a separate run with `--log-level debug`, both `2ad2216fc` and `7684ae8ce` reported 128 bytes of continuation stack and 276 bytes of spills for independent sampling. Both reported 96 and 252 bytes for Sobol.

[OptixAccumulationBuffer::pImpl::prepareFilm](../../Optix/OptixAccumulationBuffer.cu) clears and rescales film channels in a separate CUDA translation unit from adaptive compaction. In the color-only trace, median `cuLibraryLoadData` time for independent Cbox was 128.13 ms on `2ad2216fc` and 11.15 ms on `70f651c19`. This accounts for most of the CLI time difference between the two mainline builds.

## Surface features

In Cycles at `6abef8c62`, `film_write_denoising_features_surface` in `src/kernel/film/denoising_passes.h` uses two smooth transitions. The first assigns a diffuse weight as GGX alpha goes from 0 to 0.15. The second resolves features at the hit as the diffuse share of the albedo goes from 0 to 0.5. Cycles transforms the normal to camera space. FLux keeps the [film normal](../../Scene/Film.h) in world space.

### Native Principled sheen

With a black base, unit IOR and sheen enabled, [Principled](../../Shading/PrincipledBSDFImpl.h) can scatter light even when its base and Fresnel terms vanish. The guide adds sheen to the diffuse feature using the same tint, strength and metallic factor as the BSDF.

For unit white sheen the directional albedo integrates `(1 − |wi · h|)⁵ |wi · n|` over the incoming hemisphere. Here `h` is the normalized half vector. At normal incidence the integral is about 0.0002573. A least-squares quartic in `1 − |wo · n|` fits 101 equally spaced view cosines from 0 to 1. Each integral used 256-point Gauss–Legendre quadrature in both incoming cosine and azimuth. With coefficients rounded to five decimal places, the largest absolute error at 200 separate midpoint cosines was 0.0000231 against 320 × 320 quadrature.

## Image error

The image and guide-request studies used the earlier guide build `7684ae8ce`, before the native sheen correction. The measurements compare primary hits at `2ad2216fc` with [separate guide paths](../adr/0003-denoising-guide-aovs.md) at `7684ae8ce`. Houdini 22.0.466 ran `husk --gpu -R HdFLuxRendererPlugin` on frame 1 with Sobol sampling, the light tree and uniform sample counts. Each scene has one denoised image per build at 16 samples per pixel and one shared, undenoised reference from the primary-hit build at 512 samples per pixel.

Relative mean squared error (RelMSE) averages `(value - reference)² / (reference² + 0.01)` over linear RGB components. The trimmed mean excludes errors above each image's own 99.99th percentile.

| Scene | Primary hit RelMSE | Guide path RelMSE | Change | Change after trimming |
| --- | ---: | ---: | ---: | ---: |
| glass_box, 640 × 480 | 0.00166203 | 0.00154203 | −7.22% | −6.42% |
| Zero-Day, 960 × 540 | 0.00040847 | 0.00033744 | −17.39% | −14.02% |

## Guide samples

AI57_001 is an interior with mirrors, glass and wire mesh. Houdini 22.0.466 rendered it at 2560 × 1440 with the wavefront scheduler, the light tree, a target of 256 samples per pixel and adaptive sampling at a threshold of 0.03. The color averaged 253 samples per pixel. In this probe each guide sample repeated one of the first N samples of its pixel.

The reference is one undenoised render at 1024 samples per pixel with other sample indices. RelMSE is defined as above, without the largest 0.1% of the errors. The reference has noise of its own, so compare rows only by their differences. Edge pixels are the 17% where the albedo changes most between neighbors. Specular pixels are the 20% where most guide paths continue past the first hit.

| Guide samples | All pixels | Edge pixels | Specular pixels |
| --- | ---: | ---: | ---: |
| 253 | 0.12368 | 0.20014 | 0.15633 |
| 32 | 0.12371 | 0.20064 | 0.15646 |
| 16 | 0.12378 | 0.20078 | 0.15649 |
| 4 | 0.12457 | 0.20561 | 0.15781 |
| 1 | 0.12854 | 0.23156 | 0.16463 |

In enlarged crops of the areas that changed most, no difference was visible between 16 and 253 guide samples. In those crops, noise appeared in glass at 4 samples and the wire mesh broke into steps at 1 sample.

Render time on an RTX 3090 was 4.85 s without guides. It was 4.94 and 4.95 s with 16 guide samples, and 6.26 and 6.28 s with guides at every sample.

## Guide requests and compilation

In a separate session, the two mainline builds ran `flux scene.toml --backend optix --spp 256 --log-level debug` on Cbox. A local CLI adapter requested albedo and normal together. CUDA and OptiX caches were disabled. The table gives median CLI render times in milliseconds over five rounds with alternating build order.

| Sampler | Primary hit, color only | Guide path, color only | Primary hit, with guides | Guide path, with guides |
| --- | ---: | ---: | ---: | ---: |
| Independent | 214.3 | 96.7 | 225.2 | 108.1 |
| Sobol | 214.3 | 94.1 | 218.4 | 104.9 |

[OptixContext::getGuideProgram](../../Optix/OptixContext.cpp) took a further 166.5 ms for independent sampling and 182.6 ms for Sobol on first use. The render timer excludes that setup.

The same command also rendered the [Principled](../../Tests/Fixtures/Cbox/PrincipledCbox.toml) and [MaterialX](../../Tests/Fixtures/Cbox/MtlxCbox.toml) variants. At `7684ae8ce`, toggling guides left RGB unchanged in all four diffuse and MaterialX image pairs. Each Principled pair differed in one RGB component by at most 2.99 × 10⁻⁸. Across the two mainline builds, the L2 norm of the Principled color difference divided by the baseline image norm was 2.94 × 10⁻⁶ for independent sampling and 5.61 × 10⁻⁷ for Sobol.

A color-only Zero-Day run at 64 samples per pixel compiled 12 shaders. Over three interleaved rounds, median wall time for compilation and linking in [CompileStats::log](../../Optix/OptixContext.cpp) was 3.53 s for primary hits and 4.73 s for guide paths. Summed NVRTC times across parallel workers were 13.53 s and 24.78 s. The render timer reported medians of 538 and 413 ms.

## Not found

These runs cover one GPU and three external scenes in addition to the Cornell boxes. They give no estimate of variation across seeds or denoised error at equal wall time. The guide sample counts cover one scene and one view, without depth of field or motion blur. The timings do not cover warm caches or interactive edits.
