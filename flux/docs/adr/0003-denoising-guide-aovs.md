# Estimate denoising guides along a separate path

## Context

Even a color-only render can pay for guides. In the [Cbox regression](../research/denoising-guide-aovs.md#color-only-cbox-regression), keeping feature weights in the radiance path increased the state that OptiX saved across traversal. A diffuse scene that requests only color should carry no guide state across bounces.

A primary hit on a mirror identifies the mirror. A denoiser also needs the edges of the reflected object. A glass pane poses the same problem for the view through it. A single sampled BSDF weight adds another source of noise when different lobes of a material have different colors.

A color render can omit both guides. A request for guides alone samples uniformly. When a render includes color, the guides must skip the pixels that [adaptive sampling](0002-adaptive-sampling.md) has retired. In the measured AI57_001 render, [16 guide samples denoise as well as 253](../research/denoising-guide-aovs.md#guide-samples).

## Decision

Estimate albedo and world-space normal together along a path that starts at the same camera sample as radiance. Give this estimate its own continuation rule. The material supplies directional albedo split by roughness before lobe selection. Resolve diffuse features at the hit and carry the unresolved weight along a direction sampled from the full BSDF. On a mixed material, that direction can come from a diffuse lobe. Use compressed emission when no scattering feature remains at an emitter or when the path sees the environment.

Let the requested film channels select the queries. Keep one active scene integrator. The guide query shares its depth limit and glossy regularization. It needs neither direct light sampling nor radiance roulette.

When the film holds color, the guides use the first 16 color sample indices of each active pixel and average those samples. Without color, they average every sample. `Film::Impl::getGuideSampleCount` owns this rule, and both backends derive the guide work and its normalization from it.

Give each OptiX query its own program. Build the guide pipeline on first use from the last synchronized scene. Both programs use the same material slot order.

Set the radiance depth limit once per OptiX launch. A film without color needs at most the primary hit from the path kernel. A zero radiance limit preserves depth and IDs and skips emission and scattering. Guides still use the scene depth limit.

## Consequences

- A glass pane can show the albedo and normal of the object behind it in Hydra. Depth and IDs still describe the primary hit. A weighted normal can have length below one.
- The directional albedo at a fixed hit is deterministic. The estimator can still vary with the camera sample and the sampled continuation. A sequential sampler can choose a different continuation for radiance because the two queries draw different numbers of samples.
- An albedo or normal output requested together with color averages at most 16 samples.
- Guide requests pay for another traversal and material evaluation. In the AI57_001 render averaging 253 color samples per pixel, 16 guide samples added 2% to render time and all 253 added about 30%. Color paths carry no feature weights. A shader module includes its guide callable even when no guide pipeline runs.
- Hand-written Slang materials must implement the guide query of [IBSDF](../../Shading/flux-material.slang). The [measurements](../research/denoising-guide-aovs.md) separate render time from compilation.

## Alternatives

- In the inspected AI57_001 crops, using every color sample for guides gave no visible gain over 16. One guide sample left steps in the wire mesh and four left noise in glass.
- Keeping guides in the radiance loop shares surface hits, but extends live state across traversals and couples the termination of two different estimates.
- Compiling both ray generation programs in one module makes a color-only render pay for both entry points. Separate modules let the backend defer that cost without switching specializations when buffers alternate.
- Binding guide and adaptive flags as OptiX compile-time constants also reduced [Cbox render time](../research/denoising-guide-aovs.md#color-only-cbox-regression). The flags belong to the output buffer. Switching to a buffer with different flags then requires recompilation or a cache of specialized programs.
- Separate primary and denoising AOVs would preserve both views of a mirror. They require additional storage and a second pair of output bindings when both are requested. The current consumers share one pair.
