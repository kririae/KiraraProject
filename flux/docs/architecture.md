# Architecture

How FLux applies the [design skill](../../.agents/skills/design/SKILL.md) to its layers, its references, and its scene.

## Layers

- FLux core never depends on Hydra. Its API ends at core types, such as `Film`, and hdFLux adapts them to Hydra.
- hdFLux is a general Hydra delegate. Houdini is its first host application. hdFLux adapts to the convention of a host in one place, and names the host there.
- hdFLux follows the structure of hdEmbree, the example delegate of USD.
- [ADR 0005](adr/0005-usd-preview-surface.md) describes how hdFLux translates USD preview shader networks into MaterialX at the Hydra boundary.

## References

- For Hydra, consult the references in this order: hdEmbree, Cycles, hdPrman, and arnold-usd.
- For rendering behavior outside Hydra, such as how to handle bad content, consult Cycles, Arnold, RenderMan, Karma, OpenImageIO, pbrt, and Mitsuba.

## Scene

- The scene, meaning the `Context` and its objects, is the source of truth. An edit of the scene that throws leaves the scene unchanged.
- A backend, such as `OptixHandler`, holds state derived from the scene. Once a backend has thrown from a sync or a render, its caller does neither with it again, and recovers by creating a new backend. A backend keeps no rollback, staging copy, or other means to return to its state before a failure.
- The arrays of a mesh carry no layout that a backend requires, and a backend adapts at its own boundary, as [ADR 0001](adr/0001-mesh-array-layout.md) says.

## Backends

- Empirical notes on OptiX compute pipelines and inline ray queries are in [optix-compute-pipeline](research/optix-compute-pipeline.md).
- Empirical notes on adaptive sampling are in [adaptive-sampling](research/adaptive-sampling.md), and its design decision is in [ADR 0002](adr/0002-adaptive-sampling.md).
- [ADR 0003](adr/0003-denoising-guide-aovs.md) describes how the backends estimate denoising guides. See the [image error and timing measurements](research/denoising-guide-aovs.md).
- Empirical notes on temporal denoising, which reuses the previous image, are in [temporal-denoising](research/temporal-denoising.md).
- [ADR 0004](adr/0004-udim-textures.md) describes how UDIM multi-tile textures are discovered, stored, and sampled across OptiX and Embree.
- [ADR 0006](adr/0006-light-selection.md) explains how the light tree splits direct light samples between infinite and bounded lights.
- [ADR 0007](adr/0007-volume-emission.md) explains how a path gathers the emission of a medium.
- [ADR 0008](adr/0008-medium-direct-light.md) explains when a path samples a light at a medium scatter.
- [ADR 0009](adr/0009-blackbody-emission.md) explains how a grid of temperatures becomes the emission of a medium.
