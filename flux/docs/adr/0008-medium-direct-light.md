# Trace a shadow ray at a scatter only where phase sampling falls short

## Context

At a medium scatter, a path samples a light and a direction of the phase function, and combines the two. Every light sample costs a shadow ray, which tracks the whole medium up to the light. Under a wide sky the phase function covers most directions at least as densely as light sampling does, so many of these rays add little.

## Decision

Take a direction that the phase function samples with the PDF p, and light sampling with the PDF p_l, which includes the choice of the light. The phase sample gets the weight

> min(1, p / p_l),

and the light sample gets the rest. Where the rest is zero, the path traces no shadow ray. A light that the phase function cannot reach, such as a point, gets its full contribution from light sampling.

Surfaces keep the power heuristic.

## Consequences

The weights add to one in each direction, so the estimate stays unbiased. Small and bright lights keep their samples, since there p_l is much larger than p.

On an RTX 3090 with OptiX at 64 samples per pixel, the product of time and mean squared error falls to 0.65 of its value for a cloud with an isotropic phase function under a sunset sky. It falls to 0.97 for a forward-scattering cloud under a hard sun.

## Alternatives

- The power heuristic, as at a surface. It traces a shadow ray for almost every scatter.
- No light samples at a scatter. It saves the most work under a uniform sky, and leaves small bright lights with much noise.
- A light sample at random scatters only. A warp of GPU threads still waits for the few shadow rays that remain.
