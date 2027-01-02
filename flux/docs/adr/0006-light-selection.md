# Split direct light samples by estimated irradiance

## Context

A wall can hide the sun and sky from an interior vertex. The light tree knows the positions and emission cones of bounded lights, but it cannot see the wall. A split that favors infinite lights can leave a nearby lamp almost unsampled.

## Decision

In tree mode, compare two estimates of unoccluded irradiance at each vertex.

- S sums the normal-incidence irradiance of each distant light and one quarter of the integral of environment radiance over the sphere. The latter averages irradiance over receiver orientations and gives πL for a constant radiance L. Use the same weights to choose among infinite lights.
- T is the importance of the root of the bounded light tree divided by π. A one-sided diffuse patch of area A has power πAL. Dividing by π recovers the far-field factor AL before the cosine and distance terms.

Give infinite lights weight min(S, T) against T. This reserves at least half the samples for the tree wherever it has positive importance. If the tree is empty, or has zero importance while S is positive, give all samples to the infinite lights. Sampling and the probability used for multiple importance sampling share this choice.

## Consequences

The scene radius drops out of tree selection. Power mode keeps its scene-wide distribution. The cap can increase outdoor noise when a small lamp competes with a visible sky.

The tree stores power. For a point or a uniformly emitting sphere, power is 4π times intensity. Dividing by π can make the far-field estimate four times too high and favor the tree. The bound on this factor concerns the power conversion alone. The root also approximates distances and directions for groups of lights.

The group choice and the choice within the infinite group share one 24-bit draw. A distant light can have positive nominal probability and still be unreachable. For example, let S = 2 with equal weights for the sky and sun. A point of intensity 16 at distance 1/1024 along the negative receiver normal gives T = 2²⁶. Only zero selects the infinite group, and it selects the sky. Direct sampling is the only way to reach the sun, so its contribution is lost.

On an RTX 3090, hdFLux rendered two sample ranges per scene, alternating total power and the irradiance split. Both used the same MIS calculation. Noise here is the RMS difference of the two images divided by √2, with RGB averaged per pixel. This measures variation between ranges. Neither image is a reference.

| Scene | Total power | Irradiance split |
| --- | --- | --- |
| AI57_001, 2560 × 1440, 64 spp, offsets 0 and 64 | 24.91% black, noise 0.4534, 194 Mpaths/s | 4.79% black, noise 0.4458, 173 Mpaths/s |
| Three boxes under a sun and sky with a small rectangular lamp, 1920 × 1080, 256 spp, offsets 0 and 4096 | Noise 0.001962, 1082 Mpaths/s | Noise 0.001953, 1090 Mpaths/s |

Black means all three channels were zero. The outdoor average hides local differences. Across 120 × 120 pixel tiles with nonzero baseline noise, the ratio of split noise to total power noise ranged from 0.51 to 1.69.

## Alternatives

- Total power weights infinite lights by the projected area of the scene. Extending the scene can suppress sampling of a lamp without changing the illumination at the vertex.
- A fixed equal split spends half the samples on the sky even where a nearby emitter dominates.
- Learned visibility could account for walls. It needs observations and state that the irradiance estimates avoid.
