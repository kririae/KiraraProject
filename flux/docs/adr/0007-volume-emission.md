# Sample volume emission once per ray segment

## Context

A medium can emit light, as a flame does. A thin flame has little extinction, so few paths scatter in it. A flame can also lie outside the smoke, where the extinction is zero. A dense fireball shows only its surface.

MaterialX gives the emission of a volume as radiance per unit length, in W/(m³·sr). It is a term of its own in the equation of transfer, apart from the absorption. The principled volume of Cycles also keeps its emission apart from the density.

## Decision

**Quantity.** A medium adds the radiance L_e to a ray per world unit, whatever its density. A path gathers it under the depth limit that applies to the emission of a surface at the end of the same ray segment.

**Estimate.** The segment ends at the first medium scatter or the end of the ray, whichever comes first. Draw one position x on that segment in proportion to a majorant of the emission. The path gains L_e(x) / p(x) times its throughput, where p is the probability density of x. Use the throughput after sampling the medium distance and before applying the albedo.

At a given position, count paths that end before it as contributing zero. The expected throughput there is the initial throughput times the transmittance to that position. The estimator therefore needs no separate transmittance query.

**Majorant.** The emission has a majorant grid of its own. The majorant only chooses x. A bound that is too low adds noise and no bias, as long as it is positive wherever the emission is.

## Consequences

Emission does not affect the sampled scattering distance. A nonemissive medium needs no emission queries. For a grid, the estimator walks the emission bricks along the segment and reads the field at the sampled position.

When the majorant bounds the field, the sample is at most the integral of the majorant over the segment times the throughput.

A one-dimensional program compared estimates with 480 thousand samples for each profile and 16 bricks. The table gives the variance of one estimate divided by the squared integral, times the average number of lookups of a voxel. Lower is better. The raised majorant is an alternative below, with the best of three heights for each profile. The program does not measure time.

| Profile, with its optical depth | Raised majorant | This decision |
| --- | --- | --- |
| Thin flame, 0.08 | 2.5 | 0.29 |
| Flame outside the smoke, 1.25 | 2.5 | 0.30 |
| Flame front in even smoke, 2 | 2.5 | 0.08 |
| Hot core in soot, 2.4 | 10 | 8.4 |
| Hot core in soot, 8 | 43 | 75 |
| Medium with a colored extinction, 3.2 | 7.7 | 8.8 |
| Fireball with emission in proportion to density, 15 | 2.9 | 8.3 |
| Thin sheets of flame between filaments of soot, 3.8 | 31 | 163 |

Dense soot is the weak case. Most rays scatter before they reach the flame and collect no emission from it.

A path finds the emission only along its own rays. A small or distant flame lights a surface with much noise.

Where the albedo varies, an emission in proportion to the absorption needs the product in its own grid.

## Alternatives

- Emission as σ_a L, as in pbrt-v4. A flame outside the smoke then needs a false density.
- A sum over the tentative collisions of the tracker, with a majorant raised to cover the emission, as in Cycles and in [Huang et al. 2021](https://doi.org/10.1145/3450623.3464644). The bounds of both volumes then share one grid, which changes with the extinction, the scale of the emission, and the transform. Shadow rays need a second grid, a density that is no grid needs a tracker, and how far to raise the majorant has no right answer.
- A second sample at the scatter that ends the segment, combined with x by the balance heuristic. It lowers the fireball from 8.3 to 0.07, and raises the thin flame from 0.29 to 0.53. It needs a walk along the whole ray, and one draw of the filter that serves the emission and the extinction alike.
- A point on the whole ray, times an estimate of the transmittance to it. Most points in a fireball lie too deep to be seen, and it tracks the ray a second time.
- The integral over every voxel between two vertices, as in [Simon et al. 2017](https://doi.org/10.1111/cgf.13228). It has no variance from choosing a position on the segment, and visits each voxel.
- Light sampling that aims at the emission, as MoonRay does for every ray but those of the camera. It would serve the small and distant flame, and can join this estimate through multiple importance sampling.
