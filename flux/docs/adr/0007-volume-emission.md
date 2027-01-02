# Estimate volume emission at two points of each flight

## Context

A medium can emit light, as a flame does. A thin flame has little extinction, so few paths scatter in it. A flame can also lie outside the smoke, where the extinction is zero. A dense fireball shows only its surface.

MaterialX gives the emission of a volume as radiance per unit length, in W/(m³·sr). It is a term of its own in the equation of transfer, apart from the absorption. The principled volume of Cycles also keeps its emission apart from the density.

## Decision

**Quantity.** A medium adds the radiance L to a ray per world unit, whatever its density. A path gathers it under the depth limit that applies to the emission of a surface at the end of the same ray.

**Flight.** Sample the free flight first, from the extinction alone. Let W be the weight of this sample before the albedo. At a given position, count flights that end before it as contributing zero. The expected W there is the transmittance to that position. So W times the emission along the flight needs no transmittance of its own.

**Two points.** Estimate the emission along the flight at two points:

- x, drawn along the flight with the PDF m(x)/A. Here m is a majorant of the emission, and A is the integral of m along the flight.
- y, the point where the flight scatters, if it does.

The balance heuristic shares each position between the two, in each color channel. The scatter covers a position at the rate σ, which is the extinction there. The drawn point gets the rate

> q = m / (P + m·R),

where P is the integral of m from the start of the ray to the position, and R is the distance from there to the end of the ray. This is the PDF that x would have on a flight to the end of the ray, if m kept its value up to there. The estimate is

> W · [ L(x) · A/m(x) · q(x)/(q(x) + σ(x)) + L(y)/(q(y) + σ(y)) ].

The shares q/(q + σ) and σ/(q + σ) add to one at each position. So the estimate is unbiased for any positive q that depends on the position alone. A also depends on where the flight ends, so q cannot use it.

**Filter.** The extinction and the emission at a position come from the same draw of the stochastic filter, so the shares add to one for each voxel too. At y, that is the draw that accepted the scatter.

**Majorant.** The emission has a majorant grid of its own, which only chooses x and the shares. A bound that is too low adds noise and no bias, as long as it is positive wherever the emission is.

## Consequences

Emission does not affect the sampled scattering distance. A medium without emission needs no emission queries. For a grid, the estimator walks the emission bricks along the flight, reads the emission at two positions at most, and reads the extinction at one.

A one-dimensional program compared the estimates with 2 million samples for each profile and 16 bricks. The table gives the variance of one estimate divided by the squared integral.

| Profile, with its optical depth | y alone | x alone | This decision |
| --- | --- | --- | --- |
| Thin flame, 0.08 | 27 | 0.26 | 0.37 |
| Flame outside the smoke, 1.25 | Misses the flame | 0.15 | 0.15 |
| Flame front at the start of even smoke, 2 | 7.5 | 0.04 | 3.1 |
| Medium with a colored extinction, 3.2 | 4.2 | 2.6 | 2.1 |
| Thin sheets of flame between filaments of soot, 3.8 | 188 | 15 | 15 |
| Hot core in soot, 8 | 13 | 30 | 13 |
| Fireball with emission in proportion to density, 15 | 0 | 1.9 | 0.007 |

Two cases are weak:

- Dense soot in front of a flame. Most flights end before they reach the flame.
- A flame front with empty space behind it. The rate q takes the emission to go on to the end of the ray, so q is too low in the front. The scatter then gets a large share there, although x alone has less noise.

A path finds the emission only along its own rays. A small or distant flame lights a surface with much noise.

Where the albedo varies, an emission in proportion to the absorption needs the product in its own grid.

## Alternatives

- Emission as σ_a L, as in pbrt-v4. A flame outside the smoke then needs a false density.
- x alone. Its estimate grows with the random length of the flight, which is noise inside smoke that glows.
- For q, the PDF of x on a flight to the end of the ray, with the true majorant. It gives 0.03 for the flame front in the table, and lowers the error at equal samples by 3 to 8% on four fires. The walk then always goes to the end of the ray, and at equal time the error is 10 to 16% higher on three of them and 1% lower on the thinnest.
- Every tentative collision of the tracker as a further point. On the same fires, it lowers the error of none and takes 31 to 107% more time.
- A sum over the tentative collisions alone, with a majorant raised to cover the emission, as in Cycles and in [Huang et al. 2021](https://doi.org/10.1145/3450623.3464644). The bounds of both volumes then share one grid, which changes with the extinction, the scale of the emission, and the transform. Shadow rays need a second grid, a density that is no grid needs a tracker, and how far to raise the majorant has no right answer.
- A point on the whole ray, times an estimate of the transmittance to it. Most points in a fireball lie too deep to be seen, and it tracks the ray a second time.
- The integral over every voxel between two vertices, as in [Simon et al. 2017](https://doi.org/10.1111/cgf.13228). It has no variance from choosing a position on the flight, and visits each voxel.
- Light sampling that aims at the emission, as MoonRay does for every ray but those of the camera. It would serve the small and distant flame, and can join this estimate through multiple importance sampling.
