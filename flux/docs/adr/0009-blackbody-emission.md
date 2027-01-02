# Emit black bodies from a grid of temperatures

## Context

A fire simulation gives a grid of temperatures, or of a flame intensity that an artist maps to temperatures. The emission of a medium is a color, so such a grid has to become a color somewhere. A grid of colors takes more memory than a grid of one number per voxel. It also fixes the range of temperatures before the render.

The visible light of a black body falls much faster than its total power as it cools. From 2900 to 1000 K, the total power falls to 0.014 of its value, and the luminance to 1.2e-7.

## Decision

**Volume.** A `BlackbodyVolume` is a kind of volume. It reads a grid, and gives the color of a black body at the temperature of each voxel. [ADR 0007](0007-volume-emission.md) applies to it unchanged.

**Temperature.** The temperature is linear in the voxel. The scene gives two temperatures, and optionally the voxels they belong to. A voxel of zero gives no light, since it is the background of the grid.

**Brightness.** The color has the luminance of one at the second temperature, and the luminance of a black body relative to it at any other. The scale of the emission then sets the brightness of the hottest flame, and the temperatures set the contrast.

**Color.** Each Rec. 709 channel is Planck's law at one wavelength,

> a / (exp(b / T) − 1),

where T is the temperature in kelvin:

| Channel | Wavelength | a | b |
| --- | --- | --- | --- |
| Red | 628 nm | 0.5989 | 22910 K |
| Green | 539 nm | 1 | 26693 K |
| Blue | 436 nm | 2.7639 | 32999 K |

The wavelengths and the factors a are a least-squares fit from 1000 to 10000 K, to the spectrum of a black body under the CIE 1931 observer, with its negative channels set to zero.

**Order.** The kernel maps the voxel that the stochastic filter chose, and not an average of voxels. The expected color is then the same as for a grid of colors.

**Majorant.** The temperature rises with the voxel, and no channel falls as the temperature rises. So the color of the largest voxel in a brick bounds the brick.

## Consequences

Between any two temperatures from 1000 to 10000 K, the ratio of the luminances is within 12% of the true ratio, and within 6% from 1500 K up. The table compares the colors at a luminance of one.

| Temperature | Fit | Black body |
| --- | --- | --- |
| 1000 K | 4.17, 0.16, 0.00 | 4.60, 0.04, −0.09 |
| 2000 K | 2.53, 0.64, 0.08 | 2.52, 0.65, 0.02 |
| 2900 K | 1.83, 0.83, 0.26 | 1.82, 0.83, 0.25 |
| 6500 K | 1.06, 0.98, 1.02 | 1.04, 0.98, 1.04 |
| 10000 K | 0.90, 0.99, 1.41 | 0.87, 0.99, 1.43 |

For an explosion of 2560 by 1440 pixels on an RTX 3090 with OptiX, a grid of temperatures takes 167 MB where the grid of colors took 920 MB. At 64 samples per pixel, the mean times of four renders with each are within 1%, and a single render varies by 4%.

A change of the temperatures rebuilds the majorant grid of the emission.

A black body cannot be a density, since the trackers of the extinction read the voxels themselves. A medium takes it as a density of zero.

Where a grid holds the amount of flame rather than its temperature, a small voxel still has the first temperature. Trails of thin smoke then glow if that temperature is high.

## Alternatives

- A grid of colors made before the render. It takes the memory above, and a new grid for each range of temperatures.
- A brightness of T⁴, as in the principled volume of Cycles. It is the total power, most of it infrared. A flame at 1000 K then gets 0.014 of the brightness at 2900 K, where a real one gives almost no visible light.
- A temperature as a property of the medium, next to its density, as in pbrt-v4 and Cycles. Each medium then carries the temperature and its mapping, and the estimator has to know of both.
- The sum of four wavelengths for each channel. The largest error falls to 0.0014, but some factors are negative. A channel can then fall as the temperature rises, and the largest voxel no longer bounds a brick.
- A table of colors over the temperature. It can follow the black body as closely as its size allows, and adds a buffer that each backend has to own.
