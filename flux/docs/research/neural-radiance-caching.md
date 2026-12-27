# Neural radiance caching

Path tracing turns the problem of lighting one surface into a sequence of lighting problems at other surfaces. To shade a point on a table, a path tracer might send a ray toward a wall. To find out how much light the wall reflects back toward the table, it has to estimate how the wall itself is lit. A ray from a different point on the table may land a few millimeters away and start much the same calculation again.

The two rays usually hit different points. On a matte wall under soft illumination, they may still receive almost the same answer. A radiance cache exploits this regularity by estimating the answer from other paths that have already visited the scene. [Křivánek et al.](https://dcgi.fel.cvut.cz/wp-content/wpallimport-dist/publications/pdf/publications-2005-krivanek-tvcg-rceg-paper.pdf) cache incoming radiance on glossy surfaces and interpolate between sparse records.

## What the cache learns

A path tracer can also cache outgoing radiance, the light leaving a surface point in a given direction. On a glossy wall the direction matters. A small change in angle can bring the reflection of a window into view. Even on a matte wall, two nearby points can lie on opposite sides of a shadow.

A neural radiance cache (NRC) fits a function to these observations. In [Müller et al., Real-time Neural Radiance Caching for Path Tracing](https://research.nvidia.com/publication/2021-06_real-time-neural-radiance-caching-path-tracing), the network takes a position, outgoing direction and local surface properties such as the normal, roughness and reflectance. It predicts the scattered part of the outgoing radiance. The renderer accounts for emission at the hit separately. A [neural BSDF](neural-bsdf.md) describes how a material scatters incident light. The cache learns the result of lighting that material in a particular scene.

A path that queries the cache at the wall can end there. Its estimated contribution to the pixel is $P + W \widehat{L}$, where $P$ is the light already accumulated, $W$ is the weight carried by the path, and $\widehat{L}$ estimates the scattered radiance at the wall toward the table. If the prediction is too bright, the excess reaches the pixel multiplied by $W$. A systematic error can persist even as more camera paths are averaged.

## Where the training examples come from

If every path stopped at the wall, how would the network learn what illuminates it? Müller et al. let a small fraction of paths continue after the renderer has used the prediction for the image. The extra work supplies training examples.

![The camera path hits the table and then the wall. A prediction at the wall supplies the image. An extra bounce to the floor supplies training targets for both the wall and the table.](neural-radiance-caching.svg)

*An example of the split in [Müller et al., Figure 2](https://arxiv.org/pdf/2106.12372#page=4). Blue arrows follow the renderer's queries. Orange arrows show how the renderer computes training targets in reverse order.*

At the wall, a shadow ray checks whether the ceiling light is visible. The path also samples a bounce toward the floor, where it queries the cache again. The renderer combines the direct light at the wall with the weighted estimate from the floor to form a training target for the wall. That estimate in turn contributes to the target for the table. The training path reuses the intersections and shading computations that already brought the camera path to the wall.

This procedure lets the network propagate light over many bounces through successive updates. It can also propagate errors. To bring in observations independent of the network, the authors trace one in every 16 training continuations without another cache query, using Russian roulette to terminate the path.

## Where should a path stop?

If the path ends at the table, the network must resolve even a sharp shadow cast across its surface. Trace to the wall first and the renderer has already sampled the table's direct lighting and chosen a bounce direction. Even an exact answer at the wall leaves the random choice between a sunlit wall and a dark corner in the image.

This tradeoff motivates the path spread criterion in [section 3.4 of the paper](https://arxiv.org/pdf/2106.12372#page=5). A narrow reflection can preserve fine detail over several bounces. A diffuse bounce can spread the contribution over a large area. The criterion estimates how far the path has spread relative to the camera footprint, so paths of the same length can stop at different surfaces.

To see how much noise arises after the query, keep each path fixed up to its first query and trace several continuations from there. Averaging the continuations reduces sampling noise from the remaining bounces while preserving the earlier choices. This gives an indication of how much noise an accurate cache could remove at that point. To measure error in the cache itself, compare its predictions with independent estimates of the radiance at those same hits.

[Kandlbinder et al.](https://publikationen.bibliothek.kit.edu/1000174408) estimate how much variance continued tracing would add and let paths run longer while that variance stays within a budget. They also use local estimates of cache bias to decide when to stop. Their approximation can overestimate the effect of bias because errors with opposite signs can cancel in a pixel. As a result, some paths continue longer than necessary.

## Can the renderer tell when the prediction is reliable?

Two paths with the same spread and weight can reach a wall the network has seen thousands of times or an alcove it has barely sampled. Could errors on recent training paths help decide which path to extend?

A training residual measures the difference between the training network's prediction and its target. At the wall, that target can itself include a prediction from the floor. If both are too bright, the residual may be small. A single noisy bounce can also produce a large residual for an accurate prediction. Müller et al. [render with a moving average of the network weights](https://arxiv.org/pdf/2106.12372#page=4), so the decision must account for the error of the model that actually renders the image.

Freeze the rendering network and compare two choices at the same hits. Use its prediction immediately, or trace one more bounce and query the frozen network at the next eligible hit if the path survives. Estimate the remaining radiance independently with paths that never query the cache. Do recent training residuals predict where the extra bounce reduces pixel error enough to justify its cost? Compare the resulting policy with the spread criterion at equal render time, including training and query costs.

To test stale predictions, move the lamp and keep the wall point and outgoing direction fixed. To test sparse coverage, keep the lamp fixed and move the camera to reveal a previously unseen patch of matte wall. The matte finish limits the effect of the new viewing direction.

## Further reading

- The authors' [video](https://research.nvidia.com/labs/rtr/publication/muller2021nrc/) and [interactive results viewer](https://tom94.net/data/publications/mueller21realtime/interactive-viewer/) show how the cache adapts during rendering.
- [Neural Importance Sampling](https://arxiv.org/abs/1808.03856) learns a distribution for choosing the next ray. This gives a renderer another way to exploit spatial regularity while continuing to trace the path.
