# Neural BSDFs as reusable materials

A varnished piece of wood can have two distinct highlights. Fine scratches in the varnish reflect light along one direction, while the grain underneath reflects it along another. An artist can describe each layer with its own textures and scattering model. At every point a ray hits, the renderer has to work out how those layers scatter light together.

Baking the shaded appearance into a texture saves work for one lighting setup and viewpoint. Move the lamp and the baked highlight stays where it was. To use the material under new lighting, the renderer needs to know how the surface would respond to light coming from any direction, seen from any other direction.

## What to bake

The bidirectional scattering distribution function (BSDF) describes that response at a surface point. Even for reflection alone, a table indexed by texture coordinates and two directions has six dimensions. A sharp highlight needs fine angular resolution, and its position can vary across the texture.

[Zeltner et al.](https://research.nvidia.com/labs/rtr/neural_appearance_models/) model reflection, described by the bidirectional reflectance distribution function (BRDF). Their material stores a short vector of learned features, a latent code, at each texel of a texture pyramid. At a surface hit, the renderer uses the texture coordinates and filter footprint to look up a code for two small networks. One evaluates the BRDF for a pair of directions. Given just one direction, the other predicts a distribution from which the renderer can sample the next bounce.

To train the model, the authors sample surface points and direction pairs and evaluate the original material for each pair. An encoder reads the layer parameters at each point and passes a code directly to the decoders. Once the decoders have learned to use these codes, the encoder initializes the entire texture pyramid. The authors then discard the encoder and optimize the texels and decoders together. At render time the pyramid and decoder weights take the place of [the original material graph](gems.md).

![An encoder initializes a texture pyramid during training. At a surface hit the same texture code feeds two branches, one for reflection and another for sampling.](neural-bsdf.svg)

*Training and rendering in [Real-Time Neural Appearance Models, Figure 6](https://research.nvidia.com/labs/rtr/neural_appearance_models/assets/nvidia_neural_materials_author_paper.pdf#page=6) and [Figure 4](https://research.nvidia.com/labs/rtr/neural_appearance_models/assets/nvidia_neural_materials_author_paper.pdf#page=4), redrawn here without the optional albedo output. The sampling branch can return a direction and its probability density (PDF), or evaluate the density of a direction supplied by the renderer.*

## What happens when the artist edits the varnish?

Once the artist changes the varnish roughness, the saved texture still describes the old finish. Can the existing decoders reproduce the new highlight if we refit only the texels?

The distinction matters because a good fit to the grain can coexist with a poor fit to the highlight. In [Figure 8](https://research.nvidia.com/labs/rtr/neural_appearance_models/assets/nvidia_neural_materials_author_paper.pdf#page=9), adding the encoder improved spatial detail, yet the model lost a narrow reflection on the ceramic teapot. Adding learned shading frames improved the fit. For the edited wood, compare a texture-only refit with full retraining against the edited source material. Move the light across the surface and check both the grain and the highlight.

## What should survive at a distance?

Each learned frame gives the decoder a local coordinate system in which to express both directions. On the wood, the two frames could follow different orientations in the scratches and the grain. As the camera pulls back, a pixel can cover many scratches with different normals. If we average the normals first, a broad reflection can collapse into a narrow one.

Zeltner et al. instead train each level of the pyramid against reflection averaged over a corresponding area of the surface. [Figure 9](https://research.nvidia.com/labs/rtr/neural_appearance_models/assets/nvidia_neural_materials_author_paper.pdf#page=9) shows the compromise. Coarse levels blur glints that remain visible up close, while the finest level can alias. [NeuMIP](https://cseweb.ucsd.edu/~viscomp/projects/NeuMIP/) also treats scale as part of the material query. How well does the filtered wood preserve the width and energy of the combined reflection? Hold the lamp size fixed and compare against a supersampled reference at each distance.

## Can the sampler find both highlights?

Two learned frames give the evaluator a way to represent two distinct highlights. The sampler has a different constraint. Its network predicts the parameters of a mixture with a cosine component and one glossy component based on anisotropic GGX. [Figures 11 and 12](https://research.nvidia.com/labs/rtr/neural_appearance_models/assets/nvidia_neural_materials_author_paper.pdf#page=11) compare this sampler with an isotropic variant and with normalizing flows. What happens when two narrow peaks move apart?

First fix a point on the wood and one incident direction. Scan the outgoing directions in both the original and the learned BRDF. If the fit lost a peak, changing the sampler cannot bring it back.

Where both peaks survive, keep the learned BRDF fixed and compare the original sampler with a mixture that can place a glossy component on each peak. Use the full density of each sampler's mixture when [combining light and material samples](https://pbr-book.org/4ed/Monte_Carlo_Integration/Improving_Efficiency). Repeat for materials with different peak separations. Compare variance at equal sample counts to test the sampling distributions, then compare error at equal render time to include the cost of the extra component.

## What would the artist have to deliver?

Give a second artist the feature textures, decoder weights and texture mapping for the wood. First compare the reloaded asset with the in-memory model using the same object, mapping, camera and lighting. Use the same random samples so that sampling noise does not obscure a difference in how the renderer interprets the saved asset.

Once that round trip works, place the material on another object and move the light. Compare the reloaded asset with the original graph under each new condition. This time the question is how well the trained model preserves the appearance.

The paper's reflection model leaves a further question for glass. Which events should the network represent and which should the renderer handle analytically? At an ideal glass interface the reflected ray follows a single mirror direction. The sampler must assign probability mass to that reflection event explicitly. A continuous density alone cannot represent it.

## Further reading and code

- For the original model, follow the [paper](https://research.nvidia.com/labs/rtr/neural_appearance_models/assets/nvidia_neural_materials_author_paper.pdf) from sections 4.1 and 4.2 to section 5.2. The sampling loss fits the current learned BRDF. The authors stop its gradient at the latent code, so the sampler learns to use the features without changing them.
- For a different sampler, [Xu et al., NeuSample](https://cseweb.ucsd.edu/~viscomp/projects/neusample/) compare mixtures of analytic lobes, flows and histograms. [PureSample](https://arxiv.org/abs/2508.07240) reverses the construction and derives the BRDF from a sampling density and directional albedo.
- For a working implementation, read `eval`, `sample` and `eval_pdf` in [NVlabs' neural material shader](https://github.com/NVlabs/neuralappearance/blob/305b4b9c12e679398c487603dd8245c3f348526c/neuralappearance/rendering/neural_material.slang). This [repository](https://github.com/NVlabs/neuralappearance) accompanies [Bitterli et al.'s follow-up on training variance](https://research.nvidia.com/labs/rtr/publication/bitterli2026taming/). Its small-network example is useful when two training runs give different results.
