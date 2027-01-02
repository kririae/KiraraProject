# Temporal denoising

The temporal model of the OptiX denoiser reuses the previous denoised image to steady a sequence. This document keeps the facts that a design for FLux rests on: how the model behaves, what Houdini tells a render delegate, and which parts of FLux assume that an image stands alone.

## Model behavior

The measurements use `OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV` from the OptiX 9.1 headers on an RTX 3090. Four 640 × 480 frames of a static room with a glass pane and a mirror were rendered with the Sobol sampler at 4 samples per pixel. The camera moves sideways and up by the same step each frame. Flow comes from the depth of the primary hit and the two cameras. Errors compare the fourth frame with a render at 512 samples per pixel. RelMSE is the mean of (estimate − reference)² / (reference² + 0.01).

### Error and flow

| Denoiser input | RMSE | RelMSE |
| --- | ---: | ---: |
| `OPTIX_DENOISER_MODEL_KIND_AOV`, one image | 0.03169 | 0.00298 |
| Temporal, flow from the previous to the current pixel | 0.02990 | 0.00261 |
| Temporal, the same flow with y pointing up | 0.03356 | 0.00430 |
| Temporal, flow from the current to the previous pixel | 0.03812 | 0.00759 |
| Temporal, zero flow | 0.04484 | 0.01118 |

Correct flow lowers RelMSE by 12% against the single image. It is the current pixel minus the previous pixel, with y growing downward as the rows of `Film` do. Every wrong flow is worse than no history.

### Normal space

The headers disagree. `OptixDenoiserGuideLayer::normal` in `optix_types.h` asks for world space, and the comment of `optixDenoiserInvoke` in `optix_host.h` asks for camera space. In a scene rotated against the world axes, the two spaces changed RMSE by 0.6% and RelMSE by 0.2%. The world-space normal that FLux already produces is usable. An image of zero normals gave a RelMSE of 0.00251, slightly below both, so the normal did not help in this scene.

### Flow trustworthiness

`OptixDenoiserGuideLayer::flowTrustworthiness` is documented as 0 for low trust and 1 for high trust. The model did the opposite. To test it, the flow inside a central rectangle was replaced with zero.

| Value inside the rectangle | Value outside | RelMSE inside |
| --- | --- | ---: |
| No image | No image | 0.02175 |
| 0 | 0 | 0.02175 |
| 0 | 1 | 0.02179 |
| 0.2 | 1 | 0.00877 |
| 0.5 | 0 | 0.00522 |
| 1 | 0 | 0.00460 |
| Single-image model | | 0.00408 |

An image of zeros gave the same output as no image, bit for bit. A value of 1 removed most of the ghosting that the wrong flow caused. So a pixel without a match in the previous image needs 1, not 0. Repeat this test after a driver or SDK update, because the behavior contradicts the header.

## What Houdini tells the delegate

These facts come from `husk` of Houdini 22.0.466 rendering three frames of an animated scene with hdFLux. `TF_DEBUG=HD_RENDER_SETTINGS` prints each setting that reaches the delegate.

- `houdini:frame` holds the frame number. It is present when the delegate is created, and `husk` sets it again before each later frame.
- One `husk` process keeps one delegate for all its frames, so history can survive between them. The option `--restart-delegate` changes this.
- The USD Render node starts a process for each frame unless *Render All Frames with a Single Process* is on. It is off by default, and history is then lost at every frame.

The frame number separates an edit from playback. A scene that changes while the frame number stays the same was edited. This test needs no knowledge of whether the session is interactive.

## Where FLux assumes a single image

- `HdFLuxRenderer` promises that an image depends only on the scene and the spec. With history, it also depends on the images before it. A frame rendered alone then differs from the same frame in a sequence.
- `HdFLuxRenderer::publish` can denoise one accumulation several times. Feeding one of these results back as history counts the same samples twice. The history must stay fixed until the next image starts.
- `startPixelSample` of each sampler depends on the pixel and the sample index, and the index restarts with each accumulation. Every image therefore repeats the same random numbers, which history cannot average out. `Sampler::getSampleOffset` cannot vary them per image, because the sampler belongs to the scene and a new offset counts as a scene change.
- `Context::collectGarbage` changes the scene version when it removes a mesh. A history that holds a `Ref<TriangleMesh>` delays that removal, and the later version change restarts a finished image. Holding the vertex buffer of `TriangleMesh::Data` avoids this.
- `HdFLuxMesh` numbers instances by their position in the list. Removing one from the middle gives each later instance the identity of its neighbor.

## A design that leaves rendering alone

Temporal denoising can stay outside the renderer if rendering never sees the previous image. Three steps follow one another:

1. Rendering maps a scene, a camera, and a range of samples to color, guides, and a record of the surface that each pixel sees. The record names the primitive, the triangle, and the position in it.
2. Matching compares the records of two images. For each pixel it answers where its surface point was in the previous image, or that it was not visible there.
3. Denoising combines the current image, the match, and the history.

Motion, deformation, and objects that appear or disappear all reduce to the question in step 2. A point has no match if its primitive is new, its topology changed, it was outside the view, or another surface hid it. `HdFLuxMesh` keeps its triangle buffer when only the points change, so an equal buffer shows that the topology still matches.

Matching describes geometry, not light. After an object is removed, the floor below it still matches, but its shadow in the history is stale. An edit at an unchanged frame number therefore has to clear the history. An empty history has to give the same image as denoising without one.

## Not found

- Flicker was not measured. The errors above cover one frame of one scene with a static world and a translating camera.
- All four frames used the same random numbers per pixel. The gain with independent noise in each frame is unknown.
- The driver version of the model measurements was not recorded.
- The settings that the Houdini viewport sends were not traced.
- Moving objects, deformation, and surfaces that become visible were not tested.
- The time and memory cost of the temporal model was not measured.
