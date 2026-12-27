# GEMS (Graph Evaluation for Material Shading)

When a ray hits a surface, a path tracer needs to know how the surface scatters light at that point. A common [material implementation](https://pbr-book.org/4ed/Textures_and_Materials/Material_Interface_and_Implementations) first evaluates textures to obtain parameters such as base color and roughness. It then uses those values to construct a scattering model. A hundred painted objects can share the same shader. Each object supplies its own textures and parameter values.

## From a material graph to a shader

An artist may want the paint to look worn around the edges. One roughness texture will do if the artist has already painted the wear into it. To control the wear independently, the artist can mix the roughness of fresh and worn paint using a mask. The mask itself might come from a texture, a procedural pattern or a combination of both.

[MaterialX](https://materialx.org/) lets the artist describe that computation as a graph. A natural way to support it in a renderer is to generate shader code from the graph. A texture node becomes a texture lookup, a mix becomes arithmetic, and the result feeds a surface model such as OpenPBR. A just-in-time compiler can fold constants and remove unused layers once it knows which inputs the graph connects.

Changing the texture binding can leave the compiled shader untouched. Adding a mix node can change its code even when the surface model stays the same. The distinction matters in a scene with hundreds of materials. The artist may use a different graph to compute roughness on every object and still use OpenPBR everywhere.

[MaterialX ShaderGen](https://materialx.org/Tools.html) generates shaders from graphs. To see which inputs a compiler can leave as parameters, compare the class and instance modes in [NVIDIA's MDL compilation example](https://github.com/NVIDIA/MDL-SDK/blob/master/examples/mdl_sdk/compilation/example_compilation.cpp).

## Where can the shaders share code?

Suppose the compiler inlines OpenPBR into each shader. The resulting programs can contain separate copies of the same scattering calculation. As rays encounter different materials, the GPU may have to fetch several copies of the same instructions into a limited instruction cache. This cost can recur on every frame.

There is also a cost to executing different programs together. On an NVIDIA GPU, threads execute in groups of 32 called warps. If some threads hit fresh paint and others hit worn paint, the warp may execute each shader with only part of the group active. The two groups can reach identical arithmetic at different instruction addresses. [Mapping Path Tracing to the GPU](https://pbr-book.org/4ed/Wavefront_Rendering_on_GPUs/Mapping_Path_Tracing_to_the_GPU) explains how this divergence affects throughput.

One option is to compile the inputs separately and call a shared scattering routine. The GEMS proposal extends sharing to the input graphs. Each graph becomes a sequence of operations and operands called bytecode. An interpreter in the renderer reads that sequence and dispatches each operation to a shared implementation.

![Three graphs compute their inputs differently. The compiled shaders each contain OpenPBR code. Three bytecode programs use one shared implementation in the interpreter.](gems.svg)

*Blue blocks denote copies of the OpenPBR code. In the interpreter, graph A reaches OpenPBR on its second operation. Graphs B and C reach it on their third. All three use the same code, but their threads may still execute it at different times.*

The interpreter pays to dispatch each operation and store intermediate values. In [Blender Cycles](https://github.com/blender/blender/blob/main/intern/cycles/kernel/svm/svm.h), follow `NODE_TEX_NOISE` through `svm_eval_nodes` to see how a thread executes a node. [Gint](https://sa2026.conference-schedule.org/presentation/?id=papers_1424&sess=sess155) shares dispatch across a warp by giving it one instruction stream. To use that strategy for the three graphs above, the renderer would first have to arrange for the threads to agree on a program.

Grouping rays by the work they need can improve coherence even when the compiled shaders stay the same. In [pbrt's wavefront path tracer](https://www.pbr-book.org/4ed/Wavefront_Rendering_on_GPUs/Path_Tracer_Implementation), look for `MaterialEvalWorkItem` to see how it queues work by material type.

## How much of the graph needs an interpreter?

Consider two views of the same collection of painted objects. In one, neighboring rays mostly hit the same material. In the other, the materials are interleaved. To isolate the effect of grouping, record the shading requests for each view and replay each set twice, once in its original order and once grouped by program. The same requests now exercise different degrees of coherence.

For each replay, compare whole-graph compilation, compiled inputs with shared scattering code, and interpretation of the full graph. Keep the graphs, textures and shading inputs fixed across implementations. Count distinct programs after specialization and check that the shading results agree. Baking a procedural mask would change arithmetic and texture traffic, making the effect of code sharing harder to identify.

Which implementation spends the least time shading each set of requests? Does the ranking change when the renderer also pays for grouping rays? Measure time to first image separately, since that includes shader compilation.

The placement of the interpreter raises a separate question. In OptiX, what must a caller save and restore at each hit? Compare the same interpreter behind a direct call and inlined into the integrator. Inspect register saves, stack traffic and frame time together. Inlining can raise register pressure in the integrator.
