# Optimization

How to make the GPU code of FLux faster, in three techniques, from the quickest to try to the one that takes the most thought.

A good optimization does not look like one. It removes code, or it makes the model simpler. Code that does look optimized stays inside one function.

Keep a change only if it lowers the time multiplied by the mean squared error.

## Ask Clang what stays in the loop

Clang compiles one function of FLux as a CUDA kernel in seconds, and reports the loads that it could not move out of a loop. Write a kernel that calls the function, such as `walk.cu`:

```cpp
#include "flux/Scene/MediumImpl.h"

__global__ void walk(flux::Medium::Impl const *medium, flux::Ray const *rays, flux::Spectrum *out) {
    out[threadIdx.x] = medium->transmittance(rays[threadIdx.x]);
}
```

Compile it with the `INCLUDES` that `build.ninja` gives `OptixPathRaygen.optixir`, and with the `cccl` directory of CUDA:

```bash
clang++ -x cuda --cuda-device-only --offload-arch=sm_86 -O3 -ffast-math -std=c++20 -DNDEBUG -g \
    -Rpass-missed=licm <INCLUDES> -isystem <CUDA>/include/cccl -S walk.cu -o /dev/null
```

A remark about a "load with loop-invariant address" names a line to read in the SASS. The NVIDIA compiler makes its own choices, so a remark is a lead and not a result. In particular, a hoist that Clang reports with `-Rpass=licm` may be missing from the kernel that runs.

A large kernel prints hundreds of remarks. Replace the functions you are not studying with ones that return a simple value of their arguments, and compile again. Do not leave such a body empty: Clang then deletes the code that calls it.

## Question each instruction of the hottest loop

Profile the kernel in Nsight Compute, and read the SASS of its hottest loop beside the source. For each instruction, ask whether its result changes between iterations, and whether this scene needs it. A walk that divides by the direction of the ray at every brick, or that carries three channels for a grid with one, pays for it at every step.

For source lines, compile `OptixPathRaygen.cu` with `-lineinfo`, and set `OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL` in `OptixRaygenModule.cpp`. Keep both out of the commit.

For the pressure on registers, compile the small kernel above into a cubin: replace `-S` with `-c`, and give `-o` a file name. `nvdisasm -lrm count` prints the number of live registers at each of its instructions, and `nvdisasm -gi` prints the source line of each. Clang cannot show this, because PTX has an unlimited number of registers.

## Change the space until the work disappears

Look for a representation in which the loop has nothing to convert. `MajorantGrid::toBrickSpace` is an example: where brick `i` spans `[i, i+1)`, the index of a brick is the floor of a position, and its faces are integers.
