# OptiX compute pipelines and ray queries

Empirical facts on OptiX extension interfaces `18001` (compute pipeline) and `19001` (ray query), OptiX-IR input, CUDA Green Context compatibility, and microbenchmark results in FLux.

## Environment

- Hardware: NVIDIA GeForce RTX 3090 (`sm_86`, 82 SMs, 6 MiB L2, 4.125 MiB persisting L2).
- Software: NVIDIA Linux driver `615.78.08`, CUDA Toolkit `13.4` (`nvcc` `V13.4.92`), OptiX `9.1.0` headers (`OPTIX_VERSION` `90100`, `OPTIX_ABI_VERSION` `118`).
- Measurement mode: standalone hardware probes and FLux GPU tests serialized through `tools/with-gpu.sh` with `OPTIX_CACHE_MAXSIZE=0`.

## Extension ABI layout (`18001` and `19001`)

Probed using `PROT_NONE` guard pages in isolated `fork()` children and implemented in `flux::detail` (`OptixRayQueryStubs.h`, `OptixDeviceSession`, `OptixComputePipeline`).

- Official ABI `118` stays untouched: querying only `18001` and `19001` via `optixQueryFunctionTable` from the handle returned by `optixInitWithHandle` leaves `OPTIX_FUNCTION_TABLE_SYMBOL` byte-identical (`std::memcmp`) and supports `optixAccelBuild`, `optixRayQuerySetEnable`, `optixExtComputePipelineCreate`, and `optixComputePipelineLaunch`.
- Interface `18001` (`optixComputePipelineAbiVersion`) accepts strictly `32` bytes (`4` function pointers: create, destroy, launch, symbol memcpy async). Sizes `16`, `24`, `40`, and `64` return `OPTIX_ERROR_FUNCTION_TABLE_SIZE_MISMATCH` (`7802`).
- Interface `19001` (`optixRayQueryAbiVersion`) accepts strictly `16` bytes (`2` function pointers: `optixRayQuerySetEnable`, `optixRayQueryGetEnable`). Sizes `0`, `4`, `8`, `12`, `20`, `24`, `32`, and `64` return `7802`.
- `optixRayQuerySetEnable(context, 1)` is mandatory before compiling ray-query modules under OptiX IR. Leaving it at `0` fails `optixExtComputePipelineCreate` with `OPTIX_ERROR_INVALID_INPUT` (`7200`).
- `OptixComputePipelineOptionsAbi` has an exact driver read size of `4` bytes (`[0x00..0x04)`, `int maxRegisterCount`). Guard-page tests at `N = 1..3` crash with `SIGSEGV`, while `N = 4..128` return `OPTIX_SUCCESS`. Passing `nullptr` returns `OPTIX_ERROR_INVALID_VALUE` (`7001`). Non-zero words (`1`, `2`, `0xdeadbeef`) at offsets `+0x04..+0x3c` are ignored.
- `OptixComputePipelineOptionsAbi::maxRegisterCount` is honoured by NVGPUCOMP (verified via CUPTI `cuFuncGetAttribute` on a register-heavy kernel: `0` -> `98` regs / `0` B local, `40` -> `40` regs / `352` B, `64` -> `64` regs / `168` B, `96` -> `96` regs / `8` B, `128` -> `98` regs / `0` B). Sweeping `maxRegisterCount` on RTX 3090 locates the exact pass and crash boundary: `2..29`, `-1`, and `0xdeadbeef` cause `SIGSEGV` inside `optixExtComputePipelineCreate`, `1` is treated as unconstrained (`55` regs on a baseline probe kernel and `98` regs on the heavy kernel), `30..255` succeed and clamp `NUM_REGS` (`31` -> `31`, `32` -> `32`, `39` -> `39`, `40` -> `40`), and `256` / `512` succeed as unconstrained. `OptixComputePipelineSpec::maxRegisterCount` and `OptixComputePipeline` own the validated range.
- `OptixComputePipelineLaunchParamsAbi` (`sizeof == 64`) has an exact driver read size of `56` bytes (`[0x00..0x38)`, ending after `kernelParams`). Guard-page tests at `N = 48..55` crash with `SIGSEGV`, while `N = 56..128` return `OPTIX_SUCCESS`. Non-zero `reserved` (`+0x24`) is ignored and `extra` (`+0x38`) is not read.
- Non-zero `rayQueryFlags` (`1`, `2`, `4`, `0xFFFFFFFF`, both compile-time constant and runtime argument) in `_optix_rayquery_trace` compile and execute cleanly on opaque triangles with no observed behavioral difference from `0`. `flux::detail::rqTrace` in `OptixRayQuery.cuh` passes that operand.

## OptiX-IR input versus PTX input

Decoded strings in `libnvoptix.so` (`llvmInput-module-compute-%03d` alongside `compute-pipeline-ptx2llvm`) confirm a native OptiX-IR loader inside `optixExtComputePipelineCreate`. Hardware verification with `nvcc -x cu -optix-ir` (`-arch=sm_75`, `-arch=sm_86`, and `-arch=sm_75 -g -DNDEBUG`, container magic `0xed434e7f`) bypasses `compute-pipeline-ptx2llvm` and removes several PTX-frontend restrictions.

| Feature | PTX input (`nvcc -ptx`) | OptiX IR (`nvcc -optix-ir` on RTX 3090) |
|---|---|---|
| Raw `.optixir` input (`nvcc -optix-ir`) | Rejects binary input (expects PTX text) | PASS (`-arch=sm_75`, `sm_86`, `-g -DNDEBUG`) |
| Static `__shared__` arrays | FAIL (`Unsupported storage kind "shared"`) | PASS |
| `__syncthreads()` pre and post trace | FAIL (`Undefined reference to optix.ptx.bar.sync`) | PASS |
| Dynamic `extern __shared__` + `__syncthreads()` | Dynamic smem PASS, barrier FAIL | PASS (verified by `OptixComputePipelineTests`) |
| Context reuse after failed compile (`7200` / `7299`) | Permanently poisons `OptixDeviceContext` | PASS (probe after bad intrinsic `7200` and NVGPUCOMP `7299`) |
| `__activemask`, `__ballot_sync`, `__shfl_sync` | PASS (including divergent `proceed()`) | PASS (divergent `proceed()` verified, 0 mismatches) |
| Non-opaque triangle `proceed`, `commitTriangleHit`, `abort` | PASS | PASS (verified by `OptixRayQueryTests`) |
| Committed `WorldToObject` matrix on TRS instance | PASS | PASS (verified by `OptixRayQueryTests`, probe `maxO2wErr = 0`, `maxW2oErr = 5.188e-8`, `normalL2Err = 3.421e-8`) |
| CUDA Graph capture and replay | PASS | PASS (verified by `OptixComputePipelineTests`) |
| Direct `__device__ __noinline__` calls | Not tested | PASS |
| `__syncwarp()` | FAIL | FAIL (`7299 NVGPUCOMP compile failed`) |
| `%dynamic_smem_size` special register | FAIL | FAIL (`7200 Unsupported or unimplemented special register`) |
| `optixGetInstanceTraversableFromIAS` / `TransformFromHandle` | FAIL | FAIL (`7299` undefined reference) |
| `cp.async` | Host `SIGSEGV` | Host `SIGSEGV` inside `optixExtComputePipelineCreate` |
| `nvcuda::wmma` | FAIL | FAIL (`7299 NVGPUCOMP compile failed`) |
| Indirect `__device__` function pointers | Not tested | HANG ON GPU (compiles as `OPTIX_SUCCESS`, SASS has unrelocated `UMOV UR4..UR7, 0x0` with zero `.rel.text` entries, `CALL.REL.NOINC` loops at offset `0`) |
| Multi-TU `.optixir` linking | Not applicable | FAIL (`nvcc -dlink` rejects `.optixir`, `nvlink` emits empty ELF, `llvm-link` rejects `0xed434e7f` container) |

Additional ray-query traversal rules verified on RTX 3090:

- Passing a bare GAS handle instead of an IAS handle, or tracing against a Cluster Acceleration Structure (`CLAS`), misses silently without error.
- Reusing one ray-query handle variable across loop iterations (in-place refill) crashes or fails lowering (`Failed to lower ray query intrinsics`), which `flux::optix::RayQuery` in `OptixRayQuery.cuh` models.
- `_optix_rayquery_trace` only initializes the query handle, while `_optix_rayquery_proceed` performs traversal. Even opaque rays must loop on `_optix_rayquery_proceed`.

## CUDA Green Context compatibility

On driver `615.78.08`, calling `optixDeviceContextCreate` on `cuCtxFromGreenCtx` crashes with `SIGSEGV` inside `libcuda.so.1`, and calling `optixAccelBuild` on a Green Context stream fails inside `cblCudaStreamBeginPush` with an invalid resource handle.

Probing `OptixComputePipeline` with a 16-SM Green Context partitioned from 82 SMs (`cuDevSmResourceSplitByCount` -> `cuGreenCtxCreate` -> `cuGreenCtxStreamCreate`) against an IAS and pipeline built on the primary context (`32,768` threads reading `%smid`):

| Launch path | Current `CUcontext` | Stream | Result | Hits OK | Distinct `%smid` count | Observed `%smid` set |
|---|---|---|---|---|---|---|
| `optixComputePipelineLaunch` (baseline) | Primary | `0` | `OPTIX_SUCCESS` | `32768 / 32768` | `82` | `{0..81}` |
| `optixComputePipelineLaunch` | Primary | `greenStream` | `OPTIX_SUCCESS` | `32768 / 32768` | `16` | `{0,1,2,3,10..21}` |
| `optixComputePipelineLaunch` | `cuCtxFromGreenCtx` | `greenStream` | `OPTIX_SUCCESS` | `32768 / 32768` | `16` | `{0,1,2,3,10..21}` |
| `cuLaunchKernel` (CUPTI `CUfunction`) | Primary | `greenStream` | `CUDA_SUCCESS` | `32768 / 32768` | `16` | `{0,1,2,3,10..21}` |
| `cuModuleLoadData` + `cuLaunchKernel` | `cuCtxFromGreenCtx` | `greenStream` | `CUDA_SUCCESS` | `32768 / 32768` | `16` | `{0,1,2,3,10..21}` |

`optixComputePipelineLaunch` executes directly on a `CUgreenCtx` stream with strict hardware SM confinement (`16/82` SMs) and no CUPTI extraction. Acceleration structure builds and `OptixDeviceContext` creation remain on the primary context.

## Head-to-head microbenchmark (`OptixComputePipeline` vs `optixLaunch`)

Measured on RTX 3090 (`OPTIX_CACHE_MAXSIZE=0`, 4 ABBA-interleaved rounds after 200-iteration P0 warmup) over a 100,000-triangle 20-instance TRS IAS (`5,000`-triangle GAS with `OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT`, `1,000,000` rays per workload), both compiled with `nvcc --optix-ir -O2 -std=c++20 -arch=sm_86`.

- Bit-exact parity: `0` mismatches between `optixLaunch` and `optixComputePipelineLaunch` (`128` threads/block and `256` threads/block) across `primId`, `instId`, `t`, `u`, `v`, transformed world normal, and shadow visibility.
- Compile time: `nvcc --optix-ir` took `0.264 s` (`6.4 KB`) for the compute pipeline module vs `0.374 s` (`20 KB`) for the `optixLaunch` module (`0.706x`). Cold driver compile took `48.02 ms` (`optixExtComputePipelineCreate`) vs `69.03 ms` (`optixModuleCreate` + program groups + `optixPipelineCreate`, `0.696x`).

| Workload (1M rays) | Hit / visible rate | `optixLaunch` mean (ms) | `optixComputePipelineLaunch` (128 threads/block) mean (ms) | `optixComputePipelineLaunch` (256 threads/block) mean (ms) | `128-thread compute / optixLaunch` |
|---|---|---|---|---|---|
| Coherent closest-hit | `94.97%` hit | `0.2158` | `0.2033` | `0.2040` | `0.942x` |
| Incoherent closest-hit | `65.64%` hit | `0.1792` | `0.1674` | `0.1679` | `0.935x` |
| Coherent shadow (`TERMINATE_ON_FIRST_HIT`) | `12.82%` vis | `0.1856` | `0.1690` | `0.1690` | `0.910x` |
| Incoherent shadow (`TERMINATE_ON_FIRST_HIT`) | `34.37%` vis | `0.1347` | `0.1183` | `0.1195` | `0.878x` |

## Not found

- Behavior of `18001` + `19001` with OptiX IR, `setmaxnreg`, and `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW` on Blackwell (`sm_120`, `RTCore 40`) or Turing (`sm_75`, `RTCore 10`) GPUs, and on Windows drivers.
- Effect of non-zero `rayQueryFlags` on non-opaque triangles, procedural primitives, or `_optix_rayquery_abort`.
- Register counts (`CU_FUNC_ATTRIBUTE_NUM_REGS`) for the `optixLaunch` and `OptixComputePipeline` microbenchmark kernels.
- Compatibility of `optixReorder(hint, bits)` with inline ray queries inside standard `optixModuleCreate` raygen programs when querying the higher standard ABI version.
