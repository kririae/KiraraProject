# Represent UDIM textures as per-tile image assets with a flat lookup table

## Context

Production USD and MaterialX scenes bind image textures whose resolved paths contain `<UDIM>`. Integer UV coordinates select a four-digit Mari tile number `1001 + 10 * ty + tx` with `0 <= tx < 10` and `0 <= ty < 900`. Tiles in one UDIM set can differ in resolution, component count, component type, orientation, and color space, and tile sets can be sparse (for example, `1001` and `1012` without `1002`).

Non-UDIM image textures dominate the hot shading path in simpler scenes. Adding UDIM support must not grow `OptixImageTexture`, add a megakernel specialization axis, or introduce loops or multi-branch control flow into GPU texture lookup.

## Decision

Share Mari tile grid constants (`udimMinTileId`, `udimMaxTileId`, `udimColumns`, `udimRows`) in the NVRTC-safe header `flux/Scene/Udim.h`, and parse single-`<UDIM>` patterns in one helper (`splitUdimPattern`).

Discover UDIM tiles in `ImageAssetPool::getOrCreateUdimTiles` so `FileSystem` stays encapsulated inside the asset pool. Scan local directories first following OpenImageIO's `inventory_udim` filename pattern rules (including relative filenames without a parent directory and rejecting repeated `<UDIM>` tokens). When local scanning matches nothing and a virtual `FileSystem` is attached (such as `HdFLuxArFileSystem` for USDZ packages and Ar URIs), delegate to `FileSystem::resolveUdimTiles`. Filter out-of-range tile IDs and deduplicate repeated tile IDs before returning sorted `ImageAssetTile` entries.

Store discovered `ImageAssetTile` entries directly on `ImageTexture` with an optional `ImageComponentMapping` override, clamp both axes per tile, and leave the single-image asset null while tiles are present. When no tiles match, warn and fall back to the empty single asset. Reject UDIM textures on `EnvMapLight`, which requires a single equirectangular image.

Keep `OptixImageTexture` at 64 bytes by placing `udimSlotCount` and `udimSlotOffset` in the existing padding between `componentCount` and `scale`. Encapsulate OptiX texture uploads and UDIM packing in `OptixImageTexturePool` with a private 1x1 zero-valued sentinel texture (independent of `ImageAssetPool`). When any texture has tiles, place the shared zero sentinel after the primary index range of `OptixImageTextureTable::textures`, followed by per-tile entries, and store a flat `unsigned int` table `udimTileIndices` indexed by `udimSlotOffset + ty * 10 + tx` with global slot 0 and absent slots pointing to the zero sentinel. Single-image textures have `udimSlotCount == 0` and skip the UDIM block. UDIM lookups convert `uv` with `__float2int_rd`, validate `(uv.x, uv.y)` with branchless IEEE float range checks against `[0, 10)` and `[0, 900)` (sending negative, out-of-range, NaN, and infinite coordinates to global slot 0 in one basic block), translate `uv` by `-(tx, ty)` while preserving gradients, and return the resolved `OptixImageTexture` reference.

Use the same flat index table, range checks, and per-tile clamping in `EmbreeImageTexturePool`, returning zero directly on absent or out-of-bounds slots.

## Consequences

- Each tile deduplicates independently in `ImageAssetPool` and `OptixImagePool` and is tracked by garbage collection when textures are added or removed.
- Heterogeneous tiles (mixed resolutions, 1/2/3/4 channels, UNorm8/Float16/Float32, orientations, and sRGB/linear color spaces) work without stitching or re-encoding.
- Device lookups are loop-free O(1) with a single branch for the non-UDIM fast path and require no megakernel bound-value specialization or recompilation when UDIM textures change. On `MegaStress`, compiler registers and stack stay unchanged (`160` regs, `64` B direct stack, `192` B continuation stack) and throughput stays within `-0.31%` (`306.0 Mpaths/s`). On built-in `PrincipledBSDF` scenes, inlining the single-block lookup across all ten texture slots adds two raygen registers on `PrincipledCbox` (`119` to `121`), `-1.26%` on `VeachMIS`, and up to `-3.1%` on `SobolTransmission`.
- `HdFLuxArFileSystem` probes the standard `1001..1100` Mari range when directory listing is unavailable in `ArResolver`.
- Sparse high-numbered tile sets allocate four bytes per intermediate slot up to the highest tile ID (typically 48 bytes for `1001..1012`, 36 KB worst case).

## Alternatives

- Sorted `(tileId, textureIndex)` pairs with binary search (including Shar's branchless variant) avoid intermediate slot storage, but keep a loop in the GPU texture path. Inlining that loop across built-in BSDF texture evaluations increased `MegaStress` direct stack usage (`64` to `72` bytes) and reduced throughput by `1.79%`.
- Marking the UDIM lookup helper `__noinline__` prevented code duplication, but PTX ABI call overhead in the megakernel increased `MegaStress` direct stack usage (`64` to `248` bytes) and reduced throughput by `11.96%`.
- Sharing one `eval1f` call site across the nine scalar `PrincipledBSDF` texture slots with a `#pragma unroll 1` loop lowered `PrincipledCbox` to `118` registers, but the nine-iteration runtime loop regressed `PrincipledCbox` by `5.42%` and increased `MegaStress` direct stack usage (`64` to `72` bytes).
- Specializing the megakernel with an OptiX bound value (`hasUdimTextures`) eliminates megakernel overhead for non-UDIM scenes, but doubles the specialization space and forces megakernel recompilation when UDIM textures change.
- Stitching tiles into a single atlas or `Texture2DArray` fails when tiles have different resolutions, formats, or channel counts, and wastes VRAM on sparse tile sets.
