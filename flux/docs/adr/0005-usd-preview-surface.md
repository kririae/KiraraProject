# Translate USD preview shader networks to MaterialX in hdFLux

## Context

Production USD assets commonly author materials with the standard USD preview shader family (`UsdPreviewSurface`, `UsdUVTexture`, `UsdTransform2d`, and `UsdPrimvarReader_float2`) on the universal render context rather than explicit MaterialX `ND_*` networks. Because `hdFLux` passes each Hydra `HdMaterialNetwork2` to `HdMtlxCreateMtlxDocumentFromHdNetwork`, bare USD shader identifiers have no matching MaterialX `nodedef` and fall back to the default gray material.

FLux's shader backend already compiles MaterialX's `usd_preview_surface.mtlx` library (`ND_UsdPreviewSurface_surfaceshader`, `ND_UsdUVTexture`, `ND_UsdTransform2d`, and `ND_UsdPrimvarReader_vector2`). Adding a second shader compilation path inside FLux core would duplicate BSDF evaluation, texture setup, and shader caching for nodes MaterialX already defines.

## Decision

Keep FLux core independent of USD preview schemas and translate the four supported USD preview nodes inside `flux/Hydra/MaterialXXml.cpp` on `HdMaterialNetwork2` before calling `HdMtlxCreateMtlxDocumentFromHdNetwork`. Leave `HdFLuxRenderDelegate::GetMaterialRenderContexts()` at `{mtlx}`, because Hydra's `HdMaterialSchema::GetMaterialNetwork` falls back to the universal context when a material has no `mtlx` output.

Rewrite only nodes matching the four supported USD preview types so pure MaterialX and mixed networks pass through untouched (see `flux/Hydra/MaterialXXml.cpp` for the exact node and parameter mapping table):

- Map `UsdPreviewSurface`, `UsdUVTexture` (to version 2.2 `ND_UsdUVTexture`, which inherits `ND_UsdUVTexture_23` inputs and also exposes `rgba`), `UsdTransform2d`, and `UsdPrimvarReader_float2` to their MaterialX `ND_Usd*` definitions. Leave unsupported `UsdPrimvarReader_*` types and unknown non-MaterialX shaders untouched.
- Strip Hydra `typeName:*` metadata on translated USD nodes so `HdMtlx` uses the MaterialX `nodedef` types rather than USD schema types (for example, `float4` vs `color4` on `scale` and `bias`, or `normal3f` vs `vector3` on `normal`).
- Normalize USD-specific parameter representations (`opacityMode` tokens, boolean `useSpecularWorkflow`, `wrapS`/`wrapT`, `TfToken` `varname`, and `sourceColorSpace` plus Hydra 2.0 `colorSpace:file` tokens) to FLux's MaterialX and OCIO conventions, mapping both omitted and explicit `"useMetadata"` wrap modes consistently to `"periodic"` and never synthesizing an absent `file` parameter.
- Rename USD upstream outputs (`result` and `surface`) to MaterialX `out` on connections from translated nodes, and query `HdMtlxStdLibraries()` read-only so concurrent `WorkParallelForN` material translation stays thread-safe.
- When source and target MaterialX port types differ on a connection touching a translated node, insert a unique synthetic adapter node: `ND_convert_<src>_<dst>` when available (such as `color3` `UsdUVTexture.rgb` into `vector3` `UsdPreviewSurface.normal`), or `ND_extract_<src>` (channel `0`) when the target is `float` and the extract output is `float` (covering Intel Moore Lane and Intel Sponza 2022 wiring `UsdUVTexture.rgb` into `roughness` and `metallic`).

## Consequences

- FLux core stays independent of USD preview schemas and compiles a single MaterialX shader representation, reusing UDIM resolution, single-channel sRGB decoding, and OptiX shader deduplication.
- `UsdUVTexture` normal maps (`scale = (2, 2, 2, 1)`, `bias = (-1, -1, -1, 0)`, `sourceColorSpace = "raw"`) compose directly through MaterialX's `UsdUVTexture` and `UsdPreviewSurface` implementations without extra scale or bias rewriting.
- Refractive `opacity` works in `"transparent"` mode with `opacityThreshold = 0` via `dielectric_bsdf` transmission in MaterialX's `UsdPreviewSurface` implementation (`MtlxShaderGenerator` also emits an unread-`opacity` diagnostic).
- Cutout (`opacityThreshold > 0`) and `"presence"` transparency disable transmission and rely on `surface.opacity`, which `IM_surface_genflux` ignores, so those surfaces render opaque with no dedicated diagnostic.
- `displacement` is unread with a warning, `occlusion` is silently ignored, `clearcoat` reflectivity couples to base `ior` in MaterialX's `UsdPreviewSurface`, and `UsdUVTexture.fallback` emits a non-fatal unread-input diagnostic.
- Only `UsdPrimvarReader_float2` reading primvar `"st"` succeeds in shader generation. Untranslated `UsdPrimvarReader_*` upstream nodes are dropped by `HdMtlx` with a warning while the surface falls back to its default input value, and non-`st` primvars fail shader generation and fall back to the default gray material.
- Wiring a `color3` output to a `float` input extracts channel `0` (`r`), matching grayscale maps identically and performing first-channel extraction rather than Rec.709 luminance on non-grayscale maps.
- Omitted and explicit `"useMetadata"` wrap modes both map to `"periodic"` rather than reading file header wrap metadata or applying OpenUSD's `"black"` fallback.

## Alternatives

- Compile `UsdPreviewSurface` directly in FLux core or map it directly to FLux built-in BSDF parameters (as HdCycles maps into `principled_bsdf`). That avoids MaterialX's `usd_preview_surface.mtlx` quirks (such as `clearcoat` IOR coupling), but duplicates texture graph evaluation, `UsdTransform2d`, and shader specialization outside MaterialX and cannot handle mixed USD and MaterialX networks.
- Mutate the generated `MaterialX::Document` after `HdMtlxCreateMtlxDocumentFromHdNetwork` instead of rewriting `HdMaterialNetwork2` beforehand. `HdMtlxCreateMtlxDocumentFromHdNetwork` drops or rejects nodes whose `nodeTypeId` has no MaterialX `nodedef`, and `HdMaterialNetwork2Interface::SetNodeParameterData` passes `file` color space into `HdMtlx`, so doing all adaptation on `HdMaterialNetwork2` keeps translation in one place.
- Map explicit `"useMetadata"` to `"black"` (OpenUSD's `usdHydra` fallback when header wrap metadata is absent) while leaving omitted wrap inputs to MaterialX's `"periodic"` default. That diverges between omitted and explicitly serialized USD defaults and clips tiled UVs to black on exporters that serialize schema defaults.
- Reject `color3` to `float` connections instead of inserting `ND_extract_<src>`. Strict rejection follows the MaterialX type system literally, but fails dozens of materials in Intel Moore Lane and nearly every material in Intel Sponza 2022 where exporters wire `UsdUVTexture.rgb` into `roughness` and `metallic`.
