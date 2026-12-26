# FLux render tests

Render tests compare FLux images with analytical values or Mitsuba references.

## Run

From the repository root:

```sh
uv sync --frozen --project flux/Tests/Integration
cmake --preset developer
cmake --build --preset developer
ctest --test-dir build/developer -L integration --output-on-failure
```

Install `uv` before configuring CMake. By default, CTest checks the white
sphere, texture filtering, ray visibility, distant lights and a render of zero
samples against analytical values. OptiX requires a supported NVIDIA GPU. Add
`-E '\.optix$'` to run Embree alone.

Enable the comparisons against Mitsuba references:

```sh
cmake --preset developer -DKRR_FLUX_TEST_REFERENCES=ON
ctest --test-dir build/developer -L integration --output-on-failure
```

The comparisons depend on `flux.Render.references`, which renders a Mitsuba
reference on the GPU for every case whose scene, reference XML, generator, or
lock file changed, and keeps the rest. To select a single test, add a CTest
filter such as `-R 'principled_cbox\.optix$'`; CTest still runs the reference
step first.

## Check failures

CTest reports failed cases. Open
`build/developer/flux/Tests/Integration/<case>/<backend>/` for `render.log`,
`render.exr`, `diff.exr`, and `metrics.json`. The Mitsuba reference is at
`<case>/reference.exr`.

Comparisons use linear RGB at the rendered exposure. `Cases.toml` sets the
mean absolute error (MAE) and root mean square error (RMSE) limits; `diff.exr`
shows absolute error. Sampling noise contributes to both metrics.

If a reference is missing or stale, review the scene changes and rerun
`reference.py`. Add `--case <id>` to regenerate one reference.

## Add a case

Place the FLux TOML scene in `Fixtures`. Add its Mitsuba XML counterpart for a reference case.
Use the same mesh and image files, and match the camera, materials, lighting,
and render settings. Explain any necessary differences beside the scene.

Add the case, sample count, and error limits to `Cases.toml`, then register its
ID in `Tests/CMakeLists.txt`. Use `expected` for an analytical RGB value or
generate a Mitsuba reference. Check the images on both backends before choosing
error limits. Keep generated images and logs in the build directory.

To run a case on OptiX alone, list its ID in `flux_optix_only_cases` in
`Tests/CMakeLists.txt`.

## Performance benchmarks

`PerfCases.toml` defines the OptiX performance cases and the paired ABBA timing
policy. Runs and pinned anchor builds live in a persistent local store outside
`build/`, defaulting to `${XDG_STATE_HOME:-~/.local/state}/flux-dashboard`
(override with `FLUX_DASHBOARD_STORE` or `--store`).

Pin a relocatable anchor build with `cmake --install --component flux`, then
compare a candidate build against it with paired ABBA blocks:

```sh
uv run --frozen --project flux/Tests/Integration python flux/Tests/Integration/bench.py \
    pin --build-dir build/flux --name main-baseline
uv run --frozen --project flux/Tests/Integration python flux/Tests/Integration/bench.py \
    abba --candidate-build build/flux --ensure-references
```

`bench.py` acquires `tools/with-gpu.sh` automatically on OptiX runs, runs a cold
compile probe into isolated session caches, cools the GPU between interleaved
`(A, B, B, A)` blocks, uses `--warmup` and `--trials` when supported, and polls
`nvidia-smi` during active blocks. More registers, stack or spills in the
candidate than in the anchor give a `WARN`. `bench.py` exits `0` on `PASS` or
`WARN`, `1` on `FAIL`, `2` on invalid preconditions, and `3` on `NOISY`.
Use `bench.py snapshot` for a single-binary archived pass on the `perf`
or `correctness` suite.

### External scenes

[ExternalPerfCases.toml](ExternalPerfCases.toml) adds 24 local configurations of
ten scenes to `snapshot --suite perf` and `abba`. The default catalog works
without this collection.

Keep the scene packages, their provenance and the sibling `edits/` directory
together outside the checkout. Set `FLUX_SCENE_ROOT` to the absolute path of the
collection root. Link it once per worktree on Linux.

```sh
ln -sT "${FLUX_SCENE_ROOT:?set the collection root}" flux/Tests/Fixtures/External
```

From the repository root, render Crown.

```sh
tests=flux/Tests/Integration
uv run --frozen --project "$tests" python "$tests/bench.py" snapshot \
    --build-dir build/flux --extra-cases "$tests/ExternalPerfCases.toml" --case crown
```

Repeat `--case` to select more scenes. Without a case filter the runner includes
the built-in cases, which may need `--ensure-references`. The external cases have
no reference error limits. A passing snapshot checks rendering and image
validity. The daylight and plates setups reuse the Villa and Veach scenes.

`@mk` forbids suspension, even if the scene specifies `wavefront = true`.
`@wf` allows a path to suspend before sampling a shader BSDF. The `modes` of a
case list `wf` only if the scene has a shader BSDF. Without one, both modes run
the same code, so the external scenes list `mk` alone.

## Dashboard

`bench.py` regenerates `<store>/index.html` after each published run. You can
also rebuild it from immutable run records using only the Python standard
library:

```sh
python3 flux/Tests/Integration/report.py --store ~/.local/state/flux-dashboard
```

Open `<store>/index.html` directly over `file://` in a browser with no server.
The page sorts failures first, plots candidate history with environment-change
splits, and expands any row into an image inspector with zoom, pan, blink,
wipe, fixed-scale difference legends, and a copyable `tev` command for archived
EXRs.
