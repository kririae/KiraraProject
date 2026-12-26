# Performance benchmarks

`flux/Tests/Integration/bench.py` compares two builds of FLux on a local GPU, and collects each run in a static page, the dashboard. The CI runners have no GPU, so this comparison is the performance check of FLux, and whoever changes the code runs it.

## When to run it

- Run `abba` with the external scenes before you open a pull request that changes what a render kernel executes. This includes a refactor, since NVCC and OptiX can compile equal code to a different speed.
- Run it on the affected cases while you develop, after each step that could change the speed.
- Run `snapshot` to check that scenes render and to archive their images. A snapshot has no baseline, so it supports no claim about speed.
- Skip it for a change that no render kernel compiles, such as a document or a test.

## Compare two builds

A baseline build is an anchor. `pin` installs a build into the store, so the anchor stays valid when the build directory changes. The usual anchor is the commit on which the change is based.

1. Prepare the tools once per worktree, and check that it links the [external scenes](#external-scenes).

   ```sh
   uv sync --frozen --project flux/Tests/Integration
   bench() { uv run --frozen --project flux/Tests/Integration python flux/Tests/Integration/bench.py "$@"; }
   ```

2. Check out the base, build it, and pin it. Name the anchor after its commit. `--no-set-current` leaves the default anchor of the store alone.

   ```sh
   cmake --build --preset flux --target flux_cli
   bench pin --build-dir build/flux --name <base>-<hash> --no-set-current
   ```

3. Check out the change, build it, and compare. Commit first, since the run records the commit of the worktree.

   ```sh
   cmake --build --preset flux --target flux_cli
   bench abba --candidate-build build/flux --anchor <base>-<hash> --tag <topic> --ensure-references \
       --extra-cases flux/Tests/Integration/ExternalPerfCases.toml
   ```

Both builds need the same build type. `bench.py` takes the lock of `tools/with-gpu.sh` itself, and waits while another job holds the GPU.

## The quick set

While you develop, run five cases that take about two minutes on an RTX 3090. Each covers a path of the kernel that the others do not.

```sh
bench abba --candidate-build build/flux --anchor <base>-<hash> --blocks 3 \
    --extra-cases flux/Tests/Integration/ExternalPerfCases.toml \
    --case veach_mis --case sobol_transmission_adaptive --case bathroom --case villa --case mtlx_cbox@wf
```

| Case | What it covers |
|---|---|
| `veach_mis` | Area lights and MIS over glossy BSDFs |
| `sobol_transmission_adaptive` | Refraction and adaptive sampling |
| `bathroom` | A textured interior with long indirect paths |
| `villa` | An environment map over a large textured scene |
| `mtlx_cbox@wf` | Shader BSDFs with suspension |

The quick set finds a large slowdown early. It does not replace the full catalogs, which you run before a pull request with the blocks that `PerfCases.toml` sets. Add `mega_stress` when you change the dispatch of BSDFs, and `bistro` for heavy geometry. Both take much longer than any case of the set.

## Read the result

Each block times the anchor, the candidate, the candidate, and the anchor. `DELTA` in the table is the change in throughput at the median block, so a positive number is faster. The policy in `flux/Tests/Integration/PerfCases.toml` sets the limits.

| Verdict | Exit code | Meaning | What to do |
|---|---|---|---|
| `PASS` | 0 | No limit is exceeded | Report it |
| `WARN` | 0 | A small slowdown, more registers, stack or spills, or another warning | Read the reasons, and explain each in the pull request |
| `FAIL` | 1 | A slowdown beyond the limit, or a wrong image | Fix it, or ask the user to accept it |
| `NOISY` | 3 | The blocks disagree, or the GPU was throttled | Run the case again on an idle GPU with `--blocks 10`, and read `DELTA` |

Exit code 2 means that the run did not start or could not finish, such as for a missing anchor or reference.

- `SPREAD` is the distance between the fastest and the slowest block, so more blocks never lower it. A repeated case can stay `NOISY` while its median settles.
- A run holds one build of each side. Never compare the times of two runs.
- Report every run of a case that you repeat, not only the best one.
- `@mk` forbids suspension, even if the scene specifies `wavefront = true`. `@wf` allows a path to suspend before it samples a shader BSDF.

In the pull request, give the hashes of the anchor and the candidate, the GPU, the ID of the run, and the table that `abba` prints.

## Dashboard

The store keeps the runs, anchors, and references outside `build/`, in `${XDG_STATE_HOME:-~/.local/state}/flux-dashboard`. `FLUX_DASHBOARD_STORE` or `--store` selects another one. All worktrees share the default store, so the history of every branch is on one page.

Each run rebuilds `index.html` in the store. Open it in a browser. It needs no server. It lists failures first, plots the history of each case, and expands a row into an image inspector. `--no-report` skips the rebuild. This command rebuilds the page from the stored runs with the Python standard library alone:

```sh
python3 flux/Tests/Integration/report.py --store ~/.local/state/flux-dashboard
```

## Add a case

Add the scene to `flux/Tests/Integration/PerfCases.toml`, whose comments give its rules. List the mode `wf` only if the scene has a shader BSDF, because both modes run the same code without one.

## External scenes

The built-in cases are small. `flux/Tests/Integration/ExternalPerfCases.toml` adds production scenes with heavy geometry, many textures, and environment lighting, where a change can behave differently. They are part of the check before a pull request. Without `--extra-cases`, `bench.py` skips them and prints no warning.

The scenes are not in the repository. Keep the scene packages, their provenance, and the sibling `edits/` directory together outside the checkout. Set `FLUX_SCENE_ROOT` to the absolute path of the collection, and link it in the main worktree on Linux. `tools/worktree-add.sh` then links it in each worktree that it creates. In an older worktree, run the same command.

```sh
ln -sT "${FLUX_SCENE_ROOT:?set the collection root}" flux/Tests/Fixtures/External
```

If the machine does not have the collection, run the built-in cases alone, and say so in the pull request.

`--extra-cases` works with `abba` and `snapshot --suite perf`. Repeat `--case` to select scenes from either catalog. Without `--case`, both catalogs run in full.

```sh
bench abba --candidate-build build/flux --anchor <base>-<hash> --case crown --case bistro \
    --extra-cases flux/Tests/Integration/ExternalPerfCases.toml
```

The external cases have no error limits for their images, so `PASS` says only that the images are valid, not that they are unchanged.
