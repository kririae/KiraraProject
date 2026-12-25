"""Pin FLux anchors, run paired ABBA benchmarks and snapshots, and build reports."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import secrets
import shutil
import sys
import time
from typing import Any

from bench_gate import (
    FIXTURES,
    PreconditionError,
    REPO_ROOT,
    SAFE_ID_RE,
    VERDICT_ORDER,
    compute_abba_stats,
    compute_overall_verdict,
    dedup,
    empty_image_section,
    evaluate_case_verdict,
    extract_slot_timing,
    find_compiler_regressions,
    load_correctness_cases,
    load_perf_catalog,
    load_policy,
    parse_nvidia_smi_samples,
    policy_snapshot,
    reference_thresholds_of,
    verdict_exit_code,
)
from bench_runtime import (
    NvidiaSmiSampler,
    RunWorkspace,
    archive_reference_blob,
    build_cache_env,
    cleanup_stale_tmp,
    collect_environment,
    collect_git_info,
    cool_gpu_before_case,
    default_store,
    ensure_gpu_lock,
    ensure_references,
    find_missing_references,
    make_run_id,
    needed_reference_cases,
    probe_nvidia_smi_field,
    read_scene_resolution,
    replace_directory,
    resolve_anchor,
    resolve_and_stage_binary,
    run_capture,
    run_flux_once,
    sha256_file,
    stage_flux_install,
    staged_run_workspace,
    supports_trials,
    utc_now_iso,
    validate_binary_args,
    write_json_atomic,
)
import log_parser
import report

WARMUP_SPP = 512
COLD_PROBE_SPP = 64


@dataclass(frozen=True)
class RunContext:
    """Shared store, staging workspace, and policy for one run."""

    store: Path
    ws: RunWorkspace
    policy: dict[str, Any]
    correctness_by_id: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class AbbaSession:
    """Per-session parameters shared across every case in an ABBA run."""

    ctx: RunContext
    anchor_bin: Path
    candidate_bin: Path
    use_trials: bool
    gpu: str
    smi_field: str | None
    session_warnings: list[str]


@dataclass(frozen=True)
class SnapshotSession:
    """Per-session parameters shared across every case in a snapshot run."""

    ctx: RunContext
    suite: str
    backend: str
    flux_bin: Path


def _compiler_snapshot_from_parsed(parsed: dict[str, Any]) -> dict[str, Any]:
    callable_props = parsed.get("callable_properties") or {}
    return {
        "raygen_properties": parsed.get("raygen_properties"),
        "stack_sizes": parsed.get("stack_sizes"),
        "compile_stats": parsed.get("compile_stats"),
        "max_shader_direct_stack_bytes": callable_props.get("max_shader_direct_stack_bytes"),
    }


def run_cold_probe(
    flux_bin: Path,
    case: dict[str, Any],
    *,
    cache_optix: Path,
    cache_cuda: Path,
    log_path: Path,
    scratch_exr: Path,
) -> tuple[dict[str, Any] | None, list[str], list[str]]:
    """Run one cold probe into empty cache dirs and verify OptiX compiler stats."""
    env = build_cache_env(cache_optix, cache_cuda)
    case_spp = int(case["spp"])
    probe_spp = (
        min(case_spp, max(COLD_PROBE_SPP, int(case.get("min_samples", 1)))) if case_spp > 0 else 0
    )
    rc, output, timed_out = run_flux_once(
        flux_bin,
        case,
        backend="optix",
        spp=probe_spp,
        output_exr=scratch_exr,
        log_level="debug",
        env=env,
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(output, encoding="utf-8")
    scratch_exr.unlink(missing_ok=True)

    if timed_out or rc != 0:
        return None, ["subprocess_failed"], [f"cold probe failed (rc={rc}, timeout={timed_out})"]

    parsed = log_parser.parse_flux_log(output, expect_cold_optix=True)
    fail_reasons: list[str] = []
    warnings = list(parsed.get("warnings", []))
    if parsed.get("disk_cache_hit"):
        fail_reasons.append("missing_compiler_stats")
        warnings.append("cold probe hit OptiX disk cache unexpectedly")
    if parsed.get("raygen_properties") is None:
        fail_reasons.append("missing_compiler_stats")
    return _compiler_snapshot_from_parsed(parsed), dedup(fail_reasons), dedup(warnings)


def run_thermal_warmup(
    flux_bin: Path, policy: dict[str, Any], cache_root: Path
) -> tuple[float, list[str]]:
    """Warm the GPU on warmup_scene until accumulated GPU render time meets warmup_seconds."""
    target_seconds = float(policy["warmup_seconds"])
    if target_seconds <= 0.0:
        return 0.0, []

    warmup_case = {
        "id": "warmup",
        "scene": policy["warmup_scene"],
        "spp": WARMUP_SPP,
        "ray_query": bool(policy.get("ray_query", False)),
    }
    env = build_cache_env(cache_root / "warmup" / "optix", cache_root / "warmup" / "cuda")
    scratch_exr = cache_root / "warmup" / "warmup.exr"
    accumulated = 0.0
    warnings: list[str] = []
    for _ in range(20):
        t0 = time.monotonic()
        rc, output, timed_out = run_flux_once(
            flux_bin,
            warmup_case,
            backend="optix",
            spp=WARMUP_SPP,
            output_exr=scratch_exr,
            log_level="info",
            env=env,
        )
        wall_elapsed = time.monotonic() - t0
        scratch_exr.unlink(missing_ok=True)
        if timed_out or rc != 0:
            warnings.append(f"thermal_warmup_failed (rc={rc}, timeout={timed_out})")
            break
        parsed = log_parser.parse_flux_log(output, expect_cold_optix=False)
        stats = parsed.get("render_stats")
        if stats and stats.get("elapsed_ms", 0.0) > 0.0:
            accumulated += float(stats["elapsed_ms"]) / 1000.0
        else:
            accumulated += wall_elapsed
        if accumulated >= target_seconds:
            break
    return accumulated, warnings


def _record_png_files(case_id: str, written: dict[str, str], target: dict[str, str]) -> None:
    for key, filename in written.items():
        target[key] = f"{case_id}/{filename}"


def _compare_image_pair(
    compare_mod: Any,
    *,
    case_id: str,
    case_stage_dir: Path,
    cand_img: Any,
    other_img: Any,
    srgb_stem: str,
    diff_prefix: str,
    label: str,
    relmse_epsilon: float,
    files: dict[str, str],
) -> tuple[dict[str, Any] | None, list[str], list[str]]:
    try:
        metrics = compare_mod.measure_image(cand_img, other_img, relmse_epsilon=relmse_epsilon)
        compare_mod.write_srgb_png(other_img, case_stage_dir / f"{srgb_stem}.png")
        files[f"{srgb_stem}_png"] = f"{case_id}/{srgb_stem}.png"
        _record_png_files(
            case_id,
            compare_mod.write_diff_pngs(cand_img, other_img, case_stage_dir, prefix=diff_prefix),
            files,
        )
        return metrics, [], []
    except ValueError as error:
        return None, ["metric_error"], [f"{label} comparison error: {error}"]


def evaluate_case_images(
    *,
    case_id: str,
    case_stage_dir: Path,
    final_case_dir: Path,
    cand_exr: Path,
    anchor_exr: Path | None,
    ref_case: dict[str, Any] | None,
    store: Path,
    relmse_epsilon: float,
    expected_resolution: tuple[int, int] | None = None,
    require_cand_exr: bool = True,
    require_anchor_exr: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None, list[str], list[str]]:
    """Compute image metrics and write fixed-scale diagnostic PNGs for one case."""
    import numpy as np
    import compare
    import reference as ref_mod

    reference_thresholds = reference_thresholds_of(ref_case)
    files: dict[str, str] = {}
    exrs: dict[str, str | None] = {
        "candidate": str((final_case_dir / cand_exr.name).resolve()) if cand_exr.is_file() else None,
        "anchor": (
            str((final_case_dir / anchor_exr.name).resolve())
            if anchor_exr is not None and anchor_exr.is_file()
            else None
        ),
        "reference": None,
    }
    fail_reasons: list[str] = []
    warnings: list[str] = []

    if not cand_exr.is_file():
        if require_cand_exr:
            fail_reasons.append("missing_output_image")
            warnings.append(f"candidate output EXR missing: {cand_exr.name}")
        return empty_image_section(reference_thresholds), None, fail_reasons, warnings

    if require_anchor_exr and (anchor_exr is None or not anchor_exr.is_file()):
        fail_reasons.append("missing_output_image")
        warnings.append("anchor output EXR missing")

    cand_img = compare.read_image(cand_exr)
    if expected_resolution is not None:
        exp_w, exp_h = expected_resolution
        if (cand_img.shape[1], cand_img.shape[0]) != (exp_w, exp_h):
            fail_reasons.append("metric_error")
            warnings.append(
                f"unexpected candidate resolution {cand_img.shape[1]}x{cand_img.shape[0]}, "
                f"expected {exp_w}x{exp_h}"
            )

    compare.write_srgb_png(cand_img, case_stage_dir / "render.png")
    files["render_png"] = f"{case_id}/render.png"

    reference_metrics: dict[str, Any] | None = None
    anchor_metrics: dict[str, Any] | None = None
    candidate_metrics: dict[str, Any] | None = None

    ref_img = None
    if ref_case is not None:
        if "expected" in ref_case:
            ref_img = np.broadcast_to(
                np.asarray(ref_case["expected"], dtype=np.float64), cand_img.shape
            )
        elif "reference" in ref_case:
            ref_exr = ref_mod.read_reference(ref_case, store / "references")
            blob_path = archive_reference_blob(ref_exr, store)
            exrs["reference"] = str(blob_path)
            ref_img = compare.read_image(ref_exr)

    if ref_img is not None:
        reference_metrics, f_ref, w_ref = _compare_image_pair(
            compare,
            case_id=case_id,
            case_stage_dir=case_stage_dir,
            cand_img=cand_img,
            other_img=ref_img,
            srgb_stem="reference",
            diff_prefix="",
            label="reference",
            relmse_epsilon=relmse_epsilon,
            files=files,
        )
        fail_reasons.extend(f_ref)
        warnings.extend(w_ref)

    if anchor_exr is not None and anchor_exr.is_file():
        anchor_metrics, f_anc, w_anc = _compare_image_pair(
            compare,
            case_id=case_id,
            case_stage_dir=case_stage_dir,
            cand_img=cand_img,
            other_img=compare.read_image(anchor_exr),
            srgb_stem="anchor",
            diff_prefix="ab_",
            label="anchor",
            relmse_epsilon=relmse_epsilon,
            files=files,
        )
        fail_reasons.extend(f_anc)
        warnings.extend(w_anc)

    if reference_metrics is None and anchor_metrics is None:
        candidate_metrics = compare.measure_image(cand_img, cand_img, relmse_epsilon=relmse_epsilon)

    image_section: dict[str, Any] = {
        "reference_metrics": reference_metrics,
        "reference_thresholds": reference_thresholds,
        "anchor_metrics": anchor_metrics,
        "files": files,
        "exrs": exrs,
    }
    if candidate_metrics is not None:
        image_section["candidate_metrics"] = candidate_metrics
    pixel_metrics = reference_metrics or anchor_metrics or candidate_metrics
    return image_section, pixel_metrics, dedup(fail_reasons), dedup(warnings)


def _evaluate_case_images_guarded(
    ctx: RunContext,
    case: dict[str, Any],
    *,
    case_stage_dir: Path,
    cand_exr: Path,
    anchor_exr: Path | None,
    ref_case: dict[str, Any] | None,
    require_cand_exr: bool,
    require_anchor_exr: bool,
) -> tuple[dict[str, Any], dict[str, Any] | None, list[str], list[str]]:
    cid = case["id"]
    try:
        return evaluate_case_images(
            case_id=cid,
            case_stage_dir=case_stage_dir,
            final_case_dir=ctx.ws.final_run_dir / cid,
            cand_exr=cand_exr,
            anchor_exr=anchor_exr,
            ref_case=ref_case,
            store=ctx.store,
            relmse_epsilon=float(ctx.policy["relmse_epsilon"]),
            expected_resolution=read_scene_resolution(FIXTURES / case["scene"]),
            require_cand_exr=require_cand_exr,
            require_anchor_exr=require_anchor_exr,
        )
    except (OSError, ValueError, RuntimeError) as error:
        return (
            empty_image_section(reference_thresholds_of(ref_case)),
            None,
            ["metric_error"],
            [f"image metric error: {error}"],
        )


def _adaptive_metadata(case: dict[str, Any]) -> dict[str, Any] | None:
    if "noise_threshold" not in case:
        return None
    return {
        "noise_threshold": float(case["noise_threshold"]),
        "min_samples": int(case.get("min_samples", 16)),
        "check_paths": bool(case.get("check_paths", False)),
    }


def _optix_execution_fields(case: dict[str, Any], backend: str) -> dict[str, Any]:
    if backend != "optix":
        return {"scheduling": None, "ray_query": None}
    scheduling = case.get("scheduling")
    if scheduling is None and "wavefront" in case:
        scheduling = "wf" if case["wavefront"] else "mk"
    ray_query = bool(case["ray_query"]) if "ray_query" in case else None
    return {"scheduling": scheduling, "ray_query": ray_query}


def _failed_case_record(
    case: dict[str, Any], backend: str, reason: str, warning: str, logs: dict[str, str | None]
) -> dict[str, Any]:
    return {
        "id": case["id"],
        "scene_id": case.get("scene_id", case["id"]),
        **_optix_execution_fields(case, backend),
        "scene": case["scene"],
        "backend": backend,
        "spp": int(case["spp"]),
        "reference_case": case.get("reference_case"),
        "adaptive": _adaptive_metadata(case),
        "verdict": "FAIL",
        "improved": False,
        "reasons": [reason],
        "warnings": [warning],
        "timing": None,
        "telemetry": None,
        "compiler": None,
        "image": empty_image_section(),
        "logs": logs,
    }


def _run_abba_block(
    *,
    block_idx: int,
    case: dict[str, Any],
    timing_spp: int,
    slot_warmup: int,
    slot_trials: int,
    sequence: tuple[tuple[str, Path, dict[str, str], Path], ...],
    gpu: str,
    smi_field: str | None,
) -> tuple[dict[str, Any] | None, list[str], list[str], list[str]]:
    block_entry: dict[str, Any] = {"block": block_idx}
    fail_reasons: list[str] = []
    warnings: list[str] = []
    sampler = NvidiaSmiSampler(gpu, smi_field)
    sampler.start()
    try:
        for slot, binary, env, out_exr in sequence:
            rc, output, timed_out = run_flux_once(
                binary,
                case,
                backend="optix",
                spp=timing_spp,
                output_exr=out_exr,
                log_level="info",
                env=env,
                warmup=slot_warmup,
                trials=slot_trials,
            )
            if timed_out or rc != 0:
                fail_reasons = ["subprocess_failed"]
                warnings = [f"block {block_idx} {slot} failed (rc={rc}, timeout={timed_out})"]
                break
            parsed = log_parser.parse_flux_log(output, expect_cold_optix=False)
            slot_stats = extract_slot_timing(parsed, slot_trials)
            if slot_stats is None:
                fail_reasons = ["missing_render_stats"]
                warnings = [f"block {block_idx} {slot} missing render_stats"]
                break
            block_entry[f"{slot}_ms"], block_entry[f"{slot}_paths"] = slot_stats
    finally:
        block_lines = sampler.stop_lines()
    if fail_reasons:
        return None, block_lines, fail_reasons, warnings
    return block_entry, block_lines, [], []


def _run_abba_blocks_for_case(
    session: AbbaSession,
    case: dict[str, Any],
    *,
    timing_spp: int,
    save_final_exrs: bool,
    anchor_env: dict[str, str],
    candidate_env: dict[str, str],
    case_stage_dir: Path,
) -> tuple[list[dict[str, Any]] | None, dict[str, Any] | None, list[str], list[str]]:
    policy = session.ctx.policy
    blocks_count = int(policy["abba_blocks"])
    slot_warmup = int(policy["slot_warmup"]) if session.use_trials else 0
    slot_trials = int(policy["slot_trials"]) if session.use_trials else 1
    cooldown_target_c = int(policy["cooldown_target_c"])
    cooldown_max_seconds = float(policy["cooldown_max_seconds"])

    raw_blocks: list[dict[str, Any]] = []
    smi_lines: list[str] = []
    scratch_exr = session.ctx.ws.cache_root / f"scratch-{case['id']}.exr"
    cand_final_exr = case_stage_dir / "candidate.exr"
    anchor_final_exr = case_stage_dir / "anchor.exr"

    for block_idx in range(1, blocks_count + 1):
        cool_gpu_before_case(session.gpu, cooldown_target_c, cooldown_max_seconds)
        is_last = block_idx == blocks_count and save_final_exrs
        sequence = (
            ("a1", session.anchor_bin, anchor_env, scratch_exr),
            ("b1", session.candidate_bin, candidate_env, scratch_exr),
            ("b2", session.candidate_bin, candidate_env, cand_final_exr if is_last else scratch_exr),
            ("a2", session.anchor_bin, anchor_env, anchor_final_exr if is_last else scratch_exr),
        )
        block_entry, block_lines, fails, warns = _run_abba_block(
            block_idx=block_idx,
            case=case,
            timing_spp=timing_spp,
            slot_warmup=slot_warmup,
            slot_trials=slot_trials,
            sequence=sequence,
            gpu=session.gpu,
            smi_field=session.smi_field,
        )
        smi_lines.extend(block_lines)
        if block_entry is None:
            return None, parse_nvidia_smi_samples(smi_lines), fails, warns
        raw_blocks.append(block_entry)

    scratch_exr.unlink(missing_ok=True)
    return raw_blocks, parse_nvidia_smi_samples(smi_lines), [], []


def _render_full_spp_pair(
    session: AbbaSession,
    case: dict[str, Any],
    full_spp: int,
    candidate_env: dict[str, str],
    cand_exr: Path,
    anchor_env: dict[str, str],
    anchor_exr: Path,
) -> tuple[list[str], list[str]]:
    fails: list[str] = []
    warns: list[str] = []
    for role, binary, env, out_exr in (
        ("candidate", session.candidate_bin, candidate_env, cand_exr),
        ("anchor", session.anchor_bin, anchor_env, anchor_exr),
    ):
        rc, _, timed_out = run_flux_once(
            binary,
            case,
            backend="optix",
            spp=full_spp,
            output_exr=out_exr,
            log_level="warning",
            env=env,
        )
        if timed_out or rc != 0:
            fails.append("subprocess_failed")
            warns.append(
                f"{role} full-spp ({full_spp}) image render failed (rc={rc}, timeout={timed_out})"
            )
    return fails, warns


def _run_abba_case_inner(
    session: AbbaSession,
    case: dict[str, Any],
    cold_probe_result: dict[str, Any],
    case_stage_dir: Path,
    logs: dict[str, str | None],
) -> dict[str, Any]:
    ctx = session.ctx
    cid = case["id"]
    cache_root = ctx.ws.cache_root
    anchor_env = build_cache_env(
        cache_root / "anchor" / cid / "optix", cache_root / "anchor" / cid / "cuda"
    )
    candidate_env = build_cache_env(
        cache_root / "candidate" / cid / "optix", cache_root / "candidate" / cid / "cuda"
    )

    full_spp = int(case["spp"])
    timing_spp = int(case.get("timing_spp", full_spp))

    raw_blocks, telemetry, block_fails, block_warns = _run_abba_blocks_for_case(
        session,
        case,
        timing_spp=timing_spp,
        save_final_exrs=(timing_spp == full_spp),
        anchor_env=anchor_env,
        candidate_env=candidate_env,
        case_stage_dir=case_stage_dir,
    )

    extra_fails = list(cold_probe_result["fail_reasons"]) + block_fails
    extra_warns = list(session.session_warnings) + list(cold_probe_result["warnings"]) + block_warns

    # When timing runs at a lower timing_spp, render one full-spp pair for image checks.
    cand_exr = case_stage_dir / "candidate.exr"
    anchor_exr = case_stage_dir / "anchor.exr"
    if timing_spp != full_spp and not block_fails:
        pair_fails, pair_warns = _render_full_spp_pair(
            session, case, full_spp, candidate_env, cand_exr, anchor_env, anchor_exr
        )
        extra_fails.extend(pair_fails)
        extra_warns.extend(pair_warns)

    timing: dict[str, Any] | None = None
    if raw_blocks is not None:
        try:
            timing = compute_abba_stats(raw_blocks)
        except ValueError as error:
            extra_fails.append("missing_render_stats")
            extra_warns.append(f"ABBA timing error: {error}")

    compiler_section = {
        "anchor": cold_probe_result["anchor_compiler"],
        "candidate": cold_probe_result["candidate_compiler"],
    }

    ref_case = (
        ctx.correctness_by_id.get(case["reference_case"]) if case.get("reference_case") else None
    )
    require_exrs = "subprocess_failed" not in extra_fails
    image_section, pixel_metrics, img_fails, img_warns = _evaluate_case_images_guarded(
        ctx,
        case,
        case_stage_dir=case_stage_dir,
        cand_exr=cand_exr,
        anchor_exr=anchor_exr,
        ref_case=ref_case,
        require_cand_exr=require_exrs,
        require_anchor_exr=require_exrs,
    )
    extra_fails.extend(img_fails)
    extra_warns.extend(img_warns)

    verdict, improved, reasons, warnings = evaluate_case_verdict(
        policy=ctx.policy,
        timing=timing,
        telemetry=telemetry,
        telemetry_expected=True,
        compiler_regressions=find_compiler_regressions(
            cold_probe_result["anchor_compiler"], cold_probe_result["candidate_compiler"]
        ),
        reference_metrics=image_section["reference_metrics"],
        reference_thresholds=image_section["reference_thresholds"],
        candidate_metrics=pixel_metrics,
        check_paths=bool(case.get("check_paths", False)),
        extra_fail_reasons=extra_fails,
        extra_warnings=extra_warns,
    )

    record = {
        "id": cid,
        "scene_id": case.get("scene_id", cid),
        **_optix_execution_fields(case, "optix"),
        "scene": case["scene"],
        "backend": "optix",
        "spp": full_spp,
        "timing_spp": timing_spp,
        "reference_case": case.get("reference_case"),
        "adaptive": _adaptive_metadata(case),
        "verdict": verdict,
        "improved": improved,
        "reasons": reasons,
        "warnings": warnings,
        "timing": timing,
        "telemetry": telemetry,
        "compiler": compiler_section,
        "image": image_section,
        "logs": logs,
    }
    json.dumps(record, allow_nan=False)
    return record


def run_abba_case(
    session: AbbaSession, case: dict[str, Any], cold_probe_result: dict[str, Any]
) -> dict[str, Any]:
    """Execute ABBA blocks, telemetry, compiler, and image checks for one case."""
    cid = case["id"]
    case_stage_dir = session.ctx.ws.run_stage / cid
    case_stage_dir.mkdir(parents=True, exist_ok=True)
    logs = {
        "candidate_cold": f"{cid}/candidate_cold.log",
        "anchor_cold": f"{cid}/anchor_cold.log",
    }
    try:
        return _run_abba_case_inner(session, case, cold_probe_result, case_stage_dir, logs)
    except (OSError, ValueError, RuntimeError) as error:
        return _failed_case_record(case, "optix", "metric_error", f"case error: {error}", logs)


def _run_snapshot_case_inner(
    session: SnapshotSession,
    case: dict[str, Any],
    case_stage_dir: Path,
    log_path: Path,
    logs: dict[str, str | None],
) -> dict[str, Any]:
    ctx = session.ctx
    cid = case["id"]
    env = None
    if session.backend == "optix":
        env = build_cache_env(
            ctx.ws.cache_root / "candidate" / cid / "optix",
            ctx.ws.cache_root / "candidate" / cid / "cuda",
        )

    cand_exr = case_stage_dir / "candidate.exr"
    rc, output, timed_out = run_flux_once(
        session.flux_bin,
        case,
        backend=session.backend,
        spp=int(case["spp"]),
        output_exr=cand_exr,
        log_level="debug",
        env=env,
    )
    log_path.write_text(output, encoding="utf-8")

    extra_fails: list[str] = []
    extra_warns: list[str] = []
    if timed_out or rc != 0:
        extra_fails.append("subprocess_failed")
        extra_warns.append(f"render failed (rc={rc}, timeout={timed_out})")

    expect_cold = (
        session.backend == "optix"
        and session.suite == "perf"
        and int(case["spp"]) > 0
        and "subprocess_failed" not in extra_fails
    )
    parsed = log_parser.parse_flux_log(output, expect_cold_optix=expect_cold)
    extra_warns.extend(parsed.get("warnings", []))

    timing: dict[str, Any] | None = None
    stats = parsed.get("render_stats")
    if stats is not None:
        elapsed = float(stats["elapsed_ms"])
        if int(case["spp"]) > 0 and elapsed <= 0.0:
            extra_fails.append("missing_render_stats")
        else:
            timing = {
                "candidate_median_ms": elapsed,
                "candidate_mpaths_per_second": float(stats["mpaths_per_second"]),
                "candidate_total_paths": int(stats["camera_paths"]),
            }
    elif "subprocess_failed" not in extra_fails:
        extra_fails.append("missing_render_stats")

    compiler_section: dict[str, Any] | None = None
    if session.backend == "optix":
        cand_compiler = _compiler_snapshot_from_parsed(parsed)
        if "subprocess_failed" not in extra_fails and expect_cold and (
            parsed.get("disk_cache_hit") or parsed.get("raygen_properties") is None
        ):
            extra_fails.append("missing_compiler_stats")
        compiler_section = {"anchor": None, "candidate": cand_compiler}

    ref_case = (
        case
        if session.suite == "correctness"
        else ctx.correctness_by_id.get(case.get("reference_case", ""))
    )
    image_section, pixel_metrics, img_fails, img_warns = _evaluate_case_images_guarded(
        ctx,
        case,
        case_stage_dir=case_stage_dir,
        cand_exr=cand_exr,
        anchor_exr=None,
        ref_case=ref_case,
        require_cand_exr=("subprocess_failed" not in extra_fails),
        require_anchor_exr=False,
    )
    extra_fails.extend(img_fails)
    extra_warns.extend(img_warns)

    verdict, improved, reasons, warnings = evaluate_case_verdict(
        policy=ctx.policy,
        timing=timing,
        telemetry=None,
        telemetry_expected=False,
        reference_metrics=image_section["reference_metrics"],
        reference_thresholds=image_section["reference_thresholds"],
        candidate_metrics=pixel_metrics,
        check_paths=False,
        extra_fail_reasons=extra_fails,
        extra_warnings=extra_warns,
    )

    record = {
        "id": cid,
        "scene_id": case.get("scene_id", cid),
        **_optix_execution_fields(case, session.backend),
        "scene": case["scene"],
        "backend": session.backend,
        "spp": int(case["spp"]),
        "reference_case": cid if session.suite == "correctness" else case.get("reference_case"),
        "adaptive": _adaptive_metadata(case),
        "verdict": verdict,
        "improved": improved,
        "reasons": reasons,
        "warnings": warnings,
        "timing": timing,
        "telemetry": None,
        "compiler": compiler_section,
        "image": image_section,
        "logs": logs,
    }
    json.dumps(record, allow_nan=False)
    return record


def run_snapshot_case(session: SnapshotSession, case: dict[str, Any]) -> dict[str, Any]:
    """Run one single-binary archived case for perf or correctness suites."""
    cid = case["id"]
    case_stage_dir = session.ctx.ws.run_stage / cid
    case_stage_dir.mkdir(parents=True, exist_ok=True)
    if session.backend == "optix":
        log_name = "candidate_cold.log"
        logs: dict[str, str | None] = {"candidate_cold": f"{cid}/{log_name}", "anchor_cold": None}
    else:
        log_name = "render.log"
        logs = {"render": f"{cid}/{log_name}"}
    try:
        return _run_snapshot_case_inner(session, case, case_stage_dir, case_stage_dir / log_name, logs)
    except (OSError, ValueError, RuntimeError) as error:
        return _failed_case_record(
            case, session.backend, "metric_error", f"case error: {error}", logs
        )


def _block_throughput_delta_pct(block: dict[str, Any]) -> float | None:
    ms_keys = ("a1_ms", "a2_ms", "b1_ms", "b2_ms")
    path_keys = ("a1_paths", "a2_paths", "b1_paths", "b2_paths")
    if all(block.get(k) is not None for k in ms_keys + path_keys):
        anc_ms = float(block["a1_ms"]) + float(block["a2_ms"])
        cand_ms = float(block["b1_ms"]) + float(block["b2_ms"])
        anc_paths = int(block["a1_paths"]) + int(block["a2_paths"])
        cand_paths = int(block["b1_paths"]) + int(block["b2_paths"])
        if anc_ms > 0.0 and cand_ms > 0.0 and anc_paths > 0 and cand_paths > 0:
            anc_mp = anc_paths / (anc_ms * 1000.0)
            cand_mp = cand_paths / (cand_ms * 1000.0)
            return (cand_mp / anc_mp - 1.0) * 100.0
    ratio = block.get("ratio")
    if ratio is not None and float(ratio) > 0.0:
        return (1.0 / float(ratio) - 1.0) * 100.0
    return None


def _throughput_delta_pct(timing: dict[str, Any] | None) -> float | None:
    """Return throughput delta percent (+ = faster, - = slower) from a timing section."""
    if not timing:
        return None
    blocks = timing.get("blocks")
    if isinstance(blocks, list) and blocks:
        deltas = [d for d in (_block_throughput_delta_pct(b) for b in blocks) if d is not None]
        if len(deltas) == len(blocks):
            deltas.sort()
            mid = len(deltas) // 2
            return deltas[mid] if len(deltas) % 2 else (deltas[mid - 1] + deltas[mid]) / 2.0
    anc_mp = timing.get("anchor_mpaths_per_second")
    cand_mp = timing.get("candidate_mpaths_per_second")
    if anc_mp is not None and cand_mp is not None and float(anc_mp) > 0.0 and float(cand_mp) > 0.0:
        return (float(cand_mp) / float(anc_mp) - 1.0) * 100.0
    time_delta = timing.get("delta_pct")
    if time_delta is not None and 1.0 + float(time_delta) / 100.0 > 0.0:
        return (1.0 / (1.0 + float(time_delta) / 100.0) - 1.0) * 100.0
    return None


def format_summary_table(run_record: dict[str, Any]) -> str:
    """Render a scannable terminal summary table sorted worst-verdict first."""
    mode = run_record["mode"]

    def _sort_key(case: dict[str, Any]) -> tuple[int, bool, float, str]:
        delta = _throughput_delta_pct(case.get("timing"))
        return (
            VERDICT_ORDER.get(case["verdict"], 0),
            delta is None,
            float(delta) if delta is not None else 0.0,
            case["id"],
        )

    cases = sorted(run_record["cases"], key=_sort_key)
    lines = [
        f"Run {run_record['run_id']} ({mode})  overall={run_record['overall_verdict']}",
    ]
    case_width = max(28, max((len(c["id"]) for c in cases), default=0))
    if mode == "abba":
        header = (
            f"{'CASE':<{case_width}} {'VERDICT':<9} {'DELTA':>8} {'SPREAD':>7} "
            f"{'MPATHS/S':>9} {'CAND ms':>9} {'REGS':>5} {'REASONS'}"
        )
        lines.append(header)
        lines.append("-" * len(header))
        for case in cases:
            timing = case.get("timing") or {}
            delta_v = _throughput_delta_pct(timing)
            spread_v = timing.get("spread_pct")
            mpaths_v = timing.get("candidate_mpaths_per_second")
            cand_v = timing.get("candidate_median_ms")
            delta = f"{delta_v:+.2f}%" if delta_v is not None else "n/a"
            spread = f"{spread_v:.2f}%" if spread_v is not None else "n/a"
            mpaths = f"{mpaths_v:.1f}" if mpaths_v is not None else "n/a"
            cand_ms = f"{cand_v:.1f}" if cand_v is not None else "n/a"
            regs_map = ((case.get("compiler") or {}).get("candidate") or {}).get(
                "raygen_properties"
            ) or {}
            regs = str(regs_map.get("register_count", "-"))
            tag = "IMPROVED" if case.get("improved") else case["verdict"]
            reasons = ", ".join(case.get("reasons", [])) or "-"
            lines.append(
                f"{case['id']:<{case_width}} {tag:<9} {delta:>8} {spread:>7} "
                f"{mpaths:>9} {cand_ms:>9} {regs:>5} {reasons}"
            )
    else:
        header = (
            f"{'CASE':<{case_width}} {'VERDICT':<9} {'MPATHS/S':>9} {'CAND ms':>9} "
            f"{'MAE':>10} {'RMSE':>10} {'REASONS'}"
        )
        lines.append(header)
        lines.append("-" * len(header))
        for case in cases:
            timing = case.get("timing") or {}
            mpaths_v = timing.get("candidate_mpaths_per_second")
            cand_v = timing.get("candidate_median_ms")
            mpaths = f"{mpaths_v:.1f}" if mpaths_v is not None else "n/a"
            cand_ms = f"{cand_v:.1f}" if cand_v is not None else "n/a"
            ref_m = (case.get("image") or {}).get("reference_metrics") or {}
            mae = f"{ref_m['mae']:.5f}" if ref_m.get("mae") is not None else "-"
            rmse = f"{ref_m['rmse']:.5f}" if ref_m.get("rmse") is not None else "-"
            reasons = ", ".join(case.get("reasons", [])) or "-"
            lines.append(
                f"{case['id']:<{case_width}} {case['verdict']:<9} {mpaths:>9} {cand_ms:>9} "
                f"{mae:>10} {rmse:>10} {reasons}"
            )
    return "\n".join(lines)


def _diagnostic_scales() -> dict[str, Any]:
    import compare

    return dict(compare.DIAGNOSTIC_SCALES)


def _build_run_record(
    *,
    run_id: str,
    mode: str,
    tag: str,
    git_info: dict[str, Any],
    binary_meta: dict[str, Any],
    anchor: dict[str, Any] | None,
    env_info: dict[str, Any],
    policy: dict[str, Any],
    case_records: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "run_id": run_id,
        "mode": mode,
        "runner": "flux_cli",
        "created_at": utc_now_iso(),
        "tag": tag,
        "git": git_info,
        "binary": binary_meta,
        "anchor": anchor,
        "environment": env_info,
        "policy": policy_snapshot(policy),
        "diagnostic_scales": _diagnostic_scales(),
        "overall_verdict": compute_overall_verdict(case_records),
        "cases": case_records,
    }


def _publish_run(
    store: Path, run_stage: Path, run_id: str, record: dict[str, Any], no_report: bool
) -> Path:
    write_json_atomic(run_stage / "run.json", record, store / "tmp")
    runs_dir = store / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    final_dir = runs_dir / run_id
    os.replace(run_stage, final_dir)
    if not no_report:
        print(f"Dashboard: {report.write_report(store)}", flush=True)
    return final_dir


def cmd_pin(args: argparse.Namespace) -> int:
    store = args.store.expanduser().resolve()
    cleanup_stale_tmp(store)

    tag = args.name
    if not SAFE_ID_RE.fullmatch(tag) or tag in {"current", "current.json", ".", ".."}:
        raise PreconditionError(f"invalid anchor name '{tag}'")

    build_dir, _, build_type = validate_binary_args(args.build_dir, None, "anchor")
    assert build_dir is not None

    tmp_dir = store / "tmp"
    staged_dir = tmp_dir / f"anchor-{tag}-{secrets.token_hex(4)}"
    try:
        flux_bin = stage_flux_install(build_dir, staged_dir)
        rc_help, out_help = run_capture([str(flux_bin), "--help"])
        if rc_help != 0:
            raise PreconditionError(f"staged flux binary failed --help:\n{out_help}")

        binary_sha = sha256_file(flux_bin)
        git_info = collect_git_info(REPO_ROOT)
        env_info = collect_environment(None, build_type)
        pinned_at = utc_now_iso()
        anchor_meta = {
            "schema_version": 1,
            "name": tag,
            "sha": git_info["sha"],
            "short_sha": git_info["short_sha"],
            "branch": git_info["branch"],
            "dirty": git_info["dirty"],
            "build_type": build_type,
            "binary_sha256": binary_sha,
            "pinned_at": pinned_at,
            "source_build_dir": str(build_dir),
            "environment": env_info,
        }
        write_json_atomic(staged_dir / "anchor.json", anchor_meta, tmp_dir)

        dest_dir = store / "anchors" / tag
        replace_directory(staged_dir, dest_dir, tmp_dir)
    except BaseException:
        shutil.rmtree(staged_dir, ignore_errors=True)
        raise

    if args.set_current:
        write_json_atomic(
            store / "anchors" / "current.json",
            {"name": tag, "updated_at": pinned_at},
            tmp_dir,
        )

    print(
        f"Pinned anchor '{tag}' ({git_info['short_sha']}, {build_type}, "
        f"sha256={binary_sha[:12]}, current={args.set_current}) -> {store / 'anchors' / tag}",
        flush=True,
    )
    return 0


def _run_cold_probes(
    cases: list[dict[str, Any]],
    anchor_bin: Path,
    candidate_bin: Path,
    run_stage: Path,
    cache_root: Path,
) -> dict[str, dict[str, Any]]:
    cold_results: dict[str, dict[str, Any]] = {}
    for case in cases:
        cid = case["id"]
        case_dir = run_stage / cid
        case_dir.mkdir(parents=True, exist_ok=True)
        anchor_comp, a_fails, a_warns = run_cold_probe(
            anchor_bin,
            case,
            cache_optix=cache_root / "anchor" / cid / "optix",
            cache_cuda=cache_root / "anchor" / cid / "cuda",
            log_path=case_dir / "anchor_cold.log",
            scratch_exr=cache_root / f"probe-anchor-{cid}.exr",
        )
        cand_comp, c_fails, c_warns = run_cold_probe(
            candidate_bin,
            case,
            cache_optix=cache_root / "candidate" / cid / "optix",
            cache_cuda=cache_root / "candidate" / cid / "cuda",
            log_path=case_dir / "candidate_cold.log",
            scratch_exr=cache_root / f"probe-cand-{cid}.exr",
        )
        cold_results[cid] = {
            "anchor_compiler": anchor_comp,
            "candidate_compiler": cand_comp,
            "fail_reasons": dedup(a_fails + c_fails),
            "warnings": dedup(a_warns + c_warns),
        }
    return cold_results


def cmd_abba(args: argparse.Namespace) -> int:
    store = args.store.expanduser().resolve()
    extra_cases = args.extra_cases.expanduser().resolve() if args.extra_cases else None
    policy, cases, correctness_by_id = load_perf_catalog(
        extra_cases_path=extra_cases,
        case_ids=args.case,
        blocks_override=args.blocks,
        mode_filter=args.mode,
    )

    anchor_bin, anchor_meta = resolve_anchor(store, args.anchor)
    anchor_build_type = str(anchor_meta.get("build_type", "Unknown"))
    cand_build, cand_bin_arg, cand_build_type = validate_binary_args(
        args.candidate_build, args.candidate_bin, "candidate"
    )

    if (
        anchor_build_type != "Unknown"
        and cand_build_type != "Unknown"
        and anchor_build_type != cand_build_type
    ):
        raise PreconditionError(
            f"build_type mismatch: anchor '{anchor_meta['name']}' is {anchor_build_type}, "
            f"candidate is {cand_build_type}"
        )

    ref_cases = needed_reference_cases(cases, correctness_by_id, suite="perf")
    if not args.ensure_references:
        ensure_references(ref_cases, store / "references", auto_generate=False)

    gpu = ensure_gpu_lock("optix", Path(__file__).resolve())
    assert gpu is not None

    cleanup_stale_tmp(store)
    if args.ensure_references:
        ensure_references(ref_cases, store / "references", auto_generate=True)

    git_info = collect_git_info(REPO_ROOT)
    run_id = make_run_id(git_info["short_sha"], "abba")

    with staged_run_workspace(store, run_id) as ws:
        candidate_bin, binary_meta = resolve_and_stage_binary(
            cand_build, cand_bin_arg, args.candidate_bin, ws.cand_stage_dir, cand_build_type
        )
        use_trials = supports_trials(anchor_bin) and supports_trials(candidate_bin)
        env_info = collect_environment(gpu, cand_build_type)
        smi_field = probe_nvidia_smi_field(gpu)
        print(f"Compiling {len(cases)} cases", flush=True)
        cold_results = _run_cold_probes(cases, anchor_bin, candidate_bin, ws.run_stage, ws.cache_root)
        _, warmup_warns = run_thermal_warmup(candidate_bin, policy, ws.cache_root)

        session = AbbaSession(
            ctx=RunContext(store, ws, policy, correctness_by_id),
            anchor_bin=anchor_bin,
            candidate_bin=candidate_bin,
            use_trials=use_trials,
            gpu=gpu,
            smi_field=smi_field,
            session_warnings=warmup_warns,
        )
        case_records = []
        for index, case in enumerate(cases, start=1):
            print(f"[{index}/{len(cases)}] {case['id']}", flush=True)
            case_records.append(run_abba_case(session, case, cold_results[case["id"]]))

        run_record = _build_run_record(
            run_id=run_id,
            mode="abba",
            tag=args.tag,
            git_info=git_info,
            binary_meta=binary_meta,
            anchor={
                "name": anchor_meta["name"],
                "sha": anchor_meta["sha"],
                "short_sha": anchor_meta["short_sha"],
                "binary_sha256": anchor_meta["binary_sha256"],
                "build_type": anchor_build_type,
                "pinned_at": anchor_meta["pinned_at"],
            },
            env_info=env_info,
            policy=policy,
            case_records=case_records,
        )
        if extra_cases is not None:
            run_record["extra_cases"] = str(extra_cases)
        _publish_run(store, ws.run_stage, run_id, run_record, no_report=args.no_report)

    print(format_summary_table(run_record), flush=True)
    return verdict_exit_code(run_record["overall_verdict"])


def cmd_snapshot(args: argparse.Namespace) -> int:
    store = args.store.expanduser().resolve()
    if args.suite == "perf":
        if args.backend != "optix":
            raise PreconditionError("--suite perf requires --backend optix")
        policy, cases, correctness_by_id = load_perf_catalog(
            extra_cases_path=args.extra_cases.expanduser().resolve() if args.extra_cases else None,
            case_ids=args.case,
            mode_filter=args.mode,
        )
    else:
        if args.extra_cases is not None:
            raise PreconditionError("--extra-cases is only supported with --suite perf")
        if args.mode != "all":
            raise PreconditionError("--mode is only supported with --suite perf")
        policy = load_policy()
        cases, correctness_by_id = load_correctness_cases(case_ids=args.case)

    build_dir, flux_bin_arg, build_type = validate_binary_args(args.build_dir, args.flux_bin, "flux")

    ref_cases = needed_reference_cases(cases, correctness_by_id, suite=args.suite)
    needs_ref_gpu = False
    if not args.ensure_references:
        ensure_references(ref_cases, store / "references", auto_generate=False)
    else:
        needs_ref_gpu = bool(find_missing_references(ref_cases, store / "references"))

    gpu = ensure_gpu_lock(
        "optix" if args.backend == "optix" or needs_ref_gpu else args.backend,
        Path(__file__).resolve(),
    )
    cleanup_stale_tmp(store)
    if args.ensure_references and needs_ref_gpu:
        ensure_references(ref_cases, store / "references", auto_generate=True)

    git_info = collect_git_info(REPO_ROOT)
    run_id = make_run_id(git_info["short_sha"], "snapshot")

    with staged_run_workspace(store, run_id) as ws:
        flux_bin, binary_meta = resolve_and_stage_binary(
            build_dir, flux_bin_arg, args.flux_bin, ws.cand_stage_dir, build_type
        )
        env_info = collect_environment(gpu, build_type)

        session = SnapshotSession(
            ctx=RunContext(store, ws, policy, correctness_by_id),
            suite=args.suite,
            backend=args.backend,
            flux_bin=flux_bin,
        )
        case_records = []
        for index, case in enumerate(cases, start=1):
            print(f"[{index}/{len(cases)}] {case['id']}", flush=True)
            case_records.append(run_snapshot_case(session, case))

        run_record = _build_run_record(
            run_id=run_id,
            mode="snapshot",
            tag=args.tag,
            git_info=git_info,
            binary_meta=binary_meta,
            anchor=None,
            env_info=env_info,
            policy=policy,
            case_records=case_records,
        )
        _publish_run(store, ws.run_stage, run_id, run_record, no_report=args.no_report)

    print(format_summary_table(run_record), flush=True)
    return verdict_exit_code(run_record["overall_verdict"])


def cmd_report(args: argparse.Namespace) -> int:
    store = args.store.expanduser().resolve()
    output = args.output.expanduser().resolve() if args.output else None
    written = report.write_report(store, output)
    print(f"Wrote dashboard report: {written}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    pin_p = subparsers.add_parser("pin", help="Install and pin a relocatable anchor binary.")
    pin_p.add_argument("--build-dir", type=Path, required=True)
    pin_p.add_argument("--name", required=True)
    pin_p.add_argument(
        "--set-current",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Update anchors/current.json to point to this anchor.",
    )
    pin_p.add_argument("--store", type=Path, default=default_store())
    pin_p.set_defaults(func=cmd_pin)

    abba_p = subparsers.add_parser("abba", help="Run paired ABBA benchmarks against a pinned anchor.")
    cand_group = abba_p.add_mutually_exclusive_group(required=True)
    cand_group.add_argument("--candidate-build", type=Path)
    cand_group.add_argument("--candidate-bin", type=Path)
    abba_p.add_argument("--anchor", default="current")
    abba_p.add_argument("--blocks", type=int, default=None)
    abba_p.add_argument("--mode", choices=["all", "mk", "wf"], default="all")
    abba_p.add_argument("--case", action="append")
    abba_p.add_argument("--extra-cases", type=Path, default=None)
    abba_p.add_argument("--tag", default="")
    abba_p.add_argument("--ensure-references", action="store_true")
    abba_p.add_argument("--no-report", action="store_true")
    abba_p.add_argument("--store", type=Path, default=default_store())
    abba_p.set_defaults(func=cmd_abba)

    snap_p = subparsers.add_parser("snapshot", help="Run a single-binary archived pass.")
    bin_group = snap_p.add_mutually_exclusive_group(required=True)
    bin_group.add_argument("--flux-bin", type=Path)
    bin_group.add_argument("--build-dir", type=Path)
    snap_p.add_argument("--suite", choices=["perf", "correctness"], default="perf")
    snap_p.add_argument("--backend", choices=["optix", "embree"], default="optix")
    snap_p.add_argument("--mode", choices=["all", "mk", "wf"], default="all")
    snap_p.add_argument("--case", action="append")
    snap_p.add_argument("--extra-cases", type=Path, default=None)
    snap_p.add_argument("--tag", default="")
    snap_p.add_argument("--ensure-references", action="store_true")
    snap_p.add_argument("--no-report", action="store_true")
    snap_p.add_argument("--store", type=Path, default=default_store())
    snap_p.set_defaults(func=cmd_snapshot)

    rep_p = subparsers.add_parser("report", help="Regenerate the static HTML dashboard.")
    rep_p.add_argument("--store", type=Path, default=default_store())
    rep_p.add_argument("--output", type=Path, default=None)
    rep_p.set_defaults(func=cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except PreconditionError as error:
        print(f"ERROR: {error}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
