"""Pure policy, catalog, ABBA statistics, and verdict logic for FLux benchmarks."""

from __future__ import annotations

import math
from pathlib import Path
import re
import statistics
import tomllib
from typing import Any

ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT.parent / "Fixtures"
REPO_ROOT = ROOT.parents[2]
PERF_CASES_PATH = ROOT / "PerfCases.toml"
CASES_PATH = ROOT / "Cases.toml"

# HwSlowdown 0x08 | HwThermalSlowdown 0x40 | HwPowerBrakeSlowdown 0x80.
# SwThermalSlowdown 0x20 is tracked in sw_thermal_duty_pct without marking a run NOISY.
ABNORMAL_THROTTLE_MASK = 0xC8
SW_THERMAL_BIT = 0x20

VERDICT_ORDER = {"FAIL": 0, "NOISY": 1, "WARN": 2, "PASS": 3}

SCHEDULING_MODES = ("mk", "wf")
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_RESERVED_CASE_KEYS = frozenset({"scene_id", "scheduling"})

REQUIRED_POLICY_KEYS = (
    "warmup_scene",
    "warmup_seconds",
    "abba_blocks",
    "slot_warmup",
    "slot_trials",
    "cooldown_target_c",
    "cooldown_max_seconds",
    "warn_pct",
    "fail_pct",
    "max_spread_pct",
    "adaptive_path_warn_pct",
    "relmse_epsilon",
)

# Raygen properties of an OptiX compile, lower is better.
RAYGEN_COST_KEYS = (
    "register_count",
    "continuation_stack_bytes",
    "continuation_spills_bytes",
    "direct_stack_bytes",
)


class PreconditionError(RuntimeError):
    """Raised when CLI arguments, catalogs, anchors, or environment fail validation."""


def dedup(items: list[str]) -> list[str]:
    """Return items in first-seen order without duplicates."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def read_toml_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise PreconditionError(f"TOML file not found: {path}")
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise PreconditionError(f"failed to parse {path}: {error}") from error


def reference_thresholds_of(ref_case: dict[str, Any] | None) -> dict[str, float] | None:
    if ref_case is None:
        return None
    return {"mae": float(ref_case["mae"]), "rmse": float(ref_case["rmse"])}


def empty_image_section(
    reference_thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "reference_metrics": None,
        "reference_thresholds": reference_thresholds,
        "anchor_metrics": None,
        "files": {},
        "exrs": {"candidate": None, "anchor": None, "reference": None},
    }


def policy_snapshot(policy: dict[str, Any]) -> dict[str, Any]:
    return {
        "abba_blocks": int(policy["abba_blocks"]),
        "slot_warmup": int(policy["slot_warmup"]),
        "slot_trials": int(policy["slot_trials"]),
        "cooldown_target_c": int(policy["cooldown_target_c"]),
        "cooldown_max_seconds": float(policy["cooldown_max_seconds"]),
        "warn_pct": float(policy["warn_pct"]),
        "fail_pct": float(policy["fail_pct"]),
        "max_spread_pct": float(policy["max_spread_pct"]),
        "adaptive_path_warn_pct": float(policy["adaptive_path_warn_pct"]),
        "relmse_epsilon": float(policy["relmse_epsilon"]),
        "warmup_seconds": float(policy["warmup_seconds"]),
        "ray_query": bool(policy.get("ray_query", False)),
    }


def _validate_policy(policy: dict[str, Any]) -> dict[str, Any]:
    missing = [key for key in REQUIRED_POLICY_KEYS if key not in policy]
    if missing:
        raise PreconditionError(f"PerfCases.toml [policy] missing keys: {', '.join(missing)}")
    blocks = policy["abba_blocks"]
    if not is_int(blocks) or blocks < 2:
        raise PreconditionError(f"abba_blocks must be an integer >= 2, got {blocks!r}")
    if not is_int(policy["slot_warmup"]) or policy["slot_warmup"] < 0:
        raise PreconditionError(f"slot_warmup must be an integer >= 0, got {policy['slot_warmup']!r}")
    if not is_int(policy["slot_trials"]) or policy["slot_trials"] < 1:
        raise PreconditionError(f"slot_trials must be an integer >= 1, got {policy['slot_trials']!r}")
    if float(policy["warmup_seconds"]) < 0.0:
        raise PreconditionError(f"warmup_seconds must be >= 0, got {policy['warmup_seconds']!r}")
    if not is_int(policy["cooldown_target_c"]) or policy["cooldown_target_c"] < 0:
        raise PreconditionError(
            f"cooldown_target_c must be an integer >= 0, got {policy['cooldown_target_c']!r}"
        )
    if float(policy["cooldown_max_seconds"]) < 0.0:
        raise PreconditionError(
            f"cooldown_max_seconds must be >= 0, got {policy['cooldown_max_seconds']!r}"
        )
    if float(policy["warn_pct"]) <= 0.0:
        raise PreconditionError(f"warn_pct must be > 0, got {policy['warn_pct']!r}")
    if float(policy["fail_pct"]) < float(policy["warn_pct"]):
        raise PreconditionError("fail_pct must be >= warn_pct")
    if float(policy["max_spread_pct"]) <= 0.0:
        raise PreconditionError(f"max_spread_pct must be > 0, got {policy['max_spread_pct']!r}")
    if float(policy["adaptive_path_warn_pct"]) <= 0.0:
        raise PreconditionError("adaptive_path_warn_pct must be > 0")
    if float(policy["relmse_epsilon"]) <= 0.0:
        raise PreconditionError("relmse_epsilon must be > 0")
    if "ray_query" in policy and not isinstance(policy["ray_query"], bool):
        raise PreconditionError(f"ray_query must be a boolean, got {policy['ray_query']!r}")
    warmup_scene = FIXTURES / str(policy["warmup_scene"])
    if not warmup_scene.is_file():
        raise PreconditionError(f"warmup_scene not found: {warmup_scene}")
    return dict(policy)


def _extract_policy(
    data: dict[str, Any], perf_path: Path, blocks_override: int | None = None
) -> dict[str, Any]:
    if "policy" not in data or not isinstance(data["policy"], dict):
        raise PreconditionError(f"{perf_path}: missing [policy] section")
    policy = dict(data["policy"])
    if blocks_override is not None:
        policy["abba_blocks"] = blocks_override
    return _validate_policy(policy)


def load_policy(perf_path: Path = PERF_CASES_PATH) -> dict[str, Any]:
    """Load and validate the [policy] table from PerfCases.toml."""
    return _extract_policy(read_toml_file(perf_path), perf_path)


def _select_cases(
    cases: list[dict[str, Any]],
    known_ids: set[str],
    case_ids: list[str] | None,
    label: str,
) -> list[dict[str, Any]]:
    if case_ids:
        unknown = sorted(set(case_ids) - known_ids)
        if unknown:
            raise PreconditionError(
                f"unknown {label} cases: {', '.join(unknown)} (known: {', '.join(sorted(known_ids))})"
            )
        wanted = set(case_ids)
        cases = [case for case in cases if case["id"] in wanted]
    if not cases:
        raise PreconditionError(f"no {label} cases selected")
    return cases


def load_correctness_cases(
    cases_path: Path = CASES_PATH, case_ids: list[str] | None = None
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load and optionally filter correctness cases from Cases.toml."""
    all_cases = [dict(case) for case in read_toml_file(cases_path).get("case", [])]
    by_id = {case["id"]: case for case in all_cases}
    selected = _select_cases(all_cases, set(by_id), case_ids, "correctness")
    return selected, by_id


def _expand_perf_case(
    raw: dict[str, Any], policy: dict[str, Any]
) -> list[dict[str, Any]]:
    cid = raw["id"]
    if not isinstance(cid, str) or not SAFE_ID_RE.fullmatch(cid) or cid in {".", ".."}:
        raise PreconditionError(f"invalid perf case id {cid!r}")
    reserved = sorted(set(raw) & _RESERVED_CASE_KEYS)
    if reserved:
        raise PreconditionError(f"{cid}: reserved field(s) cannot be authored: {', '.join(reserved)}")

    if "modes" not in raw:
        if "wavefront" in raw and not isinstance(raw["wavefront"], bool):
            raise PreconditionError(f"{cid}: wavefront must be a boolean, got {raw['wavefront']!r}")
        expanded = dict(raw)
        wf = expanded.get("wavefront", False)
        expanded["scene_id"] = cid
        expanded["scheduling"] = "wf" if wf else "mk"
        expanded["wavefront"] = wf
        if "ray_query" not in expanded:
            expanded["ray_query"] = bool(policy.get("ray_query", False))
        return [expanded]

    if "wavefront" in raw:
        raise PreconditionError(f"{cid}: cannot specify both 'modes' and 'wavefront'")
    modes = raw["modes"]
    if not isinstance(modes, list) or not modes or any(not isinstance(m, str) for m in modes):
        raise PreconditionError(f"{cid}: modes must be a non-empty list of strings, got {modes!r}")
    invalid = [m for m in modes if m not in SCHEDULING_MODES]
    if invalid:
        raise PreconditionError(
            f"{cid}: unsupported scheduling mode(s): {', '.join(invalid)} "
            f"(expected one of {', '.join(SCHEDULING_MODES)})"
        )
    if len(set(modes)) != len(modes):
        raise PreconditionError(f"{cid}: duplicate entries in modes: {modes!r}")
    base = {k: v for k, v in raw.items() if k != "modes"}
    result: list[dict[str, Any]] = []
    for mode in modes:
        merged = dict(base)
        merged["id"] = f"{cid}@{mode}"
        merged["scene_id"] = cid
        merged["scheduling"] = mode
        merged["wavefront"] = mode == "wf"
        if "ray_query" not in merged:
            merged["ray_query"] = bool(policy.get("ray_query", False))
        result.append(merged)
    return result


def _select_perf_cases(
    cases: list[dict[str, Any]],
    case_ids: list[str] | None,
    mode_filter: str,
) -> list[dict[str, Any]]:
    if mode_filter not in ("all", *SCHEDULING_MODES):
        raise PreconditionError(f"invalid scheduling mode filter {mode_filter!r}")
    selected = cases
    if case_ids:
        known_ids = {c["id"]: c for c in cases}
        known_scenes = {c["scene_id"] for c in cases}
        unknown = sorted(set(case_ids) - set(known_ids) - known_scenes)
        if unknown:
            raise PreconditionError(
                f"unknown perf cases: {', '.join(unknown)} (known: {', '.join(sorted(known_scenes))})"
            )
        if mode_filter != "all":
            conflicts = [
                cid for cid in case_ids
                if cid in known_ids and cid not in known_scenes and known_ids[cid]["scheduling"] != mode_filter
            ]
            if conflicts:
                raise PreconditionError(
                    f"case selection {', '.join(conflicts)} conflicts with --mode {mode_filter}"
                )
        wanted = set(case_ids)
        selected = [c for c in cases if c["id"] in wanted or c["scene_id"] in wanted]
    if mode_filter != "all":
        selected = [c for c in selected if c["scheduling"] == mode_filter]
    if not selected:
        raise PreconditionError("no perf cases selected")
    return selected


def load_perf_catalog(
    perf_path: Path = PERF_CASES_PATH,
    extra_cases_path: Path | None = None,
    cases_path: Path = CASES_PATH,
    case_ids: list[str] | None = None,
    blocks_override: int | None = None,
    mode_filter: str = "all",
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load and validate PerfCases.toml, optional extra cases, and Cases.toml links."""
    data = read_toml_file(perf_path)
    policy = _extract_policy(data, perf_path, blocks_override=blocks_override)

    raw_cases: list[dict[str, Any]] = [dict(item) for item in data.get("case", [])]
    if extra_cases_path is not None:
        extra_data = read_toml_file(extra_cases_path)
        if "policy" in extra_data:
            raise PreconditionError(
                f"{extra_cases_path}: --extra-cases must not contain a [policy] section"
            )
        unexpected = sorted(set(extra_data) - {"case"})
        if unexpected:
            raise PreconditionError(
                f"{extra_cases_path}: unsupported top-level keys: {', '.join(unexpected)}"
            )
        extra_cases = extra_data.get("case", [])
        if not isinstance(extra_cases, list):
            raise PreconditionError(f"{extra_cases_path}: [[case]] entries must form a list")
        raw_cases.extend(dict(item) for item in extra_cases)

    correctness_data = read_toml_file(cases_path)
    correctness_by_id = {case["id"]: dict(case) for case in correctness_data.get("case", [])}

    seen_scene_ids: set[str] = set()
    seen_ids: set[str] = set()
    cases: list[dict[str, Any]] = []
    for raw in raw_cases:
        for field in ("id", "scene", "spp"):
            if field not in raw:
                raise PreconditionError(f"perf case missing required field '{field}': {raw}")
        expanded_cases = _expand_perf_case(raw, policy)
        if raw["id"] in seen_scene_ids:
            raise PreconditionError(f"duplicate perf case id '{raw['id']}'")
        seen_scene_ids.add(raw["id"])
        for case in expanded_cases:
            cid = case["id"]
            if cid in seen_ids:
                raise PreconditionError(f"duplicate expanded perf case id '{cid}'")
            seen_ids.add(cid)

            scene_path = FIXTURES / str(case["scene"])
            if not scene_path.is_file():
                raise PreconditionError(f"{cid}: scene not found: {scene_path}")

            spp = case["spp"]
            if not is_int(spp) or spp < 1:
                raise PreconditionError(f"{cid}: spp must be an integer >= 1, got {spp!r}")

            if "timing_spp" in case:
                timing_spp = case["timing_spp"]
                if not is_int(timing_spp) or timing_spp < 1 or timing_spp > spp:
                    raise PreconditionError(
                        f"{cid}: timing_spp must be an integer in [1, {spp}], got {timing_spp!r}"
                    )

            if "ray_query" in case and not isinstance(case["ray_query"], bool):
                raise PreconditionError(
                    f"{cid}: ray_query must be a boolean, got {case['ray_query']!r}"
                )
            if "wavefront_capacity" in case:
                cap = case["wavefront_capacity"]
                if not case.get("wavefront", False):
                    raise PreconditionError(f"{cid}: wavefront_capacity requires wavefront = true")
                if not is_int(cap) or cap < 1:
                    raise PreconditionError(
                        f"{cid}: wavefront_capacity must be an integer >= 1, got {cap!r}"
                    )

            ref_id = case.get("reference_case")
            if ref_id is not None:
                if ref_id not in correctness_by_id:
                    raise PreconditionError(
                        f"{cid}: unknown reference_case '{ref_id}' in {cases_path.name}"
                    )
                ref_spp = correctness_by_id[ref_id]["spp"]
                if spp < ref_spp:
                    raise PreconditionError(
                        f"{cid}: spp ({spp}) must be >= reference_case '{ref_id}' spp ({ref_spp})"
                    )
            cases.append(case)

    selected = _select_perf_cases(cases, case_ids, mode_filter)
    return policy, selected, correctness_by_id


def extract_slot_timing(parsed: dict[str, Any], expected_trials: int) -> tuple[float, int] | None:
    """Return median (elapsed_ms, camera_paths) from the trailing expected_trials render reports."""
    trials = parsed.get("render_stats_trials") or []
    if not trials and parsed.get("render_stats") is not None:
        trials = [parsed["render_stats"]]
    if len(trials) < expected_trials:
        return None
    sample_trials = trials[-expected_trials:]
    times = [float(t["elapsed_ms"]) for t in sample_trials]
    paths = [int(t["camera_paths"]) for t in sample_trials]
    if any(not math.isfinite(ms) or ms <= 0.0 for ms in times):
        return None
    return float(statistics.median(times)), int(round(statistics.median(paths)))


def compute_abba_stats(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute paired ABBA ratios, robust median delta, spread, and pooled path delta."""
    if len(blocks) < 2:
        raise ValueError(f"ABBA requires at least 2 blocks, got {len(blocks)}")

    enriched: list[dict[str, Any]] = []
    ratios: list[float] = []
    a_times: list[float] = []
    b_times: list[float] = []
    anchor_total_paths = 0
    candidate_total_paths = 0

    for idx, block in enumerate(blocks, start=1):
        a1 = float(block["a1_ms"])
        b1 = float(block["b1_ms"])
        b2 = float(block["b2_ms"])
        a2 = float(block["a2_ms"])
        for label, value in (("a1_ms", a1), ("b1_ms", b1), ("b2_ms", b2), ("a2_ms", a2)):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"block {idx}: {label} must be finite and > 0, got {value!r}")

        ratio = (b1 + b2) / (a1 + a2)
        if not math.isfinite(ratio) or ratio <= 0.0:
            raise ValueError(f"block {idx}: invalid ratio {ratio!r}")

        a1_p = int(block.get("a1_paths", 0))
        b1_p = int(block.get("b1_paths", 0))
        b2_p = int(block.get("b2_paths", 0))
        a2_p = int(block.get("a2_paths", 0))

        ratios.append(ratio)
        a_times.extend((a1, a2))
        b_times.extend((b1, b2))
        anchor_total_paths += a1_p + a2_p
        candidate_total_paths += b1_p + b2_p
        enriched.append(
            {
                "block": int(block.get("block", idx)),
                "a1_ms": a1,
                "b1_ms": b1,
                "b2_ms": b2,
                "a2_ms": a2,
                "ratio": ratio,
                "a1_paths": a1_p,
                "b1_paths": b1_p,
                "b2_paths": b2_p,
                "a2_paths": a2_p,
            }
        )

    median_ratio = float(statistics.median(ratios))
    geomean_ratio = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
    min_ratio = min(ratios)
    max_ratio = max(ratios)

    anchor_total_ms = sum(a_times)
    candidate_total_ms = sum(b_times)
    if anchor_total_paths > 0:
        path_delta_pct: float | None = (
            (candidate_total_paths - anchor_total_paths) / anchor_total_paths
        ) * 100.0
    else:
        path_delta_pct = None

    return {
        "anchor_median_ms": float(statistics.median(a_times)),
        "candidate_median_ms": float(statistics.median(b_times)),
        "anchor_mpaths_per_second": anchor_total_paths / (anchor_total_ms * 1000.0),
        "candidate_mpaths_per_second": candidate_total_paths / (candidate_total_ms * 1000.0),
        "delta_pct": (median_ratio - 1.0) * 100.0,
        "geomean_delta_pct": (geomean_ratio - 1.0) * 100.0,
        "spread_pct": (max_ratio - min_ratio) * 100.0,
        "ci_low_pct": (min_ratio - 1.0) * 100.0,
        "ci_high_pct": (max_ratio - 1.0) * 100.0,
        "blocks": enriched,
        "path_delta_pct": path_delta_pct,
        "anchor_total_paths": anchor_total_paths,
        "candidate_total_paths": candidate_total_paths,
    }


def parse_nvidia_smi_samples(lines: list[str]) -> dict[str, Any] | None:
    """Aggregate CSV lines from nvidia-smi clock, temperature, and event-reason polling."""
    clocks: list[int] = []
    temps: list[int] = []
    masks: list[int] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            clock = int(round(float(parts[0])))
            temp = int(round(float(parts[1])))
            mask = int(parts[2], 0)
        except ValueError:
            continue
        clocks.append(clock)
        temps.append(temp)
        masks.append(mask)

    if not clocks:
        return None

    active_mask = 0
    sw_thermal_hits = 0
    for mask in masks:
        active_mask |= mask
        if mask & SW_THERMAL_BIT:
            sw_thermal_hits += 1

    abnormal_mask = active_mask & ABNORMAL_THROTTLE_MASK
    return {
        "samples": len(clocks),
        "sm_clock_min_mhz": min(clocks),
        "sm_clock_median_mhz": int(round(statistics.median(clocks))),
        "sm_clock_max_mhz": max(clocks),
        "temp_max_c": max(temps),
        "active_event_mask": f"0x{active_mask:016x}",
        "abnormal_throttle_mask": f"0x{abnormal_mask:016x}",
        "sw_thermal_duty_pct": (sw_thermal_hits / len(clocks)) * 100.0,
    }


def find_compiler_regressions(
    anchor: dict[str, Any] | None, candidate: dict[str, Any] | None
) -> list[str]:
    """Describe each OptiX compiler cost that is higher in the candidate than in the anchor."""

    def costs(compiler: dict[str, Any] | None) -> dict[str, Any]:
        compiler = compiler or {}
        raygen = compiler.get("raygen_properties") or {}
        return {
            **{key: raygen.get(key) for key in RAYGEN_COST_KEYS},
            "max_shader_direct_stack_bytes": compiler.get("max_shader_direct_stack_bytes"),
        }

    before = costs(anchor)
    return [
        f"{key} {before[key]} -> {after}"
        for key, after in costs(candidate).items()
        if is_int(before[key]) and is_int(after) and after > before[key]
    ]


def evaluate_case_verdict(
    *,
    policy: dict[str, Any],
    timing: dict[str, Any] | None = None,
    telemetry: dict[str, Any] | None = None,
    telemetry_expected: bool = False,
    compiler_regressions: list[str] | None = None,
    reference_metrics: dict[str, Any] | None = None,
    reference_thresholds: dict[str, Any] | None = None,
    candidate_metrics: dict[str, Any] | None = None,
    check_paths: bool = False,
    extra_fail_reasons: list[str] | None = None,
    extra_warnings: list[str] | None = None,
) -> tuple[str, bool, list[str], list[str]]:
    """Compute case verdict, improved flag, reasons, and warnings with strict precedence."""
    fail_reasons: list[str] = list(extra_fail_reasons or [])
    noisy_reasons: list[str] = []
    warn_reasons: list[str] = []
    warnings: list[str] = list(extra_warnings or [])

    if compiler_regressions:
        warn_reasons.append("compiler_regression")
        warnings.append(f"compiler_regression: {', '.join(compiler_regressions)}")

    pixel_metrics = reference_metrics if reference_metrics is not None else candidate_metrics
    if pixel_metrics is not None:
        if pixel_metrics.get("nan_count", 0) > 0 or pixel_metrics.get("inf_count", 0) > 0:
            fail_reasons.append("non_finite_pixels")
        if pixel_metrics.get("neg_count", 0) > 0:
            warn_reasons.append("negative_pixels")
            warnings.append(f"negative_pixels: {pixel_metrics['neg_count']} negative channel values")

    if reference_metrics is not None and reference_thresholds is not None:
        mae = reference_metrics.get("mae")
        rmse = reference_metrics.get("rmse")
        mae_limit = reference_thresholds.get("mae")
        rmse_limit = reference_thresholds.get("rmse")
        mae_failed = mae_limit is not None and (mae is None or mae > mae_limit)
        rmse_failed = rmse_limit is not None and (rmse is None or rmse > rmse_limit)
        if mae_failed or rmse_failed:
            fail_reasons.append("image_threshold_exceeded")

    has_abba_timing = timing is not None and "delta_pct" in timing
    if has_abba_timing:
        assert timing is not None
        delta_pct = float(timing["delta_pct"])
        spread_pct = float(timing["spread_pct"])
        ci_low_pct = float(timing["ci_low_pct"])
        blocks = timing.get("blocks", [])
        warn_pct = float(policy["warn_pct"])
        fail_pct = float(policy["fail_pct"])
        max_spread_pct = float(policy["max_spread_pct"])
        path_warn_pct = float(policy["adaptive_path_warn_pct"])

        if ci_low_pct >= fail_pct:
            fail_reasons.append("timing_regression_unconditional")
        elif spread_pct < max_spread_pct and delta_pct >= fail_pct:
            fail_reasons.append("timing_regression")

        if spread_pct >= max_spread_pct:
            noisy_reasons.append("timing_spread_noisy")

        if (
            delta_pct >= warn_pct
            and "timing_regression_unconditional" not in fail_reasons
            and "timing_regression" not in fail_reasons
        ):
            warn_reasons.append("timing_warn")

        if check_paths:
            path_delta = timing.get("path_delta_pct")
            if path_delta is None or abs(float(path_delta)) >= path_warn_pct:
                warn_reasons.append("adaptive_path_delta")
                delta_str = "missing" if path_delta is None else f"{float(path_delta):+.2f}%"
                warnings.append(f"adaptive_path_delta: {delta_str}")

        if len(blocks) < 3:
            warn_reasons.append("low_block_count")
            warnings.append(f"low_block_count: {len(blocks)} blocks (< 3)")

    if telemetry_expected:
        if telemetry is None:
            warn_reasons.append("telemetry_unavailable")
            warnings.append("telemetry_unavailable: nvidia-smi sampling failed")
        else:
            raw_mask = telemetry.get("active_event_mask", 0)
            mask_int = int(raw_mask, 0) if isinstance(raw_mask, str) else int(raw_mask)
            if (mask_int & ABNORMAL_THROTTLE_MASK) != 0:
                noisy_reasons.append("gpu_throttled")

    fail_reasons = dedup(fail_reasons)
    noisy_reasons = dedup(noisy_reasons)
    warn_reasons = dedup(warn_reasons)
    warnings = dedup(warnings)
    reasons = dedup(fail_reasons + noisy_reasons + warn_reasons)

    if fail_reasons:
        verdict = "FAIL"
    elif noisy_reasons:
        verdict = "NOISY"
    elif warn_reasons:
        verdict = "WARN"
    else:
        verdict = "PASS"

    improved = False
    if verdict == "PASS" and has_abba_timing:
        assert timing is not None
        improved = (
            float(timing["spread_pct"]) < float(policy["max_spread_pct"])
            and float(timing["delta_pct"]) <= -float(policy["warn_pct"])
            and float(timing["ci_high_pct"]) < 0.0
        )

    return verdict, improved, reasons, warnings


def compute_overall_verdict(cases: list[dict[str, Any]]) -> str:
    if not cases:
        return "PASS"
    worst = min(cases, key=lambda item: VERDICT_ORDER.get(item.get("verdict", "FAIL"), 0))
    return str(worst.get("verdict", "FAIL"))


def verdict_exit_code(verdict: str) -> int:
    if verdict == "FAIL":
        return 1
    if verdict == "NOISY":
        return 3
    return 0
