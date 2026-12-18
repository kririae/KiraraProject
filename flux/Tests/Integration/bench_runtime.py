"""Store operations, GPU locking, telemetry, binary staging, and subprocess execution for FLux."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import secrets
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
from typing import Any

from bench_gate import (
    FIXTURES,
    PreconditionError,
    REPO_ROOT,
    ROOT,
    is_int,
    parse_nvidia_smi_samples,
    read_toml_file,
)

WITH_GPU = REPO_ROOT / "tools" / "with-gpu.sh"
FLUX_TIMEOUT_SECONDS = 600
OPTIX_CACHE_MAXSIZE_BYTES = "1073741824"
STALE_TMP_SECONDS = 24 * 3600


@dataclass(frozen=True)
class RunWorkspace:
    """Staging paths for one benchmark run, cleaned up automatically on exit."""

    cand_stage_dir: Path
    cache_root: Path
    run_stage: Path
    final_run_dir: Path


@contextmanager
def staged_run_workspace(store: Path, run_id: str) -> Iterator[RunWorkspace]:
    """Create staging directories for a run and remove temporary artifacts on exit."""
    tmp_dir = store / "tmp"
    ws = RunWorkspace(
        cand_stage_dir=tmp_dir / f"cand-{run_id}",
        cache_root=tmp_dir / f"cache-{run_id}",
        run_stage=tmp_dir / f"run-{run_id}",
        final_run_dir=store / "runs" / run_id,
    )
    ws.run_stage.mkdir(parents=True, exist_ok=True)
    try:
        yield ws
    finally:
        shutil.rmtree(ws.cand_stage_dir, ignore_errors=True)
        shutil.rmtree(ws.cache_root, ignore_errors=True)
        if ws.run_stage.exists():
            shutil.rmtree(ws.run_stage, ignore_errors=True)


def default_store() -> Path:
    """Return the persistent dashboard store outside build directories."""
    override = os.environ.get("FLUX_DASHBOARD_STORE")
    if override:
        return Path(override).expanduser()
    xdg_state = os.environ.get("XDG_STATE_HOME")
    if xdg_state:
        return Path(xdg_state).expanduser() / "flux-dashboard"
    return Path.home() / ".local" / "state" / "flux-dashboard"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_run_id(short_sha: str, mode: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    clean_sha = re.sub(r"[^0-9a-zA-Z]+", "", short_sha)[:12] or "unknown"
    return f"{stamp}-{clean_sha}-{mode}-{secrets.token_hex(2)}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: Any, tmp_dir: Path) -> None:
    """Serialize JSON strictly without NaN/Inf and atomically replace path."""
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    staged = tmp_dir / f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        staged.write_text(text, encoding="utf-8")
        os.replace(staged, path)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise


def replace_directory(src_dir: Path, dst_dir: Path, tmp_dir: Path) -> None:
    """Replace dst_dir with src_dir using same-filesystem renames."""
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    if not dst_dir.exists():
        os.replace(src_dir, dst_dir)
        return
    tmp_dir.mkdir(parents=True, exist_ok=True)
    backup = tmp_dir / f"old-{dst_dir.name}-{secrets.token_hex(4)}"
    os.replace(dst_dir, backup)
    try:
        os.replace(src_dir, dst_dir)
    except BaseException:
        if not dst_dir.exists() and backup.exists():
            os.replace(backup, dst_dir)
        raise
    shutil.rmtree(backup, ignore_errors=True)


def cleanup_stale_tmp(store: Path, max_age_seconds: float = STALE_TMP_SECONDS) -> list[str]:
    """Remove abandoned staging entries under store/tmp older than max_age_seconds."""
    tmp_dir = store / "tmp"
    if not tmp_dir.is_dir():
        return []
    cutoff = time.time() - max_age_seconds
    removed: list[str] = []
    for entry in tmp_dir.iterdir():
        try:
            if entry.lstat().st_mtime >= cutoff:
                continue
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)
            else:
                entry.unlink()
            removed.append(entry.name)
        except OSError:
            continue
    return removed


def archive_reference_blob(ref_exr: Path, store: Path) -> Path:
    """Copy a reference EXR into content-addressed store/blobs/<sha256>.exr once."""
    digest = sha256_file(ref_exr)
    blobs_dir = store / "blobs"
    dest = blobs_dir / f"{digest}.exr"
    if dest.exists():
        return dest.resolve()
    blobs_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = store / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    staged = tmp_dir / f"blob-{digest[:16]}-{secrets.token_hex(4)}.exr"
    try:
        shutil.copyfile(ref_exr, staged)
        os.replace(staged, dest)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    return dest.resolve()


def resolve_target_gpu() -> str:
    """Return the single numeric GPU ordinal from CUDA_VISIBLE_DEVICES or '0'."""
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES") or "0"
    if not re.fullmatch(r"[0-9]+", gpu):
        raise PreconditionError(f"CUDA_VISIBLE_DEVICES must name one GPU, not '{gpu}'")
    return gpu


def ensure_gpu_lock(backend: str, entry_script: Path) -> str | None:
    """Acquire tools/with-gpu.sh once via re-exec of entry_script when running on OptiX."""
    if backend != "optix":
        return None
    gpu = resolve_target_gpu()
    if sys.platform == "win32":
        return gpu
    held = os.environ.get("KRR_GPU_LOCK_HELD")
    if not held:
        if not WITH_GPU.is_file():
            raise PreconditionError(f"GPU lock script not found: {WITH_GPU}")
        sys.stdout.flush()
        sys.stderr.flush()
        argv = ["bash", str(WITH_GPU), sys.executable, str(entry_script.resolve()), *sys.argv[1:]]
        os.execvp("bash", argv)
    if held != gpu:
        raise PreconditionError(
            f"KRR_GPU_LOCK_HELD is '{held}', which does not match target GPU '{gpu}'"
        )
    return gpu


def read_cmake_build_type(build_dir: Path) -> str:
    """Parse CMAKE_BUILD_TYPE from CMakeCache.txt, normalizing empty to 'Unknown'."""
    cache_path = build_dir / "CMakeCache.txt"
    if not cache_path.is_file():
        return "Unknown"
    for line in cache_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.match(r"^CMAKE_BUILD_TYPE:[^=]*=(.*)$", line)
        if match:
            value = match.group(1).strip()
            return value if value else "Unknown"
    return "Unknown"


def read_scene_resolution(scene_path: Path) -> tuple[int, int] | None:
    """Read (width, height) from a FLux TOML scene's [film].resolution, if declared."""
    data = read_toml_file(scene_path)
    film = data.get("film")
    if not isinstance(film, dict):
        return None
    res = film.get("resolution")
    if isinstance(res, list) and len(res) == 2 and all(is_int(v) and v >= 0 for v in res):
        return int(res[0]), int(res[1])
    return None


def run_capture(cmd: list[str], *, cwd: Path | None = None, timeout: int = 30) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout
    except (OSError, subprocess.TimeoutExpired):
        return -1, ""


def collect_git_info(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    rc_sha, out_sha = run_capture(["git", "rev-parse", "HEAD"], cwd=repo_root)
    rc_short, out_short = run_capture(["git", "rev-parse", "--short=9", "HEAD"], cwd=repo_root)
    rc_branch, out_branch = run_capture(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root)
    rc_dirty, out_dirty = run_capture(["git", "status", "--porcelain"], cwd=repo_root)
    return {
        "sha": out_sha.strip() if rc_sha == 0 else "unknown",
        "short_sha": out_short.strip() if rc_short == 0 else "unknown",
        "branch": out_branch.strip() if rc_branch == 0 else "unknown",
        "dirty": bool(out_dirty.strip()) if rc_dirty == 0 else False,
    }


def collect_environment(gpu: str | None, build_type: str) -> dict[str, Any]:
    gpu_name = "Unknown"
    driver_version = "Unknown"
    cuda_version = "Unknown"
    query_gpu = gpu if gpu is not None else (os.environ.get("CUDA_VISIBLE_DEVICES") or "0")

    rc, out = run_capture(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader", "-i", query_gpu]
    )
    if rc == 0 and out.strip():
        parts = [p.strip() for p in out.strip().splitlines()[0].split(",")]
        if len(parts) >= 2:
            gpu_name, driver_version = parts[0], parts[1]

    rc_smi, out_smi = run_capture(["nvidia-smi"])
    if rc_smi == 0:
        match = re.search(r"CUDA(?:\s+UMD)?\s+Version:\s*([0-9.]+)", out_smi, re.IGNORECASE)
        if match:
            cuda_version = match.group(1)
    if cuda_version == "Unknown":
        rc_ver, out_ver = run_capture(["nvidia-smi", "--version"])
        if rc_ver == 0:
            match = re.search(r"CUDA(?:\s+UMD)?\s+version\s*:\s*([0-9.]+)", out_ver, re.IGNORECASE)
            if match:
                cuda_version = match.group(1)

    return {
        "gpu_name": gpu_name,
        "nvidia_driver_version": driver_version,
        "cuda_version": cuda_version,
        "hostname": socket.gethostname(),
        "os": platform.system(),
        "build_type": build_type,
    }


def probe_nvidia_smi_field(gpu: str) -> str | None:
    """Return the supported nvidia-smi throttle field name, or None if unavailable."""
    for field in ("clocks_event_reasons.active", "clocks_throttle_reasons.active"):
        rc, out = run_capture(
            [
                "nvidia-smi",
                f"--query-gpu=clocks.sm,temperature.gpu,{field}",
                "--format=csv,noheader,nounits",
                "-i",
                gpu,
            ]
        )
        if rc == 0 and parse_nvidia_smi_samples(out.splitlines()) is not None:
            return field
    return None


def cool_gpu_before_case(gpu: str, target_c: int, max_seconds: float) -> None:
    """Wait until GPU temperature drops to target_c or max_seconds elapses."""
    if target_c <= 0 or max_seconds <= 0.0:
        return
    deadline = time.monotonic() + max_seconds
    while True:
        rc, out = run_capture(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits", "-i", gpu],
            timeout=5,
        )
        if rc != 0 or not out.strip():
            return
        try:
            temp = int(round(float(out.strip().splitlines()[0])))
        except ValueError:
            return
        if temp <= target_c or time.monotonic() >= deadline:
            return
        time.sleep(0.5)


class NvidiaSmiSampler:
    """Poll GPU clocks, temperature, and throttle reasons at 100 ms in the background."""

    def __init__(self, gpu: str, field: str | None) -> None:
        self._gpu = gpu
        self._field = field
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self._lines: list[str] = []

    def start(self) -> None:
        if not self._field:
            return
        cmd = [
            "nvidia-smi",
            f"--query-gpu=clocks.sm,temperature.gpu,{self._field}",
            "--format=csv,noheader,nounits",
            "-i",
            self._gpu,
            "-lms",
            "100",
        ]
        try:
            self._proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
            )
        except OSError:
            self._proc = None
            return
        self._thread = threading.Thread(target=self._drain, daemon=True)
        self._thread.start()

    def _drain(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            self._lines.append(line)

    def stop_lines(self) -> list[str]:
        if self._proc is None:
            return []
        proc = self._proc
        self._proc = None
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            try:
                proc.kill()
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
        lines = list(self._lines)
        self._lines.clear()
        return lines

    def stop(self) -> dict[str, Any] | None:
        return parse_nvidia_smi_samples(self.stop_lines())


def stage_flux_install(build_dir: Path, prefix: Path) -> Path:
    """Install the flux component from build_dir into prefix and return bin/flux."""
    if not (build_dir / "CMakeCache.txt").is_file():
        raise PreconditionError(f"build directory missing CMakeCache.txt: {build_dir}")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["cmake", "--install", str(build_dir), "--component", "flux", "--prefix", str(prefix)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if proc.returncode != 0:
        shutil.rmtree(prefix, ignore_errors=True)
        raise PreconditionError(f"cmake --install failed for {build_dir}:\n{proc.stdout}")
    flux_bin = prefix / "bin" / "flux"
    if not flux_bin.is_file():
        shutil.rmtree(prefix, ignore_errors=True)
        raise PreconditionError(f"installed flux binary not found at {flux_bin}")
    return flux_bin


def _build_tree_binary_realpath(build_dir: Path) -> str:
    for rel in (Path("flux") / "FLux" / "layout" / "bin" / "flux", Path("bin") / "flux"):
        candidate = build_dir / rel
        if candidate.is_file():
            return str(candidate.resolve())
    return str(build_dir)


def validate_binary_args(
    build_dir_arg: Path | None, bin_arg: Path | None, label: str
) -> tuple[Path | None, Path | None, str]:
    if build_dir_arg is not None:
        build_dir = build_dir_arg.expanduser().resolve()
        if not (build_dir / "CMakeCache.txt").is_file():
            raise PreconditionError(f"{label} build directory missing CMakeCache.txt: {build_dir}")
        return build_dir, None, read_cmake_build_type(build_dir)
    assert bin_arg is not None
    bin_path = bin_arg.expanduser().resolve()
    if not bin_path.is_file():
        raise PreconditionError(f"{label} binary not found: {bin_path}")
    return None, bin_path, "Unknown"


def resolve_and_stage_binary(
    build_dir: Path | None,
    bin_arg: Path | None,
    raw_bin_arg: Path | None,
    stage_dir: Path,
    build_type: str,
) -> tuple[Path, dict[str, Any]]:
    if build_dir is not None:
        flux_bin = stage_flux_install(build_dir, stage_dir)
        meta = {
            "path": str(build_dir),
            "realpath": _build_tree_binary_realpath(build_dir),
            "sha256": sha256_file(flux_bin),
            "build_type": build_type,
            "staged": True,
        }
        return flux_bin, meta
    assert bin_arg is not None
    meta = {
        "path": str(raw_bin_arg or bin_arg),
        "realpath": str(bin_arg),
        "sha256": sha256_file(bin_arg),
        "build_type": build_type,
        "staged": False,
    }
    return bin_arg, meta


def supports_trials(flux_bin: Path) -> bool:
    """Return True if flux_bin advertises --warmup and --trials in --help."""
    rc, out = run_capture([str(flux_bin), "--help"], timeout=15)
    return rc == 0 and "--warmup" in out and "--trials" in out


def resolve_anchor(store: Path, anchor_arg: str) -> tuple[Path, dict[str, Any]]:
    """Resolve an anchor name or 'current' to its bin/flux path and metadata."""
    anchors_dir = store / "anchors"
    anchor_name = anchor_arg
    if anchor_arg == "current":
        current_path = anchors_dir / "current.json"
        if not current_path.is_file():
            raise PreconditionError(
                f"no current anchor pinned in {store}. "
                f"Run 'bench.py pin --build-dir <dir> --name <tag>' first."
            )
        try:
            anchor_name = str(json.loads(current_path.read_text(encoding="utf-8"))["name"])
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
            raise PreconditionError(f"invalid {current_path}: {error}") from error

    anchor_dir = anchors_dir / anchor_name
    meta_path = anchor_dir / "anchor.json"
    flux_bin = anchor_dir / "bin" / "flux"
    if not meta_path.is_file() or not flux_bin.is_file():
        raise PreconditionError(f"anchor '{anchor_name}' is missing or incomplete under {anchor_dir}")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise PreconditionError(f"invalid {meta_path}: {error}") from error
    if not isinstance(meta, dict):
        raise PreconditionError(f"invalid {meta_path}: expected JSON object")
    return flux_bin, meta


def needed_reference_cases(
    cases: list[dict[str, Any]], correctness_by_id: dict[str, dict[str, Any]], suite: str
) -> list[dict[str, Any]]:
    needed: dict[str, dict[str, Any]] = {}
    for case in cases:
        ref_case = (
            case if suite == "correctness" else correctness_by_id.get(case.get("reference_case", ""))
        )
        if ref_case is None or "expected" in ref_case or "reference" not in ref_case:
            continue
        needed[ref_case["id"]] = ref_case
    return list(needed.values())


def find_missing_references(ref_cases: list[dict[str, Any]], ref_dir: Path) -> list[tuple[str, str]]:
    """Return (case_id, reason) for each reference missing or stale in ref_dir."""
    if not ref_cases:
        return []
    import reference as ref_mod

    missing: list[tuple[str, str]] = []
    for ref_case in ref_cases:
        try:
            ref_mod.read_reference(ref_case, ref_dir)
        except ValueError as error:
            missing.append((ref_case["id"], str(error)))
    return missing


def format_reference_command(case_ids: list[str], ref_dir: Path) -> str:
    flags = " ".join(f"--case {shlex.quote(cid)}" for cid in case_ids)
    return (
        f"uv run --frozen --project {shlex.quote(str(ROOT))} python "
        f"{shlex.quote(str(ROOT / 'reference.py'))} "
        f"--output-dir {shlex.quote(str(ref_dir))} --variant cuda_ad_rgb --stale {flags}"
    )


def ensure_references(
    ref_cases: list[dict[str, Any]], ref_dir: Path, auto_generate: bool
) -> None:
    """Validate Mitsuba references or regenerate stale ones inside the GPU lock."""
    missing = find_missing_references(ref_cases, ref_dir)
    if not missing:
        return
    missing_ids = [cid for cid, _ in missing]
    if not auto_generate:
        details = "\n".join(f"  - {reason}" for _, reason in missing)
        cmd = format_reference_command(missing_ids, ref_dir)
        raise PreconditionError(
            f"missing or stale Mitsuba references:\n{details}\n"
            f"Run:\n  {cmd}\n"
            f"Or re-run with --ensure-references."
        )
    ref_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(ROOT / "reference.py"),
        "--output-dir",
        str(ref_dir),
        "--variant",
        "cuda_ad_rgb",
        "--stale",
    ]
    for cid in missing_ids:
        cmd.extend(["--case", cid])
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise PreconditionError(f"reference.py failed with exit code {proc.returncode}")
    remaining = find_missing_references(ref_cases, ref_dir)
    if remaining:
        details = "\n".join(f"  - {reason}" for _, reason in remaining)
        raise PreconditionError(f"references remain invalid after regeneration:\n{details}")


def build_cache_env(optix_dir: Path, cuda_dir: Path) -> dict[str, str]:
    optix_dir.mkdir(parents=True, exist_ok=True)
    cuda_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["OPTIX_CACHE_PATH"] = str(optix_dir)
    env["OPTIX_CACHE_MAXSIZE"] = OPTIX_CACHE_MAXSIZE_BYTES
    env["CUDA_CACHE_PATH"] = str(cuda_dir)
    env["CUDA_CACHE_DISABLE"] = "0"
    return env


def build_flux_command(
    flux_bin: Path,
    case: dict[str, Any],
    *,
    backend: str,
    spp: int,
    output_exr: Path,
    log_level: str,
    warmup: int = 0,
    trials: int = 1,
) -> list[str]:
    cmd = [
        str(flux_bin),
        str(FIXTURES / case["scene"]),
        "--backend",
        backend,
        "--spp",
        str(spp),
        "--output",
        str(output_exr),
        "--log-level",
        log_level,
    ]
    if warmup > 0:
        cmd.extend(["--warmup", str(warmup)])
    if trials > 1:
        cmd.extend(["--trials", str(trials)])
    if "noise_threshold" in case:
        cmd.extend(["--noise-threshold", str(case["noise_threshold"])])
    if "min_samples" in case:
        cmd.extend(["--min-samples", str(case["min_samples"])])
    if "chunk_size" in case:
        cmd.extend(["--chunk-size", str(case["chunk_size"])])
    if "launch_waves" in case:
        cmd.extend(["--launch-waves", str(case["launch_waves"])])
    if case.get("ray_query"):
        cmd.append("--ray-query")
    if case.get("wavefront"):
        cmd.append("--wavefront")
    if "wavefront_capacity" in case:
        cmd.extend(["--wavefront-capacity", str(case["wavefront_capacity"])])
    return cmd


def run_flux_once(
    flux_bin: Path,
    case: dict[str, Any],
    *,
    backend: str,
    spp: int,
    output_exr: Path,
    log_level: str,
    env: dict[str, str] | None = None,
    warmup: int = 0,
    trials: int = 1,
) -> tuple[int, str, bool]:
    """Run flux once and return (returncode, combined_log_text, timed_out)."""
    output_exr.parent.mkdir(parents=True, exist_ok=True)
    output_exr.unlink(missing_ok=True)
    cmd = build_flux_command(
        flux_bin,
        case,
        backend=backend,
        spp=spp,
        output_exr=output_exr,
        log_level=log_level,
        warmup=warmup,
        trials=trials,
    )
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=FLUX_TIMEOUT_SECONDS,
            env=env,
        )
        return proc.returncode, proc.stdout, False
    except subprocess.TimeoutExpired as error:
        partial = error.stdout if isinstance(error.stdout, str) else ""
        return -1, partial + f"\nTIMEOUT after {FLUX_TIMEOUT_SECONDS}s\n", True
