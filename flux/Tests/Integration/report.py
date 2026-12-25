"""Write a static HTML dashboard of the runs in a FLux benchmark store."""

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import tempfile
import urllib.parse

SCHEMA_VERSION = 1
DASHBOARD_DIR = Path(__file__).resolve().parent / "dashboard"
_PLACEHOLDERS = ("/* __CSS__ */", "/* __JS__ */", "__DATA__")
_PLACEHOLDER_RE = re.compile("|".join(re.escape(marker) for marker in _PLACEHOLDERS))


def _reject_constant(name: str) -> None:
    raise ValueError(f"contains {name}")


def _read_run(path: Path) -> dict:
    run = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    if not isinstance(run, dict):
        raise ValueError("is not a JSON object")
    if run.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"has schema_version {run.get('schema_version')!r}, expected {SCHEMA_VERSION}")
    if run.get("run_id") != path.parent.name:
        raise ValueError(f"has run_id {run.get('run_id')!r}, which differs from its directory")
    if not isinstance(run.get("created_at"), str):
        raise ValueError("has no created_at string")
    cases = run.get("cases")
    if not isinstance(cases, list) or not all(
        isinstance(case, dict) and isinstance(case.get("id"), str) for case in cases
    ):
        raise ValueError("has no list of cases with string ids")
    return run


def load_runs(store: Path) -> tuple[list[dict], list[str]]:
    """Return the valid runs in `store`, newest first, and a warning for each skipped run.

    A run is a directory `<store>/runs/<run_id>/` holding a `run.json` of schema version 1.
    Hidden entries and plain files are not runs.
    """
    runs_dir = store / "runs"
    if not runs_dir.is_dir():
        return [], []
    runs = []
    warnings = []
    for directory in sorted(runs_dir.iterdir()):
        if directory.name.startswith(".") or not directory.is_dir():
            continue
        try:
            runs.append(_read_run(directory / "run.json"))
        except OSError as error:
            warnings.append(f"Skipped runs/{directory.name}: cannot read run.json ({error.strerror}).")
        except ValueError as error:
            warnings.append(f"Skipped runs/{directory.name}: run.json {error}.")
    runs.sort(key=lambda run: (run["created_at"], run["run_id"]), reverse=True)
    return runs, warnings


def build_rerun_command(
    run: dict, noisy_case_ids: list[str], store: Path | None = None
) -> list[str]:
    """Return a runnable argv list that reruns `noisy_case_ids` with the same anchor and binary."""
    if run.get("mode") != "abba" or not noisy_case_ids:
        return []
    binary = run.get("binary") or {}
    cand_path = binary.get("path")
    if not isinstance(cand_path, str) or not cand_path:
        return []
    cand_flag = "--candidate-build" if binary.get("staged") else "--candidate-bin"
    argv = [
        "flux/Tests/Integration/.venv/bin/python",
        "flux/Tests/Integration/bench.py",
        "abba",
        cand_flag,
        cand_path,
    ]
    anchor_name = (run.get("anchor") or {}).get("name")
    if isinstance(anchor_name, str) and anchor_name:
        argv.extend(["--anchor", anchor_name])
    extra_cases = run.get("extra_cases")
    if isinstance(extra_cases, str) and extra_cases:
        argv.extend(["--extra-cases", extra_cases])
    for case_id in noisy_case_ids:
        argv.extend(["--case", case_id])
    tag = run.get("tag")
    if isinstance(tag, str) and tag:
        rerun_tag = tag if tag.endswith("-rerun") else f"{tag}-rerun"
        argv.extend(["--tag", rerun_tag])
    if store is not None:
        argv.extend(["--store", str(store)])
    return argv


def _load_dashboard_assets() -> tuple[str, str, str]:
    template = (DASHBOARD_DIR / "index.html").read_text(encoding="utf-8")
    css = (DASHBOARD_DIR / "style.css").read_text(encoding="utf-8").rstrip("\n")
    js = (DASHBOARD_DIR / "app.js").read_text(encoding="utf-8").rstrip("\n")
    for marker in _PLACEHOLDERS:
        if template.count(marker) != 1:
            raise ValueError(f"dashboard/index.html must contain {marker!r} exactly once")
    return template, css, js


def _render_html(store: Path, output: Path, runs: list[dict], warnings: list[str]) -> str:
    template, css, js = _load_dashboard_assets()
    bases = {}
    rerun_cmds = {}
    for run in runs:
        relative = os.path.relpath(store / "runs" / run["run_id"], output.parent)
        bases[run["run_id"]] = urllib.parse.quote(Path(relative).as_posix())
        noisy_ids = [c["id"] for c in run.get("cases", []) if c.get("verdict") == "NOISY"]
        argv = build_rerun_command(run, noisy_ids, store)
        if argv:
            rerun_cmds[run["run_id"]] = shlex.join(argv)
    payload = {
        "store": str(store),
        "warnings": warnings,
        "runs": runs,
        "bases": bases,
        "rerun_cmds": rerun_cmds,
    }
    data = json.dumps(payload, allow_nan=False, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    data = data.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    replacements = {"/* __CSS__ */": css, "/* __JS__ */": js, "__DATA__": data}
    return _PLACEHOLDER_RE.sub(lambda match: replacements[match.group(0)], template)


def write_report(store: Path, output: Path | None = None) -> Path:
    """Write the dashboard of the runs in `store` to `output`, or `<store>/index.html`, and return its path.

    The page depends only on the run records, so writing it again from the same store gives the same bytes.
    It replaces `output` atomically.
    """
    store = store.expanduser().resolve()
    default_out = store / "index.html"
    output = output.expanduser().resolve() if output is not None else default_out
    runs, warnings = load_runs(store)
    html = _render_html(store, output, runs, warnings)

    staging = store / "tmp" if output == default_out else output.parent
    staging.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".report-", suffix=".html", dir=staging)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as file:
            file.write(html)
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(name, 0o666 & ~umask)
        os.replace(name, output)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True, help="benchmark store holding runs/")
    parser.add_argument("--output", type=Path, help="HTML file to write (default: <store>/index.html)")
    args = parser.parse_args()
    print(write_report(args.store, args.output))


if __name__ == "__main__":
    main()
