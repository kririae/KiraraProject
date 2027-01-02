#!/usr/bin/env python3
"""Compare selected metrics from two single-launch Nsight Compute reports."""

import argparse
import csv
import json
import math
import subprocess

METRICS = {
    "duration_ns": "gpu__time_duration.sum",
    "launch_threads": "launch__thread_count",
    "threads_per_block": "launch__block_size",
    "registers_per_thread": "launch__registers_per_thread",
    "avg_active_warps_per_sm": "sm__warps_active.avg.per_cycle_active",
    "occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "issue_active_pct": "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "warp_instructions": "smsp__inst_executed.sum",
    "active_lanes": "smsp__average_thread_inst_executed_per_inst_executed.ratio",
    "predicated_on_lanes": "smsp__average_thread_inst_executed_pred_on_per_inst_executed.ratio",
    "icache_hit_pct": "sm__icc_request_hit_rate.pct",
    "icache_misses": "sm__icc_requests_lookup_miss.sum",
    "local_load_bytes": "l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum",
    "local_store_bytes": "l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum",
    "dram_throughput_pct": "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
}


def read_report(path):
    command = ["ncu", "--config-file", "off", "--import", path, "--page", "raw", "--csv"]
    command += ["--print-units", "base", "--metrics", ",".join(METRICS.values())]
    result = subprocess.run(command, check=False, stdout=subprocess.PIPE, text=True, timeout=60)
    if result.returncode:
        raise ValueError(f"Cannot import {path}. {result.stdout.strip()}")
    rows = csv.DictReader(result.stdout.splitlines())
    next(rows, None)  # Units
    launch = next(rows, None)
    if not launch or next(rows, None) is not None:
        raise ValueError(f"{path} must contain exactly one launch")

    values = {}
    for name, metric in METRICS.items():
        raw = launch.get(metric)
        if not raw or raw.lower() in ("-", "n/a"):
            continue
        value = int(raw) if raw.isdigit() else float(raw)
        if math.isfinite(value):
            values[name] = value
    if not values:
        raise ValueError(f"No selected metrics found in {path}")
    return values


def compare(before, after):
    rows = {}
    for name in METRICS:
        a, b = before.get(name), after.get(name)
        if a is None and b is None:
            continue
        delta = b - a if a is not None and b is not None else None
        change = 100 * delta / a if a and delta is not None else None
        rows[name] = {"before": a, "after": b, "delta": delta, "change_pct": change}
    return rows


def cell(value):
    if value is None:
        return "-"
    return f"{value:,}" if isinstance(value, int) else f"{value:,.2f}"


def print_table(rows):
    print(f"{'Metric':<23} {'Before':>16} {'After':>16} {'Delta':>16} {'Change':>10}")
    for name, row in rows.items():
        before, after, delta = (cell(row[key]) for key in ("before", "after", "delta"))
        change = row["change_pct"]
        percent = "-" if change is None else f"{change:+.2f}%"
        print(f"{name:<23} {before:>16} {after:>16} {delta:>16} {percent:>10}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Delta is after minus before. Relative change is undefined for a zero baseline.",
    )
    parser.add_argument("before", help="Baseline .ncu-rep or .ncu-repz file")
    parser.add_argument("after", help="Comparison .ncu-rep or .ncu-repz file")
    parser.add_argument("--json", action="store_true", help="Use JSON with null for missing values")
    args = parser.parse_args()
    try:
        rows = compare(read_report(args.before), read_report(args.after))
    except (OSError, ValueError, csv.Error, subprocess.TimeoutExpired) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(rows, allow_nan=False))
    else:
        print_table(rows)


if __name__ == "__main__":
    main()
