#!/usr/bin/env python3
"""Summarize live efficiency metrics collected during SWE rollouts."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path


SELECTED_METRICS = {
    "sglang_cache_hit_rate",
    "sglang_cached_tokens_total",
    "sglang_e2e_request_latency_seconds_p50",
    "sglang_e2e_request_latency_seconds_p75",
    "sglang_e2e_request_latency_seconds_p99",
    "sglang_time_to_first_token_seconds_p50",
    "sglang_time_to_first_token_seconds_p75",
    "sglang_time_to_first_token_seconds_p99",
    "sglang_inter_token_latency_seconds_p50",
    "sglang_inter_token_latency_seconds_p75",
    "sglang_inter_token_latency_seconds_p99",
    "sglang_queue_time_seconds_p50",
    "sglang_queue_time_seconds_p75",
    "sglang_queue_time_seconds_p99",
    "sglang_prompt_tokens_total",
    "sglang_generation_tokens_total",
    "sglang_realtime_tokens_total",
    "sglang_gen_throughput",
    "sglang_num_running_reqs",
    "sglang_num_queue_reqs",
    "sglang_num_retracted_reqs",
    "sglang_kv_used_tokens",
    "sglang_kv_available_tokens",
    "sglang_mamba_used_tokens",
    "sglang_mamba_available_tokens",
    "sglang_token_usage",
    "sglang_full_token_usage",
    "sglang_spec_accept_rate",
    "sglang_spec_accept_length",
}

METRIC_LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+eE0-9.]+)$")


def _parse_prom(path: Path) -> dict[str, list[float]]:
    values: dict[str, list[float]] = defaultdict(list)
    for raw in path.read_text(errors="ignore").splitlines():
        if not raw or raw.startswith("#"):
            continue
        m = METRIC_LINE_RE.match(raw)
        if not m:
            continue
        name = m.group(1).replace(":", "_")
        if name not in SELECTED_METRICS:
            continue
        try:
            value = float(m.group(3))
        except ValueError:
            continue
        if math.isfinite(value):
            values[name].append(value)
    return values


def _series_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "max": ordered[-1],
        "mean": sum(values) / len(values),
        "last": values[-1],
        "count": len(values),
    }


def _summarize_prom(raw_dir: Path) -> dict:
    snapshots = sorted(raw_dir.glob("*.prom"))
    by_metric: dict[str, list[float]] = defaultdict(list)
    last_by_metric: dict[str, list[float]] = {}
    for path in snapshots:
        parsed = _parse_prom(path)
        for name, vals in parsed.items():
            by_metric[name].extend(vals)
            last_by_metric[name] = vals
    summary = {name: _series_stats(vals) for name, vals in sorted(by_metric.items())}
    last_aggregate = {}
    for name, vals in sorted(last_by_metric.items()):
        if vals:
            last_aggregate[name] = {"sum": sum(vals), "max": max(vals), "mean": sum(vals) / len(vals), "count": len(vals)}
    return {
        "snapshot_count": len(snapshots),
        "metrics": summary,
        "last_snapshot_aggregate": last_aggregate,
    }


def _summarize_gpu(path: Path) -> dict:
    rows = []
    if not path.exists():
        return {"sample_count": 0}
    for line in path.read_text(errors="ignore").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("kind") != "nvidia_smi":
            continue
        for gpu in rec.get("gpus") or []:
            row = {"ts": rec.get("ts"), **gpu}
            rows.append(row)
    per_gpu: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        idx = str(row.get("index"))
        for key in ("gpu_util_pct", "mem_util_pct", "mem_used_mib", "power_w", "temperature_c"):
            val = row.get(key)
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                per_gpu[idx][key].append(float(val))
    return {
        "sample_count": len(rows),
        "per_gpu": {
            idx: {key: _series_stats(vals) for key, vals in metrics.items()}
            for idx, metrics in sorted(per_gpu.items(), key=lambda x: int(x[0]))
        },
    }


def _summarize_dcgm(path: Path) -> dict:
    rows = []
    if not path.exists():
        return {"sample_count": 0}
    for line in path.read_text(errors="ignore").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("kind") not in {"dcgm_prometheus", "dcgmi"} or rec.get("status") != 200:
            continue
        for gpu in rec.get("gpus") or []:
            if isinstance(gpu, dict):
                rows.append({"ts": rec.get("ts"), **gpu})
    per_gpu: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    keys = (
        "sm_active",
        "sm_occupancy",
        "dram_active",
        "fb_used_mib",
        "fb_free_mib",
        "fb_total_mib",
        "pcie_tx_bytes",
        "pcie_rx_bytes",
        "pcie_tx_bytes_per_sec",
        "pcie_rx_bytes_per_sec",
        "gpu_util_pct",
        "mem_copy_util_pct",
    )
    for row in rows:
        idx = str(row.get("index"))
        for key in keys:
            val = row.get(key)
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                per_gpu[idx][key].append(float(val))
    return {
        "sample_count": len(rows),
        "per_gpu": {
            idx: {key: _series_stats(vals) for key, vals in metrics.items()}
            for idx, metrics in sorted(per_gpu.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    root = Path(args.input_dir)
    summary = {
        "input_dir": str(root),
        "prometheus": _summarize_prom(root / "raw_prometheus"),
        "gpu": _summarize_gpu(root / "gpu_nvidia_smi.jsonl"),
        "dcgm": _summarize_dcgm(root / "dcgm_metrics.jsonl"),
    }
    Path(args.output).write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
