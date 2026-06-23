#!/usr/bin/env python3
"""Render offline efficiency plots for SWE agent rollout runs.

The script intentionally uses only the Python standard library. It reads the
live metrics captured by ``collect_live_efficiency_metrics.py`` and rollout
timeline JSONL files, then writes SVG plots plus a compact JSON summary.
"""

from __future__ import annotations

import argparse
import datetime
import html
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


PROM_LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+eE0-9.]+)$")
LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')

TP_RANK_DEDUP_PREFIXES = (
    "sglang_queue_time_seconds",
    "sglang_num_running_reqs",
    "sglang_num_queue_reqs",
    "sglang_num_retracted_reqs",
    "sglang_token_usage",
    "sglang_full_token_usage",
    "sglang_kv_used_tokens",
    "sglang_mamba_used_tokens",
)

START_TO_KIND = {
    "sandbox_boot_start": "sandbox_boot",
    "sandbox_enter_start": "sandbox_enter",
    "sandbox_toolchain_install_start": "sandbox_toolchain_install",
    "workspace_init_start": "workspace_init",
    "claude_run_start": "claude_run",
    "sglang_generate_start": "sglang_generate",
    "git_diff_start": "git_diff",
    "eval_start": "eval",
    "eval_workspace_init_start": "eval_workspace_init",
    "finish_session_start": "finish_session",
    "finish_session_cleanup_start": "finish_session_cleanup",
    "ags_exec_start": "ags_exec",
}

END_TO_KIND = {
    "sandbox_boot_end": "sandbox_boot",
    "sandbox_enter_end": "sandbox_enter",
    "sandbox_toolchain_install_end": "sandbox_toolchain_install",
    "sandbox_toolchain_install_error": "sandbox_toolchain_install",
    "workspace_init_end": "workspace_init",
    "claude_run_end": "claude_run",
    "sglang_generate_end": "sglang_generate",
    "sglang_generate_error": "sglang_generate",
    "git_diff_end": "git_diff",
    "eval_end": "eval",
    "eval_workspace_init_end": "eval_workspace_init",
    "eval_workspace_init_error": "eval_workspace_init",
    "finish_session_end": "finish_session",
    "finish_session_cleanup_end": "finish_session_cleanup",
    "ags_exec_end": "ags_exec",
    "ags_exec_error": "ags_exec",
}

AGS_EXEC_POLL_PREFIXES = (
    "test -f /testbed/.cagent_done && cat /testbed/.cagent_done",
)

COLORS = [
    "#2563eb",
    "#dc2626",
    "#16a34a",
    "#9333ea",
    "#ea580c",
    "#0891b2",
    "#4f46e5",
    "#be123c",
    "#65a30d",
    "#0f766e",
]


@dataclass
class PromPoint:
    iteration: int
    ts: float
    metrics: dict[str, float]
    buckets: dict[str, dict[float, float]]


@dataclass
class TimelineSummary:
    session_walls: list[float]
    stage_durations: dict[str, list[float]]
    stage_active_series: dict[str, list[tuple[float, float]]]
    completion_series: list[tuple[float, float]]
    max_concurrency: dict[str, int]
    tail_start: float
    time_min: float
    time_max: float
    wall_breakdown: dict[str, dict[str, float]]
    tail_windows: dict[str, dict[str, float]]


@dataclass
class ClaudeIdleBreakdown:
    values: dict[str, float]
    counts: dict[str, int]
    background_task_durations: dict[str, list[float]]


CATEGORY_KINDS = {
    "engine_time": {"sglang_generate"},
    "tool_time": {"ags_exec"},
    "eval_time": {"eval", "eval_workspace_init"},
    "setup_time": {"sandbox_boot", "sandbox_enter", "sandbox_toolchain_install", "workspace_init"},
    "finalize_time": {"git_diff", "finish_session", "finish_session_cleanup"},
}


def _is_ags_exec_poll(event: dict) -> bool:
    preview = str(event.get("cmd_preview") or "").strip()
    return any(preview.startswith(prefix) for prefix in AGS_EXEC_POLL_PREFIXES)


def _start_kind(event_name: str, event: dict) -> str:
    kind = START_TO_KIND[event_name]
    if kind == "ags_exec" and _is_ags_exec_poll(event):
        return "ags_exec_poll"
    return kind


def _end_kind(event_name: str, event: dict, active: dict[str, list[dict]]) -> str:
    kind = END_TO_KIND[event_name]
    if kind == "ags_exec" and (_is_ags_exec_poll(event) or active.get("ags_exec_poll")):
        return "ags_exec_poll"
    return kind


def parse_labels(raw: str | None) -> dict[str, str]:
    if not raw:
        return {}
    return {m.group(1): m.group(2).replace(r"\"", '"') for m in LABEL_RE.finditer(raw)}


def parse_prom(path: Path) -> tuple[dict[str, float], dict[str, dict[float, float]]]:
    metrics: dict[str, float] = defaultdict(float)
    buckets: dict[str, dict[float, float]] = defaultdict(lambda: defaultdict(float))
    for raw in path.read_text(errors="ignore").splitlines():
        if not raw or raw.startswith("#"):
            continue
        match = PROM_LINE_RE.match(raw)
        if not match:
            continue
        name = match.group(1)
        labels = parse_labels(match.group(2))
        try:
            value = float(match.group(3))
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        normalized = name.replace(":", "_")
        if labels.get("tp_rank") not in (None, "0") and normalized.startswith(TP_RANK_DEDUP_PREFIXES):
            continue
        if normalized.endswith("_bucket") and "le" in labels:
            base = normalized[: -len("_bucket")]
            le_raw = labels["le"]
            le = math.inf if le_raw == "+Inf" else float(le_raw)
            buckets[base][le] += value
            continue
        if normalized.endswith("_sum") or normalized.endswith("_count"):
            metrics[normalized] += value
            continue
        metrics[normalized] += value
    return dict(metrics), {name: dict(vals) for name, vals in buckets.items()}


def load_prometheus_series(live_dir: Path) -> list[PromPoint]:
    index_path = live_dir / "http_metrics_index.jsonl"
    if not index_path.exists():
        return []
    grouped: dict[int, list[tuple[float, Path]]] = defaultdict(list)
    for line in index_path.read_text(errors="ignore").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        raw_path = rec.get("raw_path")
        url = str(rec.get("url") or "")
        if rec.get("status") != 200 or not raw_path or not url.endswith("/metrics"):
            continue
        if ":150" not in url:
            continue
        path = Path(raw_path)
        if not path.exists():
            continue
        try:
            iteration = int(path.name.split("_", 1)[0])
        except ValueError:
            continue
        grouped[iteration].append((float(rec.get("ts") or 0.0), path))

    points: list[PromPoint] = []
    for iteration, files in sorted(grouped.items()):
        metrics: dict[str, float] = defaultdict(float)
        buckets: dict[str, dict[float, float]] = defaultdict(lambda: defaultdict(float))
        timestamps = []
        for ts, path in files:
            timestamps.append(ts)
            parsed_metrics, parsed_buckets = parse_prom(path)
            for name, value in parsed_metrics.items():
                metrics[name] += value
            for name, vals in parsed_buckets.items():
                for le, value in vals.items():
                    buckets[name][le] += value
        if timestamps:
            points.append(
                PromPoint(
                    iteration=iteration,
                    ts=sum(timestamps) / len(timestamps),
                    metrics=dict(metrics),
                    buckets={name: dict(vals) for name, vals in buckets.items()},
                )
            )
    return points


def histogram_quantile(q: float, buckets: dict[float, float]) -> float | None:
    if not buckets:
        return None
    ordered = sorted((le, count) for le, count in buckets.items() if math.isfinite(le))
    inf_count = buckets.get(math.inf)
    total = inf_count if inf_count is not None else (ordered[-1][1] if ordered else 0.0)
    if total <= 0:
        return None
    rank = q * total
    prev_le = 0.0
    prev_count = 0.0
    for le, count in ordered:
        if count >= rank:
            if count <= prev_count:
                return le
            frac = (rank - prev_count) / (count - prev_count)
            return prev_le + (le - prev_le) * max(0.0, min(1.0, frac))
        prev_le = le
        prev_count = count
    return ordered[-1][0] if ordered else None


def rate_series(points: list[PromPoint], metric: str, *, divisor: float = 1.0) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    prev: tuple[float, float] | None = None
    t0 = points[0].ts if points else 0.0
    for point in points:
        value = point.metrics.get(metric)
        if value is None:
            continue
        if prev is not None:
            dt = point.ts - prev[0]
            delta = value - prev[1]
            if dt > 0 and delta >= 0:
                out.append((point.ts - t0, delta / dt / divisor))
        prev = (point.ts, value)
    return out


def gauge_series(points: list[PromPoint], metric: str, *, scale: float = 1.0) -> list[tuple[float, float]]:
    if not points:
        return []
    t0 = points[0].ts
    return [(p.ts - t0, p.metrics[metric] * scale) for p in points if metric in p.metrics]


def quantile_series(points: list[PromPoint], histogram: str, q: float, *, scale: float = 1.0) -> list[tuple[float, float]]:
    if not points:
        return []
    t0 = points[0].ts
    out = []
    for point in points:
        value = histogram_quantile(q, point.buckets.get(histogram, {}))
        if value is not None:
            out.append((point.ts - t0, value * scale))
    return out


def ratio_series(points: list[PromPoint], numerator: str, denominator: str, *, scale: float = 1.0) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    prev: tuple[float, float, float] | None = None
    t0 = points[0].ts if points else 0.0
    for point in points:
        n = point.metrics.get(numerator)
        d = point.metrics.get(denominator)
        if n is None or d is None:
            continue
        if prev is not None:
            dt_d = d - prev[2]
            dt_n = n - prev[1]
            if dt_d > 0 and dt_n >= 0:
                out.append((point.ts - t0, dt_n / dt_d * scale))
        prev = (point.ts, n, d)
    return out


def load_gpu_series(path: Path) -> dict[str, list[tuple[float, float]]]:
    if not path.exists():
        return {}
    rows: list[dict] = []
    for line in path.read_text(errors="ignore").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("kind") != "nvidia_smi":
            continue
        ts = float(rec.get("ts") or 0.0)
        gpus = [g for g in (rec.get("gpus") or []) if isinstance(g, dict)]
        if not gpus:
            continue
        rows.append({"ts": ts, "gpus": gpus})
    if not rows:
        return {}
    t0 = rows[0]["ts"]
    series: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        active = [g for g in row["gpus"] if float(g.get("mem_used_mib") or 0.0) > 0]
        if not active:
            continue
        t = row["ts"] - t0
        for key, out_key in [
            ("gpu_util_pct", "gpu_util_avg_pct"),
            ("mem_util_pct", "mem_util_avg_pct"),
            ("mem_used_mib", "mem_used_avg_gib"),
            ("power_w", "power_avg_w"),
        ]:
            vals = [float(g[key]) for g in active if isinstance(g.get(key), (int, float))]
            if not vals:
                continue
            value = sum(vals) / len(vals)
            if key == "mem_used_mib":
                value /= 1024.0
            series[out_key].append((t, value))
        util_vals = [float(g["gpu_util_pct"]) for g in active if isinstance(g.get("gpu_util_pct"), (int, float))]
        if util_vals:
            series["gpu_util_max_pct"].append((t, max(util_vals)))
    return dict(series)


DCGM_SERIES_KEYS = {
    "sm_active": "dcgm_sm_active_pct",
    "sm_occupancy": "dcgm_sm_occupancy_pct",
    "dram_active": "dcgm_dram_active_pct",
    "fb_used_mib": "dcgm_fb_used_gib",
    "fb_total_mib": "dcgm_fb_total_gib",
    "fb_free_mib": "dcgm_fb_free_gib",
    "pcie_tx_bytes": "dcgm_pcie_tx_gib",
    "pcie_rx_bytes": "dcgm_pcie_rx_gib",
    "pcie_tx_bytes_per_sec": "dcgm_pcie_tx_gib",
    "pcie_rx_bytes_per_sec": "dcgm_pcie_rx_gib",
    "gpu_util_pct": "dcgm_gpu_util_pct",
    "mem_copy_util_pct": "dcgm_mem_copy_util_pct",
}


def load_dcgm_series(path: Path) -> dict[str, list[tuple[float, float]]]:
    if not path.exists():
        return {}
    rows: list[dict] = []
    for line in path.read_text(errors="ignore").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("kind") not in {"dcgm_prometheus", "dcgmi"} or rec.get("status") != 200:
            continue
        gpus = [g for g in (rec.get("gpus") or []) if isinstance(g, dict)]
        if gpus:
            rows.append({"ts": float(rec.get("ts") or 0.0), "gpus": gpus})
    if not rows:
        return {}
    t0 = rows[0]["ts"]
    series: dict[str, list[tuple[float, float]]] = defaultdict(list)
    previous_counters: dict[str, tuple[float, float]] = {}
    for row in rows:
        t = row["ts"] - t0
        for key, out_key in DCGM_SERIES_KEYS.items():
            vals = [float(g[key]) for g in row["gpus"] if isinstance(g.get(key), (int, float))]
            if not vals:
                continue
            value = sum(vals) / len(vals)
            if key in {"sm_active", "sm_occupancy", "dram_active"}:
                value *= 100.0
            elif key in {"fb_used_mib", "fb_total_mib", "fb_free_mib"}:
                value /= 1024.0
            elif key in {"pcie_tx_bytes", "pcie_rx_bytes"}:
                prev = previous_counters.get(key)
                previous_counters[key] = (row["ts"], value)
                if prev is None:
                    continue
                dt = row["ts"] - prev[0]
                delta = value - prev[1]
                if dt <= 0 or delta < 0:
                    continue
                value = delta / dt / (1024.0**3)
            elif key in {"pcie_tx_bytes_per_sec", "pcie_rx_bytes_per_sec"}:
                value /= 1024.0**3
            series[out_key].append((t, value))
    return dict(series)


def read_jsonl(path: Path) -> list[dict]:
    events = []
    for line in path.read_text(errors="ignore").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict):
            events.append(rec)
    return events


def _merge_intervals(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    merged: list[list[float]] = []
    for start, end in sorted((s, e) for s, e in intervals if e > s):
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return sum(end - start for start, end in merged)


def _timeline_category(kind: str) -> str | None:
    for category, kinds in CATEGORY_KINDS.items():
        if kind in kinds:
            return category
    return None


def _stats_with_sum(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "sum": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    result = stats(values)
    result["sum"] = sum(values)
    return result


def _tail_windows(session_rows: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    windows = {
        "0-80%": (0.0, 0.80),
        "80-95%": (0.80, 0.95),
        "95-100%": (0.95, 1.0),
    }
    out = {name: {"session_count": 0, "wall_sum": 0.0, "engine_sum": 0.0, "tool_sum": 0.0, "idle_gap_sum": 0.0} for name in windows}
    rows = sorted(session_rows, key=lambda row: float(row["finish"]))
    total = len(rows)
    if not total:
        return out
    for idx, row in enumerate(rows, start=1):
        finish_ratio = idx / total
        for name, (lo, hi) in windows.items():
            if finish_ratio > lo and finish_ratio <= hi:
                breakdown = row["breakdown"]
                assert isinstance(breakdown, dict)
                out[name]["session_count"] += 1
                out[name]["wall_sum"] += float(row["wall"])
                out[name]["engine_sum"] += float(breakdown.get("engine_time", 0.0))
                out[name]["tool_sum"] += float(breakdown.get("tool_time", 0.0))
                out[name]["idle_gap_sum"] += float(breakdown.get("idle_gap", 0.0))
                break
    return out


def _concurrency_series(
    changes: list[tuple[float, str, int]], *, time_min: float, selected: set[str]
) -> dict[str, list[tuple[float, float]]]:
    current: Counter[str] = Counter()
    series: dict[str, list[tuple[float, float]]] = {name: [] for name in selected}
    for t, kind, delta in sorted(changes, key=lambda item: (item[0], -item[2])):
        current[kind] += delta
        if current[kind] <= 0:
            current.pop(kind, None)
        if kind in selected:
            series[kind].append((max(0.0, t - time_min), float(current.get(kind, 0))))
    return {name: vals for name, vals in series.items() if vals}


def _completion_series(session_rows: list[dict[str, object]], *, time_min: float) -> list[tuple[float, float]]:
    total = len(session_rows)
    if not total:
        return []
    out: list[tuple[float, float]] = []
    for idx, row in enumerate(sorted(session_rows, key=lambda item: float(item["finish"])), start=1):
        out.append((max(0.0, float(row["finish"]) - time_min), idx / total * 100.0))
    return out


def load_timeline_summary(timeline_dir: Path) -> TimelineSummary:
    session_walls: list[float] = []
    stage_durations: dict[str, list[float]] = defaultdict(list)
    concurrency_changes: list[tuple[float, str, int]] = []
    session_rows: list[dict[str, object]] = []
    time_min = math.inf
    time_max = 0.0

    for path in sorted(timeline_dir.glob("*.jsonl")):
        events = read_jsonl(path)
        if not events:
            continue
        start_events = [e for e in events if e.get("event") == "rollout_start"]
        end_events = [e for e in events if e.get("event") == "rollout_end"]
        start = float((start_events[0] if start_events else events[0]).get("monotonic") or 0.0)
        end = float((end_events[-1] if end_events else events[-1]).get("monotonic") or start)
        session_breakdown = {category: 0.0 for category in CATEGORY_KINDS}
        observed_intervals: list[tuple[float, float]] = []
        if end >= start:
            session_walls.append(end - start)
            time_min = min(time_min, start)
            time_max = max(time_max, end)

        active: dict[str, list[dict]] = defaultdict(list)
        for event in events:
            name = str(event.get("event") or "")
            if name in START_TO_KIND:
                kind = _start_kind(name, event)
                if kind != "ags_exec_poll":
                    active[kind].append(event)
            if name in END_TO_KIND:
                kind = _end_kind(name, event, active)
                if kind == "ags_exec_poll":
                    continue
                start_event = active[kind].pop() if active[kind] else event
                s = float(start_event.get("monotonic") or 0.0)
                e = float(event.get("monotonic") or s)
                duration = max(e - s, 0.0)
                if duration > 0:
                    stage_durations[kind].append(duration)
                    category = _timeline_category(kind)
                    if category:
                        session_breakdown[category] += duration
                        observed_intervals.append((s, e))
                    concurrency_changes.append((s, kind, 1))
                    concurrency_changes.append((e, kind, -1))
        if end >= start:
            wall = end - start
            observed = _merge_intervals(observed_intervals)
            session_breakdown["idle_gap"] = max(wall - observed, 0.0)
            session_rows.append({"finish": end, "wall": wall, "breakdown": session_breakdown})

    current: Counter[str] = Counter()
    max_concurrency: dict[str, int] = defaultdict(int)
    for t, kind, delta in sorted(concurrency_changes, key=lambda item: (item[0], -item[2])):
        current[kind] += delta
        if current[kind] <= 0:
            current.pop(kind, None)
        for name, value in current.items():
            max_concurrency[name] = max(max_concurrency[name], int(value))

    tail_start = time_max
    if session_walls and math.isfinite(time_min):
        # Finish-time based tail: start of the final 10% completions.
        finish_times = []
        for path in sorted(timeline_dir.glob("*.jsonl")):
            events = read_jsonl(path)
            if not events:
                continue
            end_events = [e for e in events if e.get("event") == "rollout_end"]
            end = float((end_events[-1] if end_events else events[-1]).get("monotonic") or 0.0)
            if end:
                finish_times.append(end)
        finish_times.sort()
        if finish_times:
            tail_start = finish_times[int(len(finish_times) * 0.9)]

    timeline_time_min = time_min if math.isfinite(time_min) else 0.0

    return TimelineSummary(
        session_walls=session_walls,
        stage_durations=dict(stage_durations),
        stage_active_series=_concurrency_series(
            concurrency_changes,
            time_min=timeline_time_min,
            selected={"sglang_generate"},
        ),
        completion_series=_completion_series(session_rows, time_min=timeline_time_min),
        max_concurrency=dict(max_concurrency),
        tail_start=tail_start,
        time_min=timeline_time_min,
        time_max=time_max,
        wall_breakdown={
            category: _stats_with_sum([float(row["breakdown"].get(category, 0.0)) for row in session_rows])
            for category in [*CATEGORY_KINDS.keys(), "idle_gap"]
        },
        tail_windows=_tail_windows(session_rows),
    )


def percentile(values: list[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = (len(ordered) - 1) * ratio
    lo = int(index)
    hi = min(lo + 1, len(ordered) - 1)
    frac = index - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


def stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    return {
        "count": len(values),
        "sum": sum(values),
        "p50": statistics.median(values),
        "p90": percentile(values, 0.90),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "max": max(values),
    }


def svg_header(width: int, height: int) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "text{font-family:Arial,Helvetica,sans-serif;fill:#172033} .muted{fill:#617083} .grid{stroke:#e3e8ef;stroke-width:1} .axis{stroke:#738095;stroke-width:1.2} .line{fill:none;stroke-width:2.2} .bar{opacity:.88}",
        "</style>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]


def write_svg(path: Path, body: list[str], width: int = 1100, height: int = 620) -> None:
    path.write_text("\n".join(svg_header(width, height) + body + ["</svg>\n"]), encoding="utf-8")


def nice_ticks(vmin: float, vmax: float, count: int = 5) -> list[float]:
    if not math.isfinite(vmin) or not math.isfinite(vmax) or vmin == vmax:
        return [vmin]
    span = vmax - vmin
    raw_step = span / max(count - 1, 1)
    power = 10 ** math.floor(math.log10(raw_step))
    step = min((1, 2, 5, 10), key=lambda x: abs(x * power - raw_step)) * power
    start = math.floor(vmin / step) * step
    ticks = []
    val = start
    while val <= vmax + step * 0.5:
        if val >= vmin - step * 0.5:
            ticks.append(val)
        val += step
    return ticks[: count + 2]


def fmt_tick(value: float) -> str:
    if abs(value) >= 1000:
        return f"{value/1000:.1f}k"
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    if abs(value) >= 1:
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{value:.3f}".rstrip("0").rstrip(".")


def line_plot(
    path: Path,
    title: str,
    series: dict[str, list[tuple[float, float]]],
    *,
    y_label: str,
    width: int = 1100,
    height: int = 620,
    tail_start: float | None = None,
) -> None:
    body: list[str] = []
    margin_left, margin_right, margin_top, margin_bottom = 82, 34, 64, 72
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    all_points = [pt for pts in series.values() for pt in pts]
    if not all_points:
        write_svg(path, [f'<text x="40" y="60" font-size="22">{html.escape(title)}</text>', '<text x="40" y="100" class="muted">No data</text>'], width, height)
        return
    xmin = min(x for x, _ in all_points)
    xmax = max(x for x, _ in all_points)
    ymin = min(0.0, min(y for _, y in all_points))
    ymax = max(y for _, y in all_points)
    if ymax <= ymin:
        ymax = ymin + 1.0
    xpad = max((xmax - xmin) * 0.02, 1.0)
    ypad = max((ymax - ymin) * 0.08, 1e-9)
    xmin -= xpad
    xmax += xpad
    ymax += ypad

    def sx(x: float) -> float:
        return margin_left + (x - xmin) / (xmax - xmin) * plot_w

    def sy(y: float) -> float:
        return margin_top + (ymax - y) / (ymax - ymin) * plot_h

    body.append(f'<text x="{margin_left}" y="34" font-size="22" font-weight="700">{html.escape(title)}</text>')
    body.append(f'<text x="{margin_left}" y="54" font-size="12" class="muted">{html.escape(y_label)}</text>')
    for tick in nice_ticks(ymin, ymax, 6):
        y = sy(tick)
        body.append(f'<line class="grid" x1="{margin_left}" y1="{y:.2f}" x2="{width-margin_right}" y2="{y:.2f}"/>')
        body.append(f'<text x="{margin_left-10}" y="{y+4:.2f}" text-anchor="end" font-size="11" class="muted">{fmt_tick(tick)}</text>')
    for tick in nice_ticks(xmin, xmax, 6):
        x = sx(tick)
        body.append(f'<line class="grid" x1="{x:.2f}" y1="{margin_top}" x2="{x:.2f}" y2="{height-margin_bottom}"/>')
        body.append(f'<text x="{x:.2f}" y="{height-margin_bottom+22}" text-anchor="middle" font-size="11" class="muted">{fmt_tick(tick/60)}m</text>')
    if tail_start is not None and xmin <= tail_start <= xmax:
        x = sx(tail_start)
        body.append(f'<rect x="{x:.2f}" y="{margin_top}" width="{width-margin_right-x:.2f}" height="{plot_h}" fill="#fef3c7" opacity=".35"/>')
        body.append(f'<text x="{x+6:.2f}" y="{margin_top+18}" font-size="11" fill="#92400e">last 10% finish tail</text>')
    body.append(f'<line class="axis" x1="{margin_left}" y1="{height-margin_bottom}" x2="{width-margin_right}" y2="{height-margin_bottom}"/>')
    body.append(f'<line class="axis" x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{height-margin_bottom}"/>')

    legend_x = margin_left
    legend_y = height - 28
    for idx, (name, pts) in enumerate(series.items()):
        pts = sorted(pts)
        color = COLORS[idx % len(COLORS)]
        if len(pts) == 1:
            x, y = pts[0]
            body.append(f'<circle cx="{sx(x):.2f}" cy="{sy(y):.2f}" r="3" fill="{color}"/>')
        elif pts:
            d = " ".join(f"{sx(x):.2f},{sy(y):.2f}" for x, y in pts)
            body.append(f'<polyline class="line" stroke="{color}" points="{d}"/>')
        lx = legend_x + idx * 165
        body.append(f'<line x1="{lx}" y1="{legend_y}" x2="{lx+22}" y2="{legend_y}" stroke="{color}" stroke-width="3"/>')
        body.append(f'<text x="{lx+28}" y="{legend_y+4}" font-size="12">{html.escape(name)}</text>')
    write_svg(path, body, width, height)


def bar_plot(path: Path, title: str, values: dict[str, float], *, y_label: str, width: int = 1100, height: int = 620) -> None:
    body: list[str] = []
    margin_left, margin_right, margin_top, margin_bottom = 92, 34, 64, 120
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    items = [(k, v) for k, v in values.items() if math.isfinite(v)]
    if not items:
        write_svg(path, [f'<text x="40" y="60" font-size="22">{html.escape(title)}</text>', '<text x="40" y="100" class="muted">No data</text>'], width, height)
        return
    ymax = max(v for _, v in items) * 1.12 or 1.0

    def sy(y: float) -> float:
        return margin_top + (ymax - y) / ymax * plot_h

    body.append(f'<text x="{margin_left}" y="34" font-size="22" font-weight="700">{html.escape(title)}</text>')
    body.append(f'<text x="{margin_left}" y="54" font-size="12" class="muted">{html.escape(y_label)}</text>')
    for tick in nice_ticks(0, ymax, 6):
        y = sy(tick)
        body.append(f'<line class="grid" x1="{margin_left}" y1="{y:.2f}" x2="{width-margin_right}" y2="{y:.2f}"/>')
        body.append(f'<text x="{margin_left-10}" y="{y+4:.2f}" text-anchor="end" font-size="11" class="muted">{fmt_tick(tick)}</text>')
    body.append(f'<line class="axis" x1="{margin_left}" y1="{height-margin_bottom}" x2="{width-margin_right}" y2="{height-margin_bottom}"/>')
    body.append(f'<line class="axis" x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{height-margin_bottom}"/>')
    gap = 12
    bar_w = max(12, (plot_w - gap * (len(items) - 1)) / len(items))
    for idx, (name, value) in enumerate(items):
        x = margin_left + idx * (bar_w + gap)
        y = sy(value)
        color = COLORS[idx % len(COLORS)]
        body.append(f'<rect class="bar" x="{x:.2f}" y="{y:.2f}" width="{bar_w:.2f}" height="{height-margin_bottom-y:.2f}" fill="{color}"/>')
        body.append(f'<text x="{x+bar_w/2:.2f}" y="{y-6:.2f}" text-anchor="middle" font-size="11">{fmt_tick(value)}</text>')
        label = html.escape(name)
        body.append(f'<text transform="translate({x+bar_w/2:.2f},{height-margin_bottom+18}) rotate(35)" text-anchor="start" font-size="11">{label}</text>')
    write_svg(path, body, width, height)


def histogram_plot(path: Path, title: str, values: list[float], *, x_label: str, width: int = 1100, height: int = 620) -> None:
    if not values:
        write_svg(path, [f'<text x="40" y="60" font-size="22">{html.escape(title)}</text>', '<text x="40" y="100" class="muted">No data</text>'], width, height)
        return
    bins = 30
    vmin, vmax = min(values), max(values)
    if vmax <= vmin:
        vmax = vmin + 1.0
    counts = [0] * bins
    for value in values:
        idx = min(bins - 1, int((value - vmin) / (vmax - vmin) * bins))
        counts[idx] += 1
    items = {f"{vmin + i * (vmax - vmin) / bins:.0f}": count for i, count in enumerate(counts)}
    bar_plot(path, title, items, y_label=f"count, x={x_label}", width=width, height=height)


def write_index(out_dir: Path, generated: list[str], summary: dict) -> None:
    links = []
    for name in generated:
        svg_path = out_dir / name
        svg_text = svg_path.read_text(encoding="utf-8") if svg_path.exists() else ""
        links.append(
            '<li>'
            f'<h3>{html.escape(name)}</h3>'
            f'<div class="plot">{svg_text}</div>'
            "</li>"
        )
    plots = "\n".join(links)
    text = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Efficiency Plots</title>
  <style>
    body{{font-family:Arial,Helvetica,sans-serif;margin:32px;color:#172033}}
    li{{margin:0 0 34px}}
    code,pre{{background:#f5f7fb;padding:2px 4px}}
    .plot{{max-width:1120px;border:1px solid #d7dde8;overflow-x:auto;background:#fff}}
    .plot svg{{display:block;max-width:100%;height:auto}}
  </style>
</head>
<body>
  <h1>Efficiency Plots</h1>
  <p>Run root: <code>{html.escape(str(summary.get("run_root", "")))}</code></p>
  <p>Generated from offline metrics only. No rollout experiment is started by this script. SVG content is inlined, so this HTML has no external asset dependency.</p>
  <h2>Summary</h2>
  <pre>{html.escape(json.dumps(summary.get("headline", {}), indent=2, sort_keys=True))}</pre>
  <h2>Plots</h2>
  <ol>{plots}</ol>
</body>
</html>
"""
    (out_dir / "index.html").write_text(text, encoding="utf-8")


def _first_series(source: dict[str, list[tuple[float, float]]], *names: str) -> list[tuple[float, float]]:
    for name in names:
        values = source.get(name)
        if values:
            return values
    return []


def rollout_gpu_efficiency_series(
    points: list[PromPoint],
    timeline: TimelineSummary | None,
    gpu: dict[str, list[tuple[float, float]]],
    dcgm: dict[str, list[tuple[float, float]]],
) -> dict[str, list[tuple[float, float]]]:
    series = {
        "SM active %": _first_series(dcgm, "dcgm_sm_active_pct", "SM active %"),
        "GPU util avg %": _first_series(gpu, "gpu_util_avg_pct", "gpu util avg %"),
        "running reqs": gauge_series(points, "sglang_num_running_reqs"),
        "queued reqs": gauge_series(points, "sglang_num_queue_reqs"),
    }
    if timeline:
        series["sglang active spans"] = timeline.stage_active_series.get("sglang_generate", [])
        series["completed sessions %"] = timeline.completion_series
    return {name: values for name, values in series.items() if values}


def _parse_iso_ts(value: object) -> float | None:
    if not value:
        return None
    try:
        return datetime.datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _event_ts(event: dict) -> float | None:
    value = event.get("ts")
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _timeline_edges(path: Path) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    generate_ends: list[tuple[float, float]] = []
    adapter_starts: list[tuple[float, float]] = []
    for event in sorted(read_jsonl(path), key=lambda item: float(item.get("monotonic") or 0.0)):
        monotonic = float(event.get("monotonic") or 0.0)
        ts = _event_ts(event)
        if ts is None:
            continue
        if event.get("event") == "sglang_generate_end":
            generate_ends.append((monotonic, ts))
        elif event.get("event") == "adapter_request_start":
            adapter_starts.append((monotonic, ts))
    return generate_ends, adapter_starts


def _load_claude_diagnostic(path: Path) -> tuple[list[tuple[float, tuple[str, str]]], list[float], dict[str, list[float]]]:
    if not path.exists():
        return [], [], {}
    try:
        payload = json.loads(path.read_text(errors="ignore"))
    except json.JSONDecodeError:
        return [], [], {}
    tool_by_id: dict[str, tuple[str, str]] = {}
    task_started: dict[str, tuple[float, str]] = {}
    task_descriptions: dict[str, str] = {}
    task_updates: list[float] = []
    task_durations: dict[str, list[float]] = defaultdict(list)
    tool_results: list[tuple[float, tuple[str, str]]] = []
    for line in str(payload.get("claude_trajectory_jsonl") or "").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "assistant":
            message = event.get("message") or {}
            for block in message.get("content") or []:
                if not isinstance(block, dict) or block.get("type") != "tool_use":
                    continue
                tool_input = block.get("input") if isinstance(block.get("input"), dict) else {}
                detail = str(tool_input.get("description") or tool_input.get("command") or "")[:200]
                tool_by_id[str(block.get("id") or "")] = (str(block.get("name") or "?"), detail)
        elif event.get("type") == "user":
            ts = _parse_iso_ts(event.get("timestamp"))
            if ts is None:
                continue
            tool_use_result = event.get("tool_use_result") if isinstance(event.get("tool_use_result"), dict) else {}
            background_id = tool_use_result.get("backgroundTaskId")
            if background_id:
                task_started[str(background_id)] = (ts, task_descriptions.get(str(background_id), "background task"))
            message = event.get("message") or {}
            for block in message.get("content") or []:
                if not isinstance(block, dict) or block.get("type") != "tool_result":
                    continue
                tool_id = str(block.get("tool_use_id") or "")
                tool_results.append((ts, tool_by_id.get(tool_id, ("?", ""))))
        elif event.get("type") == "system":
            subtype = event.get("subtype")
            task_id = str(event.get("task_id") or "")
            if subtype == "task_started" and task_id:
                task_descriptions[task_id] = str(event.get("description") or "background task")
            elif subtype in {"task_updated", "task_notification"} and task_id:
                patch = event.get("patch") if isinstance(event.get("patch"), dict) else {}
                end_ms = patch.get("end_time")
                if not isinstance(end_ms, (int, float)):
                    continue
                end_ts = float(end_ms) / 1000.0
                task_updates.append(end_ts)
                start = task_started.get(task_id)
                if start and end_ts >= start[0]:
                    task_durations[task_descriptions.get(task_id) or start[1]].append(end_ts - start[0])
    return sorted(tool_results), sorted(task_updates), dict(task_durations)


def load_claude_idle_breakdown(run_root: Path) -> ClaudeIdleBreakdown:
    timeline_dir = run_root / "rollout_timelines"
    diagnostics_dir = run_root / "claude_diagnostics"
    values: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    background_task_durations: dict[str, list[float]] = defaultdict(list)
    if not timeline_dir.exists():
        return ClaudeIdleBreakdown(values={}, counts={}, background_task_durations={})

    for path in sorted(timeline_dir.glob("*.jsonl")):
        generate_ends, adapter_starts = _timeline_edges(path)
        tool_results, task_updates, task_durations = _load_claude_diagnostic(diagnostics_dir / f"{path.stem}.json")
        for name, durations in task_durations.items():
            background_task_durations[name].extend(durations)
        for generate_monotonic, generate_ts in generate_ends:
            next_adapter = next(((m, ts) for m, ts in adapter_starts if m >= generate_monotonic - 1e-6), None)
            if next_adapter is None:
                continue
            _, adapter_ts = next_adapter
            gap = max(0.0, adapter_ts - generate_ts)
            values["generate_to_next_adapter"] += gap
            counts["generate_to_next_adapter"] += 1
            in_window_tools = [item for item in tool_results if generate_ts - 0.5 <= item[0] <= adapter_ts + 0.5]
            in_window_updates = [ts for ts in task_updates if generate_ts - 0.5 <= ts <= adapter_ts + 0.5]
            if in_window_tools:
                last_tool_ts = in_window_tools[-1][0]
                values["tool_wait"] += max(0.0, last_tool_ts - generate_ts)
                counts["tool_wait"] += 1
            if in_window_updates:
                last_update_ts = in_window_updates[-1]
                values["background_update_wait"] += max(0.0, last_update_ts - generate_ts)
                counts["background_update_wait"] += 1
                values["post_tool_to_next_request"] += max(0.0, adapter_ts - last_update_ts)
                counts["post_tool_to_next_request"] += 1
            elif in_window_tools:
                values["post_tool_to_next_request"] += max(0.0, adapter_ts - in_window_tools[-1][0])
                counts["post_tool_to_next_request"] += 1
            else:
                values["no_tool_observed_gap"] += gap
                counts["no_tool_observed_gap"] += 1
    return ClaudeIdleBreakdown(
        values=dict(values),
        counts=dict(counts),
        background_task_durations=dict(background_task_durations),
    )


def build_summary(
    points: list[PromPoint],
    timeline: TimelineSummary | None,
    gpu: dict[str, list[tuple[float, float]]],
    dcgm: dict[str, list[tuple[float, float]]],
    claude_idle: ClaudeIdleBreakdown | None = None,
) -> dict:
    headline: dict[str, object] = {}
    if points:
        cached = points[-1].metrics.get("sglang_cached_tokens_total", 0.0) - points[0].metrics.get(
            "sglang_cached_tokens_total", 0.0
        )
        prompt = points[-1].metrics.get("sglang_prompt_tokens_histogram_sum", 0.0) - points[0].metrics.get(
            "sglang_prompt_tokens_histogram_sum", 0.0
        )
        gen = points[-1].metrics.get("sglang_generation_tokens_total", 0.0) - points[0].metrics.get(
            "sglang_generation_tokens_total", 0.0
        )
        headline["prometheus_points"] = len(points)
        headline["cache_delta_ratio"] = cached / prompt if prompt > 0 else None
        headline["prompt_tokens_delta"] = prompt
        headline["cached_tokens_delta"] = cached
        headline["generation_tokens_delta"] = gen
        headline["running_reqs_max"] = max((p.metrics.get("sglang_num_running_reqs", 0.0) for p in points), default=0.0)
        headline["queued_reqs_max"] = max((p.metrics.get("sglang_num_queue_reqs", 0.0) for p in points), default=0.0)
        headline["retracted_reqs_delta"] = points[-1].metrics.get("sglang_num_retracted_reqs", 0.0) - points[0].metrics.get(
            "sglang_num_retracted_reqs", 0.0
        )
    if timeline:
        headline["sessions"] = len(timeline.session_walls)
        headline["session_wall_p50"] = percentile(timeline.session_walls, 0.50)
        headline["session_wall_p99"] = percentile(timeline.session_walls, 0.99)
        p50 = headline["session_wall_p50"] or 0
        headline["session_wall_p99_p50_ratio"] = headline["session_wall_p99"] / p50 if p50 else None
        headline["max_concurrency"] = timeline.max_concurrency
        headline["timeline_breakdown"] = timeline.wall_breakdown
        headline["tail_windows"] = timeline.tail_windows
    if gpu.get("gpu_util_avg_pct"):
        vals = [v for _, v in gpu["gpu_util_avg_pct"]]
        headline["gpu_util_avg_mean"] = sum(vals) / len(vals)
        headline["gpu_util_avg_max"] = max(vals)
    if dcgm:
        headline["dcgm"] = {
            name: stats([value for _, value in values])
            for name, values in sorted(dcgm.items())
            if values
        }
    if claude_idle:
        headline["claude_idle_breakdown"] = {
            "values": claude_idle.values,
            "counts": claude_idle.counts,
            "background_task_durations": {
                name: stats(values)
                for name, values in sorted(claude_idle.background_task_durations.items())
                if values
            },
        }
    return headline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="Default: RUN_ROOT/efficiency_plots")
    parser.add_argument("--num-gpus", type=float, default=8.0, help="Used for per-GPU token throughput normalization.")
    args = parser.parse_args()

    run_root = args.run_root
    out_dir = args.output_dir or (run_root / "efficiency_plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    live_dir = run_root / "live_metrics"
    points = load_prometheus_series(live_dir)
    gpu = load_gpu_series(live_dir / "gpu_nvidia_smi.jsonl")
    dcgm = load_dcgm_series(live_dir / "dcgm_metrics.jsonl")
    timeline = load_timeline_summary(run_root / "rollout_timelines") if (run_root / "rollout_timelines").exists() else None
    claude_idle = load_claude_idle_breakdown(run_root)
    tail_start_rel = None
    if timeline and points:
        # Align timeline monotonic tail marker to Prometheus elapsed time using
        # wall clock duration. This is approximate but good enough to mark the
        # thinning tail on engine/GPU plots.
        tail_start_rel = max(0.0, timeline.tail_start - timeline.time_min)

    generated: list[str] = []

    slo_series = {
        "ttft p50": quantile_series(points, "sglang_time_to_first_token_seconds", 0.50),
        "ttft p95": quantile_series(points, "sglang_time_to_first_token_seconds", 0.95),
        "ttft p99": quantile_series(points, "sglang_time_to_first_token_seconds", 0.99),
        "queue p99": quantile_series(points, "sglang_queue_time_seconds", 0.99),
    }
    name = "01_slo_ttft_queue.svg"
    line_plot(out_dir / name, "SLO: TTFT and Queue Time", slo_series, y_label="seconds", tail_start=tail_start_rel)
    generated.append(name)

    itl_series = {
        "itl p50": quantile_series(points, "sglang_inter_token_latency_seconds", 0.50, scale=1000.0),
        "itl p95": quantile_series(points, "sglang_inter_token_latency_seconds", 0.95, scale=1000.0),
        "itl p99": quantile_series(points, "sglang_inter_token_latency_seconds", 0.99, scale=1000.0),
    }
    name = "02_itl_tpot.svg"
    line_plot(out_dir / name, "SLO: ITL / TPOT", itl_series, y_label="milliseconds/token", tail_start=tail_start_rel)
    generated.append(name)

    cache_series = {
        "cache delta ratio": ratio_series(
            points, "sglang_cached_tokens_total", "sglang_prompt_tokens_histogram_sum", scale=100.0
        ),
        "prompt tok/s/GPU": rate_series(points, "sglang_prompt_tokens_histogram_sum", divisor=args.num_gpus),
        "gen tok/s/GPU": rate_series(points, "sglang_generation_tokens_total", divisor=args.num_gpus),
    }
    name = "03_cache_and_token_rates.svg"
    line_plot(out_dir / name, "Cache Ratio and Token Rates", cache_series, y_label="percent or tokens/s/GPU", tail_start=tail_start_rel)
    generated.append(name)

    engine_series = {
        "running reqs": gauge_series(points, "sglang_num_running_reqs"),
        "queued reqs": gauge_series(points, "sglang_num_queue_reqs"),
        "retracted reqs": gauge_series(points, "sglang_num_retracted_reqs"),
        "token usage %": gauge_series(points, "sglang_token_usage", scale=100.0),
        "full token usage %": gauge_series(points, "sglang_full_token_usage", scale=100.0),
    }
    name = "04_engine_watermark.svg"
    line_plot(out_dir / name, "Engine Watermark", engine_series, y_label="requests or percent", tail_start=tail_start_rel)
    generated.append(name)

    gpu_series = {
        "gpu util avg %": gpu.get("gpu_util_avg_pct", []),
        "gpu util max %": gpu.get("gpu_util_max_pct", []),
        "mem util avg %": gpu.get("mem_util_avg_pct", []),
        "power avg W": gpu.get("power_avg_w", []),
    }
    name = "05_gpu_active_util_power.svg"
    line_plot(out_dir / name, "GPU Active Utilization and Power", gpu_series, y_label="percent or watts", tail_start=tail_start_rel)
    generated.append(name)

    if timeline:
        stage_values = {
            name: sum(vals)
            for name, vals in sorted(timeline.stage_durations.items(), key=lambda item: sum(item[1]), reverse=True)
            if name
            in {
                "claude_run",
                "sglang_generate",
                "eval",
                "sandbox_boot",
                "workspace_init",
                "ags_exec",
                "git_diff",
                "finish_session",
            }
        }
        name = "06_timeline_phase_sum.svg"
        bar_plot(out_dir / name, "Timeline Phase Sum", stage_values, y_label="aggregate seconds across sessions")
        generated.append(name)

        name = "07_session_wall_distribution.svg"
        histogram_plot(out_dir / name, "Session Wall Time Distribution", timeline.session_walls, x_label="session wall seconds")
        generated.append(name)

        concurrency_values = {k: float(v) for k, v in sorted(timeline.max_concurrency.items(), key=lambda item: item[1], reverse=True)}
        name = "08_timeline_max_concurrency.svg"
        bar_plot(out_dir / name, "Timeline Max Concurrency", concurrency_values, y_label="max concurrent spans")
        generated.append(name)

        breakdown_values = {
            name: vals.get("sum", 0.0)
            for name, vals in timeline.wall_breakdown.items()
            if vals.get("sum", 0.0) > 0
        }
        name = "09_timeline_wall_breakdown.svg"
        bar_plot(out_dir / name, "Timeline Wall Breakdown", breakdown_values, y_label="aggregate seconds across sessions")
        generated.append(name)

        tail_values: dict[str, float] = {}
        for window, vals in timeline.tail_windows.items():
            count = vals.get("session_count", 0.0)
            tail_values[f"{window} sessions"] = count
            if count:
                tail_values[f"{window} idle/session"] = vals.get("idle_gap_sum", 0.0) / count
                tail_values[f"{window} engine/session"] = vals.get("engine_sum", 0.0) / count
        name = "10_tail_efficiency.svg"
        bar_plot(out_dir / name, "Tail Window Efficiency", tail_values, y_label="sessions or seconds/session")
        generated.append(name)

    if dcgm:
        dcgm_series = {
            "SM active %": dcgm.get("dcgm_sm_active_pct", []),
            "DRAM active %": dcgm.get("dcgm_dram_active_pct", []),
            "HBM used GiB": dcgm.get("dcgm_fb_used_gib", []),
            "PCIe TX GiB/s": dcgm.get("dcgm_pcie_tx_gib", []),
            "PCIe RX GiB/s": dcgm.get("dcgm_pcie_rx_gib", []),
        }
        name = "11_dcgm_sm_hbm.svg"
        line_plot(out_dir / name, "DCGM SM / HBM / PCIe", dcgm_series, y_label="percent, GiB, or GiB/s", tail_start=tail_start_rel)
        generated.append(name)

    rollout_efficiency = rollout_gpu_efficiency_series(points, timeline, gpu, dcgm)
    if rollout_efficiency:
        name = "12_rollout_gpu_efficiency.svg"
        line_plot(
            out_dir / name,
            "Rollout GPU Efficiency",
            rollout_efficiency,
            y_label="percent, requests, active spans, or completed sessions %",
            tail_start=tail_start_rel,
        )
        generated.append(name)

    if claude_idle.values:
        name = "13_claude_idle_breakdown.svg"
        bar_plot(
            out_dir / name,
            "Claude Idle Breakdown",
            claude_idle.values,
            y_label="aggregate seconds across generate_end to next adapter_request_start gaps",
        )
        generated.append(name)

    summary = {
        "run_root": str(run_root),
        "output_dir": str(out_dir),
        "headline": build_summary(points, timeline, gpu, dcgm, claude_idle),
        "plots": generated,
        "notes": [
            "SLO quantiles are computed from cumulative SGLang Prometheus histogram buckets aggregated across engine endpoints.",
            "Cache ratio and token rates are computed from counter deltas.",
            "GPU util/power plots use nvidia-smi samples; DCGM plots are emitted when live_metrics/dcgm_metrics.jsonl exists.",
            "Exp3 does not include per-request cached_tokens in timeline because adapter instrumentation landed after the run started.",
        ],
    }
    (out_dir / "efficiency_plot_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    write_index(out_dir, generated, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
