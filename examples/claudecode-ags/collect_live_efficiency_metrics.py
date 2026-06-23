#!/usr/bin/env python3
"""Collect live rollout efficiency signals without touching the running job."""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


DEFAULT_ENDPOINTS = (
    "http://127.0.0.1:18000/engine_metrics",
    "http://127.0.0.1:18000/metrics",
    "http://127.0.0.1:5701/metrics",
    "http://127.0.0.1:15000/metrics",
    "http://127.0.0.1:15002/metrics",
    "http://127.0.0.1:15004/metrics",
    "http://127.0.0.1:15006/metrics",
)

PROM_LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+eE0-9.]+)$")
LABEL_RE = re.compile(r'([a-zA-Z_][A-Za-z0-9_]*)="((?:[^"\\]|\\.)*)"')

DCGM_METRIC_MAP = {
    "DCGM_FI_PROF_SM_ACTIVE": "sm_active",
    "DCGM_FI_PROF_DRAM_ACTIVE": "dram_active",
    "DCGM_FI_DEV_FB_USED": "fb_used_mib",
    "DCGM_FI_DEV_FB_FREE": "fb_free_mib",
    "DCGM_FI_DEV_FB_TOTAL": "fb_total_mib",
    "DCGM_FI_PROF_PCIE_TX_BYTES": "pcie_tx_bytes",
    "DCGM_FI_PROF_PCIE_RX_BYTES": "pcie_rx_bytes",
}

DEFAULT_DCGMI_FIELD_IDS = "1002,1003,1005,1009,1010,250,251,252,203,204"
DEFAULT_DCGMI_GPU_IDS = "0,1,2,3,4,5,6,7"
NV_HOSTENGINE_PIDFILE = Path("/run/nvhostengine.pid")

DCGMI_SHORT_NAME_MAP = {
    "SMACT": "sm_active",
    "SMOCC": "sm_occupancy",
    "DRAMA": "dram_active",
    "PCITX": "pcie_tx_bytes_per_sec",
    "PCIRX": "pcie_rx_bytes_per_sec",
    "FBTTL": "fb_total_mib",
    "FBFRE": "fb_free_mib",
    "FBUSD": "fb_used_mib",
    "GPUTL": "gpu_util_pct",
    "MCUTL": "mem_copy_util_pct",
}


def _now_record(kind: str, **fields) -> dict:
    return {"ts": time.time(), "monotonic": time.monotonic(), "kind": kind, **fields}


def _run_nvidia_smi() -> list[dict]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,uuid,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=5)
    rows = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 8:
            continue
        rows.append(
            {
                "index": int(parts[0]),
                "uuid": parts[1],
                "gpu_util_pct": float(parts[2]),
                "mem_util_pct": float(parts[3]),
                "mem_used_mib": float(parts[4]),
                "mem_total_mib": float(parts[5]),
                "power_w": None if parts[6] in {"[N/A]", "N/A"} else float(parts[6]),
                "temperature_c": float(parts[7]),
            }
        )
    return rows


def _parse_labels(raw: str | None) -> dict[str, str]:
    if not raw:
        return {}
    return {m.group(1): m.group(2).replace(r"\"", '"') for m in LABEL_RE.finditer(raw)}


def _parse_dcgm_prometheus(text: str) -> dict:
    by_gpu: dict[str, dict] = {}
    for raw in text.splitlines():
        if not raw or raw.startswith("#"):
            continue
        match = PROM_LINE_RE.match(raw)
        if not match:
            continue
        metric_name = match.group(1)
        out_key = DCGM_METRIC_MAP.get(metric_name)
        if out_key is None:
            continue
        labels = _parse_labels(match.group(2))
        gpu_id = labels.get("gpu") or labels.get("GPU") or labels.get("UUID") or labels.get("uuid") or "unknown"
        try:
            value = float(match.group(3))
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        row = by_gpu.setdefault(gpu_id, {"index": gpu_id})
        uuid = labels.get("UUID") or labels.get("uuid")
        if uuid:
            row["uuid"] = uuid
        row[out_key] = value
    return {"gpus": [by_gpu[key] for key in sorted(by_gpu)]}


def _parse_dcgmi_dmon(text: str) -> dict:
    headers: list[str] = []
    by_gpu: dict[str, dict] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if parts[0] == "#Entity":
            headers = parts[1:]
            continue
        if not headers or len(parts) < 3 or parts[0] != "GPU" or not parts[1].isdigit():
            continue
        gpu_id = parts[1]
        row = by_gpu.setdefault(gpu_id, {"index": gpu_id})
        for short_name, raw_value in zip(headers, parts[2:]):
            out_key = DCGMI_SHORT_NAME_MAP.get(short_name)
            if out_key is None or raw_value in {"N/A", "NVML_ERR_NOT_SUPPORTED"}:
                continue
            try:
                value = float(raw_value)
            except ValueError:
                continue
            if math.isfinite(value):
                row[out_key] = value
    return {"gpus": [by_gpu[key] for key in sorted(by_gpu, key=lambda x: int(x) if x.isdigit() else x)]}


def _is_stale_pidfile(path: Path) -> bool:
    try:
        pid_raw = path.read_text(encoding="utf-8").strip()
        pid = int(pid_raw)
    except (OSError, ValueError):
        return False
    status_path = Path(f"/proc/{pid}/status")
    try:
        status = status_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return True
    for line in status.splitlines():
        if line.startswith("State:"):
            return "\tZ" in line or "(zombie)" in line
    return False


def _clear_stale_nv_hostengine_pidfile() -> None:
    if not _is_stale_pidfile(NV_HOSTENGINE_PIDFILE):
        return
    try:
        NV_HOSTENGINE_PIDFILE.unlink()
    except OSError:
        return


def _start_nv_hostengine() -> None:
    _clear_stale_nv_hostengine_pidfile()
    try:
        subprocess.run(
            ["nv-hostengine"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
        time.sleep(2.0)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return


def _run_dcgmi_dmon(
    *,
    field_ids: str,
    gpu_ids: str,
    delay_ms: int,
    samples: int,
    timeout: float,
) -> str:
    cmd = [
        "dcgmi",
        "dmon",
        "-i",
        gpu_ids,
        "-e",
        field_ids,
        "-d",
        str(delay_ms),
        "-c",
        str(samples),
    ]
    return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=timeout)


def _is_dcgmi_hostengine_connection_error(output: str) -> bool:
    return "Unable to connect to host engine" in output or "unable to establish a connection" in output


def _collect_dcgmi(
    *,
    field_ids: str,
    gpu_ids: str,
    delay_ms: int,
    samples: int,
    timeout: float,
) -> dict:
    last_error: subprocess.CalledProcessError | None = None
    for attempt in range(4):
        try:
            text = _run_dcgmi_dmon(
                field_ids=field_ids,
                gpu_ids=gpu_ids,
                delay_ms=delay_ms,
                samples=samples,
                timeout=timeout,
            )
            return _parse_dcgmi_dmon(text)
        except subprocess.CalledProcessError as exc:
            output = exc.output or ""
            if not _is_dcgmi_hostengine_connection_error(output):
                raise
            last_error = exc
            _start_nv_hostengine()
            time.sleep(1.0 + attempt)
    if last_error is not None:
        raise last_error
    return {"gpus": []}


def _fetch(url: str, timeout: float) -> tuple[int | None, str, str | None]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace"), None
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:1000]
        return exc.code, body, f"HTTPError: {exc}"
    except Exception as exc:
        return None, "", type(exc).__name__ + ": " + str(exc)


def _write_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument("--duration", type=float, default=0.0, help="0 means run until interrupted")
    parser.add_argument("--http-timeout", type=float, default=2.0)
    parser.add_argument("--endpoint", action="append", dest="endpoints")
    parser.add_argument(
        "--dcgm-endpoint",
        action="append",
        dest="dcgm_endpoints",
        help="Optional DCGM exporter Prometheus endpoint, e.g. http://127.0.0.1:9400/metrics.",
    )
    parser.add_argument("--dcgmi", action="store_true", help="Collect DCGM metrics by calling dcgmi dmon directly.")
    parser.add_argument("--dcgmi-field-ids", default=DEFAULT_DCGMI_FIELD_IDS)
    parser.add_argument("--dcgmi-gpu-ids", default=DEFAULT_DCGMI_GPU_IDS)
    parser.add_argument("--dcgmi-delay-ms", type=int, default=1000)
    parser.add_argument("--dcgmi-samples", type=int, default=2)
    parser.add_argument("--dcgmi-timeout", type=float, default=10.0)
    args = parser.parse_args()

    out = Path(args.output_dir)
    raw = out / "raw_prometheus"
    raw.mkdir(parents=True, exist_ok=True)
    gpu_path = out / "gpu_nvidia_smi.jsonl"
    dcgm_path = out / "dcgm_metrics.jsonl"
    http_path = out / "http_metrics_index.jsonl"
    endpoints = tuple(args.endpoints or DEFAULT_ENDPOINTS)
    started = time.monotonic()
    iteration = 0

    while True:
        loop_started = time.monotonic()
        if args.duration > 0 and loop_started - started >= args.duration:
            break

        try:
            _write_jsonl(gpu_path, _now_record("nvidia_smi", gpus=_run_nvidia_smi()))
        except Exception as exc:
            _write_jsonl(gpu_path, _now_record("nvidia_smi_error", error=type(exc).__name__ + ": " + str(exc)))

        for url in endpoints:
            status, text, error = _fetch(url, args.http_timeout)
            rec = _now_record("http_metrics", url=url, status=status, error=error, bytes=len(text))
            if text:
                name = url.replace("http://", "").replace("/", "_").replace(":", "_")
                path = raw / f"{iteration:08d}_{name}.prom"
                path.write_text(text, encoding="utf-8")
                rec["raw_path"] = str(path)
            _write_jsonl(http_path, rec)

        for url in tuple(args.dcgm_endpoints or ()):
            status, text, error = _fetch(url, args.http_timeout)
            rec = _now_record("dcgm_prometheus", url=url, status=status, error=error, bytes=len(text))
            if text and status == 200:
                rec.update(_parse_dcgm_prometheus(text))
            _write_jsonl(dcgm_path, rec)

        if args.dcgmi:
            try:
                rec = _now_record(
                    "dcgmi",
                    status=200,
                    field_ids=args.dcgmi_field_ids,
                    gpu_ids=args.dcgmi_gpu_ids,
                    delay_ms=args.dcgmi_delay_ms,
                    samples=args.dcgmi_samples,
                )
                rec.update(
                    _collect_dcgmi(
                        field_ids=args.dcgmi_field_ids,
                        gpu_ids=args.dcgmi_gpu_ids,
                        delay_ms=args.dcgmi_delay_ms,
                        samples=args.dcgmi_samples,
                        timeout=args.dcgmi_timeout,
                    )
                )
            except Exception as exc:
                rec = _now_record("dcgmi", status=None, error=type(exc).__name__ + ": " + str(exc))
            _write_jsonl(dcgm_path, rec)

        iteration += 1
        sleep_for = args.interval - (time.monotonic() - loop_started)
        if sleep_for > 0:
            time.sleep(sleep_for)


if __name__ == "__main__":
    main()
