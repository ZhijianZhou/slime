import importlib.util
import datetime
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
PLOT_SCRIPT = ROOT / "examples/claudecode-ags/plot_efficiency_metrics.py"
COLLECT_SCRIPT = ROOT / "examples/claudecode-ags/collect_live_efficiency_metrics.py"
VISUALIZE_SCRIPT = ROOT / "examples/claudecode-ags/visualize_rollout_timeline.py"


def load_script(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_events(path: Path, events: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for event in events:
            f.write(json.dumps(event) + "\n")


def _event(session_id: str, event: str, monotonic: float, **fields) -> dict:
    payload = {
        "ts": 1_800_000_000 + monotonic,
        "monotonic": monotonic,
        "event": event,
        "session_id": session_id,
    }
    payload.update(fields)
    return payload


def _iso_from_ts(ts: float) -> str:
    return datetime.datetime.fromtimestamp(ts, datetime.UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def test_timeline_summary_reports_wall_breakdown_and_tail_windows(tmp_path):
    mod = load_script(PLOT_SCRIPT, "plot_efficiency_metrics_upgrade")
    timeline_dir = tmp_path / "rollout_timelines"
    timeline_dir.mkdir()
    _write_events(
        timeline_dir / "a.jsonl",
        [
            _event("a", "rollout_start", 0.0),
            _event("a", "sandbox_boot_start", 1.0),
            _event("a", "sandbox_boot_end", 3.0),
            _event("a", "claude_run_start", 4.0),
            _event("a", "sglang_generate_start", 5.0),
            _event("a", "sglang_generate_end", 9.0),
            _event("a", "ags_exec_start", 10.0),
            _event("a", "ags_exec_end", 13.0),
            _event("a", "claude_run_end", 15.0),
            _event("a", "eval_start", 16.0),
            _event("a", "eval_end", 20.0),
            _event("a", "rollout_end", 24.0),
        ],
    )
    _write_events(
        timeline_dir / "b.jsonl",
        [
            _event("b", "rollout_start", 10.0),
            _event("b", "workspace_init_start", 11.0),
            _event("b", "workspace_init_end", 14.0),
            _event("b", "sglang_generate_start", 15.0),
            _event("b", "sglang_generate_end", 21.0),
            _event(
                "b",
                "ags_exec_start",
                22.0,
                cmd_preview="test -f /testbed/.cagent_done && cat /testbed/.cagent_done",
            ),
            _event(
                "b",
                "ags_exec_end",
                24.0,
                cmd_preview="test -f /testbed/.cagent_done && cat /testbed/.cagent_done",
            ),
            _event("b", "git_diff_start", 25.0),
            _event("b", "git_diff_end", 27.0),
            _event("b", "finish_session_start", 28.0),
            _event("b", "finish_session_end", 30.0),
            _event("b", "rollout_end", 40.0),
        ],
    )

    summary = mod.load_timeline_summary(timeline_dir)

    assert summary.wall_breakdown["engine_time"]["sum"] == pytest.approx(10.0)
    assert summary.wall_breakdown["tool_time"]["sum"] == pytest.approx(3.0)
    assert summary.wall_breakdown["eval_time"]["sum"] == pytest.approx(4.0)
    assert summary.wall_breakdown["setup_time"]["sum"] == pytest.approx(5.0)
    assert summary.wall_breakdown["finalize_time"]["sum"] == pytest.approx(4.0)
    assert summary.wall_breakdown["idle_gap"]["sum"] == pytest.approx(28.0)
    assert "ags_exec_poll" not in summary.stage_durations
    assert "ags_exec_poll" not in summary.max_concurrency
    assert summary.tail_windows["0-80%"]["session_count"] == 1
    assert summary.tail_windows["80-95%"]["session_count"] == 0
    assert summary.tail_windows["95-100%"]["session_count"] == 1


def test_timeline_html_classifies_ags_done_poll_as_nonblocking_kind(tmp_path):
    mod = load_script(VISUALIZE_SCRIPT, "visualize_rollout_timeline_upgrade")
    timeline_dir = tmp_path / "rollout_timelines"
    timeline_dir.mkdir()
    _write_events(
        timeline_dir / "a.jsonl",
        [
            _event("a", "rollout_start", 0.0),
            _event(
                "a",
                "ags_exec_start",
                1.0,
                cmd_preview="test -f /testbed/.cagent_done && cat /testbed/.cagent_done",
            ),
            _event(
                "a",
                "ags_exec_end",
                3.0,
                cmd_preview="test -f /testbed/.cagent_done && cat /testbed/.cagent_done",
            ),
            _event("a", "rollout_end", 4.0),
        ],
    )

    report = mod.load_timelines(timeline_dir)

    assert [span["kind"] for span in report.spans if span["kind"].startswith("ags_exec")] == []
    assert "ags_exec_poll_spans" not in report.summary


def test_rollout_gpu_efficiency_series_combines_gpu_engine_and_completion(tmp_path):
    mod = load_script(PLOT_SCRIPT, "plot_efficiency_metrics_upgrade_efficiency_series")
    timeline_dir = tmp_path / "rollout_timelines"
    timeline_dir.mkdir()
    _write_events(
        timeline_dir / "a.jsonl",
        [
            _event("a", "rollout_start", 10.0),
            _event("a", "sglang_generate_start", 12.0),
            _event("a", "sglang_generate_end", 18.0),
            _event("a", "rollout_end", 20.0),
        ],
    )
    _write_events(
        timeline_dir / "b.jsonl",
        [
            _event("b", "rollout_start", 11.0),
            _event("b", "sglang_generate_start", 15.0),
            _event("b", "sglang_generate_end", 19.0),
            _event("b", "rollout_end", 30.0),
        ],
    )
    points = [
        mod.PromPoint(iteration=0, ts=100.0, metrics={"sglang_num_running_reqs": 2.0, "sglang_num_queue_reqs": 1.0}, buckets={}),
        mod.PromPoint(iteration=1, ts=105.0, metrics={"sglang_num_running_reqs": 1.0, "sglang_num_queue_reqs": 0.0}, buckets={}),
    ]
    gpu = {"gpu util avg %": [(0.0, 50.0), (5.0, 20.0)]}
    dcgm = {"SM active %": [(0.0, 40.0), (5.0, 10.0)]}
    timeline = mod.load_timeline_summary(timeline_dir)

    series = mod.rollout_gpu_efficiency_series(points, timeline, gpu, dcgm)

    assert series["SM active %"] == [(0.0, 40.0), (5.0, 10.0)]
    assert series["GPU util avg %"] == [(0.0, 50.0), (5.0, 20.0)]
    assert series["running reqs"] == [(0.0, 2.0), (5.0, 1.0)]
    assert series["queued reqs"] == [(0.0, 1.0), (5.0, 0.0)]
    assert series["sglang active spans"][-1] == (9.0, 0.0)
    assert series["completed sessions %"] == [(10.0, 50.0), (20.0, 100.0)]


def test_claude_idle_breakdown_splits_tool_wait_post_tool_and_background_task(tmp_path):
    mod = load_script(PLOT_SCRIPT, "plot_efficiency_metrics_upgrade_claude_idle")
    run_root = tmp_path
    timeline_dir = run_root / "rollout_timelines"
    diagnostics_dir = run_root / "claude_diagnostics"
    timeline_dir.mkdir()
    diagnostics_dir.mkdir()
    session_id = "sid-1"
    _write_events(
        timeline_dir / f"{session_id}.jsonl",
        [
            _event(session_id, "rollout_start", 10.0),
            _event(session_id, "adapter_request_start", 12.0),
            _event(session_id, "sglang_generate_start", 12.1),
            _event(session_id, "sglang_generate_end", 20.0, ts=120.0),
            _event(session_id, "adapter_request_end", 20.1),
            _event(session_id, "adapter_request_start", 28.0, ts=128.0),
            _event(session_id, "sglang_generate_start", 28.1),
            _event(session_id, "sglang_generate_end", 30.0, ts=130.0),
            _event(session_id, "adapter_request_end", 30.1),
            _event(session_id, "adapter_request_start", 50.0, ts=150.0),
            _event(session_id, "rollout_end", 60.0),
        ],
    )
    trajectory = "\n".join(
        [
            json.dumps(
                {
                    "type": "assistant",
                    "message": {
                        "content": [
                            {"type": "tool_use", "id": "tool-1", "name": "Bash", "input": {"command": "pytest"}}
                        ]
                    },
                }
            ),
            json.dumps(
                {
                    "type": "user",
                    "timestamp": _iso_from_ts(123.0),
                    "message": {"content": [{"type": "tool_result", "tool_use_id": "tool-1", "content": "ok"}]},
                }
            ),
            json.dumps(
                {
                    "type": "user",
                    "timestamp": _iso_from_ts(131.0),
                    "tool_use_result": {"backgroundTaskId": "bg-1"},
                    "message": {"content": [{"type": "tool_result", "tool_use_id": "tool-bg", "content": "background"}]},
                }
            ),
            json.dumps(
                {
                    "type": "system",
                    "subtype": "task_started",
                    "task_id": "bg-1",
                    "description": "Run tests",
                    "tool_use_id": "tool-bg",
                }
            ),
            json.dumps(
                {
                    "type": "system",
                    "subtype": "task_updated",
                    "task_id": "bg-1",
                    "patch": {"status": "completed", "end_time": 140000},
                }
            ),
        ]
    )
    (diagnostics_dir / f"{session_id}.json").write_text(
        json.dumps({"session_id": session_id, "claude_trajectory_jsonl": trajectory}) + "\n",
        encoding="utf-8",
    )

    breakdown = mod.load_claude_idle_breakdown(run_root)

    assert breakdown.values["generate_to_next_adapter"] == pytest.approx(28.0)
    assert breakdown.values["tool_wait"] == pytest.approx(4.0)
    assert breakdown.values["post_tool_to_next_request"] == pytest.approx(15.0)
    assert breakdown.values["background_update_wait"] == pytest.approx(10.0)
    assert breakdown.background_task_durations["Run tests"] == pytest.approx([9.0])


def test_parse_dcgm_prometheus_extracts_sm_hbm_and_pcie_metrics():
    mod = load_script(COLLECT_SCRIPT, "collect_live_efficiency_metrics_upgrade")
    text = """
# HELP DCGM_FI_PROF_SM_ACTIVE SM active
DCGM_FI_PROF_SM_ACTIVE{gpu="0",UUID="GPU-a"} 0.75
DCGM_FI_PROF_DRAM_ACTIVE{gpu="0",UUID="GPU-a"} 0.42
DCGM_FI_DEV_FB_USED{gpu="0",UUID="GPU-a"} 81234
DCGM_FI_DEV_FB_FREE{gpu="0",UUID="GPU-a"} 1234
DCGM_FI_PROF_PCIE_TX_BYTES{gpu="0",UUID="GPU-a"} 1000
DCGM_FI_PROF_PCIE_RX_BYTES{gpu="0",UUID="GPU-a"} 2000
"""

    rec = mod._parse_dcgm_prometheus(text)

    assert rec["gpus"][0]["index"] == "0"
    assert rec["gpus"][0]["sm_active"] == 0.75
    assert rec["gpus"][0]["dram_active"] == 0.42
    assert rec["gpus"][0]["fb_used_mib"] == 81234.0
    assert rec["gpus"][0]["fb_free_mib"] == 1234.0
    assert rec["gpus"][0]["pcie_tx_bytes"] == 1000.0
    assert rec["gpus"][0]["pcie_rx_bytes"] == 2000.0


def test_parse_dcgmi_dmon_extracts_activity_memory_and_pcie_rates():
    mod = load_script(COLLECT_SCRIPT, "collect_live_efficiency_metrics_upgrade_dcgmi")
    text = """
#Entity         SMACT        SMOCC        DRAMA        PCITX                       PCIRX                       FBTTL             FBFRE             FBUSD             GPUTL             MCUTL
ID
GPU 0           0.500        0.250        0.125        1073741824                  2147483648                  143771            131483            12288             87                42
GPU 1           N/A          N/A          N/A          N/A                         N/A                         143771            143155            0                 0                 0
"""

    rec = mod._parse_dcgmi_dmon(text)

    assert rec["gpus"][0]["index"] == "0"
    assert rec["gpus"][0]["sm_active"] == 0.5
    assert rec["gpus"][0]["sm_occupancy"] == 0.25
    assert rec["gpus"][0]["dram_active"] == 0.125
    assert rec["gpus"][0]["pcie_tx_bytes_per_sec"] == 1073741824.0
    assert rec["gpus"][0]["pcie_rx_bytes_per_sec"] == 2147483648.0
    assert rec["gpus"][0]["fb_total_mib"] == 143771.0
    assert rec["gpus"][0]["fb_free_mib"] == 131483.0
    assert rec["gpus"][0]["fb_used_mib"] == 12288.0
    assert rec["gpus"][0]["gpu_util_pct"] == 87.0
    assert rec["gpus"][0]["mem_copy_util_pct"] == 42.0
    assert "sm_active" not in rec["gpus"][1]


def test_nv_hostengine_pidfile_stale_when_pid_is_missing(tmp_path):
    mod = load_script(COLLECT_SCRIPT, "collect_live_efficiency_metrics_upgrade_pidfile")
    path = tmp_path / "nvhostengine.pid"
    path.write_text("999999999\n", encoding="utf-8")

    assert mod._is_stale_pidfile(path) is True


def test_load_dcgm_series_scales_activity_memory_and_pcie_rates(tmp_path):
    mod = load_script(PLOT_SCRIPT, "plot_efficiency_metrics_upgrade_dcgm")
    path = tmp_path / "dcgm_metrics.jsonl"
    rows = [
        {
            "kind": "dcgm_prometheus",
            "status": 200,
            "ts": 100.0,
            "gpus": [
                {
                    "index": "0",
                    "sm_active": 0.5,
                    "dram_active": 0.25,
                    "fb_used_mib": 10240.0,
                    "pcie_tx_bytes": 0.0,
                    "pcie_rx_bytes": 0.0,
                }
            ],
        },
        {
            "kind": "dcgm_prometheus",
            "status": 200,
            "ts": 105.0,
            "gpus": [
                {
                    "index": "0",
                    "sm_active": 0.75,
                    "dram_active": 0.5,
                    "fb_used_mib": 20480.0,
                    "pcie_tx_bytes": 5 * 1024**3,
                    "pcie_rx_bytes": 10 * 1024**3,
                }
            ],
        },
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    series = mod.load_dcgm_series(path)

    assert series["dcgm_sm_active_pct"] == [(0.0, 50.0), (5.0, 75.0)]
    assert series["dcgm_dram_active_pct"] == [(0.0, 25.0), (5.0, 50.0)]
    assert series["dcgm_fb_used_gib"] == [(0.0, 10.0), (5.0, 20.0)]
    assert series["dcgm_pcie_tx_gib"] == [(5.0, 1.0)]
    assert series["dcgm_pcie_rx_gib"] == [(5.0, 2.0)]


def test_load_dcgm_series_accepts_dcgmi_records(tmp_path):
    mod = load_script(PLOT_SCRIPT, "plot_efficiency_metrics_upgrade_dcgmi")
    path = tmp_path / "dcgm_metrics.jsonl"
    rows = [
        {
            "kind": "dcgmi",
            "status": 200,
            "ts": 100.0,
            "gpus": [
                {
                    "index": "0",
                    "sm_active": 0.5,
                    "sm_occupancy": 0.25,
                    "dram_active": 0.125,
                    "fb_used_mib": 10240.0,
                    "pcie_tx_bytes_per_sec": 1024**3,
                    "pcie_rx_bytes_per_sec": 2 * 1024**3,
                    "gpu_util_pct": 90.0,
                }
            ],
        }
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    series = mod.load_dcgm_series(path)

    assert series["dcgm_sm_active_pct"] == [(0.0, 50.0)]
    assert series["dcgm_sm_occupancy_pct"] == [(0.0, 25.0)]
    assert series["dcgm_dram_active_pct"] == [(0.0, 12.5)]
    assert series["dcgm_fb_used_gib"] == [(0.0, 10.0)]
    assert series["dcgm_pcie_tx_gib"] == [(0.0, 1.0)]
    assert series["dcgm_pcie_rx_gib"] == [(0.0, 2.0)]
    assert series["dcgm_gpu_util_pct"] == [(0.0, 90.0)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
