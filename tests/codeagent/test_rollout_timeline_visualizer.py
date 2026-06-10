import importlib.util
import json
from pathlib import Path

import pytest


NUM_GPUS = 0
ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "examples/claudecode-ags/visualize_rollout_timeline.py"


def load_module():
    spec = importlib.util.spec_from_file_location("visualize_rollout_timeline", SCRIPT)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_events(path, events):
    with path.open("w", encoding="utf-8") as f:
        for event in events:
            f.write(json.dumps(event) + "\n")


def _event(session_id, event, monotonic, **fields):
    payload = {
        "ts": 1_800_000_000 + monotonic,
        "monotonic": monotonic,
        "event": event,
        "session_id": session_id,
    }
    payload.update(fields)
    return payload


def test_load_timelines_pairs_spans_and_classifies_failures(tmp_path):
    mod = load_module()
    _write_events(
        tmp_path / "session-a.jsonl",
        [
            _event("session-a", "rollout_start", 10.0, instance_id="django__django-1"),
            _event("session-a", "sandbox_boot_start", 11.0, instance_id="django__django-1"),
            _event("session-a", "workspace_pre_commands_start", 12.0, contains_pip=True),
            _event("session-a", "workspace_pre_commands_end", 14.0, contains_pip=True),
            _event("session-a", "sandbox_boot_end", 16.0, instance_id="django__django-1", sandbox_id="sb-a"),
            _event("session-a", "claude_run_start", 17.0, instance_id="django__django-1"),
            _event("session-a", "sglang_generate_start", 18.0, request_id="req-1"),
            _event("session-a", "sglang_generate_end", 20.5, request_id="req-1", output_tokens=32),
            _event("session-a", "ags_exec_start", 21.0, cmd_preview="pytest test_a.py"),
            _event("session-a", "ags_exec_end", 27.0, exit_code=0),
            _event("session-a", "claude_run_end", 30.0, exit_code=0),
            _event("session-a", "eval_start", 31.0),
            _event("session-a", "eval_end", 41.0, reward=1.0),
            _event("session-a", "rollout_end", 42.0, reward=1.0, is_solved=True),
        ],
    )
    _write_events(
        tmp_path / "session-b.jsonl",
        [
            _event("session-b", "rollout_start", 100.0, instance_id="sympy__sympy-2"),
            _event("session-b", "claude_run_start", 101.0),
            _event(
                "session-b",
                "sglang_generate_skipped",
                102.0,
                reason="prompt exceeds max_context_tokens",
                prompt_tokens=120000,
            ),
            _event("session-b", "ags_exec_start", 103.0, cmd_preview="python -m pytest"),
            _event("session-b", "ags_exec_error", 104.0, status=404, url="https://host/execute"),
            _event("session-b", "rollout_abort", 105.0, reason="exception", error_type="HTTPStatusError"),
        ],
    )

    report = mod.load_timelines(tmp_path)

    assert report.summary["sessions"] == 2
    assert report.summary["aborted_sessions"] == 1
    assert report.summary["error_events"] == 3
    assert report.summary["skipped_sglang"] == 1
    assert report.summary["ags_execute_404"] == 1
    assert report.sessions[0]["instance_id"] == "django__django-1"
    assert any(
        span["kind"] == "workspace_pre_commands" and span["duration"] == 2.0 and span["contains_pip"] is True
        for span in report.spans
    )
    assert any(span["kind"] == "sglang_generate" and span["duration"] == 2.5 for span in report.spans)
    assert any(span["kind"] == "ags_exec" and span["duration"] == 6.0 for span in report.spans)
    assert any(marker["event"] == "sglang_generate_skipped" for marker in report.markers)


def test_render_html_embeds_data_and_key_sections(tmp_path):
    mod = load_module()
    _write_events(
        tmp_path / "session-a.jsonl",
        [
            _event("session-a", "rollout_start", 10.0, instance_id="django__django-1"),
            _event("session-a", "ags_exec_error", 15.0, cmd_preview="echo {{value}}", status=404),
            _event("session-a", "rollout_end", 20.0, reward=1.0, is_solved=True),
        ],
    )

    report = mod.load_timelines(tmp_path)
    html = mod.render_html(report, title="Timeline Test")

    assert "<!doctype html>" in html
    assert "Timeline Test" in html
    assert "Overview" in html
    assert "Concurrency" in html
    assert "Failure / Slow Cases" in html
    assert "django__django-1" in html
    assert "{{value}}" in html
    assert "window.TIMELINE_REPORT" in html


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
