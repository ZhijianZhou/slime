from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "examples/claudecode-ags/cb-gym-test/cb_gym_rollout_metrics.py"


def load_module():
    spec = importlib.util.spec_from_file_location("cb_gym_rollout_metrics", SCRIPT)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_cb_gym_rollout_metrics_summarizes_error2task_reward_json():
    mod = load_module()
    samples = [
        {
            "label": "boltons_40a7b47c",
            "session_id": "trial-1",
            "reward": 1.0,
            "metadata": {
                "instance_id": "boltons_40a7b47c",
                "is_solved": True,
                "model_patch_path": "/ckpt/generated_patches/boltons.patch",
                "model_patch_bytes": 123,
                "model_patch_sha256": "a" * 64,
                "claude_exit_code": 0,
                "eval_stdout_path": "/ckpt/eval_outputs/boltons.stdout.txt",
                "eval_stderr_path": "/ckpt/eval_outputs/boltons.stderr.txt",
                "error2task_grade": {
                    "parser": "parse_error2task_reward_marker",
                    "resolved": True,
                    "reward": 1.0,
                    "reward_json": {
                        "overall": 1.0,
                        "tests_passed": 12,
                        "tests_total": 12,
                        "tests_failed": 0,
                        "tests_errors": 0,
                        "f2p": {
                            "passed": 5,
                            "failed": 0,
                            "errors": 0,
                            "missing": 0,
                            "total": 5,
                            "statuses": {
                                "tests/test_extra.py::test_fix": "passed",
                            },
                        },
                        "p2p": {
                            "passed": 7,
                            "failed": 0,
                            "errors": 0,
                            "missing": 0,
                            "total": 7,
                            "statuses": {
                                "tests/test_old.py::test_keep": "passed",
                            },
                        },
                    },
                },
            },
        },
        {
            "label": "filelock_721b37bc",
            "session_id": "trial-2",
            "reward": 0.0,
            "metadata": {
                "instance_id": "filelock_721b37bc",
                "is_solved": False,
                "claude_exit_code": -2,
                "error2task_grade": {
                    "parser": "parse_error2task_reward_marker",
                    "resolved": False,
                    "reward": 0.5,
                    "reward_json": {
                        "overall": 0.5,
                        "tests_passed": 21,
                        "tests_total": 42,
                        "tests_failed": 21,
                        "tests_errors": 0,
                        "f2p": {
                            "passed": 3,
                            "failed": 5,
                            "errors": 0,
                            "missing": 0,
                            "total": 8,
                            "statuses": {
                                "tests/test_rw.py::test_fix_a": "passed",
                                "tests/test_rw.py::test_fix_b": "failed",
                            },
                        },
                        "p2p": {
                            "passed": 18,
                            "failed": 16,
                            "errors": 0,
                            "missing": 0,
                            "total": 34,
                            "statuses": {},
                        },
                    },
                },
            },
        },
        {
            "label": "missing_parser_case",
            "session_id": "trial-3",
            "reward": 0.0,
            "metadata": {
                "instance_id": "missing_parser_case",
                "is_solved": False,
                "claude_exit_code": 1,
            },
        },
    ]

    summary = mod.summarize_cb_gym_rollout(samples, n=1)

    assert summary["num_problems"] == 3
    assert summary["num_trials"] == 3
    assert summary["num_solved"] == 1
    assert summary["accuracy"] == 1 / 3
    assert summary["missing_grade_trials"] == 1
    assert summary["parser_counts"] == {
        "parse_error2task_reward_marker": 2,
        "MISSING": 1,
    }
    assert summary["f2p"]["passed"] == 8
    assert summary["f2p"]["failed"] == 5
    assert summary["f2p"]["total"] == 13
    assert summary["f2p"]["pass_ratio"] == 8 / 13
    assert summary["p2p"]["passed"] == 25
    assert summary["p2p"]["failed"] == 16
    assert summary["p2p"]["total"] == 41
    assert summary["p2p"]["pass_ratio"] == 25 / 41

    solved = next(row for row in summary["per_problem"] if row["instance_id"] == "boltons_40a7b47c")
    assert solved["pass@1"] == 1.0
    assert solved["trials"][0]["model_patch_path"] == "/ckpt/generated_patches/boltons.patch"
    assert solved["trials"][0]["claude_exit_code"] == 0
    assert solved["trials"][0]["reward_json"]["tests_passed"] == 12
