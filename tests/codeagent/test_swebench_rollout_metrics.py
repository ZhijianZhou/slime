import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "examples/claudecode-ags/swebench_rollout_metrics.py"


def load_module():
    spec = importlib.util.spec_from_file_location("swebench_rollout_metrics", SCRIPT)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_swebench_rollout_metrics_summarizes_reward_f2p_p2p():
    mod = load_module()
    samples = [
        {
            "label": "sympy__sympy-1",
            "session_id": "trial-1",
            "reward": 1.0,
            "metadata": {
                "instance_id": "sympy__sympy-1",
                "is_solved": True,
                "model_patch_path": "/ckpt/generated_patches/sympy__sympy-1.patch",
                "model_patch_bytes": 123,
                "model_patch_sha256": "a" * 64,
                "claude_exit_code": 0,
                "eval_stdout_path": "/ckpt/eval_outputs/sympy__sympy-1.stdout.txt",
                "eval_stderr_path": "/ckpt/eval_outputs/sympy__sympy-1.stderr.txt",
                "swebench_grade": {
                    "reward_tests_status": {
                        "FAIL_TO_PASS": {
                            "success": ["test_fix"],
                            "failure": [],
                            "success_count": 1,
                            "failure_count": 0,
                            "total": 1,
                            "pass_ratio": 1.0,
                        },
                        "PASS_TO_PASS": {
                            "success": ["test_old"],
                            "failure": [],
                            "success_count": 1,
                            "failure_count": 0,
                            "total": 1,
                            "pass_ratio": 1.0,
                        },
                    }
                },
            },
        },
        {
            "label": "sympy__sympy-2",
            "session_id": "trial-2",
            "reward": 0.0,
            "metadata": {
                "instance_id": "sympy__sympy-2",
                "is_solved": False,
                "swebench_grade": {
                    "reward_tests_status": {
                        "FAIL_TO_PASS": {
                            "success": [],
                            "failure": ["test_fix"],
                            "success_count": 0,
                            "failure_count": 1,
                            "total": 1,
                            "pass_ratio": 0.0,
                        },
                        "PASS_TO_PASS": {
                            "success": ["test_old"],
                            "failure": [],
                            "success_count": 1,
                            "failure_count": 0,
                            "total": 1,
                            "pass_ratio": 1.0,
                        },
                    }
                },
            },
        },
    ]

    summary = mod.summarize_swebench_rollout(samples, n=1)

    assert summary["num_problems"] == 2
    assert summary["num_trials"] == 2
    assert summary["num_solved"] == 1
    assert summary["reward_mean"] == 0.5
    assert summary["f2p"]["success_count"] == 1
    assert summary["f2p"]["total"] == 2
    assert summary["f2p"]["pass_ratio"] == 0.5
    assert summary["p2p"]["success_count"] == 2
    assert summary["p2p"]["total"] == 2
    assert summary["p2p"]["pass_ratio"] == 1.0
    trial = next(
        row
        for problem in summary["per_problem"]
        for row in problem["trials"]
        if row["instance_id"] == "sympy__sympy-1"
    )
    assert trial["model_patch_path"] == "/ckpt/generated_patches/sympy__sympy-1.patch"
    assert trial["model_patch_bytes"] == 123
    assert trial["model_patch_sha256"] == "a" * 64
    assert trial["claude_exit_code"] == 0
    assert trial["eval_stdout_path"] == "/ckpt/eval_outputs/sympy__sympy-1.stdout.txt"
    assert trial["eval_stderr_path"] == "/ckpt/eval_outputs/sympy__sympy-1.stderr.txt"
