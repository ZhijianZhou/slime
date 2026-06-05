import importlib.util
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "examples/claudecode-ags/verify_gold_patches_pooled.py"


def load_module():
    spec = importlib.util.spec_from_file_location("claudecode_ags_verify_gold", SCRIPT)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_build_eval_jobs_extracts_gold_patch_and_rollout_eval_metadata():
    mod = load_module()
    rows = [
        {
            "prompt": "issue text",
            "label": "astropy__astropy-7166",
            "metadata": {
                "instance_id": "astropy__astropy-7166",
                "image": "swebench/image:latest",
                "workdir": "/testbed",
                "eval_cmd": "python -m pytest -q",
                "pre_commands": "git reset --hard",
                "gold_patch": "diff --git a/a.py b/a.py\n+expected\n",
                "swebench": {
                    "repo": "astropy/astropy",
                    "fail_to_pass": ["test_fixed"],
                    "pass_to_pass": ["test_still_passes"],
                },
            },
        }
    ]

    jobs, missing = mod.build_eval_jobs(
        rows,
        num_repeats=2,
        source_parquet="",
    )

    assert missing == []
    assert len(jobs) == 2
    assert jobs[0]["instance_id"] == "astropy__astropy-7166"
    assert jobs[0]["run_idx"] == 1
    assert jobs[1]["run_idx"] == 2
    assert jobs[0]["image"] == "swebench/image:latest"
    assert jobs[0]["workdir"] == "/testbed"
    assert jobs[0]["eval_cmd"] == "python -m pytest -q"
    assert jobs[0]["pre_commands"] == "git reset --hard"
    assert jobs[0]["gold_patch"].startswith("diff --git")
    assert jobs[0]["repo"] == "astropy/astropy"
    assert jobs[0]["f2p_expected_total"] == 1
    assert jobs[0]["p2p_expected_total"] == 1


def test_build_eval_jobs_loads_gold_patch_from_source_parquet(tmp_path):
    mod = load_module()
    parquet = tmp_path / "source.parquet"
    pd.DataFrame(
        [
            {
                "data_source": "swe_bench_verified",
                "extra_info": {"instance_id": "django__django-11099"},
                "reward_model": {"ground_truth": {"gold_patch": "diff --git a/x b/x\n+fix\n"}},
            }
        ]
    ).to_parquet(parquet)
    rows = [
        {
            "label": "django__django-11099",
            "metadata": {
                "instance_id": "django__django-11099",
                "image": "swebench/image:latest",
                "workdir": "/testbed",
                "eval_cmd": "python -m pytest -q",
                "cc_source": {
                    "data_path": str(parquet),
                    "instance_index": 0,
                },
            },
        }
    ]

    jobs, missing = mod.build_eval_jobs(rows, num_repeats=1, source_parquet="")

    assert missing == []
    assert jobs[0]["gold_patch"] == "diff --git a/x b/x\n+fix\n"
    assert jobs[0]["source_data_source"] == "swe_bench_verified"


def test_build_eval_jobs_for_swesmith_initializes_bug_then_uses_reversed_fix():
    mod = load_module()
    bug_patch = (
        "diff --git a/src/foo.py b/src/foo.py\n"
        "--- a/src/foo.py\n"
        "+++ b/src/foo.py\n"
        "@@ -1,3 +1,3 @@\n"
        " def f():\n"
        "-    return 1\n"
        "+    return 2\n"
    )
    rows = [
        {
            "label": "repo__repo.func__abc",
            "data_source": "swe_smith",
            "reward_model": {"gold_patch": bug_patch},
            "metadata": {
                "instance_id": "repo__repo.func__abc",
                "data_source": "swe_smith",
                "image": "image",
                "workdir": "/testbed",
                "eval_cmd": "python -m pytest -q",
            },
        }
    ]

    jobs, missing = mod.build_eval_jobs(rows, num_repeats=1, source_parquet="")

    assert missing == []
    assert jobs[0]["swe_smith_bug_patch"] == bug_patch
    assert jobs[0]["gold_patch"] == mod.reverse_patch(bug_patch)
    assert jobs[0]["source_data_source"] == "swe_smith"


def test_timing_summary_reports_percentiles_and_slowest_instances():
    mod = load_module()
    records = [
        {
            "instance_id": "fast",
            "run_idx": 1,
            "reward_result": {
                "test_resolved": True,
                "wall_elapsed_sec": 10.0,
                "provision_elapsed_sec": 2.0,
                "setup_elapsed_sec": 1.5,
                "eval_script_elapsed_sec": 7.0,
                "grade_elapsed_sec": 1.0,
                "test_attempts": 1,
            },
        },
        {
            "instance_id": "slow",
            "run_idx": 1,
            "reward_result": {
                "test_resolved": False,
                "wall_elapsed_sec": 30.0,
                "provision_elapsed_sec": 5.0,
                "setup_elapsed_sec": 3.5,
                "eval_script_elapsed_sec": 20.0,
                "grade_elapsed_sec": 2.0,
                "test_timed_out": True,
                "test_attempts": 2,
            },
        },
    ]

    summary, slowest = mod.build_timing_summary(
        records,
        elapsed_seconds=35.0,
        total_tasks=2,
        slowest_limit=1,
    )

    assert summary["total_tasks"] == 2
    assert summary["resolved_tasks"] == 1
    assert summary["timed_out_tasks"] == 1
    assert summary["throughput_tasks_per_sec"] == 2 / 35.0
    assert summary["wall_elapsed_sec"]["p50"] == 20.0
    assert summary["wall_elapsed_sec"]["max"] == 30.0
    assert summary["phase_totals_sec"]["provision"] == 7.0
    assert summary["phase_totals_sec"]["setup"] == 5.0
    assert summary["phase_totals_sec"]["eval_script"] == 27.0
    assert slowest == [
        {
            "instance_id": "slow",
            "run_idx": 1,
            "wall_elapsed_sec": 30.0,
            "provision_elapsed_sec": 5.0,
            "setup_elapsed_sec": 3.5,
            "apply_elapsed_sec": 0.0,
            "eval_script_elapsed_sec": 20.0,
            "grade_elapsed_sec": 2.0,
            "test_resolved": False,
            "test_timed_out": True,
            "test_attempts": 2,
        }
    ]
