import json
from types import SimpleNamespace

import pandas as pd
from aiohttp import ClientResponseError

from examples.coding_agent_rl import generate as cagent_generate
from examples.coding_agent_rl.sandbox import ClaudeRunResult
from slime.utils.types import Sample


def test_metadata_loads_swesmith_bug_patch_from_source_parquet(tmp_path):
    bug_patch = (
        "diff --git a/src/foo.py b/src/foo.py\n"
        "--- a/src/foo.py\n"
        "+++ b/src/foo.py\n"
        "@@ -1,3 +1,3 @@\n"
        " def f():\n"
        "-    return 1\n"
        "+    return 2\n"
    )
    source = tmp_path / "train.parquet"
    pd.DataFrame(
        [
            {
                "data_source": "swe_smith",
                "reward_model": {
                    "style": "swe_bench",
                    "instance_id": "repo__repo.func__abc",
                    "gold_patch": bug_patch,
                },
                "extra_info": {"instance_id": "repo__repo.func__abc"},
            }
        ]
    ).to_parquet(source)

    sample = Sample(
        prompt=[{"role": "user", "content": "fix bug"}],
        label="repo__repo.func__abc",
        metadata={
            "data_path": str(source),
            "instance_index": 0,
            "instance_id": "repo__repo.func__abc",
            "data_source": "swe_smith",
            "image": "image",
            "workdir": "/testbed",
        },
    )

    md = cagent_generate._metadata(sample)

    assert md["swe_smith_bug_patch"] == bug_patch


def test_metadata_preserves_error2task_payload():
    sample = Sample(
        prompt="fix bug",
        label="case_123",
        metadata={
            "instance_id": "case_123",
            "image": "image",
            "workdir": "/workspace",
            "eval_cmd": "pytest",
            "error2task": {
                "reward_backend": "error2task",
                "test_bundle": "tasks/case_123/tests",
            },
        },
    )

    md = cagent_generate._metadata(sample)

    assert md["error2task"] == {
        "reward_backend": "error2task",
        "test_bundle": "tasks/case_123/tests",
    }


def test_abort_result_writes_claude_diagnostics_to_sidecar(tmp_path):
    sample = Sample(
        prompt="fix bug",
        label="repo__repo-1",
        index=3,
        group_index=0,
        session_id="session-1",
        metadata={"instance_id": "repo__repo-1"},
    )
    args = SimpleNamespace(save_debug_rollout_data=str(tmp_path / "rollout_{rollout_id}.pt"))
    result = ClaudeRunResult(
        exit_code=7,
        trajectory_path="/testbed/claude_code_trajectory.jsonl",
        trajectory_jsonl='{"type":"result","subtype":"error"}\n',
    )

    aborted = cagent_generate._abort_result(
        sample,
        "adapter_session_empty",
        args=args,
        instance_id="repo__repo-1",
        session_id="session-1",
        claude_result=result,
    )[0]

    diag_path = tmp_path / "claude_diagnostics" / "session-1.json"
    assert diag_path.exists()
    payload = json.loads(diag_path.read_text())
    assert payload["instance_id"] == "repo__repo-1"
    assert payload["session_id"] == "session-1"
    assert payload["claude_exit_code"] == 7
    assert payload["claude_trajectory_jsonl"] == '{"type":"result","subtype":"error"}\n'
    assert aborted.metadata["claude_exit_code"] == 7
    assert aborted.metadata["claude_diagnostic_path"] == str(diag_path)
    assert "claude_trajectory_jsonl" not in aborted.metadata


def test_exception_metadata_records_ags_execute_404():
    request_info = SimpleNamespace(
        method="POST",
        real_url="https://8000-sandbox-id.ap-guangzhou.tencentags.com/execute",
    )
    exc = ClientResponseError(request_info=request_info, history=(), status=404, message="Not Found")

    metadata = cagent_generate._exception_metadata(exc, sandbox_id="sandbox-id")

    assert metadata["sandbox_id"] == "sandbox-id"
    assert metadata["rollout_exception_type"] == "ClientResponseError"
    assert metadata["rollout_exception_status"] == 404
    assert metadata["rollout_exception_url"] == "https://8000-sandbox-id.ap-guangzhou.tencentags.com/execute"
    assert metadata["rollout_exception_endpoint"] == "/execute"
    assert metadata["rollout_exception_is_ags_execute_404"] is True


def test_record_exception_updates_claude_diagnostic_sidecar(tmp_path):
    diag_path = tmp_path / "session-1.json"
    diag_path.write_text(json.dumps({"session_id": "session-1"}) + "\n")
    exception_metadata = {
        "rollout_exception_type": "ClientResponseError",
        "rollout_exception_status": 404,
        "rollout_exception_endpoint": "/execute",
    }

    cagent_generate._record_exception_in_diagnostic(
        {"claude_diagnostic_path": str(diag_path)},
        exception_metadata,
    )

    payload = json.loads(diag_path.read_text())
    assert payload["session_id"] == "session-1"
    assert payload["rollout_exception"] == exception_metadata


def test_timeline_root_defaults_to_rollout_timelines_next_to_debug_rollout(tmp_path, monkeypatch):
    monkeypatch.delenv("SWE_ROLLOUT_TIMELINE_DIR", raising=False)
    args = SimpleNamespace(save_debug_rollout_data=str(tmp_path / "rollout_{rollout_id}.pt"))

    assert cagent_generate._timeline_root_from_args(args) == tmp_path / "rollout_timelines"


def test_timeline_root_can_be_overridden(tmp_path, monkeypatch):
    override = tmp_path / "custom-timeline"
    monkeypatch.setenv("SWE_ROLLOUT_TIMELINE_DIR", str(override))
    args = SimpleNamespace(save_debug_rollout_data=str(tmp_path / "rollout_{rollout_id}.pt"))

    assert cagent_generate._timeline_root_from_args(args) == override


def test_metadata_detects_swesmith_from_source_parquet_when_prompt_metadata_lacks_data_source(tmp_path):
    bug_patch = (
        "diff --git a/src/foo.py b/src/foo.py\n"
        "--- a/src/foo.py\n"
        "+++ b/src/foo.py\n"
        "@@ -1,3 +1,3 @@\n"
        " def f():\n"
        "-    return 'clean'\n"
        "+    return 'bug'\n"
    )
    source = tmp_path / "train.parquet"
    pd.DataFrame(
        [
            {
                "data_source": "swe_smith",
                "reward_model": {
                    "style": "swe_bench",
                    "ground_truth": {"gold_patch": bug_patch},
                },
                "extra_info": {"instance_id": "repo__repo.func__abc"},
            }
        ]
    ).to_parquet(source)

    sample = Sample(
        prompt=[{"role": "user", "content": "fix bug"}],
        label="repo__repo.func__abc",
        metadata={
            "cc_source": {
                "data_path": str(source),
                "instance_index": 0,
            },
            "instance_id": "repo__repo.func__abc",
            "image": "image",
            "workdir": "/testbed",
        },
    )

    md = cagent_generate._metadata(sample)

    assert md["swe_smith_bug_patch"] == bug_patch


def test_metadata_loads_swesmith_bug_patch_from_actual_source_json_strings(tmp_path):
    bug_patch = (
        "diff --git a/oauthlib/oauth2/rfc6749/utils.py b/oauthlib/oauth2/rfc6749/utils.py\n"
        "index 7dc27b3..c5db6ba 100644\n"
        "--- a/oauthlib/oauth2/rfc6749/utils.py\n"
        "+++ b/oauthlib/oauth2/rfc6749/utils.py\n"
        "@@ -15,8 +15,8 @@ def list_to_scope(scope):\n"
        "-    return ' '.join(scope)\n"
        "+    return ' '.join(reversed(scope))\n"
    )
    instance_id = "oauthlib__oauthlib.1fd52536.combine_file__09vlzwgc"
    source = tmp_path / "swe_agent_ags_swesmith.train.keep.parquet"
    pd.DataFrame(
        [
            {
                "prompt": json.dumps([{"role": "user", "content": "fix OAuth2 scope handling"}]),
                "data_source": "swe_smith",
                "reward_model": json.dumps(
                    {
                        "style": "swe_bench",
                        "instance_id": instance_id,
                        "test_patch": "",
                        "gold_patch": bug_patch,
                    }
                ),
                "extra_info": json.dumps(
                    {
                        "index": 0,
                        "split": "train",
                        "instance_id": instance_id,
                        "data_source": "swe_smith",
                    }
                ),
            }
        ]
    ).to_parquet(source)

    sample = Sample(
        prompt=[{"role": "user", "content": "fix OAuth2 scope handling"}],
        label=instance_id,
        metadata={
            "cc_source": {"data_path": str(source), "instance_index": 0},
            "instance_id": instance_id,
            "image": "image",
            "workdir": "/testbed",
        },
    )

    md = cagent_generate._metadata(sample)

    assert md["swe_smith_bug_patch"] == bug_patch


def test_metadata_preserves_language_from_top_level_metadata():
    sample = Sample(
        prompt=[{"role": "user", "content": "fix bug"}],
        label="repo__case",
        metadata={
            "instance_id": "repo__case",
            "image": "image",
            "workdir": "/testbed",
            "language": "go",
        },
    )

    md = cagent_generate._metadata(sample)

    assert md["language"] == "go"


def test_metadata_preserves_language_from_remote_env_info():
    sample = Sample(
        prompt=[{"role": "user", "content": "fix bug"}],
        label="repo__case",
        metadata={
            "remote_env_info": {
                "instance_id": "repo__case",
                "image_url": "image",
                "workdir": "/testbed",
                "language": "ts",
            },
        },
    )

    md = cagent_generate._metadata(sample)

    assert md["language"] == "ts"


def test_metadata_preserves_swebench_grading_fields():
    sample = Sample(
        prompt=[{"role": "user", "content": "fix bug"}],
        label="sympy__sympy-11618",
        metadata={
            "instance_id": "sympy__sympy-11618",
            "image": "image",
            "workdir": "/testbed",
            "swebench": {
                "repo": "sympy/sympy",
                "version": "1.5",
                "fail_to_pass": ["test_issue_11617"],
                "pass_to_pass": ["test_point3D", "test_Point2D"],
            },
        },
    )

    md = cagent_generate._metadata(sample)

    assert md["swebench"] == {
        "repo": "sympy/sympy",
        "instance_id": "sympy__sympy-11618",
        "version": "1.5",
        "fail_to_pass": ["test_issue_11617"],
        "pass_to_pass": ["test_point3D", "test_Point2D"],
    }


def test_abort_result_zero_loss_sample_has_aligned_rollout_log_probs():
    sample = Sample(prompt="fix bug", index=7, group_index=1)

    [aborted] = cagent_generate._abort_result(sample, "wall_clock_timeout")

    assert aborted.tokens == [0, 0]
    assert aborted.response_length == 1
    assert aborted.loss_mask == [0]
    assert aborted.rollout_log_probs == [0.0]
