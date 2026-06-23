import json
from types import SimpleNamespace

import pandas as pd
from aiohttp import ClientResponseError

from examples.coding_agent_rl import generate as cagent_generate
from examples.coding_agent_rl.sandbox import ClaudeRunResult
from slime.utils.metric_utils import compute_rollout_step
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


def test_metadata_defaults_swerebenchv2_eval_user_to_root():
    sample = Sample(
        prompt="fix bug",
        label="cuyz__valinor-507",
        metadata={
            "instance_id": "cuyz__valinor-507",
            "data_source": "swe_rebench_v2",
            "image": "image",
            "workdir": "/repo",
            "eval_cmd": "su nonroot -c 'vendor/bin/phpunit'",
        },
    )

    md = cagent_generate._metadata(sample)

    assert md["eval_user"] == "root"


def test_metadata_prefers_swerebenchv2_official_eval_command_with_safe_setup():
    sample = Sample(
        prompt="fix bug",
        label="astropy__specutils-1118",
        metadata={
            "instance_id": "astropy__specutils-1118",
            "data_source": "swe_rebench_v2",
            "image": "image",
            "workdir": "/specutils",
            "eval_cmd": "python -m pytest -vv fallback.py",
            "official_eval": {
                "install": [
                    "pip install -q -e .[test]",
                    "sed -i 's/asdf_schema_root/# asdf_schema_root/' setup.cfg",
                ],
                "install_in_eval": False,
                "test_patch_b64": "ZGlmZiAtLWdpdCBhL3NwZWN1dGlscy90ZXN0cy90ZXN0X2NvcnJlbGF0aW9uLnB5IGIvc3BlY3V0aWxzL3Rlc3RzL3Rlc3RfY29ycmVsYXRpb24ucHkK",
                "test_cmd": ["pytest specutils/tests/test_correlation.py"],
                "log_parser": "parse_log_pytest",
            },
            "swebench": {
                "repo": "astropy/specutils",
                "fail_to_pass": ["specutils/tests/test_correlation.py::test_autocorrelation"],
                "pass_to_pass": [],
                "test_patch_b64": "ZGlmZiAtLWdpdCBhL3NwZWN1dGlscy90ZXN0cy90ZXN0X2NvcnJlbGF0aW9uLnB5IGIvc3BlY3V0aWxzL3Rlc3RzL3Rlc3RfY29ycmVsYXRpb24ucHkK",
            },
        },
    )

    md = cagent_generate._metadata(sample)

    assert "pip install -q -e" not in md["eval_cmd"]
    assert "sed -i 's/asdf_schema_root/# asdf_schema_root/' setup.cfg" in md["eval_cmd"]
    assert "pytest specutils/tests/test_correlation.py" in md["eval_cmd"]
    assert "python -m pytest -vv fallback.py" not in md["eval_cmd"]
    assert md["eval_user"] == "root"
    assert md["official_eval"]["log_parser"] == "parse_log_pytest"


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
        prompt="Read PROBLEM_STATEMENT.md and fix it.",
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
    assert payload["claude_prompt"] == "Read PROBLEM_STATEMENT.md and fix it."
    assert payload["claude_trajectory_jsonl"] == '{"type":"result","subtype":"error"}\n'
    assert aborted.metadata["claude_exit_code"] == 7
    assert aborted.metadata["claude_diagnostic_path"] == str(diag_path)
    assert "claude_trajectory_jsonl" not in aborted.metadata


def test_persist_model_patch_writes_sidecar_and_updates_diagnostic(tmp_path):
    args = SimpleNamespace(
        save_debug_rollout_data=str(tmp_path / "rollout_{rollout_id}.pt"),
        wandb_always_use_train_step=False,
    )
    diag_path = tmp_path / "claude_diagnostics" / "session-1.json"
    diag_path.parent.mkdir()
    diag_path.write_text(json.dumps({"session_id": "session-1"}) + "\n")
    diff_text = "diff --git a/src/foo.py b/src/foo.py\n--- a/src/foo.py\n+++ b/src/foo.py\n@@ -1 +1 @@\n-old\n+new\n"

    details = cagent_generate._persist_model_patch(
        args=args,
        instance_id="repo__repo-1",
        session_id="session-1",
        rollout_id=3,
        rollout_context_id=3,
        diff_text=diff_text,
        claude_details={"claude_diagnostic_path": str(diag_path)},
    )

    step = compute_rollout_step(args, 3)
    patch_path = tmp_path / "generated_patches" / "rollout_3" / f"step_{step}" / "repo__repo-1__r3__session-1.patch"
    assert patch_path.read_text() == diff_text
    assert details["model_patch_path"] == str(patch_path)
    assert details["model_patch_bytes"] == len(diff_text.encode())
    assert len(details["model_patch_sha256"]) == 64
    payload = json.loads(diag_path.read_text())
    assert payload["model_patch_path"] == str(patch_path)


def test_persist_model_patch_separates_eval_rollout_and_step(tmp_path):
    args = SimpleNamespace(
        save_debug_rollout_data=str(tmp_path / "rollout_{rollout_id}.pt"),
        wandb_always_use_train_step=False,
    )
    diff_text = "diff --git a/src/foo.py b/src/foo.py\n"

    details = cagent_generate._persist_model_patch(
        args=args,
        instance_id="repo__repo-1",
        session_id="session-1",
        rollout_id=None,
        rollout_context_id=7,
        evaluation=True,
        diff_text=diff_text,
    )

    step = compute_rollout_step(args, 7)
    patch_path = tmp_path / "generated_patches" / "rollout_eval_7" / f"step_{step}" / "repo__repo-1__runknown__session-1.patch"
    assert patch_path.read_text() == diff_text
    assert details["model_patch_path"] == str(patch_path)


def test_persist_eval_outputs_writes_logs_and_removes_raw_details(tmp_path):
    args = SimpleNamespace(save_debug_rollout_data=str(tmp_path / "rollout_{rollout_id}.pt"))
    diag_path = tmp_path / "claude_diagnostics" / "session-1.json"
    diag_path.parent.mkdir()
    diag_path.write_text(json.dumps({"session_id": "session-1"}) + "\n")
    reward_details = {
        "swebench_grade": {"resolved": False},
        "_eval_stdout": "FAILED test_x\n",
        "_eval_stderr": "Traceback\n",
    }

    details = cagent_generate._persist_eval_outputs(
        args=args,
        instance_id="repo__repo-1",
        session_id="session-1",
        rollout_id=3,
        reward_details=reward_details,
        claude_details={"claude_diagnostic_path": str(diag_path)},
    )

    stdout_path = tmp_path / "eval_outputs" / "repo__repo-1__r3__session-1.stdout.txt"
    stderr_path = tmp_path / "eval_outputs" / "repo__repo-1__r3__session-1.stderr.txt"
    assert stdout_path.read_text() == "FAILED test_x\n"
    assert stderr_path.read_text() == "Traceback\n"
    assert details["eval_stdout_path"] == str(stdout_path)
    assert details["eval_stderr_path"] == str(stderr_path)
    assert "_eval_stdout" not in reward_details
    assert "_eval_stderr" not in reward_details
    payload = json.loads(diag_path.read_text())
    assert payload["eval_stdout_path"] == str(stdout_path)
    assert payload["eval_stderr_path"] == str(stderr_path)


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


def test_metadata_rebuilds_swebench_eval_cmd_from_test_patch_metadata():
    test_patch_b64 = (
        "ZGlmZiAtLWdpdCBhL3N5bXB5L2dlb21ldHJ5L3Rlc3RzL3Rlc3RfcG9pbnQucHkg"
        "Yi9zeW1weS9nZW9tZXRyeS90ZXN0cy90ZXN0X3BvaW50LnB5Cg=="
    )
    sample = Sample(
        prompt=[{"role": "user", "content": "fix bug"}],
        label="sympy__sympy-11618",
        metadata={
            "instance_id": "sympy__sympy-11618",
            "image": "image",
            "workdir": "/testbed",
            "eval_cmd": "python -m pytest -vv sympy/geometry/tests/test_point.py",
            "swebench": {
                "repo": "sympy/sympy",
                "version": "1.5",
                "base_commit": "360290c4c401e386db60723ddb0109ed499c9f6e",
                "fail_to_pass": ["test_issue_11617"],
                "pass_to_pass": ["test_point3D", "test_Point2D"],
                "test_patch_b64": test_patch_b64,
            },
        },
    )

    md = cagent_generate._metadata(sample)

    assert "bin/test -C --verbose sympy/geometry/tests/test_point.py" in md["eval_cmd"]
    assert "python -m pip install -e ." in md["eval_cmd"]
    assert "python -m pytest" not in md["eval_cmd"]


def test_abort_result_zero_loss_sample_has_aligned_rollout_log_probs():
    sample = Sample(prompt="fix bug", index=7, group_index=1)

    [aborted] = cagent_generate._abort_result(sample, "wall_clock_timeout")

    assert aborted.tokens == [0, 0]
    assert aborted.response_length == 1
    assert aborted.loss_mask == [0]
    assert aborted.rollout_log_probs == [0.0]
