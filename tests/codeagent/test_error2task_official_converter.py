import json
from pathlib import Path

from examples.coding_agent_rl.make_error2task_official_dataset import convert_file, convert_verify_file


def _write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_convert_error2task_handoff_row_to_official_schema(tmp_path):
    handoff = tmp_path / "handoff"
    tests_dir = handoff / "tasks" / "case_123" / "tests"
    injected_dir = tests_dir / "injected" / "tests"
    injected_dir.mkdir(parents=True)
    (handoff / "tasks" / "case_123" / "targets.json").write_text(
        json.dumps(
            {
                "fail2pass_targets": ["tests/test_example.py::test_example"],
                "pass2pass_targets": ["tests/test_example.py::test_existing"],
            }
        ),
        encoding="utf-8",
    )
    (tests_dir / "test.sh").write_text(
        "#!/bin/bash\n"
        "set -euo pipefail\n"
        "cd /workspace\n"
        "mkdir -p /logs/verifier\n"
        "test -d /tests/injected\n"
        "cat > /logs/verifier/reward.json <<'JSON'\n"
        '{"overall": 1.0, "test_pass_rate": 1.0}\n'
        "JSON\n",
        encoding="utf-8",
    )
    (injected_dir / "test_example.py").write_text("def test_example():\n    assert True\n", encoding="utf-8")

    src = handoff / "data.full.jsonl"
    _write_jsonl(
        src,
        [
            {
                "data_source": "error2task/round5",
                "extra_info": {
                    "instance_id": "case_123",
                    "problem_statement": "fix the bug",
                    "repo": "demo",
                    "round": "round5",
                    "workspace_dir": "/workspace",
                    "reward_backend": "error2task",
                    "sandbox_overrides": {
                        "docker_image": "registry.example.com/error2task:case_123",
                        "image_digest": "sha256:abc",
                    },
                    "asset_paths": {"test_sh": "tasks/case_123/tests/test.sh"},
                },
                "reward_model": {
                    "type": "error2task_pytest",
                    "test_bundle": "tasks/case_123/tests",
                    "test_sh": "tasks/case_123/tests/test.sh",
                    "workspace_dir": "/workspace",
                    "scoring": "test_pass_rate",
                },
            }
        ],
    )

    rows = convert_file(src, handoff)

    assert len(rows) == 1
    row = rows[0]
    assert row["prompt"] == "fix the bug"
    assert row["label"] == "case_123"
    assert row["metadata"]["instance_id"] == "case_123"
    assert row["metadata"]["image"] == "registry.example.com/error2task:case_123"
    assert row["metadata"]["workdir"] == "/workspace"
    assert row["metadata"]["problem_statement"] == "fix the bug"
    assert row["metadata"]["pre_commands"] == ""
    assert row["metadata"]["swepro"] is None

    eval_cmd = row["metadata"]["eval_cmd"]
    assert "base64 -d" in eval_cmd
    assert "tar -xzf" in eval_cmd
    assert "export TESTS_DIR LOGS_DIR TGZ" in eval_cmd
    assert "TARGETS_B64=" in eval_cmd
    assert "'f2p': f2p" in eval_cmd
    assert "'t2p': f2p" in eval_cmd
    assert "'p2p': p2p" in eval_cmd
    assert "reward.json" in eval_cmd
    assert "SLIME_ERROR2TASK_REWARD_JSON=" in eval_cmd
    assert "overall" in eval_cmd
    assert "/tmp/slime_error2task_tests_case_123" in eval_cmd
    assert "/tmp/slime_error2task_logs_case_123" in eval_cmd

    error2task = row["metadata"]["error2task"]
    assert error2task["repo"] == "demo"
    assert error2task["round"] == "round5"
    assert error2task["reward_backend"] == "error2task"
    assert error2task["test_bundle"] == "tasks/case_123/tests"
    assert error2task["reward_model"]["type"] == "error2task_pytest"


def test_convert_rejects_missing_test_bundle(tmp_path):
    handoff = tmp_path / "handoff"
    handoff.mkdir()
    src = handoff / "data.full.jsonl"
    _write_jsonl(
        src,
        [
            {
                "extra_info": {
                    "instance_id": "case_123",
                    "problem_statement": "fix",
                    "workspace_dir": "/workspace",
                    "sandbox_overrides": {"docker_image": "image"},
                },
                "reward_model": {
                    "type": "error2task_pytest",
                    "test_bundle": "tasks/case_123/tests",
                },
            }
        ],
    )

    try:
        convert_file(src, handoff)
    except FileNotFoundError as exc:
        assert "tasks/case_123/tests" in str(exc)
    else:
        raise AssertionError("expected missing test bundle to fail")


def test_convert_verify_file_inlines_sidecar_gold_patch(tmp_path):
    handoff = tmp_path / "handoff"
    tests_dir = handoff / "tasks" / "case_123" / "tests"
    tests_dir.mkdir(parents=True)
    (tests_dir / "test.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    gold_patch = "diff --git a/pkg/mod.py b/pkg/mod.py\n--- a/pkg/mod.py\n+++ b/pkg/mod.py\n"
    (tests_dir / "gold.patch").write_text(gold_patch, encoding="utf-8")

    src = handoff / "data.full.jsonl"
    _write_jsonl(
        src,
        [
            {
                "data_source": "error2task/round5",
                "extra_info": {
                    "instance_id": "case_123",
                    "problem_statement": "fix the bug",
                    "workspace_dir": "/workspace",
                    "sandbox_overrides": {"docker_image": "image"},
                    "asset_paths": {
                        "tests": "tasks/case_123/tests",
                        "gold_patch": "tasks/case_123/tests/gold.patch",
                    },
                },
                "reward_model": {
                    "test_bundle": "tasks/case_123/tests",
                    "gold_patch": "tasks/case_123/tests/gold.patch",
                    "workspace_dir": "/workspace",
                },
            }
        ],
    )

    rows = convert_verify_file(src, handoff)

    assert len(rows) == 1
    assert rows[0]["gold_patch"] == gold_patch
    assert rows[0]["metadata"]["error2task"]["asset_paths"]["gold_patch"] == "tasks/case_123/tests/gold.patch"
