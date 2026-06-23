from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from pathlib import Path


for parent in Path(__file__).resolve().parents:
    example_dir = parent / "examples" / "claudecode-ags" / "nl2repo"
    if example_dir.exists():
        sys.path.insert(0, str(example_dir))
        break

from dataset import EASY8_TASKS, build_dataset_rows, build_retrying_row, build_task_row, write_retrying_dataset
from generate import _append_artifact_index, _merge_nl2repo_samples, _metadata, _run_id_for_sample
from slime.utils.types import Sample


def test_build_retrying_row_contains_slime_metadata(tmp_path: Path) -> None:
    nl2repo_root = tmp_path / "NL2RepoBench"
    task_dir = nl2repo_root / "test_files" / "retrying"
    task_dir.mkdir(parents=True)
    (task_dir / "start.md").write_text("Build retrying.\n", encoding="utf-8")
    (task_dir / "test_commands.json").write_text(json.dumps(["pip install -e .", "pytest test_retrying.py"]))
    (task_dir / "test_files.json").write_text(json.dumps(["test_retrying.py"]))
    (task_dir / "test_case_count.txt").write_text("23\n", encoding="utf-8")

    row = build_retrying_row(nl2repo_root)

    assert row["prompt"] == "Build retrying.\n"
    assert row["label"] == "retrying"
    md = row["metadata"]
    assert md["task"] == "retrying"
    assert md["instance_id"] == "nl2repo__retrying"
    assert md["image"] == "swebenchdocker.tencentcloudcr.com/swebench/nl2repo:retrying-1.0"
    assert md["workdir"] == "/workspace"
    assert md["test_commands"] == ["pip install -e .", "pytest test_retrying.py"]
    assert md["test_files"] == ["test_retrying.py"]
    assert md["test_case_count"] == 23


def test_build_task_row_uses_task_specific_image_and_metadata(tmp_path: Path) -> None:
    nl2repo_root = tmp_path / "NL2RepoBench"
    task_dir = nl2repo_root / "test_files" / "schedule-master"
    task_dir.mkdir(parents=True)
    (task_dir / "start.md").write_text("Build schedule.\n", encoding="utf-8")
    (task_dir / "test_commands.json").write_text(json.dumps(["pytest test_schedule.py"]))
    (task_dir / "test_files.json").write_text(json.dumps(["test_schedule.py"]))
    (task_dir / "test_case_count.txt").write_text("81\n", encoding="utf-8")

    row = build_task_row(nl2repo_root, "schedule-master")

    assert row["prompt"] == "Build schedule.\n"
    assert row["label"] == "schedule-master"
    md = row["metadata"]
    assert md["task"] == "schedule-master"
    assert md["instance_id"] == "nl2repo__schedule-master"
    assert md["image"] == "swebenchdocker.tencentcloudcr.com/swebench/nl2repo:schedule-master-1.0"
    assert md["test_commands"] == ["pytest test_schedule.py"]
    assert md["test_files"] == ["test_schedule.py"]
    assert md["test_case_count"] == 81


def test_easy8_dataset_contains_expected_lightweight_tasks(tmp_path: Path) -> None:
    nl2repo_root = tmp_path / "NL2RepoBench"
    for idx, task in enumerate(EASY8_TASKS):
        task_dir = nl2repo_root / "test_files" / task
        task_dir.mkdir(parents=True)
        (task_dir / "start.md").write_text(f"Build {task}.\n", encoding="utf-8")
        (task_dir / "test_commands.json").write_text(json.dumps(["pip install -e .", "pytest tests"]))
        (task_dir / "test_files.json").write_text(json.dumps(["tests"]))
        (task_dir / "test_case_count.txt").write_text(str(idx + 1), encoding="utf-8")

    rows = build_dataset_rows(nl2repo_root, preset="easy8")

    assert [row["metadata"]["task"] for row in rows] == list(EASY8_TASKS)
    assert len(rows) == 8
    assert all(row["metadata"]["image"].endswith(f"{row['metadata']['task']}-1.0") for row in rows)


def test_write_retrying_dataset_writes_one_jsonl_row(tmp_path: Path) -> None:
    nl2repo_root = tmp_path / "NL2RepoBench"
    task_dir = nl2repo_root / "test_files" / "retrying"
    task_dir.mkdir(parents=True)
    (task_dir / "start.md").write_text("Build retrying.\n", encoding="utf-8")
    (task_dir / "test_commands.json").write_text(json.dumps(["pytest test_retrying.py"]))
    (task_dir / "test_files.json").write_text(json.dumps(["test_retrying.py"]))
    (task_dir / "test_case_count.txt").write_text("23\n", encoding="utf-8")

    output = tmp_path / "retrying.jsonl"
    write_retrying_dataset(nl2repo_root, output)

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["metadata"]["task"] == "retrying"


def test_generate_metadata_normalizes_nl2repo_sample() -> None:
    sample = Sample(
        index=3,
        rollout_id=7,
        prompt="Build retrying.\n",
        label="retrying",
        metadata={
            "task": "retrying",
            "image": "image:tag",
            "workdir": "/workspace",
            "test_files": ["test_retrying.py"],
            "test_commands": ["pytest test_retrying.py"],
            "test_case_count": 23,
        },
    )

    md = _metadata(sample)

    assert md["task"] == "retrying"
    assert md["instance_id"] == "nl2repo__retrying__sample3"
    assert md["image"] == "image:tag"
    assert md["problem_statement"] == "Build retrying.\n"
    assert md["test_files"] == ["test_retrying.py"]
    assert _run_id_for_sample(sample, md).startswith("retrying-r7-s3-")


def test_rollout_only_launcher_uses_retrying_eight_sample_standard_rollout() -> None:
    script = None
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "examples" / "claudecode-ags" / "nl2repo" / "scripts" / "run_nl2repo_retrying_rollout_only.sh"
        if candidate.exists():
            script = candidate
            break
        candidate = parent / "scripts" / "run_nl2repo_retrying_rollout_only.sh"
        if candidate.exists():
            script = candidate
            break
    assert script is not None
    text = script.read_text(encoding="utf-8")

    assert 'ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-1}"' in text
    assert 'N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-8}"' in text
    assert 'NL2REPO_TASK_PRESET="${NL2REPO_TASK_PRESET:-retrying}"' in text
    assert '--preset "${NL2REPO_TASK_PRESET}"' in text
    assert "--debug-rollout-only" in text
    assert "--rollout-function-path slime.rollout.sglang_rollout.generate_rollout" in text
    assert "--fully-async-include-aborted-groups" not in text
    assert "--custom-generate-function-path generate.generate" in text
    assert "${SLIME_DIR}/examples/claudecode-ags/nl2repo:${SLIME_DIR}:/root/Megatron-LM" in text
    assert 'ARTIFACT_INDEX="${RUN_ROOT}/nl2repo_artifacts/artifacts.jsonl"' in text
    assert '--artifact-index "${ARTIFACT_INDEX}"' in text


def test_easy8_launcher_wraps_retrying_launcher_with_eight_tasks() -> None:
    script = None
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "examples" / "claudecode-ags" / "nl2repo" / "scripts" / "run_nl2repo_easy8_rollout_only.sh"
        if candidate.exists():
            script = candidate
            break
        candidate = parent / "scripts" / "run_nl2repo_easy8_rollout_only.sh"
        if candidate.exists():
            script = candidate
            break
    assert script is not None
    text = script.read_text(encoding="utf-8")

    assert 'export NL2REPO_TASK_PRESET="${NL2REPO_TASK_PRESET:-easy8}"' in text
    assert 'export ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-8}"' in text
    assert 'export N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-8}"' in text
    assert 'export CC_EXPERIMENT="${CC_EXPERIMENT:-nl2repo-easy8-rollout-only}"' in text
    assert "run_nl2repo_retrying_rollout_only.sh" in text


def test_rollout_only_launcher_keeps_local_docker_sglang_env_aligned_with_swe484() -> None:
    script = None
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "examples" / "claudecode-ags" / "nl2repo" / "scripts" / "run_nl2repo_retrying_rollout_only.sh"
        if candidate.exists():
            script = candidate
            break
        candidate = parent / "scripts" / "run_nl2repo_retrying_rollout_only.sh"
        if candidate.exists():
            script = candidate
            break
    assert script is not None
    text = script.read_text(encoding="utf-8")

    assert "have_efa_provider()" in text
    assert "filter_local_ld_library_path()" in text
    assert "NCCL_NET_PLUGIN=none" in text
    assert "NCCL_TUNER_PLUGIN=none" in text
    assert "MOONCAKE_PROTOCOL=tcp" in text
    assert "LD_LIBRARY_PATH" in text
    assert '"SWE_CLAUDE_CODE_MAX_OUTPUT_TOKENS"' in text
    assert '"LD_LIBRARY_PATH"' in text
    assert '"FI_PROVIDER"' in text
    assert '"NCCL_NET_PLUGIN"' in text
    assert "--router-policy" in text
    assert "--router-prefill-policy" in text
    assert "--router-decode-policy" in text
    assert "--sglang-tool-call-parser qwen3_coder" in text
    assert "--sglang-reasoning-parser qwen3" in text
    assert "--sglang-mamba-scheduler-strategy extra_buffer" in text
    assert "--rollout-stop-token-ids 248046 248044" in text


def test_nl2repo_generate_uses_swe484_anthropic_adapter_state() -> None:
    generate_py = None
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "examples" / "claudecode-ags" / "nl2repo" / "generate.py"
        if candidate.exists():
            generate_py = candidate
            break
        candidate = parent / "generate.py"
        if candidate.exists():
            generate_py = candidate
            break
    assert generate_py is not None
    text = generate_py.read_text(encoding="utf-8")

    assert "CodingAgentState" in text
    assert "sampling_overrides_for_mode" in text
    assert "state = CodingAgentState(args)" in text
    assert "state.adapter.open_session" in text
    assert "adapter_url=state.adapter_url" in text
    assert "state.adapter.finish_session" in text


def test_nl2repo_generate_returns_fanned_out_sample_list_for_fully_async() -> None:
    generate_py = None
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "examples" / "claudecode-ags" / "nl2repo" / "generate.py"
        if candidate.exists():
            generate_py = candidate
            break
        candidate = parent / "generate.py"
        if candidate.exists():
            generate_py = candidate
            break
    assert generate_py is not None
    text = generate_py.read_text(encoding="utf-8")

    assert "fan_out_sample_segments" in text
    assert "return _merge_nl2repo_samples(" in text


def test_nl2repo_generate_persists_eval_result_to_artifact_metadata() -> None:
    generate_py = None
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "examples" / "claudecode-ags" / "nl2repo" / "generate.py"
        if candidate.exists():
            generate_py = candidate
            break
        candidate = parent / "generate.py"
        if candidate.exists():
            generate_py = candidate
            break
    assert generate_py is not None
    text = generate_py.read_text(encoding="utf-8")

    eval_result_update = text.index('metadata["nl2repo_eval_result"] = eval_result')
    merge_return = text.index("return _merge_nl2repo_samples(", eval_result_update)
    normal_eval_tail = text[eval_result_update:merge_return]

    assert '(artifact_dir / "metadata.json").write_text' in normal_eval_tail


def test_append_artifact_index_writes_one_final_artifact_row(tmp_path: Path) -> None:
    sample = Sample(index=3, rollout_id=7, label="retrying")
    index_path = tmp_path / "artifacts.jsonl"
    metadata = {
        "nl2repo_run_id": "retrying-r7-s3-abc",
        "nl2repo_artifact_dir": str(tmp_path / "retrying-r7-s3-abc"),
        "nl2repo_task": "retrying",
        "nl2repo_image": "image:tag",
        "nl2repo_overlay_tar": str(tmp_path / "overlay.tar.gz"),
        "nl2repo_manifest": str(tmp_path / "manifest.json"),
    }

    _append_artifact_index(index_path, sample=sample, metadata=metadata)

    rows = [json.loads(line) for line in index_path.read_text(encoding="utf-8").splitlines()]
    assert rows == [
        {
            "artifact_dir": metadata["nl2repo_artifact_dir"],
            "image": "image:tag",
            "manifest": metadata["nl2repo_manifest"],
            "overlay_tar": metadata["nl2repo_overlay_tar"],
            "rollout_id": 7,
            "run_id": "retrying-r7-s3-abc",
            "sample_index": 3,
            "task": "retrying",
        }
    ]


def test_merge_nl2repo_samples_uses_eval_reward(monkeypatch) -> None:
    captured = {}

    def fake_fan_out_sample_segments(sample, segments, reward, tokenizer, metadata):
        captured["reward"] = reward
        captured["metadata"] = metadata
        out = Sample.from_dict(sample.to_dict())
        out.reward = reward
        out.metadata = metadata
        return [out]

    import generate as generate_mod

    monkeypatch.setattr(generate_mod, "fan_out_sample_segments", fake_fan_out_sample_segments)
    sample = Sample(index=0, label="retrying")
    segments = [object()]

    result = _merge_nl2repo_samples(
        sample,
        state=SimpleNamespace(tokenizer=object()),
        segments=segments,
        metadata={"nl2repo_run_id": "run"},
        reward=1.0,
    )

    assert captured["reward"] == 1.0
    assert result[0].reward == 1.0
