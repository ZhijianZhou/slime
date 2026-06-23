from __future__ import annotations

import asyncio
import importlib
import json
import sys
import tarfile
from pathlib import Path

for parent in Path(__file__).resolve().parents:
    example_dir = parent / "examples" / "claudecode-ags" / "nl2repo"
    if example_dir.exists():
        sys.path.insert(0, str(example_dir))
        break


def _load_example_module(name: str):
    return importlib.import_module(name)


def test_create_eval_overlay_excludes_runtime_artifacts(tmp_path: Path) -> None:
    overlay_mod = _load_example_module("overlay")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "retrying.py").write_text("VALUE = 1\n", encoding="utf-8")
    (workspace / "PROBLEM_STATEMENT.md").write_text("problem\n", encoding="utf-8")
    (workspace / "claude_code_trajectory.jsonl").write_text("{}\n", encoding="utf-8")
    (workspace / ".cagent_run.sh").write_text("echo run\n", encoding="utf-8")
    (workspace / ".cagent_done").write_text("0\n", encoding="utf-8")

    result = overlay_mod.create_eval_overlay(
        workspace_path=workspace,
        output_dir=tmp_path / "out",
        task="retrying",
        test_files=[],
    )

    with tarfile.open(result.overlay_tar, "r:gz") as tar:
        members = sorted(member.name for member in tar.getmembers() if member.isfile())

    assert members == ["retrying.py"]
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    excluded = {(item["path"], item["reason"]) for item in manifest["excluded"]}
    assert ("PROBLEM_STATEMENT.md", "runtime_artifact") in excluded
    assert ("claude_code_trajectory.jsonl", "runtime_artifact") in excluded
    assert (".cagent_run.sh", "runtime_artifact") in excluded
    assert (".cagent_done", "runtime_artifact") in excluded


def test_run_artifact_eval_uses_fresh_sandbox_and_writes_result(tmp_path: Path, monkeypatch) -> None:
    eval_mod = _load_example_module("eval")
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    overlay_tar = artifact / "eval_overlay.tar.gz"
    with tarfile.open(overlay_tar, "w:gz") as tar:
        source = tmp_path / "retrying.py"
        source.write_text("VALUE = 1\n", encoding="utf-8")
        tar.add(source, arcname="retrying.py")
    metadata = {
        "nl2repo_image": "registry/nl2repo:retrying-1.0",
        "nl2repo_workdir": "/workspace",
        "nl2repo_overlay_tar": str(overlay_tar),
        "nl2repo_test_commands": [
            "pip install -e .",
            "pytest --continue-on-collection-errors test_retrying.py",
        ],
    }
    (artifact / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    class FakeSandbox:
        sandbox_id = "fresh-eval-sandbox"

        def __init__(self, image: str) -> None:
            self.image = image
            self.exec_calls: list[tuple[str, str]] = []
            self.write_calls: list[tuple[str, object, str]] = []
            self.closed = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            self.closed = True

        async def exec(self, cmd, *, user="root", env=None, timeout=120, check=False):
            self.exec_calls.append((cmd, user))
            return 0, "", ""

        async def write_file(self, sandbox_path, content, *, user="root"):
            self.write_calls.append((sandbox_path, content, user))

    fake = FakeSandbox("registry/nl2repo:retrying-1.0")
    monkeypatch.setattr(eval_mod.agent_sandbox, "make_sandbox", lambda image: fake)

    async def fake_run_eval_cmd(ev, workdir, cmd, timeout, *, language="", run_user="agent"):
        assert ev is fake
        assert workdir == "/workspace"
        assert cmd == "pip install -e .\npytest --continue-on-collection-errors test_retrying.py"
        assert timeout == 600
        assert run_user == "root"
        return 1.0, True, "2 passed", ""

    monkeypatch.setattr(eval_mod.agent_sandbox, "_run_eval_cmd", fake_run_eval_cmd)

    result = asyncio.run(eval_mod.run_artifact_eval(artifact, timeout_sec=600))

    assert fake.image == "registry/nl2repo:retrying-1.0"
    assert fake.closed is True
    assert fake.write_calls == [("/tmp/nl2repo_eval_overlay.tar.gz", overlay_tar, "root")]
    assert any("tar -xzf /tmp/nl2repo_eval_overlay.tar.gz -C /workspace" in cmd for cmd, _ in fake.exec_calls)
    assert result["test_resolved"] is True
    assert result["reward"] == 1.0
    assert result["test_stdout_tail"] == "2 passed"
    written = json.loads((artifact / "eval_result.json").read_text(encoding="utf-8"))
    assert written["sandbox_id"] == "fresh-eval-sandbox"


def test_iter_artifact_dirs_uses_rollout_data_final_artifacts(tmp_path: Path, monkeypatch) -> None:
    eval_mod = _load_example_module("eval")
    artifacts_root = tmp_path / "artifacts"
    artifacts_root.mkdir()
    first = artifacts_root / "retrying-runknown-s0-first"
    second = artifacts_root / "retrying-runknown-s1-second"
    extra_segment = artifacts_root / "retrying-runknown-s10-extra"
    for artifact in (first, second, extra_segment):
        artifact.mkdir()
        (artifact / "metadata.json").write_text(json.dumps({"nl2repo_run_id": artifact.name}), encoding="utf-8")
    rollout_dump = tmp_path / "rollout_0.pt"
    rollout_dump.write_bytes(b"not a real torch file")

    monkeypatch.setattr(
        eval_mod,
        "_load_rollout_samples",
        lambda path: [
            {"metadata": {"nl2repo_artifact_dir": str(first)}},
            {"metadata": {"nl2repo_artifact_dir": str(first)}},
            {"metadata": {"nl2repo_artifact_dir": str(second)}},
        ],
    )

    selected = eval_mod.iter_artifact_dirs(artifacts_root, rollout_data_paths=[rollout_dump])

    assert selected == [first, second]


def test_iter_artifact_dirs_prefers_artifact_index(tmp_path: Path) -> None:
    eval_mod = _load_example_module("eval")
    artifacts_root = tmp_path / "artifacts"
    artifacts_root.mkdir()
    first = artifacts_root / "retrying-runknown-s0-first"
    second = artifacts_root / "retrying-runknown-s1-second"
    extra_segment = artifacts_root / "retrying-runknown-s10-extra"
    for artifact in (first, second, extra_segment):
        artifact.mkdir()
        (artifact / "metadata.json").write_text(json.dumps({"nl2repo_run_id": artifact.name}), encoding="utf-8")
    index = artifacts_root / "artifacts.jsonl"
    index.write_text(
        "\n".join(
            [
                json.dumps({"artifact_dir": str(first)}),
                json.dumps({"artifact_dir": str(first)}),
                json.dumps({"artifact_dir": str(second)}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    selected = eval_mod.iter_artifact_dirs(artifacts_root, artifact_index_paths=[index])

    assert selected == [first, second]
