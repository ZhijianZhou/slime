from __future__ import annotations

import hashlib
import json
import sys
import tarfile
from pathlib import Path

for parent in Path(__file__).resolve().parents:
    example_dir = parent / "examples" / "claudecode-ags" / "nl2repo"
    if example_dir.exists():
        sys.path.insert(0, str(example_dir))
        break

from overlay import create_eval_overlay


def test_create_eval_overlay_excludes_tests_packages_and_cache_without_mutating_raw_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "retrying.py").write_text("VALUE = 1\n", encoding="utf-8")
    (workspace / "test_retrying.py").write_text("from retrying import *\n", encoding="utf-8")
    (workspace / "setup.py").write_text("from setuptools import setup\n", encoding="utf-8")
    (workspace / "requirements.txt").write_text("six\n", encoding="utf-8")
    cache_dir = workspace / "__pycache__"
    cache_dir.mkdir()
    (cache_dir / "retrying.cpython-310.pyc").write_bytes(b"cache")

    result = create_eval_overlay(
        workspace_path=workspace,
        output_dir=tmp_path / "out",
        task="retrying",
        test_files=["test_retrying.py"],
    )

    assert (workspace / "test_retrying.py").exists()
    assert (workspace / "setup.py").exists()
    assert (workspace / "requirements.txt").exists()
    assert (cache_dir / "retrying.cpython-310.pyc").exists()

    with tarfile.open(result.overlay_tar, "r:gz") as tar:
        members = sorted(member.name for member in tar.getmembers() if member.isfile())
    assert members == ["retrying.py"]

    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["task"] == "retrying"
    assert manifest["total_files"] == 1
    assert manifest["total_bytes"] == len("VALUE = 1\n".encode())
    assert manifest["files"] == [
        {
            "path": "retrying.py",
            "size": len("VALUE = 1\n".encode()),
            "sha256": hashlib.sha256(b"VALUE = 1\n").hexdigest(),
        }
    ]
    excluded = {(item["path"], item["reason"]) for item in manifest["excluded"]}
    assert ("test_retrying.py", "official_test") in excluded
    assert ("setup.py", "package_file") in excluded
    assert ("requirements.txt", "package_file") in excluded
    assert ("__pycache__/", "excluded_dir") in excluded


def test_create_eval_overlay_excludes_large_files_when_limit_is_set(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "retrying.py").write_text("VALUE = 1\n", encoding="utf-8")
    (workspace / "large.bin").write_bytes(b"x" * 20)

    result = create_eval_overlay(
        workspace_path=workspace,
        output_dir=tmp_path / "out",
        task="retrying",
        test_files=[],
        max_single_file_bytes=12,
    )

    with tarfile.open(result.overlay_tar, "r:gz") as tar:
        members = sorted(member.name for member in tar.getmembers() if member.isfile())
    assert members == ["retrying.py"]

    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    excluded = {(item["path"], item["reason"]) for item in manifest["excluded"]}
    assert ("large.bin", "file_too_large") in excluded
