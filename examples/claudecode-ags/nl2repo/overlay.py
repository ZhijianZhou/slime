from __future__ import annotations

import hashlib
import json
import tarfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


PACKAGE_FILE_NAMES = {
    "setup.py",
    "pyproject.toml",
    "setup.cfg",
    "requirements.txt",
    "requirements-dev.txt",
    "requirements-test.txt",
    "tox.ini",
    "pytest.ini",
    "poetry.lock",
    "Pipfile",
    "Pipfile.lock",
    "environment.yml",
    "conda-env.yaml",
    "manifest.in",
    "MANIFEST.in",
}

EXCLUDED_DIR_NAMES = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    ".venv",
    "venv",
    "dist",
    "build",
}

RUNTIME_ARTIFACT_FILE_NAMES = {
    ".cagent_done",
    ".cagent_run.sh",
    "PROBLEM_STATEMENT.md",
    "__cagent_eval__.sh",
    "__cagent_patch__.diff",
    "__cagent_pre__.sh",
    "claude_code_trajectory.jsonl",
}


@dataclass(frozen=True)
class OverlayResult:
    overlay_tar: Path
    manifest_path: Path


def create_eval_overlay(
    *,
    workspace_path: Path | str,
    output_dir: Path | str,
    task: str,
    test_files: Iterable[str],
    max_single_file_bytes: int = 50 * 1024 * 1024,
) -> OverlayResult:
    workspace = Path(workspace_path)
    output = Path(output_dir)
    if not workspace.is_dir():
        raise FileNotFoundError(f"workspace does not exist: {workspace}")
    output.mkdir(parents=True, exist_ok=True)

    official_tests = {_normalize_rel_path(path) for path in test_files}
    included: list[dict[str, object]] = []
    excluded: list[dict[str, object]] = []
    overlay_tar = output / "eval_overlay.tar.gz"
    manifest_path = output / "manifest.json"

    with tarfile.open(overlay_tar, "w:gz") as tar:
        for path in sorted(workspace.rglob("*")):
            rel = path.relative_to(workspace).as_posix()
            if not rel:
                continue

            excluded_dir = _excluded_dir(rel)
            if excluded_dir:
                _record_exclusion(excluded, excluded_dir, "excluded_dir")
                continue
            if path.is_dir():
                continue

            reason = _exclusion_reason(rel, path, official_tests, max_single_file_bytes)
            if reason:
                _record_exclusion(excluded, rel, reason)
                continue

            size = path.stat().st_size
            file_hash = _sha256(path)
            tar.add(path, arcname=rel, recursive=False)
            included.append({"path": rel, "size": size, "sha256": file_hash})

    manifest = {
        "task": task,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "overlay_tar": overlay_tar.name,
        "files": included,
        "excluded": excluded,
        "total_files": len(included),
        "total_bytes": sum(int(item["size"]) for item in included),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return OverlayResult(overlay_tar=overlay_tar, manifest_path=manifest_path)


def _normalize_rel_path(path: str) -> str:
    return Path(path).as_posix().strip("/")


def _excluded_dir(rel_path: str) -> str | None:
    parts = rel_path.split("/")
    for index, part in enumerate(parts):
        if part in EXCLUDED_DIR_NAMES or part.endswith(".egg-info"):
            return "/".join(parts[: index + 1]) + "/"
    return None


def _exclusion_reason(
    rel_path: str,
    path: Path,
    official_tests: set[str],
    max_single_file_bytes: int,
) -> str:
    if rel_path in official_tests or any(rel_path.startswith(test_path.rstrip("/") + "/") for test_path in official_tests):
        return "official_test"
    if path.name in RUNTIME_ARTIFACT_FILE_NAMES:
        return "runtime_artifact"
    if path.name in PACKAGE_FILE_NAMES:
        return "package_file"
    if path.stat().st_size > max_single_file_bytes:
        return "file_too_large"
    return ""


def _record_exclusion(excluded: list[dict[str, object]], path: str, reason: str) -> None:
    item = {"path": path, "reason": reason}
    if item not in excluded:
        excluded.append(item)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
