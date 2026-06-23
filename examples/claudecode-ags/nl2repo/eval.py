from __future__ import annotations

import argparse
import asyncio
import json
import shlex
import sys
import time
from pathlib import Path
from typing import Any

for parent in Path(__file__).resolve().parents:
    if (parent / "examples" / "coding_agent_rl" / "sandbox.py").exists():
        sys.path.insert(0, str(parent))
        break

from dataset import DEFAULT_IMAGE, DEFAULT_WORKDIR
from examples.coding_agent_rl import sandbox as agent_sandbox


DEFAULT_RETRYING_TEST_COMMANDS = [
    "pip install -e .",
    "pytest --continue-on-collection-errors test_retrying.py",
]
REMOTE_OVERLAY_TAR = "/tmp/nl2repo_eval_overlay.tar.gz"


def _tail_text(value: str, limit: int = 5000) -> str:
    text = value or ""
    if len(text) <= limit:
        return text
    return text[-limit:]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_manifest(artifact_dir: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    manifest_path = metadata.get("nl2repo_manifest")
    if manifest_path and Path(str(manifest_path)).exists():
        return _load_json(Path(str(manifest_path)))
    fallback = artifact_dir / "manifest.json"
    if fallback.exists():
        return _load_json(fallback)
    return {}


def _artifact_task(artifact_dir: Path, metadata: dict[str, Any], manifest: dict[str, Any]) -> str:
    value = metadata.get("nl2repo_task") or manifest.get("task") or artifact_dir.name.split("-r", 1)[0]
    return str(value or "unknown")


def _artifact_image(task: str, metadata: dict[str, Any]) -> str:
    image = str(metadata.get("nl2repo_image") or metadata.get("image") or "")
    if image:
        return image
    if task == "retrying":
        return DEFAULT_IMAGE
    raise ValueError(f"missing nl2repo_image for task {task!r}")


def _artifact_workdir(metadata: dict[str, Any]) -> str:
    return str(metadata.get("nl2repo_workdir") or metadata.get("workdir") or DEFAULT_WORKDIR)


def _artifact_test_commands(task: str, metadata: dict[str, Any]) -> list[str]:
    commands = metadata.get("nl2repo_test_commands") or metadata.get("test_commands") or []
    if commands:
        return [str(cmd) for cmd in commands if str(cmd).strip()]
    if task == "retrying":
        return list(DEFAULT_RETRYING_TEST_COMMANDS)
    raise ValueError(f"missing nl2repo_test_commands for task {task!r}")


def _artifact_overlay(artifact_dir: Path, metadata: dict[str, Any]) -> Path:
    raw = metadata.get("nl2repo_overlay_tar") or metadata.get("eval_overlay_tar")
    overlay = Path(str(raw)) if raw else artifact_dir / "eval_overlay.tar.gz"
    if not overlay.exists():
        raise FileNotFoundError(f"eval overlay not found: {overlay}")
    return overlay


def _eval_command(test_commands: list[str]) -> str:
    return "\n".join(cmd.strip() for cmd in test_commands if cmd.strip())


def _load_rollout_samples(path: Path | str) -> list[dict[str, Any]]:
    import torch

    data = torch.load(Path(path), map_location="cpu")
    samples = data.get("samples") if isinstance(data, dict) else None
    if not isinstance(samples, list):
        raise ValueError(f"rollout data has no samples list: {path}")
    return [sample for sample in samples if isinstance(sample, dict)]


def _artifact_dirs_from_rollout_data(paths: list[Path | str]) -> list[Path]:
    selected: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        for sample in _load_rollout_samples(path):
            metadata = sample.get("metadata") or {}
            if not isinstance(metadata, dict):
                continue
            raw = metadata.get("nl2repo_artifact_dir")
            if not raw:
                continue
            artifact = Path(str(raw))
            if artifact in seen:
                continue
            seen.add(artifact)
            selected.append(artifact)
    return selected


def _artifact_dirs_from_index(paths: list[Path | str]) -> list[Path]:
    selected: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        index_path = Path(path)
        if not index_path.exists():
            continue
        for line in index_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            raw = row.get("artifact_dir") if isinstance(row, dict) else None
            if not raw:
                continue
            artifact = Path(str(raw))
            if artifact in seen:
                continue
            seen.add(artifact)
            selected.append(artifact)
    return selected


async def _apply_overlay(ev, *, overlay_tar: Path, workdir: str) -> None:
    quoted_workdir = shlex.quote(workdir)
    quoted_remote = shlex.quote(REMOTE_OVERLAY_TAR)
    await ev.exec(f"mkdir -p {quoted_workdir}", user="root", check=True, timeout=60)
    await ev.write_file(REMOTE_OVERLAY_TAR, overlay_tar, user="root")
    await ev.exec(
        f"tar -xzf {quoted_remote} -C {quoted_workdir} && chmod -R a+rwX {quoted_workdir}",
        user="root",
        check=True,
        timeout=180,
    )


async def run_artifact_eval(
    artifact_dir: Path | str,
    *,
    timeout_sec: int,
) -> dict[str, Any]:
    artifact = Path(artifact_dir)
    started = time.monotonic()
    result: dict[str, Any] = {
        "artifact_dir": str(artifact),
        "reward": 0.0,
        "test_resolved": False,
        "test_timed_out": False,
    }

    try:
        metadata_path = artifact / "metadata.json"
        metadata = _load_json(metadata_path)
        manifest = _load_manifest(artifact, metadata)
        task = _artifact_task(artifact, metadata, manifest)
        image = _artifact_image(task, metadata)
        workdir = _artifact_workdir(metadata)
        test_commands = _artifact_test_commands(task, metadata)
        overlay_tar = _artifact_overlay(artifact, metadata)
        command = _eval_command(test_commands)
        result.update(
            {
                "image": image,
                "overlay_tar": str(overlay_tar),
                "task": task,
                "test_command": command,
                "workdir": workdir,
            }
        )

        async with agent_sandbox.make_sandbox(image) as ev:
            result["sandbox_id"] = getattr(ev, "sandbox_id", "") or ""
            await _apply_overlay(ev, overlay_tar=overlay_tar, workdir=workdir)
            eval_t0 = time.monotonic()
            async with asyncio.timeout(timeout_sec + 30):
                reward, solved, stdout, stderr = await agent_sandbox._run_eval_cmd(
                    ev,
                    workdir,
                    command,
                    timeout_sec,
                    language="python",
                    run_user="root",
                )
            result["eval_elapsed_sec"] = time.monotonic() - eval_t0
            result["reward"] = float(reward)
            result["test_resolved"] = bool(solved)
            result["test_stdout_tail"] = _tail_text(stdout)
            result["test_stderr_tail"] = _tail_text(stderr)
    except asyncio.TimeoutError as exc:
        result["test_timed_out"] = True
        result["test_error"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        result["test_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        result["elapsed_sec"] = time.monotonic() - started
        (artifact / "eval_result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def iter_artifact_dirs(
    root: Path | str,
    *,
    artifact_index_paths: list[Path | str] | None = None,
    rollout_data_paths: list[Path | str] | None = None,
) -> list[Path]:
    if artifact_index_paths:
        return _artifact_dirs_from_index(artifact_index_paths)
    if rollout_data_paths:
        return _artifact_dirs_from_rollout_data(rollout_data_paths)

    base = Path(root)
    if (base / "metadata.json").exists():
        return [base]
    default_index = base / "artifacts.jsonl"
    if default_index.exists():
        return _artifact_dirs_from_index([default_index])
    return sorted(path for path in base.iterdir() if path.is_dir() and (path / "metadata.json").exists())


async def run_many(
    root: Path | str,
    *,
    timeout_sec: int,
    artifact_index_paths: list[Path | str] | None = None,
    rollout_data_paths: list[Path | str] | None = None,
) -> list[dict[str, Any]]:
    results = []
    for artifact in iter_artifact_dirs(
        root,
        artifact_index_paths=artifact_index_paths,
        rollout_data_paths=rollout_data_paths,
    ):
        result = await run_artifact_eval(artifact, timeout_sec=timeout_sec)
        print(json.dumps(result, sort_keys=True), flush=True)
        results.append(result)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir")
    parser.add_argument("--artifacts-root")
    parser.add_argument("--artifact-index", action="append", default=[])
    parser.add_argument("--rollout-data", action="append", default=[])
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    target = args.artifact_dir or args.artifacts_root
    if not target:
        parser.error("one of --artifact-dir or --artifacts-root is required")
    asyncio.run(
        run_many(
            target,
            timeout_sec=args.timeout,
            artifact_index_paths=args.artifact_index,
            rollout_data_paths=args.rollout_data,
        )
    )


if __name__ == "__main__":
    main()
