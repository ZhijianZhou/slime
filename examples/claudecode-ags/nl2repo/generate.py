from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import re
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

from examples.coding_agent_rl import sandbox as cc_sandbox
from examples.coding_agent_rl.generate import _State as CodingAgentState
from examples.coding_agent_rl.generate import sampling_overrides_for_mode
from eval import run_artifact_eval
from overlay import create_eval_overlay
from slime.agent import timeline
from slime.agent.trajectory import TokenSegment, fan_out_sample_segments
from slime.utils.types import Sample


logger = logging.getLogger(__name__)

SWE_TIME_BUDGET_SEC = int(os.environ.get("SWE_TIME_BUDGET_SEC", "1800"))
SWE_EVAL_TIMEOUT_SEC = int(os.environ.get("SWE_EVAL_TIMEOUT_SEC", "600"))
SWE_GENERATE_GUARD_SEC = int(os.environ.get("SWE_GENERATE_GUARD_SEC", "2700"))
NL2REPO_CC_PROMPT = """Read PROBLEM_STATEMENT.md and implement the requested Python project in /workspace.
Do not modify official tests. Prefer small, direct source files that satisfy the described public API.
When finished, stop.
"""


def _coerce_prompt(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        parts = []
        for message in prompt:
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                parts.append(message["content"])
        return "\n\n".join(parts)
    return ""


def _metadata(sample: Sample) -> dict[str, Any]:
    raw = sample.metadata or {}
    task = str(raw.get("task") or sample.label or "unknown")
    sample_index = sample.index if sample.index is not None else "unknown"
    return {
        "benchmark": "nl2repo",
        "task": task,
        "instance_id": str(raw.get("instance_id") or f"nl2repo__{task}__sample{sample_index}"),
        "image": str(raw.get("image") or ""),
        "workdir": str(raw.get("workdir") or "/workspace"),
        "problem_statement": str(raw.get("problem_statement") or _coerce_prompt(sample.prompt)),
        "test_commands": list(raw.get("test_commands") or []),
        "test_files": list(raw.get("test_files") or []),
        "test_case_count": int(raw.get("test_case_count") or 0),
    }


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.=-]+", "_", value.strip())[:120] or "unknown"


def _run_id_for_sample(sample: Sample, md: dict[str, Any]) -> str:
    rollout_id = sample.rollout_id if sample.rollout_id is not None else "unknown"
    index = sample.index if sample.index is not None else "unknown"
    suffix = hashlib.sha1(f"{md['instance_id']}:{rollout_id}:{index}:{time.time_ns()}".encode()).hexdigest()[:10]
    return f"{_safe_name(md['task'])}-r{rollout_id}-s{index}-{suffix}"


def _artifact_root_from_args(args: Any) -> Path:
    template = getattr(args, "save_debug_rollout_data", None)
    if template:
        try:
            return Path(str(template).format(rollout_id="0")).parent / "nl2repo_artifacts"
        except Exception:
            return Path(str(template)).parent / "nl2repo_artifacts"
    return Path(os.environ.get("NL2REPO_ROLLOUT_ARTIFACT_ROOT", tempfile.gettempdir())) / "nl2repo_artifacts"


def _artifact_index_path_from_args(args: Any) -> Path:
    return _artifact_root_from_args(args) / "artifacts.jsonl"


def _append_artifact_index(index_path: Path, *, sample: Sample, metadata: dict[str, Any]) -> None:
    index_path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "artifact_dir": str(metadata.get("nl2repo_artifact_dir") or ""),
        "image": str(metadata.get("nl2repo_image") or ""),
        "manifest": str(metadata.get("nl2repo_manifest") or ""),
        "overlay_tar": str(metadata.get("nl2repo_overlay_tar") or ""),
        "rollout_id": sample.rollout_id,
        "run_id": str(metadata.get("nl2repo_run_id") or ""),
        "sample_index": sample.index,
        "task": str(metadata.get("nl2repo_task") or ""),
    }
    with index_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


async def _archive_remote_workspace(sb, *, workdir: str, remote_tar: str = "/tmp/raw_workspace.tar.gz") -> tuple[int, str, str]:
    cmd = f"cd {workdir} && tar --exclude='.git' -czf {remote_tar} . && ls -l {remote_tar}"
    return await sb.exec(cmd, user="root", timeout=180, check=False)


async def _download_remote_file_b64(sb, remote_path: str, local_path: Path, *, max_bytes: int = 20 * 1024 * 1024) -> dict[str, Any]:
    ec, out, err = await sb.exec(f"stat -c %s {remote_path}", user="root", timeout=60, check=False)
    if ec != 0:
        raise RuntimeError(f"stat failed for {remote_path}: {err or out}")
    size = int(out.strip())
    if size > max_bytes:
        raise RuntimeError(f"remote file too large for AGS stdout download: {size} > {max_bytes}")
    ec, out, err = await sb.exec(f"base64 -w0 {remote_path}", user="root", timeout=180, check=False)
    if ec != 0:
        raise RuntimeError(f"base64 download failed for {remote_path}: {err or out}")
    data = base64.b64decode(out.strip().encode("ascii"))
    local_path.write_bytes(data)
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _extract_tar_safe(tar_path: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    base = dst.resolve()
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar.getmembers():
            target = (dst / member.name).resolve()
            if not str(target).startswith(str(base) + os.sep) and target != base:
                raise RuntimeError(f"unsafe tar member: {member.name}")
        tar.extractall(dst)


def _make_result_sample(sample: Sample, *, status: Sample.Status, metadata: dict[str, Any], response: str = "") -> Sample:
    out = Sample.from_dict(sample.to_dict())
    out.status = status
    out.response = response
    out.response_length = len(response)
    out.metadata = {**(sample.metadata or {}), **metadata}
    out.reward = 0.0
    return out


def _merge_nl2repo_samples(
    sample: Sample,
    *,
    state: CodingAgentState,
    segments: list[TokenSegment],
    metadata: dict[str, Any],
    reward: float,
) -> list[Sample]:
    if not segments:
        return [
            _make_result_sample(
                sample,
                status=Sample.Status.ABORTED,
                metadata={**metadata, "nl2repo_error": "adapter_session_empty"},
                response="adapter_session_empty",
            )
        ]

    fanned = fan_out_sample_segments(
        sample,
        segments,
        reward=reward,
        tokenizer=state.tokenizer,
        metadata=metadata,
    )
    if not fanned:
        return [
            _make_result_sample(
                sample,
                status=Sample.Status.ABORTED,
                metadata={**metadata, "nl2repo_error": "fan_out_produced_no_samples"},
                response="fan_out_produced_no_samples",
            )
        ]
    return fanned


async def generate(args, sample: Sample, sampling_params: dict[str, Any], evaluation: bool = False):
    state = CodingAgentState(args)
    md = _metadata(sample)
    if not md["image"]:
        return _make_result_sample(
            sample,
            status=Sample.Status.ABORTED,
            metadata={"nl2repo_error": "missing_image"},
            response="missing_image",
        )

    run_id = _run_id_for_sample(sample, md)
    session_id = sample.session_id or f"nl2repo-{run_id}"
    sample.session_id = session_id
    artifact_dir = _artifact_root_from_args(args) / run_id
    artifact_dir.mkdir(parents=True, exist_ok=True)
    timeline.configure(artifact_dir.parent / "rollout_timelines")
    timeline.record(session_id, "nl2repo_rollout_start", instance_id=md["instance_id"], image=md["image"])
    state.adapter.open_session(
        session_id,
        sampling_defaults=sampling_params,
        sampling_overrides=sampling_overrides_for_mode(evaluation=evaluation),
        max_context_tokens=state.max_context_len,
    )
    adapter_finished = False

    try:
        async with asyncio.timeout(SWE_GENERATE_GUARD_SEC):
            async with cc_sandbox.boot_agent_sandbox(
                md["image"],
                timeline_session_id=session_id,
                instance_id=md["instance_id"],
            ) as sb:
                sandbox_id = getattr(sb, "sandbox_id", "") or ""
                remove_tests = " && ".join(f"rm -rf {md['workdir'].rstrip('/')}/{path}" for path in md["test_files"])
                if remove_tests:
                    await sb.exec(remove_tests, user="root", timeout=60, check=False)

                claude_result = await cc_sandbox.run_claude_code(
                    sb,
                    workdir=md["workdir"],
                    session_id=session_id,
                    adapter_url=state.adapter_url,
                    time_budget_sec=SWE_TIME_BUDGET_SEC,
                    problem_statement=md["problem_statement"],
                    prompt=NL2REPO_CC_PROMPT,
                    timeline_session_id=session_id,
                    instance_id=md["instance_id"],
                )
                (artifact_dir / "claude_code_trajectory.jsonl").write_text(
                    claude_result.trajectory_jsonl or "",
                    encoding="utf-8",
                )
                raw_ec, raw_out, raw_err = await _archive_remote_workspace(sb, workdir=md["workdir"])
                workspace_listing = await sb.exec(f"cd {md['workdir']} && find . -maxdepth 3 -type f | sort", timeout=60)
                if raw_ec != 0:
                    raise RuntimeError(f"raw workspace archive failed: {raw_err or raw_out}")

                raw_tar = artifact_dir / "raw_workspace.tar.gz"
                raw_tar_info = await _download_remote_file_b64(sb, "/tmp/raw_workspace.tar.gz", raw_tar)
                raw_workspace = artifact_dir / "raw_workspace"
                _extract_tar_safe(raw_tar, raw_workspace)
                overlay = create_eval_overlay(
                    workspace_path=raw_workspace,
                    output_dir=artifact_dir,
                    task=md["task"],
                    test_files=md["test_files"],
                )

        timeline.record(session_id, "finish_session_start", instance_id=md["instance_id"])
        adapter_segments = await state.adapter.finish_session(session_id)
        adapter_finished = True
        timeline.record(
            session_id,
            "finish_session_end",
            instance_id=md["instance_id"],
            segment_count=len(adapter_segments),
        )
        metadata = {
            "nl2repo_run_id": run_id,
            "nl2repo_artifact_dir": str(artifact_dir),
            "nl2repo_adapter_segment_count": len(adapter_segments),
            "nl2repo_claude_exit_code": claude_result.exit_code,
            "nl2repo_image": md["image"],
            "nl2repo_raw_workspace_tar": str(raw_tar),
            "nl2repo_raw_workspace_tar_info": raw_tar_info,
            "nl2repo_overlay_tar": str(overlay.overlay_tar),
            "nl2repo_manifest": str(overlay.manifest_path),
            "nl2repo_task": md["task"],
            "nl2repo_test_commands": md["test_commands"],
            "nl2repo_test_files": md["test_files"],
            "nl2repo_workdir": md["workdir"],
            "nl2repo_workspace_listing": workspace_listing[1],
            "nl2repo_sandbox_id": sandbox_id,
        }
        (artifact_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        _append_artifact_index(_artifact_index_path_from_args(args), sample=sample, metadata=metadata)
        timeline.record(session_id, "nl2repo_eval_start", instance_id=md["instance_id"])
        eval_result = await run_artifact_eval(artifact_dir, timeout_sec=SWE_EVAL_TIMEOUT_SEC)
        timeline.record(
            session_id,
            "nl2repo_eval_end",
            instance_id=md["instance_id"],
            reward=float(eval_result.get("reward") or 0.0),
            test_resolved=bool(eval_result.get("test_resolved")),
            test_timed_out=bool(eval_result.get("test_timed_out")),
        )
        metadata["nl2repo_eval_result"] = eval_result
        metadata["nl2repo_reward"] = float(eval_result.get("reward") or 0.0)
        metadata["nl2repo_test_resolved"] = bool(eval_result.get("test_resolved"))
        metadata["nl2repo_test_timed_out"] = bool(eval_result.get("test_timed_out"))
        (artifact_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        return _merge_nl2repo_samples(
            metadata=metadata,
            sample=sample,
            segments=adapter_segments,
            state=state,
            reward=float(eval_result.get("reward") or 0.0),
        )
    except Exception as exc:
        logger.exception("[nl2repo] rollout failed")
        if not adapter_finished:
            try:
                await state.adapter.finish_session(session_id)
            except Exception:
                logger.exception("[nl2repo] adapter finish_session cleanup failed")
        metadata = {
            "nl2repo_run_id": run_id,
            "nl2repo_artifact_dir": str(artifact_dir),
            "nl2repo_error": f"{type(exc).__name__}: {exc}",
        }
        (artifact_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        return _make_result_sample(sample, status=Sample.Status.ABORTED, metadata=metadata, response=str(exc))
