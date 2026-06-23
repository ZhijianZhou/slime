"""Coding-Agent RL: per-sample generate() function for slime.

Wire-up:

    --custom-generate-function-path examples.coding_agent_rl.generate.generate

``generate()`` is intentionally a small four-stage orchestrator:

    1. ``sandbox.run_claude_code`` prepares the agent sandbox and runs claude-code.
    2. ``sandbox.git_diff`` captures the model-produced patch.
    3. ``sandbox.evaluate`` scores that patch in a second clean sandbox.
    4. ``_merge_samples`` combines reward + adapter ``TokenSegment``s,
       delegating segment-to-``Sample`` fan-out to ``slime.agent.trajectory``.

All sandbox-side details live in ``sandbox.py``; the LLM plumbing
(Anthropic <-> SGLang /generate, token capture, 3-kind segment split) uses
``slime.agent.adapters.AnthropicAdapter``.

Dataset row ``metadata`` schema::

    image:             str        # sandbox image
    workdir:           str        # repo path inside the sandbox
    problem_statement: str        # issue body (falls back to sample.prompt)
    language:          str|None   # optional repo language for package mirror routing
    swepro:            dict|None  # SWE-bench Pro test harness (preferred)
    eval_cmd:          str|None   # last-resort: shell command (exit 0 = solved)

Also accepted (sweb-style rows): ``metadata.remote_env_info.f2p_script`` —
a self-contained Python test file ending in ``sys.exit(pytest.main(...))``.
When ``eval_cmd`` is absent, ``_metadata`` wraps this script into a base64
materialize-and-run shell command so the existing eval path stays unchanged.

Env knobs (set in run.sh):

    SWE_HOST_NODE_TARBALL    host path to a Node 22 tarball (REQUIRED)
    SWE_HOST_CC_TARBALL      host path to the Claude Code npm tarball (REQUIRED)
    SWE_TIME_BUDGET_SEC      1800  per agent run, wallclock
    SWE_EVAL_TIMEOUT_SEC     600   per eval test execution
    SHIM_BIND_HOST           0.0.0.0
    SHIM_PORT                18001
    SLIME_ADAPTER_PUBLIC_URL full public adapter URL, e.g. http://alb-dns (preferred for ALB)
    SLIME_HEAD_HOST          public host the sandboxes use to reach the adapter (REQUIRED)
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib.util
import json
import logging
import os
import re
import secrets
import time
import traceback
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from slime.agent.adapters import AnthropicAdapter
from slime.agent import timeline
from slime.agent.trajectory import TokenSegment, fan_out_sample_segments
from slime.utils.metric_utils import compute_rollout_step
from slime.utils.misc import SingletonMeta
from slime.utils.processing_utils import load_tokenizer
from slime.utils.types import Sample

from . import sandbox
from .swebench_eval import swebench_metadata_from_mapping
from .aiohttp_threaded import run_app_in_thread

logger = logging.getLogger(__name__)


SWE_TIME_BUDGET_SEC = int(os.environ.get("SWE_TIME_BUDGET_SEC", "1800"))
SWE_EVAL_TIMEOUT_SEC = int(os.environ.get("SWE_EVAL_TIMEOUT_SEC", "600"))
# Wall-clock guard for the entire generate() call. Defaults to
# SWE_TIME_BUDGET_SEC + SWE_EVAL_TIMEOUT_SEC + 180 (buffer for sandbox boot,
# diff capture, etc). When exceeded, the in-flight sample is aborted with
# reason `wall_clock_timeout` and the rest of the rollout continues -- this
# isolates a single hung trajectory (e.g. stuck in sandbox.evaluate) so it
# does not kill the whole training step.
SWE_GENERATE_GUARD_SEC = int(os.environ.get("SWE_GENERATE_GUARD_SEC", "0") or 0) or (
    SWE_TIME_BUDGET_SEC + SWE_EVAL_TIMEOUT_SEC + 180
)
SHIM_BIND_HOST = os.environ.get("SHIM_BIND_HOST", "0.0.0.0")
SHIM_PORT = int(os.environ.get("SHIM_PORT", "18001"))
SLIME_AGENT_DOUBLE_POOL = os.environ.get("SLIME_AGENT_DOUBLE_POOL", "").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}

_POOL_SEMAPHORES: dict[str, tuple[int, asyncio.Semaphore]] = {}


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return default if raw is None or raw == "" else float(raw)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return default if raw is None or raw == "" else int(raw)


def _default_rollout_concurrency(args) -> int:
    engines = max(1, int(getattr(args, "rollout_num_gpus", 1)) // max(1, int(getattr(args, "rollout_num_gpus_per_engine", 1))))
    return max(1, int(getattr(args, "sglang_server_concurrency", 1)) * engines)


def _pool_semaphore(name: str, limit: int) -> asyncio.Semaphore | None:
    if not SLIME_AGENT_DOUBLE_POOL or limit <= 0:
        return None
    existing = _POOL_SEMAPHORES.get(name)
    if existing is None or existing[0] != limit:
        existing = (limit, asyncio.Semaphore(limit))
        _POOL_SEMAPHORES[name] = existing
    return existing[1]


def _agent_rollout_semaphore(args) -> asyncio.Semaphore | None:
    limit = _env_int("SWE_AGENT_ROLLOUT_CONCURRENCY", _default_rollout_concurrency(args))
    return _pool_semaphore("rollout", limit)


def _agent_eval_semaphore(args) -> asyncio.Semaphore | None:
    limit = _env_int("SWE_AGENT_EVAL_CONCURRENCY", _default_rollout_concurrency(args))
    return _pool_semaphore("eval", limit)


@asynccontextmanager
async def _maybe_acquire(sem: asyncio.Semaphore | None):
    if sem is None:
        yield
        return
    async with sem:
        yield


def sampling_overrides_for_mode(*, evaluation: bool) -> dict[str, Any]:
    """Authoritative coding-agent sampling profile.

    Claude Code can omit or hard-code sampling knobs. Keep the train/eval
    recipes on the rollout side and apply them after request-body parameters.
    """
    prefix = "SWE_EVAL" if evaluation else "SWE_TRAIN"
    return {
        "temperature": _env_float(f"{prefix}_TEMPERATURE", 0.6 if evaluation else 1.0),
        "top_p": _env_float(f"{prefix}_TOP_P", 0.95 if evaluation else 1.0),
        "top_k": _env_int(f"{prefix}_TOP_K", 20 if evaluation else -1),
    }


def _public_adapter_url(port: int) -> str:
    public_url = os.environ.get("SLIME_ADAPTER_PUBLIC_URL", "").strip().rstrip("/")
    if public_url:
        return public_url
    public_host = os.environ.get("SLIME_HEAD_HOST")
    if not public_host:
        raise RuntimeError(
            "SLIME_HEAD_HOST is not set. Export it to the host IP that "
            "sandboxes can reach for reverse-connection to the Anthropic adapter. "
            "When using ALB, prefer SLIME_ADAPTER_PUBLIC_URL=http://<alb-dns>. "
            "Without a reachable adapter URL the sandbox cannot dial back and "
            "the rollout will silently abort."
        )
    return f"http://{public_host}:{port}"


# ---------------------------------------------------------------------------
# Singleton: tokenizer + in-process Anthropic adapter + reducer
# ---------------------------------------------------------------------------
class _State(metaclass=SingletonMeta):
    def __init__(self, args) -> None:
        self.tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
        self.max_context_len = int(getattr(args, "rollout_max_context_len", 0) or 0)
        self.tool_parser = getattr(args, "sglang_tool_call_parser", None) or None
        self.reasoning_parser = getattr(args, "sglang_reasoning_parser", None) or None
        sglang_url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}"
        self.adapter = AnthropicAdapter(
            tokenizer=self.tokenizer,
            sglang_url=sglang_url,
            tool_parser=self.tool_parser,
            reasoning_parser=self.reasoning_parser,
        )
        # handler_cancellation=True so a client disconnect cancels the handler
        # coroutine, arming the fire-and-forget /abort_request inside the
        # adapter. Without it a cancelled client leaves an inflight sglang
        # /generate that races with the next release_memory_occupation and
        # trips sglang's "server is idle" assertion.
        self.app_handle = run_app_in_thread(
            self.adapter.app,
            host=SHIM_BIND_HOST,
            port=SHIM_PORT,
            thread_name="anthropic-adapter",
            runner_kwargs={"handler_cancellation": True},
        )
        self.adapter_url = _public_adapter_url(self.app_handle.port)
        logger.info(
            "[coding_agent_rl] tokenizer=%s adapter=%s max_context_len=%s tool_parser=%s reasoning_parser=%s",
            args.hf_checkpoint,
            self.adapter_url,
            self.max_context_len,
            self.tool_parser,
            self.reasoning_parser,
        )


# ---------------------------------------------------------------------------
# Trajectory -> Sample conversion
# adapter.finish_session() returns TokenSegments. One trajectory yields >=1
# segments because the agent may compact + reset mid-run; trajectory.py handles
# the mechanical segment -> Sample fan-out.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RewardResult:
    reward: float
    is_solved: bool
    applied_cleanly: bool
    details: dict[str, Any] | None = None


def _start_session(
    state: _State,
    sample: Sample,
    md: dict[str, Any],
    sampling_params: dict[str, Any],
    *,
    evaluation: bool = False,
) -> str:
    # claude-code inside the sandbox dials back to the adapter with this
    # session_id (passed as the Bearer token) so its turns are grouped under
    # one chain history. Build from (instance_id, index, group_index) when
    # possible; fall back to random hex if either index is missing.
    if sample.session_id:
        session_id = sample.session_id
    elif sample.index is not None and sample.group_index is not None:
        session_id = f"cagent-{md['instance_id']}-{sample.index}-{sample.group_index}"
    else:
        session_id = f"cagent-{md['instance_id']}-{secrets.token_hex(8)}"
    sample.session_id = session_id
    state.adapter.open_session(
        session_id,
        sampling_defaults=sampling_params,
        sampling_overrides=sampling_overrides_for_mode(evaluation=evaluation),
        max_context_tokens=state.max_context_len,
    )
    return session_id


def _merge_samples(
    *,
    sample: Sample,
    state: _State,
    segments: list[TokenSegment],
    reward_result: RewardResult,
    elapsed_sec: float,
    instance_id: str,
    claude_details: dict[str, Any] | None = None,
):
    if not segments:
        return _abort_result(sample, "adapter_session_empty", claude_details=claude_details)

    trajectory_metadata = {
        **(sample.metadata or {}),
        "instance_id": instance_id,
        "is_solved": reward_result.is_solved,
        "applied_cleanly": reward_result.applied_cleanly,
        "elapsed_sec": elapsed_sec,
    }
    if reward_result.details:
        trajectory_metadata.update(reward_result.details)
    if claude_details:
        trajectory_metadata.update(claude_details)

    # All K samples share rollout_id so the loss reducer counts this
    # trajectory once.
    fanned = fan_out_sample_segments(
        sample,
        segments,
        reward_result.reward,
        state.tokenizer,
        metadata=trajectory_metadata,
    )
    if not fanned:
        raise ValueError("fan-out produced no samples")

    logger.info(
        "[coding_agent_rl] %s: reward=%.2f solved=%s applied=%s elapsed=%.1fs segments=%d",
        instance_id,
        reward_result.reward,
        reward_result.is_solved,
        reward_result.applied_cleanly,
        elapsed_sec,
        len(fanned),
    )
    return fanned


# ---------------------------------------------------------------------------
# Main per-sample agent function
#
# The four calls inside the timeout are the high-level rollout recipe:
# run_claude_code -> git_diff -> sandbox.evaluate -> merge_samples.
# ---------------------------------------------------------------------------
async def _generate_double_pool(
    args,
    sample: Sample,
    sampling_params: dict[str, Any],
    evaluation: bool = False,
    rollout_context_id: Any | None = None,
):
    state = _State(args)
    md = _metadata(sample)
    if not md["image"] or not md["workdir"]:
        return _abort_result(sample, "missing_image_or_workdir")

    instance_id = md["instance_id"]
    session_id = ""
    claude_details: dict[str, Any] | None = None
    reward_details: dict[str, Any] = {}
    sandbox_id = ""
    diff_text = ""
    segments: list[TokenSegment] = []
    t0 = time.time()

    try:
        async with _maybe_acquire(_agent_rollout_semaphore(args)):
            session_id = _start_session(state, sample, md, sampling_params, evaluation=evaluation)
            timeline.configure(_timeline_root_from_args(args))
            timeline.record(session_id, "rollout_start", instance_id=instance_id, evaluation=evaluation)
            t0 = time.time()

            async with asyncio.timeout(SWE_GENERATE_GUARD_SEC):
                timeline.record(session_id, "sandbox_boot_start", instance_id=instance_id, image=md["image"])
                async with sandbox.boot_agent_sandbox(
                    md["image"],
                    timeline_session_id=session_id,
                    instance_id=instance_id,
                ) as sb:
                    sandbox_id = getattr(sb, "sandbox_id", "") or ""
                    setattr(sb, "timeline_session_id", session_id)
                    timeline.record(
                        session_id,
                        "sandbox_boot_end",
                        instance_id=instance_id,
                        sandbox_id=sandbox_id,
                        image=md["image"],
                    )
                    timeline.record(session_id, "workspace_init_start", instance_id=instance_id, sandbox_id=sandbox_id)
                    initialized = await sandbox.initialize_swe_workspace(
                        sb,
                        workdir=md["workdir"],
                        swepro=md["swepro"],
                        pre_commands=md["pre_commands"],
                        swe_smith_bug_patch=md["swe_smith_bug_patch"],
                        swebench=md["swebench"],
                        timeline_session_id=session_id,
                        instance_id=instance_id,
                        phase="workspace",
                    )
                    timeline.record(
                        session_id,
                        "workspace_init_end",
                        instance_id=instance_id,
                        sandbox_id=sandbox_id,
                        initialized=bool(initialized),
                    )
                    if not initialized:
                        return _abort_result(sample, "workspace_init_failed")

                    timeline.record(session_id, "claude_run_start", instance_id=instance_id, sandbox_id=sandbox_id)
                    claude_result = await sandbox.run_claude_code(
                        sb,
                        workdir=md["workdir"],
                        session_id=session_id,
                        adapter_url=state.adapter_url,
                        time_budget_sec=SWE_TIME_BUDGET_SEC,
                        problem_statement=md["problem_statement"],
                        swepro=md["swepro"],
                        pre_commands=md["pre_commands"],
                        swe_smith_bug_patch=md["swe_smith_bug_patch"],
                        swebench=md["swebench"],
                        timeline_session_id=session_id,
                        instance_id=instance_id,
                    )
                    timeline.record(
                        session_id,
                        "claude_run_end",
                        instance_id=instance_id,
                        sandbox_id=sandbox_id,
                        claude_exit_code=claude_result.exit_code,
                    )
                    claude_details = _persist_claude_diagnostic(
                        args=args,
                        instance_id=instance_id,
                        session_id=session_id,
                        sandbox_id=sandbox_id,
                        claude_result=claude_result,
                    )
                    timeline.record(session_id, "git_diff_start", instance_id=instance_id, sandbox_id=sandbox_id)
                    diff_text = await sandbox.git_diff(sb, md["workdir"])
                    patch_details = _persist_model_patch(
                        args=args,
                        instance_id=instance_id,
                        session_id=session_id,
                        rollout_id=sample.rollout_id,
                        rollout_context_id=rollout_context_id,
                        evaluation=evaluation,
                        diff_text=diff_text,
                        claude_details=claude_details,
                    )
                    if claude_details is None:
                        claude_details = {}
                    claude_details.update(patch_details)
                    timeline.record(
                        session_id,
                        "git_diff_end",
                        instance_id=instance_id,
                        sandbox_id=sandbox_id,
                        diff_chars=len(diff_text),
                    )

            timeline.record(session_id, "finish_session_start", instance_id=instance_id)
            segments = await state.adapter.finish_session(session_id)
            timeline.record(session_id, "finish_session_end", instance_id=instance_id, segment_count=len(segments))

        timeline.record(session_id, "eval_start", instance_id=instance_id)
        async with _maybe_acquire(_agent_eval_semaphore(args)):
            async with asyncio.timeout(SWE_EVAL_TIMEOUT_SEC + 180):
                reward, is_solved, applied_cleanly, reward_details = await sandbox.evaluate_with_details(
                    image=md["image"],
                    workdir=md["workdir"],
                    diff_text=diff_text,
                    swepro=md["swepro"],
                    eval_cmd=md["eval_cmd"],
                    pre_commands=md["pre_commands"],
                    swe_smith_bug_patch=md["swe_smith_bug_patch"],
                    swebench=md["swebench"],
                    official_eval=md["official_eval"],
                    error2task=md["error2task"],
                    language=md["language"],
                    run_user=md.get("eval_user", "agent"),
                    timeout_sec=SWE_EVAL_TIMEOUT_SEC,
                    timeline_session_id=session_id,
                    instance_id=instance_id,
                )
        eval_output_details = _persist_eval_outputs(
            args=args,
            instance_id=instance_id,
            session_id=session_id,
            rollout_id=sample.rollout_id,
            reward_details=reward_details,
            claude_details=claude_details,
        )
        if eval_output_details:
            reward_details.update(eval_output_details)
        timeline.record(
            session_id,
            "eval_end",
            instance_id=instance_id,
            reward=float(reward),
            is_solved=bool(is_solved),
            applied_cleanly=bool(applied_cleanly),
        )
        reward_result = RewardResult(
            reward=float(reward),
            is_solved=bool(is_solved),
            applied_cleanly=bool(applied_cleanly),
            details=reward_details,
        )
        timeline.record(
            session_id,
            "rollout_end",
            instance_id=instance_id,
            reward=reward_result.reward,
            is_solved=reward_result.is_solved,
            applied_cleanly=reward_result.applied_cleanly,
        )
        return _merge_samples(
            sample=sample,
            state=state,
            segments=segments,
            reward_result=reward_result,
            elapsed_sec=time.time() - t0,
            instance_id=instance_id,
            claude_details=claude_details,
        )

    except asyncio.TimeoutError:
        _log_timeout_diagnostic(t0)
        timeline.record(session_id, "rollout_abort", instance_id=instance_id, reason="wall_clock_timeout")
        return _abort_result(sample, "wall_clock_timeout", claude_details=claude_details)
    except Exception as e:
        exception_details = _exception_metadata(e, sandbox_id=sandbox_id)
        _record_exception_in_diagnostic(claude_details, exception_details)
        timeline.record(
            session_id,
            "rollout_abort",
            instance_id=instance_id,
            reason=f"exception:{type(e).__name__}",
            **exception_details,
        )
        logger.error(
            "[coding_agent_rl] %s: double-pool rollout failed: %s\n%s",
            instance_id,
            e,
            traceback.format_exc(),
        )
        metadata = {**(claude_details or {}), **exception_details}
        return _abort_result(sample, f"exception:{type(e).__name__}", claude_details=metadata)
    finally:
        if session_id:
            timeline.record(session_id, "finish_session_cleanup_start", instance_id=instance_id)
            try:
                await state.adapter.finish_session(session_id)
            finally:
                timeline.record(session_id, "finish_session_cleanup_end", instance_id=instance_id)


async def generate(
    args,
    sample: Sample,
    sampling_params: dict[str, Any],
    evaluation: bool = False,
    rollout_context_id: Any | None = None,
):
    """Per-sample agent function with wall-clock guard. See
    SWE_GENERATE_GUARD_SEC docstring above."""
    if SLIME_AGENT_DOUBLE_POOL:
        return await _generate_double_pool(
            args,
            sample,
            sampling_params,
            evaluation=evaluation,
            rollout_context_id=rollout_context_id,
        )

    state = _State(args)
    md = _metadata(sample)
    if not md["image"] or not md["workdir"]:
        return _abort_result(sample, "missing_image_or_workdir")

    instance_id = md["instance_id"]
    session_id = _start_session(state, sample, md, sampling_params, evaluation=evaluation)
    timeline.configure(_timeline_root_from_args(args))
    timeline.record(session_id, "rollout_start", instance_id=instance_id, evaluation=evaluation)
    claude_details: dict[str, Any] | None = None
    sandbox_id = ""
    t0 = time.time()
    try:
        async with asyncio.timeout(SWE_GENERATE_GUARD_SEC):
            timeline.record(session_id, "sandbox_boot_start", instance_id=instance_id, image=md["image"])
            async with sandbox.boot_agent_sandbox(
                md["image"],
                timeline_session_id=session_id,
                instance_id=instance_id,
            ) as sb:
                sandbox_id = getattr(sb, "sandbox_id", "") or ""
                setattr(sb, "timeline_session_id", session_id)
                timeline.record(
                    session_id,
                    "sandbox_boot_end",
                    instance_id=instance_id,
                    sandbox_id=sandbox_id,
                    image=md["image"],
                )
                timeline.record(session_id, "claude_run_start", instance_id=instance_id, sandbox_id=sandbox_id)
                claude_result = await sandbox.run_claude_code(
                    sb,
                    workdir=md["workdir"],
                    session_id=session_id,
                    adapter_url=state.adapter_url,
                    time_budget_sec=SWE_TIME_BUDGET_SEC,
                    problem_statement=md["problem_statement"],
                    swepro=md["swepro"],
                    pre_commands=md["pre_commands"],
                    swe_smith_bug_patch=md["swe_smith_bug_patch"],
                    swebench=md["swebench"],
                    timeline_session_id=session_id,
                    instance_id=instance_id,
                )
                timeline.record(
                    session_id,
                    "claude_run_end",
                    instance_id=instance_id,
                    sandbox_id=sandbox_id,
                    claude_exit_code=claude_result.exit_code,
                )
                claude_details = _persist_claude_diagnostic(
                    args=args,
                    instance_id=instance_id,
                    session_id=session_id,
                    sandbox_id=sandbox_id,
                    claude_result=claude_result,
                )
                timeline.record(session_id, "git_diff_start", instance_id=instance_id, sandbox_id=sandbox_id)
                diff_text = await sandbox.git_diff(sb, md["workdir"])
                patch_details = _persist_model_patch(
                    args=args,
                    instance_id=instance_id,
                    session_id=session_id,
                    rollout_id=sample.rollout_id,
                    rollout_context_id=rollout_context_id,
                    evaluation=evaluation,
                    diff_text=diff_text,
                    claude_details=claude_details,
                )
                if claude_details is None:
                    claude_details = {}
                claude_details.update(patch_details)
                timeline.record(
                    session_id,
                    "git_diff_end",
                    instance_id=instance_id,
                    sandbox_id=sandbox_id,
                    diff_chars=len(diff_text),
                )

            timeline.record(session_id, "eval_start", instance_id=instance_id)
            reward, is_solved, applied_cleanly, reward_details = await sandbox.evaluate_with_details(
                image=md["image"],
                workdir=md["workdir"],
                diff_text=diff_text,
                swepro=md["swepro"],
                eval_cmd=md["eval_cmd"],
                pre_commands=md["pre_commands"],
                swe_smith_bug_patch=md["swe_smith_bug_patch"],
                swebench=md["swebench"],
                official_eval=md["official_eval"],
                error2task=md["error2task"],
                language=md["language"],
                run_user=md.get("eval_user", "agent"),
                timeout_sec=SWE_EVAL_TIMEOUT_SEC,
                timeline_session_id=session_id,
                instance_id=instance_id,
            )
            eval_output_details = _persist_eval_outputs(
                args=args,
                instance_id=instance_id,
                session_id=session_id,
                rollout_id=sample.rollout_id,
                reward_details=reward_details,
                claude_details=claude_details,
            )
            if eval_output_details:
                reward_details.update(eval_output_details)
            timeline.record(
                session_id,
                "eval_end",
                instance_id=instance_id,
                reward=float(reward),
                is_solved=bool(is_solved),
                applied_cleanly=bool(applied_cleanly),
            )
            reward_result = RewardResult(
                reward=float(reward),
                is_solved=bool(is_solved),
                applied_cleanly=bool(applied_cleanly),
                details=reward_details,
            )
            timeline.record(session_id, "finish_session_start", instance_id=instance_id)
            segments = await state.adapter.finish_session(session_id)
            timeline.record(session_id, "finish_session_end", instance_id=instance_id, segment_count=len(segments))
            timeline.record(
                session_id,
                "rollout_end",
                instance_id=instance_id,
                reward=reward_result.reward,
                is_solved=reward_result.is_solved,
                applied_cleanly=reward_result.applied_cleanly,
            )
            return _merge_samples(
                sample=sample,
                state=state,
                segments=segments,
                reward_result=reward_result,
                elapsed_sec=time.time() - t0,
                instance_id=instance_id,
                claude_details=claude_details,
            )

    except asyncio.TimeoutError:
        _log_timeout_diagnostic(t0)
        timeline.record(session_id, "rollout_abort", instance_id=instance_id, reason="wall_clock_timeout")
        return _abort_result(sample, "wall_clock_timeout", claude_details=claude_details)
    except Exception as e:
        exception_details = _exception_metadata(e, sandbox_id=sandbox_id)
        _record_exception_in_diagnostic(claude_details, exception_details)
        timeline.record(
            session_id,
            "rollout_abort",
            instance_id=instance_id,
            reason=f"exception:{type(e).__name__}",
            **exception_details,
        )
        logger.error(
            "[coding_agent_rl] %s: rollout failed: %s\n%s",
            instance_id,
            e,
            traceback.format_exc(),
        )
        metadata = {**(claude_details or {}), **exception_details}
        return _abort_result(sample, f"exception:{type(e).__name__}", claude_details=metadata)
    finally:
        # Close the sid before next train step's release_memory_occupation;
        # stragglers from this trajectory would otherwise race its idle assert.
        timeline.record(session_id, "finish_session_cleanup_start", instance_id=instance_id)
        try:
            await state.adapter.finish_session(session_id)  # idempotent
        finally:
            timeline.record(session_id, "finish_session_cleanup_end", instance_id=instance_id)


def _log_timeout_diagnostic(t0: float) -> None:
    """Dump pending-task names when the wall-clock guard fires so future
    debugging can see which await was stuck. Must never crash."""
    try:
        elapsed = time.time() - t0
        pending = [t for t in asyncio.all_tasks() if not t.done()]
        stuck = []
        for t in pending[:5]:  # cap to avoid log spam
            coro = getattr(t, "_coro", None)
            stuck.append(getattr(coro, "__qualname__", repr(coro)))
        logger.warning(
            "[coding_agent_rl] generate() wall_clock_timeout after %.1fs "
            "(guard=%ds); %d tasks pending; sample of stuck: %s",
            elapsed,
            SWE_GENERATE_GUARD_SEC,
            len(pending),
            stuck,
        )
    except Exception:  # pragma: no cover - diag must never crash
        pass


# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------
def _wrap_f2p_script(script: str | None) -> str | None:
    # Materialize a self-contained pytest script (typical sweb f2p_script:
    # ends with `sys.exit(pytest.main([...]))`) into the sandbox via base64
    # so we sidestep all shell quoting; python's exit code carries the
    # pytest pass/fail signal that `_run_eval_cmd` turns into reward.
    if not script:
        return None
    b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
    return f"echo {b64} | base64 -d > /tmp/slime_f2p.py && python /tmp/slime_f2p.py"


@lru_cache(maxsize=1)
def _swebench_eval_cmd_module() -> Any | None:
    helper = Path(__file__).resolve().parents[1] / "claudecode-ags" / "swebench_eval_cmd.py"
    try:
        spec = importlib.util.spec_from_file_location("_slime_swebench_eval_cmd", helper)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    except Exception:
        logger.exception("[coding_agent_rl] failed to load SWE-bench eval command helper: %s", helper)
        return None


def _eval_cmd_from_swebench_metadata(swebench: dict[str, Any], fallback: str | None) -> str | None:
    if not swebench:
        return fallback
    module = _swebench_eval_cmd_module()
    if module is None:
        return fallback
    try:
        return module.eval_cmd_from_swebench_metadata(swebench, fallback or "")
    except Exception:
        logger.exception("[coding_agent_rl] failed to build SWE-bench eval_cmd from metadata; using fallback")
        return fallback


def _official_eval_cmd_from_metadata(official_eval: dict[str, Any], fallback: str | None) -> str | None:
    if not official_eval:
        return fallback
    module = _swebench_eval_cmd_module()
    if module is None or not hasattr(module, "official_eval_cmd"):
        return fallback
    try:
        return module.official_eval_cmd(official_eval) or fallback
    except Exception:
        logger.exception("[coding_agent_rl] failed to build official eval_cmd from metadata; using fallback")
        return fallback


def _metadata(sample: Sample) -> dict[str, Any]:
    """Normalize the two dataset schemas (flat vs ``remote_env_info``)."""
    m = sample.metadata or {}
    rem = m.get("remote_env_info") or {}
    extra = m.get("extra_info") if isinstance(m.get("extra_info"), dict) else {}
    swebench = m.get("swebench") if isinstance(m.get("swebench"), dict) else {}
    error2task = m.get("error2task") if isinstance(m.get("error2task"), dict) else {}
    label = sample.label if (isinstance(sample.label, str) and len(sample.label) < 256) else None
    instance_id = m.get("instance_id") or rem.get("instance_id") or label or "unknown"
    data_source = m.get("data_source") or (m.get("cc_source") or {}).get("data_source") or rem.get("data_source")
    swe_smith_bug_patch = m.get("swe_smith_bug_patch") or rem.get("swe_smith_bug_patch")
    if not swe_smith_bug_patch and (_is_swesmith_data_source(data_source) or _has_source_parquet_pointer(m)):
        swe_smith_bug_patch = _load_swesmith_bug_patch_from_source(m, instance_id=instance_id)
    fallback_eval_cmd = m.get("eval_cmd") or _wrap_f2p_script(rem.get("f2p_script"))
    swebench_metadata = swebench_metadata_from_mapping(swebench, instance_id=instance_id)
    official_eval = m.get("official_eval") if isinstance(m.get("official_eval"), dict) else {}
    eval_cmd = _official_eval_cmd_from_metadata(
        official_eval,
        _eval_cmd_from_swebench_metadata(swebench, fallback_eval_cmd),
    )
    return {
        "instance_id": instance_id,
        "image": m.get("image") or rem.get("image_url"),
        "workdir": m.get("workdir") or rem.get("workdir"),
        "problem_statement": m.get("problem_statement") or _coerce_prompt(sample.prompt),
        "language": m.get("language")
        or rem.get("language")
        or extra.get("language")
        or swebench.get("language")
        or "",
        "swepro": m.get("swepro"),
        "eval_cmd": eval_cmd,
        "pre_commands": m.get("pre_commands") or rem.get("pre_commands"),
        "swe_smith_bug_patch": swe_smith_bug_patch,
        "swebench": swebench_metadata,
        "official_eval": official_eval,
        "error2task": error2task,
        "eval_user": m.get("eval_user") or ("root" if _is_swerebench_v2_source(data_source) else "agent"),
    }


def _is_swerebench_v2_source(data_source: Any) -> bool:
    return str(data_source or "").strip().lower() in {"swe_rebench_v2", "swerebenchv2", "swe-rebench-v2"}


def _is_swesmith_data_source(data_source: Any) -> bool:
    return str(data_source or "").strip().lower().startswith("swe_smith")


def _has_source_parquet_pointer(metadata: dict[str, Any]) -> bool:
    cc_source = metadata.get("cc_source") or {}
    return bool(cc_source.get("data_path") or metadata.get("data_path"))


def _json_loads_maybe(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:
            return {}
    return value


def _gold_from_reward_model(reward_model: Any) -> str:
    rm = _json_loads_maybe(reward_model)
    if not isinstance(rm, dict):
        return ""
    gt = _json_loads_maybe(rm.get("ground_truth"))
    if isinstance(gt, dict) and gt.get("gold_patch"):
        return str(gt["gold_patch"])
    return str(rm.get("gold_patch") or "")


def _row_instance_id(row: Any) -> str:
    for key in ("extra_info", "metadata", "reward_model"):
        value = _json_loads_maybe(row.get(key))
        if isinstance(value, dict) and value.get("instance_id"):
            return str(value["instance_id"])
    return ""


@lru_cache(maxsize=8)
def _read_source_parquet(path: str):
    import pandas as pd

    return pd.read_parquet(path)


def _load_swesmith_bug_patch_from_source(metadata: dict[str, Any], *, instance_id: str) -> str:
    cc_source = metadata.get("cc_source") or {}
    data_path = str(cc_source.get("data_path") or metadata.get("data_path") or "")
    if not data_path:
        return ""

    try:
        df = _read_source_parquet(data_path)
    except Exception as exc:
        logger.warning("[coding_agent_rl] could not read SWE source parquet %s: %s", data_path, exc)
        return ""

    instance_index = cc_source.get("instance_index", metadata.get("instance_index"))
    candidates = []
    if instance_index is not None:
        try:
            candidates.append(df.iloc[int(instance_index)])
        except Exception:
            pass
    if instance_id:
        for _, row in df.iterrows():
            if _row_instance_id(row) == instance_id:
                candidates.append(row)
                break

    for row in candidates:
        if not _is_swesmith_data_source(row.get("data_source")):
            continue
        patch = _gold_from_reward_model(row.get("reward_model"))
        if patch:
            return patch
    return ""


def _coerce_prompt(prompt) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        for m in prompt:
            if isinstance(m, dict) and m.get("role") == "user":
                c = m.get("content")
                if isinstance(c, str):
                    return c
                if isinstance(c, list):
                    return "\n".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
    return ""


def _diagnostic_root_from_args(args: Any) -> Path | None:
    path_template = getattr(args, "save_debug_rollout_data", None)
    if not path_template:
        return None
    try:
        rollout_path = Path(str(path_template).format(rollout_id="0"))
    except Exception:
        rollout_path = Path(str(path_template))
    return rollout_path.parent / "claude_diagnostics"


def _debug_artifact_root_from_args(args: Any, dirname: str) -> Path | None:
    path_template = getattr(args, "save_debug_rollout_data", None)
    if not path_template:
        return None
    try:
        rollout_path = Path(str(path_template).format(rollout_id="0"))
    except Exception:
        rollout_path = Path(str(path_template))
    return rollout_path.parent / dirname


def _timeline_root_from_args(args: Any) -> Path | None:
    override = os.environ.get("SWE_ROLLOUT_TIMELINE_DIR", "").strip()
    if override:
        return Path(override)
    path_template = getattr(args, "save_debug_rollout_data", None)
    if not path_template:
        return None
    try:
        rollout_path = Path(str(path_template).format(rollout_id="0"))
    except Exception:
        rollout_path = Path(str(path_template))
    return rollout_path.parent / "rollout_timelines"


def _safe_diagnostic_name(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.=-]+", "_", value.strip())
    return name[:180] or secrets.token_hex(8)


def _artifact_stem(*, instance_id: str, session_id: str, rollout_id: Any) -> str:
    rollout_part = f"r{rollout_id}" if rollout_id is not None else "runknown"
    return "__".join(
        [
            _safe_diagnostic_name(instance_id),
            _safe_diagnostic_name(rollout_part),
            _safe_diagnostic_name(session_id),
        ]
    )


def _write_text_artifact(path: Path, text: str) -> dict[str, Any]:
    data = text.encode("utf-8", errors="replace")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return {
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _update_claude_diagnostic(claude_details: dict[str, Any] | None, updates: dict[str, Any]) -> None:
    path = (claude_details or {}).get("claude_diagnostic_path")
    if not path:
        return
    try:
        diag_path = Path(path)
        payload = json.loads(diag_path.read_text(encoding="utf-8"))
        payload.update(updates)
        tmp = diag_path.with_suffix(diag_path.suffix + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, diag_path)
    except Exception:
        logger.warning("[coding_agent_rl] failed to update claude diagnostic sidecar", exc_info=True)


def _persist_model_patch(
    *,
    args: Any,
    instance_id: str,
    session_id: str,
    rollout_id: Any,
    rollout_context_id: Any | None = None,
    evaluation: bool = False,
    diff_text: str,
    claude_details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    root = _debug_artifact_root_from_args(args, "generated_patches")
    data = diff_text.encode("utf-8", errors="replace")
    details: dict[str, Any] = {
        "model_patch_bytes": len(data),
        "model_patch_sha256": hashlib.sha256(data).hexdigest(),
    }
    if root is None:
        return details

    if rollout_context_id is not None:
        step = compute_rollout_step(args, int(rollout_context_id))
        rollout_dir = f"rollout_eval_{rollout_context_id}" if evaluation else f"rollout_{rollout_context_id}"
        root = root / rollout_dir / f"step_{step}"

    path = root / f"{_artifact_stem(instance_id=instance_id, session_id=session_id, rollout_id=rollout_id)}.patch"
    stats = _write_text_artifact(path, diff_text)
    details.update(
        {
            "model_patch_path": str(path),
            "model_patch_bytes": stats["bytes"],
            "model_patch_sha256": stats["sha256"],
        }
    )
    _update_claude_diagnostic(claude_details, details)
    return details


def _persist_eval_outputs(
    *,
    args: Any,
    instance_id: str,
    session_id: str,
    rollout_id: Any,
    reward_details: dict[str, Any],
    claude_details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    stdout = reward_details.pop("_eval_stdout", None)
    stderr = reward_details.pop("_eval_stderr", None)
    if stdout is None and stderr is None:
        return {}

    root = _debug_artifact_root_from_args(args, "eval_outputs")
    if root is None:
        return {}

    stem = _artifact_stem(instance_id=instance_id, session_id=session_id, rollout_id=rollout_id)
    details: dict[str, Any] = {}
    stdout_stats = _write_text_artifact(root / f"{stem}.stdout.txt", stdout or "")
    details.update(
        {
            "eval_stdout_path": str(root / f"{stem}.stdout.txt"),
            "eval_stdout_bytes": stdout_stats["bytes"],
            "eval_stdout_sha256": stdout_stats["sha256"],
        }
    )
    stderr_stats = _write_text_artifact(root / f"{stem}.stderr.txt", stderr or "")
    details.update(
        {
            "eval_stderr_path": str(root / f"{stem}.stderr.txt"),
            "eval_stderr_bytes": stderr_stats["bytes"],
            "eval_stderr_sha256": stderr_stats["sha256"],
        }
    )
    _update_claude_diagnostic(claude_details, details)
    return details


def _persist_claude_diagnostic(
    *,
    args: Any,
    instance_id: str,
    session_id: str,
    sandbox_id: str,
    claude_result: sandbox.ClaudeRunResult,
) -> dict[str, Any]:
    details: dict[str, Any] = {
        "claude_exit_code": claude_result.exit_code,
        "claude_trajectory_path": claude_result.trajectory_path,
    }
    root = _diagnostic_root_from_args(args)
    if root is None:
        return details

    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{_safe_diagnostic_name(session_id)}.json"
    payload = {
        "instance_id": instance_id,
        "session_id": session_id,
        "sandbox_id": sandbox_id,
        "claude_exit_code": claude_result.exit_code,
        "claude_trajectory_path": claude_result.trajectory_path,
        "claude_prompt": claude_result.prompt,
        "claude_trajectory_jsonl": claude_result.trajectory_jsonl,
    }
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    details["claude_diagnostic_path"] = str(path)
    return details


def _exception_metadata(exc: Exception, *, sandbox_id: str = "") -> dict[str, Any]:
    request_info = getattr(exc, "request_info", None)
    url = str(getattr(request_info, "real_url", "") or "")
    endpoint = urlparse(url).path if url else ""
    status = getattr(exc, "status", None)
    message = getattr(exc, "message", None) or str(exc)
    metadata: dict[str, Any] = {
        "rollout_exception_type": type(exc).__name__,
        "rollout_exception_message": str(message)[:500],
    }
    if sandbox_id:
        metadata["sandbox_id"] = sandbox_id
    if status is not None:
        metadata["rollout_exception_status"] = int(status)
    if url:
        metadata["rollout_exception_url"] = url
    if endpoint:
        metadata["rollout_exception_endpoint"] = endpoint
    metadata["rollout_exception_is_ags_execute_404"] = bool(status == 404 and endpoint == "/execute")
    return metadata


def _record_exception_in_diagnostic(
    claude_details: dict[str, Any] | None,
    exception_details: dict[str, Any],
) -> None:
    _update_claude_diagnostic(claude_details, {"rollout_exception": exception_details})


def _abort(sample: Sample, reason: str, *, metadata: dict[str, Any] | None = None) -> Sample:
    sample.tokens = [0, 0]
    sample.response = ""
    sample.response_length = 1
    sample.loss_mask = [0]
    sample.rollout_log_probs = [0.0]
    sample.reward = 0.0
    sample.status = Sample.Status.ABORTED
    sample.metadata = {**(sample.metadata or {}), **(metadata or {}), "abort_reason": reason}
    logger.warning("[coding_agent_rl] aborted: %s", reason)
    return sample


def _abort_result(
    sample: Sample,
    reason: str,
    *,
    args: Any | None = None,
    instance_id: str = "",
    session_id: str = "",
    claude_result: sandbox.ClaudeRunResult | None = None,
    claude_details: dict[str, Any] | None = None,
):
    """Return a uniform list shape for this fan-out generate function."""
    metadata = dict(claude_details or {})
    if claude_result is not None:
        metadata.update(
            _persist_claude_diagnostic(
                args=args,
                instance_id=instance_id or (sample.metadata or {}).get("instance_id") or sample.label or "",
                session_id=session_id or sample.session_id or "",
                sandbox_id="",
                claude_result=claude_result,
            )
        )
    return [_abort(sample, reason, metadata=metadata)]
