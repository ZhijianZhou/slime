"""Shared adapter primitives for token-capturing agent rollouts."""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import time
import uuid
from collections.abc import Callable
from typing import Any

import aiohttp
from aiohttp import web

from slime.agent import timeline
from slime.agent.trajectory import TokenSegment, TurnRecord


logger = logging.getLogger(__name__)

ADAPTER_KEY = web.AppKey("adapter", object)
TOKENIZER_KEY = web.AppKey("tokenizer", object)
SGLANG_URL_KEY = web.AppKey("sglang_url", object)
TOOL_PARSER_KEY = web.AppKey("tool_parser", object)
REASONING_PARSER_KEY = web.AppKey("reasoning_parser", object)

SGLANG_TIMING_META_KEYS = (
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "queue_time",
    "decode_throughput",
    "pd_prefill_bootstrap_queue_duration",
    "pd_prefill_forward_duration",
    "pd_prefill_transfer_queue_duration",
    "pd_prefill_retry_count",
    "pd_decode_prealloc_duration",
    "pd_decode_transfer_duration",
    "pd_decode_forward_duration",
    "pd_bootstrap_duration",
    "pd_alloc_waiting_duration",
    "pd_transfer_speed_gb_s",
    "pd_transfer_total_mb",
)


@dataclasses.dataclass
class AdapterChain:
    """Protocol-neutral chat chain state used by HTTP adapters."""

    system_hash: str = ""
    chat_messages: list[dict] = dataclasses.field(default_factory=list)
    tools_schema: list[dict] | None = None
    seen_msgs: int = 0
    msg_hashes: list[str] = dataclasses.field(default_factory=list)
    turns: list[TurnRecord] = dataclasses.field(default_factory=list)


class BaseAdapter:
    """Base HTTP adapter with per-instance session lifecycle state."""

    session_cls: type

    def __init__(self, *, tokenizer, sglang_url, tool_parser=None, reasoning_parser=None) -> None:
        self.store: dict[str, Any] = {}
        self.inflight: dict[str, set[asyncio.Task]] = {}
        self.closed: set[str] = set()
        self.app = web.Application(client_max_size=64 * 1024 * 1024)
        self.app[ADAPTER_KEY] = self
        self.app[TOKENIZER_KEY] = tokenizer
        self.app[SGLANG_URL_KEY] = sglang_url.rstrip("/") if isinstance(sglang_url, str) else sglang_url
        self.app[TOOL_PARSER_KEY] = tool_parser
        self.app[REASONING_PARSER_KEY] = reasoning_parser

    def open_session(
        self,
        sid: str,
        *,
        sampling_defaults: dict | None = None,
        sampling_overrides: dict | None = None,
        max_context_tokens: int = 0,
    ) -> None:
        register_session(
            self.store,
            sid,
            self.session_cls,
            sampling_defaults=sampling_defaults,
            sampling_overrides=sampling_overrides,
            max_context_tokens=max_context_tokens,
        )

    async def shutdown_session(self, sid: str, *, wait_timeout: float = 5.0) -> None:
        await shutdown_session_tasks(sid, self.closed, self.inflight, wait_timeout=wait_timeout)

    async def finish_session(self, sid: str, *, wait_timeout: float = 5.0) -> list[TokenSegment]:
        raise NotImplementedError


def strip_cache_control(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: strip_cache_control(v) for k, v in obj.items() if k != "cache_control"}
    if isinstance(obj, list):
        return [strip_cache_control(x) for x in obj]
    return obj


def stable_hash(obj: Any) -> str:
    payload = json.dumps(strip_cache_control(obj), sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:12]


def json_arguments(value: Any) -> str:
    if value is None:
        return "{}"
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def render_token_ids(chain: AdapterChain, tokenizer) -> list[int]:
    enc = tokenizer.apply_chat_template(
        chain.chat_messages,
        tools=chain.tools_schema,
        tokenize=True,
        add_generation_prompt=True,
    )
    ids = enc["input_ids"] if hasattr(enc, "__getitem__") and "input_ids" in enc else enc
    return list(ids)


def request_session_id(
    request: web.Request,
    *,
    body: dict | None = None,
    include_x_api_key: bool = False,
) -> str:
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        sid = auth[7:].strip()
        if sid:
            return sid

    if body is not None:
        metadata = body.get("metadata")
        if isinstance(metadata, dict) and metadata.get("session_id"):
            return str(metadata["session_id"])
        if body.get("user"):
            return str(body["user"])

    if include_x_api_key:
        api_key = request.headers.get("X-Api-Key")
        if api_key:
            return api_key.strip()

    return "default"


def register_session(
    store: dict[str, Any],
    sid: str,
    session_factory: Callable[[], Any],
    *,
    sampling_defaults: dict | None = None,
    sampling_overrides: dict | None = None,
    max_context_tokens: int = 0,
) -> None:
    if sid in store:
        raise ValueError(f"session_id {sid!r} already exists; sids must be unique per agent run")
    session = store[sid] = session_factory()
    session.sampling_defaults = dict(sampling_defaults or {})
    session.sampling_overrides = dict(sampling_overrides or {})
    session.max_context_tokens = int(max_context_tokens or 0)


def _sampling_params(session: Any, body: dict, *, max_token_keys: tuple[str, ...], stop_keys: tuple[str, ...]) -> dict:
    sp: dict[str, Any] = {
        "skip_special_tokens": False,
        "spaces_between_special_tokens": False,
        "no_stop_trim": True,
        "max_new_tokens": 4096,
        **(session.sampling_defaults or {}),
    }

    for key in max_token_keys:
        if body.get(key) is not None:
            sp["max_new_tokens"] = min(int(sp.get("max_new_tokens", body[key])), int(body[key]))
            break

    for src_k, dst_k in (("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k")):
        if src_k in body:
            sp[dst_k] = body[src_k]

    sp.update(getattr(session, "sampling_overrides", None) or {})

    for key in stop_keys:
        if body.get(key):
            sp["stop"] = body[key]
            break

    return sp


def _sglang_timeline_meta(meta: dict[str, Any]) -> dict[str, Any]:
    return {key: meta[key] for key in SGLANG_TIMING_META_KEYS if meta.get(key) is not None}


async def call_sglang_generate(
    prompt_ids: list[int],
    session: Any,
    body: dict,
    app,
    *,
    max_token_keys: tuple[str, ...],
    stop_keys: tuple[str, ...],
    log_prefix: str,
    logger: logging.Logger,
    session_id: str | None = None,
) -> TurnRecord:
    sp = _sampling_params(session, body, max_token_keys=max_token_keys, stop_keys=stop_keys)

    if session.max_context_tokens > 0:
        remaining_context = session.max_context_tokens - len(prompt_ids)
        if remaining_context <= 0:
            logger.warning(
                "[%s] prompt exceeds max_context_tokens (%d >= %d)",
                log_prefix,
                len(prompt_ids),
                session.max_context_tokens,
            )
            timeline.record(
                session_id,
                "sglang_generate_skipped",
                input_tokens=len(prompt_ids),
                output_tokens=0,
                finish_reason="length",
                skipped=True,
            )
            return TurnRecord(prompt_ids=list(prompt_ids), output_ids=[], finish_reason="length")
        sp["max_new_tokens"] = min(int(sp.get("max_new_tokens", remaining_context)), remaining_context)

    sglang_url = app[SGLANG_URL_KEY]
    rid = uuid.uuid4().hex
    headers = {"X-SMG-Routing-Key": session_id} if session_id and session_id != "default" else None
    timeout = aiohttp.ClientTimeout(total=None, sock_read=900)
    timeline.record(
        session_id,
        "sglang_generate_start",
        request_id=rid,
        input_tokens=len(prompt_ids),
        max_new_tokens=sp.get("max_new_tokens"),
    )
    http_start = time.perf_counter()
    try:
        async with aiohttp.ClientSession(timeout=timeout) as sess, sess.post(
            f"{sglang_url}/generate",
            json={
                "rid": rid,
                "input_ids": prompt_ids,
                "sampling_params": sp,
                "return_logprob": True,
            },
            headers=headers,
        ) as r:
            if r.status >= 400:
                text = await r.text()
                timeline.record(
                    session_id,
                    "sglang_generate_error",
                    request_id=rid,
                    status=r.status,
                    error_message=text[:500],
                )
                raise RuntimeError(f"sglang upstream {r.status}: {text[:400]}")
            data = await r.json(content_type=None)
        http_total_duration_sec = time.perf_counter() - http_start
        meta = data.get("meta_info") or {}
        output_token_logprobs = meta.get("output_token_logprobs") or []
        output_ids = [x[1] for x in output_token_logprobs]
        output_log_probs = [float(x[0]) for x in output_token_logprobs]
        finish = (meta.get("finish_reason") or {}).get("type", "stop") or "stop"
    except (asyncio.CancelledError, aiohttp.ClientError, asyncio.TimeoutError):
        timeline.record(session_id, "sglang_generate_error", request_id=rid, error_type="transport_or_cancel")
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as s2:
                await s2.post(f"{sglang_url}/abort_request", json={"rid": rid})
        except Exception:
            pass
        raise
    timeline.record(
        session_id,
        "sglang_generate_end",
        request_id=rid,
        output_tokens=len(output_ids),
        finish_reason=finish,
        http_total_duration_sec=http_total_duration_sec,
        **_sglang_timeline_meta(meta),
    )

    return TurnRecord(
        prompt_ids=list(prompt_ids),
        output_ids=output_ids,
        finish_reason=finish,
        output_log_probs=output_log_probs,
    )


async def shutdown_session_tasks(
    sid: str,
    closed: set[str],
    inflight: dict[str, set[asyncio.Task]],
    *,
    wait_timeout: float = 5.0,
) -> None:
    closed.add(sid)
    tasks = [t for t in inflight.pop(sid, ()) if not t.done()]
    if not tasks:
        return

    current_loop = asyncio.get_running_loop()
    local_tasks = []
    foreign_tasks = []
    for task in tasks:
        if task.get_loop() is current_loop:
            local_tasks.append(task)
        else:
            foreign_tasks.append(task)

    for task in foreign_tasks:
        try:
            task.get_loop().call_soon_threadsafe(task.cancel)
        except RuntimeError:
            logger.debug("failed to schedule cancel for foreign-loop task in session %s", sid, exc_info=True)

    if not local_tasks:
        return

    _, pending = await asyncio.wait(local_tasks, timeout=wait_timeout)
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


async def ok_response(request: web.Request) -> web.Response:
    return web.json_response({"ok": True})
