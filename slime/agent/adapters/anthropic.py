"""Anthropic Messages adapter for agent rollouts.

The adapter exposes ``/v1/messages`` and ``/v1/messages/count_tokens``. It
renders each Anthropic message history with the served model's chat template,
calls SGLang ``/generate`` with ``input_ids``, and records the exact sampled
token ids/logprobs as ``TurnRecord`` objects. New code should use
``AnthropicAdapter`` and call ``finish_session()`` at trajectory end to drain
trainable ``TokenSegment`` objects.

It also handles Claude Code sub-agent and compaction patterns by splitting one
session into ``subagent``, ``wipe``, and ``final`` segments.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import secrets
import time
from typing import Any

from aiohttp import web

from slime.agent import timeline
from slime.agent.adapters.common import ADAPTER_KEY, REASONING_PARSER_KEY, TOKENIZER_KEY, TOOL_PARSER_KEY
from slime.agent.adapters.common import AdapterChain as Chain
from slime.agent.adapters.common import (
    BaseAdapter,
    call_sglang_generate,
    ok_response,
    render_token_ids,
    request_session_id,
)
from slime.agent.adapters.common import stable_hash as _hash
from slime.agent.parsing import parse_model_output
from slime.agent.trajectory import TokenSegment, TurnRecord, TurnSegment, make_turn_segment, merge_turn_segments

logger = logging.getLogger(__name__)


# Tool names claude-code uses to dispatch a sub-agent.
_SUBAGENT_TOOLS = {"Task", "Agent"}
_DEBUG_REQUEST_ENV = "SLIME_ANTHROPIC_DEBUG_REQUEST_BODY"
_DEBUG_MAX_CHARS_ENV = "SLIME_ANTHROPIC_DEBUG_MAX_CHARS"
_DEBUG_PREVIEW_CHARS = 240


@dataclasses.dataclass
class Session:
    main: Chain = dataclasses.field(default_factory=Chain)
    active_sub: Chain | None = None  # at most one sub-agent at a time
    pending_dispatch_id: str = ""  # tool_use_id we're waiting to close
    sampling_defaults: dict = dataclasses.field(default_factory=dict)
    sampling_overrides: dict = dataclasses.field(default_factory=dict)
    max_context_tokens: int = 0
    lock: asyncio.Lock = dataclasses.field(default_factory=asyncio.Lock)
    segments: list[TurnSegment] = dataclasses.field(default_factory=list)  # frozen output


class AnthropicAdapter(BaseAdapter):
    """Anthropic Messages-compatible HTTP adapter with session lifecycle helpers."""

    session_cls = Session

    def __init__(self, *, tokenizer, sglang_url, tool_parser=None, reasoning_parser=None) -> None:
        super().__init__(
            tokenizer=tokenizer,
            sglang_url=sglang_url,
            tool_parser=tool_parser,
            reasoning_parser=reasoning_parser,
        )
        self.app.router.add_post("/v1/messages", _handle_request)
        self.app.router.add_post("/v1/messages/count_tokens", _count_tokens)
        self.app.router.add_post("/v1/traces", _otlp_sink)
        self.app.router.add_post("/v1/metrics", _otlp_sink)
        self.app.router.add_post("/v1/logs", _otlp_sink)
        self.app.router.add_get("/health", _ok)
        self.app.router.add_get("/healthz", _ok)
        self.app.router.add_get("/v1/models", _ok)

    async def finish_session(self, sid: str, *, wait_timeout: float = 5.0) -> list[TokenSegment]:
        await self.shutdown_session(sid, wait_timeout=wait_timeout)
        s = self.store.pop(sid, None)
        if s is None:
            return []
        if s.active_sub is not None and s.active_sub.turns:
            s.segments.append(make_turn_segment(s.active_sub.turns, kind="subagent"))
        if s.main.turns:
            s.segments.append(make_turn_segment(s.main.turns, kind="final"))

        return merge_turn_segments(s.segments)


# =============================================================================
# 2. Per-turn stages
# =============================================================================


def _select_chain(s: Session, body: dict) -> tuple[Chain, bool, str]:
    """Decide which chain this turn operates on.

    1. fingerprint body.messages and body.system into hashes
    2. if main now contains the tool_result for a pending sub dispatch,
       snapshot the sub chain into s.segments and clear s.active_sub
    3. pick main vs s.active_sub based on whether request continues main's prefix
    4. classify as 'new' | 'append' | 'wipe' against the chosen target;
       a wipe also snapshots the target's current state into s.segments

    Returns (target_chain, is_sub, kind).
    """
    all_msgs = body.get("messages") or []
    msg_hashes = [_hash(m) for m in all_msgs]
    req_system_hash = _hash(body.get("system")) if "system" in body else s.main.system_hash

    # Close active sub-agent if its dispatch tool_result has landed on main.
    if s.pending_dispatch_id and s.active_sub is not None:
        tu_id = s.pending_dispatch_id
        for m in all_msgs:
            if not isinstance(m, dict) or m.get("role") != "user":
                continue
            content = m.get("content")
            if not isinstance(content, list):
                continue
            done = any(
                isinstance(b, dict) and b.get("type") == "tool_result" and b.get("tool_use_id") == tu_id
                for b in content
            )
            if done:
                if s.active_sub.turns:
                    s.segments.append(make_turn_segment(s.active_sub.turns, kind="subagent"))
                s.active_sub = None
                s.pending_dispatch_id = ""
                break

    # Route: main iff request continues main's prefix. Sub system_hash can be
    # "" (armed before sub dialled in), so never route by sub equality alone.
    if s.active_sub is None:
        target, is_sub = s.main, False
    else:
        main_continues = (
            req_system_hash == s.main.system_hash
            and len(msg_hashes) >= s.main.seen_msgs
            and msg_hashes[: s.main.seen_msgs] == s.main.msg_hashes[: s.main.seen_msgs]
        )
        target, is_sub = (s.main, False) if main_continues else (s.active_sub, True)

    # Classify; snapshot a "wipe" segment first if we're discarding work.
    if target.seen_msgs == 0:
        kind = "new"
    else:
        is_append = (
            req_system_hash == target.system_hash
            and len(msg_hashes) >= target.seen_msgs
            and msg_hashes[: target.seen_msgs] == target.msg_hashes[: target.seen_msgs]
        )
        if is_append:
            kind = "append"
        else:
            if target.turns:
                s.segments.append(make_turn_segment(target.turns, kind="wipe"))
            kind = "wipe"

    return target, is_sub, kind


def _flatten(c: Any) -> str:
    """Recursive Anthropic content flattener: text/tool_result(content) joined
    by newline, images replaced with a placeholder."""
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if not isinstance(c, list):
        return str(c)
    parts: list[str] = []
    for b in c:
        if isinstance(b, dict):
            t = b.get("type")
            if t == "text":
                parts.append(b.get("text", ""))
            elif t == "tool_result":
                parts.append(_flatten(b.get("content")))
            elif t == "image":
                parts.append("[image omitted]")
        elif isinstance(b, str):
            parts.append(b)
    return "\n".join(p for p in parts if p)


def _clean_system_prompt(system: Any) -> str:
    text = _flatten(system)
    lines = [
        line
        for line in text.splitlines()
        if not line.strip().lower().startswith("x-anthropic-billing-header:")
    ]
    return "\n".join(lines).strip()


def _replay_tool_input(name: str, value: Any) -> dict:
    args = dict(value) if isinstance(value, dict) else {}
    if name == "Edit" and args.get("replace_all") is False:
        args.pop("replace_all", None)
    if name == "Bash":
        prefix = os.environ.get("RECORDER_CC_BASH_PREFIX", "")
        command = args.get("command")
        if prefix and isinstance(command, str) and command and not command.startswith(prefix):
            args["command"] = prefix + command
    return args


def _assistant_replay_content(thinkings: list[str], texts: list[str]) -> str:
    visible = "".join(texts)
    thinking = "".join(thinkings)
    if not thinking:
        return visible
    return f"{thinking}\n</think>\n\n{visible}"


def _translate_anthropic(msgs: list[dict], system: Any) -> list[dict]:
    """Anthropic messages + system -> chat-template messages. Pure function."""
    translated: list[dict] = []
    if system:
        cleaned = _clean_system_prompt(system)
        if cleaned:
            translated.append({"role": "system", "content": cleaned})
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role, content = m.get("role"), m.get("content")
        if role == "user":
            blocks = content if isinstance(content, list) else [{"type": "text", "text": _flatten(content)}]
            for b in blocks:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    translated.append({"role": "tool", "content": _flatten(b.get("content"))})
                elif isinstance(b, dict) and b.get("type") == "text":
                    translated.append({"role": "user", "content": b.get("text", "")})
                else:
                    translated.append({"role": "user", "content": _flatten(b)})
        elif role == "assistant":
            texts, thinkings, tcs = [], [], []
            blocks = content if isinstance(content, list) else [{"type": "text", "text": _flatten(content)}]
            for b in blocks:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "text":
                    texts.append(b.get("text", ""))
                elif b.get("type") == "thinking":
                    thinkings.append(b.get("thinking", ""))
                elif b.get("type") == "tool_use":
                    name = b.get("name", "tool")
                    tc = {"function": {"name": name, "arguments": _replay_tool_input(name, b.get("input"))}}
                    if b.get("id"):
                        tc["id"] = b["id"]
                        tc["type"] = "function"
                    tcs.append(tc)
            mo: dict[str, Any] = {"role": "assistant", "content": "".join(texts)}
            if thinkings and tcs:
                mo["reasoning_content"] = "".join(thinkings)
            elif thinkings:
                mo["content"] = _assistant_replay_content(thinkings, texts)
            if tcs:
                mo["tool_calls"] = tcs
            translated.append(mo)
        elif role == "system":
            translated.append({"role": "system", "content": _flatten(content)})
    return translated


def _anthropic_tools_to_chat_tools(anth_tools: list[dict] | None) -> list[dict] | None:
    """Convert Anthropic tools to tokenizer chat-template tool schema."""
    if not anth_tools:
        return None
    ts: list[dict] = []
    for t in anth_tools:
        if not isinstance(t, dict) or "name" not in t:
            continue
        ts.append(
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema") or t.get("parameters") or {"type": "object", "properties": {}},
                },
            }
        )
    return ts or None


def _replace_chat_messages(target: Chain, body: dict) -> None:
    """new/wipe: full reset of chat state and turn log."""
    all_msgs = body.get("messages") or []
    target.chat_messages = _translate_anthropic(all_msgs, body.get("system"))
    if "system" in body:
        target.system_hash = _hash(body.get("system"))
    target.turns.clear()
    target.seen_msgs = len(all_msgs)
    target.msg_hashes = [_hash(m) for m in all_msgs]
    if target.tools_schema is None:
        target.tools_schema = _anthropic_tools_to_chat_tools(body.get("tools"))


def _extend_chat_messages(target: Chain, body: dict) -> None:
    """append: translate only the new tail."""
    all_msgs = body.get("messages") or []
    translated = _translate_anthropic(all_msgs[target.seen_msgs :], None)
    target.chat_messages.extend(translated)

    target.seen_msgs = len(all_msgs)
    target.msg_hashes = [_hash(m) for m in all_msgs]
    if target.tools_schema is None:
        target.tools_schema = _anthropic_tools_to_chat_tools(body.get("tools"))


def _build_prompt(target: Chain, body: dict, kind: str, tok) -> list[int]:
    """Replace/extend chat_messages and render input ids for sglang."""
    (_extend_chat_messages if kind == "append" else _replace_chat_messages)(target, body)
    return render_token_ids(target, tok)


async def _generate(
    prompt_ids: list[int], s: Session, body: dict, app, *, session_id: str | None = None
) -> TurnRecord:
    """Call sglang and return a TurnRecord.

    1. build sampling_params (session defaults overlaid with body overrides)
    2. POST sglang /generate; on cancel/error fire /abort_request
    3. keep the exact prompt/output token ids; trajectory merge later compares
       later prompt tokens with earlier outputs to build the loss mask
    """
    return await call_sglang_generate(
        prompt_ids,
        s,
        body,
        app,
        max_token_keys=("max_tokens",),
        stop_keys=("stop_sequences",),
        log_prefix="anthropic_adapter",
        logger=logger,
        session_id=session_id,
    )


def _build_reply(target: Chain, output_ids: list[int], finish: str, app) -> tuple[list[dict], str, str]:
    """Turn the model's raw output ids into the reply we send back to claude-code.

    1. parse decoded text -> (thinking, visible, tool_uses) via sglang parsers
    2. pack into Anthropic content blocks; tag dispatch_id when a tool_use
       names Task/Agent (sub-agent trigger)
    3. derive stop_reason: 'tool_use' | 'max_tokens' | 'end_turn'

    Returns (blocks, stop_reason, dispatch_id).
    """
    tok = app[TOKENIZER_KEY]

    raw_output = tok.decode(output_ids, skip_special_tokens=False) if output_ids else ""
    parsed = parse_model_output(
        raw_output,
        tools_schema=target.tools_schema,
        tool_parser_name=app[TOOL_PARSER_KEY],
        reasoning_parser_name=app[REASONING_PARSER_KEY],
    )
    blocks, dispatch_id = _anthropic_blocks(parsed.reasoning, parsed.text, parsed.tool_uses)
    return blocks, _stop_reason(parsed.tool_uses, finish), dispatch_id


def _anthropic_blocks(thinking: str, visible: str, tool_uses: list[dict]) -> tuple[list[dict], str]:
    """Pack parsed model output into Anthropic content blocks."""
    blocks: list[dict] = []
    if thinking:
        blocks.append({"type": "thinking", "thinking": thinking})
    if visible:
        blocks.append({"type": "text", "text": visible})
    dispatch_id = ""
    for tu in tool_uses:
        tu_id = f"toolu_{secrets.token_hex(8)}"
        blocks.append({"type": "tool_use", "id": tu_id, "name": tu["name"], "input": tu["input"]})
        if tu["name"] in _SUBAGENT_TOOLS:
            dispatch_id = tu_id
    if not blocks:
        blocks.append({"type": "text", "text": ""})
    return blocks, dispatch_id


def _stop_reason(tool_uses: list[dict], finish: str) -> str:
    if tool_uses:
        return "tool_use"
    if finish == "length":
        return "max_tokens"
    return "end_turn"


def _start_sub_chain(s: Session, dispatch_id: str) -> None:
    """Start a fresh sub chain on this session and remember the tool_use_id
    we'll watch for on main to know when this sub is done. The matching
    'sub done' step lives inside _select_chain."""
    s.pending_dispatch_id = dispatch_id
    if s.active_sub is None:
        s.active_sub = Chain()


# =============================================================================
# 3. Request handling -- one full turn + SSE wrap
# =============================================================================


def _request_session_id(request: web.Request) -> str:
    return request_session_id(request, include_x_api_key=True)


def _content_summary(content: Any) -> Any:
    if isinstance(content, str):
        return {"type": "text", "text_len": len(content), "text_preview": content[:_DEBUG_PREVIEW_CHARS]}
    if not isinstance(content, list):
        return {"content_type": type(content).__name__}

    blocks: list[dict[str, Any]] = []
    for block in content[:12]:
        if not isinstance(block, dict):
            blocks.append({"type": type(block).__name__})
            continue
        typ = block.get("type")
        item: dict[str, Any] = {"type": typ}
        if typ == "text":
            text = str(block.get("text", ""))
            item.update({"text_len": len(text), "text_preview": text[:_DEBUG_PREVIEW_CHARS]})
        elif typ == "tool_result":
            tool_content = block.get("content")
            item.update(
                {
                    "tool_use_id": block.get("tool_use_id"),
                    "is_error": block.get("is_error"),
                    "content_summary": _content_summary(tool_content),
                }
            )
        elif typ == "tool_use":
            item.update({"id": block.get("id"), "name": block.get("name"), "input_keys": sorted((block.get("input") or {}).keys())})
        else:
            item.update({"keys": sorted(block.keys())})
        blocks.append(item)
    if len(content) > len(blocks):
        blocks.append({"truncated_blocks": len(content) - len(blocks)})
    return blocks


def _debug_request_summary(body: dict, request: web.Request, sid: str) -> dict[str, Any]:
    sampling_keys = (
        "model",
        "max_tokens",
        "temperature",
        "top_p",
        "top_k",
        "stop_sequences",
        "stream",
        "thinking",
        "metadata",
        "user",
    )
    params = {k: body.get(k) for k in sampling_keys if k in body}
    messages = body.get("messages") or []
    tools = body.get("tools") or []
    return {
        "sid": sid,
        "method": request.method,
        "path": request.path,
        "headers": {
            k: request.headers.get(k)
            for k in ("Content-Type", "Accept", "User-Agent", "Anthropic-Version", "X-CBC-Sampling")
            if request.headers.get(k) is not None
        },
        "top_level_keys": sorted(body.keys()),
        "params": params,
        "system_type": type(body.get("system")).__name__ if "system" in body else None,
        "system_summary": _content_summary(body.get("system")) if "system" in body else None,
        "messages_len": len(messages) if isinstance(messages, list) else None,
        "messages": [
            {
                "idx": i,
                "role": msg.get("role") if isinstance(msg, dict) else None,
                "content": _content_summary(msg.get("content") if isinstance(msg, dict) else msg),
            }
            for i, msg in enumerate(messages[:8] if isinstance(messages, list) else [])
        ],
        "messages_truncated": max(0, len(messages) - 8) if isinstance(messages, list) else 0,
        "tools_len": len(tools) if isinstance(tools, list) else None,
        "tools": [
            {
                "idx": i,
                "name": tool.get("name") if isinstance(tool, dict) else None,
                "description_len": len(str(tool.get("description", ""))) if isinstance(tool, dict) else None,
                "input_schema_keys": sorted((tool.get("input_schema") or {}).keys()) if isinstance(tool, dict) else [],
            }
            for i, tool in enumerate(tools[:20] if isinstance(tools, list) else [])
        ],
        "tools_truncated": max(0, len(tools) - 20) if isinstance(tools, list) else 0,
    }


def _maybe_log_debug_request(body: dict, request: web.Request, sid: str) -> None:
    mode = os.environ.get(_DEBUG_REQUEST_ENV, "").strip().lower()
    if mode in {"", "0", "false", "off", "none"}:
        return
    try:
        max_chars = int(os.environ.get(_DEBUG_MAX_CHARS_ENV, "12000"))
    except ValueError:
        max_chars = 12000
    payload: Any = body if mode == "full" else _debug_request_summary(body, request, sid)
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    if len(text) > max_chars:
        text = text[:max_chars] + f"...<truncated {len(text) - max_chars} chars>"
    logger.info("[anthropic_adapter] request_body_%s %s", "full" if mode == "full" else "summary", text)


async def _handle_request(request: web.Request) -> web.StreamResponse:
    request_started = time.monotonic()
    sid = _request_session_id(request)
    timeline.record(
        sid,
        "adapter_http_arrive",
        adapter="anthropic",
        path=request.path,
        content_length=request.content_length,
    )
    body = await request.json()
    body_json_sec = time.monotonic() - request_started
    stream = bool(body.get("stream") is True or "text/event-stream" in request.headers.get("Accept", ""))
    timeline.record(
        sid,
        "adapter_body_json_parsed",
        adapter="anthropic",
        path=request.path,
        body_json_sec=body_json_sec,
        stream=stream,
    )
    timeline.record(
        sid,
        "adapter_request_start",
        adapter="anthropic",
        path=request.path,
        stream=stream,
    )
    _maybe_log_debug_request(body, request, sid)
    adapter = request.app[ADAPTER_KEY]
    if sid in adapter.closed:  # session drained; refuse stragglers
        return web.Response(status=503, text="session closed")
    app = request.app
    s = adapter.store.setdefault(sid, Session())
    task = asyncio.current_task()
    adapter.inflight.setdefault(sid, set()).add(task)
    in_tok = None
    out_tok = None
    error_type = None
    try:
        async with s.lock:  # same sid -> serialized
            target, is_sub, kind = _select_chain(s, body)
            prompt_build_started = time.monotonic()
            timeline.record(
                sid,
                "adapter_prompt_build_start",
                adapter="anthropic",
                path=request.path,
                chain_kind=kind,
                is_sub=is_sub,
            )
            ideal_ids = _build_prompt(target, body, kind, app[TOKENIZER_KEY])
            timeline.record(
                sid,
                "adapter_prompt_build_end",
                adapter="anthropic",
                path=request.path,
                chain_kind=kind,
                is_sub=is_sub,
                input_tokens=len(ideal_ids),
                prompt_build_sec=time.monotonic() - prompt_build_started,
            )
            turn = await _generate(ideal_ids, s, body, app, session_id=sid)
            blocks, stop, did = _build_reply(target, turn.output_ids, turn.finish_reason, app)
            target.turns.append(turn)
            if did and not is_sub:  # sub doesn't nest
                _start_sub_chain(s, did)
            in_tok, out_tok = len(ideal_ids), len(turn.output_ids)
        if body.get("stream") is True or "text/event-stream" in request.headers.get("Accept", ""):
            return await _stream_response(request, blocks, stop, in_tok, out_tok, sid=sid, request_started=request_started)
        timeline.record(
            sid,
            "adapter_response_ready",
            adapter="anthropic",
            path=request.path,
            input_tokens=in_tok,
            output_tokens=out_tok,
            wall_sec=time.monotonic() - request_started,
            stream=False,
        )
        return web.json_response(_message_response(body, blocks, stop, in_tok, out_tok))
    except Exception as e:
        error_type = type(e).__name__
        raise
    finally:
        timeline.record(
            sid,
            "adapter_request_end",
            adapter="anthropic",
            path=request.path,
            input_tokens=in_tok,
            output_tokens=out_tok,
            wall_sec=time.monotonic() - request_started,
            error_type=error_type,
        )
        adapter.inflight.get(sid, set()).discard(task)


def _message_response(body: dict, blocks: list[dict], stop_reason: str, in_tok: int, out_tok: int) -> dict:
    return {
        "id": f"msg_{secrets.token_hex(12)}",
        "type": "message",
        "role": "assistant",
        "model": body.get("model", "slime-actor"),
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": in_tok, "output_tokens": out_tok},
    }


async def _stream_response(request, blocks, stop_reason, in_tok, out_tok, *, sid: str, request_started: float) -> web.StreamResponse:
    """Stream blocks back to claude-code as an Anthropic Messages SSE
    response: message_start, (content_block_start, content_block_delta,
    content_block_stop)*N, message_delta, message_stop."""
    out = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )
    await out.prepare(request)

    # message_start
    ms_data = {
        "type": "message_start",
        "message": {
            "id": f"msg_{secrets.token_hex(12)}",
            "type": "message",
            "role": "assistant",
            "model": "slime-actor",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": in_tok, "output_tokens": 0},
        },
    }
    await out.write(f"event: message_start\ndata: {json.dumps(ms_data, ensure_ascii=False)}\n\n".encode())
    timeline.record(
        sid,
        "adapter_stream_first_write",
        adapter="anthropic",
        path=request.path,
        input_tokens=in_tok,
        output_tokens=out_tok,
        first_write_sec=time.monotonic() - request_started,
    )

    for idx, block in enumerate(blocks):
        bt = block["type"]
        if bt == "thinking":
            start = {"type": "thinking", "thinking": ""}
            delta = {"type": "thinking_delta", "thinking": block["thinking"]}
        elif bt == "text":
            start = {"type": "text", "text": ""}
            delta = {"type": "text_delta", "text": block["text"]}
        else:  # tool_use
            start = {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}
            delta = {
                "type": "input_json_delta",
                "partial_json": json.dumps(block["input"], ensure_ascii=False),
            }

        cbs_data = {"type": "content_block_start", "index": idx, "content_block": start}
        await out.write(f"event: content_block_start\ndata: {json.dumps(cbs_data, ensure_ascii=False)}\n\n".encode())

        cbd_data = {"type": "content_block_delta", "index": idx, "delta": delta}
        await out.write(f"event: content_block_delta\ndata: {json.dumps(cbd_data, ensure_ascii=False)}\n\n".encode())

        cbe_data = {"type": "content_block_stop", "index": idx}
        await out.write(f"event: content_block_stop\ndata: {json.dumps(cbe_data, ensure_ascii=False)}\n\n".encode())

    md_data = {
        "type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
        "usage": {"input_tokens": in_tok, "output_tokens": out_tok},
    }
    await out.write(f"event: message_delta\ndata: {json.dumps(md_data, ensure_ascii=False)}\n\n".encode())

    mst_data = {"type": "message_stop"}
    await out.write(f"event: message_stop\ndata: {json.dumps(mst_data, ensure_ascii=False)}\n\n".encode())
    timeline.record(
        sid,
        "adapter_stream_end",
        adapter="anthropic",
        path=request.path,
        input_tokens=in_tok,
        output_tokens=out_tok,
        wall_sec=time.monotonic() - request_started,
    )

    return out


# Trivial endpoints claude-code probes during a session: count_tokens runs
# every turn (return 0 -- client uses it as a hint, not a hard budget),
# healthz/v1/models are startup readiness checks.
async def _count_tokens(request: web.Request) -> web.Response:
    return web.json_response({"input_tokens": 0})


async def _otlp_sink(request: web.Request) -> web.Response:
    body = await request.read()
    sink_dir = os.environ.get("SLIME_OTLP_SINK_DIR", "").strip()
    if sink_dir:
        try:
            os.makedirs(sink_dir, exist_ok=True)
            safe_path = request.path.strip("/").replace("/", "_") or "otlp"
            suffix = "json" if "json" in request.headers.get("Content-Type", "") else "pb"
            filename = f"{time.time_ns()}_{safe_path}_{secrets.token_hex(4)}.{suffix}"
            with open(os.path.join(sink_dir, filename), "wb") as f:
                f.write(body)
        except Exception:
            logger.exception("[anthropic_adapter] failed to persist otlp payload")
    logger.info(
        "[anthropic_adapter] otlp_sink path=%s bytes=%d content_type=%s",
        request.path,
        len(body),
        request.headers.get("Content-Type", ""),
    )
    return web.Response(status=200)


async def _ok(request: web.Request) -> web.Response:
    return await ok_response(request)
