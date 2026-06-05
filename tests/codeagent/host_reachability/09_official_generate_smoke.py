#!/usr/bin/env python3
"""Run the official coding_agent_rl.generate() path on one AGS sample.

This is the next smoke after the hand-written 05-08 reachability/eval checks:
it verifies the actual custom generate function used by training can start its
own AnthropicAdapter, receive Claude Code traffic through the ALB, evaluate the
diff in a fresh AGS sandbox, and fan out trainable Sample objects.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import os
import shlex
from pathlib import Path
from types import SimpleNamespace

from slime.agent.sandbox import load_env_file
from slime.utils.types import Sample


ROOT = Path("/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge")
DEFAULT_ENV = ROOT / "slime/examples/coding_agent_rl/.env"
DEFAULT_DATA = ROOT / "slime_ours/examples/cc/cc_swe493.eval_le300_max.official.jsonl"
DEFAULT_MODEL = Path("/opt/dlami/nvme/preload/Model/Qwen/Qwen3.5-35B-A3B")

SWE_BENCH_SYSTEM_PROMPT = (
    "You are running inside a SWE-bench evaluation sandbox. "
    "The repository under test is at /testbed and is the only directory you should be writing to. "
    "A conda env containing the project's test dependencies is already active when Claude starts. "
    "Always begin Bash commands with `cd /testbed && ` so subsequent commands run in the right working directory; "
    "per-invocation subshells do not persist cwd across Bash tool calls in this sandbox.\n\n"
    "Workflow:\n"
    "1. Locate the buggy code. Focus on files relevant to the reported issue; do not wander through unrelated code.\n"
    "2. Apply your fix with Edit/Write to source code. DO NOT modify any test file or PROBLEM_STATEMENT.md.\n"
    "3. Optionally verify with the relevant project test command.\n"
    "4. When the patch is in place, end with a short text-only summary and no more tool calls. "
    "The working-tree diff is submitted automatically.\n\n"
    "Hard limits: keep this smoke run short. Converge on a fix early and stop after the patch."
)

USER_PROMPT = (
    "Read PROBLEM_STATEMENT.md in the current directory and fix the reported issue. "
    "Edit only source files. Do not edit tests. When done, stop with a short summary."
)


def load_row(data_path: Path, instance_id: str) -> dict:
    with data_path.open("r", encoding="utf-8") as f:
        first = None
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            first = first or row
            if row.get("metadata", {}).get("instance_id") == instance_id:
                return row
    if first is None:
        raise RuntimeError(f"no rows in {data_path}")
    if instance_id:
        raise RuntimeError(f"instance_id not found: {instance_id}")
    return first


def configure_env(args: argparse.Namespace) -> None:
    if args.env_file and Path(args.env_file).exists():
        load_env_file(args.env_file)

    os.environ["SLIME_AGENT_SANDBOX_BACKEND"] = "ags"
    os.environ["SLIME_ADAPTER_PUBLIC_URL"] = args.url.rstrip("/")
    os.environ["SHIM_BIND_HOST"] = args.bind_host
    os.environ["SHIM_PORT"] = str(args.port)
    os.environ["SWE_TIME_BUDGET_SEC"] = str(args.time_budget)
    os.environ["SWE_EVAL_TIMEOUT_SEC"] = str(args.eval_timeout)
    os.environ["SWE_GENERATE_GUARD_SEC"] = str(args.generate_guard)
    if args.swe_boot_concurrency is not None:
        os.environ["SWE_BOOT_CONCURRENCY"] = str(args.swe_boot_concurrency)
    os.environ.setdefault("SWE_API_TIMEOUT_MS", "600000")
    os.environ.setdefault("SWE_CLAUDE_CODE_MAX_OUTPUT_TOKENS", str(args.max_output_tokens))
    if args.disable_thinking:
        os.environ.setdefault("SWE_CLAUDE_CODE_DISABLE_THINKING", "1")
    os.environ.setdefault("RECORDER_CC_BASH_PREFIX", "cd /testbed && ")
    os.environ.setdefault("SWE_CC_PROMPT", USER_PROMPT)

    old_extra = os.environ.get("SWE_CLAUDE_EXTRA_ARGS", "").strip()
    append_arg = "--append-system-prompt " + shlex.quote(SWE_BENCH_SYSTEM_PROMPT)
    os.environ["SWE_CLAUDE_EXTRA_ARGS"] = f"{old_extra} {append_arg}".strip()


def build_sample(row: dict) -> Sample:
    md = row["metadata"]
    return Sample(
        index=0,
        group_index=0,
        prompt=row.get("prompt") or md.get("problem_statement") or "",
        label=row.get("label") or md.get("instance_id"),
        metadata=md,
    )


async def run(args: argparse.Namespace) -> None:
    configure_env(args)
    row = load_row(Path(args.data), args.instance_id)
    md = row["metadata"]
    sample = build_sample(row)

    gen_mod = importlib.import_module("examples.coding_agent_rl.generate")
    gen_args = SimpleNamespace(
        hf_checkpoint=args.model_path,
        rollout_max_context_len=args.rollout_max_context_len,
        sglang_tool_call_parser=args.tool_parser,
        sglang_reasoning_parser=args.reasoning_parser,
        sglang_router_ip=args.sglang_ip,
        sglang_router_port=args.sglang_port,
    )
    sampling_params = {"temperature": args.temperature}

    print(f"[official-generate-smoke] instance={md['instance_id']}", flush=True)
    print(f"[official-generate-smoke] image={md['image']}", flush=True)
    print(f"[official-generate-smoke] adapter_public_url={os.environ['SLIME_ADAPTER_PUBLIC_URL']}", flush=True)
    print(f"[official-generate-smoke] shim={args.bind_host}:{args.port}", flush=True)
    print(f"[official-generate-smoke] sglang=http://{args.sglang_ip}:{args.sglang_port}", flush=True)

    result = await gen_mod.generate(gen_args, sample, sampling_params)
    samples = result if isinstance(result, list) else [result]
    print(f"[official-generate-smoke] sample_count={len(samples)}", flush=True)
    for idx, out in enumerate(samples):
        metadata = out.metadata or {}
        loss_tokens = sum(out.loss_mask or [])
        print(
            "[official-generate-smoke] "
            f"sample[{idx}] status={out.status.value} reward={out.reward} "
            f"tokens={len(out.tokens)} response_length={out.response_length} "
            f"loss_tokens={loss_tokens} solved={metadata.get('is_solved')} "
            f"applied={metadata.get('applied_cleanly')} abort={metadata.get('abort_reason')}",
            flush=True,
        )

    if not samples:
        raise RuntimeError("generate returned no samples")
    if any(out.status is Sample.Status.ABORTED for out in samples):
        raise RuntimeError("generate returned an aborted sample")
    if args.require_solved and not any((out.metadata or {}).get("is_solved") for out in samples):
        raise RuntimeError("no returned sample has is_solved=True")
    if args.require_trainable and not any(sum(out.loss_mask or []) > 0 for out in samples):
        raise RuntimeError("no returned sample has trainable loss tokens")
    print("[official-generate-smoke] OK", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="public URL routed to this process's adapter port")
    parser.add_argument("--env-file", default=str(DEFAULT_ENV))
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--instance-id", default="astropy__astropy-7166")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL))
    parser.add_argument("--sglang-ip", default="127.0.0.1")
    parser.add_argument("--sglang-port", type=int, default=18000)
    parser.add_argument("--bind-host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9002)
    parser.add_argument("--tool-parser", default="qwen3_coder")
    parser.add_argument("--reasoning-parser", default="qwen3")
    parser.add_argument("--rollout-max-context-len", type=int, default=200000)
    parser.add_argument("--time-budget", type=int, default=420)
    parser.add_argument("--eval-timeout", type=int, default=600)
    parser.add_argument("--generate-guard", type=int, default=1200)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--swe-boot-concurrency", type=int, default=None)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--require-solved", action="store_true")
    parser.add_argument("--require-trainable", action="store_true", default=True)
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
