#!/usr/bin/env python3
"""Run Claude Code on one real SWE-verified sample and collect git diff.

This is still a smoke test: success means the official ``run_claude_code()``
path can run against a real dataset row in AGS and produce a trajectory/diff.
Reward evaluation is intentionally left for the next step.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shlex
import time
from pathlib import Path

from examples.coding_agent_rl.sandbox import git_diff, install_ags_cos_toolchain, run_claude_code
from slime.agent.sandbox import AGSSandbox, load_env_file


ROOT = Path("/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge")
DEFAULT_ENV = ROOT / "slime/examples/coding_agent_rl/.env"
DEFAULT_DATA = ROOT / "slime_ours/examples/cc/cc_swe493.eval_le300_max.official.jsonl"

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


async def run(args: argparse.Namespace) -> None:
    if args.env_file and Path(args.env_file).exists():
        load_env_file(args.env_file)

    row = load_row(Path(args.data), args.instance_id)
    md = row["metadata"]
    image = md["image"]
    workdir = md["workdir"]
    problem = md.get("problem_statement") or row.get("prompt") or ""
    session_id = f"ags-real-diff-{md['instance_id']}-{int(time.time())}"

    old_extra = os.environ.get("SWE_CLAUDE_EXTRA_ARGS", "").strip()
    append_arg = "--append-system-prompt " + shlex.quote(SWE_BENCH_SYSTEM_PROMPT)
    os.environ["SWE_CLAUDE_EXTRA_ARGS"] = f"{old_extra} {append_arg}".strip()
    os.environ.setdefault("SWE_API_TIMEOUT_MS", "600000")
    os.environ.setdefault("SWE_CLAUDE_CODE_MAX_OUTPUT_TOKENS", str(args.max_output_tokens))
    os.environ.setdefault("SWE_CLAUDE_CODE_DISABLE_THINKING", "1" if args.disable_thinking else "")
    os.environ.setdefault("RECORDER_CC_BASH_PREFIX", "cd /testbed && ")

    print(f"[ags-real-diff] instance={md['instance_id']}", flush=True)
    print(f"[ags-real-diff] image={image}", flush=True)
    print(f"[ags-real-diff] problem_chars={len(problem)}", flush=True)

    async with AGSSandbox(image) as sb:
        print(f"[ags-real-diff] sandbox={sb.sandbox_id}", flush=True)
        t0 = time.monotonic()
        await install_ags_cos_toolchain(sb)
        print(f"[ags-real-diff] toolchain_install_sec={time.monotonic() - t0:.2f}", flush=True)
        exit_code = await run_claude_code(
            sb,
            workdir=workdir,
            session_id=session_id,
            adapter_url=args.url.rstrip("/"),
            time_budget_sec=args.time_budget,
            problem_statement=problem,
            pre_commands=md.get("pre_commands") or None,
            prompt=USER_PROMPT,
        )
        print(f"[ags-real-diff] claude_exit={exit_code}", flush=True)

        diff = await git_diff(sb, workdir)
        print(f"[ags-real-diff] diff_chars={len(diff)}", flush=True)
        print("[ags-real-diff] diff_begin", flush=True)
        print(diff[: args.max_diff_chars], flush=True)
        print("[ags-real-diff] diff_end", flush=True)

        _, traj_tail, _ = await sb.exec(
            f"tail -80 {workdir}/claude_code_trajectory.jsonl 2>/dev/null || true",
            user="agent",
            timeout=30,
            check=False,
        )
        print("[ags-real-diff] trajectory_tail_begin", flush=True)
        print(traj_tail[-4000:], flush=True)
        print("[ags-real-diff] trajectory_tail_end", flush=True)

        if exit_code != 0:
            raise SystemExit(exit_code if exit_code > 0 else 1)
        if not traj_tail.strip():
            raise RuntimeError("missing claude_code_trajectory.jsonl tail")
        print("[ags-real-diff] OK", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="public adapter base URL")
    parser.add_argument("--env-file", default=str(DEFAULT_ENV))
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--instance-id", default="astropy__astropy-7166")
    parser.add_argument("--time-budget", type=int, default=420)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--max-diff-chars", type=int, default=8000)
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
