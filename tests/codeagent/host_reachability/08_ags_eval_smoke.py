#!/usr/bin/env python3
"""Run one end-to-end AGS Claude Code rollout and evaluate its diff.

This smoke test verifies the reward path that matters for training:

1. AGS work sandbox executes Claude Code through SWE-ReX.
2. Claude Code calls the Anthropic-compatible adapter via the public ALB.
3. The produced git diff is evaluated in a fresh AGS sandbox via ``evaluate()``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shlex
import time
from pathlib import Path

from examples.coding_agent_rl.sandbox import (
    _apply_diff,
    _eval_cmd_script_body,
    apply_pre_commands,
    evaluate,
    git_diff,
    ensure_agent_user,
    install_ags_cos_toolchain,
    run_claude_code,
)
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


def _merge_extra_args(prompt: str) -> str:
    old_extra = os.environ.get("SWE_CLAUDE_EXTRA_ARGS", "").strip()
    append_arg = "--append-system-prompt " + shlex.quote(prompt)
    return f"{old_extra} {append_arg}".strip()


async def generate_diff(args: argparse.Namespace, row: dict) -> str:
    md = row["metadata"]
    image = md["image"]
    workdir = md["workdir"]
    problem = md.get("problem_statement") or row.get("prompt") or ""
    session_id = f"ags-eval-smoke-{md['instance_id']}-{int(time.time())}"

    os.environ["SWE_CLAUDE_EXTRA_ARGS"] = _merge_extra_args(SWE_BENCH_SYSTEM_PROMPT)
    os.environ.setdefault("SWE_API_TIMEOUT_MS", "600000")
    os.environ.setdefault("SWE_CLAUDE_CODE_MAX_OUTPUT_TOKENS", str(args.max_output_tokens))
    os.environ.setdefault("SWE_CLAUDE_CODE_DISABLE_THINKING", "1" if args.disable_thinking else "")
    os.environ.setdefault("RECORDER_CC_BASH_PREFIX", "cd /testbed && ")

    print(f"[ags-eval-smoke] generate_instance={md['instance_id']}", flush=True)
    print(f"[ags-eval-smoke] image={image}", flush=True)
    print(f"[ags-eval-smoke] problem_chars={len(problem)}", flush=True)

    async with AGSSandbox(image) as sb:
        print(f"[ags-eval-smoke] work_sandbox={sb.sandbox_id}", flush=True)
        t0 = time.monotonic()
        await install_ags_cos_toolchain(sb)
        print(f"[ags-eval-smoke] toolchain_install_sec={time.monotonic() - t0:.2f}", flush=True)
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
        print(f"[ags-eval-smoke] claude_exit={exit_code}", flush=True)

        diff = await git_diff(sb, workdir)
        print(f"[ags-eval-smoke] diff_chars={len(diff)}", flush=True)
        print("[ags-eval-smoke] diff_begin", flush=True)
        print(diff[: args.max_diff_chars], flush=True)
        print("[ags-eval-smoke] diff_end", flush=True)

        _, traj_tail, _ = await sb.exec(
            f"tail -80 {workdir}/claude_code_trajectory.jsonl 2>/dev/null || true",
            user="agent",
            timeout=30,
            check=False,
        )
        print("[ags-eval-smoke] trajectory_tail_begin", flush=True)
        print(traj_tail[-4000:], flush=True)
        print("[ags-eval-smoke] trajectory_tail_end", flush=True)

        if exit_code != 0:
            raise SystemExit(exit_code if exit_code > 0 else 1)
        if args.require_diff and not diff.strip():
            raise RuntimeError("Claude Code produced an empty diff")
        return diff


async def run(args: argparse.Namespace) -> None:
    if args.env_file and Path(args.env_file).exists():
        load_env_file(args.env_file)

    row = load_row(Path(args.data), args.instance_id)
    md = row["metadata"]
    os.environ["SLIME_AGENT_SANDBOX_BACKEND"] = "ags"

    if args.diff_file:
        diff = Path(args.diff_file).read_text(encoding="utf-8")
        print(f"[ags-eval-smoke] loaded_diff_file={args.diff_file}", flush=True)
        print(f"[ags-eval-smoke] diff_chars={len(diff)}", flush=True)
    else:
        diff = await generate_diff(args, row)

    print(f"[ags-eval-smoke] eval_instance={md['instance_id']}", flush=True)
    print(f"[ags-eval-smoke] eval_cmd_present={bool(md.get('eval_cmd'))}", flush=True)
    swe = md.get("swebench") or {}
    print(f"[ags-eval-smoke] fail_to_pass={swe.get('fail_to_pass') or []}", flush=True)
    print(f"[ags-eval-smoke] pass_to_pass_count={len(swe.get('pass_to_pass') or [])}", flush=True)
    t0 = time.monotonic()
    reward, solved, applied = await evaluate(
        image=md["image"],
        workdir=md["workdir"],
        diff_text=diff,
        eval_cmd=md.get("eval_cmd"),
        pre_commands=md.get("pre_commands") or None,
        timeout_sec=args.eval_timeout,
    )
    print(f"[ags-eval-smoke] eval_sec={time.monotonic() - t0:.2f}", flush=True)
    print(f"[ags-eval-smoke] applied={applied}", flush=True)
    print(f"[ags-eval-smoke] solved={solved}", flush=True)
    print(f"[ags-eval-smoke] reward={reward}", flush=True)

    if applied and not solved and args.debug_failed_eval:
        await debug_failed_eval(args, md, diff)

    if not applied:
        raise RuntimeError("generated diff did not apply cleanly in fresh eval sandbox")
    if args.require_solved and not solved:
        raise RuntimeError("fresh eval sandbox did not report solved=True")
    print("[ags-eval-smoke] OK", flush=True)


async def debug_failed_eval(args: argparse.Namespace, md: dict, diff: str) -> None:
    print("[ags-eval-smoke] debug_failed_eval_begin", flush=True)
    async with AGSSandbox(md["image"]) as ev:
        print(f"[ags-eval-smoke] debug_eval_sandbox={ev.sandbox_id}", flush=True)
        await ensure_agent_user(ev, md["workdir"])
        if md.get("pre_commands"):
            await apply_pre_commands(ev, md["workdir"], md["pre_commands"])
        applied = await _apply_diff(ev, md["workdir"], diff)
        print(f"[ags-eval-smoke] debug_apply_diff={applied}", flush=True)
        cmd = md.get("eval_cmd") or "true"
        await ev.write_file("/workspace/__cagent_eval_debug__.sh", _eval_cmd_script_body(md["workdir"], cmd), user="agent")
        await ev.exec("chmod 755 /workspace/__cagent_eval_debug__.sh", user="agent", check=False, timeout=30)
        ec, out, err = await ev.exec("bash /workspace/__cagent_eval_debug__.sh", user="agent", check=False, timeout=args.eval_timeout)
        print(f"[ags-eval-smoke] debug_eval_exit={ec}", flush=True)
        print("[ags-eval-smoke] debug_eval_stdout_begin", flush=True)
        print(out[-args.max_eval_output_chars :], flush=True)
        print("[ags-eval-smoke] debug_eval_stdout_end", flush=True)
        print("[ags-eval-smoke] debug_eval_stderr_begin", flush=True)
        print(err[-args.max_eval_output_chars :], flush=True)
        print("[ags-eval-smoke] debug_eval_stderr_end", flush=True)
    print("[ags-eval-smoke] debug_failed_eval_end", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="public adapter base URL")
    parser.add_argument("--env-file", default=str(DEFAULT_ENV))
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--instance-id", default="astropy__astropy-7166")
    parser.add_argument("--diff-file", help="skip Claude Code and evaluate this existing git diff")
    parser.add_argument("--time-budget", type=int, default=420)
    parser.add_argument("--eval-timeout", type=int, default=600)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--require-diff", action="store_true", default=True)
    parser.add_argument("--require-solved", action="store_true")
    parser.add_argument("--max-diff-chars", type=int, default=8000)
    parser.add_argument("--max-eval-output-chars", type=int, default=12000)
    parser.add_argument("--debug-failed-eval", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
