#!/usr/bin/env python3
"""Run a minimal Claude Code smoke inside AGS against the public adapter URL.

The command is launched from the training Docker container, but AGS operations
use the normal SWE-ReX control path via ``AGSSandbox``. Claude Code's model
requests go directly from the AGS sandbox to the public ALB.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from examples.coding_agent_rl.sandbox import install_ags_cos_toolchain, run_claude_code
from slime.agent.sandbox import AGSSandbox, load_env_file


ROOT = Path("/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge")
DEFAULT_ENV = ROOT / "slime/examples/coding_agent_rl/.env"
DEFAULT_DATA = ROOT / "slime_ours/examples/cc/cc_swe493.eval_le300_max.official.jsonl"


def first_row(data_path: Path) -> dict:
    with data_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                return json.loads(line)
    raise RuntimeError(f"no rows in {data_path}")


async def run(args: argparse.Namespace) -> None:
    if args.env_file and Path(args.env_file).exists():
        load_env_file(args.env_file)

    row = first_row(Path(args.data))
    md = row["metadata"]
    image = args.image or md["image"]
    workdir = args.workdir or md["workdir"]
    prompt = (
        "This is a connectivity smoke test. Reply with the exact text "
        "'SLIME CLAUDE SMOKE OK' and then exit. Do not edit files. Do not run tests."
    )
    session_id = f"ags-claude-smoke-{int(time.time())}"

    print(f"[ags-claude-smoke] boot image={image}", flush=True)
    async with AGSSandbox(image) as sb:
        print(f"[ags-claude-smoke] sandbox={sb.sandbox_id}", flush=True)
        t0 = time.monotonic()
        await install_ags_cos_toolchain(sb)
        install_elapsed = time.monotonic() - t0
        print(f"[ags-claude-smoke] toolchain_install_sec={install_elapsed:.2f}", flush=True)

        exit_code = await run_claude_code(
            sb,
            workdir=workdir,
            session_id=session_id,
            adapter_url=args.url.rstrip("/"),
            time_budget_sec=args.time_budget,
            problem_statement="Connectivity smoke only.",
            pre_commands=None,
            prompt=prompt,
        )
        print(f"[ags-claude-smoke] claude_exit={exit_code}", flush=True)

        traj_path = f"{workdir}/claude_code_trajectory.jsonl"
        _, traj_tail, _ = await sb.exec(
            f"tail -80 {traj_path} 2>/dev/null || true",
            user="agent",
            timeout=30,
            check=False,
        )
        print("[ags-claude-smoke] trajectory_tail_begin", flush=True)
        print(traj_tail[-4000:], flush=True)
        print("[ags-claude-smoke] trajectory_tail_end", flush=True)

        if exit_code != 0:
            raise SystemExit(exit_code if exit_code > 0 else 1)
        if "SLIME CLAUDE SMOKE OK" not in traj_tail and "SMOKE OK" not in traj_tail:
            raise RuntimeError("Claude Code exited but expected smoke text was not found in trajectory tail")
        print("[ags-claude-smoke] OK", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="public adapter base URL")
    parser.add_argument("--env-file", default=str(DEFAULT_ENV))
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--image", default="")
    parser.add_argument("--workdir", default="")
    parser.add_argument("--time-budget", type=int, default=180)
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
