#!/usr/bin/env python3
"""Smoke test cb-gym task images through slime's registered AGS sandbox backend."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shlex
import sys
import time
from pathlib import Path
from typing import NamedTuple


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slime.agent.sandbox import load_env_file, make_sandbox  # noqa: E402


DEFAULT_DATA = Path(
    "/mnt/fsx-c/youtu-agent/zhijianzhou/datasets/cb-gym/"
    "handoff_mvp6_20260605_1820/data.slime_generate.jsonl"
)
DEFAULT_ENV_FILE = Path("/mnt/fsx-c/youtu-agent/zhijianzhou/.cos_ags.conf")


class Task(NamedTuple):
    instance_id: str
    image: str
    workdir: str


class SmokeResult(NamedTuple):
    task: Task
    ok: bool
    boot_sec: float
    exec_sec: float
    sandbox_id: str
    exit_code: int | None
    stdout: str
    stderr: str
    error: str


def load_tasks(data: Path, *, limit: int = 0, instance_ids: set[str] | None = None) -> list[Task]:
    tasks: list[Task] = []
    with data.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            md = row.get("metadata") or {}
            instance_id = str(md.get("instance_id") or row.get("label") or "")
            image = str(md.get("image") or "")
            workdir = str(md.get("workdir") or "/workspace")
            if not instance_id:
                raise ValueError(f"{data}:{line_no}: missing metadata.instance_id/label")
            if not image:
                raise ValueError(f"{instance_id}: missing metadata.image")
            if instance_ids and instance_id not in instance_ids:
                continue
            tasks.append(Task(instance_id=instance_id, image=image, workdir=workdir))
            if limit and len(tasks) >= limit:
                break
    return tasks


def configure_env(args: argparse.Namespace) -> None:
    os.environ["SLIME_AGENT_SANDBOX_BACKEND"] = args.backend
    os.environ.setdefault("SLIME_AGENT_AGS_TIMEOUT", args.ags_timeout)
    os.environ.setdefault("SLIME_AGENT_AGS_BOOT_TIMEOUT_SEC", str(args.boot_timeout))
    os.environ.setdefault("SLIME_AGENT_AGS_RUNTIME_TIMEOUT_SEC", str(args.runtime_timeout))
    if args.env_file:
        env_file = Path(args.env_file)
        if env_file.exists():
            load_env_file(env_file)
            os.environ.setdefault("SLIME_AGENT_AGS_ENV_FILE", str(env_file))
        elif args.env_file_explicit:
            raise FileNotFoundError(f"env file not found: {env_file}")


def build_check_command(workdir: str) -> str:
    quoted_workdir = shlex.quote(workdir)
    return " && ".join(
        [
            "set -e",
            "pwd",
            f"test -d {quoted_workdir}",
            f"cd {quoted_workdir}",
            "printf 'workspace=yes\\n'",
            "python3 --version",
        ]
    )


async def run_one(task: Task, args: argparse.Namespace) -> SmokeResult:
    print(f"[cb-gym-ags-smoke] boot {task.instance_id} image={task.image}", flush=True)
    boot_t0 = time.monotonic()
    sandbox_id = ""
    try:
        async with make_sandbox(task.image, backend=args.backend) as sb:
            boot_sec = time.monotonic() - boot_t0
            sandbox_id = getattr(sb, "sandbox_id", "") or ""
            print(
                f"[cb-gym-ags-smoke] booted {task.instance_id} "
                f"sandbox={sandbox_id} boot_sec={boot_sec:.2f}",
                flush=True,
            )
            exec_t0 = time.monotonic()
            exit_code, stdout, stderr = await sb.exec(
                build_check_command(task.workdir),
                user=args.user,
                timeout=args.exec_timeout,
                check=False,
            )
            exec_sec = time.monotonic() - exec_t0
            ok = exit_code == 0 and "workspace=yes" in stdout
            status = "OK" if ok else "FAIL"
            print(
                f"[cb-gym-ags-smoke] {status} {task.instance_id} "
                f"exit={exit_code} exec_sec={exec_sec:.2f}",
                flush=True,
            )
            if stdout.strip():
                print(f"[cb-gym-ags-smoke] stdout {task.instance_id}: {stdout.strip()}", flush=True)
            if stderr.strip():
                print(f"[cb-gym-ags-smoke] stderr {task.instance_id}: {stderr.strip()}", flush=True)
            return SmokeResult(task, ok, boot_sec, exec_sec, sandbox_id, exit_code, stdout, stderr, "")
    except Exception as e:
        boot_sec = time.monotonic() - boot_t0
        print(f"[cb-gym-ags-smoke] ERROR {task.instance_id}: {type(e).__name__}: {e}", flush=True)
        return SmokeResult(task, False, boot_sec, 0.0, sandbox_id, None, "", "", f"{type(e).__name__}: {e}")


async def run_all(args: argparse.Namespace) -> list[SmokeResult]:
    configure_env(args)
    tasks = load_tasks(Path(args.data), limit=args.limit, instance_ids=set(args.instance_id or []) or None)
    if not tasks:
        raise RuntimeError("no cb-gym tasks selected")
    print(f"[cb-gym-ags-smoke] selected={len(tasks)} backend={args.backend} user={args.user}", flush=True)
    if args.dry_run:
        for task in tasks:
            print(f"[cb-gym-ags-smoke] dry-run {task.instance_id} image={task.image} workdir={task.workdir}")
        return [SmokeResult(task, True, 0.0, 0.0, "", None, "", "", "") for task in tasks]
    return [await run_one(task, args) for task in tasks]


def print_summary(results: list[SmokeResult]) -> None:
    print("\n=== SUMMARY ===", flush=True)
    for result in results:
        status = "OK" if result.ok else "FAIL"
        print(
            f"{result.task.instance_id:<22} {status:<4} "
            f"boot={result.boot_sec:.2f}s exec={result.exec_sec:.2f}s "
            f"sandbox={result.sandbox_id or '-'}",
            flush=True,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--env-file", default=str(DEFAULT_ENV_FILE))
    parser.add_argument("--env-file-explicit", action="store_true", help="fail if --env-file does not exist")
    parser.add_argument("--backend", default="ags", help="sandbox backend passed to slime.agent.sandbox.make_sandbox")
    parser.add_argument("--instance-id", action="append", default=[], help="run only this task; repeatable")
    parser.add_argument("--limit", type=int, default=0, help="limit selected rows; 0 means all")
    parser.add_argument("--user", default="root", help="sandbox user for the smoke exec")
    parser.add_argument("--exec-timeout", type=int, default=120)
    parser.add_argument("--boot-timeout", type=int, default=180)
    parser.add_argument("--runtime-timeout", type=int, default=120)
    parser.add_argument("--ags-timeout", default="60m", help="AGS sandbox lifetime, not boot readiness timeout")
    parser.add_argument("--dry-run", action="store_true", help="load and print tasks without starting sandboxes")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    results = asyncio.run(run_all(args))
    print_summary(results)
    if any(not result.ok for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
