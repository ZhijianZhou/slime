#!/usr/bin/env python3
"""Validate cb-gym bug/gold eval behavior through slime AGS eval mode."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.coding_agent_rl.sandbox import evaluate_with_details  # noqa: E402
from slime.agent.sandbox import load_env_file  # noqa: E402


DEFAULT_HANDOFF_DIR = Path("/mnt/fsx-c/youtu-agent/zhijianzhou/datasets/cb-gym/handoff_mvp6_20260605_1820")
DEFAULT_DATA = DEFAULT_HANDOFF_DIR / "data.slime_verify.jsonl"
DEFAULT_ENV_FILE = Path("/mnt/fsx-c/youtu-agent/zhijianzhou/.cos_ags.conf")
DEFAULT_REPORT = ROOT / "examples" / "claudecode-ags" / "cb-gym-test" / "cb_gym_eval_test2_report.json"


@dataclass
class PhaseResult:
    phase: str
    reward: float
    solved: bool
    applied_cleanly: bool
    elapsed_sec: float
    reward_json: dict[str, Any]
    checks: dict[str, bool]


@dataclass
class TaskResult:
    instance_id: str
    image: str
    workdir: str
    f2p_count: int
    p2p_count: int
    baseline: PhaseResult
    gold: PhaseResult
    ok: bool


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_targets(handoff_dir: Path, instance_id: str) -> dict[str, Any]:
    path = handoff_dir / "tasks" / instance_id / "targets.json"
    return json.loads(path.read_text(encoding="utf-8"))


def reward_json_from_details(details: dict[str, Any]) -> dict[str, Any]:
    grade = details.get("error2task_grade") if isinstance(details, dict) else None
    reward_json = grade.get("reward_json") if isinstance(grade, dict) else None
    if not isinstance(reward_json, dict):
        raise RuntimeError("missing error2task reward_json; cb-gym parser did not run")
    return reward_json


def _int_reward(reward_json: dict[str, Any], key: str) -> int:
    value = reward_json.get(key)
    try:
        return int(value)
    except (TypeError, ValueError):
        return -1


def baseline_checks(reward_json: dict[str, Any], *, f2p_count: int, p2p_count: int) -> dict[str, bool]:
    f2p = reward_json.get("f2p") if isinstance(reward_json.get("f2p"), dict) else {}
    p2p = reward_json.get("p2p") if isinstance(reward_json.get("p2p"), dict) else {}
    return {
        "f2p_parser_present": bool(f2p),
        "p2p_parser_present": bool(p2p),
        "f2p_total_matches_targets": int(f2p.get("total") or -1) == f2p_count,
        "p2p_total_matches_targets": int(p2p.get("total") or -1) == p2p_count,
        "f2p_failed": int(f2p.get("passed") or 0) == 0 and int(f2p.get("failed") or 0) == f2p_count,
        "p2p_normal": int(p2p.get("passed") or -1) == p2p_count,
        "not_solved": float(reward_json.get("overall") or 0.0) < 1.0,
    }


def gold_checks(reward_json: dict[str, Any], *, f2p_count: int, p2p_count: int) -> dict[str, bool]:
    f2p = reward_json.get("f2p") if isinstance(reward_json.get("f2p"), dict) else {}
    p2p = reward_json.get("p2p") if isinstance(reward_json.get("p2p"), dict) else {}
    return {
        "f2p_parser_present": bool(f2p),
        "p2p_parser_present": bool(p2p),
        "f2p_total_matches_targets": int(f2p.get("total") or -1) == f2p_count,
        "p2p_total_matches_targets": int(p2p.get("total") or -1) == p2p_count,
        "f2p_all_pass": int(f2p.get("passed") or -1) == f2p_count,
        "p2p_all_pass": int(p2p.get("passed") or -1) == p2p_count,
        "no_failures": _int_reward(reward_json, "tests_failed") == 0 and _int_reward(reward_json, "tests_errors") == 0,
        "solved": float(reward_json.get("overall") or 0.0) >= 1.0,
    }


async def run_phase(
    row: dict[str, Any],
    *,
    phase: str,
    diff_text: str,
    timeout_sec: int,
    f2p_count: int,
    p2p_count: int,
) -> PhaseResult:
    md = row["metadata"]
    t0 = time.monotonic()
    reward, solved, applied, details = await evaluate_with_details(
        image=md["image"],
        workdir=md.get("workdir") or "/workspace",
        diff_text=diff_text,
        swepro=md.get("swepro"),
        eval_cmd=md.get("eval_cmd"),
        pre_commands=md.get("pre_commands"),
        error2task=md.get("error2task"),
        timeout_sec=timeout_sec,
        instance_id=f"{md.get('instance_id')}:{phase}",
    )
    reward_json = reward_json_from_details(details)
    checks = (
        baseline_checks(reward_json, f2p_count=f2p_count, p2p_count=p2p_count)
        if phase == "baseline"
        else gold_checks(reward_json, f2p_count=f2p_count, p2p_count=p2p_count)
    )
    checks["applied_cleanly"] = applied
    checks["parser_reward_matches"] = abs(float(reward) - float(reward_json.get("overall") or 0.0)) < 1e-9
    return PhaseResult(
        phase=phase,
        reward=float(reward),
        solved=bool(solved),
        applied_cleanly=bool(applied),
        elapsed_sec=time.monotonic() - t0,
        reward_json=reward_json,
        checks=checks,
    )


async def run_task(row: dict[str, Any], args: argparse.Namespace) -> TaskResult:
    md = row["metadata"]
    instance_id = md["instance_id"]
    targets = load_targets(Path(args.handoff_dir), instance_id)
    f2p_count = int(targets.get("fail2pass_count") or len(targets.get("fail2pass_targets") or []))
    p2p_count = int(targets.get("pass2pass_count") or len(targets.get("pass2pass_targets") or []))

    print(f"[cb-gym-test2] {instance_id} baseline bug eval", flush=True)
    baseline = await run_phase(
        row,
        phase="baseline",
        diff_text="",
        timeout_sec=args.eval_timeout,
        f2p_count=f2p_count,
        p2p_count=p2p_count,
    )
    print(
        "[cb-gym-test2] "
        f"{instance_id} baseline overall={baseline.reward_json.get('overall')} "
        f"passed={baseline.reward_json.get('tests_passed')}/{baseline.reward_json.get('tests_total')} "
        f"checks={baseline.checks}",
        flush=True,
    )

    print(f"[cb-gym-test2] {instance_id} gold patch eval", flush=True)
    gold = await run_phase(
        row,
        phase="gold",
        diff_text=row.get("gold_patch") or "",
        timeout_sec=args.eval_timeout,
        f2p_count=f2p_count,
        p2p_count=p2p_count,
    )
    print(
        "[cb-gym-test2] "
        f"{instance_id} gold overall={gold.reward_json.get('overall')} "
        f"passed={gold.reward_json.get('tests_passed')}/{gold.reward_json.get('tests_total')} "
        f"checks={gold.checks}",
        flush=True,
    )

    ok = all(baseline.checks.values()) and all(gold.checks.values())
    return TaskResult(
        instance_id=instance_id,
        image=md["image"],
        workdir=md.get("workdir") or "/workspace",
        f2p_count=f2p_count,
        p2p_count=p2p_count,
        baseline=baseline,
        gold=gold,
        ok=ok,
    )


def configure_env(args: argparse.Namespace) -> None:
    os.environ["SLIME_AGENT_SANDBOX_BACKEND"] = "ags"
    os.environ.setdefault("SLIME_AGENT_AGS_TIMEOUT", args.ags_timeout)
    os.environ.setdefault("SLIME_AGENT_AGS_BOOT_TIMEOUT_SEC", str(args.boot_timeout))
    os.environ.setdefault("SLIME_AGENT_AGS_RUNTIME_TIMEOUT_SEC", str(args.runtime_timeout))
    os.environ.setdefault("SWE_CONFIGURE_PACKAGE_MIRROR", "1")
    if args.env_file:
        env_file = Path(args.env_file)
        if env_file.exists():
            load_env_file(env_file)
            os.environ.setdefault("SLIME_AGENT_AGS_ENV_FILE", str(env_file))
        else:
            raise FileNotFoundError(f"env file not found: {env_file}")


async def run(args: argparse.Namespace) -> list[TaskResult]:
    configure_env(args)
    selected = set(args.instance_id or [])
    rows = [
        row
        for row in read_jsonl(Path(args.data))
        if not selected or row.get("metadata", {}).get("instance_id") in selected
    ]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        raise RuntimeError("no rows selected")

    results = []
    for row in rows:
        results.append(await run_task(row, args))
    return results


def write_report(path: Path, results: list[TaskResult]) -> None:
    payload = {
        "ok": all(result.ok for result in results),
        "num_tasks": len(results),
        "results": [asdict(result) for result in results],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--handoff-dir", type=Path, default=DEFAULT_HANDOFF_DIR)
    parser.add_argument("--env-file", default=str(DEFAULT_ENV_FILE))
    parser.add_argument("--instance-id", action="append", default=[], help="run only this task; repeatable")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--eval-timeout", type=int, default=900)
    parser.add_argument("--ags-timeout", default="60m")
    parser.add_argument("--boot-timeout", type=int, default=180)
    parser.add_argument("--runtime-timeout", type=int, default=120)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    results = asyncio.run(run(args))
    write_report(Path(args.report), results)
    print("\n=== TEST2 SUMMARY ===", flush=True)
    for result in results:
        status = "OK" if result.ok else "FAIL"
        print(
            f"{result.instance_id:<22} {status:<4} "
            f"bug={result.baseline.reward_json.get('tests_passed')}/{result.baseline.reward_json.get('tests_total')} "
            f"gold={result.gold.reward_json.get('tests_passed')}/{result.gold.reward_json.get('tests_total')}",
            flush=True,
        )
    print(f"report={args.report}", flush=True)
    if any(not result.ok for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
