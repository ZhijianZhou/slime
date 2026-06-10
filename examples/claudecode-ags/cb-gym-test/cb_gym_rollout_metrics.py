#!/usr/bin/env python3
"""Summarize cb-gym error2task rollout dumps.

The cb-gym evaluator stores parser output in
``sample.metadata.error2task_grade.reward_json``.  This is intentionally
separate from ``swebench_rollout_metrics.py``, which only understands
``swebench_grade``.
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _metadata(sample: dict[str, Any]) -> dict[str, Any]:
    md = sample.get("metadata") or {}
    return md if isinstance(md, dict) else {}


def _instance_id(sample: dict[str, Any]) -> str:
    md = _metadata(sample)
    return str(md.get("instance_id") or sample.get("label") or "unknown")


def _trial_key(sample: dict[str, Any]) -> str:
    key = sample.get("session_id") or sample.get("rollout_id")
    if key is None:
        md = _metadata(sample)
        key = f"{sample.get('index')}:{sample.get('group_index')}:{md.get('segment_idx', 0)}"
    return str(key)


def _reward(sample: dict[str, Any]) -> float:
    reward = sample.get("reward")
    if isinstance(reward, dict):
        reward = reward.get("score", reward.get("reward", 0.0))
    try:
        return float(reward or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _grade(sample: dict[str, Any]) -> dict[str, Any]:
    grade = _metadata(sample).get("error2task_grade") or {}
    return grade if isinstance(grade, dict) else {}


def _reward_json(grade: dict[str, Any]) -> dict[str, Any]:
    payload = grade.get("reward_json") or {}
    return payload if isinstance(payload, dict) else {}


def _is_solved(sample: dict[str, Any]) -> bool:
    md = _metadata(sample)
    if "is_solved" in md:
        return bool(md["is_solved"])
    grade = _grade(sample)
    if "resolved" in grade:
        return bool(grade["resolved"])
    return _reward(sample) >= 1.0


def _trial_artifacts(sample: dict[str, Any]) -> dict[str, Any]:
    md = _metadata(sample)
    keys = (
        "model_patch_path",
        "model_patch_bytes",
        "model_patch_sha256",
        "claude_exit_code",
        "claude_diagnostic_path",
        "eval_stdout_path",
        "eval_stdout_bytes",
        "eval_stdout_sha256",
        "eval_stderr_path",
        "eval_stderr_bytes",
        "eval_stderr_sha256",
    )
    return {key: md[key] for key in keys if key in md}


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _bucket_from_reward_json(reward_json: dict[str, Any], name: str) -> dict[str, Any]:
    bucket = reward_json.get(name) or {}
    return bucket if isinstance(bucket, dict) else {}


def _sum_bucket(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    passed = 0
    failed = 0
    errors = 0
    skipped = 0
    missing = 0
    total = 0
    missing_grade_trials = 0
    failed_tests: dict[str, dict[str, str]] = {}
    for row in rows:
        reward_json = row.get("reward_json") or {}
        bucket = _bucket_from_reward_json(reward_json, name)
        if not bucket:
            missing_grade_trials += 1
            continue
        passed += _int(bucket.get("passed"))
        failed += _int(bucket.get("failed"))
        errors += _int(bucket.get("errors"))
        skipped += _int(bucket.get("skipped"))
        missing += _int(bucket.get("missing"))
        total += _int(bucket.get("total"))
        statuses = bucket.get("statuses") or {}
        if isinstance(statuses, dict):
            bad = {str(k): str(v) for k, v in statuses.items() if str(v) != "passed"}
            if bad:
                failed_tests[row["instance_id"]] = bad
    return {
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "missing": missing,
        "total": total,
        "pass_ratio": passed / total if total else 0.0,
        "missing_grade_trials": missing_grade_trials,
        "failed_tests_by_instance": failed_tests,
    }


def _trial_rows(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        grouped[(_instance_id(sample), _trial_key(sample))].append(sample)

    rows = []
    for (instance_id, trial_key), parts in grouped.items():
        first = parts[0]
        grade = next((_grade(part) for part in parts if _grade(part)), {})
        reward_json = _reward_json(grade)
        rows.append(
            {
                "instance_id": instance_id,
                "trial_key": trial_key,
                "solved": any(_is_solved(part) for part in parts),
                "reward": max(_reward(part) for part in parts),
                "num_segments": len(parts),
                "index": first.get("index"),
                "group_index": first.get("group_index"),
                "rollout_id": first.get("rollout_id"),
                "session_id": first.get("session_id"),
                "parser": str(grade.get("parser") or "MISSING"),
                "error2task_grade": grade,
                "reward_json": reward_json,
                **_trial_artifacts(first),
            }
        )
    rows.sort(key=lambda r: (r["instance_id"], str(r["index"]), str(r["group_index"]), r["trial_key"]))
    return rows


def summarize_cb_gym_rollout(samples: list[dict[str, Any]], *, n: int) -> dict[str, Any]:
    if n < 1:
        raise ValueError("n must be >= 1")

    by_problem: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for trial in _trial_rows(samples):
        by_problem[trial["instance_id"]].append(trial)

    per_problem = []
    selected_trials = []
    for instance_id in sorted(by_problem):
        trials = by_problem[instance_id][:n]
        selected_trials.extend(trials)
        solved_flags = [bool(t["solved"]) for t in trials]
        rewards = [float(t["reward"]) for t in trials]
        per_problem.append(
            {
                "instance_id": instance_id,
                "n": n,
                "num_trials": len(trials),
                "num_solved": sum(solved_flags),
                "reward_mean": sum(rewards) / len(rewards) if rewards else 0.0,
                "pass@1": float(solved_flags[0]) if solved_flags else 0.0,
                f"pass@{n}": float(any(solved_flags)) if solved_flags else 0.0,
                "trials": trials,
            }
        )

    num_problems = len(per_problem)
    num_trials = len(selected_trials)
    num_solved = sum(1 for row in selected_trials if row["solved"])
    reward_sum = sum(float(row["reward"]) for row in selected_trials)
    parser_counts = Counter(row["parser"] for row in selected_trials)
    return {
        "n": n,
        "num_problems": num_problems,
        "num_trials": num_trials,
        "num_solved": num_solved,
        "reward_mean": reward_sum / num_trials if num_trials else 0.0,
        "accuracy": num_solved / num_trials if num_trials else 0.0,
        "pass@1": sum(row["pass@1"] for row in per_problem) / num_problems if num_problems else 0.0,
        f"pass@{n}": sum(row[f"pass@{n}"] for row in per_problem) / num_problems if num_problems else 0.0,
        "missing_grade_trials": parser_counts.get("MISSING", 0),
        "parser_counts": dict(parser_counts),
        "f2p": _sum_bucket(selected_trials, "f2p"),
        "p2p": _sum_bucket(selected_trials, "p2p"),
        "per_problem": per_problem,
    }


def _load_samples(path: Path) -> list[dict[str, Any]]:
    import torch

    payload = torch.load(path, weights_only=False)
    samples = payload.get("samples", [])
    out = []
    for sample in samples:
        if isinstance(sample, dict):
            out.append(sample)
        elif hasattr(sample, "to_dict"):
            out.append(sample.to_dict())
        else:
            raise TypeError(f"unsupported sample type in {path}: {type(sample)!r}")
    return out


def load_samples_from_dumps(paths: list[Path]) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for path in paths:
        samples.extend(_load_samples(path))
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout-dump", action="append", type=Path, default=[])
    parser.add_argument("--rollout-glob", type=str, default=None)
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--summary-out", required=True, type=Path)
    parser.add_argument("--per-problem-out", required=True, type=Path)
    args = parser.parse_args()

    rollout_dumps = list(args.rollout_dump)
    if args.rollout_glob:
        rollout_dumps.extend(Path(p) for p in sorted(glob.glob(args.rollout_glob)))
    if not rollout_dumps:
        parser.error("set at least one --rollout-dump or --rollout-glob")

    summary = summarize_cb_gym_rollout(load_samples_from_dumps(rollout_dumps), n=args.n)
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with args.per_problem_out.open("w", encoding="utf-8") as f:
        for row in summary["per_problem"]:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_problem"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
