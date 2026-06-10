#!/usr/bin/env python3
"""Summarize pass@k metrics from coding-agent rollout debug dumps."""

from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def _metadata(sample: dict[str, Any]) -> dict[str, Any]:
    md = sample.get("metadata") or {}
    return md if isinstance(md, dict) else {}


def _instance_id(sample: dict[str, Any]) -> str:
    md = _metadata(sample)
    return str(md.get("instance_id") or sample.get("label") or "unknown")


def _trial_key(sample: dict[str, Any]) -> str:
    md = _metadata(sample)
    key = sample.get("session_id") or sample.get("rollout_id")
    if key is None:
        key = f"{sample.get('index')}:{sample.get('group_index')}:{md.get('segment_idx', 0)}"
    return str(key)


def _is_solved(sample: dict[str, Any]) -> bool:
    md = _metadata(sample)
    if "is_solved" in md:
        return bool(md["is_solved"])
    reward = sample.get("reward")
    if isinstance(reward, dict):
        reward = reward.get("score", reward.get("reward", 0.0))
    try:
        return float(reward or 0.0) > 0.0
    except (TypeError, ValueError):
        return False


def _trial_rows(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        grouped[(_instance_id(sample), _trial_key(sample))].append(sample)

    rows = []
    for (instance_id, trial_key), parts in grouped.items():
        solved = any(_is_solved(part) for part in parts)
        first = parts[0]
        rows.append(
            {
                "instance_id": instance_id,
                "trial_key": trial_key,
                "solved": solved,
                "num_segments": len(parts),
                "index": first.get("index"),
                "group_index": first.get("group_index"),
                "rollout_id": first.get("rollout_id"),
                "session_id": first.get("session_id"),
            }
        )
    rows.sort(key=lambda r: (r["instance_id"], str(r["index"]), str(r["group_index"]), r["trial_key"]))
    return rows


def summarize_pass_metrics(samples: list[dict[str, Any]], *, n: int) -> dict[str, Any]:
    """Compute pass@1, pass@n, and per-problem accuracy.

    A coding-agent trial may fan out into multiple training samples. This
    function first merges those sibling segments by ``session_id``/``rollout_id``
    so pass metrics count trials, not segments.
    """
    if n < 1:
        raise ValueError("n must be >= 1")

    by_problem: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for trial in _trial_rows(samples):
        by_problem[trial["instance_id"]].append(trial)

    per_problem = []
    for instance_id in sorted(by_problem):
        trials = by_problem[instance_id][:n]
        solved_flags = [bool(t["solved"]) for t in trials]
        num_trials = len(solved_flags)
        num_solved = sum(solved_flags)
        per_problem.append(
            {
                "instance_id": instance_id,
                "n": n,
                "num_trials": num_trials,
                "num_solved": num_solved,
                "accuracy": num_solved / num_trials if num_trials else 0.0,
                "pass@1": float(solved_flags[0]) if solved_flags else 0.0,
                f"pass@{n}": float(any(solved_flags)) if solved_flags else 0.0,
                "trials": trials,
            }
        )

    num_problems = len(per_problem)
    total_trials = sum(row["num_trials"] for row in per_problem)
    total_solved = sum(row["num_solved"] for row in per_problem)
    return {
        "n": n,
        "num_problems": num_problems,
        "num_trials": total_trials,
        "num_solved": total_solved,
        "accuracy": total_solved / total_trials if total_trials else 0.0,
        "pass@1": sum(row["pass@1"] for row in per_problem) / num_problems if num_problems else 0.0,
        f"pass@{n}": sum(row[f"pass@{n}"] for row in per_problem) / num_problems if num_problems else 0.0,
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
    parser.add_argument("--n", required=True, type=int)
    parser.add_argument("--summary-out", required=True, type=Path)
    parser.add_argument("--per-problem-out", required=True, type=Path)
    args = parser.parse_args()

    rollout_dumps = list(args.rollout_dump)
    if args.rollout_glob:
        rollout_dumps.extend(Path(p) for p in sorted(glob.glob(args.rollout_glob)))
    if not rollout_dumps:
        parser.error("set at least one --rollout-dump or --rollout-glob")

    summary = summarize_pass_metrics(load_samples_from_dumps(rollout_dumps), n=args.n)
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with args.per_problem_out.open("w", encoding="utf-8") as f:
        for row in summary["per_problem"]:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_problem"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
