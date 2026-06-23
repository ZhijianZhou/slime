#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def accuracy(metrics: dict[str, Any]) -> float | None:
    value = metrics.get("accuracy")
    if value is not None:
        return float(value)
    solved = metrics.get("num_solved")
    problems = metrics.get("num_problems")
    if solved is not None and problems:
        return float(solved) / float(problems)
    value = metrics.get("pass@1")
    return float(value) if value is not None else None


def scan_runs(root: Path, prefix: str) -> list[dict[str, Any]]:
    rows = []
    for metrics_path in sorted(root.glob(f"{prefix}*/**/swebench_metrics.json")):
        try:
            metrics = load_json(metrics_path)
        except Exception as exc:
            rows.append({"metrics_path": str(metrics_path), "error": str(exc)})
            continue
        rel = metrics_path.relative_to(root)
        top_experiment = rel.parts[0]
        run = str(metrics_path.parent.relative_to(root / top_experiment)) or "."
        acc = accuracy(metrics)
        rows.append(
            {
                "top_experiment": top_experiment,
                "run": run,
                "run_id": f"{top_experiment}/{run}",
                "metrics_path": str(metrics_path),
                "per_problem_path": str(metrics_path.with_name("swebench_per_problem.jsonl")),
                "run_dir": str(metrics_path.parent),
                "n": metrics.get("n"),
                "num_problems": metrics.get("num_problems"),
                "num_trials": metrics.get("num_trials"),
                "num_solved": metrics.get("num_solved"),
                "accuracy": acc,
                "pass@1": metrics.get("pass@1"),
                "reward_mean": metrics.get("reward_mean"),
            }
        )
    return rows


def top_experiment_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("accuracy") is not None:
            groups[str(row["top_experiment"])].append(row)
    out = []
    for top, group_rows in groups.items():
        accuracies = [float(row["accuracy"]) for row in group_rows]
        out.append(
            {
                "top_experiment": top,
                "run_count": len(group_rows),
                "avg_accuracy": sum(accuracies) / len(accuracies),
                "best_accuracy": max(accuracies),
                "worst_accuracy": min(accuracies),
                "selected_by_avg": False,
                "runs": [
                    {
                        "run": row["run"],
                        "accuracy": row["accuracy"],
                        "num_solved": row.get("num_solved"),
                        "num_problems": row.get("num_problems"),
                        "metrics_path": row["metrics_path"],
                    }
                    for row in sorted(group_rows, key=lambda item: str(item["run"]))
                ],
            }
        )
    return sorted(out, key=lambda row: (-float(row["avg_accuracy"]), row["top_experiment"]))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def iter_trials(metrics_path: Path) -> list[dict[str, Any]]:
    metrics = load_json(metrics_path)
    trials = []
    for problem in metrics.get("per_problem") or []:
        instance_id = problem.get("instance_id")
        for trial in problem.get("trials") or []:
            item = dict(trial)
            item["instance_id"] = item.get("instance_id") or instance_id
            trials.append(item)
    return trials


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Select SWE-484 baseline runs above a solved-rate threshold.")
    parser.add_argument("--root", type=Path, default=Path("/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags"))
    parser.add_argument("--prefix", default="swe484")
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = scan_runs(args.root, args.prefix)
    valid_rows = [row for row in rows if row.get("accuracy") is not None]
    selected_runs = [row for row in valid_rows if float(row["accuracy"]) > args.threshold]
    summaries = top_experiment_summary(valid_rows)
    for item in summaries:
        item["selected_by_avg"] = float(item["avg_accuracy"]) > args.threshold
    selected_top = [item for item in summaries if item["selected_by_avg"]]

    per_task_rows = []
    for row in selected_runs:
        metrics_path = Path(str(row["metrics_path"]))
        for trial in iter_trials(metrics_path):
            per_task_rows.append(
                {
                    "top_experiment": row["top_experiment"],
                    "run": row["run"],
                    "run_id": row["run_id"],
                    "accuracy": row["accuracy"],
                    "instance_id": trial.get("instance_id"),
                    "session_id": trial.get("session_id") or trial.get("trial_key"),
                    "trial_key": trial.get("trial_key"),
                    "solved": bool(trial.get("solved")),
                    "reward": trial.get("reward"),
                    "index": trial.get("index"),
                    "group_index": trial.get("group_index"),
                    "rollout_id": trial.get("rollout_id"),
                }
            )

    payload = {
        "root": str(args.root),
        "prefix": args.prefix,
        "threshold": args.threshold,
        "num_metric_files": len(rows),
        "num_valid_metric_files": len(valid_rows),
        "num_selected_runs": len(selected_runs),
        "num_selected_top_experiments": len(selected_top),
        "selected_runs": sorted(selected_runs, key=lambda row: (-float(row["accuracy"]), row["run_id"])),
        "selected_top_experiments": selected_top,
        "top_experiment_summaries": summaries,
    }
    (args.out_dir / "swe484_baseline_selection_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    write_csv(args.out_dir / "swe484_all_runs.csv", valid_rows)
    write_csv(args.out_dir / "swe484_selected_runs_gt60.csv", payload["selected_runs"])
    write_jsonl(args.out_dir / "swe484_selected_run_manifest.jsonl", payload["selected_runs"])
    write_jsonl(args.out_dir / "swe484_selected_per_task_trials.jsonl", per_task_rows)
    print(
        json.dumps(
            {
                "num_metric_files": len(rows),
                "num_selected_runs": len(selected_runs),
                "num_selected_top_experiments": len(selected_top),
                "num_selected_per_task_trials": len(per_task_rows),
                "out_dir": str(args.out_dir),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
