#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean as stat_mean
from typing import Any


MISSING_STRINGS = {"", "none", "null", "nan", "na"}
BUCKET_ORDER = ["all_failed", "hard", "mixed", "easy", "all_success"]
PAIR_BUCKETS = ["all_failed", "hard", "mixed", "easy", "all_success"]

TASK_KEY_SIGNALS = [
    "localize_to_gold_edit_delay",
    "post_localization_detour_steps",
    "post_localization_target_focus_ratio",
    "post_gold_edit_thrash_signal_count",
    "post_targeted_validation_thrash_count",
    "non_gold_edit_count",
    "gold_hunk_overlap_any",
    "agent_edit_near_gold_hunk",
    "gold_function_overlap_any",
    "diff_text_similarity_to_gold",
    "patch_size_ratio_agent_to_gold",
    "targeted_validation_after_gold_edit",
]

LOWER_IS_BETTER = {
    "first_gold_edit_step",
    "localize_to_gold_edit_delay",
    "post_localization_detour_steps",
    "post_gold_edit_thrash_signal_count",
    "post_targeted_validation_thrash_count",
    "edit_thrash_count",
    "non_gold_edit_count",
    "min_distance_to_gold_hunk",
    "patch_size_abs_log_error",
}

HIGHER_IS_BETTER = {
    "post_localization_target_focus_ratio",
    "targeted_validation_after_gold_edit",
    "targeted_validation_event_count_after_gold_edit",
    "has_validation_improvement",
    "submitted_after_passing_validation",
    "gold_hunk_overlap_any",
    "agent_edit_near_gold_hunk",
    "gold_function_overlap_any",
    "gold_hunk_overlap_ratio",
    "diff_text_similarity_to_gold",
}

BOOLEAN_FIELDS = {
    "resolved",
    "targeted_validation_after_gold_edit",
    "has_validation_improvement",
    "has_validation_regression",
    "submitted_after_passing_validation",
    "submitted_after_failing_validation",
    "gold_hunk_overlap_any",
    "agent_edit_near_gold_hunk",
    "gold_function_overlap_any",
    "reran_targeted_validation_after_feedback_edit",
}

NUMERIC_FIELDS = set(TASK_KEY_SIGNALS) | LOWER_IS_BETTER | HIGHER_IS_BETTER | {
    "total_steps",
    "final_step",
    "validation_ratio",
    "targeted_validation_event_count_after_gold_edit",
    "patch_size_ratio_agent_to_gold",
}

WITHIN_TASK_SIGNALS = [
    "first_gold_edit_step",
    "localize_to_gold_edit_delay",
    "post_localization_detour_steps",
    "post_localization_target_focus_ratio",
    "post_gold_edit_thrash_signal_count",
    "post_targeted_validation_thrash_count",
    "edit_thrash_count",
    "non_gold_edit_count",
    "targeted_validation_after_gold_edit",
    "targeted_validation_event_count_after_gold_edit",
    "has_validation_improvement",
    "has_validation_regression",
    "submitted_after_passing_validation",
    "submitted_after_failing_validation",
    "gold_hunk_overlap_any",
    "agent_edit_near_gold_hunk",
    "gold_function_overlap_any",
    "gold_hunk_overlap_ratio",
    "min_distance_to_gold_hunk",
    "diff_text_similarity_to_gold",
    "patch_size_abs_log_error",
]

COMBINED_SCORE_WEIGHTS = {
    "agent_edit_near_gold_hunk": 2.0,
    "gold_hunk_overlap_any": 2.0,
    "diff_text_similarity_to_gold": 1.5,
    "targeted_validation_after_gold_edit": 1.0,
    "post_localization_detour_steps": -1.0,
    "post_gold_edit_thrash_signal_count": -1.0,
    "non_gold_edit_count": -0.5,
    "patch_size_abs_log_error": -0.5,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signals-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-runs-per-task", type=int, default=2)
    parser.add_argument("--expected-runs-per-task", type=int, default=9)
    parser.add_argument("--random-trials", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def maybe_json(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped:
        return None
    if stripped.lower() in MISSING_STRINGS:
        return None
    if stripped[0] in "[{\"" or stripped in {"true", "false"}:
        try:
            return json.loads(stripped)
        except Exception:
            return value
    return value


def to_bool(value: Any) -> bool | None:
    value = maybe_json(value)
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if math.isnan(value):
            return None
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "y"}:
            return True
        if lowered in {"false", "0", "no", "n"}:
            return False
    return None


def to_float(value: Any) -> float | None:
    value = maybe_json(value)
    if value is None:
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        out = float(value)
        return None if math.isnan(out) or math.isinf(out) else out
    try:
        out = float(str(value).strip())
    except Exception:
        return None
    return None if math.isnan(out) or math.isinf(out) else out


def median(values: list[float]) -> float | None:
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    mid = len(values) // 2
    if len(values) % 2:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2.0


def mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None]
    return stat_mean(values) if values else None


def entropy(counts: Counter[str]) -> float | None:
    total = sum(counts.values())
    if total <= 0:
        return None
    value = 0.0
    for count in counts.values():
        p = count / total
        if p:
            value -= p * math.log(p)
    return value


def csv_value(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_value(row.get(key)) for key in keys})


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def task_from_session(session_id: str) -> str:
    if ":" in session_id:
        return session_id.split(":", 1)[1]
    return session_id


def normalize_record(row: dict[str, Any]) -> dict[str, Any]:
    record = {key: maybe_json(value) for key, value in row.items()}
    session_id = str(record.get("session_id") or "")
    task_id = record.get("task_id") or record.get("instance_id") or task_from_session(session_id)
    record["task_id"] = str(task_id)
    record["instance_id"] = str(record.get("instance_id") or task_id)
    record["repo"] = str(record.get("repo") or str(task_id).split("__", 1)[0])
    record["run_id"] = str(record.get("run_id") or record.get("run_slug") or record.get("source_run") or "")
    record["session_id"] = session_id or f"{record['run_id']}:{record['task_id']}"
    for field in BOOLEAN_FIELDS:
        if field in record:
            record[field] = to_bool(record.get(field))
    for field in NUMERIC_FIELDS:
        if field in record:
            record[field] = to_float(record.get(field))
    ratio = to_float(record.get("patch_size_ratio_agent_to_gold"))
    record["patch_size_abs_log_error"] = abs(math.log(ratio)) if ratio and ratio > 0 else None
    if record.get("primary_failure_tag") in {None, ""}:
        record["primary_failure_tag"] = "resolved" if record.get("resolved") is True else "unknown_failure"
    return record


def load_records(path: Path) -> list[dict[str, Any]]:
    return [normalize_record(row) for row in read_jsonl(path)]


def group_by_task(records: list[dict[str, Any]], min_runs_per_task: int = 1) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record["task_id"])].append(record)
    return {task: rows for task, rows in grouped.items() if len(rows) >= min_runs_per_task}


def difficulty_bucket(success_count: int, expected_runs: int, num_runs: int | None = None) -> str:
    if expected_runs <= 0:
        expected_runs = num_runs or 1
    denominator = num_runs or expected_runs
    if success_count == 0:
        return "all_failed"
    if success_count == denominator and denominator == expected_runs:
        return "all_success"
    if success_count == denominator:
        return "all_success"
    rate = success_count / max(1, denominator)
    if rate <= 3 / 9:
        return "hard"
    if rate <= 5 / 9:
        return "mixed"
    return "easy"


def numeric_values(rows: list[dict[str, Any]], field: str) -> list[float]:
    out = []
    for row in rows:
        value = to_float(row.get(field))
        if value is not None:
            out.append(value)
    return out


def task_signal_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for signal in TASK_KEY_SIGNALS:
        values = numeric_values(rows, signal)
        out[f"{signal}_mean"] = mean(values)
        out[f"{signal}_median"] = median(values)
    return out


def build_task_level_summary(
    records: list[dict[str, Any]],
    *,
    expected_runs_per_task: int,
    min_runs_per_task: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped = group_by_task(records, min_runs_per_task)
    task_rows: list[dict[str, Any]] = []
    for task_id, rows in sorted(grouped.items()):
        success_count = sum(1 for row in rows if row.get("resolved") is True)
        failure_count = sum(1 for row in rows if row.get("resolved") is False)
        failed_tags = Counter(str(row.get("primary_failure_tag") or "unknown_failure") for row in rows if row.get("resolved") is False)
        dominant_tag, dominant_count = (failed_tags.most_common(1)[0] if failed_tags else (None, 0))
        num_runs = len(rows)
        record = {
            "task_id": task_id,
            "repo": rows[0].get("repo"),
            "num_runs": num_runs,
            "success_count": success_count,
            "failure_count": failure_count,
            "task_success_rate": success_count / num_runs if num_runs else None,
            "has_success_and_failure": success_count > 0 and failure_count > 0,
            "all_success": success_count == num_runs,
            "all_failed": success_count == 0,
            "difficulty_bucket": difficulty_bucket(success_count, expected_runs_per_task, num_runs),
            "failure_tag_entropy": entropy(failed_tags),
            "dominant_failure_tag": dominant_tag,
            "dominant_failure_tag_rate": dominant_count / failure_count if failure_count else None,
            "failure_tag_counts": dict(failed_tags),
        }
        record.update(task_signal_summary(rows))
        task_rows.append(record)
    bucket_counts = Counter(row["difficulty_bucket"] for row in task_rows)
    num_runs_values = [float(row["num_runs"]) for row in task_rows]
    aggregate = {
        "num_tasks": len(task_rows),
        "num_samples": sum(row["num_runs"] for row in task_rows),
        "expected_runs_per_task": expected_runs_per_task,
        "expected_samples_if_complete": len(task_rows) * expected_runs_per_task,
        "mean_runs_per_task": mean(num_runs_values),
        "median_runs_per_task": median(num_runs_values),
        "difficulty_bucket_counts": {bucket: bucket_counts.get(bucket, 0) for bucket in BUCKET_ORDER},
        "mixed_outcome_tasks": sum(1 for row in task_rows if row["has_success_and_failure"]),
        "all_failed_tasks": bucket_counts.get("all_failed", 0),
        "all_success_tasks": bucket_counts.get("all_success", 0),
    }
    return task_rows, aggregate


def direction(signal: str) -> str:
    return "lower" if signal in LOWER_IS_BETTER else "higher"


def success_better_delta(signal: str, success_value: float, failed_value: float) -> float:
    if direction(signal) == "lower":
        return failed_value - success_value
    return success_value - failed_value


def permutation_p_value(deltas: list[float], trials: int = 5000, seed: int = 0) -> float | None:
    deltas = [d for d in deltas if d != 0]
    if not deltas:
        return None
    observed = abs(sum(deltas))
    rng = random.Random(seed)
    extreme = 0
    for _ in range(trials):
        total = sum(d if rng.random() < 0.5 else -d for d in deltas)
        if abs(total) >= observed:
            extreme += 1
    return (extreme + 1) / (trials + 1)


def wilcoxon_or_permutation(deltas: list[float]) -> dict[str, Any]:
    non_zero = [d for d in deltas if d != 0]
    if not non_zero:
        return {"wilcoxon_p_value": None, "permutation_p_value": None}
    try:
        from scipy.stats import wilcoxon  # type: ignore

        return {"wilcoxon_p_value": float(wilcoxon(non_zero).pvalue), "permutation_p_value": None}
    except Exception:
        return {"wilcoxon_p_value": None, "permutation_p_value": permutation_p_value(non_zero)}


def compute_within_task_deltas(
    records: list[dict[str, Any]],
    task_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    grouped = group_by_task(records)
    mixed_tasks = {row["task_id"] for row in task_rows if row.get("has_success_and_failure")}
    per_task_rows: list[dict[str, Any]] = []
    by_signal: dict[str, list[float]] = defaultdict(list)
    for task_id in sorted(mixed_tasks):
        rows = grouped.get(task_id, [])
        success_rows = [row for row in rows if row.get("resolved") is True]
        failed_rows = [row for row in rows if row.get("resolved") is False]
        for signal in WITHIN_TASK_SIGNALS:
            success_values = numeric_values(success_rows, signal)
            failed_values = numeric_values(failed_rows, signal)
            success_med = median(success_values)
            failed_med = median(failed_values)
            if success_med is None or failed_med is None:
                continue
            delta = success_better_delta(signal, success_med, failed_med)
            by_signal[signal].append(delta)
            per_task_rows.append(
                {
                    "task_id": task_id,
                    "repo": rows[0].get("repo") if rows else None,
                    "signal": signal,
                    "direction": direction(signal),
                    "success_median": success_med,
                    "failed_median": failed_med,
                    "median_success_better_delta": delta,
                    "success_better": delta > 0,
                }
            )
    signal_rows = []
    for signal in WITHIN_TASK_SIGNALS:
        deltas = by_signal.get(signal, [])
        if not deltas:
            signal_rows.append(
                {
                    "signal": signal,
                    "direction": direction(signal),
                    "valid_task_count": 0,
                    "median_success_better_delta": None,
                    "mean_success_better_delta": None,
                    "success_better_rate": None,
                    "effect_size_sign": None,
                    "wilcoxon_p_value": None,
                    "permutation_p_value": None,
                }
            )
            continue
        p_values = wilcoxon_or_permutation(deltas)
        positive = sum(1 for d in deltas if d > 0)
        negative = sum(1 for d in deltas if d < 0)
        signal_rows.append(
            {
                "signal": signal,
                "direction": direction(signal),
                "valid_task_count": len(deltas),
                "median_success_better_delta": median(deltas),
                "mean_success_better_delta": mean(deltas),
                "success_better_rate": positive / len(deltas),
                "effect_size_sign": (positive - negative) / len(deltas),
                **p_values,
            }
        )
    return {"num_mixed_tasks": len(mixed_tasks), "signals": signal_rows}, per_task_rows


def build_task_difficulty_summary(
    records: list[dict[str, Any]],
    task_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    task_by_id = {row["task_id"]: row for row in task_rows}
    rows_by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    tasks_by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for task in task_rows:
        tasks_by_bucket[task["difficulty_bucket"]].append(task)
    for record in records:
        task = task_by_id.get(record["task_id"])
        if task:
            rows_by_bucket[task["difficulty_bucket"]].append(record)
    csv_rows: list[dict[str, Any]] = []
    json_rows: dict[str, Any] = {}
    for bucket in BUCKET_ORDER:
        tasks = tasks_by_bucket.get(bucket, [])
        sessions = rows_by_bucket.get(bucket, [])
        failed_tags = Counter(str(row.get("primary_failure_tag") or "unknown_failure") for row in sessions if row.get("resolved") is False)
        row: dict[str, Any] = {
            "difficulty_bucket": bucket,
            "task_count": len(tasks),
            "session_count": len(sessions),
            "mean_task_success_rate": mean([float(task["task_success_rate"]) for task in tasks if task.get("task_success_rate") is not None]),
            "failure_tag_distribution": dict(failed_tags),
        }
        for signal in TASK_KEY_SIGNALS + ["post_gold_edit_thrash_signal_count", "patch_size_abs_log_error"]:
            row[f"{signal}_median"] = median(numeric_values(sessions, signal))
        csv_rows.append(row)
        json_rows[bucket] = row
    return json_rows, csv_rows


def value_for_pair(record: dict[str, Any], signal: str) -> float | None:
    return to_float(record.get(signal))


def pair_preferred(a: dict[str, Any], b: dict[str, Any], signal: str) -> tuple[dict[str, Any], dict[str, Any], float] | None:
    av = value_for_pair(a, signal)
    bv = value_for_pair(b, signal)
    if av is None or bv is None or av == bv:
        return None
    if direction(signal) == "lower":
        chosen, rejected = (a, b) if av < bv else (b, a)
        margin = abs(av - bv)
    else:
        chosen, rejected = (a, b) if av > bv else (b, a)
        margin = abs(av - bv)
    return chosen, rejected, margin


def pair_record(
    task_id: str,
    repo: str,
    idx: int,
    chosen: dict[str, Any],
    rejected: dict[str, Any],
    preference_type: str,
    signal_name: str,
    chosen_value: Any,
    rejected_value: Any,
    margin: float | None,
    confidence: str,
    rationale: str,
) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "repo": repo,
        "pair_id": f"{task_id}::{preference_type}::{idx}",
        "chosen_session_id": chosen.get("session_id"),
        "rejected_session_id": rejected.get("session_id"),
        "preference_type": preference_type,
        "chosen_resolved": chosen.get("resolved"),
        "rejected_resolved": rejected.get("resolved"),
        "outcome_consistent": (chosen.get("resolved") is True and rejected.get("resolved") is not True),
        "signal_name": signal_name,
        "chosen_signal_value": chosen_value,
        "rejected_signal_value": rejected_value,
        "margin": margin,
        "confidence": confidence,
        "rationale": rationale,
        "chosen_primary_failure_tag": chosen.get("primary_failure_tag"),
        "rejected_primary_failure_tag": rejected.get("primary_failure_tag"),
    }


def build_preference_pairs(
    records: list[dict[str, Any]],
    task_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped = group_by_task(records)
    task_by_id = {row["task_id"]: row for row in task_rows}
    pairs: list[dict[str, Any]] = []
    idx = 0
    for task_id, rows in sorted(grouped.items()):
        if task_id not in task_by_id:
            continue
        repo = rows[0].get("repo") or ""
        successes = [row for row in rows if row.get("resolved") is True]
        failures = [row for row in rows if row.get("resolved") is False]
        for chosen in successes:
            for rejected in failures:
                idx += 1
                pairs.append(
                    pair_record(
                        task_id,
                        str(repo),
                        idx,
                        chosen,
                        rejected,
                        "success_over_failure",
                        "resolved",
                        True,
                        False,
                        None,
                        "high",
                        "Same-task resolved trajectory is preferred over failed trajectory.",
                    )
                )
        signal_specs = [
            ("shorter_detour", "post_localization_detour_steps"),
            ("lower_post_target_thrash", "post_targeted_validation_thrash_count"),
            ("near_hunk_edit", "agent_edit_near_gold_hunk"),
            ("higher_diff_similarity", "diff_text_similarity_to_gold"),
            ("patch_size_closer_to_gold", "patch_size_abs_log_error"),
            ("feedback_rerun_validation", "reran_targeted_validation_after_feedback_edit"),
        ]
        for preference_type, signal in signal_specs:
            for left_i in range(len(rows)):
                for right_i in range(left_i + 1, len(rows)):
                    preferred = pair_preferred(rows[left_i], rows[right_i], signal)
                    if not preferred:
                        continue
                    chosen, rejected, margin = preferred
                    outcome_consistent = chosen.get("resolved") is True and rejected.get("resolved") is not True
                    same_outcome = chosen.get("resolved") == rejected.get("resolved")
                    if outcome_consistent and margin >= 1:
                        confidence = "high"
                    elif same_outcome:
                        confidence = "low"
                    else:
                        confidence = "medium" if outcome_consistent else "low"
                    idx += 1
                    pairs.append(
                        pair_record(
                            task_id,
                            str(repo),
                            idx,
                            chosen,
                            rejected,
                            preference_type,
                            signal,
                            chosen.get(signal),
                            rejected.get(signal),
                            margin,
                            confidence,
                            f"Same-task trajectory preferred by {signal}.",
                        )
                    )
    by_type = Counter(pair["preference_type"] for pair in pairs)
    by_conf = Counter(pair["confidence"] for pair in pairs)
    by_difficulty = Counter(task_by_id[pair["task_id"]]["difficulty_bucket"] for pair in pairs if pair["task_id"] in task_by_id)
    by_repo = Counter(pair["repo"] for pair in pairs)
    summary = {
        "total_pairs": len(pairs),
        "pairs_by_type": dict(by_type),
        "tasks_covered": len({pair["task_id"] for pair in pairs}),
        "average_pairs_per_task": len(pairs) / max(1, len({pair["task_id"] for pair in pairs})),
        "outcome_consistent_rate": sum(1 for pair in pairs if pair["outcome_consistent"]) / len(pairs) if pairs else None,
        "confidence_counts": {level: by_conf.get(level, 0) for level in ["high", "medium", "low"]},
        "pair_coverage_by_difficulty": dict(by_difficulty),
        "pair_coverage_by_repo": dict(by_repo),
    }
    return pairs, summary


def rank_score(value: float | None, values: list[float], higher: bool) -> float:
    if value is None or not values:
        return 0.0
    lo, hi = min(values), max(values)
    if hi == lo:
        return 0.5
    score = (value - lo) / (hi - lo)
    return score if higher else 1.0 - score


def combined_score(row: dict[str, Any], rows: list[dict[str, Any]]) -> float:
    score = 0.0
    for signal, weight in COMBINED_SCORE_WEIGHTS.items():
        values = numeric_values(rows, signal)
        value = to_float(row.get(signal))
        higher = weight > 0
        score += abs(weight) * rank_score(value, values, higher)
    return score


def choose_row(rows: list[dict[str, Any]], policy: str) -> dict[str, Any]:
    if policy == "shortest_trajectory":
        return min(rows, key=lambda row: (to_float(row.get("total_steps")) is None, to_float(row.get("total_steps")) or 1e18))
    if policy == "earliest_gold_edit":
        return min(rows, key=lambda row: (to_float(row.get("first_gold_edit_step")) is None, to_float(row.get("first_gold_edit_step")) or 1e18))
    if policy == "highest_validation_count":
        return max(rows, key=lambda row: to_float(row.get("targeted_validation_event_count_after_gold_edit")) or to_float(row.get("validation_ratio")) or 0)
    if policy == "lowest_post_localization_detour":
        return min(rows, key=lambda row: (to_float(row.get("post_localization_detour_steps")) is None, to_float(row.get("post_localization_detour_steps")) or 1e18))
    if policy == "lowest_post_gold_edit_thrash":
        return min(rows, key=lambda row: (to_float(row.get("post_gold_edit_thrash_signal_count")) is None, to_float(row.get("post_gold_edit_thrash_signal_count")) or 1e18))
    if policy == "highest_target_focus_ratio":
        return max(rows, key=lambda row: to_float(row.get("post_localization_target_focus_ratio")) or -1)
    if policy == "hunk_overlap_first":
        return max(rows, key=lambda row: (to_float(row.get("gold_hunk_overlap_any")) or 0, to_float(row.get("diff_text_similarity_to_gold")) or 0))
    if policy == "near_hunk_first":
        return max(rows, key=lambda row: (to_float(row.get("agent_edit_near_gold_hunk")) or 0, to_float(row.get("diff_text_similarity_to_gold")) or 0))
    if policy == "highest_diff_similarity":
        return max(rows, key=lambda row: to_float(row.get("diff_text_similarity_to_gold")) or -1)
    if policy == "patch_size_closest_to_gold":
        return min(rows, key=lambda row: (to_float(row.get("patch_size_abs_log_error")) is None, to_float(row.get("patch_size_abs_log_error")) or 1e18))
    if policy == "combined_signal_score":
        return max(rows, key=lambda row: combined_score(row, rows))
    raise ValueError(f"unknown policy {policy}")


def success_rate(rows: list[dict[str, Any]]) -> float | None:
    return sum(1 for row in rows if row.get("resolved") is True) / len(rows) if rows else None


def run_reranking(
    records: list[dict[str, Any]],
    task_rows: list[dict[str, Any]],
    *,
    random_trials: int,
    seed: int,
) -> dict[str, Any]:
    grouped_all = group_by_task(records)
    task_by_id = {row["task_id"]: row for row in task_rows}
    grouped = {task: grouped_all[task] for task in task_by_id if task in grouped_all}
    task_ids = sorted(grouped)
    rng = random.Random(seed)
    random_rates = []
    for _ in range(random_trials):
        picks = [rng.choice(grouped[task_id]) for task_id in task_ids]
        random_rates.append(success_rate(picks) or 0)
    policies = {
        "random_pick": {
            "selected_resolved_rate_mean": mean(random_rates),
            "selected_resolved_rate_std": math.sqrt(mean([(r - (mean(random_rates) or 0)) ** 2 for r in random_rates]) or 0),
            "task_coverage": len(task_ids),
        }
    }
    selected_rows: list[dict[str, Any]] = []
    fixed_policies = [
        "shortest_trajectory",
        "earliest_gold_edit",
        "highest_validation_count",
        "lowest_post_localization_detour",
        "lowest_post_gold_edit_thrash",
        "highest_target_focus_ratio",
        "hunk_overlap_first",
        "near_hunk_first",
        "highest_diff_similarity",
        "patch_size_closest_to_gold",
        "combined_signal_score",
    ]
    oracle_success = sum(1 for task in task_ids if any(row.get("resolved") is True for row in grouped[task])) / max(1, len(task_ids))
    policies["oracle_best_of_9"] = {"selected_resolved_rate": oracle_success, "task_coverage": len(task_ids), "regret_to_oracle": 0.0}
    for policy in fixed_policies:
        picks = []
        by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for task_id in task_ids:
            chosen = choose_row(grouped[task_id], policy)
            picks.append(chosen)
            bucket = task_by_id[task_id]["difficulty_bucket"]
            by_bucket[bucket].append(chosen)
            selected_rows.append(
                {
                    "policy": policy,
                    "task_id": task_id,
                    "repo": chosen.get("repo"),
                    "selected_session_id": chosen.get("session_id"),
                    "selected_resolved": chosen.get("resolved"),
                    "difficulty_bucket": bucket,
                }
            )
        rate = success_rate(picks) or 0
        policies[policy] = {
            "selected_resolved_rate": rate,
            "regret_to_oracle": oracle_success - rate,
            "lift_over_random": rate - (policies["random_pick"]["selected_resolved_rate_mean"] or 0),
            "task_coverage": len(picks),
            "by_difficulty_bucket": {
                bucket: {"task_count": len(rows), "selected_resolved_rate": success_rate(rows)}
                for bucket, rows in by_bucket.items()
            },
        }
    return {
        "num_tasks": len(task_ids),
        "random_trials": random_trials,
        "combined_signal_score_weights": COMBINED_SCORE_WEIGHTS,
        "policies": policies,
        "selected_sessions": selected_rows,
    }


def build_failure_mode_consistency(task_rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = []
    for task in task_rows:
        rows.append(
            {
                "task_id": task["task_id"],
                "repo": task.get("repo"),
                "difficulty_bucket": task.get("difficulty_bucket"),
                "task_success_rate": task.get("task_success_rate"),
                "failure_tag_entropy": task.get("failure_tag_entropy"),
                "dominant_failure_tag": task.get("dominant_failure_tag"),
                "dominant_failure_tag_rate": task.get("dominant_failure_tag_rate"),
                "failure_tag_counts": task.get("failure_tag_counts"),
            }
        )
    with_entropy = [row for row in rows if row.get("failure_tag_entropy") is not None]
    low = sorted(with_entropy, key=lambda row: (row["failure_tag_entropy"], -float(row.get("dominant_failure_tag_rate") or 0)))[:10]
    high = sorted(with_entropy, key=lambda row: row["failure_tag_entropy"], reverse=True)[:10]
    repo_values: dict[str, list[float]] = defaultdict(list)
    for row in with_entropy:
        repo_values[str(row["repo"])].append(float(row["failure_tag_entropy"]))
    by_bucket_tag: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        tag = row.get("dominant_failure_tag")
        if tag:
            by_bucket_tag[str(row.get("difficulty_bucket"))][str(tag)] += 1
    summary = {
        "task_count": len(rows),
        "tasks_with_failed_runs": len(with_entropy),
        "mean_entropy": mean([float(row["failure_tag_entropy"]) for row in with_entropy]),
        "low_entropy_examples": low,
        "high_entropy_examples": high,
        "repo_average_entropy": {repo: mean(values) for repo, values in sorted(repo_values.items())},
        "dominant_failure_tag_by_difficulty_bucket": {bucket: dict(counter) for bucket, counter in by_bucket_tag.items()},
    }
    return summary, rows


def simple_svg_bar(path: Path, title: str, items: list[tuple[str, float]], *, width: int = 900, height: int = 420) -> None:
    margin_l, margin_r, margin_t, margin_b = 220, 40, 50, 40
    plot_w = width - margin_l - margin_r
    bar_h = max(12, int((height - margin_t - margin_b) / max(1, len(items))) - 5)
    max_abs = max([abs(value) for _, value in items] + [1.0])
    zero_x = margin_l + (plot_w / 2 if any(value < 0 for _, value in items) else 0)
    scale = (plot_w / 2 if any(value < 0 for _, value in items) else plot_w) / max_abs
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{margin_l}" y="28" font-size="18" font-family="sans-serif" font-weight="700">{html.escape(title)}</text>',
        f'<line x1="{zero_x:.1f}" y1="{margin_t - 8}" x2="{zero_x:.1f}" y2="{height - margin_b}" stroke="#999"/>',
    ]
    for idx, (label, value) in enumerate(items):
        y = margin_t + idx * (bar_h + 5)
        x = zero_x if value >= 0 else zero_x + value * scale
        w = abs(value * scale)
        color = "#2f6f9f" if value >= 0 else "#b8564f"
        parts.append(f'<text x="12" y="{y + bar_h - 2}" font-size="11" font-family="sans-serif">{html.escape(label[:34])}</text>')
        parts.append(f'<rect x="{x:.1f}" y="{y}" width="{max(1,w):.1f}" height="{bar_h}" fill="{color}" opacity="0.85"/>')
        parts.append(f'<text x="{x + w + 4 if value >= 0 else x - 48:.1f}" y="{y + bar_h - 2}" font-size="10" font-family="sans-serif">{value:.3g}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def simple_svg_hist(path: Path, title: str, values_a: list[float], values_b: list[float], label_a: str, label_b: str) -> None:
    bins = 10
    vals = values_a + values_b
    if not vals:
        vals = [0.0]
    lo, hi = min(vals), max(vals)
    if lo == hi:
        hi = lo + 1
    def counts(values: list[float]) -> list[int]:
        out = [0] * bins
        for value in values:
            idx = min(bins - 1, int((value - lo) / (hi - lo) * bins))
            out[idx] += 1
        return out
    ca, cb = counts(values_a), counts(values_b)
    items = [(f"{lo + (hi-lo)*i/bins:.2g}-{lo + (hi-lo)*(i+1)/bins:.2g} {label_a}", ca[i]) for i in range(bins)]
    items += [(f"{lo + (hi-lo)*i/bins:.2g}-{lo + (hi-lo)*(i+1)/bins:.2g} {label_b}", cb[i]) for i in range(bins)]
    simple_svg_bar(path, title, [(label, float(value)) for label, value in items], height=620)


def write_figures(output_dir: Path, artifacts: dict[str, Any], records: list[dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    deltas = artifacts["within_task_deltas"]["signals"]
    simple_svg_bar(
        output_dir / "34_within_task_signal_deltas.svg",
        "Within-task success-better median deltas",
        [(row["signal"], row["median_success_better_delta"] or 0) for row in deltas],
        height=760,
    )
    simple_svg_bar(
        output_dir / "35_within_task_success_better_rate.svg",
        "Within-task success-better rate",
        [(row["signal"], row["success_better_rate"] or 0) for row in deltas],
        height=760,
    )
    mixed_task_ids = {row["task_id"] for row in artifacts["task_rows"] if row["has_success_and_failure"]}
    success_mixed = [row for row in records if row["task_id"] in mixed_task_ids and row.get("resolved") is True]
    failed_mixed = [row for row in records if row["task_id"] in mixed_task_ids and row.get("resolved") is False]
    simple_svg_hist(
        output_dir / "36_within_task_diff_similarity_distribution.svg",
        "Mixed-task diff similarity distribution",
        numeric_values(success_mixed, "diff_text_similarity_to_gold"),
        numeric_values(failed_mixed, "diff_text_similarity_to_gold"),
        "success",
        "failed",
    )
    simple_svg_hist(
        output_dir / "37_within_task_detour_distribution.svg",
        "Mixed-task detour distribution",
        numeric_values(success_mixed, "post_localization_detour_steps"),
        numeric_values(failed_mixed, "post_localization_detour_steps"),
        "success",
        "failed",
    )
    bucket_counts = artifacts["task_aggregate"]["difficulty_bucket_counts"]
    simple_svg_bar(output_dir / "38_task_difficulty_distribution.svg", "Task difficulty distribution", [(b, float(bucket_counts.get(b, 0))) for b in BUCKET_ORDER])
    difficulty_csv = artifacts["difficulty_csv_rows"]
    simple_svg_bar(
        output_dir / "39_signals_by_task_difficulty.svg",
        "Signals by task difficulty",
        [(f"{row['difficulty_bucket']} detour", row.get("post_localization_detour_steps_median") or 0) for row in difficulty_csv]
        + [(f"{row['difficulty_bucket']} diff", row.get("diff_text_similarity_to_gold_median") or 0) for row in difficulty_csv],
        height=620,
    )
    failure_tag_items = []
    for row in difficulty_csv:
        dist = row.get("failure_tag_distribution") or {}
        for tag, count in Counter(dist).most_common(4):
            failure_tag_items.append((f"{row['difficulty_bucket']}:{tag}", float(count)))
    simple_svg_bar(output_dir / "40_failure_tags_by_task_difficulty.svg", "Failure tags by task difficulty", failure_tag_items, height=720)
    pair_summary = artifacts["pair_summary"]
    simple_svg_bar(output_dir / "41_preference_pair_counts.svg", "Preference pair counts", [(k, float(v)) for k, v in pair_summary["pairs_by_type"].items()], height=520)
    simple_svg_bar(
        output_dir / "42_preference_pair_outcome_consistency.svg",
        "Preference pair outcome consistency",
        [("outcome_consistent_rate", float(pair_summary.get("outcome_consistent_rate") or 0))]
        + [(k, float(v)) for k, v in pair_summary["confidence_counts"].items()],
    )
    simple_svg_bar(output_dir / "43_preference_pair_coverage_by_difficulty.svg", "Preference pairs by difficulty", [(k, float(v)) for k, v in pair_summary["pair_coverage_by_difficulty"].items()])
    policies = artifacts["reranking"]["policies"]
    policy_items = []
    for policy, stats in policies.items():
        rate = stats.get("selected_resolved_rate")
        if rate is None:
            rate = stats.get("selected_resolved_rate_mean")
        policy_items.append((policy, float(rate or 0)))
    simple_svg_bar(output_dir / "44_best_of_9_reranking_success.svg", "Best-of-9 reranking success", policy_items, height=620)
    by_diff_items = []
    for policy, stats in policies.items():
        for bucket, bucket_stats in (stats.get("by_difficulty_bucket") or {}).items():
            by_diff_items.append((f"{policy}:{bucket}", float(bucket_stats.get("selected_resolved_rate") or 0)))
    simple_svg_bar(output_dir / "45_reranking_by_difficulty.svg", "Reranking by difficulty", by_diff_items[:40], height=900)
    regret_items = [(policy, float(stats.get("regret_to_oracle") or 0)) for policy, stats in policies.items() if "regret_to_oracle" in stats]
    simple_svg_bar(output_dir / "46_reranking_regret_to_oracle.svg", "Reranking regret to oracle", regret_items, height=620)
    entropy_rows = artifacts["failure_mode_rows"]
    simple_svg_hist(
        output_dir / "47_failure_mode_entropy_distribution.svg",
        "Failure mode entropy distribution",
        [float(row["failure_tag_entropy"]) for row in entropy_rows if row.get("failure_tag_entropy") is not None],
        [],
        "entropy",
        "",
    )
    simple_svg_bar(
        output_dir / "48_failure_mode_entropy_vs_success_rate.svg",
        "Entropy vs task success rate",
        [(str(row["task_id"])[-32:], float(row.get("failure_tag_entropy") or 0)) for row in sorted(entropy_rows, key=lambda r: float(r.get("task_success_rate") or 0))[:80]],
        height=1200,
    )
    dominant = Counter(str(row.get("dominant_failure_tag")) for row in entropy_rows if row.get("dominant_failure_tag"))
    simple_svg_bar(output_dir / "49_dominant_failure_tags_by_task.svg", "Dominant failure tags by task", [(k, float(v)) for k, v in dominant.most_common(20)], height=700)


def write_report(output_dir: Path, artifacts: dict[str, Any]) -> None:
    figures = [
        ("34_within_task_signal_deltas.svg", "Which signals still separate success from failure inside the same task?", "Positive values mean the successful runs look better after direction normalization."),
        ("35_within_task_success_better_rate.svg", "How often is the success side better for each signal?", "Values above 0.5 indicate the signal consistently favors successful trajectories."),
        ("36_within_task_diff_similarity_distribution.svg", "Do successful runs produce patches more similar to gold?", "Compare success and failure distributions within mixed-outcome tasks."),
        ("37_within_task_detour_distribution.svg", "Do failed runs wander more after gold localization?", "Longer detours indicate delayed conversion from localization to edit."),
        ("38_task_difficulty_distribution.svg", "How many tasks are all failed, mixed, easy, or all success?", "This defines where reranking and preference pairs are most informative."),
        ("39_signals_by_task_difficulty.svg", "How do key signals vary by task difficulty?", "Read across buckets to distinguish hard-task effects from trajectory-quality effects."),
        ("40_failure_tags_by_task_difficulty.svg", "Which failure tags dominate each difficulty bucket?", "Systematic buckets point to repeated failure mechanisms."),
        ("41_preference_pair_counts.svg", "How many RL-style preference pairs are available?", "Pairs are same-task only to avoid task difficulty confounds."),
        ("42_preference_pair_outcome_consistency.svg", "Are signal preferences aligned with final outcome?", "High consistency is better for using the signal as preference supervision."),
        ("43_preference_pair_coverage_by_difficulty.svg", "Which task buckets contribute preference pairs?", "Mixed and hard tasks usually carry the most useful contrast."),
        ("44_best_of_9_reranking_success.svg", "Which policy chooses the most successful sample?", "Compare fixed signal policies against random and oracle best-of-9."),
        ("45_reranking_by_difficulty.svg", "Where do reranking policies help?", "All-failed/all-success buckets have little room; mixed buckets matter most."),
        ("46_reranking_regret_to_oracle.svg", "How far is each policy from oracle best-of-9?", "Lower regret means better selection among sampled trajectories."),
        ("47_failure_mode_entropy_distribution.svg", "Are same-task failures consistent or diverse?", "Low entropy means repeated failure mode; high entropy means stochastic divergence."),
        ("48_failure_mode_entropy_vs_success_rate.svg", "How does entropy relate to success rate?", "High-entropy mixed tasks are promising for exploration and preference data."),
        ("49_dominant_failure_tags_by_task.svg", "Which primary failure tags dominate tasks?", "Top tags summarize recurring same-task failure modes."),
    ]
    aggregate = artifacts["task_aggregate"]
    pair_summary = artifacts["pair_summary"]
    policies = artifacts["reranking"]["policies"]
    best_policy = max(
        ((name, stats.get("selected_resolved_rate", stats.get("selected_resolved_rate_mean", 0))) for name, stats in policies.items()),
        key=lambda item: item[1] or 0,
    )
    lines = [
        "<!doctype html>",
        "<html><head><meta charset=\"utf-8\"><title>Repeated Sampling Analysis</title>",
        "<style>body{font-family:Arial,sans-serif;margin:24px;max-width:1100px} .fig-note{color:#555;margin:4px 0}.figure{margin:18px 0 36px} img{max-width:100%;border:1px solid #ddd} code{background:#f4f4f4;padding:2px 4px}</style>",
        "</head><body>",
        "<h1>Repeated Sampling Analysis</h1>",
        f"<p>Tasks: {aggregate['num_tasks']}; samples: {aggregate['num_samples']}; mean runs/task: {aggregate['mean_runs_per_task']:.2f}; mixed outcome tasks: {aggregate['mixed_outcome_tasks']}.</p>",
        f"<p>Preference pairs: {pair_summary['total_pairs']}; high confidence: {pair_summary['confidence_counts'].get('high', 0)}. Best policy: <code>{html.escape(best_policy[0])}</code> ({best_policy[1]:.3f}).</p>",
        "<h2>Artifacts</h2><ul>",
    ]
    for name in [
        "task_level_summary.csv",
        "within_task_paired_deltas.csv",
        "task_difficulty_summary.csv",
        "preference_pairs.jsonl",
        "reranking_policy_results.json",
        "failure_mode_consistency.csv",
    ]:
        lines.append(f'<li><a href="{name}">{name}</a></li>')
    lines.append("</ul>")
    lines.append("<h2>Figures</h2>")
    for fig, question, read_as in figures:
        lines.extend(
            [
                f'<section id="{fig[:-4]}">',
                f"<h3>{html.escape(fig[:-4])}</h3>",
                f'<p class="fig-note">Question: {html.escape(question)}</p>',
                f'<p class="fig-note">Read this as: {html.escape(read_as)}</p>',
                f'<div class="figure"><img src="{fig}" alt="{html.escape(fig)}"></div>',
                "</section>",
            ]
        )
    lines.append("</body></html>")
    (output_dir / "index.html").write_text("\n".join(lines), encoding="utf-8")


def run_analysis(
    *,
    signals_jsonl: Path,
    output_dir: Path,
    min_runs_per_task: int = 2,
    expected_runs_per_task: int = 9,
    random_trials: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    records = load_records(signals_jsonl)
    task_rows, task_aggregate = build_task_level_summary(
        records,
        expected_runs_per_task=expected_runs_per_task,
        min_runs_per_task=min_runs_per_task,
    )
    task_ids = {row["task_id"] for row in task_rows}
    filtered_records = [row for row in records if row["task_id"] in task_ids]
    within_task_deltas, within_task_rows = compute_within_task_deltas(filtered_records, task_rows)
    difficulty_json, difficulty_csv_rows = build_task_difficulty_summary(filtered_records, task_rows)
    pairs, pair_summary = build_preference_pairs(filtered_records, task_rows)
    reranking = run_reranking(filtered_records, task_rows, random_trials=random_trials, seed=seed)
    failure_mode_summary, failure_mode_rows = build_failure_mode_consistency(task_rows)
    artifacts = {
        "task_rows": task_rows,
        "task_aggregate": task_aggregate,
        "within_task_deltas": within_task_deltas,
        "within_task_rows": within_task_rows,
        "difficulty_json": difficulty_json,
        "difficulty_csv_rows": difficulty_csv_rows,
        "pairs": pairs,
        "pair_summary": pair_summary,
        "reranking": reranking,
        "failure_mode_summary": failure_mode_summary,
        "failure_mode_rows": failure_mode_rows,
    }
    write_jsonl(output_dir / "task_level_summary.jsonl", task_rows)
    write_csv(output_dir / "task_level_summary.csv", task_rows)
    write_json(output_dir / "task_level_aggregate.json", task_aggregate)
    write_json(output_dir / "within_task_paired_deltas.json", within_task_deltas)
    write_csv(output_dir / "within_task_paired_deltas.csv", within_task_deltas["signals"])
    write_csv(output_dir / "within_task_paired_deltas_per_task.csv", within_task_rows)
    write_json(output_dir / "task_difficulty_summary.json", difficulty_json)
    write_csv(output_dir / "task_difficulty_summary.csv", difficulty_csv_rows)
    write_jsonl(output_dir / "preference_pairs.jsonl", pairs)
    write_json(output_dir / "preference_pairs_summary.json", pair_summary)
    write_json(output_dir / "reranking_policy_results.json", {k: v for k, v in reranking.items() if k != "selected_sessions"})
    write_csv(output_dir / "reranking_selected_sessions.csv", reranking["selected_sessions"])
    write_json(output_dir / "failure_mode_consistency.json", failure_mode_summary)
    write_csv(output_dir / "failure_mode_consistency.csv", failure_mode_rows)
    write_figures(output_dir, artifacts, filtered_records)
    write_report(output_dir, artifacts)
    return {
        "task_level": task_aggregate,
        "within_task": {"num_mixed_tasks": within_task_deltas["num_mixed_tasks"]},
        "preference_pairs": pair_summary,
        "reranking": {k: v for k, v in reranking.items() if k != "selected_sessions"},
        "output_dir": str(output_dir),
    }


def main() -> None:
    args = parse_args()
    summary = run_analysis(
        signals_jsonl=args.signals_jsonl,
        output_dir=args.output_dir,
        min_runs_per_task=args.min_runs_per_task,
        expected_runs_per_task=args.expected_runs_per_task,
        random_trials=args.random_trials,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
