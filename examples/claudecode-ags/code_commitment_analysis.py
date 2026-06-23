#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import html
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean as stat_mean
from typing import Any


MISSING_STRINGS = {"", "none", "null", "nan", "na"}
BUCKET_ORDER = ["all_failed", "hard", "mixed", "easy", "all_success"]
TCI_BUCKETS = ["low", "medium", "high", "very_high"]

BOOL_FIELDS = {
    "resolved",
    "localized_any_gold_file",
    "edited_any_gold_file",
    "targeted_validation_after_gold_edit",
    "validation_after_gold_edit",
    "agent_edit_near_gold_hunk",
    "gold_hunk_overlap_any",
    "submitted_after_passing_validation",
    "submitted_after_failing_validation",
    "has_validation_improvement",
    "has_validation_regression",
    "commitment_retained",
    "reran_targeted_validation_after_feedback_edit",
}

NUMERIC_FIELDS = {
    "total_steps",
    "final_step",
    "submit_step",
    "first_gold_localization_step",
    "first_gold_edit_step",
    "first_targeted_validation_after_gold_edit_step",
    "first_validation_after_gold_edit_step",
    "localize_to_gold_edit_delay",
    "gold_edit_to_end_delay",
    "post_localization_detour_steps",
    "post_localization_target_focus_ratio",
    "post_localization_non_target_context_ratio",
    "post_gold_edit_thrash_signal_count",
    "post_targeted_validation_thrash_count",
    "non_gold_edit_count",
    "patch_size_ratio_agent_to_gold",
    "diff_text_similarity_to_gold",
    "targeted_validation_event_count_after_gold_edit",
    "gold_hunk_overlap_ratio",
}

TCI_THRESHOLDS = {
    "detour_scale": 30.0,
    "post_gold_thrash_scale": 3.0,
    "post_targeted_thrash_scale": 3.0,
    "non_gold_edit_scale": 2.0,
    "patch_size_log_error_scale": math.log(4.0),
    "commitment_lost_non_gold_edit_threshold": 2,
    "commitment_lost_non_target_context_threshold": 0.8,
}

TCI_WEIGHTS = {
    "tci_process_only": {
        "localized_any_gold_file": 1.0,
        "edited_any_gold_file": 1.2,
        "targeted_validation_after_gold_edit": 1.2,
        "post_localization_target_focus_ratio": 1.0,
        "submitted_after_passing_validation": 0.8,
        "has_validation_improvement": 0.8,
        "post_localization_detour_inverse": 1.0,
        "post_gold_edit_thrash_inverse": 1.0,
        "post_targeted_validation_thrash_inverse": 0.8,
        "non_gold_edit_inverse": 0.8,
        "submitted_after_failing_validation_inverse": 0.8,
    },
    "tci_region_commitment": {
        "localized_any_gold_file": 0.8,
        "edited_any_gold_file": 1.0,
        "targeted_validation_after_gold_edit": 1.0,
        "post_localization_target_focus_ratio": 0.8,
        "agent_edit_near_gold_hunk": 1.4,
        "gold_hunk_overlap_any": 1.4,
        "post_localization_detour_inverse": 0.8,
        "post_gold_edit_thrash_inverse": 0.8,
        "non_gold_edit_inverse": 0.6,
    },
    "tci_full_diagnostic": {
        "localized_any_gold_file": 0.7,
        "edited_any_gold_file": 0.9,
        "targeted_validation_after_gold_edit": 1.0,
        "post_localization_target_focus_ratio": 0.7,
        "agent_edit_near_gold_hunk": 1.3,
        "gold_hunk_overlap_any": 1.3,
        "submitted_after_passing_validation": 0.7,
        "has_validation_improvement": 0.7,
        "post_localization_detour_inverse": 0.8,
        "post_gold_edit_thrash_inverse": 0.8,
        "post_targeted_validation_thrash_inverse": 0.7,
        "non_gold_edit_inverse": 0.6,
        "patch_size_abs_log_error_inverse": 0.8,
        "submitted_after_failing_validation_inverse": 0.7,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build fixed-harness target commitment analysis.")
    parser.add_argument("--signals-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-runs-per-task", type=int, default=9)
    return parser.parse_args()


def maybe_json(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped or stripped.lower() in MISSING_STRINGS:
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
        if math.isnan(float(value)):
            return None
        return bool(value)
    lowered = str(value).strip().lower()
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
    try:
        out = float(value)
    except Exception:
        return None
    return None if math.isnan(out) or math.isinf(out) else out


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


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


def normalize_record(row: dict[str, Any]) -> dict[str, Any]:
    record = {key: maybe_json(value) for key, value in row.items()}
    session_id = str(record.get("session_id") or "")
    task_id = str(record.get("task_id") or record.get("instance_id") or session_id)
    record["task_id"] = task_id
    record["instance_id"] = str(record.get("instance_id") or task_id)
    record["repo"] = str(record.get("repo") or task_id.split("__", 1)[0])
    record["session_id"] = session_id or task_id
    for field in BOOL_FIELDS:
        if field in record:
            record[field] = to_bool(record.get(field))
    for field in NUMERIC_FIELDS:
        if field in record:
            record[field] = to_float(record.get(field))
    ratio = to_float(record.get("patch_size_ratio_agent_to_gold"))
    record["patch_size_abs_log_error"] = abs(math.log(ratio)) if ratio and ratio > 0 else None
    return record


def load_records(path: Path) -> list[dict[str, Any]]:
    return [normalize_record(row) for row in read_jsonl(path)]


def group_by_task(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record["task_id"])].append(record)
    return grouped


def difficulty_bucket(success_count: int, expected_runs: int, num_runs: int) -> str:
    if success_count == 0:
        return "all_failed"
    if success_count == num_runs:
        return "all_success"
    rate = success_count / max(1, expected_runs or num_runs)
    if rate <= 3 / 9:
        return "hard"
    if rate <= 5 / 9:
        return "mixed"
    return "easy"


def task_rows(records: list[dict[str, Any]], expected_runs: int) -> list[dict[str, Any]]:
    rows = []
    for task_id, task_records in sorted(group_by_task(records).items()):
        success = sum(1 for row in task_records if row.get("resolved") is True)
        failed = sum(1 for row in task_records if row.get("resolved") is False)
        rows.append(
            {
                "task_id": task_id,
                "repo": task_records[0].get("repo"),
                "num_runs": len(task_records),
                "success_count": success,
                "failure_count": failed,
                "task_success_rate": success / len(task_records) if task_records else None,
                "has_success_and_failure": success > 0 and failed > 0,
                "difficulty_bucket": difficulty_bucket(success, expected_runs, len(task_records)),
            }
        )
    return rows


def bool_score(row: dict[str, Any], field: str) -> tuple[float, bool]:
    value = to_bool(row.get(field))
    if value is None:
        return 0.5, True
    return (1.0 if value else 0.0), False


def ratio_score(row: dict[str, Any], field: str) -> tuple[float, bool]:
    value = to_float(row.get(field))
    if value is None:
        return 0.5, True
    return clamp(value), False


def inverse_count_score(row: dict[str, Any], field: str, scale: float) -> tuple[float, bool]:
    value = to_float(row.get(field))
    if value is None:
        return 0.5, True
    return 1.0 / (1.0 + max(0.0, value) / scale), False


def component_scores(row: dict[str, Any]) -> tuple[dict[str, float], list[str]]:
    components: dict[str, float] = {}
    missing: list[str] = []
    for field in [
        "localized_any_gold_file",
        "edited_any_gold_file",
        "targeted_validation_after_gold_edit",
        "agent_edit_near_gold_hunk",
        "gold_hunk_overlap_any",
        "submitted_after_passing_validation",
        "has_validation_improvement",
    ]:
        components[field], is_missing = bool_score(row, field)
        if is_missing:
            missing.append(field)
    components["post_localization_target_focus_ratio"], is_missing = ratio_score(row, "post_localization_target_focus_ratio")
    if is_missing:
        missing.append("post_localization_target_focus_ratio")
    components["post_localization_detour_inverse"], is_missing = inverse_count_score(
        row, "post_localization_detour_steps", TCI_THRESHOLDS["detour_scale"]
    )
    if is_missing:
        missing.append("post_localization_detour_steps")
    components["post_gold_edit_thrash_inverse"], is_missing = inverse_count_score(
        row, "post_gold_edit_thrash_signal_count", TCI_THRESHOLDS["post_gold_thrash_scale"]
    )
    if is_missing:
        missing.append("post_gold_edit_thrash_signal_count")
    components["post_targeted_validation_thrash_inverse"], is_missing = inverse_count_score(
        row, "post_targeted_validation_thrash_count", TCI_THRESHOLDS["post_targeted_thrash_scale"]
    )
    if is_missing:
        missing.append("post_targeted_validation_thrash_count")
    components["non_gold_edit_inverse"], is_missing = inverse_count_score(row, "non_gold_edit_count", TCI_THRESHOLDS["non_gold_edit_scale"])
    if is_missing:
        missing.append("non_gold_edit_count")
    components["patch_size_abs_log_error_inverse"], is_missing = inverse_count_score(
        row, "patch_size_abs_log_error", TCI_THRESHOLDS["patch_size_log_error_scale"]
    )
    if is_missing:
        missing.append("patch_size_abs_log_error")
    fail_after_submit, is_missing = bool_score(row, "submitted_after_failing_validation")
    components["submitted_after_failing_validation_inverse"] = 1.0 - fail_after_submit
    if is_missing:
        missing.append("submitted_after_failing_validation")
    return components, sorted(set(missing))


def weighted_score(components: dict[str, float], weights: dict[str, float]) -> float:
    denom = sum(weights.values())
    return sum(components.get(name, 0.5) * weight for name, weight in weights.items()) / denom if denom else 0.0


def tci_bucket(score: float) -> str:
    if score < 0.4:
        return "low"
    if score < 0.65:
        return "medium"
    if score < 0.8:
        return "high"
    return "very_high"


def add_commitment_scores(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for raw in records:
        row = normalize_record(raw)
        components, missing = component_scores(row)
        tci_scores = {name: weighted_score(components, weights) for name, weights in TCI_WEIGHTS.items()}
        row.update(tci_scores)
        row["tci_bucket"] = tci_bucket(row["tci_full_diagnostic"])
        row["tci_components"] = {name: {key: components.get(key, 0.5) for key in weights} for name, weights in TCI_WEIGHTS.items()}
        row["tci_missing_components"] = missing
        out.append(row)
    return out


def add_event(sequence: list[dict[str, Any]], step: float | None, event: str) -> None:
    if step is not None:
        sequence.append({"step": step, "event": event})


def build_commitment_states(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    state_counter: Counter[str] = Counter()
    retained_counter: Counter[str] = Counter()
    for raw in records:
        row = dict(raw)
        first_loc = to_float(row.get("first_gold_localization_step"))
        first_gold_edit = to_float(row.get("first_gold_edit_step"))
        first_targeted = to_float(row.get("first_targeted_validation_after_gold_edit_step"))
        final_step = to_float(row.get("final_step"))
        near = to_bool(row.get("agent_edit_near_gold_hunk")) is True
        hunk = to_bool(row.get("gold_hunk_overlap_any")) is True
        focus = to_float(row.get("post_localization_target_focus_ratio"))
        first_near = first_gold_edit if near else None
        first_hunk = first_gold_edit if hunk else None
        if first_near is not None:
            first_commit = first_near
        elif first_hunk is not None:
            first_commit = first_hunk
        elif first_gold_edit is not None and focus is not None and focus >= 0.6:
            first_commit = first_gold_edit
        else:
            first_commit = None
        confirmed = first_targeted if first_commit is not None and first_targeted is not None and first_targeted >= first_commit else None
        non_gold = to_float(row.get("non_gold_edit_count")) or 0
        non_target_context = to_float(row.get("post_localization_non_target_context_ratio"))
        lost = None
        if first_commit is not None:
            if non_gold >= TCI_THRESHOLDS["commitment_lost_non_gold_edit_threshold"]:
                lost = min(final_step or first_commit, first_commit + 1 + non_gold)
            elif non_target_context is not None and non_target_context >= TCI_THRESHOLDS["commitment_lost_non_target_context_threshold"]:
                lost = min(final_step or first_commit, first_commit + 1)
        if first_loc is None:
            state = "never_localized"
        elif first_gold_edit is None:
            state = "localized_only"
        elif first_commit is None:
            state = "validated_commitment" if first_targeted is not None else "file_committed"
        elif lost is not None:
            state = "commitment_lost"
        elif confirmed is not None:
            state = "commitment_confirmed"
        elif near or hunk:
            state = "region_committed"
        else:
            state = "file_committed"
        sequence: list[dict[str, Any]] = []
        add_event(sequence, 0.0, "start")
        add_event(sequence, first_loc, "gold_localized")
        add_event(sequence, first_gold_edit, "gold_file_edit")
        add_event(sequence, first_commit, "commitment")
        add_event(sequence, confirmed, "commitment_confirmed")
        add_event(sequence, lost, "commitment_lost")
        add_event(sequence, final_step, "end")
        sequence = sorted(sequence, key=lambda item: (item["step"], item["event"]))
        row.update(
            {
                "first_near_gold_hunk_edit_step": first_near,
                "first_gold_hunk_overlap_edit_step": first_hunk,
                "first_commitment_step": first_commit,
                "commitment_confirmed_step": confirmed,
                "commitment_lost_step": lost,
                "final_commitment_state": state,
                "time_localization_to_commitment": first_commit - first_loc if first_commit is not None and first_loc is not None else None,
                "time_commitment_to_validation": first_targeted - first_commit if first_commit is not None and first_targeted is not None else None,
                "time_commitment_to_end": final_step - first_commit if first_commit is not None and final_step is not None else None,
                "commitment_retained": first_commit is not None and lost is None,
                "commitment_state_sequence": sequence,
            }
        )
        state_counter[state] += 1
        retained_counter[str(row["commitment_retained"])] += 1
        rows.append(row)
    by_state: dict[str, dict[str, Any]] = {}
    for state in state_counter:
        state_rows = [row for row in rows if row["final_commitment_state"] == state]
        by_state[state] = {
            "count": len(state_rows),
            "success_rate": success_rate(state_rows),
            "median_first_commitment_step": median(numeric_values(state_rows, "first_commitment_step")),
        }
    summary = {
        "thresholds": TCI_THRESHOLDS,
        "state_counts": dict(state_counter),
        "state_summary": by_state,
        "commitment_retained_counts": dict(retained_counter),
        "commitment_retained_success_rate": success_rate([row for row in rows if row.get("commitment_retained") is True]),
        "commitment_not_retained_success_rate": success_rate([row for row in rows if row.get("commitment_retained") is not True]),
    }
    return rows, summary


def numeric_values(rows: list[dict[str, Any]], field: str) -> list[float]:
    values = []
    for row in rows:
        value = to_float(row.get(field))
        if value is not None:
            values.append(value)
    return values


def success_rate(rows: list[dict[str, Any]]) -> float | None:
    return sum(1 for row in rows if row.get("resolved") is True) / len(rows) if rows else None


def divergence_type(success_rows: list[dict[str, Any]], failed_rows: list[dict[str, Any]]) -> str:
    succ_region_rate = mean([to_float(row.get("first_commitment_step")) is not None for row in success_rows])  # type: ignore[arg-type]
    fail_region_rate = mean([to_float(row.get("first_commitment_step")) is not None for row in failed_rows])  # type: ignore[arg-type]
    succ_commit = median(numeric_values(success_rows, "first_commitment_step"))
    fail_commit = median(numeric_values(failed_rows, "first_commitment_step"))
    succ_detour = median(numeric_values(success_rows, "post_localization_detour_steps")) or 0
    fail_detour = median(numeric_values(failed_rows, "post_localization_detour_steps")) or 0
    fail_near = mean([1.0 if to_bool(row.get("agent_edit_near_gold_hunk")) else 0.0 for row in failed_rows]) or 0
    fail_lost = mean([1.0 if row.get("final_commitment_state") == "commitment_lost" else 0.0 for row in failed_rows]) or 0
    fail_feedback_unused = mean([1.0 if "targeted_feedback_not_used" in (row.get("failure_tags") or []) else 0.0 for row in failed_rows]) or 0
    fail_thrash = median(numeric_values(failed_rows, "post_targeted_validation_thrash_count")) or 0
    succ_thrash = median(numeric_values(success_rows, "post_targeted_validation_thrash_count")) or 0
    if (succ_region_rate or 0) >= 0.5 and (fail_region_rate or 0) < 0.5:
        return "success_committed_failed_never_committed"
    if succ_commit is not None and fail_commit is not None and fail_commit - succ_commit >= 10:
        return "success_committed_earlier"
    if fail_detour - succ_detour >= 10:
        return "failed_post_localization_detour"
    if fail_near < 0.5 and any(row.get("edited_any_gold_file") is True for row in failed_rows):
        return "failed_wrong_region_commitment"
    if fail_lost >= 0.5:
        return "failed_commit_then_drift"
    if fail_feedback_unused >= 0.5:
        return "failed_feedback_not_used"
    if fail_thrash - succ_thrash >= 2:
        return "failed_heavy_repair_loop"
    return "no_clear_divergence"


def build_same_task_divergence(records: list[dict[str, Any]], expected_runs_per_task: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tasks = task_rows(records, expected_runs_per_task)
    task_by_id = {row["task_id"]: row for row in tasks}
    grouped = group_by_task(records)
    rows = []
    for task_id, group in sorted(grouped.items()):
        task = task_by_id[task_id]
        if not task["has_success_and_failure"]:
            continue
        success_rows = [row for row in group if row.get("resolved") is True]
        failed_rows = [row for row in group if row.get("resolved") is False]
        dtype = divergence_type(success_rows, failed_rows)
        counts = Counter()
        for success in success_rows:
            for failed in failed_rows:
                counts[divergence_type([success], [failed])] += 1
        success_tci = median(numeric_values(success_rows, "tci_full_diagnostic"))
        failed_tci = median(numeric_values(failed_rows, "tci_full_diagnostic"))
        ex_success = min(success_rows, key=lambda row: abs((to_float(row.get("tci_full_diagnostic")) or 0) - (success_tci or 0)))
        ex_failed = min(failed_rows, key=lambda row: abs((to_float(row.get("tci_full_diagnostic")) or 0) - (failed_tci or 0)))
        rows.append(
            {
                "task_id": task_id,
                "repo": group[0].get("repo"),
                "difficulty_bucket": task["difficulty_bucket"],
                "success_count": task["success_count"],
                "failure_count": task["failure_count"],
                "dominant_divergence_type": dtype,
                "divergence_type_counts": dict(counts),
                "median_success_first_commitment_step": median(numeric_values(success_rows, "first_commitment_step")),
                "median_failed_first_commitment_step": median(numeric_values(failed_rows, "first_commitment_step")),
                "median_success_tci": success_tci,
                "median_failed_tci": failed_tci,
                "median_success_target_focus": median(numeric_values(success_rows, "post_localization_target_focus_ratio")),
                "median_failed_target_focus": median(numeric_values(failed_rows, "post_localization_target_focus_ratio")),
                "median_success_post_target_thrash": median(numeric_values(success_rows, "post_targeted_validation_thrash_count")),
                "median_failed_post_target_thrash": median(numeric_values(failed_rows, "post_targeted_validation_thrash_count")),
                "example_success_session_id": ex_success.get("session_id"),
                "example_failed_session_id": ex_failed.get("session_id"),
                "evidence_summary": (
                    f"{dtype}: success median TCI={success_tci}, failed median TCI={failed_tci}; "
                    f"success commit={median(numeric_values(success_rows, 'first_commitment_step'))}, "
                    f"failed commit={median(numeric_values(failed_rows, 'first_commitment_step'))}."
                ),
            }
        )
    aggregate = {
        "mixed_task_count": len(rows),
        "divergence_type_distribution": dict(Counter(row["dominant_divergence_type"] for row in rows)),
        "divergence_by_task_difficulty": {
            bucket: dict(Counter(row["dominant_divergence_type"] for row in rows if row["difficulty_bucket"] == bucket))
            for bucket in BUCKET_ORDER
        },
        "divergence_by_repo": {
            repo: dict(Counter(row["dominant_divergence_type"] for row in rows if row["repo"] == repo))
            for repo in sorted({str(row["repo"]) for row in rows})
        },
    }
    return rows, aggregate


def reward_values(row: dict[str, Any]) -> dict[str, float]:
    values = {
        "reward_localization": 1.0 if row.get("localized_any_gold_file") is True else 0.0,
        "reward_gold_edit": 1.0 if row.get("edited_any_gold_file") is True else 0.0,
        "reward_targeted_validation": 1.0 if row.get("targeted_validation_after_gold_edit") is True else 0.0,
        "reward_near_hunk": 1.0 if row.get("agent_edit_near_gold_hunk") is True else 0.0,
        "reward_region_commitment": 1.0 if row.get("final_commitment_state") in {"region_committed", "validated_commitment", "commitment_confirmed"} and row.get("commitment_retained") is True else 0.0,
        "reward_tci_process_only": to_float(row.get("tci_process_only")) or 0.0,
        "reward_tci_region_commitment": to_float(row.get("tci_region_commitment")) or 0.0,
        "penalty_detour": 1.0 - (component_scores(row)[0]["post_localization_detour_inverse"]),
        "penalty_heavy_thrash": 1.0 - (component_scores(row)[0]["post_gold_edit_thrash_inverse"]),
        "penalty_non_target_expansion": 1.0 - (component_scores(row)[0]["non_gold_edit_inverse"]),
    }
    values["combined_commitment_reward"] = (
        0.25 * values["reward_tci_process_only"]
        + 0.35 * values["reward_tci_region_commitment"]
        + 0.25 * values["reward_region_commitment"]
        - 0.10 * values["penalty_heavy_thrash"]
        - 0.05 * values["penalty_non_target_expansion"]
    )
    return {key: clamp(value, -1.0, 1.0) for key, value in values.items()}


def build_process_reward_sanity(records: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    reward_names = list(reward_values(records[0]).keys()) if records else []
    reward_by_session = {row["session_id"]: reward_values(row) for row in records}
    reward_summary: dict[str, Any] = {}
    for reward in reward_names:
        resolved_values = [reward_by_session[row["session_id"]][reward] for row in records if row.get("resolved") is True]
        failed_values = [reward_by_session[row["session_id"]][reward] for row in records if row.get("resolved") is False]
        values = resolved_values + failed_values
        hi = sum(1 for row in records if reward_by_session[row["session_id"]][reward] >= 0.75)
        low = sum(1 for row in records if reward_by_session[row["session_id"]][reward] <= 0.25)
        high_failed = sum(1 for row in records if row.get("resolved") is False and reward_by_session[row["session_id"]][reward] >= 0.75)
        low_success = sum(1 for row in records if row.get("resolved") is True and reward_by_session[row["session_id"]][reward] <= 0.25)
        reward_summary[reward] = {
            "mean_resolved": mean(resolved_values),
            "mean_failed": mean(failed_values),
            "high_reward_count": hi,
            "low_reward_count": low,
            "false_positive_rate": high_failed / max(1, len(failed_values)),
            "false_negative_rate": low_success / max(1, len(resolved_values)),
            "saturation_rate": max(hi, low) / max(1, len(values)),
        }
    pair_rows = []
    grouped = group_by_task(records)
    for reward in reward_names:
        correct = 0
        total = 0
        for task_id, rows in grouped.items():
            successes = [row for row in rows if row.get("resolved") is True]
            failures = [row for row in rows if row.get("resolved") is False]
            for success in successes:
                for failure in failures:
                    success_value = reward_by_session[success["session_id"]][reward]
                    failure_value = reward_by_session[failure["session_id"]][reward]
                    if success_value == failure_value:
                        continue
                    total += 1
                    if success_value > failure_value:
                        correct += 1
                    pair_rows.append(
                        {
                            "task_id": task_id,
                            "repo": success.get("repo"),
                            "reward": reward,
                            "success_session_id": success.get("session_id"),
                            "failed_session_id": failure.get("session_id"),
                            "success_reward": success_value,
                            "failed_reward": failure_value,
                            "outcome_consistent": success_value > failure_value,
                        }
                    )
        reward_summary[reward]["within_task_preference_accuracy"] = correct / total if total else None
        reward_summary[reward]["within_task_pair_count"] = total
    return {"thresholds": TCI_THRESHOLDS, "rewards": reward_summary}, pair_rows


def build_tci_aggregate(records: list[dict[str, Any]], expected_runs: int) -> dict[str, Any]:
    tasks = task_rows(records, expected_runs)
    task_by_id = {task["task_id"]: task for task in tasks}
    by_bucket = Counter(row["tci_bucket"] for row in records)
    bucket_success = {
        bucket: success_rate([row for row in records if row["tci_bucket"] == bucket])
        for bucket in TCI_BUCKETS
    }
    by_outcome = {
        "resolved": {
            score: median(numeric_values([row for row in records if row.get("resolved") is True], score))
            for score in TCI_WEIGHTS
        },
        "failed": {
            score: median(numeric_values([row for row in records if row.get("resolved") is False], score))
            for score in TCI_WEIGHTS
        },
    }
    by_difficulty = {}
    for bucket in BUCKET_ORDER:
        rows = [row for row in records if task_by_id.get(row["task_id"], {}).get("difficulty_bucket") == bucket]
        by_difficulty[bucket] = {
            "session_count": len(rows),
            "success_rate": success_rate(rows),
            "median_tci_full_diagnostic": median(numeric_values(rows, "tci_full_diagnostic")),
        }
    mixed_task_deltas = []
    for task_id, rows in group_by_task(records).items():
        success_rows = [row for row in rows if row.get("resolved") is True]
        failed_rows = [row for row in rows if row.get("resolved") is False]
        if not success_rows or not failed_rows:
            continue
        succ = median(numeric_values(success_rows, "tci_full_diagnostic"))
        fail = median(numeric_values(failed_rows, "tci_full_diagnostic"))
        if succ is not None and fail is not None:
            mixed_task_deltas.append(succ - fail)
    high_failed = [case_row(row) for row in records if row.get("resolved") is False and to_float(row.get("tci_full_diagnostic")) is not None and row["tci_full_diagnostic"] >= 0.8]
    low_success = [case_row(row) for row in records if row.get("resolved") is True and to_float(row.get("tci_full_diagnostic")) is not None and row["tci_full_diagnostic"] < 0.4]
    return {
        "score_weights": TCI_WEIGHTS,
        "thresholds": TCI_THRESHOLDS,
        "bucket_counts": dict(by_bucket),
        "bucket_success_rate": bucket_success,
        "tci_by_outcome_median": by_outcome,
        "tci_by_task_difficulty": by_difficulty,
        "within_task_tci_delta_median": median(mixed_task_deltas),
        "within_task_tci_delta_mean": mean(mixed_task_deltas),
        "high_tci_failed_count": len(high_failed),
        "low_tci_success_count": len(low_success),
        "high_tci_failed_examples": high_failed[:20],
        "low_tci_success_examples": low_success[:20],
    }


def case_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "session_id": row.get("session_id"),
        "task_id": row.get("task_id"),
        "repo": row.get("repo"),
        "resolved": row.get("resolved"),
        "tci_process_only": row.get("tci_process_only"),
        "tci_region_commitment": row.get("tci_region_commitment"),
        "tci_full_diagnostic": row.get("tci_full_diagnostic"),
        "final_commitment_state": row.get("final_commitment_state"),
        "first_commitment_step": row.get("first_commitment_step"),
        "targeted_validation_after_gold_edit": row.get("targeted_validation_after_gold_edit"),
        "diff_text_similarity_to_gold": row.get("diff_text_similarity_to_gold"),
        "primary_failure_tag": row.get("primary_failure_tag"),
    }


def build_false_positive_negative_cases(records: list[dict[str, Any]]) -> dict[str, Any]:
    high_failed = [case_row(row) for row in records if row.get("resolved") is False and (to_float(row.get("tci_full_diagnostic")) or 0) >= 0.8]
    low_success = [case_row(row) for row in records if row.get("resolved") is True and (to_float(row.get("tci_full_diagnostic")) or 1) < 0.4]
    process_high_failed = [case_row(row) for row in records if row.get("resolved") is False and (to_float(row.get("tci_process_only")) or 0) >= 0.8]
    region_low_success = [case_row(row) for row in records if row.get("resolved") is True and (to_float(row.get("tci_region_commitment")) or 1) < 0.4]
    return {
        "high_tci_failed": high_failed[:50],
        "low_tci_success": low_success[:50],
        "process_good_but_failed": process_high_failed[:50],
        "region_weak_but_succeeded": region_low_success[:50],
        "counts": {
            "high_tci_failed": len(high_failed),
            "low_tci_success": len(low_success),
            "process_good_but_failed": len(process_high_failed),
            "region_weak_but_succeeded": len(region_low_success),
        },
    }


def build_tci_reranking(records: list[dict[str, Any]]) -> dict[str, Any]:
    grouped = group_by_task(records)
    task_ids = sorted(grouped)
    random_rate = mean([success_rate(rows) or 0 for rows in grouped.values()]) or 0.0
    oracle_rate = sum(1 for rows in grouped.values() if any(row.get("resolved") is True for row in rows)) / max(1, len(grouped))
    policies: dict[str, dict[str, Any]] = {
        "random_pick_expected": {
            "selected_resolved_rate": random_rate,
            "task_coverage": len(task_ids),
            "regret_to_oracle": oracle_rate - random_rate,
        },
        "oracle_best_of_n": {
            "selected_resolved_rate": oracle_rate,
            "task_coverage": len(task_ids),
            "regret_to_oracle": 0.0,
        },
    }
    selected_rows = []
    for policy, score_field in [
        ("highest_tci_process_only", "tci_process_only"),
        ("highest_tci_region_commitment", "tci_region_commitment"),
        ("highest_tci_full_diagnostic", "tci_full_diagnostic"),
    ]:
        picks = []
        for task_id in task_ids:
            chosen = max(grouped[task_id], key=lambda row: to_float(row.get(score_field)) or -1.0)
            picks.append(chosen)
            selected_rows.append(
                {
                    "policy": policy,
                    "task_id": task_id,
                    "repo": chosen.get("repo"),
                    "selected_session_id": chosen.get("session_id"),
                    "selected_resolved": chosen.get("resolved"),
                    "score_field": score_field,
                    "score_value": chosen.get(score_field),
                }
            )
        rate = success_rate(picks) or 0.0
        policies[policy] = {
            "selected_resolved_rate": rate,
            "task_coverage": len(picks),
            "lift_over_random": rate - random_rate,
            "regret_to_oracle": oracle_rate - rate,
        }
    return {
        "num_tasks": len(task_ids),
        "policies": policies,
        "selected_sessions": selected_rows,
    }


def simple_svg_bar(path: Path, title: str, items: list[tuple[str, float]], *, width: int = 940, height: int = 460) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    margin_l, margin_r, margin_t, margin_b = 250, 50, 52, 40
    plot_w = width - margin_l - margin_r
    bar_h = max(12, int((height - margin_t - margin_b) / max(1, len(items))) - 5)
    max_v = max([abs(value) for _, value in items] + [1.0])
    zero_x = margin_l + (plot_w / 2 if any(value < 0 for _, value in items) else 0)
    scale = (plot_w / 2 if any(value < 0 for _, value in items) else plot_w) / max_v
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fff"/>',
        f'<text x="16" y="28" font-size="18" font-family="sans-serif" font-weight="700">{html.escape(title)}</text>',
        f'<line x1="{zero_x:.1f}" y1="{margin_t-8}" x2="{zero_x:.1f}" y2="{height-margin_b}" stroke="#999"/>',
    ]
    for idx, (label, value) in enumerate(items):
        y = margin_t + idx * (bar_h + 5)
        x = zero_x if value >= 0 else zero_x + value * scale
        w = abs(value * scale)
        parts.append(f'<text x="12" y="{y + bar_h - 2}" font-size="11" font-family="sans-serif">{html.escape(str(label)[:38])}</text>')
        parts.append(f'<rect x="{x:.1f}" y="{y}" width="{max(1,w):.1f}" height="{bar_h}" fill="#386f8f" opacity="0.86"/>')
        parts.append(f'<text x="{x + w + 5 if value >= 0 else x - 54:.1f}" y="{y + bar_h - 2}" font-size="10" font-family="sans-serif">{value:.3g}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def simple_svg_scatter(path: Path, title: str, rows: list[dict[str, Any]], x_field: str, y_field: str) -> None:
    width, height = 900, 520
    margin_l, margin_r, margin_t, margin_b = 70, 30, 54, 58
    xs = numeric_values(rows, x_field)
    ys = numeric_values(rows, y_field)
    if not xs or not ys:
        simple_svg_bar(path, title, [("no data", 0.0)])
        return
    xlo, xhi = min(xs), max(xs)
    ylo, yhi = min(ys), max(ys)
    if xlo == xhi:
        xhi = xlo + 1
    if ylo == yhi:
        yhi = ylo + 1
    def sx(v: float) -> float:
        return margin_l + (v - xlo) / (xhi - xlo) * (width - margin_l - margin_r)
    def sy(v: float) -> float:
        return height - margin_b - (v - ylo) / (yhi - ylo) * (height - margin_t - margin_b)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fff"/>',
        f'<text x="16" y="28" font-size="18" font-family="sans-serif" font-weight="700">{html.escape(title)}</text>',
        f'<line x1="{margin_l}" y1="{height-margin_b}" x2="{width-margin_r}" y2="{height-margin_b}" stroke="#777"/>',
        f'<line x1="{margin_l}" y1="{margin_t}" x2="{margin_l}" y2="{height-margin_b}" stroke="#777"/>',
        f'<text x="{width/2-80:.0f}" y="{height-16}" font-size="12" font-family="sans-serif">{html.escape(x_field)}</text>',
        f'<text x="12" y="{margin_t-12}" font-size="12" font-family="sans-serif">{html.escape(y_field)}</text>',
    ]
    for row in rows:
        x = to_float(row.get(x_field))
        y = to_float(row.get(y_field))
        if x is None or y is None:
            continue
        color = "#2f8f5b" if row.get("resolved") is True else "#b8564f"
        parts.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3" fill="{color}" opacity="0.55"/>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def write_figures(output_dir: Path, records: list[dict[str, Any]], tci_aggregate: dict[str, Any], state_summary: dict[str, Any], divergence_aggregate: dict[str, Any], reward_summary: dict[str, Any]) -> None:
    simple_svg_bar(
        output_dir / "52_tci_bucket_vs_success.svg",
        "TCI bucket vs success",
        [(bucket, float(tci_aggregate["bucket_success_rate"].get(bucket) or 0)) for bucket in TCI_BUCKETS],
    )
    simple_svg_bar(
        output_dir / "53_tci_distribution_by_outcome.svg",
        "TCI median by outcome",
        [(f"resolved {score}", float(tci_aggregate["tci_by_outcome_median"]["resolved"].get(score) or 0)) for score in TCI_WEIGHTS]
        + [(f"failed {score}", float(tci_aggregate["tci_by_outcome_median"]["failed"].get(score) or 0)) for score in TCI_WEIGHTS],
        height=540,
    )
    simple_svg_bar(
        output_dir / "54_tci_by_task_difficulty.svg",
        "TCI by task difficulty",
        [(bucket, float(tci_aggregate["tci_by_task_difficulty"][bucket]["median_tci_full_diagnostic"] or 0)) for bucket in BUCKET_ORDER],
    )
    grouped = group_by_task(records)
    deltas = []
    for task_id, rows in grouped.items():
        success_rows = [row for row in rows if row.get("resolved") is True]
        failed_rows = [row for row in rows if row.get("resolved") is False]
        if success_rows and failed_rows:
            succ = median(numeric_values(success_rows, "tci_full_diagnostic"))
            fail = median(numeric_values(failed_rows, "tci_full_diagnostic"))
            if succ is not None and fail is not None:
                deltas.append((task_id[-38:], succ - fail))
    simple_svg_bar(output_dir / "55_within_task_tci_delta.svg", "Within-task TCI success minus failed", deltas[:80], height=1200)
    simple_svg_scatter(output_dir / "56_tci_vs_diff_similarity.svg", "TCI vs diff similarity", records, "tci_full_diagnostic", "diff_text_similarity_to_gold")
    funnel_items = []
    for state, summary in sorted(state_summary["state_summary"].items()):
        funnel_items.append((state, float(summary["count"])))
    simple_svg_bar(output_dir / "57_commitment_state_funnel.svg", "Commitment state counts", funnel_items, height=560)
    simple_svg_bar(
        output_dir / "58_commitment_state_vs_success.svg",
        "Commitment state vs success",
        [(state, float(summary["success_rate"] or 0)) for state, summary in sorted(state_summary["state_summary"].items())],
        height=560,
    )
    simple_svg_bar(
        output_dir / "59_time_to_commit_distribution.svg",
        "Median time to commitment by state",
        [(state, float(summary["median_first_commitment_step"] or 0)) for state, summary in sorted(state_summary["state_summary"].items())],
        height=560,
    )
    simple_svg_bar(
        output_dir / "60_commitment_retention_vs_success.svg",
        "Commitment retention vs success",
        [
            ("retained", float(state_summary.get("commitment_retained_success_rate") or 0)),
            ("not_retained", float(state_summary.get("commitment_not_retained_success_rate") or 0)),
        ],
    )
    simple_svg_bar(
        output_dir / "61_divergence_type_distribution.svg",
        "Divergence type distribution",
        [(k, float(v)) for k, v in Counter(divergence_aggregate["divergence_type_distribution"]).most_common()],
        height=620,
    )
    diff_items = []
    for bucket, dist in divergence_aggregate["divergence_by_task_difficulty"].items():
        for dtype, count in Counter(dist).most_common(4):
            diff_items.append((f"{bucket}:{dtype}", float(count)))
    simple_svg_bar(output_dir / "62_divergence_by_task_difficulty.svg", "Divergence by task difficulty", diff_items, height=720)
    simple_svg_bar(output_dir / "63_divergence_timing_summary.svg", "Divergence timing summary", deltas[:40], height=800)
    simple_svg_bar(output_dir / "64_success_failed_commitment_timeline_examples.svg", "Commitment timeline examples", deltas[:30], height=700)
    rewards = reward_summary["rewards"]
    simple_svg_bar(
        output_dir / "65_reward_signal_accuracy.svg",
        "Reward within-task preference accuracy",
        [(reward, float(stats.get("within_task_preference_accuracy") or 0)) for reward, stats in rewards.items()],
        height=700,
    )
    simple_svg_bar(
        output_dir / "66_reward_false_positive_negative.svg",
        "Reward false positives and false negatives",
        [(f"{reward} FP", float(stats.get("false_positive_rate") or 0)) for reward, stats in rewards.items()]
        + [(f"{reward} FN", float(stats.get("false_negative_rate") or 0)) for reward, stats in rewards.items()],
        height=1000,
    )
    simple_svg_bar(
        output_dir / "67_reward_within_task_preference_accuracy.svg",
        "Reward pairwise accuracy",
        [(reward, float(stats.get("within_task_preference_accuracy") or 0)) for reward, stats in rewards.items()],
        height=700,
    )
    simple_svg_bar(
        output_dir / "68_reward_saturation.svg",
        "Reward saturation",
        [(reward, float(stats.get("saturation_rate") or 0)) for reward, stats in rewards.items()],
        height=700,
    )


def write_report(output_dir: Path, summary: dict[str, Any]) -> None:
    figures = [
        ("52_tci_bucket_vs_success.svg", "Does Target Commitment Index calibrate with success?", "Higher buckets should have higher success if TCI captures useful process quality."),
        ("53_tci_distribution_by_outcome.svg", "Do successful and failed runs differ in commitment score?", "Compare process-only, region, and full diagnostic TCI without using diff similarity in the score."),
        ("54_tci_by_task_difficulty.svg", "How does TCI vary across fixed-harness task difficulty?", "This separates hard-task effects from trajectory commitment quality."),
        ("55_within_task_tci_delta.svg", "Within the same task, do successful runs have higher TCI?", "Positive deltas mean success runs commit better after controlling task difficulty."),
        ("56_tci_vs_diff_similarity.svg", "Does process commitment agree with external patch similarity?", "Diff similarity validates TCI but is not an input to TCI."),
        ("57_commitment_state_funnel.svg", "How far do runs progress in the commitment state machine?", "Counts show where trajectories stop: localization, file edit, region commitment, validation, or drift."),
        ("58_commitment_state_vs_success.svg", "Which final commitment states are most successful?", "Confirmed and retained commitment should beat localized-only or lost commitment."),
        ("59_time_to_commit_distribution.svg", "How late is the first commitment event?", "Late commitment suggests stochastic detour before repair focus."),
        ("60_commitment_retention_vs_success.svg", "Does retaining commitment matter?", "Compare runs that keep target focus against those that drift after commitment."),
        ("61_divergence_type_distribution.svg", "Where do same-task success and failure runs diverge?", "Dominant types summarize stochastic branching under the same harness."),
        ("62_divergence_by_task_difficulty.svg", "Do divergence modes depend on difficulty?", "Hard, mixed, and easy tasks expose different process failures."),
        ("63_divergence_timing_summary.svg", "How large are timing differences in mixed tasks?", "TCI deltas summarize success-failure separation by task."),
        ("64_success_failed_commitment_timeline_examples.svg", "What do representative timing gaps look like?", "Use this as a compact index for follow-up trajectory reading."),
        ("65_reward_signal_accuracy.svg", "Which process rewards prefer successful runs?", "Higher within-task accuracy is safer for RL preference construction."),
        ("66_reward_false_positive_negative.svg", "Which rewards over-credit failures or under-credit successes?", "High false positives are dangerous process rewards."),
        ("67_reward_within_task_preference_accuracy.svg", "How accurate are rewards on success-vs-failure pairs?", "Same-task pairwise accuracy controls for task difficulty."),
        ("68_reward_saturation.svg", "Which rewards saturate?", "Saturated rewards are less useful for distinguishing sampled runs."),
    ]
    lines = [
        "<!doctype html>",
        "<html><head><meta charset=\"utf-8\"><title>Target Commitment Analysis</title>",
        "<style>body{font-family:Arial,sans-serif;margin:24px;max-width:1120px} .fig-note{color:#555;margin:4px 0}.figure{margin:18px 0 36px} img{max-width:100%;border:1px solid #ddd} code{background:#f4f4f4;padding:2px 4px} li{margin:4px 0}</style>",
        "</head><body>",
        "<h1>Fixed-Harness Target Commitment Analysis</h1>",
        "<p>Under a fixed harness, repeated sampling exposes trajectory-level stochasticity. The key question is whether a run converts target contact into a stable, validated repair process around the target region.</p>",
        f"<p>Sessions: {summary['sessions']}; tasks: {summary['tasks']}; mixed tasks: {summary['mixed_tasks']}.</p>",
        "<h2>Data Files</h2><ul>",
    ]
    for name in [
        "session_commitment_scores.csv",
        "session_commitment_scores.jsonl",
        "tci_aggregate.json",
        "commitment_state_sessions.jsonl",
        "commitment_state_summary.json",
        "same_task_divergence_summary.csv",
        "same_task_divergence_aggregate.json",
        "process_reward_sanity.json",
        "process_reward_pairwise.csv",
        "tci_reranking_results.json",
        "false_positive_negative_cases.json",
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


def run_analysis(*, signals_jsonl: Path, output_dir: Path, expected_runs_per_task: int = 9) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    records = add_commitment_scores(load_records(signals_jsonl))
    state_records, state_summary = build_commitment_states(records)
    tci_aggregate = build_tci_aggregate(state_records, expected_runs_per_task)
    divergence_rows, divergence_aggregate = build_same_task_divergence(state_records, expected_runs_per_task)
    reward_summary, reward_pairs = build_process_reward_sanity(state_records)
    false_cases = build_false_positive_negative_cases(state_records)
    tci_reranking = build_tci_reranking(state_records)
    tasks = task_rows(state_records, expected_runs_per_task)
    summary = {
        "sessions": len(state_records),
        "tasks": len(tasks),
        "mixed_tasks": sum(1 for task in tasks if task["has_success_and_failure"]),
        "output_dir": str(output_dir),
        "tci": {
            "bucket_counts": tci_aggregate["bucket_counts"],
            "bucket_success_rate": tci_aggregate["bucket_success_rate"],
            "within_task_tci_delta_median": tci_aggregate["within_task_tci_delta_median"],
        },
        "commitment_states": state_summary["state_counts"],
        "divergence": divergence_aggregate["divergence_type_distribution"],
        "reward_best": max(
            (
                (name, stats.get("within_task_preference_accuracy") or 0)
                for name, stats in reward_summary["rewards"].items()
            ),
            key=lambda item: item[1],
        )
        if reward_summary["rewards"]
        else None,
        "tci_reranking": {k: v for k, v in tci_reranking.items() if k != "selected_sessions"},
    }
    write_jsonl(output_dir / "session_commitment_scores.jsonl", state_records)
    write_csv(output_dir / "session_commitment_scores.csv", state_records)
    write_json(output_dir / "tci_aggregate.json", tci_aggregate)
    write_jsonl(output_dir / "commitment_state_sessions.jsonl", state_records)
    write_json(output_dir / "commitment_state_summary.json", state_summary)
    write_jsonl(output_dir / "same_task_divergence_summary.jsonl", divergence_rows)
    write_csv(output_dir / "same_task_divergence_summary.csv", divergence_rows)
    write_json(output_dir / "same_task_divergence_aggregate.json", divergence_aggregate)
    write_json(output_dir / "process_reward_sanity.json", reward_summary)
    write_csv(output_dir / "process_reward_pairwise.csv", reward_pairs)
    write_json(output_dir / "tci_reranking_results.json", {k: v for k, v in tci_reranking.items() if k != "selected_sessions"})
    write_csv(output_dir / "tci_reranking_selected_sessions.csv", tci_reranking["selected_sessions"])
    write_json(output_dir / "false_positive_negative_cases.json", false_cases)
    write_figures(output_dir, state_records, tci_aggregate, state_summary, divergence_aggregate, reward_summary)
    write_report(output_dir, summary)
    return summary


def main() -> None:
    args = parse_args()
    summary = run_analysis(
        signals_jsonl=args.signals_jsonl,
        output_dir=args.output_dir,
        expected_runs_per_task=args.expected_runs_per_task,
    )
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
