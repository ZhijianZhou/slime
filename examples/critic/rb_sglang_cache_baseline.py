from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from statistics import mean
from typing import Any

from examples.critic.rb_sglang_score_parity import (
    build_score_requests,
    flatten_served_scores,
    load_group_samples,
    load_jsonl,
)
import requests


def build_naive_score_requests(grouped_requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    requests_payload = []
    for request in grouped_requests:
        for item, record in zip(request["items"], request["records"], strict=True):
            requests_payload.append(
                {
                    "key": (
                        int(record["sample_index"]),
                        int(record["response_index"]),
                        int(record["candidate_index"]),
                    ),
                    "query": request["query"],
                    "items": [item],
                    "records": [record],
                }
            )
    return requests_payload


def build_base_score_requests(grouped_requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    requests_payload = []
    for request in grouped_requests:
        sample_index, response_index = request["key"]
        prefix = list(request["query"])
        if not prefix:
            raise ValueError(f"cannot score empty prefix for {(sample_index, response_index)}")
        requests_payload.append(
            {
                "key": (int(sample_index), int(response_index)),
                "query": prefix[:-1],
                "items": [[int(prefix[-1])]],
                "records": [
                    {
                        "sample_index": int(sample_index),
                        "response_index": int(response_index),
                        "candidate_index": -1,
                        "candidate_token_id": int(prefix[-1]),
                        "oracle_value": 0.0,
                    }
                ],
            }
        )
    return requests_payload


def flush_score_cache(endpoint: str, *, timeout: float) -> None:
    response = requests.post(endpoint.rstrip("/") + "/flush_cache", timeout=timeout)
    response.raise_for_status()


def score_requests(
    endpoint: str,
    requests_payload: list[dict[str, Any]],
    *,
    timeout: float,
    flush_before_each: bool = False,
) -> list[dict[str, Any]]:
    rows = []
    url = endpoint.rstrip("/") + "/v1/score"
    for request_payload in requests_payload:
        if flush_before_each:
            flush_score_cache(endpoint, timeout=timeout)
        response = requests.post(
            url,
            json={
                "query": request_payload["query"],
                "items": request_payload["items"],
                "item_first": False,
            },
            timeout=timeout,
        )
        response.raise_for_status()
        rows.extend(flatten_served_scores(request_payload, response.json()))
    return rows


def _candidate_key(row: dict[str, Any]) -> tuple[int, int, int]:
    return (int(row["sample_index"]), int(row["response_index"]), int(row["candidate_index"]))


def _position_key(row: dict[str, Any]) -> tuple[int, int]:
    return (int(row["sample_index"]), int(row["response_index"]))


def compare_scored_rows(
    left_rows: list[dict[str, Any]],
    right_rows: list[dict[str, Any]],
    *,
    left_name: str,
    right_name: str,
    atol: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    left_by_key = {_candidate_key(row): row for row in left_rows}
    right_by_key = {_candidate_key(row): row for row in right_rows}
    missing = sorted(set(left_by_key) - set(right_by_key))
    extra = sorted(set(right_by_key) - set(left_by_key))
    if missing or extra:
        raise ValueError(f"candidate key mismatch: missing={missing[:10]} extra={extra[:10]}")

    rows = []
    for key in sorted(left_by_key):
        left_value = float(left_by_key[key]["served_value"])
        right_value = float(right_by_key[key]["served_value"])
        rows.append(
            {
                "sample_index": key[0],
                "response_index": key[1],
                "candidate_index": key[2],
                f"{left_name}_value": left_value,
                f"{right_name}_value": right_value,
                "abs_error": abs(left_value - right_value),
            }
        )

    errors = [row["abs_error"] for row in rows]
    if not errors:
        summary = {
            "num_values": 0,
            "max_abs_error": None,
            "mean_abs_error": None,
            "p99_abs_error": None,
            "passes_gate": False,
        }
    else:
        sorted_errors = sorted(errors)
        p99_index = min(len(sorted_errors) - 1, int(0.99 * (len(sorted_errors) - 1)))
        summary = {
            "num_values": len(errors),
            "max_abs_error": max(errors),
            "mean_abs_error": mean(errors),
            "p99_abs_error": sorted_errors[p99_index],
            "passes_gate": max(errors) <= atol,
        }
    return rows, summary


def compute_rb_values(
    samples: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    candidates_by_position: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for row in candidate_rows:
        candidates_by_position.setdefault(_position_key(row), []).append(row)
    base_by_position = {_position_key(row): row for row in base_rows}

    rb_rows = []
    for key in sorted(candidates_by_position):
        sample_index, response_index = key
        if key not in base_by_position:
            raise ValueError(f"missing base value for {key}")
        base_value = float(base_by_position[key]["served_value"])
        rb_value = 0.0
        topm_mass = 0.0
        for row in sorted(candidates_by_position[key], key=lambda item: int(item["candidate_index"])):
            candidate_index = int(row["candidate_index"])
            logprob = float(samples[sample_index]["rollout_topm_logprobs"][response_index][candidate_index])
            prob = math.exp(logprob)
            topm_mass += prob
            rb_value += prob * float(row["served_value"])
        rb_value += (1.0 - topm_mass) * base_value
        rb_rows.append(
            {
                "sample_index": sample_index,
                "response_index": response_index,
                "rb_value": rb_value,
                "base_value": base_value,
                "topm_mass": topm_mass,
                "num_candidates": len(candidates_by_position[key]),
            }
        )
    return rb_rows


def compare_rb_rows(
    left_rows: list[dict[str, Any]],
    right_rows: list[dict[str, Any]],
    *,
    left_name: str,
    right_name: str,
    atol: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    left_by_key = {_position_key(row): row for row in left_rows}
    right_by_key = {_position_key(row): row for row in right_rows}
    missing = sorted(set(left_by_key) - set(right_by_key))
    extra = sorted(set(right_by_key) - set(left_by_key))
    if missing or extra:
        raise ValueError(f"RB key mismatch: missing={missing[:10]} extra={extra[:10]}")

    rows = []
    for key in sorted(left_by_key):
        left_value = float(left_by_key[key]["rb_value"])
        right_value = float(right_by_key[key]["rb_value"])
        rows.append(
            {
                "sample_index": key[0],
                "response_index": key[1],
                f"{left_name}_rb_value": left_value,
                f"{right_name}_rb_value": right_value,
                "abs_error": abs(left_value - right_value),
            }
        )
    errors = [row["abs_error"] for row in rows]
    if not errors:
        summary = {"num_values": 0, "max_abs_error": None, "mean_abs_error": None, "passes_gate": False}
    else:
        summary = {
            "num_values": len(errors),
            "max_abs_error": max(errors),
            "mean_abs_error": mean(errors),
            "passes_gate": max(errors) <= atol,
        }
    return rows, summary


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare naive and grouped SGLang RB candidate scoring.")
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--rollout-dump", required=True)
    parser.add_argument("--benchmark-summary", required=True)
    parser.add_argument("--benchmark-values", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--timeout", type=float, default=300.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    benchmark_summary = json.loads(Path(args.benchmark_summary).read_text(encoding="utf-8"))
    samples = load_group_samples(args.rollout_dump, benchmark_summary)
    records = load_jsonl(args.benchmark_values)
    grouped_requests = build_score_requests(samples, records)
    naive_requests = build_naive_score_requests(grouped_requests)
    base_requests = build_base_score_requests(grouped_requests)

    start = time.perf_counter()
    naive_rows = score_requests(args.endpoint, naive_requests, timeout=args.timeout)
    naive_seconds = time.perf_counter() - start

    start = time.perf_counter()
    grouped_flush_rows = score_requests(
        args.endpoint,
        grouped_requests,
        timeout=args.timeout,
        flush_before_each=True,
    )
    grouped_flush_seconds = time.perf_counter() - start

    flush_score_cache(args.endpoint, timeout=args.timeout)
    start = time.perf_counter()
    grouped_cache_rows = score_requests(args.endpoint, grouped_requests, timeout=args.timeout)
    grouped_cache_seconds = time.perf_counter() - start

    start = time.perf_counter()
    base_rows = score_requests(args.endpoint, base_requests, timeout=args.timeout)
    base_seconds = time.perf_counter() - start

    single_item_candidate_compare_rows, single_item_candidate_compare_summary = compare_scored_rows(
        naive_rows,
        grouped_cache_rows,
        left_name="single_item",
        right_name="grouped_cache",
        atol=args.atol,
    )
    cache_candidate_compare_rows, cache_candidate_compare_summary = compare_scored_rows(
        grouped_flush_rows,
        grouped_cache_rows,
        left_name="grouped_flush",
        right_name="grouped_cache",
        atol=args.atol,
    )
    naive_rb_rows = compute_rb_values(samples, naive_rows, base_rows)
    grouped_flush_rb_rows = compute_rb_values(samples, grouped_flush_rows, base_rows)
    grouped_cache_rb_rows = compute_rb_values(samples, grouped_cache_rows, base_rows)
    single_item_rb_compare_rows, single_item_rb_compare_summary = compare_rb_rows(
        naive_rb_rows,
        grouped_cache_rb_rows,
        left_name="single_item",
        right_name="grouped_cache",
        atol=args.atol,
    )
    cache_rb_compare_rows, cache_rb_compare_summary = compare_rb_rows(
        grouped_flush_rb_rows,
        grouped_cache_rb_rows,
        left_name="grouped_flush",
        right_name="grouped_cache",
        atol=args.atol,
    )

    summary = {
        "endpoint": args.endpoint,
        "rollout_dump": args.rollout_dump,
        "benchmark_summary": args.benchmark_summary,
        "benchmark_values": args.benchmark_values,
        "num_candidates": len(naive_rows),
        "num_positions": len(base_rows),
        "naive_num_requests": len(naive_requests),
        "grouped_flush_num_requests": len(grouped_requests),
        "grouped_cache_num_requests": len(grouped_requests),
        "base_num_requests": len(base_requests),
        "naive_seconds": naive_seconds,
        "grouped_flush_seconds": grouped_flush_seconds,
        "grouped_cache_seconds": grouped_cache_seconds,
        "base_seconds": base_seconds,
        "single_item_speedup": naive_seconds / grouped_cache_seconds if grouped_cache_seconds > 0 else None,
        "cache_speedup": (
            grouped_flush_seconds / grouped_cache_seconds if grouped_cache_seconds > 0 else None
        ),
        "request_reduction": len(naive_requests) / len(grouped_requests) if grouped_requests else None,
        "single_item_candidate_compare": single_item_candidate_compare_summary,
        "cache_candidate_compare": cache_candidate_compare_summary,
        "single_item_rb_compare": single_item_rb_compare_summary,
        "cache_rb_compare": cache_rb_compare_summary,
    }

    _write_jsonl(output_dir / "naive_candidate_values.jsonl", naive_rows)
    _write_jsonl(output_dir / "grouped_flush_candidate_values.jsonl", grouped_flush_rows)
    _write_jsonl(output_dir / "grouped_cache_candidate_values.jsonl", grouped_cache_rows)
    _write_jsonl(output_dir / "base_values.jsonl", base_rows)
    _write_jsonl(output_dir / "naive_rb_values.jsonl", naive_rb_rows)
    _write_jsonl(output_dir / "grouped_flush_rb_values.jsonl", grouped_flush_rb_rows)
    _write_jsonl(output_dir / "grouped_cache_rb_values.jsonl", grouped_cache_rb_rows)
    _write_jsonl(output_dir / "single_item_candidate_compare.jsonl", single_item_candidate_compare_rows)
    _write_jsonl(output_dir / "cache_candidate_compare.jsonl", cache_candidate_compare_rows)
    _write_jsonl(output_dir / "single_item_rb_compare.jsonl", single_item_rb_compare_rows)
    _write_jsonl(output_dir / "cache_rb_compare.jsonl", cache_rb_compare_rows)
    (output_dir / "rb_sglang_cache_baseline_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
