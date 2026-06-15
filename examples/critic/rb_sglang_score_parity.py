from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from statistics import mean
from typing import Any

import requests
import torch

from examples.critic.k_variance_probe import select_probe_groups


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build_score_requests(samples: list[dict[str, Any]], records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for record in records:
        key = (int(record["sample_index"]), int(record["response_index"]))
        grouped.setdefault(key, []).append(record)

    requests_payload = []
    for key in sorted(grouped):
        sample_index, response_index = key
        sample = samples[sample_index]
        tokens = list(sample["tokens"])
        response_length = int(sample["response_length"])
        prompt_length = len(tokens) - response_length
        if prompt_length < 0:
            raise ValueError(f"sample {sample_index} has response_length > token length")
        query = tokens[: prompt_length + response_index]
        records_for_key = sorted(grouped[key], key=lambda row: int(row["candidate_index"]))
        requests_payload.append(
            {
                "key": key,
                "query": query,
                "items": [[int(record["candidate_token_id"])] for record in records_for_key],
                "records": records_for_key,
            }
        )
    return requests_payload


def flatten_served_scores(request: dict[str, Any], response: dict[str, Any]) -> list[dict[str, Any]]:
    scores = response["scores"]
    records = request["records"]
    if len(scores) != len(records):
        raise ValueError(f"score count mismatch: scores={len(scores)} records={len(records)}")

    rows = []
    for record, score in zip(records, scores, strict=True):
        if not score:
            raise ValueError(f"empty score for record {record}")
        served_value = float(score[0])
        oracle_value = float(record["oracle_value"])
        rows.append(
            {
                "sample_index": int(record["sample_index"]),
                "response_index": int(record["response_index"]),
                "candidate_index": int(record["candidate_index"]),
                "candidate_token_id": record.get("candidate_token_id"),
                "oracle_value": oracle_value,
                "served_value": served_value,
                "abs_error": abs(oracle_value - served_value),
            }
        )
    return rows


def summarize_errors(rows: list[dict[str, Any]], *, atol: float) -> dict[str, Any]:
    abs_errors = [float(row["abs_error"]) for row in rows]
    if not abs_errors:
        return {
            "num_values": 0,
            "max_abs_error": None,
            "p99_abs_error": None,
            "mean_abs_error": None,
            "passes_gate": False,
        }
    sorted_errors = sorted(abs_errors)
    p99_index = min(len(sorted_errors) - 1, int(0.99 * (len(sorted_errors) - 1)))
    max_abs_error = max(abs_errors)
    return {
        "num_values": len(abs_errors),
        "max_abs_error": max_abs_error,
        "p99_abs_error": sorted_errors[p99_index],
        "mean_abs_error": mean(abs_errors),
        "passes_gate": max_abs_error <= atol,
    }


def load_group_samples(rollout_dump: str | Path, benchmark_summary: dict[str, Any]) -> list[dict[str, Any]]:
    dump = torch.load(rollout_dump, map_location="cpu", weights_only=False)
    selected_groups = benchmark_summary.get("selected_groups") or []
    if len(selected_groups) != 1:
        raise ValueError(f"expected one selected group in benchmark summary, got {selected_groups}")
    group = selected_groups[0]
    samples, _ = select_probe_groups(
        dump["samples"],
        group_size=int(group.get("num_samples", 8)),
        target_correct_list=[int(group["correct"])],
        groups_per_target=1,
        group_index=int(group["group_index"]),
    )
    return samples


def score_requests(endpoint: str, requests_payload: list[dict[str, Any]], *, timeout: float) -> list[dict[str, Any]]:
    rows = []
    url = endpoint.rstrip("/") + "/v1/score"
    for request_payload in requests_payload:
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare SGLang /v1/score values with RB probe oracle values.")
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--rollout-dump", required=True)
    parser.add_argument("--benchmark-summary", required=True)
    parser.add_argument("--benchmark-values", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument("--timeout", type=float, default=300.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    benchmark_summary = json.loads(Path(args.benchmark_summary).read_text(encoding="utf-8"))
    samples = load_group_samples(args.rollout_dump, benchmark_summary)
    records = load_jsonl(args.benchmark_values)
    requests_payload = build_score_requests(samples, records)

    start = time.perf_counter()
    rows = score_requests(args.endpoint, requests_payload, timeout=args.timeout)
    seconds = time.perf_counter() - start
    summary = {
        **summarize_errors(rows, atol=args.atol),
        "endpoint": args.endpoint,
        "rollout_dump": args.rollout_dump,
        "benchmark_summary": args.benchmark_summary,
        "benchmark_values": args.benchmark_values,
        "num_score_requests": len(requests_payload),
        "seconds": seconds,
    }

    with (output_dir / "rb_sglang_score_parity_values.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    (output_dir / "rb_sglang_score_parity_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
