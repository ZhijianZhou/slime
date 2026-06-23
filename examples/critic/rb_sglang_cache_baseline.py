from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import time
from pathlib import Path
from statistics import mean
from typing import Any

import torch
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


def build_bulk_full_prompt_requests(
    grouped_requests: list[dict[str, Any]],
    *,
    max_items_per_request: int,
) -> list[dict[str, Any]]:
    if max_items_per_request <= 0:
        raise ValueError("max_items_per_request must be positive")

    requests_payload = []
    current_items: list[list[int]] = []
    current_records: list[dict[str, Any]] = []

    def flush_current() -> None:
        if not current_items:
            return
        requests_payload.append(
            {
                "key": ("bulk", len(requests_payload)),
                "query": [],
                "items": current_items.copy(),
                "records": current_records.copy(),
            }
        )
        current_items.clear()
        current_records.clear()

    for request in grouped_requests:
        prefix = [int(token) for token in request["query"]]
        for item, record in zip(request["items"], request["records"], strict=True):
            current_items.append(prefix + [int(token) for token in item])
            current_records.append(record)
            if len(current_items) >= max_items_per_request:
                flush_current()
    flush_current()
    return requests_payload


def build_block_suffix_requests(
    grouped_requests: list[dict[str, Any]],
    *,
    block_size: int,
) -> list[dict[str, Any]]:
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    requests_payload = []
    requests_by_sample: dict[int, list[dict[str, Any]]] = {}
    for request in grouped_requests:
        sample_index = int(request["key"][0])
        requests_by_sample.setdefault(sample_index, []).append(request)

    for sample_index in sorted(requests_by_sample):
        sample_requests = sorted(requests_by_sample[sample_index], key=lambda request: int(request["key"][1]))
        for block_start in range(0, len(sample_requests), block_size):
            block = sample_requests[block_start : block_start + block_size]
            block_query = [int(token) for token in block[0]["query"]]
            block_response_index = int(block[0]["key"][1])
            items = []
            records = []
            for request in block:
                prefix = [int(token) for token in request["query"]]
                if prefix[: len(block_query)] != block_query:
                    raise ValueError(
                        f"request {request['key']} does not share block prefix "
                        f"{(sample_index, block_response_index)}"
                    )
                suffix = prefix[len(block_query) :]
                for item, record in zip(request["items"], request["records"], strict=True):
                    items.append(suffix + [int(token) for token in item])
                    records.append(record)
            requests_payload.append(
                {
                    "key": ("block", sample_index, block_response_index),
                    "query": block_query,
                    "items": items,
                    "records": records,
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


def build_base_rows_with_candidate_reuse(
    samples: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    grouped_requests: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    candidate_by_position_token = {
        (
            int(row["sample_index"]),
            int(row["response_index"]),
            int(row["candidate_token_id"]),
        ): row
        for row in candidate_rows
    }
    request_by_position = {(int(request["key"][0]), int(request["key"][1])): request for request in grouped_requests}

    reused_rows = []
    missing_requests = []
    for sample_index, response_index in sorted(request_by_position):
        if response_index > 0:
            sample = samples[sample_index]
            tokens = list(sample["tokens"])
            response_length = int(sample["response_length"])
            prompt_length = len(tokens) - response_length
            sampled_previous_token = int(tokens[prompt_length + response_index - 1])
            previous_candidate = candidate_by_position_token.get(
                (sample_index, response_index - 1, sampled_previous_token)
            )
            if previous_candidate is not None:
                reused_rows.append(
                    {
                        "sample_index": sample_index,
                        "response_index": response_index,
                        "candidate_index": -1,
                        "candidate_token_id": sampled_previous_token,
                        "served_value": float(previous_candidate["served_value"]),
                        "base_source": "previous_sampled_candidate",
                    }
                )
                continue
        missing_requests.extend(build_base_score_requests([request_by_position[(sample_index, response_index)]]))

    total = len(reused_rows) + len(missing_requests)
    summary = {
        "base_reuse_hits": len(reused_rows),
        "base_reuse_misses": len(missing_requests),
        "base_reuse_hit_rate": len(reused_rows) / total if total else None,
    }
    return reused_rows, missing_requests, summary


def build_full_sequence_topm_requests(
    samples: list[dict[str, Any]],
    *,
    topm: int,
    max_samples: int | None = None,
    max_response_positions_per_sample: int | None = None,
) -> list[dict[str, Any]]:
    requests_payload = []
    selected_samples = samples[:max_samples] if max_samples is not None else samples
    for sample_index, sample in enumerate(selected_samples):
        tokens = list(sample["tokens"])
        response_length = int(sample["response_length"])
        prompt_length = len(tokens) - response_length
        if prompt_length < 0:
            raise ValueError(f"sample {sample_index} has response_length > token length")
        position_count = response_length
        if max_response_positions_per_sample is not None:
            position_count = min(position_count, int(max_response_positions_per_sample))
        for response_index in range(position_count):
            topm_ids = list(sample["rollout_topm_ids"][response_index])[:topm]
            records = [
                {
                    "sample_index": sample_index,
                    "response_index": response_index,
                    "candidate_index": candidate_index,
                    "candidate_token_id": int(candidate_token_id),
                    "oracle_value": 0.0,
                }
                for candidate_index, candidate_token_id in enumerate(topm_ids)
            ]
            requests_payload.append(
                {
                    "key": (sample_index, response_index),
                    "query": tokens[: prompt_length + response_index],
                    "items": [[int(candidate_token_id)] for candidate_token_id in topm_ids],
                    "records": records,
                }
            )
    return requests_payload


def build_grouped_requests_for_mode(
    mode: str,
    samples: list[dict[str, Any]],
    records: list[dict[str, Any]] | None,
    *,
    topm: int,
    max_samples: int | None,
    max_response_positions_per_sample: int | None,
) -> list[dict[str, Any]]:
    if mode == "benchmark":
        if records is None:
            raise ValueError("benchmark mode requires benchmark records")
        return build_score_requests(samples, records)
    if mode == "full_sequence":
        return build_full_sequence_topm_requests(
            samples,
            topm=topm,
            max_samples=max_samples,
            max_response_positions_per_sample=max_response_positions_per_sample,
        )
    raise ValueError(f"unsupported mode: {mode}")


def build_sampled_sequence_terminal_requests(
    samples: list[dict[str, Any]],
    *,
    max_samples: int | None = None,
) -> list[dict[str, Any]]:
    requests_payload = []
    selected_samples = samples[:max_samples] if max_samples is not None else samples
    for sample_index, sample in enumerate(selected_samples):
        tokens = list(sample["tokens"])
        if len(tokens) < 2:
            raise ValueError(f"sample {sample_index} needs at least two tokens for terminal scoring")
        response_length = int(sample["response_length"])
        response_index = max(0, response_length - 1)
        terminal_token = int(tokens[-1])
        requests_payload.append(
            {
                "key": (sample_index,),
                "query": tokens[:-1],
                "items": [[terminal_token]],
                "records": [
                    {
                        "sample_index": sample_index,
                        "response_index": response_index,
                        "candidate_index": -2,
                        "candidate_token_id": terminal_token,
                        "oracle_value": 0.0,
                    }
                ],
            }
        )
    return requests_payload


def summarize_request_workload(
    requests_payload: list[dict[str, Any]],
    *,
    mode: str,
    topm: int,
    max_samples: int | None,
    max_response_positions_per_sample: int | None,
) -> dict[str, Any]:
    candidate_counts = [len(request["items"]) for request in requests_payload]
    sample_indices = {int(request["key"][0]) for request in requests_payload}
    is_smoke = max_samples is not None or max_response_positions_per_sample is not None
    return {
        "mode": mode,
        "full_sequence": mode == "full_sequence",
        "topm": int(topm),
        "is_smoke": is_smoke,
        "num_positions": len(requests_payload),
        "num_candidates": sum(candidate_counts),
        "num_samples": len(sample_indices),
        "min_candidates_per_position": min(candidate_counts) if candidate_counts else None,
        "max_candidates_per_position": max(candidate_counts) if candidate_counts else None,
        "positions_with_fewer_than_topm": sum(count < int(topm) for count in candidate_counts),
        "max_samples": max_samples,
        "max_response_positions_per_sample": max_response_positions_per_sample,
    }


def flush_score_cache(endpoint: str, *, timeout: float) -> None:
    response = requests.post(endpoint.rstrip("/") + "/flush_cache", timeout=timeout)
    response.raise_for_status()


def split_requests_by_endpoint(
    requests_payload: list[dict[str, Any]],
    endpoints: list[str],
    *,
    strategy: str = "round_robin",
) -> list[tuple[str, list[dict[str, Any]]]]:
    if not endpoints:
        raise ValueError("at least one endpoint is required")
    if strategy not in {"round_robin", "sample_affinity"}:
        raise ValueError(f"unsupported endpoint sharding strategy: {strategy}")
    partitions = [(endpoint, []) for endpoint in endpoints]
    for index, request_payload in enumerate(requests_payload):
        if strategy == "sample_affinity":
            key = request_payload["key"]
            if not isinstance(key, (tuple, list)):
                raise ValueError(f"sample_affinity requires tuple/list request keys, got {key!r}")
            partition_index = int(key[0]) % len(partitions)
        else:
            partition_index = index % len(partitions)
        partitions[partition_index][1].append(request_payload)
    return partitions


def score_requests(
    endpoint: str,
    requests_payload: list[dict[str, Any]],
    *,
    timeout: float,
    flush_before_each: bool = False,
    session: requests.Session | None = None,
    concurrency: int = 1,
) -> list[dict[str, Any]]:
    url = endpoint.rstrip("/") + "/v1/score"
    post = session.post if session is not None else requests.post

    def score_one(request_payload: dict[str, Any]) -> list[dict[str, Any]]:
        if flush_before_each:
            flush_score_cache(endpoint, timeout=timeout)
        response = post(
            url,
            json={
                "query": request_payload["query"],
                "items": request_payload["items"],
                "item_first": False,
            },
            timeout=timeout,
        )
        response.raise_for_status()
        return flatten_served_scores(request_payload, response.json())

    if concurrency <= 1 or flush_before_each:
        rows = []
        for request_payload in requests_payload:
            rows.extend(score_one(request_payload))
        return rows

    rows = []
    with ThreadPoolExecutor(max_workers=int(concurrency)) as executor:
        for request_rows in executor.map(score_one, requests_payload):
            rows.extend(request_rows)
    return rows


def score_requests_across_endpoints(
    endpoints: list[str],
    requests_payload: list[dict[str, Any]],
    *,
    timeout: float,
    use_session: bool,
    concurrency: int,
    sharding_strategy: str = "round_robin",
) -> list[dict[str, Any]]:
    partitions = split_requests_by_endpoint(requests_payload, endpoints, strategy=sharding_strategy)

    def score_partition(partition: tuple[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
        endpoint, partition_requests = partition
        if not partition_requests:
            return []
        session = requests.Session() if use_session else None
        return score_requests(
            endpoint,
            partition_requests,
            timeout=timeout,
            session=session,
            concurrency=concurrency,
        )

    rows = []
    with ThreadPoolExecutor(max_workers=len(partitions)) as executor:
        for partition_rows in executor.map(score_partition, partitions):
            rows.extend(partition_rows)
    return rows


def _candidate_key(row: dict[str, Any]) -> tuple[int, int, int]:
    return (int(row["sample_index"]), int(row["response_index"]), int(row["candidate_index"]))


def _position_key(row: dict[str, Any]) -> tuple[int, int]:
    return (int(row["sample_index"]), int(row["response_index"]))


def count_request_tokens(requests_payload: list[dict[str, Any]]) -> int:
    total = 0
    for request in requests_payload:
        total += len(request["query"])
        total += sum(len(item) for item in request["items"])
    return total


def skipped_compare_summary(reason: str) -> dict[str, Any]:
    return {
        "skipped": True,
        "reason": reason,
        "num_values": 0,
        "max_abs_error": None,
        "mean_abs_error": None,
        "p99_abs_error": None,
        "passes_gate": None,
    }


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


def compare_or_skip_rows(
    left_rows: list[dict[str, Any]],
    right_rows: list[dict[str, Any]],
    *,
    left_name: str,
    right_name: str,
    atol: float,
    skip: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if skip:
        return [], skipped_compare_summary(left_name)
    return compare_scored_rows(
        left_rows,
        right_rows,
        left_name=left_name,
        right_name=right_name,
        atol=atol,
    )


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
    parser.add_argument("--optimized-endpoints")
    parser.add_argument("--endpoint-sharding-strategy", choices=["round_robin", "sample_affinity"], default="round_robin")
    parser.add_argument("--rollout-dump", required=True)
    parser.add_argument("--benchmark-summary")
    parser.add_argument("--benchmark-values")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mode", choices=["benchmark", "full_sequence"], default="benchmark")
    parser.add_argument("--topm", type=int, default=5)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--max-response-positions-per-sample", type=int)
    parser.add_argument("--skip-naive", action="store_true")
    parser.add_argument("--skip-grouped-flush", action="store_true")
    parser.add_argument("--use-session", action="store_true")
    parser.add_argument("--reuse-base-from-candidates", action="store_true")
    parser.add_argument("--bulk-full-prompts", action="store_true")
    parser.add_argument("--bulk-max-items-per-request", type=int, default=64)
    parser.add_argument("--block-suffix-prompts", action="store_true")
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()
    if args.mode == "benchmark" and (not args.benchmark_summary or not args.benchmark_values):
        parser.error("--benchmark-summary and --benchmark-values are required in benchmark mode")
    if args.topm <= 0:
        parser.error("--topm must be positive")
    if args.concurrency <= 0:
        parser.error("--concurrency must be positive")
    if args.bulk_max_items_per_request <= 0:
        parser.error("--bulk-max-items-per-request must be positive")
    if args.block_size <= 0:
        parser.error("--block-size must be positive")
    if args.bulk_full_prompts and args.block_suffix_prompts:
        parser.error("--bulk-full-prompts and --block-suffix-prompts are mutually exclusive")
    return args


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "benchmark":
        benchmark_summary = json.loads(Path(args.benchmark_summary).read_text(encoding="utf-8"))
        samples = load_group_samples(args.rollout_dump, benchmark_summary)
        records = load_jsonl(args.benchmark_values)
    else:
        dump = torch.load(args.rollout_dump, map_location="cpu", weights_only=False)
        samples = list(dump["samples"])
        records = None
    grouped_requests = build_grouped_requests_for_mode(
        args.mode,
        samples,
        records,
        topm=args.topm,
        max_samples=args.max_samples,
        max_response_positions_per_sample=args.max_response_positions_per_sample,
    )
    naive_requests = build_naive_score_requests(grouped_requests)
    workload_summary = summarize_request_workload(
        grouped_requests,
        mode=args.mode,
        topm=args.topm,
        max_samples=args.max_samples,
        max_response_positions_per_sample=args.max_response_positions_per_sample,
    )
    if args.bulk_full_prompts:
        optimized_requests = build_bulk_full_prompt_requests(
            grouped_requests,
            max_items_per_request=args.bulk_max_items_per_request,
        )
    elif args.block_suffix_prompts:
        optimized_requests = build_block_suffix_requests(
            grouped_requests,
            block_size=args.block_size,
        )
    else:
        optimized_requests = grouped_requests
    optimized_endpoints = (
        [endpoint.strip() for endpoint in args.optimized_endpoints.split(",") if endpoint.strip()]
        if args.optimized_endpoints
        else [args.endpoint]
    )
    http_session = requests.Session() if args.use_session else None

    if args.skip_naive:
        naive_rows = []
        naive_seconds = 0.0
    else:
        start = time.perf_counter()
        naive_rows = score_requests(
            args.endpoint,
            naive_requests,
            timeout=args.timeout,
            session=http_session,
            concurrency=args.concurrency,
        )
        naive_seconds = time.perf_counter() - start

    if args.skip_grouped_flush:
        grouped_flush_rows = []
        grouped_flush_seconds = 0.0
    else:
        start = time.perf_counter()
        grouped_flush_rows = score_requests(
            args.endpoint,
            grouped_requests,
            timeout=args.timeout,
            flush_before_each=True,
            session=http_session,
            concurrency=1,
        )
        grouped_flush_seconds = time.perf_counter() - start

    for endpoint in optimized_endpoints:
        flush_score_cache(endpoint, timeout=args.timeout)
    start = time.perf_counter()
    if len(optimized_endpoints) == 1:
        grouped_cache_rows = score_requests(
            optimized_endpoints[0],
            optimized_requests,
            timeout=args.timeout,
            session=http_session,
            concurrency=args.concurrency,
        )
    else:
        grouped_cache_rows = score_requests_across_endpoints(
            optimized_endpoints,
            optimized_requests,
            timeout=args.timeout,
            use_session=bool(args.use_session),
            concurrency=args.concurrency,
            sharding_strategy=args.endpoint_sharding_strategy,
        )
    grouped_cache_seconds = time.perf_counter() - start

    if args.reuse_base_from_candidates:
        reused_base_rows, base_requests, base_reuse_summary = build_base_rows_with_candidate_reuse(
            samples,
            grouped_cache_rows,
            grouped_requests,
        )
    else:
        reused_base_rows = []
        base_requests = build_base_score_requests(grouped_requests)
        base_reuse_summary = {
            "base_reuse_hits": 0,
            "base_reuse_misses": len(base_requests),
            "base_reuse_hit_rate": 0.0 if base_requests else None,
        }
    start = time.perf_counter()
    scored_base_rows = score_requests(
        args.endpoint,
        base_requests,
        timeout=args.timeout,
        session=http_session,
        concurrency=args.concurrency,
    )
    base_rows = sorted(
        reused_base_rows + scored_base_rows,
        key=lambda row: (int(row["sample_index"]), int(row["response_index"])),
    )
    base_seconds = time.perf_counter() - start

    baseline2_rows = []
    baseline2_seconds = None
    baseline2_requests = []
    if args.mode == "full_sequence":
        baseline2_requests = build_sampled_sequence_terminal_requests(samples, max_samples=args.max_samples)
        flush_score_cache(args.endpoint, timeout=args.timeout)
        start = time.perf_counter()
        baseline2_rows = score_requests(
            args.endpoint,
            baseline2_requests,
            timeout=args.timeout,
            session=http_session,
            concurrency=args.concurrency,
        )
        baseline2_seconds = time.perf_counter() - start

    if args.skip_naive:
        single_item_candidate_compare_rows = []
        single_item_candidate_compare_summary = skipped_compare_summary("single_item")
    else:
        single_item_candidate_compare_rows, single_item_candidate_compare_summary = compare_scored_rows(
            naive_rows,
            grouped_cache_rows,
            left_name="single_item",
            right_name="grouped_cache",
            atol=args.atol,
        )
    cache_candidate_compare_rows, cache_candidate_compare_summary = compare_or_skip_rows(
        grouped_flush_rows,
        grouped_cache_rows,
        left_name="grouped_flush",
        right_name="grouped_cache",
        atol=args.atol,
        skip=bool(args.skip_grouped_flush),
    )
    naive_rb_rows = [] if args.skip_naive else compute_rb_values(samples, naive_rows, base_rows)
    grouped_flush_rb_rows = [] if args.skip_grouped_flush else compute_rb_values(samples, grouped_flush_rows, base_rows)
    grouped_cache_rb_rows = compute_rb_values(samples, grouped_cache_rows, base_rows)
    if args.skip_naive:
        single_item_rb_compare_rows = []
        single_item_rb_compare_summary = skipped_compare_summary("single_item_rb")
    else:
        single_item_rb_compare_rows, single_item_rb_compare_summary = compare_rb_rows(
            naive_rb_rows,
            grouped_cache_rb_rows,
            left_name="single_item",
            right_name="grouped_cache",
            atol=args.atol,
        )
    if args.skip_grouped_flush:
        cache_rb_compare_rows = []
        cache_rb_compare_summary = skipped_compare_summary("grouped_flush_rb")
    else:
        cache_rb_compare_rows, cache_rb_compare_summary = compare_rb_rows(
            grouped_flush_rb_rows,
            grouped_cache_rb_rows,
            left_name="grouped_flush",
            right_name="grouped_cache",
            atol=args.atol,
        )

    summary = {
        "endpoint": args.endpoint,
        "optimized_endpoints": optimized_endpoints,
        "optimized_endpoint_count": len(optimized_endpoints),
        "endpoint_sharding_strategy": args.endpoint_sharding_strategy,
        "rollout_dump": args.rollout_dump,
        "benchmark_summary": args.benchmark_summary,
        "benchmark_values": args.benchmark_values,
        **workload_summary,
        "num_candidates": workload_summary["num_candidates"],
        "num_positions": len(base_rows),
        "naive_num_requests": len(naive_requests),
        "grouped_flush_num_requests": len(grouped_requests),
        "grouped_cache_num_requests": len(optimized_requests),
        "bulk_full_prompts": bool(args.bulk_full_prompts),
        "bulk_max_items_per_request": int(args.bulk_max_items_per_request),
        "bulk_num_requests": len(optimized_requests) if args.bulk_full_prompts else 0,
        "bulk_num_items": sum(len(request["items"]) for request in optimized_requests)
        if args.bulk_full_prompts
        else 0,
        "block_suffix_prompts": bool(args.block_suffix_prompts),
        "block_size": int(args.block_size),
        "block_num_requests": len(optimized_requests) if args.block_suffix_prompts else 0,
        "block_num_items": sum(len(request["items"]) for request in optimized_requests)
        if args.block_suffix_prompts
        else 0,
        "base_num_requests": len(base_requests),
        "base_total_positions": len(grouped_requests),
        "naive_seconds": naive_seconds,
        "grouped_flush_seconds": grouped_flush_seconds,
        "grouped_cache_seconds": grouped_cache_seconds,
        "base_seconds": base_seconds,
        "reuse_base_from_candidates": bool(args.reuse_base_from_candidates),
        **base_reuse_summary,
        "skip_naive": bool(args.skip_naive),
        "skip_grouped_flush": bool(args.skip_grouped_flush),
        "use_session": bool(args.use_session),
        "concurrency": int(args.concurrency),
        "full_naive_seconds": None if args.skip_naive else naive_seconds + base_seconds,
        "full_grouped_cache_seconds": grouped_cache_seconds + base_seconds,
        "full_speedup": (
            (naive_seconds + base_seconds) / (grouped_cache_seconds + base_seconds)
            if not args.skip_naive and grouped_cache_seconds + base_seconds > 0
            else None
        ),
        "baseline2_sglang_kind": "terminal_value_proxy" if args.mode == "full_sequence" else None,
        "baseline2_sglang_num_requests": len(baseline2_requests),
        "baseline2_sglang_num_tokens": count_request_tokens(baseline2_requests),
        "baseline2_sglang_seconds": baseline2_seconds,
        "baseline2_sglang_tokens_per_second": (
            count_request_tokens(baseline2_requests) / baseline2_seconds
            if baseline2_seconds and baseline2_seconds > 0
            else None
        ),
        "baseline2_sglang_cache_mode": "flush_once_before_terminal_proxy" if args.mode == "full_sequence" else None,
        "single_item_speedup": (
            naive_seconds / grouped_cache_seconds
            if not args.skip_naive and grouped_cache_seconds > 0
            else None
        ),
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
    if baseline2_rows:
        _write_jsonl(output_dir / "baseline2_sglang_terminal_values.jsonl", baseline2_rows)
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
