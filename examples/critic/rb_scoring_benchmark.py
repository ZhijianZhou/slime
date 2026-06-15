from __future__ import annotations

import argparse
import json
import time
from copy import deepcopy
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import ray
import torch

from examples.critic.k_variance_probe import (
    _build_rollout_data_refs,
    _collect_values,
    _make_probe_samples,
    _records_from_values,
    _write_report,
    select_probe_groups,
)
from slime.backends.megatron_utils.rb_candidate_scoring import (
    build_candidate_descriptors,
    rollout_batch_to_samples,
    summarize_std_guard,
    summarize_value_errors,
)
from slime.ray.placement_group import _create_placement_group, allocate_train_group
from slime.utils.arguments import parse_args, parse_megatron_role_args
from slime.utils.dp_schedule import build_dp_schedule
from slime.utils.misc import Box


def add_benchmark_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    group = parser.add_argument_group("RB candidate scoring benchmark")
    group.add_argument("--benchmark-rollout-dump", required=True)
    group.add_argument("--benchmark-output-dir", required=True)
    group.add_argument("--benchmark-group-index", type=int, default=None)
    group.add_argument("--benchmark-group-size", type=int, default=8)
    group.add_argument("--benchmark-target-correct", type=int, default=4)
    group.add_argument("--benchmark-groups-per-target", type=int, default=1)
    group.add_argument("--benchmark-positions-per-sample", type=int, default=8)
    group.add_argument("--benchmark-topm", type=int, default=10)
    group.add_argument(
        "--benchmark-backend",
        choices=[
            "tree_mask",
            "tree_mask_no_env",
            "tree_mask_unfused",
            "arbitrary_probe",
            "causal_mask_probe",
            "causal_probe",
            "causal_prefix_probe",
            "causal_temp_probe",
            "causal_type_probe",
            "causal_env_probe",
            "causal_unfused_probe",
            "position_probe",
        ],
        default="tree_mask",
    )
    group.add_argument("--benchmark-atol", type=float, default=4e-3)
    return parser


def _build_optimized_rollout_data_refs(args, train_parallel_config, samples):
    data = {
        "tokens": [sample["tokens"] for sample in samples],
        "response_lengths": [int(sample["response_length"]) for sample in samples],
        "loss_masks": [[1] * int(sample["response_length"]) for sample in samples],
        "sample_indices": list(range(len(samples))),
        "rollout_ids": [0 for _ in samples],
        "rollout_topm_ids": [sample["rollout_topm_ids"] for sample in samples],
        "rollout_topm_logprobs": [sample["rollout_topm_logprobs"] for sample in samples],
    }
    data["total_lengths"] = [len(tokens) for tokens in data["tokens"]]

    schedule_args = deepcopy(args)
    schedule_args.global_batch_size = 1
    partitions, micro_batch_indices, num_microbatches, global_batch_sizes = build_dp_schedule(
        schedule_args,
        train_parallel_config,
        data["total_lengths"],
        global_batch_size=1,
        rollout_indices=data["rollout_ids"],
    )

    refs = []
    for rank, partition in enumerate(partitions):
        rollout_data = {"partition": partition}
        for key in [
            "tokens",
            "response_lengths",
            "loss_masks",
            "sample_indices",
            "rollout_ids",
            "rollout_topm_ids",
            "rollout_topm_logprobs",
        ]:
            rollout_data[key] = [data[key][idx] for idx in partition]
        rollout_data["total_lengths"] = data["total_lengths"]
        rollout_data["global_batch_sizes"] = global_batch_sizes
        rollout_data["num_microbatches"] = num_microbatches
        rollout_data["micro_batch_indices"] = micro_batch_indices[rank]
        refs.append(Box(ray.put(rollout_data)))
    return refs


def _positions_from_descriptors(samples, positions_per_sample, topm):
    descriptors = build_candidate_descriptors(
        samples,
        positions_per_sample=positions_per_sample,
        topm=topm,
    )
    positions_by_sample = [[] for _ in samples]
    for descriptor in descriptors:
        positions = positions_by_sample[descriptor.sample_index]
        if descriptor.response_index not in positions:
            positions.append(descriptor.response_index)
    return positions_by_sample, descriptors


def _oracle_values_by_key(records):
    values = {}
    for record in records:
        for candidate_index, value in enumerate(record["candidate_values"]):
            values[(record["sample_offset"], record["position"], candidate_index)] = float(value)
    return values


def _optimized_values_by_key(worker_outputs):
    values = {}
    rank_summaries = []
    for output in worker_outputs:
        rank_summaries.append({key: output.get(key) for key in ["dp_rank", "tp_rank", "pp_rank", "is_pipeline_last_stage"]})
        if output.get("tp_rank") != 0 or "candidate_values" not in output:
            continue
        for descriptor, value in zip(output["descriptors"], output["candidate_values"], strict=True):
            key = (
                int(descriptor["global_sample_index"]),
                int(descriptor["response_index"]),
                int(descriptor["candidate_index"]),
            )
            values[key] = float(value)
    return values, rank_summaries


def _candidate_groups_by_position(keys, values_by_key):
    grouped = {}
    for sample_index, response_index, candidate_index in keys:
        grouped.setdefault((sample_index, response_index), []).append((candidate_index, values_by_key[(sample_index, response_index, candidate_index)]))
    return [
        [value for _, value in sorted(candidate_values)]
        for _, candidate_values in sorted(grouped.items())
    ]


def run_benchmark(args):
    output_dir = Path(args.benchmark_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dump = torch.load(args.benchmark_rollout_dump, map_location="cpu")
    group_samples, selected_groups = select_probe_groups(
        dump["samples"],
        group_size=args.benchmark_group_size,
        target_correct_list=[args.benchmark_target_correct],
        groups_per_target=args.benchmark_groups_per_target,
        group_index=args.benchmark_group_index,
    )
    positions_by_sample, descriptors = _positions_from_descriptors(
        group_samples,
        positions_per_sample=args.benchmark_positions_per_sample,
        topm=args.benchmark_topm,
    )

    pg = _create_placement_group(args.actor_num_nodes * args.actor_num_gpus_per_node)
    critic_args = (
        parse_megatron_role_args(args, args.megatron_config_path, role="critic")
        if args.megatron_config_path is not None
        else deepcopy(args)
    )
    critic_args.rb_positions_per_sample = args.benchmark_positions_per_sample
    critic_args.rb_candidate_topm = args.benchmark_topm
    critic_args.rb_candidate_backend = args.benchmark_backend

    critic_group = allocate_train_group(
        args=critic_args,
        num_nodes=args.actor_num_nodes,
        num_gpus_per_node=args.actor_num_gpus_per_node,
        pg=pg,
        role="critic",
    )
    ray.get(critic_group.async_init(critic_args, role="critic", with_ref=False))
    train_parallel_config = critic_group.get_train_parallel_config()

    probe_samples, metadata = _make_probe_samples(group_samples, positions_by_sample, args.benchmark_topm)
    oracle_refs = _build_rollout_data_refs(critic_args, train_parallel_config, probe_samples)
    oracle_start = time.perf_counter()
    oracle_outputs = ray.get(critic_group.async_probe_values(oracle_refs))
    oracle_seconds = time.perf_counter() - oracle_start
    oracle_raw_values, oracle_rank_summaries = _collect_values(oracle_outputs)
    records, alignment_errors = _records_from_values(
        group_samples,
        positions_by_sample,
        metadata,
        oracle_raw_values,
        args.benchmark_topm,
        gamma=float(getattr(args, "gamma", 1.0)),
        lambd=float(getattr(args, "lambd", 1.0)),
    )
    oracle_by_key = _oracle_values_by_key(records)

    optimized_refs = _build_optimized_rollout_data_refs(critic_args, train_parallel_config, group_samples)
    optimized_start = time.perf_counter()
    optimized_outputs = ray.get(critic_group.async_optimized_probe_values(optimized_refs))
    optimized_seconds = time.perf_counter() - optimized_start
    optimized_by_key, optimized_rank_summaries = _optimized_values_by_key(optimized_outputs)

    missing = sorted(set(oracle_by_key) - set(optimized_by_key))
    extra = sorted(set(optimized_by_key) - set(oracle_by_key))
    if missing or extra:
        raise RuntimeError(f"candidate key mismatch: missing={missing[:10]} extra={extra[:10]}")

    keys = sorted(oracle_by_key)
    oracle_values = [oracle_by_key[key] for key in keys]
    optimized_values = [optimized_by_key[key] for key in keys]
    oracle_groups = _candidate_groups_by_position(keys, oracle_by_key)
    optimized_groups = _candidate_groups_by_position(keys, optimized_by_key)
    descriptor_by_key = {
        (descriptor.sample_index, descriptor.response_index, descriptor.candidate_index): descriptor
        for descriptor in descriptors
    }
    with (output_dir / "rb_scoring_benchmark_values.jsonl").open("w") as handle:
        for key, oracle_value, optimized_value in zip(keys, oracle_values, optimized_values, strict=True):
            descriptor = descriptor_by_key[key]
            handle.write(
                json.dumps(
                    {
                        "sample_index": key[0],
                        "response_index": key[1],
                        "candidate_index": key[2],
                        "candidate_token_id": descriptor.candidate_token_id,
                        "next_token_id": descriptor.next_token_id,
                        "is_sampled_token": descriptor.is_sampled_token,
                        "oracle_value": oracle_value,
                        "optimized_value": optimized_value,
                        "abs_error": abs(oracle_value - optimized_value),
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    error_summary = summarize_value_errors(oracle_values, optimized_values, atol=args.benchmark_atol)
    std_guard_summary = summarize_std_guard(oracle_groups, optimized_groups)
    result = {
        **error_summary,
        **std_guard_summary,
        "backend": args.benchmark_backend,
        "rollout_dump": args.benchmark_rollout_dump,
        "selected_groups": selected_groups,
        "positions_by_sample": positions_by_sample,
        "num_candidates": len(keys),
        "oracle_seconds": oracle_seconds,
        "optimized_seconds": optimized_seconds,
        "speedup": oracle_seconds / optimized_seconds if optimized_seconds > 0 else None,
        "alignment_max_abs_error": max(alignment_errors) if alignment_errors else None,
        "oracle_rank_summaries": oracle_rank_summaries,
        "optimized_rank_summaries": optimized_rank_summaries,
    }
    (output_dir / "rb_scoring_benchmark_summary.json").write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps(result, indent=2, sort_keys=True))


def main():
    args = parse_args(add_benchmark_arguments)
    run_benchmark(args)


if __name__ == "__main__":
    main()
