from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from statistics import mean
import time

import ray
import torch

from slime.ray.placement_group import _create_placement_group, allocate_train_group
from slime.utils.arguments import parse_args, parse_megatron_role_args
from slime.utils.dp_schedule import build_dp_schedule
from slime.utils.misc import Box


def summarize_samples(samples: list[dict]) -> dict:
    response_lengths = [int(sample["response_length"]) for sample in samples]
    return {
        "num_samples": len(samples),
        "num_tokens": sum(len(sample["tokens"]) for sample in samples),
        "num_response_positions": sum(response_lengths),
        "response_length_min": min(response_lengths) if response_lengths else 0,
        "response_length_max": max(response_lengths) if response_lengths else 0,
        "response_length_mean": mean(response_lengths) if response_lengths else 0.0,
    }


def build_value_cost_data(samples: list[dict]) -> dict:
    data = {
        "tokens": [list(sample["tokens"]) for sample in samples],
        "response_lengths": [int(sample["response_length"]) for sample in samples],
        "loss_masks": [[1] * int(sample["response_length"]) for sample in samples],
        "sample_indices": list(range(len(samples))),
        "rollout_ids": list(range(len(samples))),
    }
    data["total_lengths"] = [len(tokens) for tokens in data["tokens"]]
    return data


def build_value_cost_rollout_refs(args, train_parallel_config, samples: list[dict]) -> list[Box]:
    data = build_value_cost_data(samples)
    global_batch_size = int(getattr(args, "global_batch_size", len(samples)))
    partitions, micro_batch_indices, num_microbatches, global_batch_sizes = build_dp_schedule(
        args,
        train_parallel_config,
        data["total_lengths"],
        global_batch_size=global_batch_size,
        rollout_indices=data["rollout_ids"],
    )

    refs = []
    for rank, partition in enumerate(partitions):
        rollout_data = {"partition": partition}
        for key in ["tokens", "response_lengths", "loss_masks", "sample_indices", "rollout_ids"]:
            rollout_data[key] = [data[key][idx] for idx in partition]
        rollout_data["total_lengths"] = data["total_lengths"]
        rollout_data["global_batch_sizes"] = global_batch_sizes
        rollout_data["num_microbatches"] = num_microbatches
        rollout_data["micro_batch_indices"] = micro_batch_indices[rank]
        refs.append(Box(ray.put(rollout_data)))
    return refs


def add_value_cost_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    group = parser.add_argument_group("RB training value cost benchmark")
    group.add_argument("--value-cost-rollout-dump", required=True)
    group.add_argument("--value-cost-output-dir", required=True)
    group.add_argument("--value-cost-max-samples", type=int, default=16)
    return parser


def main() -> None:
    args = parse_args(add_value_cost_arguments)
    output_dir = Path(args.value_cost_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dump = torch.load(args.value_cost_rollout_dump, map_location="cpu", weights_only=False)
    samples = list(dump["samples"])
    if args.value_cost_max_samples is not None:
        samples = samples[: int(args.value_cost_max_samples)]
    sample_summary = summarize_samples(samples)

    if not ray.is_initialized():
        ray.init(runtime_env={"env_vars": {"TOKENIZERS_PARALLELISM": "true", "NCCL_DEBUG": "WARN"}})

    pg = _create_placement_group(args.actor_num_nodes * args.actor_num_gpus_per_node)
    critic_args = (
        parse_megatron_role_args(args, args.megatron_config_path, role="critic")
        if args.megatron_config_path is not None
        else deepcopy(args)
    )
    critic_group = allocate_train_group(
        args=critic_args,
        num_nodes=args.actor_num_nodes,
        num_gpus_per_node=args.actor_num_gpus_per_node,
        pg=pg,
        role="critic",
    )
    ray.get(critic_group.async_init(critic_args, role="critic", with_ref=False))
    train_parallel_config = critic_group.get_train_parallel_config()
    rollout_refs = build_value_cost_rollout_refs(critic_args, train_parallel_config, samples)

    start = time.perf_counter()
    worker_outputs = ray.get(critic_group.async_probe_values(rollout_refs))
    seconds = time.perf_counter() - start

    value_tensors = 0
    worker_summaries = []
    for output in worker_outputs:
        summary = {
            "dp_rank": output.get("dp_rank"),
            "tp_rank": output.get("tp_rank"),
            "pp_rank": output.get("pp_rank"),
            "is_pipeline_last_stage": output.get("is_pipeline_last_stage"),
            "num_sample_indices": len(output.get("sample_indices", [])),
            "num_value_tensors": len(output.get("values", [])),
        }
        value_tensors += summary["num_value_tensors"]
        worker_summaries.append(summary)

    summary = {
        "kind": "naive_ppo_megatron_critic_forward_only_values",
        "rollout_dump": args.value_cost_rollout_dump,
        "max_samples": args.value_cost_max_samples,
        **sample_summary,
        "seconds": seconds,
        "tokens_per_second": sample_summary["num_tokens"] / seconds if seconds > 0 else None,
        "response_positions_per_second": sample_summary["num_response_positions"] / seconds if seconds > 0 else None,
        "value_tensors_returned": value_tensors,
        "worker_summaries": worker_summaries,
        "critic_load": getattr(critic_args, "load", None),
        "tensor_model_parallel_size": getattr(critic_args, "tensor_model_parallel_size", None),
        "pipeline_model_parallel_size": getattr(critic_args, "pipeline_model_parallel_size", None),
        "context_parallel_size": getattr(critic_args, "context_parallel_size", None),
    }
    (output_dir / "naive_ppo_value_cost_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
