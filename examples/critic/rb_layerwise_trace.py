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

from examples.critic.k_variance_probe import select_probe_groups
from examples.critic.rb_scoring_benchmark import (
    _build_optimized_rollout_data_refs,
    _positions_from_descriptors,
    add_benchmark_arguments,
)
from slime.ray.placement_group import _create_placement_group, allocate_train_group
from slime.utils.arguments import parse_args, parse_megatron_role_args


def add_trace_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    add_benchmark_arguments(parser)
    group = parser.add_argument_group("RB layerwise trace")
    group.add_argument("--trace-max-descriptors", type=int, default=4)
    return parser


def _collect_trace_outputs(worker_outputs):
    rank_summaries = []
    traces = []
    for output in worker_outputs:
        rank_summaries.append(
            {
                key: output.get(key)
                for key in [
                    "dp_rank",
                    "tp_rank",
                    "pp_rank",
                    "is_pipeline_last_stage",
                    "num_descriptors",
                ]
            }
        )
        for trace in output.get("candidate_traces", []):
            trace["rank"] = {
                "dp_rank": output.get("dp_rank"),
                "tp_rank": output.get("tp_rank"),
                "pp_rank": output.get("pp_rank"),
            }
            traces.append(trace)
    return traces, rank_summaries


def run_trace(args):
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
    critic_args.rb_trace_max_descriptors = args.trace_max_descriptors

    critic_group = allocate_train_group(
        args=critic_args,
        num_nodes=args.actor_num_nodes,
        num_gpus_per_node=args.actor_num_gpus_per_node,
        pg=pg,
        role="critic",
    )
    ray.get(critic_group.async_init(critic_args, role="critic", with_ref=False))
    train_parallel_config = critic_group.get_train_parallel_config()

    rollout_refs = _build_optimized_rollout_data_refs(critic_args, train_parallel_config, group_samples)
    start = time.perf_counter()
    worker_outputs = ray.get(critic_group.async_layerwise_probe_values(rollout_refs))
    seconds = time.perf_counter() - start
    traces, rank_summaries = _collect_trace_outputs(worker_outputs)

    with (output_dir / "rb_layerwise_trace.jsonl").open("w", encoding="utf-8") as handle:
        for trace in traces:
            handle.write(json.dumps(trace, sort_keys=True) + "\n")

    summary = {
        "benchmark_rollout_dump": args.benchmark_rollout_dump,
        "benchmark_topm": args.benchmark_topm,
        "benchmark_positions_per_sample": args.benchmark_positions_per_sample,
        "selected_groups": selected_groups,
        "positions_by_sample": positions_by_sample,
        "num_candidate_descriptors_available": len(descriptors),
        "trace_max_descriptors": args.trace_max_descriptors,
        "num_traces": len(traces),
        "seconds": seconds,
        "rank_summaries": rank_summaries,
    }
    (output_dir / "rb_layerwise_trace_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


def main():
    args = parse_args(add_trace_arguments)
    if not ray.is_initialized():
        ray.init(runtime_env={"env_vars": {"TOKENIZERS_PARALLELISM": "true", "NCCL_DEBUG": "WARN"}})
    run_trace(args)


if __name__ == "__main__":
    main()
