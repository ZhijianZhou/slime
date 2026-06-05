#!/usr/bin/env python3
"""Run a minimal official rollout smoke through RolloutDataSource.

This exercises the training-facing shape more closely than 09:

RolloutDataSource -> sglang_rollout.generate_rollout ->
examples.coding_agent_rl.generate.generate -> AGS work/eval sandboxes.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable

from slime.rollout.data_source import RolloutDataSource
from slime.rollout.sglang_rollout import generate_rollout
from slime.utils.types import Sample

from tests.codeagent.host_reachability import _official_generate_env as smoke_env


ROOT = Path("/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge")
DEFAULT_DATA = ROOT / "slime_ours/examples/cc/cc_swe493.eval_le300_max.official.jsonl"
DEFAULT_MODEL = Path("/opt/dlami/nvme/preload/Model/Qwen/Qwen3.5-35B-A3B")


def _iter_samples(node) -> Iterable[Sample]:
    if isinstance(node, Sample):
        yield node
    elif isinstance(node, list):
        for item in node:
            yield from _iter_samples(item)


def _shape(node) -> str:
    if isinstance(node, Sample):
        return "Sample"
    if isinstance(node, list):
        inner = ",".join(_shape(item) for item in node[:3])
        if len(node) > 3:
            inner += ",..."
        return f"list[{len(node)}]({inner})"
    return type(node).__name__


def build_args(args: argparse.Namespace) -> SimpleNamespace:
    prompt_data = select_prompt_data(args)
    return SimpleNamespace(
        # Dataset/data-source args.
        rollout_global_dataset=True,
        prompt_data=prompt_data,
        hf_checkpoint=args.model_path,
        dump_details=None,
        rollout_max_prompt_len=args.rollout_max_prompt_len,
        input_key="prompt",
        multimodal_keys=None,
        label_key="label",
        metadata_key="metadata",
        tool_key=None,
        apply_chat_template=True,
        apply_chat_template_kwargs={},
        rollout_seed=42,
        rollout_shuffle=False,
        n_samples_per_prompt=args.n_samples_per_prompt,
        # Rollout args.
        rollout_batch_size=args.rollout_batch_size,
        over_sampling_batch_size=args.rollout_batch_size,
        sglang_server_concurrency=args.sglang_server_concurrency,
        rollout_task_timeout_sec=args.rollout_task_timeout_sec,
        rollout_num_engines=1,
        sglang_router_ip=args.sglang_ip,
        sglang_router_port=args.sglang_port,
        sglang_model_routers=None,
        sglang_dp_size=1,
        rollout_temperature=args.temperature,
        rollout_top_p=1.0,
        rollout_top_k=-1,
        rollout_max_response_len=args.max_output_tokens,
        rollout_stop=None,
        rollout_stop_token_ids=None,
        rollout_skip_special_tokens=False,
        sglang_enable_deterministic_inference=False,
        use_rollout_routing_replay=False,
        router_policy=None,
        partial_rollout=False,
        mask_offpolicy_in_partial_rollout=False,
        group_rm=False,
        custom_generate_function_path="examples.coding_agent_rl.generate.generate",
        custom_rm_path=None,
        rm_type=None,
        rm_url="",
        dynamic_sampling_filter_path=None,
        rollout_sample_filter_path=None,
        rollout_all_samples_process_path=None,
        # Optional attrs consumed by default paths but not used in this smoke.
        ci_test=False,
        reward_key=None,
        eval_reward_key=None,
        use_distributed_post=False,
        sglang_speculative_algorithm=None,
        num_layers=0,
        moe_router_topk=0,
        # Args consumed by official custom generate.
        rollout_max_context_len=args.rollout_max_context_len,
        sglang_tool_call_parser=args.tool_parser,
        sglang_reasoning_parser=args.reasoning_parser,
    )


def select_prompt_data(args: argparse.Namespace) -> str:
    if not args.instance_id:
        return args.data
    selected = None
    with Path(args.data).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("metadata", {}).get("instance_id") == args.instance_id:
                selected = row
                break
    if selected is None:
        raise RuntimeError(f"instance_id not found: {args.instance_id}")
    out = Path("/tmp") / f"slime_rollout_smoke_{args.instance_id.replace('/', '_')}.jsonl"
    out.write_text(json.dumps(selected, ensure_ascii=False) + "\n", encoding="utf-8")
    return str(out)


def run(args: argparse.Namespace) -> None:
    smoke_env.configure_env(args)
    rollout_args = build_args(args)
    data_source = RolloutDataSource(rollout_args)
    print(f"[official-rollout-smoke] dataset_size={len(data_source)}", flush=True)
    print(
        "[official-rollout-smoke] "
        f"rollout_batch_size={args.rollout_batch_size} n_samples_per_prompt={args.n_samples_per_prompt}",
        flush=True,
    )
    print(f"[official-rollout-smoke] adapter_public_url={os.environ['SLIME_ADAPTER_PUBLIC_URL']}", flush=True)

    output = generate_rollout(rollout_args, rollout_id=args.rollout_id, data_source=data_source, evaluation=False)
    groups = output.samples
    print(f"[official-rollout-smoke] group_count={len(groups)} metrics={output.metrics}", flush=True)
    for group_idx, group in enumerate(groups):
        flat = list(_iter_samples(group))
        print(
            "[official-rollout-smoke] "
            f"group[{group_idx}] shape={_shape(group)} flat_samples={len(flat)}",
            flush=True,
        )
        for sample_idx, sample in enumerate(flat[: args.max_print_samples]):
            metadata = sample.metadata or {}
            print(
                "[official-rollout-smoke] "
                f"group[{group_idx}].sample[{sample_idx}] status={sample.status.value} "
                f"reward={sample.reward} tokens={len(sample.tokens)} "
                f"response_length={sample.response_length} loss_tokens={sum(sample.loss_mask or [])} "
                f"solved={metadata.get('is_solved')} applied={metadata.get('applied_cleanly')} "
                f"abort={metadata.get('abort_reason')}",
                flush=True,
            )

    flat_samples = [sample for group in groups for sample in _iter_samples(group)]
    if len(groups) != args.rollout_batch_size:
        raise RuntimeError(f"expected {args.rollout_batch_size} groups, got {len(groups)}")
    if any(sample.status is Sample.Status.ABORTED for sample in flat_samples):
        raise RuntimeError("rollout returned an aborted sample")
    if args.require_solved and not any((sample.metadata or {}).get("is_solved") for sample in flat_samples):
        raise RuntimeError("no returned sample has is_solved=True")
    if args.require_trainable and not any(sum(sample.loss_mask or []) > 0 for sample in flat_samples):
        raise RuntimeError("no returned sample has trainable loss tokens")
    print("[official-rollout-smoke] OK", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    smoke_env.add_common_args(parser)
    parser.add_argument("--rollout-batch-size", type=int, default=1)
    parser.add_argument("--n-samples-per-prompt", type=int, default=1)
    parser.add_argument("--rollout-id", type=int, default=0)
    parser.add_argument("--rollout-max-prompt-len", type=int, default=None)
    parser.add_argument("--sglang-server-concurrency", type=int, default=1)
    parser.add_argument("--rollout-task-timeout-sec", type=float, default=0)
    parser.add_argument("--max-print-samples", type=int, default=4)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
