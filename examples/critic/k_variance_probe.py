import argparse
import csv
import json
import math
import os
from collections import OrderedDict, defaultdict
from copy import deepcopy
from pathlib import Path

import ray
import torch

from slime.ray.placement_group import _create_placement_group, allocate_train_group
from slime.utils.arguments import parse_args, parse_megatron_role_args
from slime.utils.dp_schedule import build_dp_schedule
from slime.utils.misc import Box


def add_probe_arguments(parser):
    group = parser.add_argument_group("critic k-variance probe")
    group.add_argument("--probe-rollout-dump", required=True)
    group.add_argument("--probe-output-dir", required=True)
    group.add_argument("--probe-group-index", type=int, default=None)
    group.add_argument("--probe-group-size", type=int, default=8)
    group.add_argument("--probe-target-correct", type=int, default=4)
    group.add_argument("--probe-target-correct-list", default=None)
    group.add_argument("--probe-groups-per-target", type=int, default=1)
    group.add_argument("--probe-positions-per-sample", type=int, default=4)
    group.add_argument("--probe-topm", type=int, default=10)
    group.add_argument("--probe-entropy-num-buckets", type=int, default=5)
    group.add_argument("--probe-material-threshold", type=float, default=0.05)
    group.add_argument("--probe-max-groups-to-print", type=int, default=8)
    return parser


def _parse_int_list(value):
    if value is None or value == "":
        return []
    return [int(item) for item in str(value).split(",") if item.strip()]


def find_groups_with_reward_rate(samples, *, group_size, target_correct):
    groups = OrderedDict()
    for sample in samples:
        groups.setdefault(sample.get("group_index"), []).append(sample)

    return OrderedDict(
        (group_index, group_samples)
        for group_index, group_samples in groups.items()
        if len(group_samples) == group_size and sum(int(sample.get("reward", 0)) for sample in group_samples) == target_correct
    )


def select_probe_groups(samples, *, group_size, target_correct_list, groups_per_target, group_index):
    groups = OrderedDict()
    for sample in samples:
        groups.setdefault(sample.get("group_index"), []).append(sample)

    if group_index is not None:
        if group_index not in groups:
            raise RuntimeError(f"group_index={group_index} not found")
        group_samples = groups[group_index]
        correct = sum(int(sample.get("reward", 0)) for sample in group_samples)
        if len(group_samples) != group_size:
            raise RuntimeError(f"group_index={group_index} has {len(group_samples)} samples, expected {group_size}")
        return list(group_samples), [{"group_index": group_index, "correct": correct, "num_samples": len(group_samples)}]

    selected_groups = []
    selected_samples = []
    for target_correct in target_correct_list:
        matches = find_groups_with_reward_rate(samples, group_size=group_size, target_correct=target_correct)
        if not matches:
            raise RuntimeError(f"No group with {target_correct}/{group_size} correct")
        for selected_index, (selected_group_index, group_samples) in enumerate(matches.items()):
            if selected_index >= groups_per_target:
                break
            selected_groups.append(
                {"group_index": selected_group_index, "correct": target_correct, "num_samples": len(group_samples)}
            )
            selected_samples.extend(group_samples)
    return selected_samples, selected_groups


def _prob_mass(logprobs):
    return sum(math.exp(float(logprob)) for logprob in logprobs)


def select_probe_positions(response_length, topm_logprobs, *, positions_per_sample):
    if response_length <= 1:
        return []

    last_nonterminal = response_length - 2
    candidates = []
    num_strata = max(1, min(positions_per_sample, positions_per_sample // 2))
    if num_strata == 1:
        candidates.append(last_nonterminal // 2)
    else:
        for i in range(num_strata):
            candidates.append(round(last_nonterminal * i / (num_strata - 1)))

    valid_positions = [
        t
        for t in range(0, min(response_length - 1, len(topm_logprobs)))
        if topm_logprobs[t] is not None and len(topm_logprobs[t]) > 0
    ]
    candidates.extend(sorted(valid_positions, key=lambda t: _prob_mass(topm_logprobs[t])))

    positions = []
    for t in candidates:
        if 0 <= t <= last_nonterminal and t not in positions:
            positions.append(t)
        if len(positions) >= positions_per_sample:
            break
    for t in valid_positions:
        if t not in positions:
            positions.append(t)
        if len(positions) >= positions_per_sample:
            break
    return sorted(positions)


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _std(values):
    if not values:
        return 0.0
    avg = _mean(values)
    return math.sqrt(sum((value - avg) ** 2 for value in values) / len(values))


def _weighted_std(values, weights):
    total = sum(weights)
    if not values or total <= 0:
        return 0.0
    avg = sum(value * weight for value, weight in zip(values, weights, strict=True)) / total
    var = sum(weight * (value - avg) ** 2 for value, weight in zip(values, weights, strict=True)) / total
    return math.sqrt(max(var, 0.0))


def _quantile(sorted_values, q):
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, round((len(sorted_values) - 1) * q)))
    return sorted_values[idx]


def _describe(values):
    values = sorted(float(value) for value in values if math.isfinite(float(value)))
    if not values:
        return {"min": 0.0, "p25": 0.0, "median": 0.0, "p75": 0.0, "max": 0.0, "mean": 0.0}
    return {
        "min": values[0],
        "p25": _quantile(values, 0.25),
        "median": _quantile(values, 0.50),
        "p75": _quantile(values, 0.75),
        "max": values[-1],
        "mean": _mean(values),
    }


def _read_checkpoint_iteration(load_path):
    if not load_path:
        return None
    latest_path = Path(load_path) / "latest_checkpointed_iteration.txt"
    if not latest_path.exists():
        return None
    text = latest_path.read_text().strip()
    try:
        return int(text)
    except ValueError:
        return text


def _entropy(probs, *, include_tail_bucket):
    entropy = 0.0
    for prob in probs:
        prob = max(0.0, float(prob))
        if prob > 0:
            entropy -= prob * math.log(prob)
    if include_tail_bucket:
        tail = max(0.0, 1.0 - sum(max(0.0, float(prob)) for prob in probs))
        if tail > 0:
            entropy -= tail * math.log(tail)
    return entropy


def compute_gae_advantages(values, *, reward, gamma, lambd):
    advantages = [0.0] * len(values)
    lastgaelam = 0.0
    for t in reversed(range(len(values))):
        next_value = values[t + 1] if t < len(values) - 1 else 0.0
        token_reward = float(reward) if t == len(values) - 1 else 0.0
        delta = token_reward + gamma * next_value - values[t]
        lastgaelam = delta + gamma * lambd * lastgaelam
        advantages[t] = lastgaelam
    return advantages


def _bucket_records(records, *, key, num_buckets):
    sorted_records = sorted(records, key=lambda record: record[key])
    if not sorted_records:
        return []
    num_buckets = max(1, min(num_buckets, len(sorted_records)))
    buckets = []
    for bucket_index in range(num_buckets):
        start = round(len(sorted_records) * bucket_index / num_buckets)
        end = round(len(sorted_records) * (bucket_index + 1) / num_buckets)
        bucket = sorted_records[start:end]
        if not bucket:
            continue
        buckets.append(
            {
                "bucket": bucket_index,
                "count": len(bucket),
                f"{key}_min": min(record[key] for record in bucket),
                f"{key}_max": max(record[key] for record in bucket),
                "p_c": _describe([record["p_c"] for record in bucket]),
                "entropy": _describe([record["entropy_tail_bucket"] for record in bucket]),
                "weighted_std_k": _describe([record["weighted_std_k"] for record in bucket]),
                "abs_delta_rb": _describe([record["abs_delta_rb"] for record in bucket]),
                "abs_delta_rb_over_adv_std": _describe([record["abs_delta_rb_over_adv_std"] for record in bucket]),
            }
        )
    return buckets


def summarize_probe_records(records, *, entropy_num_buckets=5):
    std_t = _std([record["base_value"] for record in records])
    std_advantage = _std([record["advantage"] for record in records])
    for record in records:
        values = record["candidate_values"]
        probs = record["topm_probs"]
        pc = sum(probs)
        base = record["base_value"]
        record["std_k"] = _std(values)
        record["weighted_std_k"] = _weighted_std(values, probs)
        record["p_c"] = pc
        record["entropy_topm"] = _entropy(probs, include_tail_bucket=False)
        record["entropy_tail_bucket"] = _entropy(probs, include_tail_bucket=True)
        record["delta_rb"] = sum(prob * value for prob, value in zip(probs, values, strict=True)) + (1.0 - pc) * base - base
        record["abs_delta_rb"] = abs(record["delta_rb"])
        record["abs_delta_rb_over_adv_std"] = record["abs_delta_rb"] / std_advantage if std_advantage > 0 else 0.0
        record["normalized_std_k"] = record["std_k"] / std_t if std_t > 0 else 0.0
        record["has_nonfinite_candidate"] = any(not math.isfinite(float(value)) for value in values)

    buckets = defaultdict(list)
    for record in records:
        if record["p_c"] < 0.50:
            buckets["pc_lt_0.50"].append(record["std_k"])
        elif record["p_c"] < 0.90:
            buckets["pc_0.50_0.90"].append(record["std_k"])
        else:
            buckets["pc_ge_0.90"].append(record["std_k"])

    return {
        "num_positions": len(records),
        "std_t_base_values": std_t,
        "std_advantage": std_advantage,
        "std_k": _describe([record["std_k"] for record in records]),
        "weighted_std_k": _describe([record["weighted_std_k"] for record in records]),
        "normalized_std_k": _describe([record["normalized_std_k"] for record in records]),
        "delta_rb": _describe([record["delta_rb"] for record in records]),
        "abs_delta_rb": _describe([record["abs_delta_rb"] for record in records]),
        "abs_delta_rb_over_adv_std": _describe([record["abs_delta_rb_over_adv_std"] for record in records]),
        "p_c": _describe([record["p_c"] for record in records]),
        "entropy_topm": _describe([record["entropy_topm"] for record in records]),
        "entropy_tail_bucket": _describe([record["entropy_tail_bucket"] for record in records]),
        "nonfinite_candidate_positions": sum(1 for record in records if record["has_nonfinite_candidate"]),
        "std_k_by_pc_bucket": {name: _describe(values) for name, values in sorted(buckets.items())},
        "entropy_buckets": _bucket_records(records, key="entropy_tail_bucket", num_buckets=entropy_num_buckets),
    }


def _as_float_list(value):
    if hasattr(value, "detach"):
        return [float(x) for x in value.detach().cpu().flatten().tolist()]
    return [float(x) for x in value]


def build_probe_candidate_tokens(tokens: list[int], prompt_length: int, response_index: int, candidate_token: int) -> tuple[list[int], int]:
    next_token_index = prompt_length + response_index + 1
    if next_token_index >= len(tokens):
        raise ValueError("candidate probing requires a next token; terminal response positions are excluded")
    candidate_tokens = tokens[: prompt_length + response_index] + [int(candidate_token), int(tokens[next_token_index])]
    read_index = len(candidate_tokens) - 2
    return candidate_tokens, read_index


def _make_probe_samples(group_samples, positions_by_sample, topm):
    probe_samples = []
    metadata = []

    for sample_offset, sample in enumerate(group_samples):
        response_length = int(sample["response_length"])
        probe_samples.append(
            {
                "tokens": list(sample["tokens"]),
                "response_length": response_length,
                "loss_mask": [1] * response_length,
                "rollout_id": 0,
            }
        )
        metadata.append({"kind": "trajectory", "sample_offset": sample_offset})

    for sample_offset, sample in enumerate(group_samples):
        prompt_length = len(sample["tokens"]) - int(sample["response_length"])
        for t in positions_by_sample[sample_offset]:
            topm_ids = sample["rollout_topm_ids"][t][:topm]
            for candidate_rank, token_id in enumerate(topm_ids):
                candidate_tokens, read_index = build_probe_candidate_tokens(
                    list(sample["tokens"]),
                    prompt_length,
                    t,
                    int(token_id),
                )
                if read_index != len(candidate_tokens) - 2:
                    raise RuntimeError("probe candidate read index must point at the candidate token")
                probe_samples.append(
                    {
                        "tokens": candidate_tokens,
                        "response_length": 1,
                        "loss_mask": [1],
                        "rollout_id": 0,
                    }
                )
                metadata.append(
                    {
                        "kind": "candidate",
                        "sample_offset": sample_offset,
                        "position": t,
                        "candidate_rank": candidate_rank,
                        "token_id": int(token_id),
                    }
                )

    return probe_samples, metadata


def _build_rollout_data_refs(args, train_parallel_config, probe_samples):
    data = {
        "tokens": [sample["tokens"] for sample in probe_samples],
        "response_lengths": [sample["response_length"] for sample in probe_samples],
        "loss_masks": [sample["loss_mask"] for sample in probe_samples],
        "sample_indices": list(range(len(probe_samples))),
        "rollout_ids": [sample["rollout_id"] for sample in probe_samples],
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
        for key in ["tokens", "response_lengths", "loss_masks", "sample_indices", "rollout_ids"]:
            rollout_data[key] = [data[key][idx] for idx in partition]
        rollout_data["total_lengths"] = data["total_lengths"]
        rollout_data["global_batch_sizes"] = global_batch_sizes
        rollout_data["num_microbatches"] = num_microbatches
        rollout_data["micro_batch_indices"] = micro_batch_indices[rank]
        refs.append(Box(ray.put(rollout_data)))
    return refs


def _collect_values(worker_outputs):
    values_by_sample_index = {}
    rank_summaries = []
    for output in worker_outputs:
        rank_summaries.append({key: output.get(key) for key in ["dp_rank", "tp_rank", "pp_rank", "is_pipeline_last_stage"]})
        if output.get("tp_rank") != 0 or "values" not in output:
            continue
        for sample_index, value in zip(output["sample_indices"], output["values"], strict=True):
            values_by_sample_index[int(sample_index)] = _as_float_list(value)
    return values_by_sample_index, rank_summaries


def _records_from_values(group_samples, positions_by_sample, metadata, values_by_sample_index, topm, *, gamma=1.0, lambd=1.0):
    trajectory_values = {}
    trajectory_advantages = {}
    records = []
    alignment_errors = []

    for sample_index, meta in enumerate(metadata):
        if meta["kind"] == "trajectory":
            trajectory_values[meta["sample_offset"]] = values_by_sample_index[sample_index]
            sample = group_samples[meta["sample_offset"]]
            trajectory_advantages[meta["sample_offset"]] = compute_gae_advantages(
                values_by_sample_index[sample_index],
                reward=float(sample.get("reward", 0)),
                gamma=gamma,
                lambd=lambd,
            )

    candidate_values = defaultdict(list)
    for sample_index, meta in enumerate(metadata):
        if meta["kind"] != "candidate":
            continue
        key = (meta["sample_offset"], meta["position"])
        candidate_values[key].append((meta["candidate_rank"], meta["token_id"], values_by_sample_index[sample_index][0]))

    for sample_offset, sample in enumerate(group_samples):
        prompt_length = len(sample["tokens"]) - int(sample["response_length"])
        for t in positions_by_sample[sample_offset]:
            candidates = sorted(candidate_values[(sample_offset, t)])
            topm_ids = [token_id for _, token_id, _ in candidates]
            values = [value for _, _, value in candidates]
            topm_logprobs = [float(x) for x in sample["rollout_topm_logprobs"][t][:topm]]
            probs = [math.exp(x) for x in topm_logprobs]
            sampled_token = int(sample["tokens"][prompt_length + t])
            sampled_candidate_value = None
            for token_id, value in zip(topm_ids, values, strict=True):
                if token_id == sampled_token:
                    sampled_candidate_value = value
                    break
            trajectory_value = trajectory_values[sample_offset][t + 1]
            if sampled_candidate_value is not None:
                alignment_errors.append(abs(sampled_candidate_value - trajectory_value))
            records.append(
                {
                    "sample_offset": sample_offset,
                    "position": t,
                    "reward": int(sample.get("reward", 0)),
                    "status": sample.get("status"),
                    "sampled_token_in_topm": sampled_candidate_value is not None,
                    "sampled_token": sampled_token,
                    "topm_ids": topm_ids,
                    "topm_logprobs": topm_logprobs,
                    "topm_probs": probs,
                    "candidate_values": values,
                    "trajectory_value_after_sampled_token": trajectory_value,
                    "sampled_candidate_value": sampled_candidate_value,
                    "base_value": trajectory_values[sample_offset][t],
                    "advantage": trajectory_advantages[sample_offset][t],
                }
            )

    return records, alignment_errors


def _write_report(output_dir, payload):
    summary = payload["summary"]
    verdict = payload["verdict"]
    lines = [
        f"# RB k-variance probe",
        "",
        f"Verdict: **{verdict}**",
        "",
        f"- rollout dump: `{payload['rollout_dump']}`",
        f"- checkpoint load: `{payload['critic_load']}`",
        f"- checkpoint iteration: `{payload['checkpoint_iteration']}`",
        f"- group_index: `{payload['group_index']}`",
        f"- rewards: `{payload['rewards']}`",
        f"- positions: `{summary['num_positions']}`",
        f"- CP/TP/PP: `{payload['parallel_config']}`",
        f"- alignment max abs error: `{payload['alignment']['max_abs_error']}`",
        "",
        "## Summary",
        "",
        "| metric | min | p25 | median | p75 | max | mean |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in [
        "std_k",
        "weighted_std_k",
        "normalized_std_k",
        "delta_rb",
        "abs_delta_rb",
        "abs_delta_rb_over_adv_std",
        "p_c",
        "entropy_tail_bucket",
    ]:
        row = summary[name]
        lines.append(
            f"| {name} | {row['min']:.6g} | {row['p25']:.6g} | {row['median']:.6g} | "
            f"{row['p75']:.6g} | {row['max']:.6g} | {row['mean']:.6g} |"
        )
    lines.extend(
        [
            "",
            "## Entropy buckets",
            "",
            "| bucket | count | entropy range | weighted_std_k median | abs_delta_rb median | abs_delta/std_adv median |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for bucket in summary["entropy_buckets"]:
        lines.append(
            f"| {bucket['bucket']} | {bucket['count']} | "
            f"{bucket['entropy_tail_bucket_min']:.6g}-{bucket['entropy_tail_bucket_max']:.6g} | "
            f"{bucket['weighted_std_k']['median']:.6g} | "
            f"{bucket['abs_delta_rb']['median']:.6g} | "
            f"{bucket['abs_delta_rb_over_adv_std']['median']:.6g} |"
        )
    lines.extend(
        [
            "",
            "## P(C) buckets",
            "",
            json.dumps(summary["std_k_by_pc_bucket"], indent=2, ensure_ascii=False),
        ]
    )
    Path(output_dir, "report.md").write_text("\n".join(lines) + "\n")


def _write_entropy_bucket_csv(output_dir, buckets):
    path = Path(output_dir, "entropy_buckets.csv")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "bucket",
                "count",
                "entropy_min",
                "entropy_max",
                "pc_median",
                "weighted_std_k_median",
                "abs_delta_rb_median",
                "abs_delta_rb_over_adv_std_median",
            ],
        )
        writer.writeheader()
        for bucket in buckets:
            writer.writerow(
                {
                    "bucket": bucket["bucket"],
                    "count": bucket["count"],
                    "entropy_min": bucket["entropy_tail_bucket_min"],
                    "entropy_max": bucket["entropy_tail_bucket_max"],
                    "pc_median": bucket["p_c"]["median"],
                    "weighted_std_k_median": bucket["weighted_std_k"]["median"],
                    "abs_delta_rb_median": bucket["abs_delta_rb"]["median"],
                    "abs_delta_rb_over_adv_std_median": bucket["abs_delta_rb_over_adv_std"]["median"],
                }
            )


def _write_entropy_bucket_plot(output_dir, buckets):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        Path(output_dir, "plot_error.txt").write_text(f"Failed to import matplotlib: {exc}\n")
        return None

    labels = [str(bucket["bucket"]) for bucket in buckets]
    weighted_std = [bucket["weighted_std_k"]["median"] for bucket in buckets]
    abs_delta = [bucket["abs_delta_rb"]["median"] for bucket in buckets]
    ratio = [bucket["abs_delta_rb_over_adv_std"]["median"] for bucket in buckets]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].bar(labels, weighted_std, color="#3b82f6")
    axes[0].set_title("weighted_std_k by entropy")
    axes[0].set_xlabel("entropy bucket low -> high")
    axes[0].set_ylabel("median weighted_std_k")

    axes[1].bar(labels, abs_delta, color="#059669")
    axes[1].set_title("|Delta RB| by entropy")
    axes[1].set_xlabel("entropy bucket low -> high")
    axes[1].set_ylabel("median |Delta RB|")

    axes[2].bar(labels, ratio, color="#dc2626")
    axes[2].axhline(0.05, color="#525252", linestyle="--", linewidth=1, label="5%")
    axes[2].axhline(0.10, color="#171717", linestyle=":", linewidth=1, label="10%")
    axes[2].set_title("|Delta RB| / std(adv)")
    axes[2].set_xlabel("entropy bucket low -> high")
    axes[2].set_ylabel("median ratio")
    axes[2].legend()

    fig.tight_layout()
    path = Path(output_dir, "entropy_buckets.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return str(path)


def run_probe(args):
    output_dir = Path(args.probe_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dump = torch.load(args.probe_rollout_dump, map_location="cpu")
    target_correct_list = _parse_int_list(args.probe_target_correct_list) or [args.probe_target_correct]
    group_samples, selected_groups = select_probe_groups(
        dump["samples"],
        group_size=args.probe_group_size,
        target_correct_list=target_correct_list,
        groups_per_target=args.probe_groups_per_target,
        group_index=args.probe_group_index,
    )
    positions_by_sample = [
        select_probe_positions(
            int(sample["response_length"]),
            sample["rollout_topm_logprobs"],
            positions_per_sample=args.probe_positions_per_sample,
        )
        for sample in group_samples
    ]
    probe_samples, metadata = _make_probe_samples(group_samples, positions_by_sample, args.probe_topm)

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
    rollout_data_refs = _build_rollout_data_refs(critic_args, train_parallel_config, probe_samples)
    worker_outputs = ray.get(critic_group.async_probe_values(rollout_data_refs))
    values_by_sample_index, rank_summaries = _collect_values(worker_outputs)

    missing = sorted(set(range(len(probe_samples))) - set(values_by_sample_index))
    if missing:
        raise RuntimeError(f"Missing values for sample indices: {missing[:20]} (total {len(missing)})")

    records, alignment_errors = _records_from_values(
        group_samples,
        positions_by_sample,
        metadata,
        values_by_sample_index,
        args.probe_topm,
        gamma=float(getattr(args, "gamma", 1.0)),
        lambd=float(getattr(args, "lambd", 1.0)),
    )
    summary = summarize_probe_records(records, entropy_num_buckets=args.probe_entropy_num_buckets)
    median_norm = summary["normalized_std_k"]["median"]
    median_std = summary["std_k"]["median"]
    high_entropy_bucket = summary["entropy_buckets"][-1] if summary["entropy_buckets"] else None
    high_entropy_ratio = (
        high_entropy_bucket["abs_delta_rb_over_adv_std"]["median"] if high_entropy_bucket is not None else 0.0
    )
    if high_entropy_ratio >= args.probe_material_threshold:
        verdict = "RB_LEVERAGE_HIGH_ENTROPY"
    elif median_norm >= 0.05 and median_std > 0:
        verdict = "PASS_BUT_LOW_WEIGHTED_LEVERAGE"
    else:
        verdict = "FAIL_OR_WEAK_SIGNAL"
    _write_entropy_bucket_csv(output_dir, summary["entropy_buckets"])
    plot_path = _write_entropy_bucket_plot(output_dir, summary["entropy_buckets"])
    payload = {
        "verdict": verdict,
        "rollout_dump": args.probe_rollout_dump,
        "critic_load": getattr(critic_args, "load", None),
        "checkpoint_iteration": _read_checkpoint_iteration(getattr(critic_args, "load", None)),
        "group_index": args.probe_group_index,
        "selected_groups": selected_groups,
        "rewards": [int(sample.get("reward", 0)) for sample in group_samples],
        "statuses": [sample.get("status") for sample in group_samples],
        "positions_by_sample": positions_by_sample,
        "num_probe_samples": len(probe_samples),
        "plot_path": plot_path,
        "gae": {"gamma": float(getattr(args, "gamma", 1.0)), "lambd": float(getattr(args, "lambd", 1.0))},
        "parallel_config": train_parallel_config,
        "rank_summaries": rank_summaries,
        "alignment": {
            "num_checked": len(alignment_errors),
            "max_abs_error": max(alignment_errors) if alignment_errors else None,
            "mean_abs_error": _mean(alignment_errors) if alignment_errors else None,
            "convention": "slime values[t] is V(s_t), before sampling y_t; V(s_t + y_t) aligns with values[t+1]",
        },
            "summary": summary,
        "records": records,
    }
    Path(output_dir, "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    _write_report(output_dir, payload)
    print(
        json.dumps(
            {
                key: payload[key]
                for key in [
                    "verdict",
                    "checkpoint_iteration",
                    "selected_groups",
                    "alignment",
                    "num_probe_samples",
                    "plot_path",
                    "summary",
                ]
            },
            indent=2,
        )
    )


def main():
    args = parse_args(add_probe_arguments)
    run_probe(args)


if __name__ == "__main__":
    main()
