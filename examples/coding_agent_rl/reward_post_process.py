from collections import OrderedDict
from typing import Any

import torch


def _rollout_key(sample) -> Any:
    if getattr(sample, "rollout_id", None) is not None:
        return sample.rollout_id
    if getattr(sample, "session_id", None):
        return sample.session_id
    return sample.index


def normalize_fanned_agent_rewards(args, samples):
    """Normalize compact/fan-out rewards per prompt at rollout level.

    Coding-agent rollouts can split one trajectory into multiple training
    segments. Segment rewards are additive, so normalize the summed trajectory
    reward within each prompt group, then assign that trajectory advantage to
    every segment from the same rollout.
    """
    raw_rewards = [sample.get_reward_value(args) for sample in samples]
    if not getattr(args, "rewards_normalization", True):
        return raw_rewards, raw_rewards

    groups: OrderedDict[Any, OrderedDict[Any, list[int]]] = OrderedDict()
    for pos, sample in enumerate(samples):
        prompt_key = sample.group_index if sample.group_index is not None else pos
        rollout_key = _rollout_key(sample)
        groups.setdefault(prompt_key, OrderedDict()).setdefault(rollout_key, []).append(pos)

    normalized = [0.0] * len(samples)
    use_std = getattr(args, "advantage_estimator", "") in {"grpo", "gspo"} and getattr(
        args, "grpo_std_normalization", True
    )
    for rollout_groups in groups.values():
        rollout_positions = list(rollout_groups.values())
        rollout_rewards = torch.tensor(
            [sum(float(raw_rewards[pos]) for pos in positions) for positions in rollout_positions],
            dtype=torch.float,
        )
        rollout_rewards = rollout_rewards - rollout_rewards.mean()
        if use_std:
            rollout_rewards = rollout_rewards / (rollout_rewards.std() + 1e-6)
        for positions, reward in zip(rollout_positions, rollout_rewards.tolist(), strict=True):
            for pos in positions:
                normalized[pos] = reward

    return raw_rewards, normalized
