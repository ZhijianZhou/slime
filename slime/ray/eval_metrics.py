import copy
from collections import OrderedDict
from typing import Any

from slime.utils.types import Sample


def _eval_rollout_key(sample: Sample) -> Any:
    if sample.rollout_id is not None:
        return sample.rollout_id
    if sample.session_id:
        return sample.session_id
    return sample.index


def collapse_samples_by_rollout(args, samples: list[Sample]) -> list[Sample]:
    """Collapse fan-out segments back to one sample per rollout execution."""
    grouped: OrderedDict[Any, list[Sample]] = OrderedDict()
    for sample in samples:
        grouped.setdefault(_eval_rollout_key(sample), []).append(sample)

    collapsed_samples: list[Sample] = []
    for group in grouped.values():
        reward = float(sum(sample.get_reward_value(args) for sample in group))
        merged = copy.copy(group[0])
        merged.reward = reward
        merged.response = "".join(sample.response for sample in group)
        merged.response_length = sum(sample.response_length for sample in group)
        merged.loss_mask = [token for sample in group for token in (sample.loss_mask or [])]
        merged.metadata = dict(group[0].metadata) if isinstance(group[0].metadata, dict) else {}
        merged.metadata["rollout_segment_count"] = len(group)
        if any(sample.status == Sample.Status.TRUNCATED for sample in group):
            merged.status = Sample.Status.TRUNCATED
        collapsed_samples.append(merged)

    return collapsed_samples


def collapse_eval_rewards_by_rollout(args, samples: list[Sample]) -> tuple[list[float], list[Sample]]:
    """Collapse fan-out eval segments back to one reward per rollout execution."""
    collapsed_samples = collapse_samples_by_rollout(args, samples)
    collapsed_rewards = [float(sample.get_reward_value(args)) for sample in collapsed_samples]
    return collapsed_rewards, collapsed_samples
