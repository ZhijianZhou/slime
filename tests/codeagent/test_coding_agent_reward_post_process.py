from types import SimpleNamespace

import pytest

from examples.coding_agent_rl.reward_post_process import normalize_fanned_agent_rewards
from slime.utils.types import Sample


def _sample(*, group_index, rollout_id, reward):
    return Sample(
        group_index=group_index,
        index=rollout_id,
        rollout_id=rollout_id,
        reward=reward,
        response="x",
        response_length=1,
        loss_mask=[1],
    )


@pytest.mark.unit
def test_normalize_fanned_agent_rewards_groups_segments_by_rollout_inside_prompt():
    args = SimpleNamespace(
        reward_key=None,
        rewards_normalization=True,
        grpo_std_normalization=False,
        advantage_estimator="gspo",
    )
    samples = [
        _sample(group_index=0, rollout_id=10, reward=0.5),
        _sample(group_index=0, rollout_id=10, reward=0.5),
        _sample(group_index=0, rollout_id=11, reward=0.0),
    ]

    raw_rewards, normalized_rewards = normalize_fanned_agent_rewards(args, samples)

    assert raw_rewards == [0.5, 0.5, 0.0]
    assert normalized_rewards == [0.5, 0.5, -0.5]
