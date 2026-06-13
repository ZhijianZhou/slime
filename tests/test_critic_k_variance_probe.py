import math

import pytest

from examples.critic.k_variance_probe import (
    _make_probe_samples,
    _records_from_values,
    compute_gae_advantages,
    find_groups_with_reward_rate,
    select_probe_positions,
    select_probe_groups,
    summarize_probe_records,
)


def test_find_groups_with_reward_rate_returns_exact_match():
    samples = []
    for group_index, rewards in [(10, [1, 0, 1, 0]), (11, [1, 1, 1, 0])]:
        for reward in rewards:
            samples.append({"group_index": group_index, "reward": reward})

    groups = find_groups_with_reward_rate(samples, group_size=4, target_correct=2)

    assert list(groups.keys()) == [10]
    assert [sample["reward"] for sample in groups[10]] == [1, 0, 1, 0]


def test_select_probe_positions_keeps_strata_and_low_probability_mass():
    topm_logprobs = [[math.log(0.9), math.log(0.09)]] * 10
    topm_logprobs[7] = [math.log(0.2), math.log(0.1)]

    positions = select_probe_positions(
        response_length=10,
        topm_logprobs=topm_logprobs,
        positions_per_sample=4,
    )

    assert 7 in positions
    assert positions == sorted(set(positions))
    assert len(positions) == 4
    assert all(0 <= pos < 9 for pos in positions)


def test_select_probe_positions_expands_beyond_four_positions():
    topm_logprobs = [[math.log(0.8), math.log(0.1)]] * 32
    topm_logprobs[11] = [math.log(0.35), math.log(0.1)]

    positions = select_probe_positions(
        response_length=32,
        topm_logprobs=topm_logprobs,
        positions_per_sample=8,
    )

    assert len(positions) == 8
    assert 11 in positions
    assert positions == sorted(set(positions))
    assert all(0 <= pos < 31 for pos in positions)


def test_select_probe_groups_spans_requested_reward_rates():
    samples = []
    for group_index, rewards in [(1, [1, 0, 0, 0]), (2, [1, 1, 0, 0]), (3, [1, 1, 1, 0]), (4, [0, 0, 0, 0])]:
        for reward in rewards:
            samples.append({"group_index": group_index, "reward": reward})

    group_samples, selected = select_probe_groups(
        samples,
        group_size=4,
        target_correct_list=[1, 2, 3],
        groups_per_target=1,
        group_index=None,
    )

    assert [item["group_index"] for item in selected] == [1, 2, 3]
    assert [item["correct"] for item in selected] == [1, 2, 3]
    assert len(group_samples) == 12


def test_summarize_probe_records_reports_core_statistics():
    records = [
        {"candidate_values": [1.0, 2.0, 3.0], "topm_probs": [0.2, 0.3, 0.4], "base_value": 1.5, "advantage": 0.5},
        {"candidate_values": [2.0, 2.0, 2.0], "topm_probs": [0.1, 0.1, 0.1], "base_value": 2.0, "advantage": -0.5},
    ]

    summary = summarize_probe_records(records, entropy_num_buckets=2)

    assert summary["num_positions"] == 2
    assert summary["std_k"]["max"] > summary["std_k"]["min"]
    assert summary["weighted_std_k"]["max"] > 0
    assert "delta_rb" in summary
    assert summary["std_advantage"] == 0.5
    assert "abs_delta_rb_over_adv_std" in summary
    assert summary["entropy_buckets"]


def test_compute_gae_advantages_uses_outcome_reward_on_last_token():
    advantages = compute_gae_advantages([0.2, 0.3, 0.4], reward=1.0, gamma=1.0, lambd=1.0)

    assert advantages == pytest.approx([0.8, 0.7, 0.6])


def test_candidate_values_align_to_state_after_candidate_token():
    sample = {
        "tokens": [10, 11, 101, 102, 103],
        "response_length": 3,
        "rollout_topm_ids": [[], [202, 102], []],
        "rollout_topm_logprobs": [[], [math.log(0.4), math.log(0.3)], []],
        "reward": 1,
        "status": "completed",
    }
    positions_by_sample = [[1]]

    probe_samples, metadata = _make_probe_samples([sample], positions_by_sample, topm=2)

    assert probe_samples[1]["tokens"] == [10, 11, 101, 202, 103]
    assert probe_samples[2]["tokens"] == [10, 11, 101, 102, 103]
    assert probe_samples[1]["response_length"] == 1

    values_by_sample_index = {
        0: [10.0, 20.0, 30.0],
        1: [50.0],
        2: [30.0],
    }
    records, alignment_errors = _records_from_values(
        [sample],
        positions_by_sample,
        metadata,
        values_by_sample_index,
        topm=2,
    )

    assert alignment_errors == [0.0]
    assert records[0]["base_value"] == 20.0
    assert records[0]["trajectory_value_after_sampled_token"] == 30.0
    assert records[0]["sampled_candidate_value"] == 30.0
