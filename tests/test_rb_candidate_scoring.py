import math

from slime.backends.megatron_utils.rb_candidate_scoring import (
    CandidateDescriptor,
    build_candidate_descriptors,
    select_entropy_positions,
    summarize_value_errors,
)
from examples.critic.k_variance_probe import build_probe_candidate_tokens


def test_select_entropy_positions_uses_fixed_count_and_descending_entropy():
    topm_logprobs = [
        [math.log(0.90), math.log(0.05)],
        [math.log(0.30), math.log(0.25)],
        [math.log(0.60), math.log(0.20)],
    ]

    selected = select_entropy_positions(topm_logprobs, count=2)

    assert selected == [1, 2]


def test_candidate_descriptor_records_probe_alignment_indices():
    descriptor = CandidateDescriptor(
        sample_index=3,
        response_index=5,
        candidate_index=2,
        candidate_token_id=12345,
        next_token_id=678,
        base_value_index=5,
        sampled_value_index=6,
        is_sampled_token=False,
    )

    assert descriptor.base_value_index == descriptor.response_index
    assert descriptor.sampled_value_index == descriptor.response_index + 1


def test_build_probe_candidate_tokens_reads_candidate_position():
    tokens = [10, 11, 20, 21, 22, 23]
    candidate_tokens, read_index = build_probe_candidate_tokens(
        tokens=tokens,
        prompt_length=2,
        response_index=1,
        candidate_token=999,
    )

    assert candidate_tokens == [10, 11, 20, 999, 22]
    assert candidate_tokens[read_index] == 999


def test_build_candidate_descriptors_skips_terminal_positions():
    sample = {
        "tokens": [1, 2, 10, 11, 12],
        "response_length": 3,
        "prompt_length": 2,
        "rollout_topm_ids": [[101, 102], [201, 202], [301, 302]],
        "rollout_topm_logprobs": [[-0.1, -2.0], [-1.0, -1.2], [-0.3, -1.5]],
    }

    descriptors = build_candidate_descriptors([sample], positions_per_sample=2, topm=2)

    assert [descriptor.response_index for descriptor in descriptors] == [1, 1, 0, 0]
    assert all(descriptor.response_index != 2 for descriptor in descriptors)
    assert [descriptor.candidate_token_id for descriptor in descriptors] == [201, 202, 101, 102]


def test_summarize_value_errors_reports_max_mean_and_p99():
    summary = summarize_value_errors(
        oracle_values=[1.0, 2.0, 3.0, 4.0],
        optimized_values=[1.001, 1.998, 3.003, 3.996],
    )

    assert round(summary["max_abs_error"], 6) == 0.004
    assert round(summary["mean_abs_error"], 6) == 0.0025
    assert summary["num_values"] == 4
    assert summary["passes_bf16_gate"] is True
