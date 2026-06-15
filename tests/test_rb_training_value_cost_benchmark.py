from examples.critic.rb_training_value_cost_benchmark import build_value_cost_data, summarize_samples


def test_summarize_samples_counts_rollout_value_workload():
    samples = [
        {"tokens": [10, 11, 20, 21], "response_length": 2},
        {"tokens": [30, 31, 32, 33, 34], "response_length": 3},
    ]

    summary = summarize_samples(samples)

    assert summary == {
        "num_samples": 2,
        "num_tokens": 9,
        "num_response_positions": 5,
        "response_length_min": 2,
        "response_length_max": 3,
        "response_length_mean": 2.5,
    }


def test_build_value_cost_data_uses_real_sampled_sequences():
    samples = [
        {"tokens": [10, 11, 20, 21], "response_length": 2},
        {"tokens": [30, 31, 32], "response_length": 1},
    ]

    data = build_value_cost_data(samples)

    assert data == {
        "tokens": [[10, 11, 20, 21], [30, 31, 32]],
        "response_lengths": [2, 1],
        "loss_masks": [[1, 1], [1]],
        "sample_indices": [0, 1],
        "rollout_ids": [0, 1],
        "total_lengths": [4, 3],
    }
