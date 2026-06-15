import torch

from examples.critic.rb_hf_layerwise_compare import (
    compare_hf_hidden_states,
    select_megatron_owner_trace,
    summarize_layer_errors,
)


def test_select_megatron_owner_trace_requires_exactly_one_owner():
    traces = [
        {
            "descriptor": {"global_sample_index": 0, "response_index": 1, "candidate_index": 0},
            "layers": [{"read_metadata": {"owns_read_position": False}, "read_vector": None}],
        },
        {
            "descriptor": {"global_sample_index": 0, "response_index": 1, "candidate_index": 0},
            "layers": [{"read_metadata": {"owns_read_position": True}, "read_vector": [1.0]}],
        },
    ]

    owner = select_megatron_owner_trace(traces)

    assert owner is traces[1]


def test_compare_hf_hidden_states_reports_layer_errors():
    owner_trace = {
        "read_index": 1,
        "layers": [
            {
                "name": "decoder.layers.0",
                "shape": [2, 1, 2],
                "read_vector": [1.0, 2.0],
            },
            {
                "name": "decoder.layers.1",
                "shape": [2, 1, 2],
                "read_vector": [3.0, 4.0],
            },
        ],
    }
    hidden_states = (
        torch.zeros(1, 2, 2),
        torch.tensor([[[0.0, 0.0], [1.25, 2.0]]]),
        torch.tensor([[[0.0, 0.0], [2.5, 4.5]]]),
    )

    rows = compare_hf_hidden_states(owner_trace, hidden_states)
    summary = summarize_layer_errors(rows)

    assert rows[0]["layer"] == "decoder.layers.0"
    assert rows[0]["max_abs_error"] == 0.25
    assert rows[1]["mean_abs_error"] == 0.5
    assert summary["num_layers"] == 2
    assert summary["max_layer_abs_error"] == 0.5
