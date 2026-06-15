import torch

from examples.critic.rb_hf_layerwise_compare import (
    compare_hf_layer_outputs,
    compare_hf_submodule_outputs,
    manual_rmsnorm_vector,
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


def test_compare_hf_layer_outputs_reports_layer_errors():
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
    layer_outputs = {
        0: torch.tensor([[[0.0, 0.0], [1.25, 2.0]]]),
        1: torch.tensor([[[0.0, 0.0], [2.5, 4.5]]]),
    }

    rows = compare_hf_layer_outputs(owner_trace, layer_outputs)
    summary = summarize_layer_errors(rows)

    assert rows[0]["layer"] == "decoder.layers.0"
    assert rows[0]["max_abs_error"] == 0.25
    assert rows[1]["mean_abs_error"] == 0.5
    assert summary["num_layers"] == 2
    assert summary["max_layer_abs_error"] == 0.5


def test_compare_hf_submodule_outputs_maps_megatron_names_to_hf_names():
    owner_trace = {
        "read_index": 1,
        "submodules": [
            {
                "name": "decoder.layers.0.input_layernorm",
                "shape": [2, 1, 2],
                "input_read_vector": [1.0, 2.0],
                "output_read_vector": [1.0, 2.0],
                "read_vector": [1.0, 2.0],
            },
            {
                "name": "decoder.layers.0.self_attention",
                "shape": [2, 1, 2],
                "input_read_vector": [3.0, 4.0],
                "output_read_vector": [3.0, 4.0],
                "read_vector": [3.0, 4.0],
            },
            {
                "name": "decoder.layers.0.pre_mlp_layernorm",
                "shape": [2, 1, 2],
                "input_read_vector": [5.0, 6.0],
                "output_read_vector": [5.0, 6.0],
                "read_vector": [5.0, 6.0],
            },
            {
                "name": "decoder.layers.0.mlp",
                "shape": [2, 1, 2],
                "input_read_vector": [7.0, 8.0],
                "output_read_vector": [7.0, 8.0],
                "read_vector": [7.0, 8.0],
            },
        ],
    }
    submodule_outputs = {
        "model.layers.0.input_layernorm": {
            "input": torch.tensor([[[0.0, 0.0], [0.75, 2.0]]]),
            "output": torch.tensor([[[0.0, 0.0], [1.25, 2.0]]]),
            "weight": torch.ones(2),
            "eps": 1e-6,
        },
        "model.layers.0.self_attn": {
            "input": torch.tensor([[[0.0, 0.0], [2.5, 4.0]]]),
            "output": torch.tensor([[[0.0, 0.0], [3.5, 4.5]]]),
        },
        "model.layers.0.post_attention_layernorm": {
            "input": torch.tensor([[[0.0, 0.0], [4.0, 6.0]]]),
            "output": torch.tensor([[[0.0, 0.0], [5.0, 6.75]]]),
        },
        "model.layers.0.mlp": {
            "input": torch.tensor([[[0.0, 0.0], [6.0, 8.0]]]),
            "output": torch.tensor([[[0.0, 0.0], [7.0, 9.0]]]),
        },
    }

    rows = compare_hf_submodule_outputs(owner_trace, submodule_outputs)

    assert [row["hf_name"] for row in rows] == [
        "model.layers.0.input_layernorm",
        "model.layers.0.self_attn",
        "model.layers.0.post_attention_layernorm",
        "model.layers.0.mlp",
    ]
    assert rows[0]["max_abs_error"] == 0.25
    assert rows[0]["input_max_abs_error"] == 0.25
    assert rows[0]["output_max_abs_error"] == 0.25
    assert rows[0]["manual_rmsnorm_max_abs_error"] is not None
    assert rows[0]["placeholder_vs_manual_max_abs_error"] is not None
    assert rows[-1]["mean_abs_error"] == 0.5


def test_manual_rmsnorm_vector_matches_qwen3_formula():
    output = manual_rmsnorm_vector([3.0, 4.0], torch.tensor([1.0, 2.0]), 1e-6, output_dtype=torch.float32)

    expected_scale = (12.5 + 1e-6) ** -0.5
    assert torch.allclose(output, torch.tensor([3.0 * expected_scale, 8.0 * expected_scale]))
