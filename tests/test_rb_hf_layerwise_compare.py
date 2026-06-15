import torch

from examples.critic.rb_hf_layerwise_compare import (
    compare_manual_qk_norm_outputs,
    compare_hf_layer_outputs,
    compare_hf_fused_submodule_outputs,
    compare_hf_submodule_outputs,
    manual_rmsnorm_vector,
    manual_rmsnorm_heads_flat,
    pack_hf_fc1_to_megatron_local,
    pack_hf_head_norm_to_megatron_local,
    pack_hf_qkv_to_megatron_local,
    select_megatron_owner_trace,
    summarize_layer_errors,
    unpack_megatron_qkv_local,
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


def test_unpack_megatron_qkv_local_returns_q_and_k_heads():
    packed = torch.tensor([1.0, 2.0, 3.0, 4.0, 101.0, 102.0, 201.0, 202.0])

    q, k = unpack_megatron_qkv_local(
        packed,
        num_attention_heads=4,
        num_query_groups=2,
        head_dim=2,
        tp_size=2,
    )

    assert q.tolist() == [1.0, 2.0, 3.0, 4.0]
    assert k.tolist() == [101.0, 102.0]


def test_manual_rmsnorm_heads_flat_normalizes_each_head():
    output = manual_rmsnorm_heads_flat(
        torch.tensor([3.0, 4.0, 5.0, 12.0]),
        torch.tensor([1.0, 2.0]),
        head_dim=2,
        eps=1e-6,
        output_dtype=torch.float32,
    )

    expected0 = torch.tensor([3.0, 8.0]) * (12.5 + 1e-6) ** -0.5
    expected1 = torch.tensor([5.0, 24.0]) * (84.5 + 1e-6) ** -0.5
    assert torch.allclose(output, torch.cat([expected0, expected1]))


def test_pack_hf_qkv_to_megatron_local_uses_grouped_qkv_order():
    q = torch.arange(1, 1 + 8, dtype=torch.float32).reshape(1, 1, 8)
    k = torch.arange(101, 105, dtype=torch.float32).reshape(1, 1, 4)
    v = torch.arange(201, 205, dtype=torch.float32).reshape(1, 1, 4)

    packed = pack_hf_qkv_to_megatron_local(
        q,
        k,
        v,
        read_index=0,
        num_attention_heads=4,
        num_query_groups=2,
        head_dim=2,
        tp_rank=1,
        tp_size=2,
    )

    assert packed.tolist() == [5.0, 6.0, 7.0, 8.0, 103.0, 104.0, 203.0, 204.0]


def test_pack_hf_fc1_to_megatron_local_supports_candidate_layouts():
    gate = torch.arange(1, 9, dtype=torch.float32).reshape(1, 1, 8)
    up = torch.arange(101, 109, dtype=torch.float32).reshape(1, 1, 8)

    sharded = pack_hf_fc1_to_megatron_local(gate, up, read_index=0, tp_rank=1, tp_size=2, layout="gate_up_sharded")
    contiguous = pack_hf_fc1_to_megatron_local(gate, up, read_index=0, tp_rank=1, tp_size=2, layout="contiguous_global")

    assert sharded.tolist() == [5.0, 6.0, 7.0, 8.0, 105.0, 106.0, 107.0, 108.0]
    assert contiguous.tolist() == [101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0]


def test_pack_hf_head_norm_to_megatron_local_selects_tp_heads():
    heads = torch.arange(1, 1 + 16, dtype=torch.float32).reshape(1, 1, 4, 4)

    packed = pack_hf_head_norm_to_megatron_local(heads, read_index=0, tp_rank=1, tp_size=2)

    assert packed.tolist() == [9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]


def test_compare_hf_fused_submodule_outputs_reports_qkv_and_fc1_rows():
    traces = [
        {
            "read_index": 0,
            "rank": {"tp_rank": 1},
            "submodules": [
                {
                    "name": "decoder.layers.0.self_attention.linear_qkv",
                    "output_shape": [1, 1, 8],
                    "output_read_vector": [5.0, 6.0, 7.0, 8.0, 103.0, 104.0, 203.0, 204.0],
                    "output_read_metadata": {"tp_rank": 1, "tp_size": 2, "owns_read_position": True},
                },
                {
                    "name": "decoder.layers.0.mlp.linear_fc1",
                    "output_shape": [1, 1, 8],
                    "output_read_vector": [5.0, 6.0, 7.0, 8.0, 105.0, 106.0, 107.0, 108.0],
                    "output_read_metadata": {"tp_rank": 1, "tp_size": 2, "owns_read_position": True},
                },
                {
                    "name": "decoder.layers.0.self_attention.q_layernorm",
                    "output_shape": [1, 1, 2, 4],
                    "output_read_vector": [9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0],
                    "output_read_metadata": {"tp_rank": 1, "tp_size": 2, "owns_read_position": True},
                },
            ],
        }
    ]
    submodule_outputs = {
        "model.layers.0.self_attn.q_proj": {"output": torch.arange(1, 9, dtype=torch.float32).reshape(1, 1, 8)},
        "model.layers.0.self_attn.k_proj": {"output": torch.arange(101, 105, dtype=torch.float32).reshape(1, 1, 4)},
        "model.layers.0.self_attn.v_proj": {"output": torch.arange(201, 205, dtype=torch.float32).reshape(1, 1, 4)},
        "model.layers.0.self_attn.q_norm": {"output": torch.arange(1, 17, dtype=torch.float32).reshape(1, 1, 4, 4)},
        "model.layers.0.mlp.gate_proj": {"output": torch.arange(1, 9, dtype=torch.float32).reshape(1, 1, 8)},
        "model.layers.0.mlp.up_proj": {"output": torch.arange(101, 109, dtype=torch.float32).reshape(1, 1, 8)},
    }

    rows = compare_hf_fused_submodule_outputs(
        traces,
        submodule_outputs,
        num_attention_heads=4,
        num_query_groups=2,
        head_dim=2,
    )

    assert rows[0]["megatron_name"] == "decoder.layers.0.self_attention.linear_qkv"
    assert rows[0]["max_abs_error"] == 0.0
    assert rows[1]["layout"] == "gate_up_sharded"
    assert rows[1]["max_abs_error"] == 0.0
    assert rows[2]["layout"] == "contiguous_global"
    assert rows[3]["megatron_name"] == "decoder.layers.0.self_attention.q_layernorm"
    assert rows[3]["layout"] == "tp_head_shard"
    assert rows[3]["max_abs_error"] == 0.0


def test_compare_manual_qk_norm_outputs_uses_megatron_qkv_inputs():
    traces = [
        {
            "read_index": 0,
            "rank": {"tp_rank": 0},
            "submodules": [
                {
                    "name": "decoder.layers.0.self_attention.linear_qkv",
                    "output_read_vector": [3.0, 4.0, 5.0, 12.0, 7.0, 24.0, 0.0, 0.0],
                    "output_read_metadata": {"tp_rank": 0, "tp_size": 2, "owns_read_position": True},
                },
                {
                    "name": "decoder.layers.0.self_attention.q_layernorm",
                    "output_read_vector": manual_rmsnorm_heads_flat(
                        torch.tensor([3.0, 4.0, 5.0, 12.0]),
                        torch.tensor([1.0, 2.0]),
                        head_dim=2,
                        eps=1e-6,
                        output_dtype=torch.float32,
                    ).tolist(),
                    "output_read_metadata": {"tp_rank": 0, "tp_size": 2, "owns_read_position": True},
                },
                {
                    "name": "decoder.layers.0.self_attention.k_layernorm",
                    "output_read_vector": manual_rmsnorm_heads_flat(
                        torch.tensor([7.0, 24.0]),
                        torch.tensor([1.0, 2.0]),
                        head_dim=2,
                        eps=1e-6,
                        output_dtype=torch.float32,
                    ).tolist(),
                    "output_read_metadata": {"tp_rank": 0, "tp_size": 2, "owns_read_position": True},
                },
            ],
        }
    ]
    submodule_outputs = {
        "model.layers.0.self_attn.q_norm": {"weight": torch.tensor([1.0, 2.0]), "eps": 1e-6},
        "model.layers.0.self_attn.k_norm": {"weight": torch.tensor([1.0, 2.0]), "eps": 1e-6},
    }

    rows = compare_manual_qk_norm_outputs(
        traces,
        submodule_outputs,
        num_attention_heads=4,
        num_query_groups=2,
        head_dim=2,
    )

    assert [row["norm"] for row in rows] == ["q_norm", "k_norm"]
    assert rows[0]["input_source"] == "megatron_linear_qkv"
    assert rows[0]["max_abs_error"] == 0.0
    assert rows[1]["max_abs_error"] == 0.0


def test_compare_manual_qk_norm_outputs_can_emit_bf16_mode():
    traces = [
        {
            "read_index": 0,
            "rank": {"tp_rank": 0},
            "submodules": [
                {
                    "name": "decoder.layers.0.self_attention.linear_qkv",
                    "output_read_vector": [3.0, 4.0, 5.0, 12.0, 7.0, 24.0, 0.0, 0.0],
                    "output_read_metadata": {"tp_rank": 0, "tp_size": 2, "owns_read_position": True},
                },
                {
                    "name": "decoder.layers.0.self_attention.q_layernorm",
                    "output_read_vector": [0.0, 0.0, 0.0, 0.0],
                    "output_read_metadata": {"tp_rank": 0, "tp_size": 2, "owns_read_position": True},
                },
            ],
        }
    ]
    submodule_outputs = {
        "model.layers.0.self_attn.q_norm": {"weight": torch.tensor([1.0, 2.0]), "eps": 1e-6},
        "model.layers.0.self_attn.k_norm": {"weight": torch.tensor([1.0, 2.0]), "eps": 1e-6},
    }

    rows = compare_manual_qk_norm_outputs(
        traces,
        submodule_outputs,
        num_attention_heads=4,
        num_query_groups=2,
        head_dim=2,
        output_dtypes=(torch.float32, torch.bfloat16),
    )

    assert [row["layout"] for row in rows] == ["manual_fp32_rmsnorm", "manual_bf16_rmsnorm"]
