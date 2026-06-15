import math
import os

import torch

from slime.backends.megatron_utils.rb_candidate_scoring import (
    CandidateDescriptor,
    _read_hidden_vector,
    build_arbitrary_probe_shape_inputs,
    build_prefix_candidate_last_inputs,
    build_tree_mask_inputs,
    build_candidate_descriptors,
    rollout_batch_to_samples,
    select_entropy_positions,
    score_candidates_with_causal_env_probe_shape,
    score_candidates_with_causal_mask_probe_shape,
    score_candidates_with_causal_temp_probe_shape,
    score_candidates_with_causal_type_probe_shape,
    score_candidates_with_causal_unfused_probe_shape,
    score_candidates_with_position_probe_shape,
    score_candidates_with_tree_mask,
    score_candidates_with_tree_mask_no_env,
    score_candidates_with_tree_mask_unfused,
    summarize_std_guard,
    summarize_value_errors,
    trace_candidates_with_causal_prefix_probe_shape,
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


def test_summarize_std_guard_fails_when_optimized_collapses_nonzero_oracle_spread():
    summary = summarize_std_guard(
        oracle_groups=[[1.0, 1.2, 1.4], [3.0, 3.0]],
        optimized_groups=[[2.0, 2.0, 2.0], [4.0, 4.0]],
    )

    assert summary["std_guard_passed"] is False
    assert summary["oracle_nonzero_std_groups"] == 1
    assert summary["optimized_zero_std_groups"] == 1
    assert summary["max_oracle_std"] > 0.0


def test_build_tree_mask_inputs_appends_candidates_with_prefix_self_mask():
    sample = {
        "tokens": [10, 11, 20, 21, 22],
        "response_length": 3,
        "prompt_length": 2,
    }
    descriptor = CandidateDescriptor(
        sample_index=0,
        response_index=1,
        candidate_index=0,
        candidate_token_id=999,
        next_token_id=22,
        base_value_index=1,
        sampled_value_index=2,
        is_sampled_token=False,
    )

    tokens, position_ids, attention_mask, read_indices = build_tree_mask_inputs([sample], [descriptor])

    assert tokens.tolist() == [[10, 11, 20, 21, 22, 999]]
    assert position_ids.tolist() == [[0, 1, 2, 3, 4, 3]]
    assert read_indices == [5]

    candidate_mask = attention_mask[0, 0, 5].tolist()
    assert candidate_mask == [False, False, False, True, True, False]
    assert attention_mask[0, 0, 4, 5].item() is True


def test_build_tree_mask_inputs_can_pad_sequence_length_to_tp_multiple():
    sample = {
        "tokens": [10, 11, 20, 21, 22],
        "response_length": 3,
        "prompt_length": 2,
    }
    descriptor = CandidateDescriptor(
        sample_index=0,
        response_index=1,
        candidate_index=0,
        candidate_token_id=999,
        next_token_id=22,
        base_value_index=1,
        sampled_value_index=2,
        is_sampled_token=False,
    )

    tokens, _, attention_mask, read_indices = build_tree_mask_inputs([sample], [descriptor], pad_to_multiple=8)

    assert tokens.shape == (1, 8)
    assert attention_mask.shape == (1, 1, 8, 8)
    assert read_indices == [5]
    assert tokens[0, 6:].tolist() == [0, 0]


def test_build_tree_mask_inputs_can_include_candidate_next_token():
    sample = {
        "tokens": [10, 11, 20, 21, 22],
        "response_length": 3,
        "prompt_length": 2,
    }
    descriptor = CandidateDescriptor(
        sample_index=0,
        response_index=1,
        candidate_index=0,
        candidate_token_id=999,
        next_token_id=22,
        base_value_index=1,
        sampled_value_index=2,
        is_sampled_token=False,
    )

    tokens, position_ids, attention_mask, read_indices = build_tree_mask_inputs(
        [sample],
        [descriptor],
        truncate_to_candidate_prefix=True,
        include_candidate_next_token=True,
    )

    assert tokens.tolist() == [[10, 11, 20, 999, 22]]
    assert position_ids.tolist() == [[0, 1, 2, 3, 4]]
    assert read_indices == [3]
    assert attention_mask[0, 0, 3].tolist() == [False, False, False, False, True]
    assert attention_mask[0, 0, 4].tolist() == [False, False, False, False, False]


def test_build_arbitrary_probe_shape_inputs_matches_oracle_token_shape():
    sample = {
        "tokens": [10, 11, 20, 21, 22],
        "response_length": 3,
        "prompt_length": 2,
    }
    descriptor = CandidateDescriptor(
        sample_index=0,
        response_index=1,
        candidate_index=0,
        candidate_token_id=999,
        next_token_id=22,
        base_value_index=1,
        sampled_value_index=2,
        is_sampled_token=False,
    )

    tokens, position_ids, attention_mask, read_indices = build_arbitrary_probe_shape_inputs([sample], [descriptor])

    assert tokens.tolist() == [[10, 11, 20, 999, 22]]
    assert position_ids.tolist() == [[0, 1, 2, 3, 4]]
    assert read_indices == [3]
    assert attention_mask[0, 0, 3].tolist() == [False, False, False, False, True]


def test_build_prefix_candidate_last_inputs_matches_sglang_score_shape():
    sample = {
        "tokens": [10, 11, 20, 21, 22],
        "response_length": 3,
        "prompt_length": 2,
    }
    descriptor = CandidateDescriptor(
        sample_index=0,
        response_index=1,
        candidate_index=0,
        candidate_token_id=999,
        next_token_id=22,
        base_value_index=1,
        sampled_value_index=2,
        is_sampled_token=False,
    )

    tokens, position_ids, attention_mask, read_indices = build_prefix_candidate_last_inputs([sample], [descriptor])

    assert tokens.tolist() == [[10, 11, 20, 999]]
    assert position_ids.tolist() == [[0, 1, 2, 3]]
    assert read_indices == [3]
    assert attention_mask[0, 0, 3].tolist() == [False, False, False, False]


def test_read_hidden_vector_handles_sequence_parallel_local_shards():
    local_tensor = torch.tensor([[[10.0, 11.0]], [[20.0, 21.0]], [[30.0, 31.0]]])

    missing, missing_metadata = _read_hidden_vector(
        local_tensor,
        read_position=5,
        sequence_length=6,
        tp_rank=0,
        tp_size=2,
    )
    assert missing is None
    assert missing_metadata["owns_read_position"] is False
    assert missing_metadata["shard_start"] == 0
    assert missing_metadata["shard_end"] == 3

    vector, metadata = _read_hidden_vector(
        local_tensor,
        read_position=5,
        sequence_length=6,
        tp_rank=1,
        tp_size=2,
    )
    assert vector.tolist() == [30.0, 31.0]
    assert metadata["owns_read_position"] is True
    assert metadata["local_index"] == 2
    assert metadata["shard_start"] == 3
    assert metadata["shard_end"] == 6


def test_read_hidden_vector_handles_full_sequence_hidden_shards():
    full_sequence_shard = torch.tensor([[[1.0]], [[2.0]], [[3.0]], [[4.0]], [[5.0]], [[6.0]]])

    vector, metadata = _read_hidden_vector(
        full_sequence_shard,
        read_position=5,
        sequence_length=6,
        tp_rank=1,
        tp_size=2,
    )

    assert vector.tolist() == [6.0]
    assert metadata["owns_read_position"] is True
    assert metadata["local_index"] == 5
    assert metadata["shard_start"] == 0
    assert metadata["shard_end"] == 6
    assert metadata["hidden_sharded"] is True


def test_read_hidden_vector_handles_full_sequence_multihead_shards():
    full_sequence_heads = torch.arange(24, dtype=torch.float32).reshape(3, 1, 2, 4)

    vector, metadata = _read_hidden_vector(
        full_sequence_heads,
        read_position=2,
        sequence_length=3,
        tp_rank=1,
        tp_size=2,
    )

    assert vector.tolist() == list(range(16, 24))
    assert metadata["owns_read_position"] is True
    assert metadata["layout"] == "sequence_batch_hidden"
    assert metadata["local_index"] == 2
    assert metadata["hidden_sharded"] is True


def test_trace_candidates_with_causal_prefix_probe_shape_returns_layer_vectors():
    class FakeSubmodule:
        def __init__(self, name, offset):
            self.name = name
            self.offset = offset
            self._hooks = []

        def register_forward_hook(self, hook):
            self._hooks.append(hook)

            class Handle:
                def remove(inner_self):
                    self._hooks.remove(hook)

            return Handle()

        def __call__(self, hidden_states):
            output = hidden_states + self.offset
            for hook in list(self._hooks):
                hook(self, (hidden_states,), output)
            return output

    class FakeLayer:
        def __init__(self, offset):
            self.offset = offset
            self._hooks = []
            self.input_layernorm = FakeSubmodule("input_layernorm", 1.0)
            self.self_attention = FakeSubmodule("self_attention", 2.0)
            self.self_attention.linear_qkv = FakeSubmodule("linear_qkv", 20.0)
            self.self_attention.q_layernorm = FakeSubmodule("q_layernorm", 21.0)
            self.self_attention.k_layernorm = FakeSubmodule("k_layernorm", 22.0)
            self.pre_mlp_layernorm = FakeSubmodule("pre_mlp_layernorm", 3.0)
            self.mlp = FakeSubmodule("mlp", 4.0)
            self.mlp.linear_fc1 = FakeSubmodule("linear_fc1", 40.0)

        def register_forward_hook(self, hook):
            self._hooks.append(hook)

            class Handle:
                def remove(inner_self):
                    self._hooks.remove(hook)

            return Handle()

        def __call__(self, hidden_states):
            hidden_states = self.input_layernorm(hidden_states)
            hidden_states = self.self_attention(hidden_states)
            hidden_states = self.self_attention.linear_qkv(hidden_states)
            hidden_states = self.self_attention.q_layernorm(hidden_states)
            hidden_states = self.self_attention.k_layernorm(hidden_states)
            hidden_states = self.pre_mlp_layernorm(hidden_states)
            hidden_states = self.mlp(hidden_states)
            hidden_states = self.mlp.linear_fc1(hidden_states)
            output = hidden_states + self.offset
            for hook in list(self._hooks):
                hook(self, (hidden_states,), output)
            return output

    class FakeModel:
        def __init__(self):
            self.layers = [FakeLayer(100.0), FakeLayer(1000.0)]

        def parameters(self):
            return iter(())

        def __call__(self, **kwargs):
            hidden = kwargs["input_ids"].float().unsqueeze(-1)
            for layer in self.layers:
                hidden = layer(hidden)
            return hidden

    sample = {
        "tokens": [10, 11, 20, 21, 22],
        "response_length": 3,
        "prompt_length": 2,
    }
    descriptor = CandidateDescriptor(
        sample_index=0,
        response_index=1,
        candidate_index=0,
        candidate_token_id=999,
        next_token_id=22,
        base_value_index=1,
        sampled_value_index=2,
        is_sampled_token=False,
    )

    traces = trace_candidates_with_causal_prefix_probe_shape(
        FakeModel(),
        [sample],
        [descriptor],
        args=None,
    )

    assert len(traces) == 1
    assert traces[0]["tokens"] == [10, 11, 20, 999]
    assert traces[0]["read_index"] == 3
    assert traces[0]["final_value"] == 2325.0
    assert traces[0]["layers"] == [
        {
            "name": "layers.0",
            "module_class": f"{FakeLayer.__module__}.test_trace_candidates_with_causal_prefix_probe_shape_returns_layer_vectors.<locals>.FakeLayer",
            "shape": [1, 4, 1],
            "read_metadata": {
                "layout": "batch_sequence_hidden",
                "local_index": 3,
                "owns_read_position": True,
                "read_position": 3,
                "sequence_axis": 1,
                "tp_rank": 0,
                "tp_size": 1,
            },
            "read_vector": [1212.0],
        },
        {
            "name": "layers.1",
            "module_class": f"{FakeLayer.__module__}.test_trace_candidates_with_causal_prefix_probe_shape_returns_layer_vectors.<locals>.FakeLayer",
            "shape": [1, 4, 1],
            "read_metadata": {
                "layout": "batch_sequence_hidden",
                "local_index": 3,
                "owns_read_position": True,
                "read_position": 3,
                "sequence_axis": 1,
                "tp_rank": 0,
                "tp_size": 1,
            },
            "read_vector": [2325.0],
        },
    ]
    assert [item["name"] for item in traces[0]["submodules"]] == [
        "layers.0.input_layernorm",
        "layers.0.self_attention",
        "layers.0.self_attention.linear_qkv",
        "layers.0.self_attention.q_layernorm",
        "layers.0.self_attention.k_layernorm",
        "layers.0.pre_mlp_layernorm",
        "layers.0.mlp",
        "layers.0.mlp.linear_fc1",
    ]
    assert traces[0]["submodules"][0]["input_read_vector"] == [999.0]
    assert traces[0]["submodules"][0]["output_read_vector"] == [1000.0]
    assert traces[0]["submodules"][0]["read_vector"] == [1000.0]
    assert traces[0]["submodules"][-1]["input_read_vector"] == [1072.0]
    assert traces[0]["submodules"][-1]["output_read_vector"] == [1112.0]
    assert traces[0]["submodules"][-1]["read_vector"] == [1112.0]


def test_score_candidates_with_tree_mask_reads_candidate_values_and_restores_mask_type():
    class FakeAttention:
        def __init__(self):
            self.attn_mask_type = "causal"
            self.window_size = (-1, 0)

    class FakeModel:
        def __init__(self):
            self.attention = FakeAttention()
            self.seen_attention_mask = None
            self.seen_position_ids = None
            self.seen_mask_type_during_forward = None
            self.seen_window_size_during_forward = None
            self.seen_nvte_fused_attn = None
            self.seen_nvte_unfused_attn = None

        def modules(self):
            return [self, self.attention]

        def __call__(self, **kwargs):
            self.seen_attention_mask = kwargs["attention_mask"]
            self.seen_position_ids = kwargs["position_ids"]
            self.seen_mask_type_during_forward = self.attention.attn_mask_type
            self.seen_window_size_during_forward = self.attention.window_size
            self.seen_nvte_fused_attn = os.environ.get("NVTE_FUSED_ATTN")
            self.seen_nvte_unfused_attn = os.environ.get("NVTE_UNFUSED_ATTN")
            return kwargs["input_ids"].float().unsqueeze(-1)

    sample = {
        "tokens": [10, 11, 20, 21, 22],
        "response_length": 3,
        "prompt_length": 2,
    }
    descriptor = CandidateDescriptor(
        sample_index=0,
        response_index=1,
        candidate_index=0,
        candidate_token_id=999,
        next_token_id=22,
        base_value_index=1,
        sampled_value_index=2,
        is_sampled_token=False,
    )
    model = FakeModel()
    old_fused = os.environ.get("NVTE_FUSED_ATTN")
    old_unfused = os.environ.get("NVTE_UNFUSED_ATTN")
    os.environ["NVTE_FUSED_ATTN"] = "0"
    os.environ["NVTE_UNFUSED_ATTN"] = "0"

    try:
        values = score_candidates_with_tree_mask(model, [sample], [descriptor], args=None)

        assert values == [999.0]
        assert model.seen_attention_mask is not None
        assert model.seen_position_ids.tolist() == [[0, 1, 2, 3]]
        assert getattr(model.seen_mask_type_during_forward, "name", model.seen_mask_type_during_forward) == "arbitrary"
        assert model.seen_window_size_during_forward == (-1, -1)
        assert model.seen_nvte_fused_attn == "1"
        assert model.seen_nvte_unfused_attn == "1"
        assert model.attention.attn_mask_type == "causal"
        assert model.attention.window_size == (-1, 0)
        assert os.environ.get("NVTE_FUSED_ATTN") == "0"
        assert os.environ.get("NVTE_UNFUSED_ATTN") == "0"
    finally:
        if old_fused is None:
            os.environ.pop("NVTE_FUSED_ATTN", None)
        else:
            os.environ["NVTE_FUSED_ATTN"] = old_fused
        if old_unfused is None:
            os.environ.pop("NVTE_UNFUSED_ATTN", None)
        else:
            os.environ["NVTE_UNFUSED_ATTN"] = old_unfused


def test_score_candidates_with_tree_mask_no_env_preserves_nvte_env():
    class FakeAttention:
        def __init__(self):
            self.attn_mask_type = "causal"
            self.window_size = (-1, 0)

    class FakeModel:
        def __init__(self):
            self.attention = FakeAttention()
            self.seen_attention_mask = None
            self.seen_position_ids = None
            self.seen_mask_type_during_forward = None
            self.seen_window_size_during_forward = None
            self.seen_nvte_fused_attn = None
            self.seen_nvte_unfused_attn = None

        def modules(self):
            return [self, self.attention]

        def __call__(self, **kwargs):
            self.seen_attention_mask = kwargs["attention_mask"]
            self.seen_position_ids = kwargs["position_ids"]
            self.seen_mask_type_during_forward = self.attention.attn_mask_type
            self.seen_window_size_during_forward = self.attention.window_size
            self.seen_nvte_fused_attn = os.environ.get("NVTE_FUSED_ATTN")
            self.seen_nvte_unfused_attn = os.environ.get("NVTE_UNFUSED_ATTN")
            return kwargs["input_ids"].float().unsqueeze(-1)

    sample = {
        "tokens": [10, 11, 20, 21, 22],
        "response_length": 3,
        "prompt_length": 2,
    }
    descriptor = CandidateDescriptor(
        sample_index=0,
        response_index=1,
        candidate_index=0,
        candidate_token_id=999,
        next_token_id=22,
        base_value_index=1,
        sampled_value_index=2,
        is_sampled_token=False,
    )
    model = FakeModel()
    old_fused = os.environ.get("NVTE_FUSED_ATTN")
    old_unfused = os.environ.get("NVTE_UNFUSED_ATTN")
    os.environ["NVTE_FUSED_ATTN"] = "0"
    os.environ["NVTE_UNFUSED_ATTN"] = "0"

    try:
        values = score_candidates_with_tree_mask_no_env(model, [sample], [descriptor], args=None)

        assert values == [999.0]
        assert model.seen_attention_mask is not None
        assert model.seen_position_ids.tolist() == [[0, 1, 2, 3]]
        assert getattr(model.seen_mask_type_during_forward, "name", model.seen_mask_type_during_forward) == "arbitrary"
        assert model.seen_window_size_during_forward == (-1, -1)
        assert model.seen_nvte_fused_attn == "0"
        assert model.seen_nvte_unfused_attn == "0"
        assert model.attention.attn_mask_type == "causal"
        assert model.attention.window_size == (-1, 0)
        assert os.environ.get("NVTE_FUSED_ATTN") == "0"
        assert os.environ.get("NVTE_UNFUSED_ATTN") == "0"
    finally:
        if old_fused is None:
            os.environ.pop("NVTE_FUSED_ATTN", None)
        else:
            os.environ["NVTE_FUSED_ATTN"] = old_fused
        if old_unfused is None:
            os.environ.pop("NVTE_UNFUSED_ATTN", None)
        else:
            os.environ["NVTE_UNFUSED_ATTN"] = old_unfused


def test_score_candidates_with_tree_mask_unfused_sets_only_unfused_env():
    class FakeAttention:
        def __init__(self):
            self.attn_mask_type = "causal"
            self.window_size = (-1, 0)

    class FakeModel:
        def __init__(self):
            self.attention = FakeAttention()
            self.seen_attention_mask = None
            self.seen_position_ids = None
            self.seen_mask_type_during_forward = None
            self.seen_window_size_during_forward = None
            self.seen_nvte_fused_attn = "unset"
            self.seen_nvte_unfused_attn = "unset"

        def modules(self):
            return [self, self.attention]

        def __call__(self, **kwargs):
            self.seen_attention_mask = kwargs["attention_mask"]
            self.seen_position_ids = kwargs["position_ids"]
            self.seen_mask_type_during_forward = self.attention.attn_mask_type
            self.seen_window_size_during_forward = self.attention.window_size
            self.seen_nvte_fused_attn = os.environ.get("NVTE_FUSED_ATTN")
            self.seen_nvte_unfused_attn = os.environ.get("NVTE_UNFUSED_ATTN")
            return kwargs["input_ids"].float().unsqueeze(-1)

    sample = {
        "tokens": [10, 11, 20, 21, 22],
        "response_length": 3,
        "prompt_length": 2,
    }
    descriptor = CandidateDescriptor(
        sample_index=0,
        response_index=1,
        candidate_index=0,
        candidate_token_id=999,
        next_token_id=22,
        base_value_index=1,
        sampled_value_index=2,
        is_sampled_token=False,
    )
    model = FakeModel()
    old_fused = os.environ.get("NVTE_FUSED_ATTN")
    old_unfused = os.environ.get("NVTE_UNFUSED_ATTN")
    os.environ["NVTE_FUSED_ATTN"] = "0"
    os.environ["NVTE_UNFUSED_ATTN"] = "0"

    try:
        values = score_candidates_with_tree_mask_unfused(model, [sample], [descriptor], args=None)

        assert values == [999.0]
        assert model.seen_attention_mask is not None
        assert model.seen_position_ids.tolist() == [[0, 1, 2, 3]]
        assert getattr(model.seen_mask_type_during_forward, "name", model.seen_mask_type_during_forward) == "arbitrary"
        assert model.seen_window_size_during_forward == (-1, -1)
        assert model.seen_nvte_fused_attn is None
        assert model.seen_nvte_unfused_attn == "1"
        assert model.attention.attn_mask_type == "causal"
        assert model.attention.window_size == (-1, 0)
        assert os.environ.get("NVTE_FUSED_ATTN") == "0"
        assert os.environ.get("NVTE_UNFUSED_ATTN") == "0"
    finally:
        if old_fused is None:
            os.environ.pop("NVTE_FUSED_ATTN", None)
        else:
            os.environ["NVTE_FUSED_ATTN"] = old_fused
        if old_unfused is None:
            os.environ.pop("NVTE_UNFUSED_ATTN", None)
        else:
            os.environ["NVTE_UNFUSED_ATTN"] = old_unfused


def test_score_candidates_with_causal_mask_probe_shape_uses_explicit_causal_mask():
    class FakeAttention:
        def __init__(self):
            self.attn_mask_type = "arbitrary"
            self.window_size = (-1, 0)

    class FakeModel:
        def __init__(self):
            self.attention = FakeAttention()
            self.seen_attention_mask = None
            self.seen_position_ids = None
            self.seen_mask_type_during_forward = None
            self.seen_window_size_during_forward = None

        def modules(self):
            return [self, self.attention]

        def __call__(self, **kwargs):
            self.seen_attention_mask = kwargs["attention_mask"]
            self.seen_position_ids = kwargs["position_ids"]
            self.seen_mask_type_during_forward = self.attention.attn_mask_type
            self.seen_window_size_during_forward = self.attention.window_size
            return kwargs["input_ids"].float().unsqueeze(-1)

    sample = {
        "tokens": [10, 11, 20, 21, 22],
        "response_length": 3,
        "prompt_length": 2,
    }
    descriptor = CandidateDescriptor(
        sample_index=0,
        response_index=1,
        candidate_index=0,
        candidate_token_id=999,
        next_token_id=22,
        base_value_index=1,
        sampled_value_index=2,
        is_sampled_token=False,
    )
    model = FakeModel()

    values = score_candidates_with_causal_mask_probe_shape(model, [sample], [descriptor], args=None)

    assert values == [999.0]
    assert model.seen_attention_mask[0, 0, 3].tolist() == [False, False, False, False, True]
    assert model.seen_position_ids.tolist() == [[0, 1, 2, 3, 4]]
    assert getattr(model.seen_mask_type_during_forward, "name", model.seen_mask_type_during_forward) == "causal"
    assert model.seen_window_size_during_forward == (-1, 0)
    assert model.attention.attn_mask_type == "arbitrary"


def test_score_candidates_with_causal_temp_probe_shape_sets_context_without_mask_or_position_ids():
    class FakeAttention:
        def __init__(self):
            self.attn_mask_type = "arbitrary"
            self.window_size = (-1, -1)

    class FakeModel:
        def __init__(self):
            self.attention = FakeAttention()
            self.seen_attention_mask = "unset"
            self.seen_position_ids = "unset"
            self.seen_mask_type_during_forward = None
            self.seen_window_size_during_forward = None

        def modules(self):
            return [self, self.attention]

        def __call__(self, **kwargs):
            self.seen_attention_mask = kwargs["attention_mask"]
            self.seen_position_ids = kwargs["position_ids"]
            self.seen_mask_type_during_forward = self.attention.attn_mask_type
            self.seen_window_size_during_forward = self.attention.window_size
            return kwargs["input_ids"].float().unsqueeze(-1)

    sample = {
        "tokens": [10, 11, 20, 21, 22],
        "response_length": 3,
        "prompt_length": 2,
    }
    descriptor = CandidateDescriptor(
        sample_index=0,
        response_index=1,
        candidate_index=0,
        candidate_token_id=999,
        next_token_id=22,
        base_value_index=1,
        sampled_value_index=2,
        is_sampled_token=False,
    )
    model = FakeModel()

    values = score_candidates_with_causal_temp_probe_shape(model, [sample], [descriptor], args=None)

    assert values == [999.0]
    assert model.seen_attention_mask is None
    assert model.seen_position_ids is None
    assert getattr(model.seen_mask_type_during_forward, "name", model.seen_mask_type_during_forward) == "causal"
    assert model.seen_window_size_during_forward == (-1, 0)
    assert model.attention.attn_mask_type == "arbitrary"
    assert model.attention.window_size == (-1, -1)


def test_score_candidates_with_causal_type_probe_shape_keeps_window_size_none():
    class FakeAttention:
        def __init__(self):
            self.attn_mask_type = "arbitrary"
            self.window_size = None

    class FakeModel:
        def __init__(self):
            self.attention = FakeAttention()
            self.seen_attention_mask = "unset"
            self.seen_position_ids = "unset"
            self.seen_mask_type_during_forward = None
            self.seen_window_size_during_forward = "unset"

        def modules(self):
            return [self, self.attention]

        def __call__(self, **kwargs):
            self.seen_attention_mask = kwargs["attention_mask"]
            self.seen_position_ids = kwargs["position_ids"]
            self.seen_mask_type_during_forward = self.attention.attn_mask_type
            self.seen_window_size_during_forward = self.attention.window_size
            return kwargs["input_ids"].float().unsqueeze(-1)

    sample = {
        "tokens": [10, 11, 20, 21, 22],
        "response_length": 3,
        "prompt_length": 2,
    }
    descriptor = CandidateDescriptor(
        sample_index=0,
        response_index=1,
        candidate_index=0,
        candidate_token_id=999,
        next_token_id=22,
        base_value_index=1,
        sampled_value_index=2,
        is_sampled_token=False,
    )
    model = FakeModel()

    values = score_candidates_with_causal_type_probe_shape(model, [sample], [descriptor], args=None)

    assert values == [999.0]
    assert model.seen_attention_mask is None
    assert model.seen_position_ids is None
    assert getattr(model.seen_mask_type_during_forward, "name", model.seen_mask_type_during_forward) == "causal"
    assert model.seen_window_size_during_forward is None
    assert model.attention.attn_mask_type == "arbitrary"
    assert model.attention.window_size is None


def test_score_candidates_with_causal_env_probe_shape_sets_env_without_context_mutation():
    class FakeAttention:
        def __init__(self):
            self.attn_mask_type = "arbitrary"
            self.window_size = None

    class FakeModel:
        def __init__(self):
            self.attention = FakeAttention()
            self.seen_attention_mask = "unset"
            self.seen_position_ids = "unset"
            self.seen_mask_type_during_forward = None
            self.seen_window_size_during_forward = "unset"
            self.seen_nvte_fused_attn = None
            self.seen_nvte_unfused_attn = None

        def modules(self):
            return [self, self.attention]

        def __call__(self, **kwargs):
            self.seen_attention_mask = kwargs["attention_mask"]
            self.seen_position_ids = kwargs["position_ids"]
            self.seen_mask_type_during_forward = self.attention.attn_mask_type
            self.seen_window_size_during_forward = self.attention.window_size
            self.seen_nvte_fused_attn = os.environ.get("NVTE_FUSED_ATTN")
            self.seen_nvte_unfused_attn = os.environ.get("NVTE_UNFUSED_ATTN")
            return kwargs["input_ids"].float().unsqueeze(-1)

    sample = {
        "tokens": [10, 11, 20, 21, 22],
        "response_length": 3,
        "prompt_length": 2,
    }
    descriptor = CandidateDescriptor(
        sample_index=0,
        response_index=1,
        candidate_index=0,
        candidate_token_id=999,
        next_token_id=22,
        base_value_index=1,
        sampled_value_index=2,
        is_sampled_token=False,
    )
    model = FakeModel()
    old_fused = os.environ.get("NVTE_FUSED_ATTN")
    old_unfused = os.environ.get("NVTE_UNFUSED_ATTN")
    os.environ["NVTE_FUSED_ATTN"] = "0"
    os.environ["NVTE_UNFUSED_ATTN"] = "0"

    try:
        values = score_candidates_with_causal_env_probe_shape(model, [sample], [descriptor], args=None)

        assert values == [999.0]
        assert model.seen_attention_mask is None
        assert model.seen_position_ids is None
        assert model.seen_mask_type_during_forward == "arbitrary"
        assert model.seen_window_size_during_forward is None
        assert model.seen_nvte_fused_attn == "1"
        assert model.seen_nvte_unfused_attn == "1"
        assert model.attention.attn_mask_type == "arbitrary"
        assert model.attention.window_size is None
        assert os.environ.get("NVTE_FUSED_ATTN") == "0"
        assert os.environ.get("NVTE_UNFUSED_ATTN") == "0"
    finally:
        if old_fused is None:
            os.environ.pop("NVTE_FUSED_ATTN", None)
        else:
            os.environ["NVTE_FUSED_ATTN"] = old_fused
        if old_unfused is None:
            os.environ.pop("NVTE_UNFUSED_ATTN", None)
        else:
            os.environ["NVTE_UNFUSED_ATTN"] = old_unfused


def test_score_candidates_with_causal_unfused_probe_shape_sets_only_unfused_env():
    class FakeAttention:
        def __init__(self):
            self.attn_mask_type = "arbitrary"
            self.window_size = None

    class FakeModel:
        def __init__(self):
            self.attention = FakeAttention()
            self.seen_attention_mask = "unset"
            self.seen_position_ids = "unset"
            self.seen_mask_type_during_forward = None
            self.seen_window_size_during_forward = "unset"
            self.seen_nvte_fused_attn = "unset"
            self.seen_nvte_unfused_attn = "unset"

        def modules(self):
            return [self, self.attention]

        def __call__(self, **kwargs):
            self.seen_attention_mask = kwargs["attention_mask"]
            self.seen_position_ids = kwargs["position_ids"]
            self.seen_mask_type_during_forward = self.attention.attn_mask_type
            self.seen_window_size_during_forward = self.attention.window_size
            self.seen_nvte_fused_attn = os.environ.get("NVTE_FUSED_ATTN")
            self.seen_nvte_unfused_attn = os.environ.get("NVTE_UNFUSED_ATTN")
            return kwargs["input_ids"].float().unsqueeze(-1)

    sample = {
        "tokens": [10, 11, 20, 21, 22],
        "response_length": 3,
        "prompt_length": 2,
    }
    descriptor = CandidateDescriptor(
        sample_index=0,
        response_index=1,
        candidate_index=0,
        candidate_token_id=999,
        next_token_id=22,
        base_value_index=1,
        sampled_value_index=2,
        is_sampled_token=False,
    )
    model = FakeModel()
    old_fused = os.environ.get("NVTE_FUSED_ATTN")
    old_unfused = os.environ.get("NVTE_UNFUSED_ATTN")
    os.environ["NVTE_FUSED_ATTN"] = "0"
    os.environ["NVTE_UNFUSED_ATTN"] = "0"

    try:
        values = score_candidates_with_causal_unfused_probe_shape(model, [sample], [descriptor], args=None)

        assert values == [999.0]
        assert model.seen_attention_mask is None
        assert model.seen_position_ids is None
        assert model.seen_mask_type_during_forward == "arbitrary"
        assert model.seen_window_size_during_forward is None
        assert model.seen_nvte_fused_attn is None
        assert model.seen_nvte_unfused_attn == "1"
        assert model.attention.attn_mask_type == "arbitrary"
        assert model.attention.window_size is None
        assert os.environ.get("NVTE_FUSED_ATTN") == "0"
        assert os.environ.get("NVTE_UNFUSED_ATTN") == "0"
    finally:
        if old_fused is None:
            os.environ.pop("NVTE_FUSED_ATTN", None)
        else:
            os.environ["NVTE_FUSED_ATTN"] = old_fused
        if old_unfused is None:
            os.environ.pop("NVTE_UNFUSED_ATTN", None)
        else:
            os.environ["NVTE_UNFUSED_ATTN"] = old_unfused


def test_score_candidates_with_position_probe_shape_uses_position_ids_without_mask():
    class FakeModel:
        def __init__(self):
            self.seen_attention_mask = "unset"
            self.seen_position_ids = None

        def __call__(self, **kwargs):
            self.seen_attention_mask = kwargs["attention_mask"]
            self.seen_position_ids = kwargs["position_ids"]
            return kwargs["input_ids"].float().unsqueeze(-1)

    sample = {
        "tokens": [10, 11, 20, 21, 22],
        "response_length": 3,
        "prompt_length": 2,
    }
    descriptor = CandidateDescriptor(
        sample_index=0,
        response_index=1,
        candidate_index=0,
        candidate_token_id=999,
        next_token_id=22,
        base_value_index=1,
        sampled_value_index=2,
        is_sampled_token=False,
    )
    model = FakeModel()

    values = score_candidates_with_position_probe_shape(model, [sample], [descriptor], args=None)

    assert values == [999.0]
    assert model.seen_attention_mask is None
    assert model.seen_position_ids.tolist() == [[0, 1, 2, 3, 4]]


def test_rollout_batch_to_samples_derives_prompt_length_and_topm_fields():
    rollout_batch = {
        "tokens": [[1, 2, 10, 11]],
        "response_lengths": [2],
        "rollout_topm_ids": [[[101], [201]]],
        "rollout_topm_logprobs": [[[-0.1], [-0.2]]],
    }

    samples = rollout_batch_to_samples(rollout_batch)

    assert samples == [
        {
            "tokens": [1, 2, 10, 11],
            "response_length": 2,
            "prompt_length": 2,
            "rollout_topm_ids": [[101], [201]],
            "rollout_topm_logprobs": [[-0.1], [-0.2]],
        }
    ]
