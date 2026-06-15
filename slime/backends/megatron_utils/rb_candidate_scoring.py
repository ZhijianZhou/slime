from __future__ import annotations

import math
import os
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from typing import Protocol, Sequence

import torch


@dataclass(frozen=True)
class CandidateDescriptor:
    sample_index: int
    response_index: int
    candidate_index: int
    candidate_token_id: int
    next_token_id: int
    base_value_index: int
    sampled_value_index: int
    is_sampled_token: bool


class CandidateValueScorer(Protocol):
    name: str

    def score(self, rollout_data, descriptors: Sequence[CandidateDescriptor]) -> list[float]:
        ...


class TreeMaskCandidateValueScorer(CandidateValueScorer):
    name = "tree_mask"

    def __init__(self, model, tokenizer, args):
        self.model = model
        self.tokenizer = tokenizer
        self.args = args

    def score(self, rollout_data, descriptors: Sequence[CandidateDescriptor]) -> list[float]:
        return score_candidates_with_tree_mask(self.model, rollout_data, descriptors, self.args)


class TreeMaskNoEnvCandidateValueScorer(CandidateValueScorer):
    name = "tree_mask_no_env"

    def __init__(self, model, tokenizer, args):
        self.model = model
        self.tokenizer = tokenizer
        self.args = args

    def score(self, rollout_data, descriptors: Sequence[CandidateDescriptor]) -> list[float]:
        return score_candidates_with_tree_mask_no_env(self.model, rollout_data, descriptors, self.args)


class TreeMaskUnfusedCandidateValueScorer(CandidateValueScorer):
    name = "tree_mask_unfused"

    def __init__(self, model, tokenizer, args):
        self.model = model
        self.tokenizer = tokenizer
        self.args = args

    def score(self, rollout_data, descriptors: Sequence[CandidateDescriptor]) -> list[float]:
        return score_candidates_with_tree_mask_unfused(self.model, rollout_data, descriptors, self.args)


class ArbitraryProbeShapeCandidateValueScorer(CandidateValueScorer):
    name = "arbitrary_probe"

    def __init__(self, model, tokenizer, args):
        self.model = model
        self.tokenizer = tokenizer
        self.args = args

    def score(self, rollout_data, descriptors: Sequence[CandidateDescriptor]) -> list[float]:
        return score_candidates_with_arbitrary_probe_shape(self.model, rollout_data, descriptors, self.args)


class CausalProbeShapeCandidateValueScorer(CandidateValueScorer):
    name = "causal_probe"

    def __init__(self, model, tokenizer, args):
        self.model = model
        self.tokenizer = tokenizer
        self.args = args

    def score(self, rollout_data, descriptors: Sequence[CandidateDescriptor]) -> list[float]:
        return score_candidates_with_causal_probe_shape(self.model, rollout_data, descriptors, self.args)


class CausalPrefixProbeShapeCandidateValueScorer(CandidateValueScorer):
    name = "causal_prefix_probe"

    def __init__(self, model, tokenizer, args):
        self.model = model
        self.tokenizer = tokenizer
        self.args = args

    def score(self, rollout_data, descriptors: Sequence[CandidateDescriptor]) -> list[float]:
        return score_candidates_with_causal_prefix_probe_shape(self.model, rollout_data, descriptors, self.args)


class CausalTempProbeShapeCandidateValueScorer(CandidateValueScorer):
    name = "causal_temp_probe"

    def __init__(self, model, tokenizer, args):
        self.model = model
        self.tokenizer = tokenizer
        self.args = args

    def score(self, rollout_data, descriptors: Sequence[CandidateDescriptor]) -> list[float]:
        return score_candidates_with_causal_temp_probe_shape(self.model, rollout_data, descriptors, self.args)


class CausalTypeProbeShapeCandidateValueScorer(CandidateValueScorer):
    name = "causal_type_probe"

    def __init__(self, model, tokenizer, args):
        self.model = model
        self.tokenizer = tokenizer
        self.args = args

    def score(self, rollout_data, descriptors: Sequence[CandidateDescriptor]) -> list[float]:
        return score_candidates_with_causal_type_probe_shape(self.model, rollout_data, descriptors, self.args)


class CausalEnvProbeShapeCandidateValueScorer(CandidateValueScorer):
    name = "causal_env_probe"

    def __init__(self, model, tokenizer, args):
        self.model = model
        self.tokenizer = tokenizer
        self.args = args

    def score(self, rollout_data, descriptors: Sequence[CandidateDescriptor]) -> list[float]:
        return score_candidates_with_causal_env_probe_shape(self.model, rollout_data, descriptors, self.args)


class CausalUnfusedProbeShapeCandidateValueScorer(CandidateValueScorer):
    name = "causal_unfused_probe"

    def __init__(self, model, tokenizer, args):
        self.model = model
        self.tokenizer = tokenizer
        self.args = args

    def score(self, rollout_data, descriptors: Sequence[CandidateDescriptor]) -> list[float]:
        return score_candidates_with_causal_unfused_probe_shape(self.model, rollout_data, descriptors, self.args)


class CausalMaskProbeShapeCandidateValueScorer(CandidateValueScorer):
    name = "causal_mask_probe"

    def __init__(self, model, tokenizer, args):
        self.model = model
        self.tokenizer = tokenizer
        self.args = args

    def score(self, rollout_data, descriptors: Sequence[CandidateDescriptor]) -> list[float]:
        return score_candidates_with_causal_mask_probe_shape(self.model, rollout_data, descriptors, self.args)


class PositionProbeShapeCandidateValueScorer(CandidateValueScorer):
    name = "position_probe"

    def __init__(self, model, tokenizer, args):
        self.model = model
        self.tokenizer = tokenizer
        self.args = args

    def score(self, rollout_data, descriptors: Sequence[CandidateDescriptor]) -> list[float]:
        return score_candidates_with_position_probe_shape(self.model, rollout_data, descriptors, self.args)


def _module_trace_layers(model_chunk):
    gpt_model = _unwrap_gpt_model(model_chunk)
    decoder = getattr(gpt_model, "decoder", None) if gpt_model is not None else None
    layers = getattr(decoder, "layers", None)
    if layers is not None:
        return [(f"decoder.layers.{index}", layer) for index, layer in enumerate(layers)]

    layers = getattr(model_chunk, "layers", None)
    if layers is not None:
        return [(f"layers.{index}", layer) for index, layer in enumerate(layers)]

    return []


def _get_nested_attr(module, path: str):
    value = module
    for part in path.split("."):
        value = getattr(value, part, None)
        if value is None:
            return None
    return value


def _module_trace_submodules(layer_entries, detail_layers: set[int]):
    submodule_names = [
        "input_layernorm",
        "self_attention",
        "self_attention.linear_qkv",
        "self_attention.q_layernorm",
        "self_attention.k_layernorm",
        "pre_mlp_layernorm",
        "mlp",
        "mlp.linear_fc1",
    ]
    entries = []
    for layer_name, layer in layer_entries:
        try:
            layer_index = int(layer_name.rsplit(".", 1)[-1])
        except ValueError:
            continue
        if layer_index not in detail_layers:
            continue
        for submodule_name in submodule_names:
            submodule = _get_nested_attr(layer, submodule_name)
            if submodule is not None:
                entries.append((f"{layer_name}.{submodule_name}", submodule))
    return entries


def _hook_output_tensor(output):
    if isinstance(output, tuple):
        output = output[0]
    if isinstance(output, list):
        output = output[0]
    return output if hasattr(output, "detach") else None


def _hook_input_tensor(inputs):
    if not inputs:
        return None
    return _hook_output_tensor(inputs[0])


def _read_hidden_vector(
    tensor: torch.Tensor,
    read_position: int,
    *,
    sequence_length: int | None = None,
    tp_rank: int = 0,
    tp_size: int = 1,
) -> tuple[torch.Tensor | None, dict]:
    tensor = tensor.detach()
    metadata = {
        "read_position": int(read_position),
        "tp_rank": int(tp_rank),
        "tp_size": int(tp_size),
        "owns_read_position": True,
    }
    if tensor.dim() == 3:
        if tensor.size(0) == 1:
            metadata.update({"layout": "batch_sequence_hidden", "sequence_axis": 1, "local_index": int(read_position)})
            if read_position >= tensor.size(1):
                metadata["owns_read_position"] = False
                return None, metadata
            return tensor[0, read_position, :], metadata

        local_index = read_position
        shard_start = 0
        shard_end = tensor.size(0)
        hidden_sharded = False
        if sequence_length is not None and tensor.size(0) >= sequence_length:
            shard_end = int(sequence_length)
            hidden_sharded = tp_size > 1
        elif sequence_length is not None and tp_size > 1 and tensor.size(0) * tp_size >= sequence_length:
            shard_start = tp_rank * tensor.size(0)
            shard_end = min(shard_start + tensor.size(0), sequence_length)
            local_index = read_position - shard_start
        metadata.update(
            {
                "layout": "sequence_batch_hidden",
                "sequence_axis": 0,
                "sequence_length": int(sequence_length) if sequence_length is not None else None,
                "shard_start": int(shard_start),
                "shard_end": int(shard_end),
                "local_index": int(local_index),
                "hidden_sharded": bool(hidden_sharded),
            }
        )
        if local_index < 0 or local_index >= tensor.size(0):
            metadata["owns_read_position"] = False
            return None, metadata
        return tensor[local_index, 0, :], metadata
    if tensor.dim() > 3:
        if tensor.size(0) == 1:
            metadata.update({"layout": "batch_sequence_hidden", "sequence_axis": 1, "local_index": int(read_position)})
            if read_position >= tensor.size(1):
                metadata["owns_read_position"] = False
                return None, metadata
            return tensor[0, read_position, ...].reshape(-1), metadata

        local_index = read_position
        shard_start = 0
        shard_end = tensor.size(0)
        hidden_sharded = False
        if sequence_length is not None and tensor.size(0) >= sequence_length:
            shard_end = int(sequence_length)
            hidden_sharded = tp_size > 1
        elif sequence_length is not None and tp_size > 1 and tensor.size(0) * tp_size >= sequence_length:
            shard_start = tp_rank * tensor.size(0)
            shard_end = min(shard_start + tensor.size(0), sequence_length)
            local_index = read_position - shard_start
        metadata.update(
            {
                "layout": "sequence_batch_hidden",
                "sequence_axis": 0,
                "sequence_length": int(sequence_length) if sequence_length is not None else None,
                "shard_start": int(shard_start),
                "shard_end": int(shard_end),
                "local_index": int(local_index),
                "hidden_sharded": bool(hidden_sharded),
            }
        )
        if local_index < 0 or local_index >= tensor.size(0):
            metadata["owns_read_position"] = False
            return None, metadata
        return tensor[local_index, 0, ...].reshape(-1), metadata
    if tensor.dim() == 2:
        metadata.update({"layout": "sequence_hidden", "sequence_axis": 0, "local_index": int(read_position)})
        if read_position >= tensor.size(0):
            metadata["owns_read_position"] = False
            return None, metadata
        return tensor[read_position, :], metadata
    if tensor.dim() == 1:
        metadata.update({"layout": "sequence", "sequence_axis": 0, "local_index": int(read_position)})
        if read_position >= tensor.size(0):
            metadata["owns_read_position"] = False
            return None, metadata
        return tensor[read_position].reshape(1), metadata
    metadata.update({"layout": "flattened", "sequence_axis": None, "local_index": None})
    return tensor.reshape(-1), metadata


def trace_candidates_with_causal_prefix_probe_shape(
    model,
    rollout_data,
    descriptors: Sequence[CandidateDescriptor],
    args,
) -> list[dict]:
    if not descriptors:
        return []

    model_chunk = _first_model_chunk(model)
    device = _model_device(model_chunk)
    pad_to_multiple = max(1, int(getattr(args, "tensor_model_parallel_size", 1) or 1))
    tp_rank = int(getattr(args, "trace_tensor_model_parallel_rank", 0) or 0)
    tp_size = int(getattr(args, "tensor_model_parallel_size", 1) or 1)
    detail_layers = getattr(args, "rb_trace_detail_layers", None) if args is not None else None
    if detail_layers is None:
        detail_layer_indices = {0}
    elif isinstance(detail_layers, str):
        detail_layer_indices = {int(item) for item in detail_layers.split(",") if item.strip()}
    else:
        detail_layer_indices = {int(item) for item in detail_layers}
    traces = []
    for descriptor in descriptors:
        local_descriptor = replace(descriptor, sample_index=0)
        packed_tokens, _, _, read_indices = build_prefix_candidate_last_inputs(
            [rollout_data[descriptor.sample_index]],
            [local_descriptor],
            pad_to_multiple=pad_to_multiple,
        )
        read_index = int(read_indices[0])
        read_position = read_index % packed_tokens.size(1)
        sequence_length = int(packed_tokens.size(1))
        tokens = packed_tokens.to(device)
        loss_mask = _read_position_loss_mask(packed_tokens, read_indices).to(device)
        captured_layers = []
        captured_submodules = []
        handles = []

        def read_tensor(tensor):
            if tensor is None:
                return None, None, None
            vector, read_metadata = _read_hidden_vector(
                tensor,
                read_position,
                sequence_length=sequence_length,
                tp_rank=tp_rank,
                tp_size=tp_size,
            )
            return (
                list(tensor.shape),
                read_metadata,
                vector.float().detach().cpu().tolist() if vector is not None else None,
            )

        def make_hook(name, capture, *, include_input=False):
            def hook(_module, inputs, output):
                output_tensor = _hook_output_tensor(output)
                if output_tensor is None:
                    return
                output_shape, output_metadata, output_vector = read_tensor(output_tensor)
                row = {
                    "name": name,
                    "module_class": f"{_module.__class__.__module__}.{_module.__class__.__qualname__}",
                    "shape": output_shape,
                    "read_metadata": output_metadata,
                    "read_vector": output_vector,
                }
                if include_input:
                    input_shape, input_metadata, input_vector = read_tensor(_hook_input_tensor(inputs))
                    row.update(
                        {
                            "input_shape": input_shape,
                            "input_read_metadata": input_metadata,
                            "input_read_vector": input_vector,
                            "output_shape": output_shape,
                            "output_read_metadata": output_metadata,
                            "output_read_vector": output_vector,
                        }
                    )
                capture.append(row)

            return hook

        layer_entries = _module_trace_layers(model_chunk)
        for name, module in layer_entries:
            register_forward_hook = getattr(module, "register_forward_hook", None)
            if register_forward_hook is not None:
                handles.append(register_forward_hook(make_hook(name, captured_layers)))
        for name, module in _module_trace_submodules(layer_entries, detail_layer_indices):
            register_forward_hook = getattr(module, "register_forward_hook", None)
            if register_forward_hook is not None:
                handles.append(register_forward_hook(make_hook(name, captured_submodules, include_input=True)))

        try:
            with torch.no_grad():
                output = model_chunk(
                    input_ids=tokens,
                    position_ids=None,
                    attention_mask=None,
                    labels=None,
                    packed_seq_params=None,
                    loss_mask=loss_mask,
                )
        finally:
            for handle in handles:
                handle.remove()

        if isinstance(output, tuple):
            output = output[0]
        final_values = output.squeeze(-1).reshape(-1)
        trace = {
            "descriptor": descriptor.__dict__.copy(),
            "tokens": [int(token) for token in packed_tokens[0].tolist()],
            "read_index": read_index,
            "final_value": float(final_values[read_index].detach().cpu()),
            "layers": captured_layers,
            "submodules": captured_submodules,
        }
        traces.append(trace)

    return traces


def _entropy_from_logprobs(logprobs: Sequence[float]) -> float:
    probs = [math.exp(float(logprob)) for logprob in logprobs]
    mass = sum(probs)
    if mass <= 0.0:
        return 0.0
    return -sum(prob * math.log(max(prob, 1e-30)) for prob in probs)


def select_entropy_positions(topm_logprobs: Sequence[Sequence[float]], count: int) -> list[int]:
    scored = [
        (index, _entropy_from_logprobs(logprobs))
        for index, logprobs in enumerate(topm_logprobs)
        if len(logprobs) > 0
    ]
    scored.sort(key=lambda item: (-item[1], item[0]))
    return [index for index, _ in scored[:count]]


def build_candidate_descriptors(
    samples: Sequence[dict],
    positions_per_sample: int,
    topm: int,
) -> list[CandidateDescriptor]:
    descriptors: list[CandidateDescriptor] = []
    for sample_index, sample in enumerate(samples):
        response_length = int(sample["response_length"])
        prompt_length = int(sample.get("prompt_length", len(sample["tokens"]) - response_length))
        topm_logprobs = sample["rollout_topm_logprobs"]
        selected_positions = [
            position
            for position in select_entropy_positions(topm_logprobs, positions_per_sample + 1)
            if position < response_length - 1
        ][:positions_per_sample]

        sampled_tokens = sample["tokens"][prompt_length : prompt_length + response_length]
        for response_index in selected_positions:
            next_token_id = int(sampled_tokens[response_index + 1])
            sampled_token_id = int(sampled_tokens[response_index])
            topm_ids = sample["rollout_topm_ids"][response_index][:topm]
            for candidate_index, candidate_token_id in enumerate(topm_ids):
                descriptors.append(
                    CandidateDescriptor(
                        sample_index=sample_index,
                        response_index=response_index,
                        candidate_index=candidate_index,
                        candidate_token_id=int(candidate_token_id),
                        next_token_id=next_token_id,
                        base_value_index=response_index,
                        sampled_value_index=response_index + 1,
                        is_sampled_token=int(candidate_token_id) == sampled_token_id,
                    )
                )
    return descriptors


def summarize_value_errors(
    oracle_values: Sequence[float],
    optimized_values: Sequence[float],
    atol: float = 4e-3,
) -> dict[str, float | int | bool]:
    if len(oracle_values) != len(optimized_values):
        raise ValueError(f"value count mismatch: oracle={len(oracle_values)} optimized={len(optimized_values)}")
    if len(oracle_values) == 0:
        raise ValueError("cannot summarize an empty value set")

    errors = sorted(abs(float(left) - float(right)) for left, right in zip(oracle_values, optimized_values))
    p99_index = min(len(errors) - 1, int(math.ceil(len(errors) * 0.99)) - 1)
    return {
        "num_values": len(errors),
        "max_abs_error": max(errors),
        "mean_abs_error": sum(errors) / len(errors),
        "p99_abs_error": errors[p99_index],
        "passes_bf16_gate": max(errors) <= atol + 1e-12,
    }


def _population_std(values: Sequence[float]) -> float:
    if len(values) == 0:
        return 0.0
    mean = sum(float(value) for value in values) / len(values)
    variance = sum((float(value) - mean) ** 2 for value in values) / len(values)
    return math.sqrt(variance)


def summarize_std_guard(
    oracle_groups: Sequence[Sequence[float]],
    optimized_groups: Sequence[Sequence[float]],
    zero_atol: float = 1e-12,
) -> dict[str, float | int | bool]:
    if len(oracle_groups) != len(optimized_groups):
        raise ValueError(f"group count mismatch: oracle={len(oracle_groups)} optimized={len(optimized_groups)}")

    oracle_stds = [_population_std(group) for group in oracle_groups]
    optimized_stds = [_population_std(group) for group in optimized_groups]
    oracle_nonzero_indices = [index for index, std in enumerate(oracle_stds) if std > zero_atol]
    optimized_zero_count = sum(1 for index in oracle_nonzero_indices if optimized_stds[index] <= zero_atol)
    return {
        "std_guard_passed": optimized_zero_count == 0,
        "std_guard_groups": len(oracle_groups),
        "oracle_nonzero_std_groups": len(oracle_nonzero_indices),
        "optimized_zero_std_groups": optimized_zero_count,
        "max_oracle_std": max(oracle_stds, default=0.0),
        "max_optimized_std": max(optimized_stds, default=0.0),
    }


def _sample_prompt_length(sample: dict) -> int:
    response_length = int(sample["response_length"])
    return int(sample.get("prompt_length", len(sample["tokens"]) - response_length))


def _as_python_list(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    return list(value)


def rollout_batch_to_samples(rollout_batch: dict) -> list[dict]:
    samples = []
    for index, tokens in enumerate(rollout_batch["tokens"]):
        sample_tokens = [int(token) for token in _as_python_list(tokens)]
        response_length = int(rollout_batch["response_lengths"][index])
        prompt_length = len(sample_tokens) - response_length
        samples.append(
            {
                "tokens": sample_tokens,
                "response_length": response_length,
                "prompt_length": prompt_length,
                "rollout_topm_ids": _as_python_list(rollout_batch["rollout_topm_ids"][index]),
                "rollout_topm_logprobs": _as_python_list(rollout_batch["rollout_topm_logprobs"][index]),
            }
        )
    return samples


def build_tree_mask_inputs(
    samples: Sequence[dict],
    descriptors: Sequence[CandidateDescriptor],
    pad_token_id: int = 0,
    pad_to_multiple: int = 1,
    truncate_to_candidate_prefix: bool = False,
    include_candidate_next_token: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    descriptors_by_sample: dict[int, list[CandidateDescriptor]] = {}
    for descriptor in descriptors:
        descriptors_by_sample.setdefault(descriptor.sample_index, []).append(descriptor)

    augmented_tokens: list[list[int]] = []
    augmented_position_ids: list[list[int]] = []
    read_positions_by_sample: list[list[int]] = []
    real_lengths: list[int] = []

    for sample_index, sample in enumerate(samples):
        sample_tokens = [int(token) for token in sample["tokens"]]
        sample_descriptors = descriptors_by_sample.get(sample_index, [])
        prompt_length = _sample_prompt_length(sample)

        if truncate_to_candidate_prefix and sample_descriptors:
            max_response_index = max(descriptor.response_index for descriptor in sample_descriptors)
            real_length = prompt_length + max_response_index
            sample_tokens = sample_tokens[:real_length]
        else:
            real_length = len(sample_tokens)
        real_lengths.append(real_length)
        candidate_tokens = []
        for descriptor in sample_descriptors:
            candidate_tokens.append(descriptor.candidate_token_id)
            if include_candidate_next_token:
                candidate_tokens.append(descriptor.next_token_id)
        augmented_tokens.append(sample_tokens + candidate_tokens)
        candidate_position_ids = []
        read_positions = []
        cursor = real_length
        for descriptor in sample_descriptors:
            candidate_position_ids.append(prompt_length + descriptor.response_index)
            read_positions.append(cursor)
            cursor += 1
            if include_candidate_next_token:
                candidate_position_ids.append(prompt_length + descriptor.response_index + 1)
                cursor += 1
        augmented_position_ids.append(list(range(real_length)) + candidate_position_ids)
        read_positions_by_sample.append(read_positions)

    max_length = max((len(tokens) for tokens in augmented_tokens), default=0)
    if pad_to_multiple > 1 and max_length % pad_to_multiple != 0:
        max_length += pad_to_multiple - (max_length % pad_to_multiple)
    batch_size = len(augmented_tokens)
    tokens_tensor = torch.full((batch_size, max_length), int(pad_token_id), dtype=torch.long)
    position_ids = torch.zeros((batch_size, max_length), dtype=torch.long)
    attention_mask = torch.ones((batch_size, 1, max_length, max_length), dtype=torch.bool)

    flat_read_indices: list[int] = []
    for batch_index, sample_tokens in enumerate(augmented_tokens):
        seq_len = len(sample_tokens)
        tokens_tensor[batch_index, :seq_len] = torch.tensor(sample_tokens, dtype=torch.long)
        position_ids[batch_index, :seq_len] = torch.tensor(augmented_position_ids[batch_index], dtype=torch.long)

        real_length = real_lengths[batch_index]
        for query_index in range(real_length):
            attention_mask[batch_index, 0, query_index, : query_index + 1] = False

        sample_descriptors = descriptors_by_sample.get(batch_index, [])
        for descriptor, query_index in zip(sample_descriptors, read_positions_by_sample[batch_index], strict=True):
            prefix_length = _sample_prompt_length(samples[batch_index]) + descriptor.response_index
            attention_mask[batch_index, 0, query_index, :prefix_length] = False
            attention_mask[batch_index, 0, query_index, query_index] = False
            if include_candidate_next_token:
                next_query_index = query_index + 1
                attention_mask[batch_index, 0, next_query_index, :prefix_length] = False
                attention_mask[batch_index, 0, next_query_index, query_index] = False
                attention_mask[batch_index, 0, next_query_index, next_query_index] = False
            flat_read_indices.append(batch_index * max_length + query_index)

    return tokens_tensor, position_ids, attention_mask, flat_read_indices


def build_arbitrary_probe_shape_inputs(
    samples: Sequence[dict],
    descriptors: Sequence[CandidateDescriptor],
    pad_token_id: int = 0,
    pad_to_multiple: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    probe_tokens: list[list[int]] = []
    read_positions: list[int] = []
    for descriptor in descriptors:
        sample = samples[descriptor.sample_index]
        sample_tokens = [int(token) for token in sample["tokens"]]
        prompt_length = _sample_prompt_length(sample)
        prefix_length = prompt_length + descriptor.response_index
        tokens = sample_tokens[:prefix_length] + [descriptor.candidate_token_id, descriptor.next_token_id]
        probe_tokens.append(tokens)
        read_positions.append(len(tokens) - 2)

    max_length = max((len(tokens) for tokens in probe_tokens), default=0)
    if pad_to_multiple > 1 and max_length % pad_to_multiple != 0:
        max_length += pad_to_multiple - (max_length % pad_to_multiple)
    batch_size = len(probe_tokens)
    tokens_tensor = torch.full((batch_size, max_length), int(pad_token_id), dtype=torch.long)
    position_ids = torch.zeros((batch_size, max_length), dtype=torch.long)
    attention_mask = torch.ones((batch_size, 1, max_length, max_length), dtype=torch.bool)

    flat_read_indices: list[int] = []
    for batch_index, tokens in enumerate(probe_tokens):
        seq_len = len(tokens)
        tokens_tensor[batch_index, :seq_len] = torch.tensor(tokens, dtype=torch.long)
        position_ids[batch_index, :seq_len] = torch.arange(seq_len, dtype=torch.long)
        for query_index in range(seq_len):
            attention_mask[batch_index, 0, query_index, : query_index + 1] = False
        flat_read_indices.append(batch_index * max_length + read_positions[batch_index])

    return tokens_tensor, position_ids, attention_mask, flat_read_indices


def build_prefix_candidate_last_inputs(
    samples: Sequence[dict],
    descriptors: Sequence[CandidateDescriptor],
    pad_token_id: int = 0,
    pad_to_multiple: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    probe_tokens: list[list[int]] = []
    read_positions: list[int] = []
    for descriptor in descriptors:
        sample = samples[descriptor.sample_index]
        sample_tokens = [int(token) for token in sample["tokens"]]
        prompt_length = _sample_prompt_length(sample)
        prefix_length = prompt_length + descriptor.response_index
        tokens = sample_tokens[:prefix_length] + [descriptor.candidate_token_id]
        probe_tokens.append(tokens)
        read_positions.append(len(tokens) - 1)

    max_length = max((len(tokens) for tokens in probe_tokens), default=0)
    if pad_to_multiple > 1 and max_length % pad_to_multiple != 0:
        max_length += pad_to_multiple - (max_length % pad_to_multiple)
    batch_size = len(probe_tokens)
    tokens_tensor = torch.full((batch_size, max_length), int(pad_token_id), dtype=torch.long)
    position_ids = torch.zeros((batch_size, max_length), dtype=torch.long)
    attention_mask = torch.ones((batch_size, 1, max_length, max_length), dtype=torch.bool)

    flat_read_indices: list[int] = []
    for batch_index, tokens in enumerate(probe_tokens):
        seq_len = len(tokens)
        tokens_tensor[batch_index, :seq_len] = torch.tensor(tokens, dtype=torch.long)
        position_ids[batch_index, :seq_len] = torch.arange(seq_len, dtype=torch.long)
        for query_index in range(seq_len):
            attention_mask[batch_index, 0, query_index, : query_index + 1] = False
        flat_read_indices.append(batch_index * max_length + read_positions[batch_index])

    return tokens_tensor, position_ids, attention_mask, flat_read_indices


def _first_model_chunk(model):
    if isinstance(model, (list, tuple)):
        if not model:
            raise ValueError("model sequence is empty")
        return model[0]
    return model


def _model_device(model) -> torch.device:
    parameters = getattr(model, "parameters", None)
    if parameters is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        return next(parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _unwrap_gpt_model(model):
    module = model
    seen = set()
    while id(module) not in seen:
        seen.add(id(module))
        if all(hasattr(module, name) for name in ["_preprocess", "_postprocess", "decoder", "rotary_pos_emb"]):
            return module
        next_module = getattr(module, "module", None)
        if next_module is None:
            break
        module = next_module
    return None


def _logical_rotary_pos_emb(gpt_model, position_ids: torch.Tensor):
    batch_size = position_ids.size(0)
    seq_len = position_ids.size(1)

    max_logical_position = int(position_ids.max().item()) + 1
    base_rotary = gpt_model.rotary_pos_emb(max_logical_position)
    gathered = base_rotary.index_select(0, position_ids.transpose(0, 1).contiguous().view(-1))
    return gathered.view(seq_len, batch_size, *base_rotary.shape[2:]).contiguous()


def _critic_forward_values_with_logical_rope(gpt_model, tokens, position_ids, attention_mask, loss_mask):
    if getattr(gpt_model, "position_embedding_type", None) != "rope":
        return None
    if getattr(gpt_model.config, "multi_latent_attention", False):
        return None

    preproc_output = gpt_model._preprocess(
        input_ids=tokens,
        position_ids=position_ids,
        decoder_input=None,
        inference_context=None,
        packed_seq_params=None,
        padding_mask=None,
    )
    decoder_input, _, _, _, sequence_len_offset, padding_mask = preproc_output[:6]
    rotary_pos_emb = _logical_rotary_pos_emb(gpt_model, position_ids)

    can_use_rope_fusion = (
        rotary_pos_emb.dim() >= 4
        and rotary_pos_emb.size(1) == 1
        and rotary_pos_emb.size(2) == 1
    )
    old_apply_rope_fusion = gpt_model.config.apply_rope_fusion
    if not can_use_rope_fusion:
        gpt_model.config.apply_rope_fusion = False
    try:
        hidden_states = gpt_model.decoder(
            hidden_states=decoder_input,
            attention_mask=attention_mask,
            inference_context=None,
            rotary_pos_emb=rotary_pos_emb,
            rotary_pos_cos=None,
            rotary_pos_sin=None,
            rotary_pos_cos_sin=None,
            packed_seq_params=None,
            sequence_len_offset=sequence_len_offset,
            padding_mask=padding_mask,
        )
    finally:
        gpt_model.config.apply_rope_fusion = old_apply_rope_fusion

    return gpt_model._postprocess(
        hidden_states=hidden_states,
        input_ids=tokens,
        position_ids=position_ids,
        labels=None,
        rotary_pos_emb=rotary_pos_emb,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        mtp_in_postprocess=gpt_model.mtp_process,
        loss_mask=loss_mask,
        decoder_input=decoder_input,
        attention_mask=attention_mask,
        inference_params=None,
        packed_seq_params=None,
        sequence_len_offset=sequence_len_offset,
        runtime_gather_output=None,
        extra_block_kwargs=None,
        inference_context=None,
        mtp_kwargs=None,
    )


def _position_ids_are_contiguous(position_ids: torch.Tensor) -> bool:
    expected = torch.arange(position_ids.size(1), device=position_ids.device).unsqueeze(0)
    return torch.equal(position_ids, expected.expand_as(position_ids))


@contextmanager
def _temporary_te_attention_env(fused="1", unfused="1"):
    changed_env = {
        name: os.environ.get(name)
        for name in ["NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN"]
    }
    new_values = {
        "NVTE_FUSED_ATTN": fused,
        "NVTE_UNFUSED_ATTN": unfused,
    }
    for name, value in new_values.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    try:
        yield
    finally:
        for name, old_value in changed_env.items():
            if old_value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old_value


@contextmanager
def _temporary_attention_mask_type(model, attn_mask_type, window_size=(-1, -1), te_env_mode="both"):
    changed_modules = []
    changed_window_sizes = []
    modules = getattr(model, "modules", None)
    if modules is None:
        yield
        return

    for module in modules():
        if hasattr(module, "attn_mask_type"):
            changed_modules.append((module, module.attn_mask_type))
            module.attn_mask_type = attn_mask_type
        if hasattr(module, "window_size"):
            changed_window_sizes.append((module, module.window_size))
            module.window_size = window_size
    if te_env_mode == "both":
        env_context = _temporary_te_attention_env()
    elif te_env_mode == "unfused":
        env_context = _temporary_te_attention_env(fused=None, unfused="1")
    elif te_env_mode is None:
        env_context = nullcontext()
    else:
        raise ValueError(f"unknown TE attention env mode: {te_env_mode}")
    try:
        with env_context:
            yield
    finally:
        for module, old_attn_mask_type in changed_modules:
            module.attn_mask_type = old_attn_mask_type
        for module, old_window_size in changed_window_sizes:
            module.window_size = old_window_size


def _read_position_loss_mask(tokens: torch.Tensor, read_indices: Sequence[int]) -> torch.Tensor:
    loss_mask = torch.zeros_like(tokens)
    flat_loss_mask = loss_mask.view(-1)
    for read_index in read_indices:
        flat_loss_mask[int(read_index)] = 1
    return loss_mask


def critic_forward_values(model, packed_tokens, position_ids, attention_mask, args, loss_mask=None, te_env_mode="both"):
    from megatron.core.transformer.enums import AttnMaskType

    model_chunk = _first_model_chunk(model)
    device = _model_device(model_chunk)
    tokens = packed_tokens.to(device)
    position_ids = position_ids.to(device)
    attention_mask = attention_mask.to(device)
    if loss_mask is None:
        loss_mask = torch.ones_like(tokens)
    loss_mask = loss_mask.to(device)

    with torch.no_grad(), _temporary_attention_mask_type(model_chunk, AttnMaskType.arbitrary, te_env_mode=te_env_mode):
        gpt_model = _unwrap_gpt_model(model_chunk)
        output = (
            _critic_forward_values_with_logical_rope(gpt_model, tokens, position_ids, attention_mask, loss_mask)
            if gpt_model is not None and not _position_ids_are_contiguous(position_ids)
            else None
        )
        if output is None:
            output = model_chunk(
                input_ids=tokens,
                position_ids=position_ids,
                attention_mask=attention_mask,
                labels=None,
                packed_seq_params=None,
                loss_mask=loss_mask,
            )

    if isinstance(output, tuple):
        output = output[0]
    return output.squeeze(-1).reshape(-1)


def critic_forward_values_causal(model, packed_tokens, args, loss_mask=None):
    model_chunk = _first_model_chunk(model)
    device = _model_device(model_chunk)
    tokens = packed_tokens.to(device)
    if loss_mask is None:
        loss_mask = torch.ones_like(tokens)
    loss_mask = loss_mask.to(device)

    with torch.no_grad():
        output = model_chunk(
            input_ids=tokens,
            position_ids=None,
            attention_mask=None,
            labels=None,
            packed_seq_params=None,
            loss_mask=loss_mask,
        )

    if isinstance(output, tuple):
        output = output[0]
    return output.squeeze(-1).reshape(-1)


def critic_forward_values_causal_temp(model, packed_tokens, args, loss_mask=None):
    from megatron.core.transformer.enums import AttnMaskType

    model_chunk = _first_model_chunk(model)
    device = _model_device(model_chunk)
    tokens = packed_tokens.to(device)
    if loss_mask is None:
        loss_mask = torch.ones_like(tokens)
    loss_mask = loss_mask.to(device)

    with torch.no_grad(), _temporary_attention_mask_type(model_chunk, AttnMaskType.causal, window_size=(-1, 0)):
        output = model_chunk(
            input_ids=tokens,
            position_ids=None,
            attention_mask=None,
            labels=None,
            packed_seq_params=None,
            loss_mask=loss_mask,
        )

    if isinstance(output, tuple):
        output = output[0]
    return output.squeeze(-1).reshape(-1)


def critic_forward_values_causal_type(model, packed_tokens, args, loss_mask=None):
    from megatron.core.transformer.enums import AttnMaskType

    model_chunk = _first_model_chunk(model)
    device = _model_device(model_chunk)
    tokens = packed_tokens.to(device)
    if loss_mask is None:
        loss_mask = torch.ones_like(tokens)
    loss_mask = loss_mask.to(device)

    with torch.no_grad(), _temporary_attention_mask_type(model_chunk, AttnMaskType.causal, window_size=None):
        output = model_chunk(
            input_ids=tokens,
            position_ids=None,
            attention_mask=None,
            labels=None,
            packed_seq_params=None,
            loss_mask=loss_mask,
        )

    if isinstance(output, tuple):
        output = output[0]
    return output.squeeze(-1).reshape(-1)


def critic_forward_values_causal_env(model, packed_tokens, args, loss_mask=None):
    model_chunk = _first_model_chunk(model)
    device = _model_device(model_chunk)
    tokens = packed_tokens.to(device)
    if loss_mask is None:
        loss_mask = torch.ones_like(tokens)
    loss_mask = loss_mask.to(device)

    with torch.no_grad(), _temporary_te_attention_env():
        output = model_chunk(
            input_ids=tokens,
            position_ids=None,
            attention_mask=None,
            labels=None,
            packed_seq_params=None,
            loss_mask=loss_mask,
        )

    if isinstance(output, tuple):
        output = output[0]
    return output.squeeze(-1).reshape(-1)


def critic_forward_values_causal_unfused(model, packed_tokens, args, loss_mask=None):
    model_chunk = _first_model_chunk(model)
    device = _model_device(model_chunk)
    tokens = packed_tokens.to(device)
    if loss_mask is None:
        loss_mask = torch.ones_like(tokens)
    loss_mask = loss_mask.to(device)

    with torch.no_grad(), _temporary_te_attention_env(fused=None, unfused="1"):
        output = model_chunk(
            input_ids=tokens,
            position_ids=None,
            attention_mask=None,
            labels=None,
            packed_seq_params=None,
            loss_mask=loss_mask,
        )

    if isinstance(output, tuple):
        output = output[0]
    return output.squeeze(-1).reshape(-1)


def critic_forward_values_position(model, packed_tokens, position_ids, args, loss_mask=None):
    model_chunk = _first_model_chunk(model)
    device = _model_device(model_chunk)
    tokens = packed_tokens.to(device)
    position_ids = position_ids.to(device)
    if loss_mask is None:
        loss_mask = torch.ones_like(tokens)
    loss_mask = loss_mask.to(device)

    with torch.no_grad():
        output = model_chunk(
            input_ids=tokens,
            position_ids=position_ids,
            attention_mask=None,
            labels=None,
            packed_seq_params=None,
            loss_mask=loss_mask,
        )

    if isinstance(output, tuple):
        output = output[0]
    return output.squeeze(-1).reshape(-1)


def critic_forward_values_causal_mask(model, packed_tokens, position_ids, attention_mask, args, loss_mask=None):
    from megatron.core.transformer.enums import AttnMaskType

    model_chunk = _first_model_chunk(model)
    device = _model_device(model_chunk)
    tokens = packed_tokens.to(device)
    position_ids = position_ids.to(device)
    attention_mask = attention_mask.to(device)
    if loss_mask is None:
        loss_mask = torch.ones_like(tokens)
    loss_mask = loss_mask.to(device)

    with torch.no_grad(), _temporary_attention_mask_type(model_chunk, AttnMaskType.causal, window_size=(-1, 0)):
        output = model_chunk(
            input_ids=tokens,
            position_ids=position_ids,
            attention_mask=attention_mask,
            labels=None,
            packed_seq_params=None,
            loss_mask=loss_mask,
        )

    if isinstance(output, tuple):
        output = output[0]
    return output.squeeze(-1).reshape(-1)


def _score_candidates_with_tree_mask(
    model,
    rollout_data,
    descriptors: Sequence[CandidateDescriptor],
    args,
    *,
    te_env_mode: str | None,
) -> list[float]:
    if not descriptors:
        return []

    pad_to_multiple = max(1, int(getattr(args, "tensor_model_parallel_size", 1) or 1))
    values_by_descriptor_index: list[float | None] = [None] * len(descriptors)
    for sample_index, sample in enumerate(rollout_data):
        local_descriptors = []
        original_indices = []
        for descriptor_index, descriptor in enumerate(descriptors):
            if descriptor.sample_index != sample_index:
                continue
            local_descriptors.append(replace(descriptor, sample_index=0))
            original_indices.append(descriptor_index)
        if not local_descriptors:
            continue

        packed_tokens, position_ids, attention_mask, read_indices = build_tree_mask_inputs(
            [sample],
            local_descriptors,
            pad_to_multiple=pad_to_multiple,
            truncate_to_candidate_prefix=True,
        )
        loss_mask = _read_position_loss_mask(packed_tokens, read_indices)
        values = critic_forward_values(
            model,
            packed_tokens,
            position_ids,
            attention_mask,
            args,
            loss_mask=loss_mask,
            te_env_mode=te_env_mode,
        )
        for descriptor_index, read_index in zip(original_indices, read_indices, strict=True):
            values_by_descriptor_index[descriptor_index] = float(values[read_index].detach().cpu())

    missing = [index for index, value in enumerate(values_by_descriptor_index) if value is None]
    if missing:
        raise RuntimeError(f"missing tree-mask values for descriptor indices {missing[:10]}")
    return [float(value) for value in values_by_descriptor_index]


def score_candidates_with_tree_mask(model, rollout_data, descriptors: Sequence[CandidateDescriptor], args) -> list[float]:
    return _score_candidates_with_tree_mask(model, rollout_data, descriptors, args, te_env_mode="both")


def score_candidates_with_tree_mask_no_env(model, rollout_data, descriptors: Sequence[CandidateDescriptor], args) -> list[float]:
    return _score_candidates_with_tree_mask(model, rollout_data, descriptors, args, te_env_mode=None)


def score_candidates_with_tree_mask_unfused(model, rollout_data, descriptors: Sequence[CandidateDescriptor], args) -> list[float]:
    return _score_candidates_with_tree_mask(model, rollout_data, descriptors, args, te_env_mode="unfused")


def score_candidates_with_arbitrary_probe_shape(
    model,
    rollout_data,
    descriptors: Sequence[CandidateDescriptor],
    args,
) -> list[float]:
    if not descriptors:
        return []

    pad_to_multiple = max(1, int(getattr(args, "tensor_model_parallel_size", 1) or 1))
    values = []
    for descriptor in descriptors:
        local_descriptor = replace(descriptor, sample_index=0)
        packed_tokens, position_ids, attention_mask, read_indices = build_arbitrary_probe_shape_inputs(
            [rollout_data[descriptor.sample_index]],
            [local_descriptor],
            pad_to_multiple=pad_to_multiple,
        )
        loss_mask = _read_position_loss_mask(packed_tokens, read_indices)
        candidate_values = critic_forward_values(
            model,
            packed_tokens,
            position_ids,
            attention_mask,
            args,
            loss_mask=loss_mask,
        )
        values.append(float(candidate_values[read_indices[0]].detach().cpu()))
    return values


def score_candidates_with_causal_probe_shape(
    model,
    rollout_data,
    descriptors: Sequence[CandidateDescriptor],
    args,
) -> list[float]:
    if not descriptors:
        return []

    pad_to_multiple = max(1, int(getattr(args, "tensor_model_parallel_size", 1) or 1))
    values = []
    for descriptor in descriptors:
        local_descriptor = replace(descriptor, sample_index=0)
        packed_tokens, _, _, read_indices = build_arbitrary_probe_shape_inputs(
            [rollout_data[descriptor.sample_index]],
            [local_descriptor],
            pad_to_multiple=pad_to_multiple,
        )
        loss_mask = _read_position_loss_mask(packed_tokens, read_indices)
        candidate_values = critic_forward_values_causal(model, packed_tokens, args, loss_mask=loss_mask)
        values.append(float(candidate_values[read_indices[0]].detach().cpu()))
    return values


def score_candidates_with_causal_prefix_probe_shape(
    model,
    rollout_data,
    descriptors: Sequence[CandidateDescriptor],
    args,
) -> list[float]:
    if not descriptors:
        return []

    pad_to_multiple = max(1, int(getattr(args, "tensor_model_parallel_size", 1) or 1))
    values = []
    for descriptor in descriptors:
        local_descriptor = replace(descriptor, sample_index=0)
        packed_tokens, _, _, read_indices = build_prefix_candidate_last_inputs(
            [rollout_data[descriptor.sample_index]],
            [local_descriptor],
            pad_to_multiple=pad_to_multiple,
        )
        loss_mask = _read_position_loss_mask(packed_tokens, read_indices)
        candidate_values = critic_forward_values_causal(model, packed_tokens, args, loss_mask=loss_mask)
        values.append(float(candidate_values[read_indices[0]].detach().cpu()))
    return values


def score_candidates_with_causal_temp_probe_shape(
    model,
    rollout_data,
    descriptors: Sequence[CandidateDescriptor],
    args,
) -> list[float]:
    if not descriptors:
        return []

    pad_to_multiple = max(1, int(getattr(args, "tensor_model_parallel_size", 1) or 1))
    values = []
    for descriptor in descriptors:
        local_descriptor = replace(descriptor, sample_index=0)
        packed_tokens, _, _, read_indices = build_arbitrary_probe_shape_inputs(
            [rollout_data[descriptor.sample_index]],
            [local_descriptor],
            pad_to_multiple=pad_to_multiple,
        )
        loss_mask = _read_position_loss_mask(packed_tokens, read_indices)
        candidate_values = critic_forward_values_causal_temp(model, packed_tokens, args, loss_mask=loss_mask)
        values.append(float(candidate_values[read_indices[0]].detach().cpu()))
    return values


def score_candidates_with_causal_type_probe_shape(
    model,
    rollout_data,
    descriptors: Sequence[CandidateDescriptor],
    args,
) -> list[float]:
    if not descriptors:
        return []

    pad_to_multiple = max(1, int(getattr(args, "tensor_model_parallel_size", 1) or 1))
    values = []
    for descriptor in descriptors:
        local_descriptor = replace(descriptor, sample_index=0)
        packed_tokens, _, _, read_indices = build_arbitrary_probe_shape_inputs(
            [rollout_data[descriptor.sample_index]],
            [local_descriptor],
            pad_to_multiple=pad_to_multiple,
        )
        loss_mask = _read_position_loss_mask(packed_tokens, read_indices)
        candidate_values = critic_forward_values_causal_type(model, packed_tokens, args, loss_mask=loss_mask)
        values.append(float(candidate_values[read_indices[0]].detach().cpu()))
    return values


def score_candidates_with_causal_env_probe_shape(
    model,
    rollout_data,
    descriptors: Sequence[CandidateDescriptor],
    args,
) -> list[float]:
    if not descriptors:
        return []

    pad_to_multiple = max(1, int(getattr(args, "tensor_model_parallel_size", 1) or 1))
    values = []
    for descriptor in descriptors:
        local_descriptor = replace(descriptor, sample_index=0)
        packed_tokens, _, _, read_indices = build_arbitrary_probe_shape_inputs(
            [rollout_data[descriptor.sample_index]],
            [local_descriptor],
            pad_to_multiple=pad_to_multiple,
        )
        loss_mask = _read_position_loss_mask(packed_tokens, read_indices)
        candidate_values = critic_forward_values_causal_env(model, packed_tokens, args, loss_mask=loss_mask)
        values.append(float(candidate_values[read_indices[0]].detach().cpu()))
    return values


def score_candidates_with_causal_unfused_probe_shape(
    model,
    rollout_data,
    descriptors: Sequence[CandidateDescriptor],
    args,
) -> list[float]:
    if not descriptors:
        return []

    pad_to_multiple = max(1, int(getattr(args, "tensor_model_parallel_size", 1) or 1))
    values = []
    for descriptor in descriptors:
        local_descriptor = replace(descriptor, sample_index=0)
        packed_tokens, _, _, read_indices = build_arbitrary_probe_shape_inputs(
            [rollout_data[descriptor.sample_index]],
            [local_descriptor],
            pad_to_multiple=pad_to_multiple,
        )
        loss_mask = _read_position_loss_mask(packed_tokens, read_indices)
        candidate_values = critic_forward_values_causal_unfused(model, packed_tokens, args, loss_mask=loss_mask)
        values.append(float(candidate_values[read_indices[0]].detach().cpu()))
    return values


def score_candidates_with_position_probe_shape(
    model,
    rollout_data,
    descriptors: Sequence[CandidateDescriptor],
    args,
) -> list[float]:
    if not descriptors:
        return []

    pad_to_multiple = max(1, int(getattr(args, "tensor_model_parallel_size", 1) or 1))
    values = []
    for descriptor in descriptors:
        local_descriptor = replace(descriptor, sample_index=0)
        packed_tokens, position_ids, _, read_indices = build_arbitrary_probe_shape_inputs(
            [rollout_data[descriptor.sample_index]],
            [local_descriptor],
            pad_to_multiple=pad_to_multiple,
        )
        loss_mask = _read_position_loss_mask(packed_tokens, read_indices)
        candidate_values = critic_forward_values_position(
            model,
            packed_tokens,
            position_ids,
            args,
            loss_mask=loss_mask,
        )
        values.append(float(candidate_values[read_indices[0]].detach().cpu()))
    return values


def score_candidates_with_causal_mask_probe_shape(
    model,
    rollout_data,
    descriptors: Sequence[CandidateDescriptor],
    args,
) -> list[float]:
    if not descriptors:
        return []

    pad_to_multiple = max(1, int(getattr(args, "tensor_model_parallel_size", 1) or 1))
    values = []
    for descriptor in descriptors:
        local_descriptor = replace(descriptor, sample_index=0)
        packed_tokens, position_ids, attention_mask, read_indices = build_arbitrary_probe_shape_inputs(
            [rollout_data[descriptor.sample_index]],
            [local_descriptor],
            pad_to_multiple=pad_to_multiple,
        )
        loss_mask = _read_position_loss_mask(packed_tokens, read_indices)
        candidate_values = critic_forward_values_causal_mask(
            model,
            packed_tokens,
            position_ids,
            attention_mask,
            args,
            loss_mask=loss_mask,
        )
        values.append(float(candidate_values[read_indices[0]].detach().cpu()))
    return values
