from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from statistics import mean
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def descriptor_key(trace: dict[str, Any]) -> tuple[int, int, int]:
    descriptor = trace["descriptor"]
    return (
        int(descriptor["global_sample_index"]),
        int(descriptor["response_index"]),
        int(descriptor["candidate_index"]),
    )


def select_megatron_owner_trace(traces: list[dict[str, Any]]) -> dict[str, Any]:
    owner_traces = [
        trace
        for trace in traces
        if any(layer.get("read_metadata", {}).get("owns_read_position") for layer in trace.get("layers", []))
    ]
    if len(owner_traces) != 1:
        keys = [descriptor_key(trace) for trace in owner_traces]
        raise ValueError(f"expected exactly one owner trace, got {len(owner_traces)} keys={keys}")
    return owner_traces[0]


def tensor_error(reference: list[float], candidate: torch.Tensor) -> dict[str, float]:
    reference_tensor = torch.tensor(reference, dtype=torch.float32)
    candidate_tensor = candidate.detach().float().cpu()
    abs_error = (reference_tensor - candidate_tensor).abs()
    return {
        "max_abs_error": float(abs_error.max().item()),
        "mean_abs_error": float(abs_error.mean().item()),
    }


def manual_rmsnorm_vector(
    vector: list[float],
    weight: torch.Tensor,
    eps: float,
    *,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    hidden = torch.tensor(vector, dtype=torch.float32, device=weight.device)
    variance = hidden.pow(2).mean(-1, keepdim=True)
    hidden = hidden * torch.rsqrt(variance + float(eps))
    return weight * hidden.to(output_dtype)


def manual_rmsnorm_heads_flat(
    vector: torch.Tensor,
    weight: torch.Tensor,
    *,
    head_dim: int,
    eps: float,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    heads = vector.detach().float().reshape(-1, int(head_dim))
    variance = heads.pow(2).mean(-1, keepdim=True)
    normalized = heads * torch.rsqrt(variance + float(eps))
    return (weight.to(normalized.device) * normalized.to(output_dtype)).reshape(-1)


def _hook_output_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, tuple):
        output = output[0]
    if isinstance(output, list):
        output = output[0]
    if not hasattr(output, "detach"):
        raise TypeError(f"hook output is not a tensor: {type(output)!r}")
    return output


def _hook_input_tensor(inputs: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.Tensor:
    if inputs:
        return _hook_output_tensor(inputs[0])
    for key in ["hidden_states", "input", "inputs_embeds"]:
        if key in kwargs:
            return _hook_output_tensor(kwargs[key])
    raise ValueError(f"hook received no tensor inputs; kwargs={sorted(kwargs)}")


MEGATRON_TO_HF_SUBMODULE = {
    "input_layernorm": "input_layernorm",
    "self_attention": "self_attn",
    "pre_mlp_layernorm": "post_attention_layernorm",
    "mlp": "mlp",
}

HF_DETAIL_PROJECTIONS = {
    "self_attn": ["q_proj", "k_proj", "v_proj", "q_norm", "k_norm"],
    "mlp": ["gate_proj", "up_proj"],
}


def capture_hf_layer_outputs(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    detail_layers: set[int] | None = None,
) -> tuple[Any, dict[int, torch.Tensor], dict[str, dict[str, torch.Tensor]]]:
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        raise ValueError("HF model does not expose model.layers")

    layer_outputs: dict[int, torch.Tensor] = {}
    submodule_outputs: dict[str, dict[str, torch.Tensor]] = {}
    handles = []

    def make_hook(layer_index: int):
        def hook(_module, _inputs, output):
            layer_outputs[layer_index] = _hook_output_tensor(output).detach()

        return hook

    def make_named_hook(name: str):
        def hook(_module, inputs, kwargs, output):
            row = {
                "input": _hook_input_tensor(inputs, kwargs).detach(),
                "output": _hook_output_tensor(output).detach(),
            }
            weight = getattr(_module, "weight", None)
            eps = getattr(_module, "variance_epsilon", getattr(_module, "eps", None))
            if weight is not None and eps is not None:
                row["weight"] = weight.detach()
                row["eps"] = float(eps)
            submodule_outputs[name] = row

        return hook

    if detail_layers is None:
        detail_layers = {0}

    for layer_index, layer in enumerate(layers):
        handles.append(layer.register_forward_hook(make_hook(layer_index)))
        if layer_index in detail_layers:
            for hf_submodule_name in MEGATRON_TO_HF_SUBMODULE.values():
                submodule = getattr(layer, hf_submodule_name, None)
                if submodule is not None:
                    name = f"model.layers.{layer_index}.{hf_submodule_name}"
                    handles.append(submodule.register_forward_hook(make_named_hook(name), with_kwargs=True))
            for parent_name, child_names in HF_DETAIL_PROJECTIONS.items():
                parent = getattr(layer, parent_name, None)
                if parent is None:
                    continue
                for child_name in child_names:
                    child = getattr(parent, child_name, None)
                    if child is not None:
                        name = f"model.layers.{layer_index}.{parent_name}.{child_name}"
                        handles.append(child.register_forward_hook(make_named_hook(name), with_kwargs=True))

    try:
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    finally:
        for handle in handles:
            handle.remove()

    return outputs, layer_outputs, submodule_outputs


def megatron_to_hf_submodule_name(megatron_name: str) -> str:
    parts = megatron_name.split(".")
    if len(parts) < 4:
        raise ValueError(f"unexpected Megatron submodule name: {megatron_name}")
    layer_index = int(parts[-2])
    megatron_submodule = parts[-1]
    hf_submodule = MEGATRON_TO_HF_SUBMODULE[megatron_submodule]
    return f"model.layers.{layer_index}.{hf_submodule}"


def _megatron_layer_index(megatron_name: str) -> int:
    parts = megatron_name.split(".")
    try:
        return int(parts[parts.index("layers") + 1])
    except (ValueError, IndexError) as exc:
        raise ValueError(f"unexpected Megatron module name: {megatron_name}") from exc


def compare_hf_layer_outputs(owner_trace: dict[str, Any], layer_outputs: dict[int, torch.Tensor]) -> list[dict[str, Any]]:
    rows = []
    read_index = int(owner_trace["read_index"])
    for layer in owner_trace["layers"]:
        read_vector = layer.get("read_vector")
        if read_vector is None:
            continue
        name = str(layer["name"])
        layer_index = int(name.rsplit(".", 1)[-1])
        hf_output = layer_outputs[layer_index]
        hf_hidden = hf_output[0, read_index, :]
        rows.append(
            {
                "layer": name,
                "layer_index": layer_index,
                "megatron_shape": layer["shape"],
                "hf_shape": list(hf_output.shape),
                **tensor_error(read_vector, hf_hidden),
            }
        )
    return rows


def _read_hf_vector(tensor: torch.Tensor, read_index: int) -> torch.Tensor:
    return tensor[0, read_index, :]


def compare_hf_submodule_outputs(
    owner_trace: dict[str, Any],
    submodule_outputs: dict[str, dict[str, torch.Tensor]],
) -> list[dict[str, Any]]:
    rows = []
    read_index = int(owner_trace["read_index"])
    for submodule in owner_trace.get("submodules", []):
        read_vector = submodule.get("read_vector")
        if read_vector is None:
            continue
        if str(submodule["name"]).split(".")[-1] not in MEGATRON_TO_HF_SUBMODULE:
            continue
        hf_name = megatron_to_hf_submodule_name(str(submodule["name"]))
        hf_tensors = submodule_outputs[hf_name]
        hf_input = hf_tensors["input"]
        hf_output = hf_tensors["output"]
        input_error = (
            tensor_error(submodule["input_read_vector"], _read_hf_vector(hf_input, read_index))
            if submodule.get("input_read_vector") is not None
            else {"max_abs_error": None, "mean_abs_error": None}
        )
        output_error = tensor_error(
            submodule.get("output_read_vector", read_vector),
            _read_hf_vector(hf_output, read_index),
        )
        manual_error = {"max_abs_error": None, "mean_abs_error": None}
        placeholder_error = {"max_abs_error": None, "mean_abs_error": None}
        if (
            submodule.get("input_read_vector") is not None
            and "weight" in hf_tensors
            and "eps" in hf_tensors
        ):
            manual_output = manual_rmsnorm_vector(
                submodule["input_read_vector"],
                hf_tensors["weight"],
                float(hf_tensors["eps"]),
                output_dtype=hf_output.dtype,
            )
            manual_error = tensor_error(
                manual_output.detach().float().cpu().tolist(),
                _read_hf_vector(hf_output, read_index),
            )
            placeholder_error = tensor_error(
                submodule.get("output_read_vector", read_vector),
                manual_output,
            )
        rows.append(
            {
                "megatron_name": submodule["name"],
                "hf_name": hf_name,
                "megatron_shape": submodule["shape"],
                "hf_shape": list(hf_output.shape),
                "megatron_input_shape": submodule.get("input_shape"),
                "hf_input_shape": list(hf_input.shape),
                "input_max_abs_error": input_error["max_abs_error"],
                "input_mean_abs_error": input_error["mean_abs_error"],
                "output_max_abs_error": output_error["max_abs_error"],
                "output_mean_abs_error": output_error["mean_abs_error"],
                "manual_rmsnorm_max_abs_error": manual_error["max_abs_error"],
                "manual_rmsnorm_mean_abs_error": manual_error["mean_abs_error"],
                "placeholder_vs_manual_max_abs_error": placeholder_error["max_abs_error"],
                "placeholder_vs_manual_mean_abs_error": placeholder_error["mean_abs_error"],
                "max_abs_error": output_error["max_abs_error"],
                "mean_abs_error": output_error["mean_abs_error"],
            }
        )
    return rows


def pack_hf_qkv_to_megatron_local(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    *,
    read_index: int,
    num_attention_heads: int,
    num_query_groups: int,
    head_dim: int,
    tp_rank: int,
    tp_size: int,
) -> torch.Tensor:
    q_per_group = int(num_attention_heads) // int(num_query_groups)
    groups_per_tp = int(num_query_groups) // int(tp_size)
    group_start = int(tp_rank) * groups_per_tp
    group_end = group_start + groups_per_tp

    q_heads = _read_hf_vector(q_proj, read_index).reshape(int(num_attention_heads), int(head_dim))
    k_heads = _read_hf_vector(k_proj, read_index).reshape(int(num_query_groups), int(head_dim))
    v_heads = _read_hf_vector(v_proj, read_index).reshape(int(num_query_groups), int(head_dim))

    packed_groups = []
    for group_index in range(group_start, group_end):
        q_start = group_index * q_per_group
        q_end = q_start + q_per_group
        packed_groups.extend(
            [
                q_heads[q_start:q_end].reshape(-1),
                k_heads[group_index].reshape(-1),
                v_heads[group_index].reshape(-1),
            ]
        )
    return torch.cat(packed_groups, dim=0)


def unpack_megatron_qkv_local(
    packed_qkv: torch.Tensor,
    *,
    num_attention_heads: int,
    num_query_groups: int,
    head_dim: int,
    tp_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_per_group = int(num_attention_heads) // int(num_query_groups)
    groups_per_tp = int(num_query_groups) // int(tp_size)
    group_width = (q_per_group + 2) * int(head_dim)
    groups = packed_qkv.detach().float().reshape(groups_per_tp, group_width)
    q_values = groups[:, : q_per_group * int(head_dim)].reshape(-1)
    k_start = q_per_group * int(head_dim)
    k_values = groups[:, k_start : k_start + int(head_dim)].reshape(-1)
    return q_values, k_values


def pack_hf_fc1_to_megatron_local(
    gate_proj: torch.Tensor,
    up_proj: torch.Tensor,
    *,
    read_index: int,
    tp_rank: int,
    tp_size: int,
    layout: str,
) -> torch.Tensor:
    gate = _read_hf_vector(gate_proj, read_index)
    up = _read_hf_vector(up_proj, read_index)
    if layout == "gate_up_sharded":
        gate_shard = gate.chunk(int(tp_size), dim=0)[int(tp_rank)]
        up_shard = up.chunk(int(tp_size), dim=0)[int(tp_rank)]
        return torch.cat([gate_shard, up_shard], dim=0)
    if layout == "contiguous_global":
        return torch.cat([gate, up], dim=0).chunk(int(tp_size), dim=0)[int(tp_rank)]
    raise ValueError(f"unknown fc1 layout: {layout}")


def pack_hf_head_norm_to_megatron_local(
    norm_output: torch.Tensor,
    *,
    read_index: int,
    tp_rank: int,
    tp_size: int,
) -> torch.Tensor:
    heads = norm_output[0, int(read_index), ...]
    return heads.chunk(int(tp_size), dim=0)[int(tp_rank)].reshape(-1)


def compare_hf_fused_submodule_outputs(
    traces: list[dict[str, Any]],
    submodule_outputs: dict[str, dict[str, torch.Tensor]],
    *,
    num_attention_heads: int,
    num_query_groups: int,
    head_dim: int,
) -> list[dict[str, Any]]:
    rows = []
    for trace in traces:
        read_index = int(trace["read_index"])
        trace_rank = trace.get("rank", {})
        for submodule in trace.get("submodules", []):
            metadata = submodule.get("output_read_metadata", {})
            if not metadata.get("owns_read_position") or submodule.get("output_read_vector") is None:
                continue
            name = str(submodule["name"])
            layer_index = _megatron_layer_index(name)
            tp_rank = int(metadata.get("tp_rank", trace_rank.get("tp_rank", 0)))
            tp_size = int(metadata.get("tp_size", 1))

            if name.endswith(".self_attention.linear_qkv"):
                hf_qkv = {
                    proj: submodule_outputs[f"model.layers.{layer_index}.self_attn.{proj}"]["output"]
                    for proj in ["q_proj", "k_proj", "v_proj"]
                }
                packed = pack_hf_qkv_to_megatron_local(
                    hf_qkv["q_proj"],
                    hf_qkv["k_proj"],
                    hf_qkv["v_proj"],
                    read_index=read_index,
                    num_attention_heads=num_attention_heads,
                    num_query_groups=num_query_groups,
                    head_dim=head_dim,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                )
                rows.append(
                    {
                        "megatron_name": name,
                        "layout": "grouped_qkv",
                        "tp_rank": tp_rank,
                        "tp_size": tp_size,
                        "megatron_shape": submodule.get("output_shape"),
                        "hf_packed_shape": list(packed.shape),
                        **tensor_error(submodule["output_read_vector"], packed),
                    }
                )
            elif name.endswith(".mlp.linear_fc1"):
                gate = submodule_outputs[f"model.layers.{layer_index}.mlp.gate_proj"]["output"]
                up = submodule_outputs[f"model.layers.{layer_index}.mlp.up_proj"]["output"]
                for layout in ["gate_up_sharded", "contiguous_global"]:
                    packed = pack_hf_fc1_to_megatron_local(
                        gate,
                        up,
                        read_index=read_index,
                        tp_rank=tp_rank,
                        tp_size=tp_size,
                        layout=layout,
                    )
                    rows.append(
                        {
                            "megatron_name": name,
                            "layout": layout,
                            "tp_rank": tp_rank,
                            "tp_size": tp_size,
                            "megatron_shape": submodule.get("output_shape"),
                            "hf_packed_shape": list(packed.shape),
                            **tensor_error(submodule["output_read_vector"], packed),
                        }
                    )
            elif name.endswith(".self_attention.q_layernorm") or name.endswith(".self_attention.k_layernorm"):
                norm_name = "q_norm" if name.endswith(".q_layernorm") else "k_norm"
                norm_output = submodule_outputs[f"model.layers.{layer_index}.self_attn.{norm_name}"]["output"]
                packed = pack_hf_head_norm_to_megatron_local(
                    norm_output,
                    read_index=read_index,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                )
                rows.append(
                    {
                        "megatron_name": name,
                        "layout": "tp_head_shard",
                        "tp_rank": tp_rank,
                        "tp_size": tp_size,
                        "megatron_shape": submodule.get("output_shape"),
                        "hf_packed_shape": list(packed.shape),
                        **tensor_error(submodule["output_read_vector"], packed),
                    }
                )
    return rows


def _find_trace_submodule(trace: dict[str, Any], suffix: str) -> dict[str, Any] | None:
    for submodule in trace.get("submodules", []):
        if str(submodule.get("name", "")).endswith(suffix):
            return submodule
    return None


def compare_manual_qk_norm_outputs(
    traces: list[dict[str, Any]],
    submodule_outputs: dict[str, dict[str, torch.Tensor]],
    *,
    num_attention_heads: int,
    num_query_groups: int,
    head_dim: int,
    output_dtypes: tuple[torch.dtype, ...] = (torch.float32,),
) -> list[dict[str, Any]]:
    rows = []
    for trace in traces:
        qkv_submodule = _find_trace_submodule(trace, ".self_attention.linear_qkv")
        if qkv_submodule is None or qkv_submodule.get("output_read_vector") is None:
            continue
        qkv_metadata = qkv_submodule.get("output_read_metadata", {})
        if not qkv_metadata.get("owns_read_position"):
            continue

        layer_index = _megatron_layer_index(str(qkv_submodule["name"]))
        tp_rank = int(qkv_metadata.get("tp_rank", trace.get("rank", {}).get("tp_rank", 0)))
        tp_size = int(qkv_metadata.get("tp_size", 1))
        q_input, k_input = unpack_megatron_qkv_local(
            torch.tensor(qkv_submodule["output_read_vector"], dtype=torch.float32),
            num_attention_heads=num_attention_heads,
            num_query_groups=num_query_groups,
            head_dim=head_dim,
            tp_size=tp_size,
        )
        for norm_name, suffix, norm_input in [
            ("q_norm", ".self_attention.q_layernorm", q_input),
            ("k_norm", ".self_attention.k_layernorm", k_input),
        ]:
            norm_submodule = _find_trace_submodule(trace, suffix)
            if norm_submodule is None or norm_submodule.get("output_read_vector") is None:
                continue
            norm_metadata = norm_submodule.get("output_read_metadata", {})
            if not norm_metadata.get("owns_read_position"):
                continue
            hf_norm = submodule_outputs[f"model.layers.{layer_index}.self_attn.{norm_name}"]
            for output_dtype in output_dtypes:
                manual = manual_rmsnorm_heads_flat(
                    norm_input,
                    hf_norm["weight"],
                    head_dim=head_dim,
                    eps=float(hf_norm["eps"]),
                    output_dtype=output_dtype,
                )
                dtype_name = "bf16" if output_dtype is torch.bfloat16 else "fp32"
                rows.append(
                    {
                        "megatron_name": norm_submodule["name"],
                        "norm": norm_name,
                        "input_source": "megatron_linear_qkv",
                        "layout": f"manual_{dtype_name}_rmsnorm",
                        "tp_rank": tp_rank,
                        "tp_size": tp_size,
                        "input_shape": list(norm_input.shape),
                        "manual_shape": list(manual.shape),
                        "megatron_shape": norm_submodule.get("output_shape"),
                        **tensor_error(norm_submodule["output_read_vector"], manual),
                    }
                )
    return rows


def summarize_layer_errors(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"num_layers": 0, "max_layer_abs_error": None, "mean_layer_abs_error": None, "first_layer": None}
    return {
        "num_layers": len(rows),
        "max_layer_abs_error": max(float(row["max_abs_error"]) for row in rows),
        "mean_layer_abs_error": mean(float(row["mean_abs_error"]) for row in rows),
        "first_layer": rows[0],
        "worst_layer": max(rows, key=lambda row: float(row["max_abs_error"])),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare HF Qwen3 scorer layer states with Megatron RB trace output.")
    parser.add_argument("--hf-model-path", required=True)
    parser.add_argument("--megatron-trace-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--torch-dtype", choices=["bfloat16", "float32"], default="bfloat16")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    traces = load_jsonl(args.megatron_trace_jsonl)
    owner_trace = select_megatron_owner_trace(traces)
    dtype = torch.bfloat16 if args.torch_dtype == "bfloat16" else torch.float32

    start = time.perf_counter()
    model = AutoModelForSequenceClassification.from_pretrained(
        args.hf_model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
    ).to(args.device)
    model.eval()
    input_ids = torch.tensor([owner_trace["tokens"]], dtype=torch.long, device=args.device)
    attention_mask = torch.ones_like(input_ids)
    outputs, layer_outputs, submodule_outputs = capture_hf_layer_outputs(
        model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        detail_layers={0},
    )
    seconds = time.perf_counter() - start

    layer_rows = compare_hf_layer_outputs(owner_trace, layer_outputs)
    submodule_rows = compare_hf_submodule_outputs(owner_trace, submodule_outputs)
    config = model.config
    num_attention_heads = int(config.num_attention_heads)
    num_query_groups = int(getattr(config, "num_key_value_heads", num_attention_heads))
    head_dim = int(getattr(config, "head_dim", config.hidden_size // num_attention_heads))
    fused_rows = compare_hf_fused_submodule_outputs(
        traces,
        submodule_outputs,
        num_attention_heads=num_attention_heads,
        num_query_groups=num_query_groups,
        head_dim=head_dim,
    )
    manual_qk_norm_rows = compare_manual_qk_norm_outputs(
        traces,
        submodule_outputs,
        num_attention_heads=num_attention_heads,
        num_query_groups=num_query_groups,
        head_dim=head_dim,
        output_dtypes=(torch.float32, torch.bfloat16),
    )
    hf_value = float(outputs.logits.reshape(-1)[0].detach().float().cpu())
    megatron_value = float(owner_trace["final_value"])
    summary = {
        **summarize_layer_errors(layer_rows),
        "hf_model_path": args.hf_model_path,
        "megatron_trace_jsonl": args.megatron_trace_jsonl,
        "torch_dtype": args.torch_dtype,
        "device": args.device,
        "seconds": seconds,
        "descriptor": owner_trace["descriptor"],
        "rank": owner_trace.get("rank"),
        "read_index": int(owner_trace["read_index"]),
        "num_tokens": len(owner_trace["tokens"]),
        "megatron_final_value": megatron_value,
        "hf_final_value": hf_value,
        "final_abs_error": abs(megatron_value - hf_value),
        "submodule_summary": summarize_layer_errors(submodule_rows),
        "fused_summary": summarize_layer_errors(fused_rows),
        "manual_qk_norm_summary": summarize_layer_errors(manual_qk_norm_rows),
    }

    with (output_dir / "rb_hf_layerwise_compare_layers.jsonl").open("w", encoding="utf-8") as handle:
        for row in layer_rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    with (output_dir / "rb_hf_layerwise_compare_submodules.jsonl").open("w", encoding="utf-8") as handle:
        for row in submodule_rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    with (output_dir / "rb_hf_layerwise_compare_fused.jsonl").open("w", encoding="utf-8") as handle:
        for row in fused_rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    with (output_dir / "rb_hf_layerwise_compare_manual_qk_norm.jsonl").open("w", encoding="utf-8") as handle:
        for row in manual_qk_norm_rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    (output_dir / "rb_hf_layerwise_compare_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
