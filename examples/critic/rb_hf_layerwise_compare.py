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


def compare_hf_hidden_states(owner_trace: dict[str, Any], hidden_states: tuple[torch.Tensor, ...]) -> list[dict[str, Any]]:
    rows = []
    read_index = int(owner_trace["read_index"])
    for layer in owner_trace["layers"]:
        read_vector = layer.get("read_vector")
        if read_vector is None:
            continue
        name = str(layer["name"])
        layer_index = int(name.rsplit(".", 1)[-1])
        hf_hidden = hidden_states[layer_index + 1][0, read_index, :]
        rows.append(
            {
                "layer": name,
                "layer_index": layer_index,
                "megatron_shape": layer["shape"],
                "hf_shape": list(hidden_states[layer_index + 1].shape),
                **tensor_error(read_vector, hf_hidden),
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
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
    seconds = time.perf_counter() - start

    layer_rows = compare_hf_hidden_states(owner_trace, outputs.hidden_states)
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
    }

    with (output_dir / "rb_hf_layerwise_compare_layers.jsonl").open("w", encoding="utf-8") as handle:
        for row in layer_rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    (output_dir / "rb_hf_layerwise_compare_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
