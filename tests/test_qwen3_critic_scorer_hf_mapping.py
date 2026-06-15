import json
from pathlib import Path
from types import SimpleNamespace

import torch

from slime.backends.megatron_utils.megatron_to_hf import convert_to_hf
from tools.convert_torch_dist_to_hf import patch_config_for_model_name


def _args():
    return SimpleNamespace(
        vocab_size=None,
        q_lora_rank=None,
    )


def _assert_single_tensor_mapping(result, expected_name, expected_tensor):
    assert len(result) == 1
    name, tensor = result[0]
    assert name == expected_name
    assert torch.equal(tensor, expected_tensor)


def test_qwen3_critic_scorer_maps_single_linear_value_head_to_score_head():
    weight = torch.arange(4, dtype=torch.bfloat16).reshape(1, 4)
    bias = torch.tensor([0.25], dtype=torch.bfloat16)

    _assert_single_tensor_mapping(
        convert_to_hf(_args(), "qwen3_critic_scorer", "module.module.output_layer.weight", weight),
        "score.weight",
        weight,
    )
    _assert_single_tensor_mapping(
        convert_to_hf(_args(), "qwen3_critic_scorer", "module.module.output_layer.bias", bias),
        "score.bias",
        bias,
    )


def test_qwen3_critic_scorer_keeps_qwen3_backbone_mapping():
    tensor = torch.ones(8, 4)

    _assert_single_tensor_mapping(
        convert_to_hf(_args(), "qwen3_critic_scorer", "module.module.embedding.word_embeddings.weight", tensor),
        "model.embed_tokens.weight",
        tensor,
    )
    _assert_single_tensor_mapping(
        convert_to_hf(_args(), "qwen3_critic_scorer", "module.module.decoder.final_layernorm.weight", tensor[0]),
        "model.norm.weight",
        tensor[0],
    )


def test_qwen3_critic_scorer_config_patch_selects_single_linear_scorer(tmp_path: Path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "architectures": ["Qwen3ForCausalLM"],
                "model_type": "qwen3",
                "hidden_size": 2560,
                "num_labels": 2,
                "tie_word_embeddings": True,
            }
        ),
        encoding="utf-8",
    )

    patch_config_for_model_name(tmp_path, "qwen3_critic_scorer")

    patched = json.loads(config_path.read_text(encoding="utf-8"))
    assert patched["architectures"] == ["Qwen3ForSequenceClassification"]
    assert patched["num_labels"] == 1
    assert patched["id2label"] == {"0": "VALUE"}
    assert patched["label2id"] == {"VALUE": 0}
