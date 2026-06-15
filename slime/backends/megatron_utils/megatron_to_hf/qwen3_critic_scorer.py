from .qwen2 import convert_qwen2_to_hf


def convert_qwen3_critic_scorer_to_hf(args, name, param):
    if name == "module.module.output_layer.weight":
        return [("score.weight", param)]
    if name == "module.module.output_layer.bias":
        return [("score.bias", param)]

    return convert_qwen2_to_hf(args, name, param)
