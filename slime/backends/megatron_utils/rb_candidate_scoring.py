from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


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
