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
