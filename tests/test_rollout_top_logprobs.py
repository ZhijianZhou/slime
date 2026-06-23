from __future__ import annotations

import pytest

from slime.rollout.sglang_rollout import _parse_output_top_logprobs


@pytest.mark.unit
def test_parse_output_top_logprobs_from_sglang_tuples():
    topm_ids, topm_logprobs = _parse_output_top_logprobs(
        [
            [(-0.1, 11, "a"), (-0.2, 12, "b")],
            [(-1.3, 21, None), (-1.4, 22, None)],
        ]
    )

    assert topm_ids == [[11, 12], [21, 22]]
    assert topm_logprobs == [[-0.1, -0.2], [-1.3, -1.4]]


@pytest.mark.unit
def test_parse_output_top_logprobs_rejects_missing_position():
    with pytest.raises(ValueError, match="position 0"):
        _parse_output_top_logprobs([None])
