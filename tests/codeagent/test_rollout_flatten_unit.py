from slime.ray.rollout import _flatten_rollout_samples
from slime.utils.types import Sample


def test_flatten_rollout_samples_accepts_mixed_timeout_and_fanout_shapes():
    samples = [Sample(index=i) for i in range(5)]
    nested = [
        [[samples[0], samples[1]], samples[2]],
        [samples[3]],
        samples[4],
    ]

    assert _flatten_rollout_samples(nested) == samples


def test_flatten_rollout_samples_rejects_unexpected_leaf_type():
    try:
        _flatten_rollout_samples([[Sample(index=0)], object()])
    except AssertionError as exc:
        assert "unexpected rollout output node type" in str(exc)
    else:
        raise AssertionError("expected unexpected leaf type to fail")
