from types import SimpleNamespace

import pytest

from slime.ray.eval_metrics import collapse_eval_rewards_by_rollout, collapse_samples_by_rollout
from slime.ray.rollout import compute_metrics_from_samples
from slime.backends.megatron_utils.data import _passrate_rewards_by_rollout
from slime.utils.types import Sample

NUM_GPUS = 0


def _sample(*, rollout_id, reward, instance_id="task"):
    return Sample(
        index=rollout_id,
        rollout_id=rollout_id,
        reward=reward,
        response="x",
        response_length=1,
        loss_mask=[1],
        metadata={"instance_id": instance_id, "data_source": "swe_bench_verified"},
    )


@pytest.mark.unit
def test_eval_rewards_collapse_fanned_segments_by_rollout_id():
    args = SimpleNamespace(reward_key=None)
    samples = [
        _sample(rollout_id=0, reward=0.5),
        _sample(rollout_id=0, reward=0.5),
        _sample(rollout_id=1, reward=0.0),
    ]

    collapsed_rewards, collapsed_samples = collapse_eval_rewards_by_rollout(args, samples)

    assert collapsed_rewards == [1.0, 0.0]
    assert len(collapsed_samples) == 2
    assert collapsed_samples[0].reward == 1.0
    assert collapsed_samples[0].response_length == 2
    assert collapsed_samples[0].loss_mask == [1, 1]


@pytest.mark.unit
def test_rollout_metric_samples_collapse_fanned_segments_by_rollout_id():
    args = SimpleNamespace(reward_key=None)
    samples = [
        _sample(rollout_id=0, reward=0.5),
        _sample(rollout_id=0, reward=0.5),
        _sample(rollout_id=1, reward=0.0),
    ]

    collapsed = collapse_samples_by_rollout(args, samples)

    assert [sample.reward for sample in collapsed] == [1.0, 0.0]
    assert [sample.response_length for sample in collapsed] == [2, 1]


@pytest.mark.unit
def test_rollout_metric_samples_log_segment_count_distribution():
    args = SimpleNamespace(
        advantage_estimator="gspo",
        reward_key=None,
        log_reward_category=None,
    )
    samples = [
        _sample(rollout_id=0, reward=0.25),
        _sample(rollout_id=0, reward=0.25),
        _sample(rollout_id=1, reward=1.0),
        _sample(rollout_id=2, reward=0.0),
        _sample(rollout_id=2, reward=0.0),
        _sample(rollout_id=2, reward=0.0),
    ]

    collapsed = collapse_samples_by_rollout(args, samples)
    metrics = compute_metrics_from_samples(args, collapsed)

    assert [sample.metadata["rollout_segment_count"] for sample in collapsed] == [2, 1, 3]
    assert metrics["segment_count/mean"] == pytest.approx(2.0)
    assert metrics["segment_count/distinct"] == 3
    assert metrics["segment_count/count_1"] == 1
    assert metrics["segment_count/count_2"] == 1
    assert metrics["segment_count/count_3"] == 1


@pytest.mark.unit
def test_passrate_rewards_collapse_raw_reward_segments_by_rollout_id():
    rewards = _passrate_rewards_by_rollout(
        raw_rewards=[0.5, 0.5, 0.0, 1.0],
        rollout_ids=[0, 0, 1, 2],
    )

    assert rewards == [1.0, 0.0, 1.0]


@pytest.mark.unit
def test_testexec_reward_metrics_are_logged_per_collapsed_rollout_sample():
    args = SimpleNamespace(
        advantage_estimator="gspo",
        reward_key=None,
        log_reward_category=None,
    )
    samples = [
        Sample(
            group_index=0,
            index=0,
            rollout_id=0,
            reward=0.6,
            response="unresolved",
            response_length=1,
            loss_mask=[1],
            metadata={
                "swebench_grade": {
                    "resolved": False,
                    "reward": 0.6,
                    "shaped_reward": {
                        "f2p_ratio": 0.5,
                        "p2p_ratio": 1.0,
                        "w_f2p": 0.8,
                        "w_p2p": 0.2,
                    },
                }
            },
        ),
        Sample(
            group_index=0,
            index=1,
            rollout_id=1,
            reward=1.0,
            response="resolved",
            response_length=1,
            loss_mask=[1],
            metadata={
                "swebench_grade": {
                    "resolved": True,
                    "reward": 1.0,
                    "shaped_reward": {
                        "f2p_ratio": 1.0,
                        "p2p_ratio": 1.0,
                        "w_f2p": 0.8,
                        "w_p2p": 0.2,
                    },
                }
            },
        ),
    ]

    metrics = compute_metrics_from_samples(args, collapse_samples_by_rollout(args, samples))

    assert metrics["testexec_reward_mean"] == pytest.approx(0.8)
    assert metrics["testexec_resolved_reward_mean"] == pytest.approx(0.5)
    assert metrics["testexec_f2p_reward_mean"] == pytest.approx(0.6)
    assert metrics["testexec_p2p_reward_mean"] == pytest.approx(0.2)
    assert metrics["testexec_f2p_ratio_mean"] == pytest.approx(0.75)
    assert metrics["testexec_p2p_ratio_mean"] == pytest.approx(1.0)


@pytest.mark.unit
def test_testexec_resolved_metrics_are_logged_by_data_source():
    args = SimpleNamespace(
        advantage_estimator="gspo",
        reward_key=None,
        log_reward_category=None,
    )
    samples = [
        Sample(
            group_index=0,
            index=0,
            rollout_id=0,
            reward=1.0,
            response="scale solved",
            response_length=1,
            loss_mask=[1],
            metadata={"data_source": "scale_swe", "swebench_grade": {"resolved": True}},
        ),
        Sample(
            group_index=0,
            index=1,
            rollout_id=1,
            reward=0.0,
            response="scale unsolved",
            response_length=1,
            loss_mask=[1],
            metadata={"data_source": "scale_swe", "swebench_grade": {"resolved": False}},
        ),
        Sample(
            group_index=0,
            index=2,
            rollout_id=2,
            reward=1.0,
            response="gym solved",
            response_length=1,
            loss_mask=[1],
            metadata={"data_source": "swe_gym", "swebench_grade": {"resolved": True}},
        ),
    ]

    metrics = compute_metrics_from_samples(args, collapse_samples_by_rollout(args, samples))

    assert metrics["testexec_resolved_by_data_source/scale_swe"] == pytest.approx(0.5)
    assert metrics["testexec_resolved_by_data_source/swe_gym"] == pytest.approx(1.0)


@pytest.mark.unit
def test_testexec_parser_metrics_surface_fallbacks_and_errors():
    args = SimpleNamespace(
        advantage_estimator="gspo",
        reward_key=None,
        log_reward_category=None,
    )
    samples = [
        Sample(
            group_index=0,
            index=0,
            rollout_id=0,
            reward=1.0,
            response="fallback",
            response_length=1,
            loss_mask=[1],
            metadata={
                "swebench_grade": {
                    "resolved": True,
                    "reward": 1.0,
                    "parser": "swe_pytest_fallback",
                }
            },
        ),
        Sample(
            group_index=0,
            index=1,
            rollout_id=1,
            reward=0.0,
            response="parser error",
            response_length=1,
            loss_mask=[1],
            metadata={
                "swebench_grade": {
                    "resolved": False,
                    "reward": 0.0,
                    "parser": "swe_pytest_fallback",
                    "parser_error": {"type": "missing_repo_parser", "repo": "qontract-reconcile"},
                }
            },
        ),
    ]

    metrics = compute_metrics_from_samples(args, collapse_samples_by_rollout(args, samples))

    assert metrics["testexec_parser_count/swe_pytest_fallback"] == 2
    assert metrics["testexec_parser_error_count/missing_repo_parser"] == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
