from tests.codeagent.host_reachability.verified_pass_metrics import summarize_pass_metrics


def _sample(instance_id, session_id, solved, *, segment_idx=0, reward=1.0):
    return {
        "session_id": session_id,
        "rollout_id": session_id,
        "reward": reward if solved else 0.0,
        "metadata": {
            "instance_id": instance_id,
            "is_solved": solved,
            "segment_idx": segment_idx,
        },
    }


def test_summarize_pass_metrics_groups_segments_into_trials():
    samples = [
        _sample("a", "a-0", True, segment_idx=0, reward=0.5),
        _sample("a", "a-0", True, segment_idx=1, reward=0.5),
        _sample("a", "a-1", False),
    ]

    summary = summarize_pass_metrics(samples, n=2)

    assert summary["n"] == 2
    assert summary["num_problems"] == 1
    assert summary["num_trials"] == 2
    assert summary["pass@1"] == 1.0
    assert summary["pass@2"] == 1.0
    assert summary["accuracy"] == 0.5
    assert summary["per_problem"][0]["instance_id"] == "a"
    assert summary["per_problem"][0]["num_trials"] == 2
    assert summary["per_problem"][0]["num_solved"] == 1
    assert summary["per_problem"][0]["accuracy"] == 0.5
    assert summary["per_problem"][0]["pass@1"] == 1.0
    assert summary["per_problem"][0]["pass@2"] == 1.0


def test_summarize_pass_metrics_averages_across_problems():
    samples = [
        _sample("a", "a-0", False),
        _sample("a", "a-1", True),
        _sample("b", "b-0", False),
        _sample("b", "b-1", False),
    ]

    summary = summarize_pass_metrics(samples, n=2)

    assert summary["num_problems"] == 2
    assert summary["num_trials"] == 4
    assert summary["pass@1"] == 0.0
    assert summary["pass@2"] == 0.5
    assert summary["accuracy"] == 0.25
    by_id = {row["instance_id"]: row for row in summary["per_problem"]}
    assert by_id["a"]["pass@2"] == 1.0
    assert by_id["b"]["pass@2"] == 0.0
