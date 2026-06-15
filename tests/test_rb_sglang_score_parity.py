from examples.critic.rb_sglang_score_parity import (
    build_score_requests,
    flatten_served_scores,
    summarize_errors,
)


def test_build_score_requests_groups_candidates_by_prefix_position():
    samples = [
        {"tokens": [10, 11, 20, 21, 22], "response_length": 3},
        {"tokens": [30, 31, 40, 41], "response_length": 2},
    ]
    records = [
        {"sample_index": 0, "response_index": 1, "candidate_index": 0, "candidate_token_id": 101, "oracle_value": 1.0},
        {"sample_index": 0, "response_index": 1, "candidate_index": 1, "candidate_token_id": 102, "oracle_value": 2.0},
        {"sample_index": 1, "response_index": 0, "candidate_index": 0, "candidate_token_id": 201, "oracle_value": 3.0},
    ]

    requests = build_score_requests(samples, records)

    assert requests == [
        {
            "key": (0, 1),
            "query": [10, 11, 20],
            "items": [[101], [102]],
            "records": [records[0], records[1]],
        },
        {
            "key": (1, 0),
            "query": [30, 31],
            "items": [[201]],
            "records": [records[2]],
        },
    ]


def test_flatten_served_scores_preserves_record_order():
    request = {
        "records": [
            {"sample_index": 0, "response_index": 1, "candidate_index": 0, "oracle_value": 1.5},
            {"sample_index": 0, "response_index": 1, "candidate_index": 1, "oracle_value": 2.5},
        ]
    }

    rows = flatten_served_scores(request, {"scores": [[1.25], [2.75]]})

    assert rows == [
        {
            "sample_index": 0,
            "response_index": 1,
            "candidate_index": 0,
            "candidate_token_id": None,
            "oracle_value": 1.5,
            "served_value": 1.25,
            "abs_error": 0.25,
        },
        {
            "sample_index": 0,
            "response_index": 1,
            "candidate_index": 1,
            "candidate_token_id": None,
            "oracle_value": 2.5,
            "served_value": 2.75,
            "abs_error": 0.25,
        },
    ]


def test_summarize_errors_reports_gate_fields():
    summary = summarize_errors(
        [
            {"abs_error": 0.0},
            {"abs_error": 0.1},
            {"abs_error": 0.2},
        ],
        atol=0.15,
    )

    assert summary["num_values"] == 3
    assert summary["max_abs_error"] == 0.2
    assert summary["mean_abs_error"] == 0.1
    assert summary["passes_gate"] is False
