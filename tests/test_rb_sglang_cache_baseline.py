import math

import pytest

from examples.critic.rb_sglang_cache_baseline import (
    build_base_score_requests,
    build_naive_score_requests,
    compare_scored_rows,
    compute_rb_values,
    score_requests,
)


def test_build_naive_score_requests_splits_grouped_candidates():
    grouped = [
        {
            "key": (0, 3),
            "query": [10, 11, 12],
            "items": [[101], [102]],
            "records": [
                {"sample_index": 0, "response_index": 3, "candidate_index": 0, "candidate_token_id": 101},
                {"sample_index": 0, "response_index": 3, "candidate_index": 1, "candidate_token_id": 102},
            ],
        }
    ]

    naive = build_naive_score_requests(grouped)

    assert naive == [
        {
            "key": (0, 3, 0),
            "query": [10, 11, 12],
            "items": [[101]],
            "records": [grouped[0]["records"][0]],
        },
        {
            "key": (0, 3, 1),
            "query": [10, 11, 12],
            "items": [[102]],
            "records": [grouped[0]["records"][1]],
        },
    ]


def test_build_base_score_requests_scores_prefix_last_token():
    grouped = [
        {
            "key": (0, 3),
            "query": [10, 11, 12],
            "items": [[101], [102]],
            "records": [],
        }
    ]

    base = build_base_score_requests(grouped)

    assert base == [
        {
            "key": (0, 3),
            "query": [10, 11],
            "items": [[12]],
            "records": [
                {
                    "sample_index": 0,
                    "response_index": 3,
                    "candidate_index": -1,
                    "candidate_token_id": 12,
                    "oracle_value": 0.0,
                }
            ],
        }
    ]


def test_compare_scored_rows_reports_value_differences_by_candidate_key():
    left = [
        {"sample_index": 0, "response_index": 1, "candidate_index": 0, "served_value": 1.0},
        {"sample_index": 0, "response_index": 1, "candidate_index": 1, "served_value": 2.0},
    ]
    right = [
        {"sample_index": 0, "response_index": 1, "candidate_index": 0, "served_value": 1.01},
        {"sample_index": 0, "response_index": 1, "candidate_index": 1, "served_value": 1.98},
    ]

    rows, summary = compare_scored_rows(left, right, left_name="naive", right_name="grouped", atol=0.015)

    assert [row["abs_error"] for row in rows] == pytest.approx([0.01, 0.02])
    assert summary["num_values"] == 2
    assert summary["max_abs_error"] == pytest.approx(0.02)
    assert summary["passes_gate"] is False


def test_compute_rb_values_uses_topm_mass_and_base_tail():
    samples = [
        {
            "rollout_topm_logprobs": [
                [math.log(0.25), math.log(0.25)],
            ]
        }
    ]
    candidate_rows = [
        {"sample_index": 0, "response_index": 0, "candidate_index": 0, "served_value": 2.0},
        {"sample_index": 0, "response_index": 0, "candidate_index": 1, "served_value": 4.0},
    ]
    base_rows = [
        {"sample_index": 0, "response_index": 0, "served_value": 10.0},
    ]

    rb_rows = compute_rb_values(samples, candidate_rows, base_rows)

    assert rb_rows == [
        {
            "sample_index": 0,
            "response_index": 0,
            "rb_value": 6.5,
            "base_value": 10.0,
            "topm_mass": 0.5,
            "num_candidates": 2,
        }
    ]


def test_score_requests_can_flush_before_each_request(monkeypatch):
    calls = []

    class FakeResponse:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self.payload

    def fake_post(url, *, json=None, timeout=None):
        calls.append((url, json, timeout))
        if url.endswith("/flush_cache"):
            return FakeResponse({"status": "ok"})
        return FakeResponse({"scores": [[1.25]]})

    monkeypatch.setattr("examples.critic.rb_sglang_cache_baseline.requests.post", fake_post)

    rows = score_requests(
        "http://score-server",
        [
            {
                "query": [10],
                "items": [[101]],
                "records": [
                    {
                        "sample_index": 0,
                        "response_index": 1,
                        "candidate_index": 0,
                        "oracle_value": 0.0,
                    }
                ],
            },
            {
                "query": [10, 101],
                "items": [[102]],
                "records": [
                    {
                        "sample_index": 0,
                        "response_index": 2,
                        "candidate_index": 0,
                        "oracle_value": 0.0,
                    }
                ],
            },
        ],
        timeout=7.0,
        flush_before_each=True,
    )

    assert [call[0] for call in calls] == [
        "http://score-server/flush_cache",
        "http://score-server/v1/score",
        "http://score-server/flush_cache",
        "http://score-server/v1/score",
    ]
    assert rows[0]["served_value"] == 1.25
