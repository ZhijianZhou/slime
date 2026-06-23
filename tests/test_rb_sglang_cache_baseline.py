import math

import pytest

from examples.critic.rb_sglang_cache_baseline import (
    build_base_score_requests,
    build_block_suffix_requests,
    build_bulk_full_prompt_requests,
    build_full_sequence_topm_requests,
    build_naive_score_requests,
    build_sampled_sequence_terminal_requests,
    build_base_rows_with_candidate_reuse,
    summarize_request_workload,
    skipped_compare_summary,
    compare_scored_rows,
    compute_rb_values,
    compare_or_skip_rows,
    build_grouped_requests_for_mode,
    score_requests,
    split_requests_by_endpoint,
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


def test_build_base_rows_with_candidate_reuse_uses_previous_sampled_token_value():
    samples = [
        {
            "tokens": [10, 11, 20, 21, 22],
            "response_length": 3,
        }
    ]
    grouped_requests = [
        {"key": (0, 0), "query": [10, 11], "items": [[20], [101]], "records": []},
        {"key": (0, 1), "query": [10, 11, 20], "items": [[102], [103]], "records": []},
        {"key": (0, 2), "query": [10, 11, 20, 21], "items": [[104], [105]], "records": []},
    ]
    candidate_rows = [
        {"sample_index": 0, "response_index": 0, "candidate_token_id": 20, "served_value": 2.0},
        {"sample_index": 0, "response_index": 0, "candidate_token_id": 101, "served_value": 3.0},
        {"sample_index": 0, "response_index": 1, "candidate_token_id": 102, "served_value": 4.0},
    ]

    reused_rows, missing_requests, summary = build_base_rows_with_candidate_reuse(
        samples,
        candidate_rows,
        grouped_requests,
    )

    assert reused_rows == [
        {
            "sample_index": 0,
            "response_index": 1,
            "candidate_index": -1,
            "candidate_token_id": 20,
            "served_value": 2.0,
            "base_source": "previous_sampled_candidate",
        }
    ]
    assert [request["key"] for request in missing_requests] == [(0, 0), (0, 2)]
    assert summary == {
        "base_reuse_hits": 1,
        "base_reuse_misses": 2,
        "base_reuse_hit_rate": 1 / 3,
    }


def test_build_full_sequence_topm_requests_uses_every_response_position_top5():
    samples = [
        {
            "tokens": [10, 11, 20, 21],
            "response_length": 2,
            "rollout_topm_ids": [
                [101, 102, 103, 104, 105, 106],
                [201, 202, 203, 204, 205, 206],
            ],
            "rollout_topm_logprobs": [
                [-0.1, -0.2, -0.3, -0.4, -0.5, -0.6],
                [-1.1, -1.2, -1.3, -1.4, -1.5, -1.6],
            ],
        },
        {
            "tokens": [30, 31, 32],
            "response_length": 1,
            "rollout_topm_ids": [
                [301, 302, 303, 304, 305],
            ],
            "rollout_topm_logprobs": [
                [-2.1, -2.2, -2.3, -2.4, -2.5],
            ],
        },
    ]

    requests = build_full_sequence_topm_requests(samples, topm=5)

    assert [request["key"] for request in requests] == [(0, 0), (0, 1), (1, 0)]
    assert requests[0]["query"] == [10, 11]
    assert requests[0]["items"] == [[101], [102], [103], [104], [105]]
    assert requests[1]["query"] == [10, 11, 20]
    assert requests[1]["items"] == [[201], [202], [203], [204], [205]]
    assert requests[2]["query"] == [30, 31]
    assert requests[2]["items"] == [[301], [302], [303], [304], [305]]
    assert requests[1]["records"][4] == {
        "sample_index": 0,
        "response_index": 1,
        "candidate_index": 4,
        "candidate_token_id": 205,
        "oracle_value": 0.0,
    }


def test_build_bulk_full_prompt_requests_flattens_prefix_candidate_items():
    grouped_requests = [
        {
            "key": (0, 0),
            "query": [10, 11],
            "items": [[101], [102]],
            "records": [
                {"sample_index": 0, "response_index": 0, "candidate_index": 0, "candidate_token_id": 101},
                {"sample_index": 0, "response_index": 0, "candidate_index": 1, "candidate_token_id": 102},
            ],
        },
        {
            "key": (0, 1),
            "query": [10, 11, 20],
            "items": [[201]],
            "records": [
                {"sample_index": 0, "response_index": 1, "candidate_index": 0, "candidate_token_id": 201},
            ],
        },
    ]

    bulk = build_bulk_full_prompt_requests(grouped_requests, max_items_per_request=2)

    assert bulk == [
        {
            "key": ("bulk", 0),
            "query": [],
            "items": [[10, 11, 101], [10, 11, 102]],
            "records": grouped_requests[0]["records"],
        },
        {
            "key": ("bulk", 1),
            "query": [],
            "items": [[10, 11, 20, 201]],
            "records": grouped_requests[1]["records"],
        },
    ]


def test_build_block_suffix_requests_preserves_sample_prefix_and_batches_positions():
    grouped_requests = [
        {
            "key": (0, 0),
            "query": [10, 11],
            "items": [[101], [102]],
            "records": [
                {"sample_index": 0, "response_index": 0, "candidate_index": 0, "candidate_token_id": 101},
                {"sample_index": 0, "response_index": 0, "candidate_index": 1, "candidate_token_id": 102},
            ],
        },
        {
            "key": (0, 1),
            "query": [10, 11, 20],
            "items": [[201]],
            "records": [
                {"sample_index": 0, "response_index": 1, "candidate_index": 0, "candidate_token_id": 201},
            ],
        },
        {
            "key": (1, 0),
            "query": [30, 31],
            "items": [[301]],
            "records": [
                {"sample_index": 1, "response_index": 0, "candidate_index": 0, "candidate_token_id": 301},
            ],
        },
    ]

    block_requests = build_block_suffix_requests(grouped_requests, block_size=2)

    assert block_requests == [
        {
            "key": ("block", 0, 0),
            "query": [10, 11],
            "items": [[101], [102], [20, 201]],
            "records": grouped_requests[0]["records"] + grouped_requests[1]["records"],
        },
        {
            "key": ("block", 1, 0),
            "query": [30, 31],
            "items": [[301]],
            "records": grouped_requests[2]["records"],
        },
    ]


def test_split_requests_by_endpoint_round_robins_requests():
    requests_payload = [{"key": index} for index in range(5)]

    partitions = split_requests_by_endpoint(requests_payload, ["http://a", "http://b"])

    assert partitions == [
        ("http://a", [{"key": 0}, {"key": 2}, {"key": 4}]),
        ("http://b", [{"key": 1}, {"key": 3}]),
    ]


def test_split_requests_by_endpoint_can_keep_samples_affine_and_ordered():
    requests_payload = [
        {"key": (0, 0)},
        {"key": (0, 1)},
        {"key": (1, 0)},
        {"key": (1, 1)},
        {"key": (2, 0)},
    ]

    partitions = split_requests_by_endpoint(
        requests_payload,
        ["http://a", "http://b"],
        strategy="sample_affinity",
    )

    assert partitions == [
        ("http://a", [{"key": (0, 0)}, {"key": (0, 1)}, {"key": (2, 0)}]),
        ("http://b", [{"key": (1, 0)}, {"key": (1, 1)}]),
    ]


def test_build_grouped_requests_for_mode_keeps_benchmark_descriptors():
    samples = [
        {
            "tokens": [10, 11, 20],
            "response_length": 1,
            "rollout_topm_ids": [[101, 102, 103, 104, 105]],
        }
    ]
    records = [
        {
            "sample_index": 0,
            "response_index": 0,
            "candidate_index": 0,
            "candidate_token_id": 999,
            "oracle_value": 1.0,
        }
    ]

    requests = build_grouped_requests_for_mode(
        "benchmark",
        samples,
        records,
        topm=5,
        max_samples=None,
        max_response_positions_per_sample=None,
    )

    assert requests[0]["items"] == [[999]]


def test_summarize_request_workload_labels_full_sequence_smoke_limits():
    requests = [
        {"key": (0, 0), "query": [10, 11], "items": [[101], [102], [103], [104], [105]]},
        {"key": (0, 1), "query": [10, 11, 20], "items": [[201], [202], [203]]},
    ]

    summary = summarize_request_workload(
        requests,
        mode="full_sequence",
        topm=5,
        max_samples=1,
        max_response_positions_per_sample=2,
    )

    assert summary == {
        "mode": "full_sequence",
        "full_sequence": True,
        "topm": 5,
        "is_smoke": True,
        "num_positions": 2,
        "num_candidates": 8,
        "num_samples": 1,
        "min_candidates_per_position": 3,
        "max_candidates_per_position": 5,
        "positions_with_fewer_than_topm": 1,
        "max_samples": 1,
        "max_response_positions_per_sample": 2,
    }


def test_build_sampled_sequence_terminal_requests_scores_real_sequence_last_token():
    samples = [
        {
            "tokens": [10, 11, 20, 21],
            "response_length": 2,
        },
        {
            "tokens": [30, 31, 32],
            "response_length": 1,
        },
    ]

    requests = build_sampled_sequence_terminal_requests(samples)

    assert requests == [
        {
            "key": (0,),
            "query": [10, 11, 20],
            "items": [[21]],
            "records": [
                {
                    "sample_index": 0,
                    "response_index": 1,
                    "candidate_index": -2,
                    "candidate_token_id": 21,
                    "oracle_value": 0.0,
                }
            ],
        },
        {
            "key": (1,),
            "query": [30, 31],
            "items": [[32]],
            "records": [
                {
                    "sample_index": 1,
                    "response_index": 0,
                    "candidate_index": -2,
                    "candidate_token_id": 32,
                    "oracle_value": 0.0,
                }
            ],
        },
    ]


def test_skipped_compare_summary_marks_gate_as_not_applicable():
    summary = skipped_compare_summary("single_item")

    assert summary == {
        "skipped": True,
        "reason": "single_item",
        "num_values": 0,
        "max_abs_error": None,
        "mean_abs_error": None,
        "p99_abs_error": None,
        "passes_gate": None,
    }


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


def test_compare_or_skip_rows_marks_grouped_flush_baseline_not_run():
    rows, summary = compare_or_skip_rows(
        [],
        [{"sample_index": 0, "response_index": 0, "candidate_index": 0, "served_value": 1.0}],
        left_name="grouped_flush",
        right_name="grouped_cache",
        atol=0.0,
        skip=True,
    )

    assert rows == []
    assert summary == skipped_compare_summary("grouped_flush")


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


def test_score_requests_can_reuse_requests_session(monkeypatch):
    calls = []

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"scores": [[2.5]]}

    class FakeSession:
        def post(self, url, *, json=None, timeout=None):
            calls.append((url, json, timeout, "session"))
            return FakeResponse()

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
            }
        ],
        timeout=7.0,
        session=FakeSession(),
    )

    assert calls == [
        (
            "http://score-server/v1/score",
            {"query": [10], "items": [[101]], "item_first": False},
            7.0,
            "session",
        )
    ]
    assert rows[0]["served_value"] == 2.5


def test_score_requests_concurrency_preserves_request_order():
    class FakeResponse:
        def __init__(self, value):
            self.value = value

        def raise_for_status(self):
            return None

        def json(self):
            return {"scores": [[self.value]]}

    class FakeSession:
        def post(self, url, *, json=None, timeout=None):
            return FakeResponse(json["items"][0][0])

    requests_payload = [
        {
            "query": [10],
            "items": [[value]],
            "records": [
                {
                    "sample_index": 0,
                    "response_index": index,
                    "candidate_index": 0,
                    "oracle_value": 0.0,
                }
            ],
        }
        for index, value in enumerate([103, 101, 102])
    ]

    rows = score_requests(
        "http://score-server",
        requests_payload,
        timeout=7.0,
        session=FakeSession(),
        concurrency=3,
    )

    assert [row["response_index"] for row in rows] == [0, 1, 2]
    assert [row["served_value"] for row in rows] == [103.0, 101.0, 102.0]
