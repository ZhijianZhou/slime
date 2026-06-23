from __future__ import annotations

import argparse

import pytest

import slime.rollout.fully_async_rollout as fully_async_rollout
from slime.rollout.fully_async_rollout import AsyncRolloutWorker
from slime.utils.types import Sample


class _DataBuffer:
    def __init__(self):
        self.requeued = []

    def add_samples(self, samples):
        self.requeued.extend(samples)


class _DoneTask:
    def __init__(self, result):
        self._result = result

    def result(self):
        return self._result


class _GenerateState:
    sampling_params = {}


def _make_worker(monkeypatch, *, include_aborted_groups: bool = False) -> AsyncRolloutWorker:
    monkeypatch.setattr(fully_async_rollout, "GenerateState", lambda args: _GenerateState())
    args = argparse.Namespace(fully_async_include_aborted_groups=include_aborted_groups)
    return AsyncRolloutWorker(args, _DataBuffer(), concurrency=1)


@pytest.mark.unit
def test_get_completed_groups_can_leave_ready_groups_for_next_rollout(monkeypatch):
    worker = _make_worker(monkeypatch)
    groups = [(idx, [Sample(index=idx)]) for idx in range(5)]
    for group in groups:
        worker.output_queue.put(group)

    first_batch = worker.get_completed_groups(max_groups=2)
    second_batch = worker.get_completed_groups(max_groups=3)

    assert [gid for gid, _ in first_batch] == [0, 1]
    assert [gid for gid, _ in second_batch] == [2, 3, 4]
    assert worker.queue_size() == 0


@pytest.mark.unit
def test_aborted_group_can_count_as_completed_in_dump_mode(monkeypatch):
    worker = _make_worker(monkeypatch, include_aborted_groups=True)
    sample = Sample(index=0)
    sample.status = Sample.Status.ABORTED

    worker._make_done_cb(7)(_DoneTask([sample]))

    assert worker.get_completed_groups() == [(7, [sample])]
    assert worker.data_buffer.requeued == []


@pytest.mark.unit
def test_aborted_group_requeues_by_default(monkeypatch):
    worker = _make_worker(monkeypatch, include_aborted_groups=False)
    sample = Sample(index=0)
    sample.status = Sample.Status.ABORTED

    worker._make_done_cb(7)(_DoneTask([sample]))

    assert worker.get_completed_groups() == []
    assert worker.data_buffer.requeued == [[sample]]
