from __future__ import annotations

import asyncio
from types import SimpleNamespace

from slime.rollout import fully_async_rollout
from slime.utils.types import Sample


class _FakeWorker:
    def __init__(self, group):
        self._group = group
        self._drained = False

    def get_completed_groups(self, max_groups=None):
        if self._drained:
            return []
        self._drained = True
        return [(0, self._group)]

    def queue_size(self):
        return 0


def test_fully_async_rollout_orders_nested_fanout_groups(monkeypatch) -> None:
    sample = Sample(index=3, group_index=0, rollout_id=3)
    worker = _FakeWorker([[sample]])
    args = SimpleNamespace(rollout_batch_size=1, rollout_global_dataset=True)

    monkeypatch.setattr(fully_async_rollout, "_get_global_worker", lambda args, data_buffer: worker)

    out = asyncio.run(fully_async_rollout._generate_rollout_async(args, rollout_id=0, data_buffer=object()))

    assert out == [[[sample]]]
