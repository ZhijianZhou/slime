import asyncio
from types import SimpleNamespace

from slime.rollout import sglang_rollout


def test_abort_with_no_pending_tasks_skips_router_lookup(monkeypatch):
    class FakeState:
        def __init__(self, args):
            self.aborted = False
            self.pendings = set()

    async def fail_get(*args, **kwargs):
        raise AssertionError("router lookup should be skipped when no tasks are pending")

    monkeypatch.setattr(sglang_rollout, "GenerateState", FakeState)
    monkeypatch.setattr(sglang_rollout, "get", fail_get)

    aborted = asyncio.run(sglang_rollout.abort(SimpleNamespace(partial_rollout=False), rollout_id=0))

    assert aborted == []
