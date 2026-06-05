import asyncio
import time
from types import SimpleNamespace

from slime.rollout import sglang_rollout
from slime.utils.types import Sample


def test_group_timeout_aborts_only_stuck_sample(monkeypatch):
    class FakeState:
        def __init__(self, args):
            self.aborted = False
            self.semaphore = asyncio.Semaphore(2)

    async def fake_generate_and_rm(args, sample, sampling_params, evaluation=False):
        if sample.prompt == "slow":
            await asyncio.sleep(0.25)
        sample.status = Sample.Status.COMPLETED
        sample.reward = 1.0
        sample.loss_mask = [1]
        sample.response_length = 1
        return sample

    monkeypatch.setattr(sglang_rollout, "GenerateState", FakeState)
    monkeypatch.setattr(sglang_rollout, "generate_and_rm", fake_generate_and_rm)

    args = SimpleNamespace(
        group_rm=False,
        partial_rollout=False,
        sglang_enable_deterministic_inference=False,
        rollout_task_timeout_sec=0.03,
    )
    group = [
        Sample(index=0, group_index=0, prompt="ok"),
        Sample(index=1, group_index=0, prompt="slow"),
    ]

    start = time.monotonic()
    result = asyncio.run(sglang_rollout.generate_and_rm_group(args, group, {}, evaluation=False))
    elapsed = time.monotonic() - start

    assert elapsed < 0.15
    assert result[0].status == Sample.Status.COMPLETED
    assert result[0].reward == 1.0
    assert result[1].status == Sample.Status.ABORTED
    assert result[1].reward == 0.0
    assert sum(result[1].loss_mask or []) == 0
    assert result[1].metadata["abort_reason"] == "rollout_task_timeout"
