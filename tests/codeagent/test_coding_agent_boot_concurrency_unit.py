import asyncio

from examples.coding_agent_rl import sandbox


class FakeSandbox:
    async def __aenter__(self):
        await asyncio.sleep(0)
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await asyncio.sleep(0)


def test_boot_semaphore_reconfigures_when_limit_changes(monkeypatch):
    stats = {"active_boot": 0, "max_boot": 0}

    async def fake_install_toolchain(_sb):
        stats["active_boot"] += 1
        stats["max_boot"] = max(stats["max_boot"], stats["active_boot"])
        await asyncio.sleep(0.03)
        stats["active_boot"] -= 1

    async def run_one_boot():
        async with sandbox.boot_agent_sandbox("fake-image"):
            pass

    async def run_two_boots():
        await asyncio.gather(run_one_boot(), run_one_boot())

    monkeypatch.setattr(sandbox, "make_sandbox", lambda _image: FakeSandbox())
    monkeypatch.setattr(sandbox, "install_toolchain", fake_install_toolchain)
    monkeypatch.setattr(sandbox, "SWE_BOOT_RETRIES", 1)
    monkeypatch.setattr(sandbox, "_BOOT_SEM", None)

    monkeypatch.setattr(sandbox, "SWE_BOOT_CONCURRENCY", 1)
    asyncio.run(run_one_boot())

    monkeypatch.setattr(sandbox, "SWE_BOOT_CONCURRENCY", 2)
    asyncio.run(run_two_boots())

    assert stats["max_boot"] == 2


def test_boot_limit_releases_before_runtime(monkeypatch):
    stats = {"active_boot": 0, "max_boot": 0, "active_runtime": 0, "max_runtime": 0}

    async def fake_install_toolchain(_sb):
        stats["active_boot"] += 1
        stats["max_boot"] = max(stats["max_boot"], stats["active_boot"])
        await asyncio.sleep(0.03)
        stats["active_boot"] -= 1

    async def run_trial():
        async with sandbox.boot_agent_sandbox("fake-image"):
            stats["active_runtime"] += 1
            stats["max_runtime"] = max(stats["max_runtime"], stats["active_runtime"])
            await asyncio.sleep(0.06)
            stats["active_runtime"] -= 1

    async def run_trials():
        await asyncio.gather(*(run_trial() for _ in range(4)))

    monkeypatch.setattr(sandbox, "make_sandbox", lambda _image: FakeSandbox())
    monkeypatch.setattr(sandbox, "install_toolchain", fake_install_toolchain)
    monkeypatch.setattr(sandbox, "SWE_BOOT_RETRIES", 1)
    monkeypatch.setattr(sandbox, "SWE_BOOT_CONCURRENCY", 2)
    monkeypatch.setattr(sandbox, "_BOOT_SEM", None)

    asyncio.run(run_trials())

    assert stats["max_boot"] == 2
    assert stats["max_runtime"] == 4
