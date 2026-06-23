import asyncio

from examples.coding_agent_rl import sandbox
from slime.agent.sandbox import AGSSandbox


class FakeAGSSandbox(AGSSandbox):
    def __init__(self):
        self.commands = []

    async def exec(self, cmd, *, user="root", env=None, timeout=120, check=False):
        self.commands.append(
            {
                "cmd": cmd,
                "user": user,
                "env": env,
                "timeout": timeout,
                "check": check,
            }
        )
        return 0, "tcp_slow_start_after_idle=0", ""


class FakeE2BSandbox:
    def __init__(self):
        self.commands = []

    async def exec(self, cmd, *, user="root", env=None, timeout=120, check=False):
        self.commands.append({"cmd": cmd})
        return 0, "", ""


def test_ags_toolchain_tunes_tcp_slow_start_before_cos_install(monkeypatch):
    sb = FakeAGSSandbox()
    calls = []

    async def fake_install_ags_cos_toolchain(_sb):
        calls.append("cos")

    monkeypatch.setattr(sandbox, "SWE_TOOLCHAIN_INSTALL_MODE", "cos")
    monkeypatch.setattr(sandbox, "SWE_AGS_TCP_SLOW_START_AFTER_IDLE", "0")
    monkeypatch.setattr(sandbox, "install_ags_cos_toolchain", fake_install_ags_cos_toolchain)

    asyncio.run(sandbox.install_toolchain(sb))

    assert calls == ["cos"]
    assert sb.commands
    tune = sb.commands[0]
    assert tune["user"] == "root"
    assert tune["timeout"] == 30
    assert tune["check"] is False
    assert "net.ipv4.tcp_slow_start_after_idle=0" in tune["cmd"]
    assert "echo 0 > /proc/sys/net/ipv4/tcp_slow_start_after_idle" in tune["cmd"]


def test_non_ags_toolchain_does_not_run_tcp_tune(monkeypatch):
    sb = FakeE2BSandbox()

    async def fake_install_node22(_sb, _tarball):
        pass

    async def fake_install_claude_code(_sb, _tarball):
        pass

    monkeypatch.setattr(sandbox, "SWE_TOOLCHAIN_INSTALL_MODE", "auto")
    monkeypatch.setattr(sandbox, "install_node22", fake_install_node22)
    monkeypatch.setattr(sandbox, "install_claude_code", fake_install_claude_code)

    asyncio.run(sandbox.install_toolchain(sb))

    assert sb.commands == []
