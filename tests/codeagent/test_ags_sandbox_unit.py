from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace

from slime.agent.sandbox import AGSSandbox, load_env_file, make_sandbox, sandbox_backend_from_env


def test_load_env_file_maps_legacy_ags_aliases(tmp_path, monkeypatch):
    env_file = tmp_path / "ags.env"
    env_file.write_text(
        "\n".join(
            [
                "[common]",
                "secret_id=old-id",
                "secret_key=old-key",
                "region=ap-guangzhou",
            ]
        ),
        encoding="utf-8",
    )
    for key in ("AGS_SECRET_ID", "TENCENT_SECRET_ID", "AGS_SECRET_KEY", "TENCENT_SECRET_KEY", "AGS_REGION"):
        monkeypatch.delenv(key, raising=False)

    load_env_file(env_file)

    assert os.environ["AGS_SECRET_ID"] == "old-id"
    assert os.environ["TENCENT_SECRET_ID"] == "old-id"
    assert os.environ["AGS_SECRET_KEY"] == "old-key"
    assert os.environ["TENCENT_SECRET_KEY"] == "old-key"
    assert os.environ["AGS_REGION"] == "ap-guangzhou"


def test_backend_factory_selects_ags(monkeypatch):
    monkeypatch.setenv("SLIME_AGENT_SANDBOX_BACKEND", "ags")
    assert sandbox_backend_from_env() == "ags"
    assert isinstance(make_sandbox("image:tag"), AGSSandbox)


def test_ags_config_from_env(monkeypatch):
    monkeypatch.setenv("AGS_SECRET_ID", "sid")
    monkeypatch.setenv("AGS_SECRET_KEY", "skey")
    monkeypatch.setenv("SLIME_AGENT_AGS_TOOL_ID", "tool-1")
    monkeypatch.setenv("SLIME_AGENT_AGS_ROLE_ARN", "role-1")
    monkeypatch.setenv("SLIME_AGENT_AGS_REGION", "region-1")
    monkeypatch.setenv("SLIME_AGENT_AGS_MEMORY", "8Gi")

    sb = AGSSandbox("repo/image:tag")
    cfg = sb._build_config({"mount_name": "rex"})

    assert cfg["image"] == "repo/image:tag"
    assert cfg["secret_id"] == "sid"
    assert cfg["secret_key"] == "skey"
    assert cfg["tool_id"] == "tool-1"
    assert cfg["role_arn"] == "role-1"
    assert cfg["region"] == "region-1"
    assert cfg["memory"] == "8Gi"
    assert cfg["mount_name"] == "rex"


class _FakeCommand:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _FakeRuntime:
    def __init__(self):
        self.commands = []

    async def execute(self, command):
        self.commands.append(command.kwargs)
        return SimpleNamespace(exit_code=0, stdout="ok", stderr="")


class _FakeDeployment:
    def __init__(self):
        self.runtime = _FakeRuntime()

    async def stop(self):
        pass


def test_ags_exec_wraps_user_and_env():
    sb = AGSSandbox("image")
    dep = _FakeDeployment()
    sb._deployment = dep
    sb._rex_command_cls = _FakeCommand

    ec, out, err = asyncio.run(sb.exec("echo $FOO", user="agent", env={"FOO": "bar"}, timeout=7))

    assert (ec, out, err) == (0, "ok", "")
    sent = dep.runtime.commands[-1]
    assert sent["shell"] is True
    assert sent["timeout"] == 7
    assert "runuser -u agent" in sent["command"]
    assert "export FOO=bar" in sent["command"]


def test_ags_write_file_materializes_base64():
    sb = AGSSandbox("image")
    dep = _FakeDeployment()
    sb._deployment = dep
    sb._rex_command_cls = _FakeCommand

    asyncio.run(sb.write_file("/tmp/hello.txt", "hello", user="agent"))

    sent = dep.runtime.commands[-1]["command"]
    assert "base64 -d > /tmp/hello.txt" in sent
    assert "chown agent:agent /tmp/hello.txt" in sent


def test_ags_write_file_chunks_large_payload(monkeypatch):
    monkeypatch.setattr(AGSSandbox, "write_file_b64_chunk_chars", 16)
    sb = AGSSandbox("image")
    dep = _FakeDeployment()
    sb._deployment = dep
    sb._rex_command_cls = _FakeCommand

    asyncio.run(sb.write_file("/tmp/large.txt", "x" * 64, user="agent"))

    commands = [c["command"] for c in dep.runtime.commands]
    assert len(commands) > 2
    assert "base64 -d > /tmp/large.txt" in commands[0]
    assert "base64 -d >> /tmp/large.txt" in commands[1]
    assert "chown agent:agent /tmp/large.txt" in commands[-1]
    assert max(len(cmd) for cmd in commands) < 220
