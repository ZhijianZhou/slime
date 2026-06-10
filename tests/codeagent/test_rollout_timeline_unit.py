import asyncio
import json

from slime.agent import timeline
from slime.agent.sandbox import AGSSandbox


def _read_events(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_timeline_disabled_by_default_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv("SWE_ROLLOUT_TIMELINE", raising=False)
    timeline.configure(tmp_path)

    timeline.record("session/1", "rollout_start", instance_id="repo__repo-1")

    assert list(tmp_path.iterdir()) == []
    timeline.configure(None)


def test_timeline_enabled_writes_jsonl(tmp_path, monkeypatch):
    monkeypatch.setenv("SWE_ROLLOUT_TIMELINE", "1")
    timeline.configure(tmp_path)

    timeline.record("session/1", "rollout_start", instance_id="repo__repo-1")

    files = list(tmp_path.glob("*.jsonl"))
    assert len(files) == 1
    [event] = _read_events(files[0])
    assert event["event"] == "rollout_start"
    assert event["session_id"] == "session/1"
    assert event["instance_id"] == "repo__repo-1"
    assert isinstance(event["ts"], float)
    assert isinstance(event["monotonic"], float)
    timeline.configure(None)


class _FakeCommand:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _FakeRuntime:
    async def execute(self, command):
        return type("Result", (), {"exit_code": 0, "stdout": "ok", "stderr": ""})()


class _FakeDeployment:
    def __init__(self):
        self.runtime = _FakeRuntime()


def test_ags_exec_records_timeline_events(tmp_path, monkeypatch):
    monkeypatch.setenv("SWE_ROLLOUT_TIMELINE", "1")
    timeline.configure(tmp_path)
    sb = AGSSandbox("image")
    sb._deployment = _FakeDeployment()
    sb._rex_command_cls = _FakeCommand
    sb.sandbox_id = "sandbox-1"
    sb.timeline_session_id = "session-1"

    asyncio.run(sb.exec("echo hi", timeout=7))

    [path] = list(tmp_path.glob("*.jsonl"))
    events = _read_events(path)
    assert [event["event"] for event in events] == ["ags_exec_start", "ags_exec_end"]
    assert events[0]["sandbox_id"] == "sandbox-1"
    assert events[0]["cmd_preview"] == "echo hi"
    assert events[1]["exit_code"] == 0
    timeline.configure(None)
