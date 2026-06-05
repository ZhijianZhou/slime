import pytest

from examples.coding_agent_rl import sandbox as sandbox_mod
from examples.coding_agent_rl.sandbox import (
    _eval_cmd_script_body,
    _spawn_claude_code,
    _testbed_conda_activation_script,
)


def test_eval_cmd_activates_testbed_conda_before_pytest():
    body = _eval_cmd_script_body("/testbed", "python -m pytest -q astropy/utils/tests/test_misc.py")

    assert "source /opt/miniconda3/bin/activate" in body
    assert "conda activate testbed" in body
    assert body.index("conda activate testbed") < body.index("python -m pytest")
    assert 'if [ "$_SLIME_TESTBED_ACTIVE" != "1" ]' in body


def test_testbed_conda_activation_does_not_shadow_active_env():
    script = _testbed_conda_activation_script()

    assert "export PATH=/opt/miniconda3/bin:$PATH" in script
    assert script.index('if [ "$_SLIME_TESTBED_ACTIVE" != "1" ]') < script.index(
        "export PATH=/opt/miniconda3/bin:$PATH"
    )


class FakeSandbox:
    def __init__(self):
        self.exec_calls = []
        self.files = {}

    async def write_file(self, path, body, user=None):
        self.files[path] = (body, user)

    async def exec(self, cmd, user=None, env=None, timeout=None, check=None):
        self.exec_calls.append(
            {
                "cmd": cmd,
                "user": user,
                "env": dict(env or {}),
                "timeout": timeout,
                "check": check,
            }
        )
        if "test -f" in cmd:
            return 0, "0", ""
        return 0, "", ""


@pytest.mark.anyio
async def test_spawn_claude_code_exports_sandbox_stability_env(monkeypatch):
    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(sandbox_mod.asyncio, "sleep", no_sleep)
    monkeypatch.delenv("SWE_CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS", raising=False)
    monkeypatch.setenv("SWE_CLAUDE_CODE_MAX_RETRIES", "2")
    monkeypatch.setenv("SWE_MAX_THINKING_TOKENS", "4096")

    sb = FakeSandbox()
    exit_code = await _spawn_claude_code(
        sb,
        workdir="/testbed",
        session_id="session-1",
        adapter_url="http://adapter",
        prompt="fix it",
        time_budget_sec=60,
    )

    assert exit_code == 0
    runuser_call = next(call for call in sb.exec_calls if "runuser -u agent" in call["cmd"])
    env = runuser_call["env"]
    assert env["CLAUDE_CODE_SKIP_PROMPT_HISTORY"] == "1"
    assert env["CLAUDE_CODE_DISABLE_TERMINAL_TITLE"] == "1"
    assert env["CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING"] == "1"
    assert env["BASH_DEFAULT_TIMEOUT_MS"] == "300000"
    assert env["BASH_MAX_TIMEOUT_MS"] == "900000"
    assert env["BASH_MAX_OUTPUT_LENGTH"] == "131072"
    assert env["CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS"] == "0"
    assert env["CLAUDE_CODE_MAX_RETRIES"] == "2"
    assert env["MAX_THINKING_TOKENS"] == "4096"
    assert "CLAUDE_CODE_SKIP_PROMPT_HISTORY" in runuser_call["cmd"]
    assert "CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS" in runuser_call["cmd"]
