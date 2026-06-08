import pytest

from examples.coding_agent_rl import sandbox as sandbox_mod
from examples.coding_agent_rl.sandbox import (
    _eval_cmd_script_body,
    _package_mirror_lines,
    _spawn_claude_code,
    _testbed_conda_activation_script,
    evaluate,
    initialize_swe_workspace,
    run_claude_code,
)


def test_eval_cmd_activates_testbed_conda_before_pytest():
    body = _eval_cmd_script_body("/testbed", "python -m pytest -q astropy/utils/tests/test_misc.py")

    assert "source /opt/miniconda3/bin/activate" in body
    assert "conda activate testbed" in body
    assert body.index("conda activate testbed") < body.index("python -m pytest")
    assert 'if [ "$_SLIME_TESTBED_ACTIVE" != "1" ]' in body


def test_eval_cmd_configures_python_mirror_after_conda_before_tests(monkeypatch):
    monkeypatch.delenv("SWE_CONFIGURE_PACKAGE_MIRROR", raising=False)

    body = _eval_cmd_script_body("/testbed", "python -m pytest -q tests/test_api.py")

    assert "# [swe-mirror] python: configure pip mirror" in body
    assert "PIP_INDEX_URL=https://mirrors.tencent.com/pypi/simple" in body
    assert body.index("conda activate testbed") < body.index("# [swe-mirror] python")
    assert body.index("# [swe-mirror] python") < body.index("python -m pytest")


def test_package_mirror_lines_route_language_specific_registries(monkeypatch):
    monkeypatch.delenv("SWE_CONFIGURE_PACKAGE_MIRROR", raising=False)

    ts = _package_mirror_lines("ts")
    go = _package_mirror_lines("go")
    rust = _package_mirror_lines("rust")

    assert "NPM_CONFIG_REGISTRY=https://mirrors.tencent.com/npm/" in ts
    assert "GOPROXY=https://mirrors.tencent.com/go/,direct" in go
    assert '$_SLIME_MIRROR_HOME/.cargo/config.toml' in rust


def test_package_mirror_lines_use_agent_writable_home(monkeypatch):
    monkeypatch.delenv("SWE_CONFIGURE_PACKAGE_MIRROR", raising=False)

    combined = "\n".join(
        [
            _package_mirror_lines("python"),
            _package_mirror_lines("ts"),
            _package_mirror_lines("rust"),
        ]
    )

    assert "/root" not in combined
    assert "${HOME:-/home/agent}" in combined


def test_package_mirror_lines_can_be_disabled(monkeypatch):
    monkeypatch.setenv("SWE_CONFIGURE_PACKAGE_MIRROR", "0")

    assert _package_mirror_lines("python") == ""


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
        self.write_calls = []

    async def write_file(self, path, body, user=None):
        self.files[path] = (body, user)
        self.write_calls.append({"path": path, "body": body, "user": user})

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

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None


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


@pytest.mark.anyio
async def test_initialize_swe_workspace_applies_swesmith_bug_after_baseline(monkeypatch):
    sb = FakeSandbox()
    events = []

    async def fake_ensure_agent_user(_sb, workdir):
        events.append(("ensure", workdir))

    async def fake_before(_sb, workdir, swepro):
        events.append(("before", workdir, swepro["before_repo_set_cmd"]))

    async def fake_pre(_sb, workdir, pre):
        events.append(("pre", workdir, pre))

    async def fake_apply(_sb, workdir, diff_text):
        events.append(("patch", workdir, diff_text))
        return True

    monkeypatch.setattr(sandbox_mod, "ensure_agent_user", fake_ensure_agent_user)
    monkeypatch.setattr(sandbox_mod, "apply_before_repo_set_cmd", fake_before)
    monkeypatch.setattr(sandbox_mod, "apply_pre_commands", fake_pre)
    monkeypatch.setattr(sandbox_mod, "_apply_diff", fake_apply)

    initialized = await initialize_swe_workspace(
        sb,
        workdir="/testbed",
        swepro={"before_repo_set_cmd": "echo before"},
        pre_commands="git reset --hard",
        swe_smith_bug_patch="diff --git a/f.py b/f.py\n+bug\n",
    )

    assert initialized is True
    assert events == [
        ("ensure", "/testbed"),
        ("before", "/testbed", "echo before"),
        ("pre", "/testbed", "git reset --hard"),
        ("patch", "/testbed", "diff --git a/f.py b/f.py\n+bug\n"),
    ]


@pytest.mark.anyio
async def test_evaluate_applies_swesmith_bug_patch_before_model_diff(monkeypatch):
    sb = FakeSandbox()

    monkeypatch.setattr(sandbox_mod, "make_sandbox", lambda _image: sb)

    reward, solved, applied = await evaluate(
        image="image",
        workdir="/testbed",
        diff_text="diff --git a/f.py b/f.py\n+fix\n",
        eval_cmd="true",
        swe_smith_bug_patch="diff --git a/f.py b/f.py\n+bug\n",
    )

    assert reward == 1.0
    assert solved is True
    assert applied is True
    patch_writes = [c["body"] for c in sb.write_calls if c["path"] == sandbox_mod._PATCH and c["user"] == "agent"]
    assert patch_writes == [
        "diff --git a/f.py b/f.py\n+bug\n",
        "diff --git a/f.py b/f.py\n+fix\n",
    ]
    apply_commands = [c["cmd"] for c in sb.exec_calls if "git apply" in c["cmd"] or "patch -p1" in c["cmd"]]
    assert len(apply_commands) >= 2


@pytest.mark.anyio
async def test_evaluate_uses_swebench_parser_for_target_tests_when_metadata_present(monkeypatch):
    class ParserSandbox(FakeSandbox):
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
            if f"bash {sandbox_mod._EVAL}" in cmd:
                return (
                    1,
                    "\n".join(
                        [
                            "test_point E",
                            "test_point3D ok",
                            "test_Point2D ok",
                            "test_issue_9214 ok",
                            "test_issue_11617 ok",
                            "test_transform ok",
                            "RecursionError: maximum recursion depth exceeded in comparison",
                        ]
                    ),
                    "",
                )
            return 0, "", ""

    sb = ParserSandbox()
    monkeypatch.setattr(sandbox_mod, "make_sandbox", lambda _image: sb)

    reward, solved, applied = await evaluate(
        image="image",
        workdir="/testbed",
        diff_text="diff --git a/f.py b/f.py\n+fix\n",
        eval_cmd="bin/test -C --verbose sympy/geometry/tests/test_point.py",
        swebench={
            "repo": "sympy/sympy",
            "instance_id": "sympy__sympy-11618",
            "fail_to_pass": ["test_issue_11617"],
            "pass_to_pass": ["test_point3D", "test_Point2D", "test_issue_9214", "test_transform"],
        },
    )

    assert applied is True
    assert solved is True
    assert reward == 1.0


@pytest.mark.anyio
async def test_run_claude_code_initializes_swesmith_bug_before_prompt(monkeypatch):
    sb = FakeSandbox()

    async def fake_spawn(*_args, **_kwargs):
        return 0

    monkeypatch.setattr(sandbox_mod, "_spawn_claude_code", fake_spawn)

    rc = await run_claude_code(
        sb,
        workdir="/testbed",
        session_id="session-1",
        adapter_url="http://adapter",
        time_budget_sec=60,
        problem_statement="fix bug",
        swe_smith_bug_patch="diff --git a/f.py b/f.py\n+bug\n",
    )

    assert rc == 0
    patch_idx = next(i for i, c in enumerate(sb.write_calls) if c["path"] == sandbox_mod._PATCH)
    problem_idx = next(i for i, c in enumerate(sb.write_calls) if c["path"] == "/testbed/PROBLEM_STATEMENT.md")
    assert patch_idx < problem_idx
