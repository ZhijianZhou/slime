import json

import pytest

from examples.coding_agent_rl import sandbox as sandbox_mod
from examples.coding_agent_rl.sandbox import (
    _eval_cmd_script_body,
    _package_mirror_lines,
    _spawn_claude_code,
    _testbed_conda_activation_script,
    evaluate,
    evaluate_with_details,
    initialize_swe_workspace,
    install_ags_cos_toolchain,
    run_claude_code,
)
from slime.agent import timeline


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


def test_eval_cmd_prepares_python_xdg_user_dirs_before_tests(monkeypatch):
    monkeypatch.delenv("SWE_CONFIGURE_PACKAGE_MIRROR", raising=False)

    body = _eval_cmd_script_body("/repo", "python -m pytest plyer/tests/test_screenshot.py", language="python")

    assert ".config/user-dirs.dirs" in body
    assert "XDG_PICTURES_DIR" in body
    assert body.index(".config/user-dirs.dirs") < body.index("python -m pytest")


def test_eval_cmd_configures_git_identity_before_tests():
    body = _eval_cmd_script_body("/repo", "npm test", language="js")

    assert "git config --global user.email" in body
    assert "git config --global user.name" in body
    assert body.index("git config --global user.email") < body.index("npm test")


def test_eval_cmd_keeps_git_identity_when_official_command_resets_home():
    body = _eval_cmd_script_body("/repo", "export HOME=/tmp; git commit --allow-empty -m test", language="js")

    assert "export GIT_CONFIG_GLOBAL=/tmp/slime-gitconfig" in body
    assert body.index("export GIT_CONFIG_GLOBAL=/tmp/slime-gitconfig") < body.index(
        "git config --global user.email"
    )
    assert body.index("git config --global user.email") < body.index("export HOME=/tmp; git commit")


def test_package_mirror_lines_route_language_specific_registries(monkeypatch):
    monkeypatch.delenv("SWE_CONFIGURE_PACKAGE_MIRROR", raising=False)

    ts = _package_mirror_lines("ts")
    go = _package_mirror_lines("go")
    rust = _package_mirror_lines("rust")

    assert "NPM_CONFIG_REGISTRY=https://mirrors.tencent.com/npm/" in ts
    assert "GOPROXY=https://mirrors.tencent.com/go/,direct" in go
    assert '$_SLIME_MIRROR_HOME/.cargo/config.toml' in rust


def test_package_mirror_lines_configures_writable_npm_cache(monkeypatch):
    monkeypatch.delenv("SWE_CONFIGURE_PACKAGE_MIRROR", raising=False)

    ts = _package_mirror_lines("ts")

    assert "NPM_CONFIG_CACHE=/tmp/slime-npm-cache" in ts
    assert "npm_config_cache=/tmp/slime-npm-cache" in ts
    assert "NPM_CONFIG_UNSAFE_PERM=true" in ts
    assert "npm_config_unsafe_perm=true" in ts
    assert "HOME=/tmp/slime-home" in ts
    assert "TMPDIR=/tmp/slime-node-tmp" in ts
    assert "mkdir -p /tmp/slime-home /tmp/slime-node-tmp /tmp/slime-npm-cache" in ts
    assert "XDG_CONFIG_HOME=/tmp/slime-config" in ts
    assert "XDG_CACHE_HOME=/tmp/slime-cache" in ts
    assert "chmod -R a+rwX /tmp/slime-home /tmp/slime-node-tmp /tmp/slime-npm-cache /tmp/slime-config /tmp/slime-cache" in ts


def test_package_mirror_lines_routes_babel_cache_to_writable_tmp(monkeypatch):
    monkeypatch.delenv("SWE_CONFIGURE_PACKAGE_MIRROR", raising=False)

    ts = _package_mirror_lines("ts")

    assert "BABEL_CACHE_PATH=/tmp/slime-cache/babel-register.json" in ts
    assert "mkdir -p /tmp/slime-home /tmp/slime-node-tmp /tmp/slime-npm-cache /tmp/slime-config /tmp/slime-cache" in ts
    assert ts.index("BABEL_CACHE_PATH=/tmp/slime-cache/babel-register.json") < ts.index("npm config set registry")


def test_eval_cmd_prepares_writable_playwright_browser_cache(monkeypatch):
    monkeypatch.delenv("SWE_CONFIGURE_PACKAGE_MIRROR", raising=False)

    python_body = _eval_cmd_script_body("/repo", "python -m pytest tests/test_browser.py", language="python")
    ts_body = _eval_cmd_script_body("/repo", "npm run test:unit", language="ts")

    assert "PLAYWRIGHT_BROWSERS_PATH=/tmp/slime-cache/ms-playwright" in python_body
    assert "python -m playwright install chromium" in python_body
    assert python_body.index("python -m playwright install chromium") < python_body.index("python -m pytest")
    assert "PLAYWRIGHT_BROWSERS_PATH=/tmp/slime-cache/ms-playwright" in ts_body
    assert "npx --no-install playwright install chromium" in ts_body
    assert ts_body.index("npx --no-install playwright install chromium") < ts_body.index("npm run test:unit")


def test_package_mirror_lines_use_agent_writable_home(monkeypatch):
    monkeypatch.delenv("SWE_CONFIGURE_PACKAGE_MIRROR", raising=False)

    combined = "\n".join(
        [
            _package_mirror_lines("python"),
            _package_mirror_lines("ts"),
            _package_mirror_lines("go"),
            _package_mirror_lines("rust"),
        ]
    )

    assert "/root" not in combined
    assert "${HOME:-/home/agent}" in combined


def test_package_mirror_lines_configures_writable_go_cache(monkeypatch):
    monkeypatch.delenv("SWE_CONFIGURE_PACKAGE_MIRROR", raising=False)

    go = _package_mirror_lines("go")

    assert "${HOME:-/home/agent}" in go
    assert "GOPATH=" in go
    assert "GOCACHE=" in go
    assert "GOMODCACHE=" in go
    assert "mkdir -p" in go


def test_package_mirror_lines_keeps_go_checksum_db_enabled_by_default(monkeypatch):
    monkeypatch.delenv("SWE_CONFIGURE_PACKAGE_MIRROR", raising=False)
    monkeypatch.delenv("SWE_GOSUMDB", raising=False)
    monkeypatch.delenv("REWARD_GOSUMDB", raising=False)

    go = _package_mirror_lines("go")

    assert "GOSUMDB=off" not in go
    assert "GOSUMDB=sum.golang.google.cn" in go


def test_package_mirror_lines_can_be_disabled(monkeypatch):
    monkeypatch.setenv("SWE_CONFIGURE_PACKAGE_MIRROR", "0")

    assert _package_mirror_lines("python") == ""


def test_testbed_conda_activation_does_not_shadow_active_env():
    script = _testbed_conda_activation_script()

    assert "export PATH=/opt/miniconda3/bin:$PATH" in script
    assert script.index('if [ "$_SLIME_TESTBED_ACTIVE" != "1" ]') < script.index(
        "export PATH=/opt/miniconda3/bin:$PATH"
    )


def test_testbed_conda_activation_recovers_from_swerex_python_fallback():
    script = _testbed_conda_activation_script()

    assert "/nix/swerex/venv/bin/python" in script
    assert "export PATH=/usr/local/bin:$PATH" in script
    assert script.index("/nix/swerex/venv/bin/python") < script.index("export PATH=/usr/local/bin:$PATH")


def test_swebench_metadata_compat_commands_scope_legacy_sphinx_only():
    cmd = sandbox_mod._swebench_metadata_compat_commands({"repo": "sphinx-doc/sphinx", "version": "4.3"})

    assert "conda activate testbed" in cmd
    assert "# [swe-mirror] python: configure pip mirror" in cmd
    assert "setuptools<58" in cmd
    assert "packaging<22" in cmd
    assert sandbox_mod._swebench_metadata_compat_commands({"repo": "django/django", "version": "4.2"}) == ""
    assert sandbox_mod._swebench_metadata_compat_commands({"repo": "sphinx-doc/sphinx", "version": "5.0"}) == ""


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

    async def read_file(self, path, user=None):
        body, _user = self.files.get(path, ("", user))
        return body

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None


@pytest.mark.anyio
async def test_install_ags_cos_toolchain_does_not_require_system_xz():
    sb = FakeSandbox()

    await install_ags_cos_toolchain(sb)

    [install_call] = sb.exec_calls
    cmd = install_call["cmd"]
    assert "tar -xJf" not in cmd
    assert "(command -v python3" not in cmd
    assert "if command -v python3" in cmd
    assert "import lzma" in cmd
    assert "tarfile.open" in cmd
    assert "node --version && npm --version && claude --version" in cmd


@pytest.mark.anyio
async def test_spawn_claude_code_exports_sandbox_stability_env(monkeypatch):
    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(sandbox_mod.asyncio, "sleep", no_sleep)
    monkeypatch.delenv("SWE_CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS", raising=False)
    monkeypatch.setenv("SWE_CLAUDE_CODE_MAX_RETRIES", "2")
    monkeypatch.setenv("SWE_MAX_THINKING_TOKENS", "4096")

    sb = FakeSandbox()
    result = await _spawn_claude_code(
        sb,
        workdir="/testbed",
        session_id="session-1",
        adapter_url="http://adapter",
        prompt="fix it",
        time_budget_sec=60,
    )

    assert result.exit_code == 0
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
async def test_spawn_claude_code_polls_done_marker_every_15s(monkeypatch):
    sleeps = []

    async def record_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(sandbox_mod.asyncio, "sleep", record_sleep)
    monkeypatch.setattr(sandbox_mod, "SWE_CAGENT_DONE_POLL_SEC", 15)

    sb = FakeSandbox()
    result = await _spawn_claude_code(
        sb,
        workdir="/testbed",
        session_id="session-1",
        adapter_url="http://adapter",
        prompt="fix it",
        time_budget_sec=60,
    )

    assert result.exit_code == 0
    assert sleeps == [15]


@pytest.mark.anyio
async def test_spawn_claude_code_returns_trajectory_without_logging(monkeypatch):
    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(sandbox_mod.asyncio, "sleep", no_sleep)

    sb = FakeSandbox()
    sb.files["/testbed/claude_code_trajectory.jsonl"] = ('{"type":"result","subtype":"error"}\n', "agent")

    result = await _spawn_claude_code(
        sb,
        workdir="/testbed",
        session_id="session-1",
        adapter_url="http://adapter",
        prompt="fix it",
        time_budget_sec=60,
    )

    assert result.exit_code == 0
    assert result.trajectory_path == "/testbed/claude_code_trajectory.jsonl"
    assert result.trajectory_jsonl == '{"type":"result","subtype":"error"}\n'


@pytest.mark.anyio
async def test_initialize_swe_workspace_records_pip_pre_commands_timeline(tmp_path, monkeypatch):
    monkeypatch.setenv("SWE_ROLLOUT_TIMELINE", "1")
    timeline.configure(tmp_path)
    try:
        sb = FakeSandbox()
        initialized = await initialize_swe_workspace(
            sb,
            workdir="/testbed",
            pre_commands="python -m pip install -e .",
            timeline_session_id="session-1",
            instance_id="django__django-1",
        )

        assert initialized is True
        [path] = list(tmp_path.glob("*.jsonl"))
        events = [json.loads(line) for line in path.read_text().splitlines()]
        by_name = {event["event"]: event for event in events}
        assert "workspace_init_start" in by_name
        assert by_name["workspace_pre_commands_start"]["contains_pip"] is True
        assert by_name["workspace_pre_commands_end"]["contains_pip"] is True
        assert by_name["workspace_init_end"]["initialized"] is True
    finally:
        timeline.configure(None)


@pytest.mark.anyio
async def test_initialize_swe_workspace_pins_legacy_sphinx_toolchain_before_pre_commands(monkeypatch):
    sb = FakeSandbox()
    events = []

    async def fake_ensure_agent_user(_sb, workdir):
        events.append(("ensure", workdir))

    async def fake_pre(_sb, workdir, pre):
        events.append(("pre", workdir, pre))

    monkeypatch.setattr(sandbox_mod, "ensure_agent_user", fake_ensure_agent_user)
    monkeypatch.setattr(sandbox_mod, "apply_pre_commands", fake_pre)

    initialized = await initialize_swe_workspace(
        sb,
        workdir="/testbed",
        pre_commands="python -m pip install -e .",
        swebench={"repo": "sphinx-doc/sphinx", "version": "4.3"},
    )

    assert initialized is True
    assert events[0] == ("ensure", "/testbed")
    assert events[1][0] == "pre"
    assert "setuptools<58" in events[1][2]
    assert "packaging<22" in events[1][2]
    assert events[2] == ("pre", "/testbed", "python -m pip install -e .")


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
async def test_evaluate_with_details_exposes_swebench_grade(monkeypatch):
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
                return 1, "test_issue_11617 ok\ntest_point3D ok\n", ""
            return 0, "", ""

    sb = ParserSandbox()
    monkeypatch.setattr(sandbox_mod, "make_sandbox", lambda _image: sb)

    reward, solved, applied, details = await evaluate_with_details(
        image="image",
        workdir="/testbed",
        diff_text="diff --git a/f.py b/f.py\n+fix\n",
        eval_cmd="bin/test -C --verbose sympy/geometry/tests/test_point.py",
        swebench={
            "repo": "sympy/sympy",
            "instance_id": "sympy__sympy-11618",
            "fail_to_pass": ["test_issue_11617"],
            "pass_to_pass": ["test_point3D"],
        },
    )

    assert applied is True
    assert solved is True
    assert reward == 1.0
    assert details["swebench_grade"]["reward_tests_status"]["FAIL_TO_PASS"]["success"] == ["test_issue_11617"]
    assert details["swebench_grade"]["reward_tests_status"]["PASS_TO_PASS"]["success"] == ["test_point3D"]


@pytest.mark.anyio
async def test_evaluate_with_details_prefers_official_eval_parser(monkeypatch):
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
                    "tests/test_reconcile.py::test_existing PASSED [ 50%]\n"
                    "tests/test_reconcile.py::test_fix PASSED [100%]\n",
                    "",
                )
            return 0, "", ""

    sb = ParserSandbox()
    monkeypatch.setattr(sandbox_mod, "make_sandbox", lambda _image: sb)

    reward, solved, applied, details = await evaluate_with_details(
        image="image",
        workdir="/testbed",
        diff_text="diff --git a/f.py b/f.py\n+fix\n",
        eval_cmd="python -m pytest -vv tests/test_reconcile.py",
        swebench={
            "repo": "qontract-reconcile",
            "instance_id": "qontract-reconcile_pr1",
            "fail_to_pass": ["tests/test_reconcile.py::test_fix"],
            "pass_to_pass": ["tests/test_reconcile.py::test_existing"],
        },
        official_eval={"log_parser": "parse_log_pytest"},
    )

    assert applied is True
    assert solved is True
    assert reward == 1.0
    assert details["swebench_grade"]["parser"] == "parse_log_pytest"
    assert "parser_error" not in details["swebench_grade"]


def test_parse_error2task_reward_marker_uses_last_reward_json():
    stdout = (
        'SLIME_ERROR2TASK_REWARD_JSON={"overall": 0.25, "test_pass_rate": 0.25}\n'
        'noise\n'
        'SLIME_ERROR2TASK_REWARD_JSON={"overall": 0.5, "test_pass_rate": 0.5, "passed": 3}\n'
    )

    reward, solved, grade = sandbox_mod.parse_error2task_reward_marker(stdout, "")

    assert reward == 0.5
    assert solved is False
    assert grade["reward"] == 0.5
    assert grade["reward_json"]["passed"] == 3


@pytest.mark.anyio
async def test_evaluate_with_details_uses_error2task_reward_marker(monkeypatch):
    class Error2TaskSandbox(FakeSandbox):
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
                    'SLIME_ERROR2TASK_REWARD_JSON={"overall": 0.5, "test_pass_rate": 0.5, "passed": 3}\n',
                    "",
                )
            return 0, "", ""

    sb = Error2TaskSandbox()
    monkeypatch.setattr(sandbox_mod, "make_sandbox", lambda _image: sb)

    reward, solved, applied, details = await evaluate_with_details(
        image="image",
        workdir="/workspace",
        diff_text="diff --git a/f.py b/f.py\n+fix\n",
        eval_cmd="pytest",
        error2task={"reward_backend": "error2task"},
    )

    assert applied is True
    assert solved is False
    assert reward == 0.5
    assert details["error2task_grade"]["reward"] == 0.5
    assert details["error2task_grade"]["reward_json"]["passed"] == 3


@pytest.mark.anyio
async def test_evaluate_with_details_forwards_eval_run_user(monkeypatch):
    sb = FakeSandbox()
    monkeypatch.setattr(sandbox_mod, "make_sandbox", lambda _image: sb)

    await evaluate_with_details(
        image="image",
        workdir="/workspace",
        diff_text="diff --git a/f.py b/f.py\n+fix\n",
        eval_cmd="pytest",
        run_user="root",
    )

    eval_execs = [call for call in sb.exec_calls if call["cmd"] == f"bash {sandbox_mod._EVAL}"]
    assert eval_execs
    assert eval_execs[-1]["user"] == "root"


@pytest.mark.anyio
async def test_run_eval_cmd_prepares_writable_python_install_targets_for_agent():
    sb = FakeSandbox()

    await sandbox_mod._run_eval_cmd(
        sb,
        workdir="/workspace/repo",
        cmd="python -m pytest",
        timeout=60,
        language="python",
        run_user="agent",
    )

    prepare_calls = [call for call in sb.exec_calls if "/usr/local/lib" in call["cmd"]]
    assert prepare_calls
    assert prepare_calls[0]["user"] == "root"
    assert prepare_calls[0]["check"] is False
    assert "exports" in prepare_calls[0]["cmd"]
    assert "site-packages" in prepare_calls[0]["cmd"]
    assert "dist-packages" in prepare_calls[0]["cmd"]
    eval_call = next(call for call in sb.exec_calls if call["cmd"] == f"bash {sandbox_mod._EVAL}")
    assert sb.exec_calls.index(prepare_calls[0]) < sb.exec_calls.index(eval_call)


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
