"""Coding-agent sandbox helpers.

The provider-agnostic sandbox contract and E2B backend live in
``slime.agent.sandbox``. This module keeps the coding-agent/SWE-specific
bootstrap, Claude Code runner, diff capture, and fresh-sandbox evaluator.
"""

from __future__ import annotations

import asyncio
import json
import logging
import lzma
import os
import shlex
import shutil
import tempfile
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from examples.coding_agent_rl.swebench_eval import grade_official_eval, grade_swebench_eval
from slime.agent import timeline
from slime.agent.sandbox import AGSSandbox, Sandbox, make_sandbox

logger = logging.getLogger(__name__)

# Paths inside the sandbox (avoid clashes with image-shipped paths).
_PATCH = "/workspace/__cagent_patch__.diff"
_PRE = "/workspace/__cagent_pre__.sh"
_EVAL = "/workspace/__cagent_eval__.sh"
_SWEPRO_DIR = "/workspace/swepro_eval"

SWE_HOST_NODE_TARBALL = Path(
    os.environ.get(
        "SWE_HOST_NODE_TARBALL",
        "/path/to/node-v22.20.0-linux-x64.tar.xz",
    )
)
SWE_HOST_CC_TARBALL = Path(
    os.environ.get(
        "SWE_HOST_CC_TARBALL",
        "/path/to/anthropic-ai-claude-code.tgz",
    )
)
SWE_BOOT_CONCURRENCY = int(os.environ.get("SWE_BOOT_CONCURRENCY", "16"))
SWE_BOOT_RETRIES = int(os.environ.get("SWE_BOOT_RETRIES", "2"))
SWE_TOOLCHAIN_INSTALL_MODE = os.environ.get("SWE_TOOLCHAIN_INSTALL_MODE", "auto").strip().lower()
SWE_AGS_COS_MOUNT = os.environ.get("SWE_AGS_COS_MOUNT", "/mnt/code_agent")
SWE_AGS_NODE_PACKAGE = os.environ.get("SWE_AGS_NODE_PACKAGE", "node-v20.18.1-linux-x64.tar.xz")
SWE_AGS_CC_PREFIX_PACKAGE = os.environ.get("SWE_AGS_CC_PREFIX_PACKAGE", "cc-prefix-2.1.104-linux-x64.tar.gz")
SWE_AGS_NODE_DIR = os.environ.get("SWE_AGS_NODE_DIR", "/opt/node-cos")
SWE_AGS_CC_DIR = os.environ.get("SWE_AGS_CC_DIR", "/opt/cc-cos")
SWE_AGS_TCP_SLOW_START_AFTER_IDLE = os.environ.get("SWE_AGS_TCP_SLOW_START_AFTER_IDLE", "0").strip()
SWE_CC_MODEL = os.environ.get("SWE_CC_MODEL", "slime-actor")
SWE_CAGENT_DONE_POLL_SEC = max(1, int(os.environ.get("SWE_CAGENT_DONE_POLL_SEC", "15")))
CLAUDE_CODE_ENV_DEFAULTS = {
    "CLAUDE_CODE_SKIP_PROMPT_HISTORY": "1",
    "CLAUDE_CODE_DISABLE_TERMINAL_TITLE": "1",
    "CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING": "1",
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "32768",
    "BASH_DEFAULT_TIMEOUT_MS": "300000",
    "BASH_MAX_TIMEOUT_MS": "900000",
    "BASH_MAX_OUTPUT_LENGTH": "131072",
    "CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS": "0",
}
CLAUDE_CODE_ENV_PASSTHROUGH = (
    "API_TIMEOUT_MS",
    "CLAUDE_CODE_AUTO_COMPACT_WINDOW",
    "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE",
    "CLAUDE_CODE_DISABLE_THINKING",
    "CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS",
    "CLAUDE_CODE_MAX_RETRIES",
    "TASK_MAX_OUTPUT_LENGTH",
    "MAX_MCP_OUTPUT_TOKENS",
    "MAX_THINKING_TOKENS",
    "ANTHROPIC_CUSTOM_HEADERS",
    "CLAUDE_CODE_ENABLE_TELEMETRY",
    "CLAUDE_CODE_ENHANCED_TELEMETRY_BETA",
    "ENABLE_ENHANCED_TELEMETRY_BETA",
    "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS",
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
    "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT",
    "OTEL_EXPORTER_OTLP_LOGS_ENDPOINT",
    "OTEL_EXPORTER_OTLP_PROTOCOL",
    "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL",
    "OTEL_EXPORTER_OTLP_METRICS_PROTOCOL",
    "OTEL_EXPORTER_OTLP_LOGS_PROTOCOL",
    "OTEL_EXPORTER_OTLP_HEADERS",
    "OTEL_SERVICE_NAME",
    "OTEL_RESOURCE_ATTRIBUTES",
    "OTEL_TRACES_EXPORTER",
    "OTEL_METRICS_EXPORTER",
    "OTEL_LOGS_EXPORTER",
    "OTEL_TRACES_EXPORT_INTERVAL",
    "OTEL_METRIC_EXPORT_INTERVAL",
    "OTEL_LOGS_EXPORT_INTERVAL",
    "OTEL_LOG_TOOL_DETAILS",
    "OTEL_LOG_TOOL_CONTENT",
    "OTEL_LOG_USER_PROMPTS",
)
CC_PROMPT = os.environ.get(
    "SWE_CC_PROMPT",
    "Read PROBLEM_STATEMENT.md in the current directory and resolve the issue. "
    "Edit source files only (do NOT touch tests). After editing, run the relevant "
    "tests to verify your fix passes. Do NOT modify PROBLEM_STATEMENT.md and do "
    "NOT commit. When finished, print a one-line summary and exit.",
)


@dataclass(frozen=True)
class ClaudeRunResult:
    exit_code: int
    trajectory_path: str
    trajectory_jsonl: str = ""
    prompt: str = ""

    def __int__(self) -> int:
        return self.exit_code

    def __eq__(self, other: object) -> bool:
        if isinstance(other, int):
            return self.exit_code == other
        return super().__eq__(other)


def _testbed_conda_activation_script() -> str:
    """Activate the SWE-bench testbed env inside AGS/SWE-ReX shell commands.

    SWE-ReX commands inherit its own runtime PATH, so plain ``python`` can
    resolve to ``/nix/swerex/venv/bin/python`` unless the task env is sourced
    explicitly. The fallback only prepends miniconda base when the testbed env
    is absent; doing it after a successful activation would shadow testbed.
    """
    return (
        "# --- Activate SWE-bench conda env ---\n"
        "set +u\n"
        "_SLIME_TESTBED_ACTIVE=0\n"
        "if [ -f /opt/miniconda3/bin/activate ] "
        "&& [ -d /opt/miniconda3/envs/testbed ]; then\n"
        "    if source /opt/miniconda3/bin/activate 2>/dev/null "
        "&& conda activate testbed 2>/dev/null; then\n"
        "        _SLIME_TESTBED_ACTIVE=1\n"
        "    fi\n"
        "fi\n"
        'if [ "$_SLIME_TESTBED_ACTIVE" != "1" ] '
        "&& [ -d /opt/miniconda3/bin ]; then\n"
        "    export PATH=/opt/miniconda3/bin:$PATH\n"
        "fi\n"
        'if [ "$_SLIME_TESTBED_ACTIVE" != "1" ] '
        "&& [ \"$(command -v python 2>/dev/null || true)\" = /nix/swerex/venv/bin/python ] "
        "&& [ -x /usr/local/bin/python ]; then\n"
        "    export PATH=/usr/local/bin:$PATH\n"
        "fi\n"
    )


def _env_value(primary: str, fallback: str, default: str) -> str:
    return os.environ.get(primary) or os.environ.get(fallback) or default


def _mirror_home_lines() -> str:
    return (
        '_SLIME_MIRROR_HOME="${HOME:-/home/agent}"\n'
        'if ! [ -w "$_SLIME_MIRROR_HOME" ]; then\n'
        "    _SLIME_MIRROR_HOME=/home/agent\n"
        "fi\n"
        'export HOME="$_SLIME_MIRROR_HOME"\n'
    )


def _git_identity_lines() -> str:
    return (
        "export GIT_CONFIG_GLOBAL=/tmp/slime-gitconfig\n"
        "if command -v git >/dev/null 2>&1; then\n"
        "    touch \"$GIT_CONFIG_GLOBAL\" || true\n"
        "    chmod a+rw \"$GIT_CONFIG_GLOBAL\" || true\n"
        "    git config --global user.email slime-eval@example.com || true\n"
        "    git config --global user.name slime-eval || true\n"
        "fi\n"
    )


def _xdg_user_dirs_lines(language: str = "") -> str:
    lang = (language or "").strip().lower()
    if lang not in {"", "python"}:
        return ""
    return (
        "# [swe-xdg] prepare Linux user-dirs for desktop-adjacent Python tests\n"
        '_SLIME_XDG_HOME="${HOME:-/home/agent}"\n'
        'mkdir -p "$_SLIME_XDG_HOME/.config" "$_SLIME_XDG_HOME/Pictures" || true\n'
        'if ! [ -f "$_SLIME_XDG_HOME/.config/user-dirs.dirs" ]; then\n'
        "    printf '%s\\n' 'XDG_PICTURES_DIR=\"$HOME/Pictures\"' > \"$_SLIME_XDG_HOME/.config/user-dirs.dirs\" || true\n"
        "fi\n"
        'chmod -R a+rwX "$_SLIME_XDG_HOME/.config" "$_SLIME_XDG_HOME/Pictures" || true\n'
    )


def _package_mirror_lines(language: str = "") -> str:
    enabled = (
        _env_value(
            "SWE_CONFIGURE_PACKAGE_MIRROR",
            "REWARD_CONFIGURE_PIP_MIRROR",
            "1",
        )
        .strip()
        .lower()
    )
    if enabled in {"0", "false", "no", "off"}:
        return ""

    lang = (language or "").strip().lower()
    if lang in {"", "python"}:
        index_url = shlex.quote(
            _env_value("SWE_PIP_INDEX_URL", "REWARD_PIP_INDEX_URL", "https://mirrors.tencent.com/pypi/simple")
        )
        trusted_host = shlex.quote(
            _env_value("SWE_PIP_TRUSTED_HOST", "REWARD_PIP_TRUSTED_HOST", "mirrors.tencent.com")
        )
        timeout = shlex.quote(_env_value("SWE_PIP_TIMEOUT", "REWARD_PIP_TIMEOUT", "120"))
        return (
            "# [swe-mirror] python: configure pip mirror\n"
            f"{_mirror_home_lines()}"
            "export XDG_CACHE_HOME=/tmp/slime-cache\n"
            "export PLAYWRIGHT_BROWSERS_PATH=/tmp/slime-cache/ms-playwright\n"
            "mkdir -p /tmp/slime-cache /tmp/slime-cache/ms-playwright || true\n"
            "chmod -R a+rwX /tmp/slime-cache || true\n"
            "if command -v python >/dev/null 2>&1; then\n"
            '    mkdir -p "$_SLIME_MIRROR_HOME/.config/pip" || true\n'
            f"    python -m pip config set global.index-url {index_url} || true\n"
            f"    python -m pip config set global.trusted-host {trusted_host} || true\n"
            f"    python -m pip config set global.timeout {timeout} || true\n"
            f"    export PIP_INDEX_URL={index_url}\n"
            f"    export PIP_TRUSTED_HOST={trusted_host}\n"
            f"    export PIP_DEFAULT_TIMEOUT={timeout}\n"
            "    python -m pip config list || true\n"
            "else\n"
            "    echo '[swe-mirror] python not on PATH; skipping pip mirror'\n"
            "fi\n"
        )

    if lang in {"js", "ts", "javascript", "typescript", "node"}:
        registry = shlex.quote(
            _env_value("SWE_NPM_REGISTRY", "REWARD_NPM_REGISTRY", "https://mirrors.tencent.com/npm/")
        )
        return (
            "# [swe-mirror] js/ts: configure npm/yarn/pnpm registry\n"
            "export HOME=/tmp/slime-home\n"
            "export _SLIME_MIRROR_HOME=/tmp/slime-home\n"
            "export NPM_CONFIG_CACHE=/tmp/slime-npm-cache\n"
            "export npm_config_cache=/tmp/slime-npm-cache\n"
            "export NPM_CONFIG_USERCONFIG=/tmp/slime-home/.npmrc\n"
            "export npm_config_userconfig=/tmp/slime-home/.npmrc\n"
            "export NPM_CONFIG_UNSAFE_PERM=true\n"
            "export npm_config_unsafe_perm=true\n"
            "export TMPDIR=/tmp/slime-node-tmp\n"
            "export XDG_CONFIG_HOME=/tmp/slime-config\n"
            "export XDG_CACHE_HOME=/tmp/slime-cache\n"
            "export PLAYWRIGHT_BROWSERS_PATH=/tmp/slime-cache/ms-playwright\n"
            "export BABEL_CACHE_PATH=/tmp/slime-cache/babel-register.json\n"
            "mkdir -p /tmp/slime-home /tmp/slime-node-tmp /tmp/slime-npm-cache /tmp/slime-config /tmp/slime-cache /tmp/slime-cache/ms-playwright || true\n"
            "chmod -R a+rwX /tmp/slime-home /tmp/slime-node-tmp /tmp/slime-npm-cache /tmp/slime-config /tmp/slime-cache /tmp/slime-cache/ms-playwright || true\n"
            f"export NPM_CONFIG_REGISTRY={registry}\n"
            f"printf 'registry=%s\\n' {registry} > \"$_SLIME_MIRROR_HOME/.npmrc\" || true\n"
            "if command -v npm >/dev/null 2>&1; then\n"
            f"    npm config set registry {registry} || true\n"
            "fi\n"
            "if command -v yarn >/dev/null 2>&1; then\n"
            f"    yarn config set registry {registry} || true\n"
            "fi\n"
            "if command -v pnpm >/dev/null 2>&1; then\n"
            f"    pnpm config set registry {registry} || true\n"
            "fi\n"
            "chmod -R a+rwX /tmp/slime-home /tmp/slime-node-tmp /tmp/slime-npm-cache /tmp/slime-config /tmp/slime-cache || true\n"
        )

    if lang == "go":
        proxy = shlex.quote(_env_value("SWE_GOPROXY", "REWARD_GOPROXY", "https://mirrors.tencent.com/go/,direct"))
        sumdb = shlex.quote(_env_value("SWE_GOSUMDB", "REWARD_GOSUMDB", "sum.golang.google.cn"))
        return (
            "# [swe-mirror] go: configure GOPROXY/GOSUMDB\n"
            f"{_mirror_home_lines()}"
            'export GOPATH="${GOPATH:-$_SLIME_MIRROR_HOME/go}"\n'
            'export GOCACHE="${GOCACHE:-$_SLIME_MIRROR_HOME/.cache/go-build}"\n'
            'export GOMODCACHE="${GOMODCACHE:-$GOPATH/pkg/mod}"\n'
            'mkdir -p "$GOPATH" "$GOCACHE" "$GOMODCACHE" || true\n'
            f"export GOPROXY={proxy}\n"
            f"export GOSUMDB={sumdb}\n"
            "if command -v go >/dev/null 2>&1; then\n"
            "    go env -w GOPATH=$GOPATH GOCACHE=$GOCACHE GOMODCACHE=$GOMODCACHE GOPROXY=$GOPROXY GOSUMDB=$GOSUMDB || true\n"
            "fi\n"
        )

    if lang == "rust":
        registry = _env_value(
            "SWE_CARGO_REGISTRY", "REWARD_CARGO_REGISTRY", "https://mirrors.tencent.com/crates.io-index"
        )
        if '"' in registry:
            raise ValueError(f"SWE_CARGO_REGISTRY contains a double quote, refusing: {registry!r}")
        return (
            "# [swe-mirror] rust: configure cargo crates.io mirror\n"
            f"{_mirror_home_lines()}"
            'mkdir -p "$_SLIME_MIRROR_HOME/.cargo" || true\n'
            'cat > "$_SLIME_MIRROR_HOME/.cargo/config.toml" <<\'__SLIME_CARGO_EOF__\' || true\n'
            "[source.crates-io]\n"
            'replace-with = "tencent"\n'
            "\n"
            "[source.tencent]\n"
            f'registry = "{registry}"\n'
            "__SLIME_CARGO_EOF__\n"
        )

    return f"# [swe-mirror] no package mirror config for language={lang!r} (skipped)\n"


def _playwright_browser_setup_lines(language: str = "") -> str:
    lang = (language or "").strip().lower()
    if lang in {"", "python"}:
        return (
            "# [swe-playwright] prepare writable browser cache when playwright is installed\n"
            "export XDG_CACHE_HOME=/tmp/slime-cache\n"
            "export PLAYWRIGHT_BROWSERS_PATH=/tmp/slime-cache/ms-playwright\n"
            "mkdir -p /tmp/slime-cache/ms-playwright || true\n"
            "chmod -R a+rwX /tmp/slime-cache /tmp/slime-cache/ms-playwright || true\n"
            "if command -v python >/dev/null 2>&1 "
            "&& python -c \"import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('playwright') else 1)\" "
            ">/dev/null 2>&1; then\n"
            "    python -m playwright install chromium || true\n"
            "    chmod -R a+rwX /tmp/slime-cache /tmp/slime-cache/ms-playwright || true\n"
            "fi\n"
        )
    if lang in {"js", "ts", "javascript", "typescript", "node"}:
        return (
            "# [swe-playwright] prepare writable browser cache when playwright is installed\n"
            "export PLAYWRIGHT_BROWSERS_PATH=/tmp/slime-cache/ms-playwright\n"
            "mkdir -p /tmp/slime-cache/ms-playwright || true\n"
            "chmod -R a+rwX /tmp/slime-cache /tmp/slime-cache/ms-playwright || true\n"
            "if [ -d node_modules/playwright ] || [ -d node_modules/playwright-chromium ] "
            "|| [ -d node_modules/@playwright/test ]; then\n"
            "    npx --no-install playwright install chromium || true\n"
            "    chmod -R a+rwX /tmp/slime-cache /tmp/slime-cache/ms-playwright || true\n"
            "fi\n"
        )
    return ""


def _eval_cmd_script_body(workdir: str, cmd: str, language: str = "") -> str:
    return (
        "set -e\n"
        f"cd {shlex.quote(workdir)}\n"
        f"{_testbed_conda_activation_script()}"
        f"{_package_mirror_lines(language)}"
        f"{_xdg_user_dirs_lines(language)}"
        f"{_git_identity_lines()}"
        f"{_playwright_browser_setup_lines(language)}"
        f"{cmd}\n"
    )


def _swebench_metadata_compat_commands(swebench: dict | None) -> str:
    if not swebench:
        return ""
    repo = str(swebench.get("repo") or "").strip()
    if repo != "sphinx-doc/sphinx":
        return ""

    version = str(swebench.get("version") or "").strip()
    if version:
        try:
            major = int(version.split(".", 1)[0])
        except ValueError:
            major = 0
        if major >= 5:
            return ""

    return (
        "# [swebench-compat] legacy sphinx metadata parser\n"
        f"{_testbed_conda_activation_script()}"
        f"{_package_mirror_lines('python')}"
        "python -m pip install 'pip<24' 'setuptools<58' 'packaging<22'\n"
    )


_BOOT_SEM: asyncio.Semaphore | None = None
_BOOT_SEM_LIMIT: int | None = None


def _boot_semaphore() -> asyncio.Semaphore:
    global _BOOT_SEM, _BOOT_SEM_LIMIT
    limit = max(1, int(SWE_BOOT_CONCURRENCY))
    if _BOOT_SEM is None or _BOOT_SEM_LIMIT != limit:
        _BOOT_SEM = asyncio.Semaphore(limit)
        _BOOT_SEM_LIMIT = limit
    return _BOOT_SEM


# ---------------------------------------------------------------------------
# Sandbox bootstrap (Node + Claude Code + agent user)
# ---------------------------------------------------------------------------
@asynccontextmanager
async def boot_agent_sandbox(
    image: str,
    *,
    timeline_session_id: str | None = None,
    instance_id: str = "",
) -> AsyncIterator[Sandbox]:
    """Boot a fresh sandbox and install the Claude Code toolchain.

    This is the provisioning wrapper for the work sandbox: create the sandbox
    from the dataset image, install Node + Claude Code, retry transient
    boot/install failures, and close the sandbox when the caller leaves the
    context.
    """
    boot_sem = _boot_semaphore()

    sb = None
    last_err: Exception | None = None
    for attempt in range(SWE_BOOT_RETRIES):
        cand = make_sandbox(image)
        try:
            async with boot_sem:
                timeline.record(
                    timeline_session_id,
                    "sandbox_enter_start",
                    instance_id=instance_id,
                    image=image,
                    attempt=attempt + 1,
                )
                await cand.__aenter__()
                sandbox_id = getattr(cand, "sandbox_id", "") or ""
                setattr(cand, "timeline_session_id", timeline_session_id or "")
                timeline.record(
                    timeline_session_id,
                    "sandbox_enter_end",
                    instance_id=instance_id,
                    image=image,
                    sandbox_id=sandbox_id,
                    attempt=attempt + 1,
                )
                try:
                    timeline.record(
                        timeline_session_id,
                        "sandbox_toolchain_install_start",
                        instance_id=instance_id,
                        image=image,
                        sandbox_id=sandbox_id,
                        install_mode=SWE_TOOLCHAIN_INSTALL_MODE,
                    )
                    await install_toolchain(cand)
                    timeline.record(
                        timeline_session_id,
                        "sandbox_toolchain_install_end",
                        instance_id=instance_id,
                        image=image,
                        sandbox_id=sandbox_id,
                        install_mode=SWE_TOOLCHAIN_INSTALL_MODE,
                    )
                except BaseException:
                    timeline.record(
                        timeline_session_id,
                        "sandbox_toolchain_install_error",
                        instance_id=instance_id,
                        image=image,
                        sandbox_id=sandbox_id,
                        install_mode=SWE_TOOLCHAIN_INSTALL_MODE,
                    )
                    await cand.__aexit__(None, None, None)
                    raise
            sb = cand
            break
        except Exception as e:
            last_err = e
            logger.warning(
                "[coding_agent_rl] provision attempt %d/%d failed: %s: %s",
                attempt + 1,
                SWE_BOOT_RETRIES,
                type(e).__name__,
                str(e)[:200],
            )
            await asyncio.sleep(1 + attempt)
    if sb is None:
        assert last_err is not None
        raise last_err
    try:
        yield sb
    finally:
        await sb.__aexit__(None, None, None)


async def install_toolchain(sb: Sandbox) -> None:
    """Install Node and Claude Code for the selected sandbox backend."""
    is_ags = isinstance(sb, AGSSandbox)
    if is_ags:
        await tune_ags_tcp_slow_start_after_idle(sb)

    if is_ags and SWE_TOOLCHAIN_INSTALL_MODE in {"auto", "cos"}:
        try:
            await install_ags_cos_toolchain(sb)
            return
        except Exception:
            if SWE_TOOLCHAIN_INSTALL_MODE == "cos":
                raise
            logger.warning("[coding_agent_rl] AGS COS toolchain install failed; falling back to host tarballs")

    if SWE_TOOLCHAIN_INSTALL_MODE == "image":
        await sb.exec("node --version && npm --version && claude --version", user="root", timeout=60, check=True)
        return
    await install_node22(sb, SWE_HOST_NODE_TARBALL)
    await install_claude_code(sb, SWE_HOST_CC_TARBALL)


async def tune_ags_tcp_slow_start_after_idle(sb: Sandbox) -> None:
    """Best-effort WAN upload tuning for AGS Claude Code traffic.

    Claude Code resends a large conversation body every turn. On long RTT
    paths, Linux's default tcp_slow_start_after_idle=1 can reset cwnd between
    turns and make each upload re-pay slow start. If the sandbox allows it,
    keep the warmed cwnd across idle gaps. Failure is non-fatal.
    """
    value = SWE_AGS_TCP_SLOW_START_AFTER_IDLE
    if value == "" or value.lower() in {"skip", "off", "false", "none"}:
        return
    quoted_value = shlex.quote(value)
    cmd = (
        "set +e; "
        f"sysctl -w net.ipv4.tcp_slow_start_after_idle={quoted_value} 2>/dev/null "
        f"|| echo {quoted_value} > /proc/sys/net/ipv4/tcp_slow_start_after_idle; "
        "echo -n 'tcp_slow_start_after_idle='; "
        "cat /proc/sys/net/ipv4/tcp_slow_start_after_idle 2>/dev/null "
        "|| echo '?'"
    )
    try:
        ec, out, err = await sb.exec(cmd, user="root", timeout=30, check=False)
        logger.info(
            "[coding_agent_rl] AGS tcp_slow_start_after_idle tune rc=%s stdout=%s stderr=%s",
            ec,
            out.strip()[-120:],
            err.strip()[-120:],
        )
    except Exception as e:
        logger.warning("[coding_agent_rl] AGS tcp_slow_start_after_idle tune failed: %s", e)


async def install_ags_cos_toolchain(sb: Sandbox) -> None:
    """Install Node + Claude Code from AGS mounted COS packages."""
    node_pkg = shlex.quote(f"{SWE_AGS_COS_MOUNT.rstrip('/')}/{SWE_AGS_NODE_PACKAGE}")
    cc_pkg = shlex.quote(f"{SWE_AGS_COS_MOUNT.rstrip('/')}/{SWE_AGS_CC_PREFIX_PACKAGE}")
    node_dir = shlex.quote(SWE_AGS_NODE_DIR)
    cc_dir = shlex.quote(SWE_AGS_CC_DIR)
    await sb.exec(
        "set -euxo pipefail && "
        f"test -r {node_pkg} && test -r {cc_pkg} && "
        f"rm -rf {node_dir} {cc_dir} && mkdir -p {node_dir} {cc_dir} && "
        "if command -v python3 >/dev/null 2>&1; then _SLIME_PY=python3; else _SLIME_PY=python; fi; "
        f"\"$_SLIME_PY\" - {node_pkg} {node_dir} <<'__SLIME_NODE_XZ_PY__'\n"
        "import lzma\n"
        "import os\n"
        "import sys\n"
        "import tarfile\n"
        "pkg, dst = sys.argv[1:3]\n"
        "base = os.path.abspath(dst)\n"
        "with lzma.open(pkg, 'rb') as raw:\n"
        "    with tarfile.open(fileobj=raw, mode='r:') as tar:\n"
        "        for member in tar.getmembers():\n"
        "            parts = member.name.split('/')\n"
        "            if len(parts) <= 1:\n"
        "                continue\n"
        "            member.name = '/'.join(parts[1:])\n"
        "            if not member.name:\n"
        "                continue\n"
        "            target = os.path.abspath(os.path.join(dst, member.name))\n"
        "            if target != base and not target.startswith(base + os.sep):\n"
        "                raise RuntimeError(f'unsafe tar member: {member.name}')\n"
        "            tar.extract(member, dst)\n"
        "__SLIME_NODE_XZ_PY__\n"
        f"tar -xzf {cc_pkg} -C {cc_dir} && "
        f"ln -sf {SWE_AGS_NODE_DIR}/bin/node /usr/local/bin/node && "
        f"ln -sf {SWE_AGS_NODE_DIR}/bin/npm /usr/local/bin/npm && "
        f"ln -sf {SWE_AGS_NODE_DIR}/bin/npx /usr/local/bin/npx && "
        f"ln -sf {SWE_AGS_CC_DIR}/bin/claude /usr/local/bin/claude && "
        "hash -r 2>/dev/null || true && node --version && npm --version && claude --version",
        user="root",
        timeout=180,
        check=True,
    )


async def install_node22(sb: Sandbox, host_tarball: Path) -> None:
    """Node 22 over the base image (Debian 12 ships 16; cli.js needs >= 20).
    Decompresses .xz on the host (cached) so sandboxes without xz-utils can
    still run plain `tar xf`. npm prefix=/usr/local required for sweap-images."""
    host_tarball = Path(host_tarball)
    if host_tarball.suffix == ".xz":
        plain = Path(tempfile.gettempdir()) / f"coding_agent_rl.{host_tarball.stem}.tar"
        if not plain.exists():
            tmp = plain.with_suffix(".tar.partial")
            with lzma.open(host_tarball, "rb") as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst)
            os.replace(tmp, plain)
        host_tarball = plain
    await sb.write_file("/tmp/node22.tar", host_tarball)
    await sb.exec(
        "set -e && mkdir -p /opt/node22 && "
        "tar xf /tmp/node22.tar -C /opt/node22 --strip-components=1 && "
        "ln -sf /opt/node22/bin/node /usr/local/bin/node && "
        "ln -sf /opt/node22/bin/npm  /usr/local/bin/npm && "
        "ln -sf /opt/node22/bin/npx  /usr/local/bin/npx && "
        "hash -r 2>/dev/null || true && node --version && npm --version",
        user="root",
        timeout=180,
        check=True,
    )


async def install_claude_code(sb: Sandbox, host_tarball: Path) -> None:
    await sb.write_file("/tmp/claude-code.tgz", host_tarball)
    await sb.exec(
        "npm install -g --prefix=/usr/local --no-audit --no-fund /tmp/claude-code.tgz "
        "&& ls -la /usr/local/bin/claude && /usr/local/bin/claude --version",
        user="root",
        timeout=300,
        check=True,
    )


async def ensure_agent_user(sb: Sandbox, workdir: str) -> None:
    """Create the unprivileged 'agent' user that owns workdir + can git diff.
    Settings file pre-acks bypass-permissions so claude-code starts headless."""
    await sb.exec(
        f"id agent >/dev/null 2>&1 || useradd -m -s /bin/bash agent && "
        f"chown -R agent:agent /home/agent {workdir} && "
        f"git config --system --add safe.directory '*' && id agent && "
        f"mkdir -p /home/agent/.claude && "
        f'echo \'{{"hasCompletedOnboarding": true, "bypassPermissionsModeAccepted": true}}\' '
        f"| tee /home/agent/.claude.json /home/agent/.claude/settings.json > /dev/null && "
        f"chown -R agent:agent /home/agent/.claude /home/agent/.claude.json",
        user="root",
        check=True,
        timeout=60,
    )


async def apply_before_repo_set_cmd(sb: Sandbox, workdir: str, swepro: dict) -> None:
    """Run swepro['before_repo_set_cmd'] in the sandbox if present (no-op if not)."""
    before = swepro.get("before_repo_set_cmd") if swepro else None
    if not before:
        return
    payload = f"set -e\ncd {workdir}\n{before}\n"
    await sb.exec(
        "mkdir -p /workspace/swepro_setup && chown agent:agent /workspace/swepro_setup", user="root", check=True
    )
    await sb.write_file("/workspace/swepro_setup/before.sh", payload, user="agent")
    await sb.exec("bash /workspace/swepro_setup/before.sh", user="agent", check=False, timeout=600)


async def initialize_swe_workspace(
    sb: Sandbox,
    *,
    workdir: str,
    swepro: dict | None = None,
    pre_commands: list[str] | str | None = None,
    swe_smith_bug_patch: str | None = None,
    swebench: dict | None = None,
    setup_swepro_assets: bool = False,
    timeline_session_id: str | None = None,
    instance_id: str = "",
    phase: str = "workspace",
) -> bool:
    """Initialize the SWE workspace baseline before agent or reward execution.

    For SWE-Smith rows the sandbox image starts from a clean repository, while
    the task expects a buggy repository. Apply the bug-introducing patch here so
    agent rollout and eval sandboxes share the same baseline.
    """
    sandbox_id = getattr(sb, "sandbox_id", "") or ""
    timeline.record(
        timeline_session_id,
        f"{phase}_init_start",
        instance_id=instance_id,
        sandbox_id=sandbox_id,
        workdir=workdir,
    )
    try:
        await ensure_agent_user(sb, workdir)
        compat_commands = _swebench_metadata_compat_commands(swebench)
        if compat_commands:
            timeline.record(
                timeline_session_id,
                f"{phase}_swebench_compat_start",
                instance_id=instance_id,
                sandbox_id=sandbox_id,
                repo=str(swebench.get("repo") or ""),
                version=str(swebench.get("version") or ""),
                contains_pip=True,
            )
            await apply_pre_commands(sb, workdir, compat_commands)
            timeline.record(
                timeline_session_id,
                f"{phase}_swebench_compat_end",
                instance_id=instance_id,
                sandbox_id=sandbox_id,
                repo=str(swebench.get("repo") or ""),
                version=str(swebench.get("version") or ""),
                contains_pip=True,
            )
        if swepro:
            if setup_swepro_assets:
                timeline.record(
                    timeline_session_id,
                    f"{phase}_swepro_assets_start",
                    instance_id=instance_id,
                    sandbox_id=sandbox_id,
                )
                await _setup_swepro_assets(sb, swepro)
                timeline.record(
                    timeline_session_id,
                    f"{phase}_swepro_assets_end",
                    instance_id=instance_id,
                    sandbox_id=sandbox_id,
                )
            if swepro.get("before_repo_set_cmd"):
                timeline.record(
                    timeline_session_id,
                    f"{phase}_before_repo_set_start",
                    instance_id=instance_id,
                    sandbox_id=sandbox_id,
                    contains_pip=_contains_pip_install(swepro.get("before_repo_set_cmd")),
                )
            await apply_before_repo_set_cmd(sb, workdir, swepro)
            if swepro.get("before_repo_set_cmd"):
                timeline.record(
                    timeline_session_id,
                    f"{phase}_before_repo_set_end",
                    instance_id=instance_id,
                    sandbox_id=sandbox_id,
                    contains_pip=_contains_pip_install(swepro.get("before_repo_set_cmd")),
                )
        if pre_commands:
            timeline.record(
                timeline_session_id,
                f"{phase}_pre_commands_start",
                instance_id=instance_id,
                sandbox_id=sandbox_id,
                contains_pip=_contains_pip_install(pre_commands),
            )
            await apply_pre_commands(sb, workdir, pre_commands)
            timeline.record(
                timeline_session_id,
                f"{phase}_pre_commands_end",
                instance_id=instance_id,
                sandbox_id=sandbox_id,
                contains_pip=_contains_pip_install(pre_commands),
            )
        if swe_smith_bug_patch:
            bug_applied = await _apply_diff(sb, workdir, swe_smith_bug_patch)
            if not bug_applied:
                logger.warning("[coding_agent_rl.initialize_swe_workspace] swe_smith_bug_patch did not apply")
                timeline.record(
                    timeline_session_id,
                    f"{phase}_init_end",
                    instance_id=instance_id,
                    sandbox_id=sandbox_id,
                    initialized=False,
                )
                return False
        timeline.record(
            timeline_session_id,
            f"{phase}_init_end",
            instance_id=instance_id,
            sandbox_id=sandbox_id,
            initialized=True,
        )
        return True
    except BaseException as e:
        timeline.record(
            timeline_session_id,
            f"{phase}_init_error",
            instance_id=instance_id,
            sandbox_id=sandbox_id,
            error_type=type(e).__name__,
        )
        raise


def _contains_pip_install(value: list[str] | str | None) -> bool:
    if not value:
        return False
    body = value if isinstance(value, str) else "\n".join(str(item) for item in value)
    normalized = body.lower()
    return "pip install" in normalized or "pip3 install" in normalized or "python -m pip" in normalized


# ---------------------------------------------------------------------------
# Agent run (workspace prep + claude-code spawn + done-marker poll)
# ---------------------------------------------------------------------------
async def run_claude_code(
    sb: Sandbox,
    *,
    workdir: str,
    session_id: str,
    adapter_url: str,
    time_budget_sec: int,
    problem_statement: str = "",
    swepro: dict | None = None,
    pre_commands: list[str] | str | None = None,
    swe_smith_bug_patch: str | None = None,
    swebench: dict | None = None,
    prompt: str | None = None,
    timeline_session_id: str | None = None,
    instance_id: str = "",
) -> ClaudeRunResult:
    """Prepare the SWE workspace, write PROBLEM_STATEMENT.md, then run CC."""
    effective_prompt = prompt or CC_PROMPT
    initialized = await initialize_swe_workspace(
        sb,
        workdir=workdir,
        swepro=swepro,
        pre_commands=pre_commands,
        swe_smith_bug_patch=swe_smith_bug_patch,
        swebench=swebench,
        timeline_session_id=timeline_session_id,
        instance_id=instance_id,
        phase="workspace",
    )
    if not initialized:
        return ClaudeRunResult(
            exit_code=125,
            trajectory_path=f"{workdir}/claude_code_trajectory.jsonl",
            trajectory_jsonl="",
            prompt=effective_prompt,
        )
    await sb.write_file(
        f"{workdir}/PROBLEM_STATEMENT.md",
        problem_statement or "",
        user="agent",
    )
    return await _spawn_claude_code(
        sb,
        workdir=workdir,
        session_id=session_id,
        adapter_url=adapter_url,
        prompt=effective_prompt,
        time_budget_sec=time_budget_sec,
    )


async def _spawn_claude_code(
    sb: Sandbox,
    *,
    workdir: str,
    session_id: str,
    adapter_url: str,
    prompt: str,
    time_budget_sec: int,
) -> ClaudeRunResult:
    """Spawn claude-code detached + poll a done-marker file.

    E2B's gateway resets HTTP/2 around 6.5 min, so we can't keep a long-lived
    foreground exec. The launcher writes the exit code into a marker file
    and we poll it every 15s via short RPCs (which also keeps the sandbox
    alive against idle GC)."""
    done = f"{workdir}/.cagent_done"
    launcher = f"{workdir}/.cagent_run.sh"
    traj = f"{workdir}/claude_code_trajectory.jsonl"

    launcher_body = (
        "#!/bin/bash\n"
        "set -o pipefail\n"
        f"cd {workdir}\n"
        "export HOME=/home/agent\n"
        f"{_testbed_conda_activation_script()}"
        f"/usr/local/bin/claude -p {json.dumps(prompt)} "
        f"--permission-mode bypassPermissions "
        f"--output-format stream-json --include-partial-messages "
        f"--include-hook-events --verbose "
        f"{os.environ.get('SWE_CLAUDE_EXTRA_ARGS', '').strip()} "
        f"2>&1 | tee {shlex.quote(traj)}\n"
        f"echo $? > {done}\n"
    )
    await sb.write_file(launcher, launcher_body, user="agent")
    await sb.exec(f"chmod +x {launcher}", user="agent", timeout=30)

    env = {
        "ANTHROPIC_BASE_URL": adapter_url,
        "ANTHROPIC_AUTH_TOKEN": session_id,
        "ANTHROPIC_MODEL": SWE_CC_MODEL,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": SWE_CC_MODEL,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": SWE_CC_MODEL,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": SWE_CC_MODEL,
        "CLAUDE_CODE_SUBAGENT_MODEL": SWE_CC_MODEL,
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
        "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
        "IS_SANDBOX": "1",
    }
    for key, default in CLAUDE_CODE_ENV_DEFAULTS.items():
        env[key] = os.environ.get(f"SWE_{key}") or os.environ.get(key) or default
    for key in CLAUDE_CODE_ENV_PASSTHROUGH:
        val = os.environ.get(f"SWE_{key}") or os.environ.get(key)
        if val:
            env[key] = val
    env_keys = ",".join(env.keys())
    await sb.exec(
        f"runuser -u agent --whitelist-environment={env_keys}"
        f" -- bash -c 'setsid {launcher} < /dev/null > /dev/null 2>&1 &'",
        user="root",
        env=env,
        timeout=30,
        check=True,
    )

    deadline = time.time() + time_budget_sec
    exit_code = -2  # convention: -2 = budget exceeded
    while time.time() < deadline:
        await asyncio.sleep(SWE_CAGENT_DONE_POLL_SEC)
        ec, out, _ = await sb.exec(
            f"test -f {done} && cat {done}",
            user="agent",
            timeout=15,
            check=False,
        )
        if ec == 0:
            try:
                exit_code = int((out or "").strip() or "-1")
            except ValueError:
                exit_code = -1
            break
    trajectory_jsonl = await sb.read_file(traj, user="agent")
    return ClaudeRunResult(
        exit_code=exit_code,
        trajectory_path=traj,
        trajectory_jsonl=trajectory_jsonl,
        prompt=prompt,
    )


async def git_diff(sb: Sandbox, workdir: str) -> str:
    cmd = (
        f"cd {workdir} && git add -N . && "
        f"git diff --binary -- . ':(exclude)PROBLEM_STATEMENT.md' "
        f"':(exclude)claude_code_trajectory.jsonl' "
        f"':(exclude).cagent_done' ':(exclude).cagent_run.sh'"
    )
    _, out, _ = await sb.exec(cmd, user="agent", timeout=120)
    return out


# ---------------------------------------------------------------------------
# Eval (fresh sandbox, apply diff, run dataset tests)
# ---------------------------------------------------------------------------
async def evaluate(
    *,
    image: str,
    workdir: str,
    diff_text: str,
    swepro: dict | None = None,
    eval_cmd: str | None = None,
    pre_commands: list[str] | str | None = None,
    swe_smith_bug_patch: str | None = None,
    swebench: dict | None = None,
    official_eval: dict | None = None,
    error2task: dict | None = None,
    language: str = "",
    run_user: str = "agent",
    timeout_sec: int = 600,
    timeline_session_id: str | None = None,
    instance_id: str = "",
) -> tuple[float, bool, bool]:
    reward, solved, applied_cleanly, _details = await evaluate_with_details(
        image=image,
        workdir=workdir,
        diff_text=diff_text,
        swepro=swepro,
        eval_cmd=eval_cmd,
        pre_commands=pre_commands,
        swe_smith_bug_patch=swe_smith_bug_patch,
        swebench=swebench,
        official_eval=official_eval,
        error2task=error2task,
        language=language,
        run_user=run_user,
        timeout_sec=timeout_sec,
        timeline_session_id=timeline_session_id,
        instance_id=instance_id,
    )
    return reward, solved, applied_cleanly


async def evaluate_with_details(
    *,
    image: str,
    workdir: str,
    diff_text: str,
    swepro: dict | None = None,
    eval_cmd: str | None = None,
    pre_commands: list[str] | str | None = None,
    swe_smith_bug_patch: str | None = None,
    swebench: dict | None = None,
    official_eval: dict | None = None,
    error2task: dict | None = None,
    language: str = "",
    run_user: str = "agent",
    timeout_sec: int = 600,
    timeline_session_id: str | None = None,
    instance_id: str = "",
) -> tuple[float, bool, bool, dict]:
    """Returns (reward, solved, applied_cleanly).

    No-test-cheating guarantee: the eval sandbox is built from the same image
    but starts CLEAN, so only the model-produced diff affects reward."""
    if not (swepro or eval_cmd):
        logger.warning("[e2b.evaluate] no swepro/eval_cmd; reward=0")
        return 0.0, False, True, {}

    async with make_sandbox(image) as ev:
        setattr(ev, "timeline_session_id", timeline_session_id or "")
        initialized = await initialize_swe_workspace(
            ev,
            workdir=workdir,
            swepro=swepro,
            pre_commands=pre_commands,
            swe_smith_bug_patch=swe_smith_bug_patch,
            swebench=swebench,
            setup_swepro_assets=True,
            timeline_session_id=timeline_session_id,
            instance_id=instance_id,
            phase="eval_workspace",
        )
        if not initialized:
            return 0.0, False, False, {}

        applied = await _apply_diff(ev, workdir, diff_text)
        if not applied:
            return 0.0, False, False, {}

        if swepro:
            r, s = await _run_swepro(ev, workdir, swepro, timeout_sec)
            return r, s, True, {}
        r, s, out, err = await _run_eval_cmd(ev, workdir, eval_cmd, timeout_sec, language=language, run_user=run_user)
        details: dict = {
            "_eval_stdout": out,
            "_eval_stderr": err,
        }
        grade = None
        if swebench and official_eval:
            grade = grade_official_eval(
                log_parser=str(official_eval.get("log_parser") or ""),
                fail_to_pass=[str(x) for x in swebench.get("fail_to_pass") or []],
                pass_to_pass=[str(x) for x in swebench.get("pass_to_pass") or []],
                stdout=out,
                stderr=err,
            )
        if swebench and grade is None:
            grade = grade_swebench_eval(
                repo=str(swebench.get("repo") or ""),
                instance_id=str(swebench.get("instance_id") or instance_id or ""),
                fail_to_pass=[str(x) for x in swebench.get("fail_to_pass") or []],
                pass_to_pass=[str(x) for x in swebench.get("pass_to_pass") or []],
                stdout=out,
                stderr=err,
            )
        if grade is not None:
            r = float(grade["reward"])
            s = bool(grade["resolved"])
            details["swebench_grade"] = grade
        if error2task:
            parsed = parse_error2task_reward_marker(out, err)
            if parsed is not None:
                r, s, grade = parsed
                details["error2task_grade"] = grade
        return r, s, True, details


async def _setup_swepro_assets(ev: Sandbox, swepro: dict) -> None:
    await ev.exec(f"mkdir -p {_SWEPRO_DIR} && chmod 777 {_SWEPRO_DIR}", user="root", check=True)
    for k, dst in [("run_script_path", "run_script.sh"), ("parser_script_path", "parser.py")]:
        host_p = swepro.get(k)
        if host_p:
            text = Path(host_p).read_text()
            await ev.write_file(f"{_SWEPRO_DIR}/{dst}", text, user="root")
    await ev.exec(f"chmod 755 {_SWEPRO_DIR}/* && chown -R agent:agent {_SWEPRO_DIR}", user="root", check=True)


async def apply_pre_commands(ev: Sandbox, workdir: str, pre: list[str] | str) -> None:
    # Public: also called by generate.py to keep the work sandbox baseline
    # aligned with eval (sweb-style pre_commands typically `git checkout
    # <base_sha> -f`, so skipping in work sandbox makes the model's diff
    # context mismatch the eval base -> 100% apply failure).
    if isinstance(pre, str):
        body = pre.replace("\\n", "\n")
    else:
        body = "\n".join(c for c in (pre or []) if c)
    await ev.write_file(_PRE, "set -e\n" + body, user="agent")
    await ev.exec(f"chmod 755 {_PRE} && cd {workdir} && bash {_PRE}", user="agent", check=False, timeout=600)


async def _apply_diff(ev: Sandbox, workdir: str, diff_text: str) -> bool:
    if not diff_text.strip():
        return True
    await ev.write_file(_PATCH, diff_text, user="agent")
    for cmd in [
        f"cd {workdir} && git apply --3way --whitespace=nowarn {_PATCH}",
        f"cd {workdir} && git apply --whitespace=nowarn {_PATCH}",
        f"cd {workdir} && patch -p1 --no-backup-if-mismatch < {_PATCH}",
    ]:
        ec, _, _ = await ev.exec(cmd, user="agent", check=False, timeout=120)
        if ec == 0:
            return True
    return False


ERROR2TASK_REWARD_MARKER = "SLIME_ERROR2TASK_REWARD_JSON="


def _float_from_mapping(mapping: dict, *keys: str) -> float:
    for key in keys:
        if key not in mapping:
            continue
        try:
            return float(mapping[key])
        except (TypeError, ValueError):
            continue
    return 0.0


def parse_error2task_reward_marker(stdout: str, stderr: str) -> tuple[float, bool, dict] | None:
    payload = ""
    for line in "\n".join([stdout or "", stderr or ""]).splitlines():
        if line.startswith(ERROR2TASK_REWARD_MARKER):
            payload = line[len(ERROR2TASK_REWARD_MARKER) :].strip()
    if not payload:
        return None
    try:
        reward_json = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(reward_json, dict):
        return None
    reward = _float_from_mapping(reward_json, "overall", "test_pass_rate")
    solved = reward >= 1.0
    grade = {
        "parser": "parse_error2task_reward_marker",
        "resolved": solved,
        "reward": reward,
        "reward_json": reward_json,
    }
    return reward, solved, grade


async def _run_swepro(ev: Sandbox, workdir: str, swepro: dict, timeout: int) -> tuple[float, bool]:
    test_arg = ",".join(swepro.get("selected_test_files") or [])
    stdout_f = f"{_SWEPRO_DIR}/stdout.log"
    stderr_f = f"{_SWEPRO_DIR}/stderr.log"
    result_f = f"{_SWEPRO_DIR}/result.json"
    await ev.exec(
        f"cd {workdir} && bash {_SWEPRO_DIR}/run_script.sh "
        f"{json.dumps(test_arg)} > {stdout_f} 2> {stderr_f} || true",
        user="agent",
        check=False,
        timeout=timeout,
    )
    await ev.exec(
        f"python3 {_SWEPRO_DIR}/parser.py {stdout_f} {stderr_f} {result_f}",
        user="agent",
        check=False,
        timeout=120,
    )
    raw = await ev.read_file(result_f, user="agent")
    parsed = json.loads(raw) if raw else {"tests": []}
    passed = {t["name"] for t in parsed.get("tests", []) if t.get("status") == "PASSED"}
    required = set(swepro.get("fail_to_pass") or []) | set(swepro.get("pass_to_pass") or [])
    solved = bool(required) and required.issubset(passed)
    return (1.0 if solved else 0.0), solved


async def _run_eval_cmd(
    ev: Sandbox,
    workdir: str,
    cmd: str,
    timeout: int,
    *,
    language: str = "",
    run_user: str = "agent",
) -> tuple[float, bool, str, str]:
    user = run_user if run_user in {"agent", "root"} else "agent"
    if user == "agent" and (language or "").strip().lower() in {"", "python"}:
        await ev.exec(
            "find /usr/local/lib -maxdepth 1 -type d -name 'python*' "
            "-exec sh -c 'for d in \"$1/exports\" \"$1/site-packages\" \"$1/dist-packages\"; do "
            "mkdir -p \"$d\" && chmod -R a+rwX \"$d\"; done' sh {} \\; || true",
            user="root",
            check=False,
            timeout=30,
        )
    await ev.write_file(_EVAL, _eval_cmd_script_body(workdir, cmd, language=language), user=user)
    await ev.exec(f"chmod 755 {_EVAL}", user=user, check=False, timeout=30)
    ec, out, err = await ev.exec(f"bash {_EVAL}", user=user, check=False, timeout=timeout)
    return (1.0 if ec == 0 else 0.0), ec == 0, out or "", err or ""
