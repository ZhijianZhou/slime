"""Sandbox backends for agent rollouts.

The public sandbox contract is intentionally small: async context management,
command execution, and file read/write. Agent examples can build task-specific
setup, runner, and evaluator logic on top of this without depending directly on
one sandbox provider.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import os
import shlex
import sys
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from slime.agent import timeline

logger = logging.getLogger(__name__)


ExecResult = tuple[int, str, str]
FileContent = str | bytes | Path


@runtime_checkable
class Sandbox(Protocol):
    """Minimal async sandbox interface used by agent rollouts.

    ``write_file`` accepts either in-memory content (``str``/``bytes``) or a
    host ``Path`` to stream into the sandbox.
    """

    sandbox_id: str

    async def __aenter__(self) -> Sandbox: ...

    async def __aexit__(self, exc_type, exc, tb) -> None: ...

    async def exec(
        self,
        cmd: str,
        *,
        user: str = "root",
        env: dict[str, str] | None = None,
        timeout: int = 120,
        check: bool = False,
    ) -> ExecResult: ...

    async def write_file(self, sandbox_path: str, content: FileContent, *, user: str = "root") -> None: ...

    async def read_file(self, sandbox_path: str, *, user: str = "root") -> str: ...


def _getenv(*names: str, default: str = "") -> str:
    for name in names:
        value = os.environ.get(name)
        if value is not None and value.strip():
            return value
    return default


def load_env_file(path: str | Path, *, override: bool = False) -> None:
    """Load simple KEY=VALUE env files.

    Supports both ordinary ``.env`` files and the existing ``.cos_ags.conf``
    style used by the AGS tooling. Lower-case Tencent credential keys are
    mirrored to the env names used by SWE-ReX.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"env file not found: {p}")

    aliases = {
        "secret_id": ("AGS_SECRET_ID", "TENCENT_SECRET_ID"),
        "secret_key": ("AGS_SECRET_KEY", "TENCENT_SECRET_KEY"),
        "region": ("AGS_REGION",),
    }
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("[") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        if not key:
            continue
        if override or key not in os.environ:
            os.environ[key] = value
        for alias in aliases.get(key, ()):
            if override or alias not in os.environ:
                os.environ[alias] = value


def sandbox_backend_from_env(default: str = "e2b") -> str:
    """Return the configured agent sandbox backend name."""
    return _getenv("SLIME_AGENT_SANDBOX_BACKEND", "SWE_SANDBOX_BACKEND", default=default).strip().lower()


def make_sandbox(image: str, *, backend: str | None = None) -> Sandbox:
    """Factory for agent sandbox backends."""
    name = (backend or sandbox_backend_from_env()).strip().lower()
    if name == "e2b":
        return E2BSandbox(image)
    if name == "ags":
        return AGSSandbox(image)
    raise ValueError(f"unknown sandbox backend {name!r}; expected 'e2b' or 'ags'")


class E2BSandbox:
    """Async context manager around e2b.AsyncSandbox."""

    metadata_file_env = ("SLIME_AGENT_SANDBOX_METADATA_FILE", "SWE_SANDBOX_METADATA_FILE")
    metadata_json_env = ("SLIME_AGENT_SANDBOX_METADATA_JSON", "SWE_SANDBOX_METADATA_JSON")
    image_metadata_key_env = ("SLIME_AGENT_SANDBOX_IMAGE_METADATA_KEY", "SWE_SANDBOX_IMAGE_METADATA_KEY")
    lifetime_sec_env = ("SLIME_AGENT_SANDBOX_LIFETIME_SEC", "SWE_SANDBOX_LIFETIME_SEC")
    rpc_retries_env = ("SLIME_AGENT_SANDBOX_RPC_RETRIES", "SWE_RPC_RETRIES")

    default_lifetime_sec = 3600
    default_rpc_retries = 3
    # With retries=3 the sleep budget is 3s, which handles common E2B h2 reset
    # / SSL / pool-timeout flaps without stalling rollout steps for too long.
    rpc_backoff_base_sec = 1.0

    def __init__(
        self,
        image: str,
        *,
        timeout: int | None = None,
        metadata: dict[str, str] | None = None,
        image_metadata_key: str | None = None,
        rpc_retries: int | None = None,
    ) -> None:
        self.image = image
        self.timeout = timeout if timeout is not None else self._lifetime_sec_from_env()
        self.metadata = dict(metadata) if metadata is not None else self._metadata_from_env()
        self.image_metadata_key = image_metadata_key or self._image_metadata_key_from_env()
        self.rpc_retries = rpc_retries if rpc_retries is not None else self._rpc_retries_from_env()
        self._sb = None
        self.sandbox_id = ""

    @classmethod
    def _metadata_from_env(cls) -> dict[str, str]:
        """Read E2B routing metadata from file or JSON environment values."""
        file_path = _getenv(*cls.metadata_file_env)
        raw = ""
        if file_path:
            try:
                raw = Path(file_path).read_text()
            except OSError as e:
                logger.warning("[agent.sandbox] metadata file %s unreadable: %s", file_path, e)
                raw = ""
        if not raw:
            raw = _getenv(*cls.metadata_json_env)
        if not raw:
            return {}
        try:
            md = json.loads(raw)
        except json.JSONDecodeError as e:
            logger.warning("[agent.sandbox] metadata not valid JSON, ignoring: %s", e)
            return {}
        if not isinstance(md, dict):
            logger.warning("[agent.sandbox] metadata must be a JSON object, got %s", type(md).__name__)
            return {}
        return {str(k): str(v) for k, v in md.items()}

    @classmethod
    def _image_metadata_key_from_env(cls) -> str | None:
        return _getenv(*cls.image_metadata_key_env) or None

    @classmethod
    def _lifetime_sec_from_env(cls) -> int:
        return int(_getenv(*cls.lifetime_sec_env, default=str(cls.default_lifetime_sec)))

    @classmethod
    def _rpc_retries_from_env(cls) -> int:
        return int(_getenv(*cls.rpc_retries_env, default=str(cls.default_rpc_retries)))

    @staticmethod
    def _is_transient_rpc_error(e: BaseException) -> bool:
        """True if e is a transient E2B client-side failure safe to retry."""
        name = type(e).__name__
        if name in {
            "ProtocolError",
            "LocalProtocolError",
            "WriteError",
            "ReadError",
            "ConnectError",
            "ConnectTimeout",
            "ReadTimeout",
            "WriteTimeout",
            "PoolTimeout",
            "RemoteProtocolError",
            "SSLError",
        }:
            return True
        msg = str(e)
        if name == "SandboxException":
            if "does not exist" in msg or "STOPPED state" in msg:
                return False
            return True
        return False

    async def _rpc_retry(self, op_name: str, coro_factory):
        """Run coro_factory() with retries for transient E2B RPC failures."""
        last_err = None
        for attempt in range(self.rpc_retries):
            try:
                return await coro_factory()
            except Exception as e:
                if not self._is_transient_rpc_error(e):
                    raise
                last_err = e
                if attempt + 1 < self.rpc_retries:
                    backoff = self.rpc_backoff_base_sec * (2**attempt)
                    logger.debug(
                        "[agent.sandbox] %s transient %s, retry %d/%d in %.1fs: %s",
                        op_name,
                        type(e).__name__,
                        attempt + 1,
                        self.rpc_retries,
                        backoff,
                        str(e)[:120],
                    )
                    await asyncio.sleep(backoff)
        assert last_err is not None
        raise last_err

    async def __aenter__(self) -> E2BSandbox:
        if self.image_metadata_key is None:
            raise RuntimeError(
                "SLIME_AGENT_SANDBOX_IMAGE_METADATA_KEY is not set. Export it "
                "to the metadata key your E2B gateway uses for image routing. "
                "The legacy SWE_SANDBOX_IMAGE_METADATA_KEY name is also "
                "accepted for coding-agent examples."
            )
        from e2b import AsyncSandbox  # type: ignore

        md = dict(self.metadata)
        md.setdefault(self.image_metadata_key, self.image)
        self._sb = await AsyncSandbox.create(timeout=self.timeout, metadata=md)
        self.sandbox_id = self._sb.sandbox_id
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        try:
            if self._sb is not None:
                await self._sb.kill()
        except Exception as e:
            logger.warning("[agent.sandbox] kill %s failed: %s", self.sandbox_id[:8], e)

    async def exec(
        self,
        cmd: str,
        *,
        user: str = "root",
        env: dict[str, str] | None = None,
        timeout: int = 120,
        check: bool = False,
    ) -> ExecResult:
        from e2b.sandbox.commands.command_handle import CommandExitException

        try:
            res = await self._rpc_retry(
                f"exec({cmd[:60]!r})",
                lambda: self._sb.commands.run(
                    cmd,
                    user=user,
                    envs=env,
                    timeout=timeout,
                    on_stdout=lambda s: None,
                    on_stderr=lambda s: None,
                ),
            )
            return res.exit_code, res.stdout or "", res.stderr or ""
        except CommandExitException as e:
            if check:
                raise RuntimeError(
                    f"e2b exec failed (exit={e.exit_code}): {cmd[:120]}\n{(e.stderr or '')[:400]}"
                ) from None
            return e.exit_code, e.stdout or "", e.stderr or ""

    async def write_file(self, sandbox_path: str, content: FileContent, *, user: str = "root") -> None:
        if isinstance(content, Path):
            host_path = content

            async def _do_path():
                with open(host_path, "rb") as fp:
                    await self._sb.files.write(
                        sandbox_path,
                        fp,
                        user=user,
                        gzip=False,
                        use_octet_stream=True,
                        request_timeout=600,
                    )

            await self._rpc_retry(f"write_file({sandbox_path} <- {host_path.name})", _do_path)
            return

        if isinstance(content, bytes):

            async def _do_bytes():
                await self._sb.files.write(
                    sandbox_path,
                    io.BytesIO(content),
                    user=user,
                    gzip=False,
                    use_octet_stream=True,
                    request_timeout=600,
                )

            await self._rpc_retry(f"write_file({sandbox_path}, bytes={len(content)})", _do_bytes)
            return

        await self._rpc_retry(
            f"write_file({sandbox_path})",
            lambda: self._sb.files.write(sandbox_path, content, user=user),
        )

    async def read_file(self, sandbox_path: str, *, user: str = "root") -> str:
        try:
            return await self._rpc_retry(
                f"read_file({sandbox_path})",
                lambda: self._sb.files.read(sandbox_path, user=user),
            )
        except Exception:
            return ""


class AGSSandbox:
    """Async sandbox backend backed by Tencent AGS via SWE-ReX.

    The backend intentionally depends only on the shared :class:`Sandbox`
    contract. Large toolchain artifacts should be read from the AGS mounted COS
    volume; ``write_file`` is implemented for small control files (prompts,
    patches, launch scripts) via base64 materialisation.
    """

    env_file_env = ("SLIME_AGENT_SANDBOX_ENV_FILE", "SWE_SANDBOX_ENV_FILE")
    ags_env_file_env = ("SLIME_AGENT_AGS_ENV_FILE", "AGS_ENV_FILE", "AGS_ENV_FILE_PATH")

    default_harness_root = "/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/harness"
    default_swe_rex_root = "/mnt/fsx-c/youtu-agent/zhijianzhou/sandbox/SWE-ReX/src"
    default_tool_id = "sdt-2zrjzxyl"
    default_role_arn = "qcs::cam::uin/100034032793:roleName/AGS_cam"
    default_region = "ap-guangzhou"
    default_domain = "ap-guangzhou.tencentags.com"
    default_http_endpoint = "ags.tencentcloudapi.com"
    default_runtime_timeout = 600.0
    default_startup_timeout = 600.0
    default_timeout = "30m"
    default_cpu = "2"
    default_memory = "4Gi"
    default_port = 8000
    rpc_backoff_base_sec = 1.0
    write_file_b64_chunk_chars = int(os.environ.get("SLIME_AGENT_AGS_WRITE_B64_CHUNK_CHARS", "60000"))

    def __init__(
        self,
        image: str,
        *,
        rpc_retries: int | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.image = image
        self.rpc_retries = rpc_retries if rpc_retries is not None else self._rpc_retries_from_env()
        self.config_override = dict(config or {})
        self._deployment = None
        self._rex_command_cls = None
        self.sandbox_id = ""

    @classmethod
    def _rpc_retries_from_env(cls) -> int:
        return int(_getenv("SLIME_AGENT_AGS_RPC_RETRIES", "SLIME_AGENT_SANDBOX_RPC_RETRIES", default="3"))

    @staticmethod
    def _env_value(name: str, fallback: str | None = None, default: str = "") -> str:
        value = os.environ.get(name, "")
        if value:
            return value
        return os.environ.get(fallback, default) if fallback else default

    @classmethod
    def _load_config_env_files(cls) -> None:
        for env_name in cls.env_file_env:
            value = os.environ.get(env_name, "")
            if value.strip():
                load_env_file(value)
                break
        for env_name in cls.ags_env_file_env:
            value = os.environ.get(env_name, "")
            if value.strip():
                load_env_file(value)
                break

    @classmethod
    def _runtime_imports(cls):
        harness_root = Path(_getenv("SLIME_AGENT_AGS_HARNESS_ROOT", default=cls.default_harness_root))
        claude_agent_src = harness_root / "claude_agent" / "src"
        swe_rex_root = Path(_getenv("SWE_REX_ROOT", "SLIME_AGENT_AGS_SWE_REX_ROOT", default=cls.default_swe_rex_root))
        for path in (claude_agent_src, swe_rex_root):
            path_s = str(path)
            if path_s not in sys.path:
                sys.path.insert(0, path_s)
        try:
            from claude_agent.swe_bench.helpers import DEFAULT_AGS_CONFIG  # type: ignore
            from claude_agent.tools.swerex_bash import create_swerex_deployment  # type: ignore
            from swerex.runtime.abstract import Command as RexCommand  # type: ignore
        except BaseException as e:
            raise RuntimeError(
                "failed to import AGS/SWE-ReX runtime. Set "
                "SLIME_AGENT_AGS_HARNESS_ROOT and SWE_REX_ROOT if the defaults "
                "do not match this machine."
            ) from e
        return DEFAULT_AGS_CONFIG, create_swerex_deployment, RexCommand

    @classmethod
    def _required_env(cls, name: str, fallback: str | None = None) -> str:
        value = cls._env_value(name, fallback)
        if value:
            return value
        suffix = f" or {fallback}" if fallback else ""
        raise RuntimeError(f"missing required env var: {name}{suffix}")

    def _build_config(self, defaults: dict[str, Any]) -> dict[str, Any]:
        cfg = dict(defaults)
        cfg.update(
            {
                "http_endpoint": self._env_value("SLIME_AGENT_AGS_HTTP_ENDPOINT", default=self.default_http_endpoint),
                "secret_id": self._required_env("AGS_SECRET_ID", "TENCENT_SECRET_ID"),
                "secret_key": self._required_env("AGS_SECRET_KEY", "TENCENT_SECRET_KEY"),
                "role_arn": self._env_value("SLIME_AGENT_AGS_ROLE_ARN", "AGS_ROLE_ARN", self.default_role_arn),
                "region": self._env_value("SLIME_AGENT_AGS_REGION", "AGS_REGION", self.default_region),
                "domain": self._env_value("SLIME_AGENT_AGS_DOMAIN", "AGS_DOMAIN", self.default_domain),
                "tool_id": self._env_value("SLIME_AGENT_AGS_TOOL_ID", "AGS_TOOL_ID", self.default_tool_id),
                "image": self.image,
                "image_registry_type": self._env_value("SLIME_AGENT_AGS_IMAGE_REGISTRY_TYPE", default="enterprise"),
                "timeout": self._env_value("SLIME_AGENT_AGS_TIMEOUT", default=self.default_timeout),
                "startup_timeout": float(
                    self._env_value("SLIME_AGENT_AGS_BOOT_TIMEOUT_SEC", default=str(self.default_startup_timeout))
                ),
                "runtime_timeout": float(
                    self._env_value("SLIME_AGENT_AGS_RUNTIME_TIMEOUT_SEC", default=str(self.default_runtime_timeout))
                ),
                "cpu": self._env_value("SLIME_AGENT_AGS_CPU", default=self.default_cpu),
                "memory": self._env_value("SLIME_AGENT_AGS_MEMORY", default=self.default_memory),
                "port": int(self._env_value("SLIME_AGENT_AGS_PORT", default=str(self.default_port))),
            }
        )
        cfg.update(self.config_override)
        return cfg

    @staticmethod
    def _is_transient_rpc_error(e: BaseException) -> bool:
        name = type(e).__name__
        if name in {
            "TimeoutError",
            "ReadTimeout",
            "WriteTimeout",
            "ConnectTimeout",
            "ConnectionError",
            "ConnectError",
            "ReadError",
            "WriteError",
            "RemoteProtocolError",
            "RuntimeError",
        }:
            msg = str(e).lower()
            return any(
                p in msg
                for p in ("timeout", "temporar", "connection", "endpoint", "not ready", "try again", "reset")
            )
        return False

    async def _rpc_retry(self, op_name: str, coro_factory):
        last_err = None
        for attempt in range(self.rpc_retries):
            try:
                return await coro_factory()
            except Exception as e:
                if not self._is_transient_rpc_error(e):
                    raise
                last_err = e
                if attempt + 1 < self.rpc_retries:
                    backoff = self.rpc_backoff_base_sec * (2**attempt)
                    logger.debug(
                        "[agent.sandbox.ags] %s transient %s, retry %d/%d in %.1fs: %s",
                        op_name,
                        type(e).__name__,
                        attempt + 1,
                        self.rpc_retries,
                        backoff,
                        str(e)[:120],
                    )
                    await asyncio.sleep(backoff)
        assert last_err is not None
        raise last_err

    async def __aenter__(self) -> AGSSandbox:
        try:
            self._load_config_env_files()
            defaults, create_swerex_deployment, rex_command_cls = self._runtime_imports()
            self._rex_command_cls = rex_command_cls
            cfg = self._build_config(defaults)
            startup_timeout = float(cfg.get("startup_timeout") or self.default_startup_timeout)
            async with asyncio.timeout(startup_timeout + 60):
                self._deployment = await create_swerex_deployment("tencentags", cfg)
            self.sandbox_id = str(
                getattr(self._deployment, "instance_id", None)
                or getattr(self._deployment, "sandbox_id", None)
                or ""
            )
            return self
        except SystemExit as e:
            raise RuntimeError(f"AGS sandbox startup exited: {e}") from None

    async def __aexit__(self, exc_type, exc, tb) -> None:
        try:
            if self._deployment is not None:
                await self._deployment.stop()
        except Exception as e:
            logger.warning("[agent.sandbox.ags] stop %s failed: %s", self.sandbox_id, e)

    @staticmethod
    def _shell_quote_cmd(cmd: str, *, user: str, env: dict[str, str] | None) -> str:
        exports = ""
        if env:
            exports = " ".join(f"export {k}={shlex.quote(str(v))};" for k, v in env.items())
        body = f"{exports} {cmd}".strip()
        if user and user != "root":
            return f"runuser -u {shlex.quote(user)} -- bash -lc {shlex.quote(body)}"
        return body

    async def exec(
        self,
        cmd: str,
        *,
        user: str = "root",
        env: dict[str, str] | None = None,
        timeout: int = 120,
        check: bool = False,
    ) -> ExecResult:
        if self._deployment is None or self._rex_command_cls is None:
            raise RuntimeError("AGSSandbox is not started")

        full_cmd = self._shell_quote_cmd(cmd, user=user, env=env)
        timeline_session_id = getattr(self, "timeline_session_id", "")
        timeline.record(
            timeline_session_id,
            "ags_exec_start",
            sandbox_id=self.sandbox_id,
            cmd_preview=cmd[:200],
            user=user,
            timeout=timeout,
        )

        async def _do():
            return await self._deployment.runtime.execute(
                self._rex_command_cls(
                    command=full_cmd,
                    shell=True,
                    check=False,
                    timeout=timeout,
                    merge_output_streams=False,
                )
            )

        try:
            res = await self._rpc_retry(f"exec({cmd[:60]!r})", _do)
        except Exception as e:
            request_info = getattr(e, "request_info", None)
            timeline.record(
                timeline_session_id,
                "ags_exec_error",
                sandbox_id=self.sandbox_id,
                cmd_preview=cmd[:200],
                error_type=type(e).__name__,
                error_message=str(e)[:500],
                status=getattr(e, "status", None),
                url=str(getattr(request_info, "real_url", "") or "") or None,
            )
            raise
        exit_code = int(getattr(res, "exit_code", 0))
        stdout = getattr(res, "stdout", "") or ""
        stderr = getattr(res, "stderr", "") or ""
        timeline.record(
            timeline_session_id,
            "ags_exec_end",
            sandbox_id=self.sandbox_id,
            cmd_preview=cmd[:200],
            exit_code=exit_code,
            stdout_chars=len(stdout),
            stderr_chars=len(stderr),
        )
        if check and exit_code != 0:
            raise RuntimeError(f"ags exec failed (exit={exit_code}): {cmd[:120]}\n{stderr[:400]}")
        return exit_code, stdout, stderr

    async def write_file(self, sandbox_path: str, content: FileContent, *, user: str = "root") -> None:
        if isinstance(content, Path):
            data = content.read_bytes()
        elif isinstance(content, str):
            data = content.encode("utf-8")
        else:
            data = bytes(content)
        b64 = base64.b64encode(data).decode("ascii")
        quoted_path = shlex.quote(sandbox_path)
        chunk_chars = max(4, int(self.write_file_b64_chunk_chars))
        chunk_chars -= chunk_chars % 4
        if len(b64) <= chunk_chars:
            cmd = (
                f"mkdir -p $(dirname {quoted_path}) && "
                f"printf %s {shlex.quote(b64)} | base64 -d > {quoted_path}"
            )
            if user != "root":
                cmd += f" && chown {shlex.quote(user)}:{shlex.quote(user)} {quoted_path}"
            await self.exec(cmd, user="root", timeout=120, check=True)
            return

        for offset in range(0, len(b64), chunk_chars):
            chunk = b64[offset : offset + chunk_chars]
            redirect = ">" if offset == 0 else ">>"
            cmd = (
                f"mkdir -p $(dirname {quoted_path}) && "
                f"printf %s {shlex.quote(chunk)} | base64 -d {redirect} {quoted_path}"
            )
            await self.exec(cmd, user="root", timeout=120, check=True)
        if user != "root":
            await self.exec(
                f"chown {shlex.quote(user)}:{shlex.quote(user)} {quoted_path}",
                user="root",
                timeout=120,
                check=True,
            )

    async def read_file(self, sandbox_path: str, *, user: str = "root") -> str:
        try:
            ec, out, _ = await self.exec(f"cat {shlex.quote(sandbox_path)}", user=user, timeout=120, check=False)
            return out if ec == 0 else ""
        except Exception:
            return ""
