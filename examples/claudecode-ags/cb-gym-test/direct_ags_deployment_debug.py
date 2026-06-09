#!/usr/bin/env python3
"""Direct AGS/SWE-ReX bootstrap debugger for cb-gym images.

This bypasses the cb-gym smoke wrapper and constructs the AGS deployment
directly so the generated SWE-ReX start command and AGS config are visible.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import shlex
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slime.agent.sandbox import AGSSandbox, load_env_file  # noqa: E402


DEFAULT_ENV_FILE = Path("/mnt/fsx-c/youtu-agent/zhijianzhou/.cos_ags.conf")
DEFAULT_IMAGE = "swebenchdocker.tencentcloudcr.com/cbgym/error2task:round5-boltons_40a7b47c-mvp2"


def _mask(value: Any) -> str:
    text = str(value or "")
    if len(text) <= 8:
        return "***" if text else ""
    return f"***{text[-4:]}"


def configure_env(args: argparse.Namespace) -> None:
    os.environ["SLIME_AGENT_SANDBOX_BACKEND"] = "ags"
    os.environ.setdefault("SLIME_AGENT_AGS_TIMEOUT", args.ags_timeout)
    os.environ.setdefault("SLIME_AGENT_AGS_BOOT_TIMEOUT_SEC", str(args.boot_timeout))
    os.environ.setdefault("SLIME_AGENT_AGS_RUNTIME_TIMEOUT_SEC", str(args.runtime_timeout))
    if args.env_file:
        env_file = Path(args.env_file)
        if env_file.exists():
            load_env_file(env_file)
            os.environ.setdefault("SLIME_AGENT_AGS_ENV_FILE", str(env_file))
        else:
            raise FileNotFoundError(f"env file not found: {env_file}")


def dump_config(cfg: dict[str, Any]) -> None:
    keys = [
        "image",
        "image_registry_type",
        "tool_id",
        "region",
        "domain",
        "http_endpoint",
        "role_arn",
        "timeout",
        "startup_timeout",
        "runtime_timeout",
        "cpu",
        "memory",
        "port",
        "mount_name",
        "mount_image",
        "mount_path",
        "mount_readonly",
        "mount_image_registry_type",
        "secret_id",
        "secret_key",
    ]
    print("=== AGS CONFIG ===", flush=True)
    for key in keys:
        value = cfg.get(key)
        if key in {"secret_id", "secret_key"}:
            value = _mask(value)
        print(f"{key}={value!r}", flush=True)


def diagnostic_start_cmd(original_cmd: str) -> str:
    """Prepend container-side diagnostics before launching SWE-ReX."""
    quoted_original = shlex.quote(original_cmd)
    return "\n".join(
        [
            "set -eux",
            "LOG=/tmp/slime_ags_boot_debug.log",
            "{",
            "  echo '=== SLIME AGS BOOT DEBUG ==='",
            "  date -u || true",
            "  id || true",
            "  uname -a || true",
            "  pwd || true",
            "  echo '--- / ---'",
            "  ls -la / || true",
            "  echo '--- /workspace ---'",
            "  ls -la /workspace || true",
            "  echo '--- /nix ---'",
            "  ls -la /nix || true",
            "  echo '--- /nix/swerex ---'",
            "  ls -la /nix/swerex || true",
            "  echo '--- run-swerex ---'",
            "  ls -la /nix/swerex/run-swerex || true",
            "  file /nix/swerex/run-swerex || true",
            "  echo '--- python ---'",
            "  command -v python3 || true",
            "  python3 --version || true",
            "  echo '--- shell ---'",
            "  command -v sh || true",
            "  command -v bash || true",
            "  echo '--- env ---'",
            "  env | sort || true",
            f"  echo '--- launching original SWE-ReX command: {original_cmd[:300].replace(chr(39), chr(95))} ---'",
            "} >${LOG} 2>&1",
            f"exec /bin/sh -lc {quoted_original} >>${{LOG}} 2>&1",
        ]
    )


async def run(args: argparse.Namespace) -> None:
    configure_env(args)
    sb = AGSSandbox(args.image)
    defaults, _, _ = sb._runtime_imports()
    cfg = sb._build_config(defaults)
    dump_config(cfg)

    from swerex.deployment.ags import TencentAGSDeployment
    from swerex.runtime.abstract import Command

    dep = TencentAGSDeployment(**cfg)
    original_cmd = dep._get_swerex_start_cmd("")
    print("=== ORIGINAL SWEREX START CMD ===", flush=True)
    print(original_cmd, flush=True)

    if args.diagnostic_wrapper:
        original_method = dep._get_swerex_start_cmd

        def _wrapped_start_cmd(token: str) -> str:
            return diagnostic_start_cmd(original_method(token))

        dep._get_swerex_start_cmd = _wrapped_start_cmd  # type: ignore[method-assign]
        print("=== DIAGNOSTIC WRAPPED START CMD ===", flush=True)
        print(dep._get_swerex_start_cmd(""), flush=True)

    t0 = time.monotonic()
    try:
        print("=== START DEPLOYMENT ===", flush=True)
        await dep.start()
        instance_id = str(getattr(dep, "_instance_id", "") or getattr(dep, "sandbox_id", "") or "")
        print(f"BOOT_OK instance_id={instance_id} sec={time.monotonic() - t0:.2f}", flush=True)
        cmd = args.exec_cmd
        print(f"=== EXEC {cmd!r} ===", flush=True)
        res = await dep.runtime.execute(Command(command=cmd, shell=True, check=False, timeout=args.exec_timeout))
        print(f"EXEC_EXIT={res.exit_code}", flush=True)
        print("STDOUT_BEGIN", flush=True)
        print(res.stdout or "", flush=True)
        print("STDOUT_END", flush=True)
        print("STDERR_BEGIN", flush=True)
        print(res.stderr or "", flush=True)
        print("STDERR_END", flush=True)
        if args.diagnostic_wrapper:
            print("=== BOOT DEBUG LOG ===", flush=True)
            log_res = await dep.runtime.execute(
                Command(command="cat /tmp/slime_ags_boot_debug.log", shell=True, check=False, timeout=30)
            )
            print(log_res.stdout or "", flush=True)
            if log_res.stderr:
                print(log_res.stderr, flush=True)
    except Exception as e:
        print(f"BOOT_OR_EXEC_ERROR {type(e).__name__}: {e}", flush=True)
        raise
    finally:
        print("=== STOP DEPLOYMENT ===", flush=True)
        try:
            await dep.stop()
        except Exception as e:
            print(f"STOP_ERROR {type(e).__name__}: {e}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--env-file", default=str(DEFAULT_ENV_FILE))
    parser.add_argument("--ags-timeout", default="60m")
    parser.add_argument("--boot-timeout", type=int, default=600)
    parser.add_argument("--runtime-timeout", type=int, default=120)
    parser.add_argument("--exec-timeout", type=int, default=120)
    parser.add_argument(
        "--exec-cmd",
        default="set -eux; pwd; ls -la /workspace; python3 --version; cat /tmp/slime_ags_boot_debug.log 2>/dev/null || true",
    )
    parser.add_argument(
        "--diagnostic-wrapper",
        action="store_true",
        help="prepend container diagnostics before the SWE-ReX start command",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
