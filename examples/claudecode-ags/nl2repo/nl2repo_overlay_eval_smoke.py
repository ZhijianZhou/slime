#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, "/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime")

from overlay import create_eval_overlay  # noqa: E402
from slime.agent.sandbox import AGSSandbox, load_env_file  # noqa: E402


DEFAULT_ENV_FILE = (
    "/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime/examples/coding_agent_rl/.env"
)
DEFAULT_NL2REPO_ROOT = "/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/NL2RepoBench"
DEFAULT_RUN_ROOT = (
    "/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime/"
    "examples/claudecode-ags/nl2repo/runs"
)
IMAGE = "swebenchdocker.tencentcloudcr.com/swebench/nl2repo:retrying-1.0"


FAKE_RETRYING_SOURCE = r'''
import time
from functools import wraps


class RetryError(Exception):
    def __init__(self, last_attempt):
        self.last_attempt = last_attempt
        super().__init__("RetryError[{0}]".format(last_attempt))


class Attempt:
    def __init__(self, value, attempt_number, has_exception):
        self.value = value
        self.attempt_number = attempt_number
        self.has_exception = has_exception

    def get(self, wrap_exception=False):
        if self.has_exception:
            if wrap_exception:
                raise RetryError(self)
            exc_type, exc, tb = self.value
            raise exc.with_traceback(tb)
        return self.value

    def __repr__(self):
        return "Attempts: {0}, Value: {1}".format(self.attempt_number, self.value)


def retry(*dargs, **dkw):
    if len(dargs) == 1 and callable(dargs[0]) and not dkw:
        return Retrying().wraps(dargs[0])

    def wrap(f):
        return Retrying(*dargs, **dkw).wraps(f)

    return wrap


class Retrying:
    def __init__(
        self,
        stop_max_attempt_number=5,
        wait_fixed=0,
        retry_on_exception=None,
        retry_on_result=None,
        wrap_exception=False,
        before_attempts=None,
        after_attempts=None,
        **kwargs
    ):
        self.stop_max_attempt_number = stop_max_attempt_number
        self.wait_fixed = wait_fixed or 0
        self.retry_on_exception = retry_on_exception
        self.retry_on_result = retry_on_result
        self.wrap_exception = wrap_exception
        self.before_attempts = before_attempts
        self.after_attempts = after_attempts

    def wraps(self, f):
        @wraps(f)
        def wrapped_f(*args, **kw):
            return self.call(f, *args, **kw)
        return wrapped_f

    def call(self, fn, *args, **kwargs):
        attempt_number = 1
        while True:
            if self.before_attempts:
                self.before_attempts(attempt_number)
            try:
                result = fn(*args, **kwargs)
                attempt = Attempt(result, attempt_number, False)
            except Exception:
                attempt = Attempt(sys.exc_info(), attempt_number, True)
            if self.after_attempts:
                self.after_attempts(attempt_number)

            if not self.should_reject(attempt):
                return attempt.get(self.wrap_exception)
            if attempt_number >= self.stop_max_attempt_number:
                raise RetryError(attempt)
            attempt_number += 1
            if self.wait_fixed:
                time.sleep(self.wait_fixed / 1000.0)

    def should_reject(self, attempt):
        if attempt.has_exception:
            if self.retry_on_exception is None:
                return True
            return self.retry_on_exception(attempt.value[1])
        if self.retry_on_result is None:
            return False
        return self.retry_on_result(attempt.value)
'''.lstrip().replace("sys.exc_info()", "__import__('sys').exc_info()")


def load_task_metadata(nl2repo_root: Path, task: str) -> tuple[list[str], list[str], int]:
    task_dir = nl2repo_root / "test_files" / task
    commands = json.loads((task_dir / "test_commands.json").read_text(encoding="utf-8"))
    test_files = json.loads((task_dir / "test_files.json").read_text(encoding="utf-8"))
    test_count = int((task_dir / "test_case_count.txt").read_text(encoding="utf-8").strip())
    return list(commands), list(test_files), test_count


def prepare_fake_workspace(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    (path / "retrying.py").write_text(FAKE_RETRYING_SOURCE, encoding="utf-8")
    (path / "setup.py").write_text("raise SystemExit('generated setup.py should be excluded')\n", encoding="utf-8")
    (path / "test_retrying.py").write_text("raise SystemExit('generated test should be excluded')\n", encoding="utf-8")
    cache_dir = path / "__pycache__"
    cache_dir.mkdir()
    (cache_dir / "retrying.pyc").write_bytes(b"cache")


async def run_transfer_probe(
    sb: AGSSandbox,
    run_dir: Path,
    sizes_mb: list[int],
    *,
    timeout_sec: int,
) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for size_mb in sizes_mb:
        local_path = run_dir / f"transfer_probe_{size_mb}mb.bin"
        remote_path = f"/tmp/transfer_probe_{size_mb}mb.bin"
        local_path.write_bytes(b"x" * size_mb * 1024 * 1024)
        print(f"[nl2repo-overlay-smoke] transfer_probe_begin size_mb={size_mb}", flush=True)
        started = time.monotonic()
        ok = True
        error = ""
        try:
            async with asyncio.timeout(timeout_sec):
                await sb.write_file(remote_path, local_path)
        except TimeoutError:
            ok = False
            error = f"timeout after {timeout_sec}s"
        except Exception as exc:
            ok = False
            error = repr(exc)
        elapsed = time.monotonic() - started
        remote_size = -1
        if ok:
            ec, out, err = await sb.exec(f"stat -c %s {remote_path}", timeout=60, check=False)
            if ec == 0:
                remote_size = int(out.strip())
            else:
                ok = False
                error = err or out
        item = {
            "size_mb": size_mb,
            "bytes": local_path.stat().st_size,
            "elapsed_sec": round(elapsed, 3),
            "ok": ok,
            "remote_size": remote_size,
            "error": error,
        }
        print(f"[nl2repo-overlay-smoke] transfer_probe_result={json.dumps(item)}", flush=True)
        results.append(item)
    return results


async def run(args: argparse.Namespace) -> int:
    load_env_file(args.env_file)
    nl2repo_root = Path(args.nl2repo_root)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(args.output_dir) / f"retrying-overlay-smoke-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    commands, test_files, test_count = load_task_metadata(nl2repo_root, "retrying")
    workspace = run_dir / "fake_rollout_workspace"
    prepare_fake_workspace(workspace)
    overlay = create_eval_overlay(
        workspace_path=workspace,
        output_dir=run_dir,
        task="retrying",
        test_files=test_files,
    )

    print(f"[nl2repo-overlay-smoke] run_dir={run_dir}", flush=True)
    print(f"[nl2repo-overlay-smoke] overlay={overlay.overlay_tar}", flush=True)
    print(f"[nl2repo-overlay-smoke] manifest={overlay.manifest_path}", flush=True)
    print(f"[nl2repo-overlay-smoke] boot image={IMAGE}", flush=True)

    eval_results = []
    transfer_results = []
    async with AGSSandbox(IMAGE) as sb:
        print(f"[nl2repo-overlay-smoke] sandbox={sb.sandbox_id}", flush=True)
        remote_overlay = "/tmp/eval_overlay.tar.gz"
        started = time.monotonic()
        await sb.write_file(remote_overlay, overlay.overlay_tar)
        overlay_transfer_sec = time.monotonic() - started
        print(f"[nl2repo-overlay-smoke] overlay_transfer_sec={overlay_transfer_sec:.3f}", flush=True)

        ec, out, err = await sb.exec(
            f"cd /workspace && tar -xzf {remote_overlay} -C /workspace && ls -la",
            timeout=120,
            check=False,
        )
        eval_results.append({"command": "extract_overlay", "exit_code": ec, "stdout": out, "stderr": err})
        print(f"[nl2repo-overlay-smoke] extract_exit={ec}", flush=True)
        print(out, flush=True)
        if ec != 0:
            return ec

        for command in commands:
            full_command = f"cd /workspace && {command}"
            print(f"[nl2repo-overlay-smoke] command_begin {full_command}", flush=True)
            started = time.monotonic()
            ec, out, err = await sb.exec(full_command, timeout=300, check=False)
            elapsed = time.monotonic() - started
            print(f"[nl2repo-overlay-smoke] command_exit={ec} elapsed_sec={elapsed:.3f}", flush=True)
            print(out, flush=True)
            if err:
                print(err, flush=True)
            eval_results.append(
                {
                    "command": full_command,
                    "exit_code": ec,
                    "elapsed_sec": round(elapsed, 3),
                    "stdout": out,
                    "stderr": err,
                }
            )

        if args.probe_mb:
            transfer_results = await run_transfer_probe(
                sb,
                run_dir,
                args.probe_mb,
                timeout_sec=args.probe_timeout,
            )
            print(f"[nl2repo-overlay-smoke] transfer_probe={json.dumps(transfer_results)}", flush=True)

    result = {
        "task": "retrying",
        "image": IMAGE,
        "test_case_count": test_count,
        "overlay_tar": str(overlay.overlay_tar),
        "manifest": str(overlay.manifest_path),
        "overlay_transfer_sec": round(overlay_transfer_sec, 3),
        "eval_results": eval_results,
        "transfer_probe": transfer_results,
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return next((int(item["exit_code"]) for item in eval_results if int(item["exit_code"]) != 0), 0)


def parse_probe_sizes(raw: str) -> list[int]:
    if not raw.strip():
        return []
    return [int(item) for item in raw.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-file", default=DEFAULT_ENV_FILE)
    parser.add_argument("--nl2repo-root", default=DEFAULT_NL2REPO_ROOT)
    parser.add_argument("--output-dir", default=DEFAULT_RUN_ROOT)
    parser.add_argument("--probe-mb", type=parse_probe_sizes, default=parse_probe_sizes("1,10"))
    parser.add_argument("--probe-timeout", type=int, default=30)
    args = parser.parse_args()
    raise SystemExit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
