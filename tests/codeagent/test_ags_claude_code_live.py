from __future__ import annotations

import asyncio
import json
import os
import shlex
import time
from pathlib import Path

import pytest

from examples.coding_agent_rl.sandbox import install_ags_cos_toolchain
from slime.agent.sandbox import AGSSandbox, load_env_file


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV = ROOT / "examples" / "coding_agent_rl" / ".env"
DEFAULT_DATA = (
    ROOT.parent
    / "slime_ours"
    / "examples"
    / "cc"
    / "cc_swe493.eval_le300_max.official.jsonl"
)


def _load_default_env():
    env_file = Path(os.environ.get("CODEAGENT_AGS_ENV_FILE", DEFAULT_ENV))
    if env_file.exists():
        load_env_file(env_file)


def _sample_rows() -> list[dict]:
    n = int(os.environ.get("CODEAGENT_AGS_NUM_SAMPLES", "3"))
    rows = []
    with DEFAULT_DATA.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if len(rows) >= n:
                break
    return rows


def _default_images() -> list[tuple[str, str]]:
    if os.environ.get("CODEAGENT_AGS_TEST_IMAGE"):
        return [("manual", os.environ["CODEAGENT_AGS_TEST_IMAGE"])]
    return [(row["metadata"]["instance_id"], row["metadata"]["image"]) for row in _sample_rows()]


def _live_enabled() -> bool:
    return os.environ.get("CODEAGENT_AGS_LIVE", "").lower() in {"1", "true", "yes", "on"}


def _adapter_public_url() -> str:
    return (
        os.environ.get("CODEAGENT_AGS_ADAPTER_URL")
        or os.environ.get("SLIME_ADAPTER_PUBLIC_URL")
        or os.environ.get("ANTHROPIC_BASE_URL")
        or ""
    ).strip().rstrip("/")


@pytest.mark.skipif(not _live_enabled(), reason="set CODEAGENT_AGS_LIVE=1 to start a real AGS sandbox")
def test_live_ags_claude_code_cos_install_speed():
    async def _run():
        _load_default_env()
        for instance_id, image in _default_images():
            print(f"[codeagent-live] boot {instance_id} image={image}", flush=True)
            boot_t0 = time.monotonic()
            async with AGSSandbox(image) as sb:
                boot_elapsed = time.monotonic() - boot_t0
                print(f"[codeagent-live] booted {instance_id} sandbox={sb.sandbox_id} elapsed={boot_elapsed:.2f}s", flush=True)
                t0 = time.monotonic()
                await install_ags_cos_toolchain(sb)
                elapsed = time.monotonic() - t0
                ec, out, err = await sb.exec("node --version && npm --version && claude --version", timeout=60)
                print(f"[codeagent-live] installed {instance_id} elapsed={elapsed:.2f}s output={out!r}", flush=True)
                assert ec == 0, f"{instance_id}: {err}"
                assert "Claude Code" in out, f"{instance_id}: {out}"
                # COS installs measured around 5-7s historically. Keep this loose
                # enough for cold AGS mounts while still catching accidental npm
                # reinstalls or missing COS packages.
                assert elapsed < float(os.environ.get("CODEAGENT_AGS_INSTALL_MAX_SEC", "30")), (
                    f"{instance_id}: install took {elapsed:.2f}s"
                )

    asyncio.run(_run())


@pytest.mark.skipif(not _live_enabled(), reason="set CODEAGENT_AGS_LIVE=1 to start a real AGS sandbox")
def test_live_ags_can_reach_adapter_health():
    async def _run():
        _load_default_env()
        url = _adapter_public_url()
        if not url:
            pytest.skip("set CODEAGENT_AGS_ADAPTER_URL or SLIME_ADAPTER_PUBLIC_URL to test AGS -> adapter reachability")
        image = _default_images()[0][1]
        health_url = shlex.quote(f"{url}/health")
        print(f"[codeagent-live] boot reachability image={image} url={url}/health", flush=True)
        async with AGSSandbox(image) as sb:
            cmd = (
                "set -e; "
                f"if command -v curl >/dev/null 2>&1; then curl -fsS --max-time 20 {health_url}; "
                "else python3 -c "
                + shlex.quote(
                    "import sys, urllib.request; "
                    f"resp=urllib.request.urlopen({f'{url}/health'!r}, timeout=20); "
                    "body=resp.read().decode(); print(body); "
                    "sys.exit(0 if resp.status == 200 and 'ok' in body else 1)"
                )
                + "; fi"
            )
            ec, out, err = await sb.exec(cmd, timeout=60)
            print(f"[codeagent-live] adapter reachability sandbox={sb.sandbox_id} exit={ec} out={out!r}", flush=True)
            assert ec == 0, err
            assert '"ok"' in out or "ok" in out

    asyncio.run(_run())
