#!/usr/bin/env python3
"""Run an AGS-internal /v1/messages smoke through SWE-ReX.

The script starts one AGS sandbox, then uses ``AGSSandbox.exec()`` to run curl
inside that sandbox against the public ALB. This validates the data path used
by Claude Code while keeping AGS control operations on SWE-ReX.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shlex
from pathlib import Path

from slime.agent.sandbox import AGSSandbox, load_env_file


ROOT = Path("/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge")
DEFAULT_ENV = ROOT / "slime/examples/coding_agent_rl/.env"
DEFAULT_DATA = ROOT / "slime_ours/examples/cc/cc_swe493.eval_le300_max.official.jsonl"


def first_image(data_path: Path) -> str:
    with data_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                return row["metadata"]["image"]
    raise RuntimeError(f"no rows in {data_path}")


async def run(args: argparse.Namespace) -> None:
    if args.env_file and Path(args.env_file).exists():
        load_env_file(args.env_file)

    image = args.image or first_image(Path(args.data))
    payload = {
        "model": args.model,
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": args.prompt}],
            }
        ],
    }
    cmd = (
        "set -e; "
        "command -v curl >/dev/null; "
        f"curl -fsS --max-time {int(args.curl_timeout)} {shlex.quote(args.url.rstrip('/') + '/v1/messages')} "
        "-H 'Content-Type: application/json' "
        "-H 'Authorization: Bearer ags-v1-smoke' "
        f"-d {shlex.quote(json.dumps(payload, separators=(',', ':')))}"
    )

    print(f"[ags-v1-smoke] boot image={image}", flush=True)
    async with AGSSandbox(image) as sb:
        print(f"[ags-v1-smoke] sandbox={sb.sandbox_id}", flush=True)
        ec, out, err = await sb.exec(cmd, timeout=args.exec_timeout, check=False)
        print(f"[ags-v1-smoke] exit={ec}", flush=True)
        print(f"[ags-v1-smoke] stdout={out!r}", flush=True)
        if err:
            print(f"[ags-v1-smoke] stderr={err!r}", flush=True)
        if ec != 0:
            raise SystemExit(ec)
        data = json.loads(out)
        if data.get("type") != "message" or data.get("role") != "assistant":
            raise RuntimeError(f"unexpected response shape: {data}")
        usage = data.get("usage") or {}
        if int(usage.get("output_tokens") or 0) <= 0:
            raise RuntimeError(f"missing output tokens: {data}")
        print("[ags-v1-smoke] OK", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="public adapter base URL, without /v1/messages")
    parser.add_argument("--env-file", default=str(DEFAULT_ENV))
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--image", default="")
    parser.add_argument("--model", default="slime-actor")
    parser.add_argument("--prompt", default="Say OK only.")
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--curl-timeout", type=int, default=120)
    parser.add_argument("--exec-timeout", type=int, default=180)
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
