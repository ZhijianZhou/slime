#!/usr/bin/env python3
"""Run slime's AnthropicAdapter as a standalone HTTP server.

This is an operational smoke helper for the AGS -> ALB -> Docker path. It is
intentionally small: production rollout normally starts the adapter inside
``examples.coding_agent_rl.generate``.
"""

from __future__ import annotations

import argparse
import logging

from aiohttp import web
from transformers import AutoTokenizer

from slime.agent.adapters import AnthropicAdapter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9002)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--sglang-url", default="http://127.0.0.1:18000")
    parser.add_argument("--tool-parser", default="qwen3_coder")
    parser.add_argument("--reasoning-parser", default="qwen3")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
    logging.info("loading tokenizer from %s", args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    adapter = AnthropicAdapter(
        tokenizer=tokenizer,
        sglang_url=args.sglang_url,
        tool_parser=args.tool_parser,
        reasoning_parser=args.reasoning_parser,
    )
    logging.info(
        "serving AnthropicAdapter on http://%s:%s -> %s",
        args.host,
        args.port,
        args.sglang_url,
    )
    web.run_app(adapter.app, host=args.host, port=args.port, handler_cancellation=True)


if __name__ == "__main__":
    main()
