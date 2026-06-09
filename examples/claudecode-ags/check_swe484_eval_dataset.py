#!/usr/bin/env python3
"""Validate the SWE484 Claude-Code/AGS eval JSONL schema."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


REQUIRED_METADATA = ("instance_id", "image", "workdir", "problem_statement", "eval_cmd", "swebench")
REQUIRED_SWEBENCH = ("repo", "base_commit", "version", "fail_to_pass", "test_patch_b64")


def _bad_row(row: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if not isinstance(row.get("prompt"), str) or not row.get("prompt"):
        errors.append("prompt must be non-empty string")
    if not isinstance(row.get("label"), str) or not row.get("label"):
        errors.append("label must be non-empty string")

    metadata = row.get("metadata")
    if not isinstance(metadata, dict):
        return [*errors, "metadata must be object"]
    for key in REQUIRED_METADATA:
        if not metadata.get(key):
            errors.append(f"metadata.{key} is required")

    swebench = metadata.get("swebench")
    if not isinstance(swebench, dict):
        errors.append("metadata.swebench must be object")
    else:
        for key in REQUIRED_SWEBENCH:
            if not swebench.get(key):
                errors.append(f"metadata.swebench.{key} is required")

    if not row.get("gold_patch"):
        errors.append("top-level gold_patch is required for verifier")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("--expected-rows", type=int, default=484)
    args = parser.parse_args()

    failures: list[str] = []
    rows = 0
    with args.jsonl.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            rows += 1
            row = json.loads(line)
            errors = _bad_row(row)
            if errors and len(failures) < 20:
                label = row.get("label") or f"line_{line_no}"
                failures.append(f"{line_no}:{label}: {', '.join(errors)}")

    if rows != args.expected_rows:
        failures.append(f"expected {args.expected_rows} rows, got {rows}")
    if failures:
        print("SWE484 eval dataset check failed:")
        for failure in failures:
            print(f"- {failure}")
        return 1
    print(f"SWE484 eval dataset check passed: rows={rows}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
