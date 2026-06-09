"""Convert error2task handoff data to coding_agent_rl official JSONL.

The official coding-agent path expects each row to carry the sandbox image,
workdir, problem statement, and an eval command in ``metadata``.  error2task
hidden tests are sidecar files, so this converter embeds each test bundle into
``eval_cmd`` as a gzipped tar payload that is unpacked only inside the fresh
eval sandbox.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import shlex
import tarfile
from pathlib import Path
from typing import Any


DEFAULT_HANDOFF_DIR = Path("/mnt/fsx-c/youtu-agent/zhijianzhou/datasets/cb-gym/handoff_mvp6_20260605_1820")


def _json_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            row["_line_no"] = line_no
            rows.append(row)
    return rows


def _safe_id(instance_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", instance_id).strip("_") or "unknown"


def _bundle_b64(bundle_dir: Path) -> str:
    if not bundle_dir.is_dir():
        raise FileNotFoundError(str(bundle_dir))

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for path in sorted(bundle_dir.rglob("*")):
            tar.add(path, arcname=str(path.relative_to(bundle_dir)))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _eval_cmd(*, instance_id: str, bundle_b64: str) -> str:
    safe = _safe_id(instance_id)
    tests_dir = f"/tmp/slime_error2task_tests_{safe}"
    logs_dir = f"/tmp/slime_error2task_logs_{safe}"
    tgz = f"/tmp/slime_error2task_tests_{safe}.tar.gz"

    return "\n".join(
        [
            "set -euo pipefail",
            f"TESTS_DIR={shlex.quote(tests_dir)}",
            f"LOGS_DIR={shlex.quote(logs_dir)}",
            f"TGZ={shlex.quote(tgz)}",
            'rm -rf "$TESTS_DIR" "$LOGS_DIR" "$TGZ"',
            'mkdir -p "$TESTS_DIR" "$LOGS_DIR/verifier"',
            f"printf %s {shlex.quote(bundle_b64)} | base64 -d > \"$TGZ\"",
            'tar -xzf "$TGZ" -C "$TESTS_DIR"',
            "python3 - <<'PY'",
            "from pathlib import Path",
            "import os",
            "tests_dir = Path(os.environ['TESTS_DIR'])",
            "logs_dir = Path(os.environ['LOGS_DIR'])",
            "test_sh = tests_dir / 'test.sh'",
            "text = test_sh.read_text()",
            "text = text.replace('/tests', str(tests_dir))",
            "text = text.replace('/logs', str(logs_dir))",
            "test_sh.write_text(text)",
            "PY",
            'bash "$TESTS_DIR/test.sh" || true',
            "python3 - <<'PY'",
            "from pathlib import Path",
            "import json",
            "import os",
            "reward_path = Path(os.environ['LOGS_DIR']) / 'verifier' / 'reward.json'",
            "if not reward_path.exists():",
            "    raise SystemExit(1)",
            "reward = json.loads(reward_path.read_text())",
            "print('SLIME_ERROR2TASK_REWARD_JSON=' + json.dumps(reward, ensure_ascii=False, sort_keys=True))",
            "overall = float(reward.get('overall') or 0.0)",
            "raise SystemExit(0 if overall >= 1.0 else 1)",
            "PY",
        ]
    )


def _require_str(value: Any, message: str) -> str:
    text = str(value or "")
    if not text:
        raise ValueError(message)
    return text


def _gold_patch_rel(extra: dict[str, Any], reward_model: dict[str, Any]) -> str:
    asset_paths = _json_dict(extra.get("asset_paths"))
    return str(asset_paths.get("gold_patch") or reward_model.get("gold_patch") or "")


def convert_file(input_jsonl: Path, handoff_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in _read_jsonl(input_jsonl):
        extra = _json_dict(row.get("extra_info"))
        reward_model = _json_dict(row.get("reward_model"))
        sandbox_overrides = _json_dict(extra.get("sandbox_overrides"))

        instance_id = _require_str(
            extra.get("instance_id") or reward_model.get("instance_id") or row.get("label"),
            f"line {row.get('_line_no')}: missing instance_id",
        )
        problem = _require_str(
            extra.get("problem_statement") or row.get("prompt"),
            f"{instance_id}: missing problem_statement",
        )
        image = _require_str(
            sandbox_overrides.get("docker_image") or extra.get("image"),
            f"{instance_id}: missing sandbox image",
        )
        workdir = _require_str(
            extra.get("workspace_dir") or reward_model.get("workspace_dir") or "/workspace",
            f"{instance_id}: missing workspace_dir",
        )
        test_bundle = _require_str(
            reward_model.get("test_bundle") or (_json_dict(extra.get("asset_paths")).get("tests")),
            f"{instance_id}: missing test_bundle",
        )
        bundle_dir = handoff_dir / test_bundle
        bundle_b64 = _bundle_b64(bundle_dir)

        metadata = {
            "instance_id": instance_id,
            "image": image,
            "workdir": workdir,
            "problem_statement": problem,
            "pre_commands": extra.get("pre_commands") or "",
            "eval_cmd": _eval_cmd(instance_id=instance_id, bundle_b64=bundle_b64),
            "swepro": None,
            "error2task": {
                "data_source": row.get("data_source"),
                "repo": extra.get("repo"),
                "round": extra.get("round"),
                "difficulty": extra.get("difficulty"),
                "eval_tier": extra.get("eval_tier"),
                "reward_backend": extra.get("reward_backend") or reward_model.get("reward_backend"),
                "test_bundle": test_bundle,
                "workspace_dir": workdir,
                "sandbox_overrides": sandbox_overrides,
                "asset_paths": _json_dict(extra.get("asset_paths")),
                "reward_model": reward_model,
                "source_line": row.get("_line_no"),
            },
        }
        rows.append({"prompt": problem, "label": instance_id, "metadata": metadata})
    return rows


def convert_verify_file(input_jsonl: Path, handoff_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    source_rows = _read_jsonl(input_jsonl)
    official_rows = convert_file(input_jsonl, handoff_dir)
    for source_row, official_row in zip(source_rows, official_rows, strict=True):
        extra = _json_dict(source_row.get("extra_info"))
        reward_model = _json_dict(source_row.get("reward_model"))
        gold_patch_rel = _require_str(
            _gold_patch_rel(extra, reward_model),
            f"{official_row['label']}: missing gold_patch path",
        )
        gold_patch_path = handoff_dir / gold_patch_rel
        gold_patch = gold_patch_path.read_text(encoding="utf-8")
        if not gold_patch.strip():
            raise ValueError(f"{official_row['label']}: empty gold_patch {gold_patch_rel}")
        rows.append({**official_row, "gold_patch": gold_patch})
    return rows


def write_jsonl(rows: list[dict[str, Any]], out: Path) -> None:
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--handoff-dir", type=Path, default=DEFAULT_HANDOFF_DIR)
    ap.add_argument("--input", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--verify-out", type=Path, default=None)
    args = ap.parse_args()

    handoff_dir = args.handoff_dir
    input_jsonl = args.input or handoff_dir / "data.full.jsonl"
    out = args.out or handoff_dir / "data.official.jsonl"
    rows = convert_file(input_jsonl, handoff_dir)
    write_jsonl(rows, out)
    print(f"wrote {len(rows)} rows -> {out}")
    if args.verify_out:
        verify_rows = convert_verify_file(input_jsonl, handoff_dir)
        write_jsonl(verify_rows, args.verify_out)
        print(f"wrote {len(verify_rows)} rows -> {args.verify_out}")


if __name__ == "__main__":
    main()
