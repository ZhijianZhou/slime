#!/usr/bin/env python3
"""Verify gold patches through the slime coding-agent rollout eval sandbox.

This is intentionally aligned with ``examples.coding_agent_rl.generate``:
the model-generation step is skipped, but the reward/eval side uses the same
fresh sandbox mode and the same ``metadata`` fields as rollout:

    metadata.image, metadata.workdir, metadata.eval_cmd, metadata.pre_commands

For each selected prompt row, the script loads the gold patch, applies it in a
fresh eval sandbox, runs the rollout eval command, and writes result/timing
JSON.  ``--num-repeats`` flattens repeated rows into one shared concurrency
pool so timing resembles steady-state rollout eval pressure.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import os
import re
import shlex
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

SLIME_DIR = Path(__file__).resolve().parents[2]
if str(SLIME_DIR) not in sys.path:
    sys.path.insert(0, str(SLIME_DIR))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from examples.coding_agent_rl.swebench_eval import grade_swebench_eval
from swebench_eval_cmd import _b64, build_eval_cmd, eval_cmd_from_swebench_metadata, official_eval_cmd

ROOT = Path("/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge")
DEFAULT_ENV = ROOT / "slime/examples/coding_agent_rl/.env"
DEFAULT_DATA = ROOT / "slime_ours/examples/cc/cc_swe493.eval_le300_max.official.jsonl"
DEFAULT_SWEREBENCH_V2_REF = Path(
    "/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/SWE/ref/SWE-rebench-V2"
)
SWESMITH_PREFIXES = ("swe_smith",)
SWEREBENCH_V2_SOURCES = {"swerebenchv2", "swe_rebench_v2", "swerebench_v2", "swe-rebench-v2"}
EVAL_OUTPUT_TAIL_CHARS = 4096
DEFAULT_CLEANUP_TIMEOUT_SEC = int(os.environ.get("SWE_SANDBOX_CLEANUP_TIMEOUT_SEC", "60"))
_TIMING_NORMALIZE_RES = [
    re.compile(r"\s*\[\s*\d+(?:\.\d+)?\s*(?:ms|s)\s*\]\s*$", re.IGNORECASE),
    re.compile(r"\s+in\s+\d+(?:\.\d+)?\s+(?:msec|sec)\b", re.IGNORECASE),
    re.compile(r"\s*\(\s*\d+(?:\.\d+)?\s*(?:ms|s)\s*\)\s*$", re.IGNORECASE),
]
_ANSI_ESCAPE_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
_PYTEST_NODEID_FIRST_STATUS_RE = re.compile(
    r"^(?P<test>\S+::\S+)\s+(?P<status>PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)(?:\s|\[|$)"
)
_PYTEST_STATUS_FIRST_STATUS_RE = re.compile(
    r"^(?P<status>PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\s+(?P<test>\S+::\S+)(?:\s|$)"
)
_JS_TOTAL_SUCCESS_RE = re.compile(r"\bTOTAL:\s*(\d+)\s+SUCCESS\b", re.IGNORECASE)


def _json_loads_maybe(value: Any) -> Any:
    if isinstance(value, str):
        return json.loads(value)
    return value


def _parse_list(value: Any) -> list[Any]:
    try:
        value = _json_loads_maybe(value)
    except Exception:
        return []
    return value if isinstance(value, list) else []


def _normalize_official_test_name(name: str) -> str:
    for pattern in _TIMING_NORMALIZE_RES:
        name = pattern.sub("", name)
    return name.strip()


def _strip_ansi(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text)


def _parse_pytest_verbose_status(log: str) -> dict[str, str]:
    status_map: dict[str, str] = {}
    for raw_line in log.splitlines():
        line = _strip_ansi(raw_line).strip()
        match = _PYTEST_NODEID_FIRST_STATUS_RE.match(line) or _PYTEST_STATUS_FIRST_STATUS_RE.match(line)
        if match:
            status_map[match.group("test")] = match.group("status")
    return status_map


def _pytest_space_truncated_nodeid(test_id: str) -> str:
    if "::" not in test_id:
        return ""
    last_node_sep = test_id.rfind("::")
    param_start = test_id.find("[", last_node_sep)
    if param_start <= last_node_sep or not test_id.endswith("]"):
        return ""
    param_id = test_id[param_start + 1 : -1]
    if not any(ch.isspace() for ch in param_id):
        return ""
    if param_id and param_id[0].isspace():
        return test_id[: param_start + 1]
    tokens = param_id.split(None, 1)
    if not tokens:
        return ""
    first_token = tokens[0]
    return f"{test_id[:param_start + 1]}{first_token}"


def _pytest_passed_summary_count(log: str) -> int:
    for raw_line in reversed(log.splitlines()):
        line = _strip_ansi(raw_line).strip()
        match = re.search(r"=+\s*(\d+)\s+passed\b([^=]*)\bin\s+[\d.]+s(?:\s+\([^)]+\))?\s*=+", line)
        if not match:
            continue
        tail = match.group(2).lower()
        if any(word in tail for word in ("failed", "error", "skipped", "xfailed", "xpassed")):
            continue
        return int(match.group(1))
    return 0


def _js_total_success_summary_count(log: str) -> int:
    count = 0
    for match in _JS_TOTAL_SUCCESS_RE.finditer(_strip_ansi(log)):
        count = int(match.group(1))
    return count


def _swerebench_log_parsers_module():
    root = Path(os.environ.get("SWEREBENCH_V2_REF", str(DEFAULT_SWEREBENCH_V2_REF)))
    for path in (root, root / "lib"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return importlib.import_module("agent.log_parsers")


def _official_parser(log_parser: str):
    if not log_parser:
        return None
    try:
        log_parsers = _swerebench_log_parsers_module()
    except Exception:
        return None
    parser = getattr(log_parsers, "NAME_TO_PARSER", {}).get(log_parser)
    if parser is None:
        parser = getattr(log_parsers, log_parser, None)
    return parser


def grade_official_eval(
    *,
    log_parser: str,
    fail_to_pass: list[str],
    pass_to_pass: list[str],
    stdout: str,
    stderr: str,
) -> dict[str, Any] | None:
    parser = _official_parser(log_parser)
    if parser is None:
        return None
    parser_log = "\n".join([stdout or "", stderr or ""])
    status_map = parser(parser_log)
    if log_parser.startswith("parse_log_pytest"):
        status_map = {**status_map, **_parse_pytest_verbose_status(parser_log)}
    normalized_status_map = {
        _normalize_official_test_name(str(name)): str(status)
        for name, status in status_map.items()
    }
    f2p = [_normalize_official_test_name(str(x)) for x in fail_to_pass]
    p2p = [_normalize_official_test_name(str(x)) for x in pass_to_pass]
    passed_statuses = {"PASSED", "XFAIL"}
    target_tests = set(f2p) | set(p2p)

    def _target_status(test_id: str) -> str | None:
        status = normalized_status_map.get(test_id)
        if status is not None:
            return status
        truncated = _pytest_space_truncated_nodeid(test_id)
        if truncated:
            status = normalized_status_map.get(truncated)
            if status is not None:
                return status
        if test_id.endswith(":"):
            matching_statuses = [
                status
                for name, status in normalized_status_map.items()
                if name != test_id and name.startswith(test_id)
            ]
            if matching_statuses:
                bad_statuses = [status for status in matching_statuses if status not in passed_statuses]
                return bad_statuses[0] if bad_statuses else "PASSED"
        return None

    target_bad_status_seen = any(
        (status := _target_status(test_id)) is not None and status not in passed_statuses
        for test_id in target_tests
    )
    summary_passed_count = _pytest_passed_summary_count(parser_log) if log_parser.startswith("parse_log_pytest") else 0
    js_total_success_count = _js_total_success_summary_count(parser_log) if log_parser.startswith("parse_log_js") else 0
    parser_bad_status_seen = any(status not in passed_statuses for status in normalized_status_map.values())
    can_trust_all_passed_summary = (
        summary_passed_count >= len(f2p) + len(p2p)
        and not target_bad_status_seen
    ) or (
        js_total_success_count > 0
        and not target_bad_status_seen
        and not parser_bad_status_seen
    )

    def _test_passed(test_id: str) -> bool:
        status = _target_status(test_id)
        return status in passed_statuses or (status is None and can_trust_all_passed_summary)

    f2p_passed = [test_id for test_id in f2p if _test_passed(test_id)]
    p2p_failed = [test_id for test_id in p2p if not _test_passed(test_id)]
    resolved = len(f2p_passed) == len(f2p) and not p2p_failed
    return {
        "resolved": resolved,
        "reward": 1.0 if resolved else 0.0,
        "parser": log_parser,
        "status_map": normalized_status_map,
        "pytest_passed_summary_count": summary_passed_count,
        "js_total_success_summary_count": js_total_success_count,
        "trusted_all_passed_summary": can_trust_all_passed_summary,
        "official_tests_status": {
            "FAIL_TO_PASS": {
                "success": f2p_passed,
                "failure": [test_id for test_id in f2p if test_id not in f2p_passed],
                "total": len(f2p),
            },
            "PASS_TO_PASS": {
                "success": [test_id for test_id in p2p if test_id not in p2p_failed],
                "failure": p2p_failed,
                "total": len(p2p),
            },
        },
    }


def _is_swerebench_v2_source(value: Any) -> bool:
    return str(value or "").strip().lower() in SWEREBENCH_V2_SOURCES


def _tail_text(value: Any, *, limit: int = EVAL_OUTPUT_TAIL_CHARS) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[-limit:]


async def _apply_gold_patch_with_diagnostics(
    ev: Any,
    rollout_sandbox: Any,
    workdir: str,
    diff_text: str,
) -> tuple[bool, str, str]:
    if not hasattr(ev, "write_file") or not hasattr(ev, "exec"):
        applied = await rollout_sandbox._apply_diff(ev, workdir, diff_text)
        return bool(applied), "", ""

    patch_path = "/workspace/__cagent_patch__.diff"
    await ev.write_file(patch_path, diff_text, user="agent")
    last_out = ""
    last_err = ""
    for cmd in [
        f"cd {shlex.quote(workdir)} && git apply --3way --ignore-space-change --ignore-whitespace --whitespace=nowarn {patch_path}",
        f"cd {shlex.quote(workdir)} && git apply --ignore-space-change --ignore-whitespace --whitespace=nowarn {patch_path}",
        f"cd {shlex.quote(workdir)} && patch -p1 --no-backup-if-mismatch < {patch_path}",
    ]:
        ec, out, err = await ev.exec(cmd, user="agent", check=False, timeout=120)
        last_out = out or ""
        last_err = err or ""
        if ec == 0:
            return True, last_out, last_err
    if "different line endings" in f"{last_out}\n{last_err}".lower():
        reset_cmd = f"cd {shlex.quote(workdir)} && git reset --hard && git clean -fd"
        await ev.exec(reset_cmd, user="agent", check=False, timeout=120)
        normalize_cmd = (
            f"cd {shlex.quote(workdir)} && "
            "python - <<'PY'\n"
            "from pathlib import Path\n"
            "for path in Path('.').rglob('*'):\n"
            "    if not path.is_file() or '.git' in path.parts:\n"
            "        continue\n"
            "    try:\n"
            "        data = path.read_bytes()\n"
            "    except OSError:\n"
            "        continue\n"
            "    if b'\\0' in data or (b'\\r' not in data):\n"
            "        continue\n"
            "    try:\n"
            "        data.decode('utf-8')\n"
            "    except UnicodeDecodeError:\n"
            "        continue\n"
            "    path.write_bytes(data.replace(b'\\r\\n', b'\\n').replace(b'\\r', b'\\n'))\n"
            "PY"
        )
        await ev.exec(normalize_cmd, user="agent", check=False, timeout=120)
        for cmd in [
            f"cd {shlex.quote(workdir)} && git apply --3way --ignore-space-change --ignore-whitespace --whitespace=nowarn {patch_path}",
            f"cd {shlex.quote(workdir)} && git apply --ignore-space-change --ignore-whitespace --whitespace=nowarn {patch_path}",
            f"cd {shlex.quote(workdir)} && patch -p1 --no-backup-if-mismatch < {patch_path}",
        ]:
            ec, out, err = await ev.exec(cmd, user="agent", check=False, timeout=120)
            last_out = out or ""
            last_err = err or ""
            if ec == 0:
                return True, last_out, last_err
    return False, last_out, last_err


def is_swesmith_data_source(data_source: str) -> bool:
    ds = (data_source or "").strip().lower()
    return any(ds.startswith(prefix) for prefix in SWESMITH_PREFIXES)


_HUNK_RE = re.compile(r"@@ -(\d+(?:,\d+)?) \+(\d+(?:,\d+)?) @@(.*)")


def _split_nl(s: str) -> tuple[str, str]:
    if s.endswith("\r\n"):
        return s[:-2], "\r\n"
    if s.endswith("\n"):
        return s[:-1], "\n"
    return s, ""


def reverse_patch(patch: str) -> str:
    if not patch:
        return ""
    out: list[str] = []
    for line in patch.splitlines(keepends=True):
        body, nl = _split_nl(line)
        if body.startswith("diff --git "):
            out.append(line)
        elif body.startswith("new file mode "):
            out.append("deleted file mode " + body[len("new file mode ") :] + nl)
        elif body.startswith("deleted file mode "):
            out.append("new file mode " + body[len("deleted file mode ") :] + nl)
        elif body.startswith("rename from "):
            out.append("rename to " + body[len("rename from ") :] + nl)
        elif body.startswith("rename to "):
            out.append("rename from " + body[len("rename to ") :] + nl)
        elif body.startswith("--- a/") or body.startswith("--- b/"):
            path = body.split("/", 1)[1] if "/" in body else body[6:]
            out.append(f"--- a/{path}{nl}")
        elif body.startswith("+++ b/") or body.startswith("+++ a/"):
            path = body.split("/", 1)[1] if "/" in body else body[6:]
            out.append(f"+++ b/{path}{nl}")
        elif body.startswith("@@"):
            m = _HUNK_RE.match(body)
            if m:
                old_range, new_range, rest = m.group(1), m.group(2), m.group(3)
                out.append(f"@@ -{new_range} +{old_range} @@{rest}{nl}")
            else:
                out.append(line)
        elif body.startswith("+"):
            out.append("-" + body[1:] + nl)
        elif body.startswith("-"):
            out.append("+" + body[1:] + nl)
        else:
            out.append(line)
    return "".join(out)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        f.flush()


def prepare_stream_files(output_dir: Path, *, num_repeats: int) -> None:
    _write_jsonl(output_dir / "results.jsonl", [])
    _write_jsonl(output_dir / "failures.jsonl", [])
    for run_idx in range(1, num_repeats + 1):
        _write_jsonl(output_dir / f"results_run_{run_idx}.jsonl", [])


def load_env_file(path: str | Path) -> None:
    p = Path(path)
    if not p.exists():
        return
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip("'\"")
        if key:
            os.environ.setdefault(key, value)


def load_prompt_rows(
    path: str | Path,
    *,
    start_index: int = 0,
    limit: int = 0,
    instance_id: str = "",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            row["_row_index"] = idx
            md = row.get("metadata") or {}
            if instance_id and md.get("instance_id") != instance_id:
                continue
            if not instance_id and idx < start_index:
                continue
            rows.append(row)
            if limit > 0 and len(rows) >= limit:
                break
    return rows


def load_parquet_rows(
    path: str | Path,
    *,
    start_index: int = 0,
    limit: int = 0,
    instance_id: str = "",
) -> list[dict[str, Any]]:
    import pandas as pd

    df = pd.read_parquet(path)
    rows: list[dict[str, Any]] = []
    for idx in range(start_index, len(df)):
        raw = df.iloc[idx].to_dict()
        try:
            extra = dict(_json_loads_maybe(raw.get("extra_info")))
            reward_model = dict(_json_loads_maybe(raw.get("reward_model")))
        except Exception:
            continue
        iid = str(extra.get("instance_id") or reward_model.get("instance_id") or f"row_{idx}")
        if instance_id and iid != instance_id:
            continue

        fail_to_pass = [str(x) for x in _parse_list(extra.get("FAIL_TO_PASS", []))]
        pass_to_pass = [str(x) for x in _parse_list(extra.get("PASS_TO_PASS", []))]
        test_patch = str(reward_model.get("test_patch") or extra.get("test_patch") or "")
        data_source = str(raw.get("data_source") or extra.get("data_source") or "")
        gold_patch = _gold_from_reward_model(reward_model)
        metadata = {
            "instance_id": iid,
            "image": str((extra.get("sandbox_overrides") or {}).get("docker_image") or ""),
            "workdir": str(extra.get("workdir") or "/testbed"),
            "problem_statement": str(extra.get("problem_statement") or raw.get("prompt") or ""),
            "language": str(extra.get("language") or raw.get("language") or ""),
            "pre_commands": extra.get("pre_commands") or "",
            "eval_cmd": build_eval_cmd(
                test_patch=test_patch,
                fail_to_pass=fail_to_pass,
                pass_to_pass=pass_to_pass,
                repo=str(extra.get("repo") or ""),
                version=str(extra.get("version") or ""),
            ),
            "swebench": {
                "repo": extra.get("repo"),
                "base_commit": extra.get("base_commit"),
                "version": extra.get("version"),
                "fail_to_pass": fail_to_pass,
                "pass_to_pass": pass_to_pass,
                "test_patch_b64": _b64(test_patch) if test_patch else "",
            },
            "cc_source": {
                "data_path": str(path),
                "instance_index": idx,
                "agent_name": raw.get("agent_name"),
            },
            "data_source": data_source,
            "swe_smith_bug_patch": gold_patch if is_swesmith_data_source(data_source) else "",
        }
        rows.append(
            {
                "prompt": raw.get("prompt"),
                "label": iid,
                "data_source": data_source,
                "metadata": metadata,
                "reward_model": reward_model,
                "_row_index": idx,
            }
        )
        if limit > 0 and len(rows) >= limit:
            break
    return rows


def _gold_from_reward_model(reward_model: Any) -> str:
    try:
        reward_model = dict(_json_loads_maybe(reward_model))
    except Exception:
        return ""
    gt = reward_model.get("ground_truth")
    if isinstance(gt, str):
        try:
            gt = json.loads(gt)
        except Exception:
            gt = {}
    if isinstance(gt, dict):
        return str(gt.get("gold_patch") or reward_model.get("gold_patch") or "")
    return str(reward_model.get("gold_patch") or "")


def _gold_from_source_parquet(
    *,
    row: dict[str, Any],
    source_parquet: str,
) -> tuple[str, str]:
    md = row.get("metadata") or {}
    cc_source = md.get("cc_source") or {}
    data_path = source_parquet or cc_source.get("data_path") or md.get("data_path") or ""
    if not data_path:
        return "", ""

    import pandas as pd

    df = pd.read_parquet(data_path)
    instance_idx = cc_source.get("instance_index", md.get("instance_index"))
    instance_id = md.get("instance_id") or row.get("label") or ""

    candidates = []
    if instance_idx is not None:
        try:
            candidates.append(df.iloc[int(instance_idx)])
        except Exception:
            pass
    if instance_id:
        for _, r in df.iterrows():
            try:
                extra = dict(_json_loads_maybe(r.get("extra_info")))
            except Exception:
                extra = {}
            if extra.get("instance_id") == instance_id:
                candidates.append(r)
                break

    for cand in candidates:
        patch = _gold_from_reward_model(cand.get("reward_model"))
        if patch:
            return patch, str(cand.get("data_source", ""))
    return "", ""


def extract_gold_patch(row: dict[str, Any], *, source_parquet: str = "") -> tuple[str, str]:
    md = row.get("metadata") or {}
    candidates = [
        row.get("gold_patch"),
        md.get("gold_patch"),
        (md.get("swebench") or {}).get("gold_patch"),
        _gold_from_reward_model(row.get("reward_model")),
    ]
    for cand in candidates:
        if cand:
            return str(cand), str(row.get("data_source") or md.get("data_source") or "")
    return _gold_from_source_parquet(row=row, source_parquet=source_parquet)


def build_eval_jobs(
    rows: list[dict[str, Any]],
    *,
    num_repeats: int,
    source_parquet: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    jobs: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    for run_idx in range(1, num_repeats + 1):
        for pos, row in enumerate(rows):
            md = row.get("metadata") or {}
            swebench = md.get("swebench") or {}
            official_eval = dict(md.get("official_eval") or {})
            gold_patch, source_data_source = extract_gold_patch(
                row,
                source_parquet=source_parquet,
            )
            data_source = str(
                source_data_source
                or md.get("data_source")
                or row.get("data_source")
                or (md.get("cc_source") or {}).get("data_source")
                or ""
            )
            if official_eval and _is_swerebench_v2_source(data_source):
                official_eval.setdefault("install_in_eval", False)
                official_eval.setdefault("run_user", "root")
            eval_patch = gold_patch
            swe_smith_bug_patch = str(md.get("swe_smith_bug_patch") or "")
            if swe_smith_bug_patch:
                eval_patch = reverse_patch(swe_smith_bug_patch)
            elif is_swesmith_data_source(data_source):
                swe_smith_bug_patch = gold_patch
                eval_patch = reverse_patch(gold_patch)
            base = {
                "row_index": row.get("_row_index", pos),
                "run_idx": run_idx,
                "instance_id": md.get("instance_id") or row.get("label") or f"row_{pos}",
                "repo": swebench.get("repo") or md.get("repo") or "",
                "version": swebench.get("version") or md.get("version") or "",
                "base_commit": swebench.get("base_commit") or md.get("base_commit") or "",
                "image": md.get("image") or "",
                "workdir": md.get("workdir") or "",
                "language": md.get("language") or swebench.get("language") or "",
                "eval_cmd": official_eval_cmd(official_eval)
                or eval_cmd_from_swebench_metadata(swebench, md.get("eval_cmd") or ""),
                "eval_user": str(official_eval.get("run_user") or "agent"),
                "swepro": md.get("swepro"),
                "pre_commands": md.get("pre_commands") or None,
                "official_eval": official_eval,
                "fail_to_pass": [str(x) for x in _parse_list(swebench.get("fail_to_pass", []))],
                "pass_to_pass": [str(x) for x in _parse_list(swebench.get("pass_to_pass", []))],
                "gold_patch": eval_patch,
                "gold_patch_chars": len(eval_patch),
                "source_data_source": data_source,
                "swe_smith_bug_patch": swe_smith_bug_patch,
                "swe_smith_bug_patch_chars": len(swe_smith_bug_patch),
                "f2p_expected_total": len(_parse_list(swebench.get("fail_to_pass", []))),
                "p2p_expected_total": len(_parse_list(swebench.get("pass_to_pass", []))),
            }
            if not gold_patch:
                missing.append({**base, "reason": "missing_gold_patch"})
                continue
            if not base["image"] or not base["workdir"] or not (base["eval_cmd"] or base["swepro"]):
                missing.append({**base, "reason": "missing_rollout_eval_metadata"})
                continue
            jobs.append(base)
    return jobs, missing


def _result_number(result: dict[str, Any], key: str) -> float:
    try:
        return float(result.get(key, 0.0) or 0.0)
    except Exception:
        return 0.0


def _percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "min": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    vals = sorted(values)

    def pct(p: float) -> float:
        if len(vals) == 1:
            return vals[0]
        idx = (len(vals) - 1) * p
        lo = int(idx)
        hi = min(lo + 1, len(vals) - 1)
        frac = idx - lo
        return vals[lo] * (1.0 - frac) + vals[hi] * frac

    return {
        "count": len(vals),
        "min": vals[0],
        "p50": pct(0.50),
        "p90": pct(0.90),
        "p95": pct(0.95),
        "p99": pct(0.99),
        "max": vals[-1],
    }


def build_timing_summary(
    records: list[dict[str, Any]],
    *,
    elapsed_seconds: float,
    total_tasks: int,
    slowest_limit: int = 20,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    results = [r.get("reward_result") or {} for r in records]
    walls = [_result_number(r, "wall_elapsed_sec") for r in results]
    provisions = [_result_number(r, "provision_elapsed_sec") for r in results]
    setups = [_result_number(r, "setup_elapsed_sec") for r in results]
    applies = [_result_number(r, "apply_elapsed_sec") for r in results]
    evals = [_result_number(r, "eval_script_elapsed_sec") for r in results]
    grades = [_result_number(r, "grade_elapsed_sec") for r in results]

    summary = {
        "total_tasks": total_tasks,
        "records_with_results": len(records),
        "resolved_tasks": sum(1 for r in results if r.get("test_resolved")),
        "applied_cleanly_tasks": sum(1 for r in results if r.get("applied_cleanly")),
        "timed_out_tasks": sum(1 for r in results if r.get("test_timed_out") or r.get("test_exec_timed_out")),
        "elapsed_seconds": elapsed_seconds,
        "throughput_tasks_per_sec": (total_tasks / elapsed_seconds) if elapsed_seconds > 0 else 0.0,
        "mean_wall_elapsed_sec": statistics.mean(walls) if walls else 0.0,
        "wall_elapsed_sec": _percentiles(walls),
        "provision_elapsed_sec": _percentiles(provisions),
        "setup_elapsed_sec": _percentiles(setups),
        "apply_elapsed_sec": _percentiles(applies),
        "eval_script_elapsed_sec": _percentiles(evals),
        "grade_elapsed_sec": _percentiles(grades),
        "phase_totals_sec": {
            "provision": sum(provisions),
            "setup": sum(setups),
            "apply": sum(applies),
            "eval_script": sum(evals),
            "grade": sum(grades),
        },
    }

    slowest = []
    for rec in sorted(
        records, key=lambda r: _result_number(r.get("reward_result") or {}, "wall_elapsed_sec"), reverse=True
    ):
        rr = rec.get("reward_result") or {}
        slowest.append(
            {
                "instance_id": rec.get("instance_id"),
                "run_idx": rec.get("run_idx"),
                "wall_elapsed_sec": _result_number(rr, "wall_elapsed_sec"),
                "provision_elapsed_sec": _result_number(rr, "provision_elapsed_sec"),
                "setup_elapsed_sec": _result_number(rr, "setup_elapsed_sec"),
                "apply_elapsed_sec": _result_number(rr, "apply_elapsed_sec"),
                "eval_script_elapsed_sec": _result_number(rr, "eval_script_elapsed_sec"),
                "grade_elapsed_sec": _result_number(rr, "grade_elapsed_sec"),
                "test_resolved": bool(rr.get("test_resolved")),
                "test_timed_out": bool(rr.get("test_timed_out") or rr.get("test_exec_timed_out")),
                "test_attempts": int(rr.get("test_attempts") or 1),
            }
        )
        if len(slowest) >= slowest_limit:
            break
    return summary, slowest


def summarize_results(records: list[dict[str, Any]], missing: list[dict[str, Any]]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    by_repo: dict[str, Counter[str]] = defaultdict(Counter)
    failures: list[dict[str, Any]] = []
    for rec in records:
        rr = rec.get("reward_result") or {}
        repo = rec.get("repo") or "unknown"
        resolved = bool(rr.get("test_resolved"))
        applied = bool(rr.get("applied_cleanly"))
        timed_out = bool(rr.get("test_timed_out") or rr.get("test_exec_timed_out"))
        cleanup_timed_out = bool(rr.get("sandbox_cleanup_timed_out"))
        cleanup_error = str(rr.get("sandbox_cleanup_error") or "")
        error = str(rr.get("test_error") or "")
        counts["total"] += 1
        counts["resolved"] += int(resolved)
        counts["unresolved"] += int(not resolved)
        counts["applied_cleanly"] += int(applied)
        counts["apply_failed"] += int(not applied)
        counts["timed_out"] += int(timed_out)
        counts["errors"] += int(bool(error))
        counts["sandbox_cleanup_timed_out"] += int(cleanup_timed_out)
        counts["sandbox_cleanup_errors"] += int(bool(cleanup_error))
        by_repo[repo]["total"] += 1
        by_repo[repo]["resolved"] += int(resolved)
        by_repo[repo]["timed_out"] += int(timed_out)
        by_repo[repo]["sandbox_cleanup_timed_out"] += int(cleanup_timed_out)
        failure = failure_record_from_result_record(rec)
        if failure is not None:
            failures.append(failure)
    counts["missing_or_invalid"] = len(missing)
    return {
        "counts": dict(counts),
        "by_repo": {k: dict(v) for k, v in by_repo.items()},
        "failures": failures,
        "missing": missing,
    }


def result_record_from_job(job: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    rec = {k: v for k, v in job.items() if k not in {"gold_patch", "swe_smith_bug_patch", "swepro", "_boot_sem"}}
    rec["reward_result"] = result
    return rec


def failure_record_from_result_record(rec: dict[str, Any]) -> dict[str, Any] | None:
    rr = rec.get("reward_result") or {}
    resolved = bool(rr.get("test_resolved"))
    applied = bool(rr.get("applied_cleanly"))
    timed_out = bool(rr.get("test_timed_out") or rr.get("test_exec_timed_out"))
    cleanup_timed_out = bool(rr.get("sandbox_cleanup_timed_out"))
    error = str(rr.get("test_error") or "")
    cleanup_error = str(rr.get("sandbox_cleanup_error") or "")
    if resolved and applied and not timed_out and not error and not cleanup_timed_out and not cleanup_error:
        return None
    return {
        "row_index": rec.get("row_index"),
        "run_idx": rec.get("run_idx"),
        "instance_id": rec.get("instance_id"),
        "repo": rec.get("repo") or "unknown",
        "test_resolved": resolved,
        "applied_cleanly": applied,
        "test_timed_out": timed_out,
        "test_error": error[:1200],
        "test_stdout_tail": str(rr.get("test_stdout_tail") or "")[:EVAL_OUTPUT_TAIL_CHARS],
        "test_stderr_tail": str(rr.get("test_stderr_tail") or "")[:EVAL_OUTPUT_TAIL_CHARS],
        "sandbox_cleanup_timed_out": cleanup_timed_out,
        "sandbox_cleanup_error": cleanup_error[:1200],
    }


def write_streamed_result(output_dir: Path, job: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    rec = result_record_from_job(job, result)
    _append_jsonl(output_dir / "results.jsonl", rec)
    _append_jsonl(output_dir / f"results_run_{int(rec.get('run_idx') or 1)}.jsonl", rec)
    failure = failure_record_from_result_record(rec)
    if failure is not None:
        _append_jsonl(output_dir / "failures.jsonl", failure)
    return rec


def _fmt_seconds(seconds: float) -> str:
    seconds = max(0.0, float(seconds or 0.0))
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rem = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m{int(rem):02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h{int(minutes):02d}m"


def format_progress_line(
    *,
    done: int,
    total: int,
    resolved: int,
    applied: int,
    timed_out: int,
    errors: int,
    elapsed: float,
    width: int = 28,
) -> str:
    total = max(1, total)
    frac = min(1.0, max(0.0, done / total))
    filled = int(round(frac * width))
    bar = "#" * filled + "-" * (width - filled)
    rate = done / elapsed if elapsed > 0 else 0.0
    remaining = max(0, total - done)
    eta = remaining / rate if rate > 0 else 0.0
    return (
        f"[gold-eval progress] [{bar}] {done}/{total} ({frac * 100:.1f}%) "
        f"resolved={resolved} applied={applied} timed_out={timed_out} errors={errors} "
        f"elapsed={_fmt_seconds(elapsed)} rate={rate:.2f}/s eta={_fmt_seconds(eta)}"
    )


async def _run_gold_eval_in_sandbox(
    ev: Any,
    rollout_sandbox: Any,
    job: dict[str, Any],
    result: dict[str, Any],
    *,
    timeout_sec: int,
) -> dict[str, Any]:
    setup_t0 = time.monotonic()
    initialized = await rollout_sandbox.initialize_swe_workspace(
        ev,
        workdir=job["workdir"],
        swepro=job.get("swepro"),
        pre_commands=job.get("pre_commands"),
        swe_smith_bug_patch=job.get("swe_smith_bug_patch"),
        swebench=job,
        setup_swepro_assets=True,
    )
    result["setup_elapsed_sec"] = time.monotonic() - setup_t0
    if not initialized:
        result["test_error"] = "swe_smith_bug_patch did not apply"
        return result

    base_commit = str(job.get("base_commit") or "").strip()
    if base_commit:
        reset_t0 = time.monotonic()
        reset_cmd = f"cd {shlex.quote(job['workdir'])} && git reset --hard {shlex.quote(base_commit)}"
        reset_ec, reset_out, reset_err = await ev.exec(reset_cmd, user="agent", check=False, timeout=120)
        result["base_reset_elapsed_sec"] = time.monotonic() - reset_t0
        result["base_reset_cleanly"] = reset_ec == 0
        if reset_ec != 0:
            result["test_error"] = "git reset to base_commit failed"
            result["test_stdout_tail"] = _tail_text(reset_out)
            result["test_stderr_tail"] = _tail_text(reset_err)
            return result

    apply_t0 = time.monotonic()
    applied, apply_out, apply_err = await _apply_gold_patch_with_diagnostics(
        ev,
        rollout_sandbox,
        job["workdir"],
        job["gold_patch"],
    )
    result["apply_elapsed_sec"] = time.monotonic() - apply_t0
    result["applied_cleanly"] = bool(applied)
    if not applied:
        result["test_error"] = "gold patch did not apply"
        result["test_stdout_tail"] = _tail_text(apply_out)
        result["test_stderr_tail"] = _tail_text(apply_err)
        return result

    eval_t0 = time.monotonic()
    grade: dict[str, Any] | None = None
    if job.get("swepro"):
        reward, solved = await rollout_sandbox._run_swepro(
            ev,
            job["workdir"],
            job["swepro"],
            timeout_sec,
        )
    else:
        eval_result = await rollout_sandbox._run_eval_cmd(
            ev,
            job["workdir"],
            job["eval_cmd"],
            timeout_sec,
            language=job.get("language") or "",
            run_user=job.get("eval_user") or "agent",
        )
        reward, solved = eval_result[:2]
        if len(eval_result) >= 3:
            result["test_stdout_tail"] = _tail_text(eval_result[2])
        if len(eval_result) >= 4:
            result["test_stderr_tail"] = _tail_text(eval_result[3])
        stdout = str(eval_result[2] if len(eval_result) >= 3 else "")
        stderr = str(eval_result[3] if len(eval_result) >= 4 else "")
        official_eval = job.get("official_eval") or {}
        grade = grade_official_eval(
            log_parser=str(official_eval.get("log_parser") or ""),
            fail_to_pass=[str(x) for x in job.get("fail_to_pass") or []],
            pass_to_pass=[str(x) for x in job.get("pass_to_pass") or []],
            stdout=stdout,
            stderr=stderr,
        )
        if grade is None:
            grade = grade_swebench_eval(
                repo=str(job.get("repo") or ""),
                instance_id=str(job.get("instance_id") or ""),
                fail_to_pass=[str(x) for x in job.get("fail_to_pass") or []],
                pass_to_pass=[str(x) for x in job.get("pass_to_pass") or []],
                stdout=stdout,
                stderr=stderr,
            )
    result["eval_script_elapsed_sec"] = time.monotonic() - eval_t0
    grade_t0 = time.monotonic()
    if grade is not None:
        reward = grade["reward"]
        solved = grade["resolved"]
        result["swebench_grade"] = grade
    result["grade_elapsed_sec"] = time.monotonic() - grade_t0
    result["reward"] = float(reward)
    result["test_resolved"] = bool(solved)
    return result


async def _close_sandbox(
    sandbox_cm: Any,
    result: dict[str, Any],
    *,
    cleanup_timeout_sec: float,
) -> None:
    cleanup_t0 = time.monotonic()
    try:
        await asyncio.wait_for(
            sandbox_cm.__aexit__(None, None, None),
            timeout=max(0.1, float(cleanup_timeout_sec)),
        )
    except asyncio.TimeoutError:
        result["sandbox_cleanup_timed_out"] = True
        result["sandbox_cleanup_error"] = f"sandbox cleanup timed out after {cleanup_timeout_sec:g}s"
    except Exception as e:
        result["sandbox_cleanup_error"] = f"{type(e).__name__}: {e}"
    finally:
        result["sandbox_cleanup_elapsed_sec"] = time.monotonic() - cleanup_t0


async def evaluate_gold_job(
    job: dict[str, Any],
    *,
    timeout_sec: int,
    cleanup_timeout_sec: float = DEFAULT_CLEANUP_TIMEOUT_SEC,
) -> dict[str, Any]:
    from examples.coding_agent_rl import sandbox as rollout_sandbox

    wall_t0 = time.monotonic()
    boot_sem = job.get("_boot_sem")
    result: dict[str, Any] = {
        "reward": 0.0,
        "test_resolved": False,
        "applied_cleanly": False,
        "test_timed_out": False,
        "test_attempts": 1,
    }
    sandbox_cm = None
    try:
        provision_t0 = time.monotonic()
        if boot_sem is None:
            sandbox_cm = rollout_sandbox.make_sandbox(job["image"])
            ev = await sandbox_cm.__aenter__()
            result["provision_elapsed_sec"] = time.monotonic() - provision_t0
            return await _run_gold_eval_in_sandbox(
                ev,
                rollout_sandbox,
                job,
                result,
                timeout_sec=timeout_sec,
            )

        await boot_sem.acquire()
        try:
            sandbox_cm = rollout_sandbox.make_sandbox(job["image"])
            ev = await sandbox_cm.__aenter__()
        finally:
            boot_sem.release()
        result["provision_elapsed_sec"] = time.monotonic() - provision_t0
        return await _run_gold_eval_in_sandbox(
            ev,
            rollout_sandbox,
            job,
            result,
            timeout_sec=timeout_sec,
        )
    except asyncio.TimeoutError as e:
        result["test_timed_out"] = True
        result["test_exec_timed_out"] = True
        result["test_error"] = f"TimeoutError: {e}"
        return result
    except Exception as e:
        result["test_error"] = f"{type(e).__name__}: {e}"
        return result
    finally:
        if sandbox_cm is not None:
            await _close_sandbox(
                sandbox_cm,
                result,
                cleanup_timeout_sec=cleanup_timeout_sec,
            )
        result["wall_elapsed_sec"] = time.monotonic() - wall_t0
        result.setdefault("provision_elapsed_sec", 0.0)
        result.setdefault("setup_elapsed_sec", 0.0)
        result.setdefault("apply_elapsed_sec", 0.0)
        result.setdefault("eval_script_elapsed_sec", 0.0)
        result.setdefault("grade_elapsed_sec", 0.0)
        result.setdefault("sandbox_cleanup_elapsed_sec", 0.0)


async def evaluate_jobs(
    jobs: list[dict[str, Any]],
    *,
    concurrency: int,
    timeout_sec: int,
    boot_concurrency: int = 0,
    progress_interval: int = 0,
    cleanup_timeout_sec: float = DEFAULT_CLEANUP_TIMEOUT_SEC,
    on_result: Callable[[int, dict[str, Any], dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(max(1, concurrency))
    boot_sem = asyncio.Semaphore(max(1, boot_concurrency or concurrency))
    total = len(jobs)
    started = time.monotonic()
    counts: Counter[str] = Counter()
    results: list[dict[str, Any] | None] = [None] * total

    async def one(idx: int, job: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        async with sem:
            job = {**job, "_boot_sem": boot_sem}
            return idx, await evaluate_gold_job(
                job,
                timeout_sec=timeout_sec,
                cleanup_timeout_sec=cleanup_timeout_sec,
            )

    tasks = [asyncio.create_task(one(idx, job)) for idx, job in enumerate(jobs)]
    for completed, task in enumerate(asyncio.as_completed(tasks), 1):
        idx, result = await task
        results[idx] = result
        if on_result is not None:
            on_result(idx, jobs[idx], result)
        counts["resolved"] += int(bool(result.get("test_resolved")))
        counts["applied"] += int(bool(result.get("applied_cleanly")))
        counts["timed_out"] += int(bool(result.get("test_timed_out") or result.get("test_exec_timed_out")))
        counts["errors"] += int(bool(result.get("test_error")))
        if progress_interval > 0 and (completed == total or completed % progress_interval == 0):
            print(
                format_progress_line(
                    done=completed,
                    total=total,
                    resolved=counts["resolved"],
                    applied=counts["applied"],
                    timed_out=counts["timed_out"],
                    errors=counts["errors"],
                    elapsed=time.monotonic() - started,
                ),
                flush=True,
            )

    return [r for r in results if r is not None]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="Rollout prompt JSONL.")
    parser.add_argument("--data-parquet", default="", help="AGS parquet with extra_info/reward_model fields.")
    parser.add_argument("--source-parquet", default="", help="Optional parquet containing reward_model.gold_patch.")
    parser.add_argument("--env-file", default=str(DEFAULT_ENV))
    parser.add_argument("--instance-id", default="")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--num-repeats", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument(
        "--boot-concurrency",
        type=int,
        default=0,
        help="Maximum concurrent sandbox starts; defaults to --concurrency.",
    )
    parser.add_argument("--eval-timeout", type=int, default=int(os.environ.get("SWE_EVAL_TIMEOUT_SEC", "600")))
    parser.add_argument(
        "--cleanup-timeout",
        type=float,
        default=DEFAULT_CLEANUP_TIMEOUT_SEC,
        help="Maximum seconds to wait for sandbox cleanup after each eval.",
    )
    parser.add_argument(
        "--progress-interval", type=int, default=10, help="Print progress every N completed jobs; 0 disables it."
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--slowest-limit", type=int, default=20)
    parser.add_argument("--require-all-solved", action="store_true")
    args = parser.parse_args()

    if args.env_file:
        load_env_file(args.env_file)
    os.environ.setdefault("SLIME_AGENT_SANDBOX_BACKEND", "ags")

    if args.data_parquet:
        rows = load_parquet_rows(
            args.data_parquet,
            start_index=args.start_index,
            limit=args.limit,
            instance_id=args.instance_id,
        )
    else:
        rows = load_prompt_rows(
            args.data,
            start_index=args.start_index,
            limit=args.limit,
            instance_id=args.instance_id,
        )
    if not rows:
        raise SystemExit("No prompt rows selected.")
    jobs, missing = build_eval_jobs(rows, num_repeats=args.num_repeats, source_parquet=args.source_parquet)
    if not jobs:
        raise SystemExit(f"No valid eval jobs selected; missing={len(missing)}")

    output_dir = Path(args.output_dir)
    boot_concurrency = args.boot_concurrency or args.concurrency
    metadata = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "data": args.data,
        "data_parquet": args.data_parquet,
        "source_parquet": args.source_parquet,
        "instance_id": args.instance_id,
        "start_index": args.start_index,
        "limit": args.limit,
        "num_rows_selected": len(rows),
        "num_repeats": args.num_repeats,
        "num_jobs": len(jobs),
        "missing_or_invalid_jobs": len(missing),
        "concurrency": args.concurrency,
        "boot_concurrency": boot_concurrency,
        "eval_timeout": args.eval_timeout,
        "cleanup_timeout": args.cleanup_timeout,
        "progress_interval": args.progress_interval,
        "sandbox_backend": os.environ.get("SLIME_AGENT_SANDBOX_BACKEND", ""),
        "output_dir": str(output_dir),
    }
    _write_json(output_dir / "metadata.json", metadata)
    _write_jsonl(output_dir / "instances.jsonl", jobs)
    if missing:
        _write_jsonl(output_dir / "missing.jsonl", missing)
    prepare_stream_files(output_dir, num_repeats=args.num_repeats)

    print(
        f"[gold-eval] selected rows={len(rows)} jobs={len(jobs)} "
        f"repeats={args.num_repeats} concurrency={args.concurrency} "
        f"boot_concurrency={boot_concurrency} "
        f"backend={metadata['sandbox_backend']} output_dir={output_dir}",
        flush=True,
    )
    t0 = time.monotonic()
    records: list[dict[str, Any]] = []
    by_run: dict[int, list[dict[str, Any]]] = {i: [] for i in range(1, args.num_repeats + 1)}

    def on_result(idx: int, job: dict[str, Any], result: dict[str, Any]) -> None:
        rec = write_streamed_result(output_dir, job, result)
        records.append(rec)
        by_run.setdefault(int(rec.get("run_idx") or 1), []).append(rec)

    results = asyncio.run(
        evaluate_jobs(
            jobs,
            concurrency=args.concurrency,
            boot_concurrency=boot_concurrency,
            timeout_sec=args.eval_timeout,
            cleanup_timeout_sec=args.cleanup_timeout,
            progress_interval=args.progress_interval,
            on_result=on_result,
        )
    )
    elapsed = time.monotonic() - t0

    if len(records) != len(results):
        records = [result_record_from_job(job, result) for job, result in zip(jobs, results)]
        by_run = {i: [] for i in range(1, args.num_repeats + 1)}
        for rec in records:
            by_run.setdefault(int(rec.get("run_idx") or 1), []).append(rec)

    summary = summarize_results(records, missing)
    summary["metadata"] = {
        **metadata,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
    }
    timing, slowest = build_timing_summary(
        records,
        elapsed_seconds=elapsed,
        total_tasks=len(jobs),
        slowest_limit=args.slowest_limit,
    )

    _write_jsonl(output_dir / "slowest_instances.jsonl", slowest)
    _write_json(output_dir / "summary.json", summary)
    _write_json(output_dir / "timing_summary.json", timing)

    counts = summary["counts"]
    print(
        f"[gold-eval] done in {elapsed:.1f}s: total={counts.get('total', 0)} "
        f"resolved={counts.get('resolved', 0)} "
        f"applied={counts.get('applied_cleanly', 0)} "
        f"timed_out={counts.get('timed_out', 0)} "
        f"errors={counts.get('errors', 0)}",
        flush=True,
    )
    print(f"[gold-eval] wrote {output_dir / 'summary.json'}", flush=True)

    if args.require_all_solved and counts.get("resolved", 0) != counts.get("total", 0):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
