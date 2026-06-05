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
import base64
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
from typing import Any


SLIME_DIR = Path(__file__).resolve().parents[2]
if str(SLIME_DIR) not in sys.path:
    sys.path.insert(0, str(SLIME_DIR))

ROOT = Path("/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge")
DEFAULT_ENV = ROOT / "slime/examples/coding_agent_rl/.env"
DEFAULT_DATA = ROOT / "slime_ours/examples/cc/cc_swe493.eval_le300_max.official.jsonl"
SWESMITH_PREFIXES = ("swe_smith",)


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
            out.append("deleted file mode " + body[len("new file mode "):] + nl)
        elif body.startswith("deleted file mode "):
            out.append("new file mode " + body[len("deleted file mode "):] + nl)
        elif body.startswith("rename from "):
            out.append("rename to " + body[len("rename from "):] + nl)
        elif body.startswith("rename to "):
            out.append("rename from " + body[len("rename to "):] + nl)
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


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def build_eval_cmd(*, test_patch: str, fail_to_pass: list[str], pass_to_pass: list[str]) -> str:
    test_ids: list[str] = []
    seen = set()
    for test_id in [*fail_to_pass, *pass_to_pass]:
        if test_id and test_id not in seen:
            seen.add(test_id)
            test_ids.append(str(test_id))
    quoted_ids = " ".join(shlex.quote(x) for x in test_ids)
    chunks = ["set -e"]
    if test_patch:
        chunks.append(f"printf %s {shlex.quote(_b64(test_patch))} | base64 -d > /tmp/swe_test.patch")
        chunks.append("git apply --whitespace=nowarn /tmp/swe_test.patch")
    chunks.append(f"python -m pytest -q {quoted_ids}".rstrip())
    return "; ".join(chunks)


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
            "pre_commands": extra.get("pre_commands") or "",
            "eval_cmd": build_eval_cmd(
                test_patch=test_patch,
                fail_to_pass=fail_to_pass,
                pass_to_pass=pass_to_pass,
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
                "image": md.get("image") or "",
                "workdir": md.get("workdir") or "",
                "eval_cmd": md.get("eval_cmd") or "",
                "swepro": md.get("swepro"),
                "pre_commands": md.get("pre_commands") or None,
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
    for rec in sorted(records, key=lambda r: _result_number(r.get("reward_result") or {}, "wall_elapsed_sec"), reverse=True):
        rr = rec.get("reward_result") or {}
        slowest.append({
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
        })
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
        error = str(rr.get("test_error") or "")
        counts["total"] += 1
        counts["resolved"] += int(resolved)
        counts["unresolved"] += int(not resolved)
        counts["applied_cleanly"] += int(applied)
        counts["apply_failed"] += int(not applied)
        counts["timed_out"] += int(timed_out)
        counts["errors"] += int(bool(error))
        by_repo[repo]["total"] += 1
        by_repo[repo]["resolved"] += int(resolved)
        by_repo[repo]["timed_out"] += int(timed_out)
        if not resolved or not applied or timed_out or error:
            failures.append({
                "row_index": rec.get("row_index"),
                "run_idx": rec.get("run_idx"),
                "instance_id": rec.get("instance_id"),
                "repo": repo,
                "test_resolved": resolved,
                "applied_cleanly": applied,
                "test_timed_out": timed_out,
                "test_error": error[:1200],
            })
    counts["missing_or_invalid"] = len(missing)
    return {
        "counts": dict(counts),
        "by_repo": {k: dict(v) for k, v in by_repo.items()},
        "failures": failures,
        "missing": missing,
    }


async def evaluate_gold_job(job: dict[str, Any], *, timeout_sec: int) -> dict[str, Any]:
    from examples.coding_agent_rl import sandbox as rollout_sandbox

    wall_t0 = time.monotonic()
    result: dict[str, Any] = {
        "reward": 0.0,
        "test_resolved": False,
        "applied_cleanly": False,
        "test_timed_out": False,
        "test_attempts": 1,
    }
    try:
        provision_t0 = time.monotonic()
        async with rollout_sandbox.make_sandbox(job["image"]) as ev:
            result["provision_elapsed_sec"] = time.monotonic() - provision_t0
            setup_t0 = time.monotonic()
            initialized = await rollout_sandbox.initialize_swe_workspace(
                ev,
                workdir=job["workdir"],
                swepro=job.get("swepro"),
                pre_commands=job.get("pre_commands"),
                swe_smith_bug_patch=job.get("swe_smith_bug_patch"),
                setup_swepro_assets=True,
            )
            result["setup_elapsed_sec"] = time.monotonic() - setup_t0
            if not initialized:
                result["test_error"] = "swe_smith_bug_patch did not apply"
                return result

            apply_t0 = time.monotonic()
            applied = await rollout_sandbox._apply_diff(ev, job["workdir"], job["gold_patch"])
            result["apply_elapsed_sec"] = time.monotonic() - apply_t0
            result["applied_cleanly"] = bool(applied)
            if not applied:
                return result

            eval_t0 = time.monotonic()
            if job.get("swepro"):
                reward, solved = await rollout_sandbox._run_swepro(
                    ev,
                    job["workdir"],
                    job["swepro"],
                    timeout_sec,
                )
            else:
                reward, solved = await rollout_sandbox._run_eval_cmd(
                    ev,
                    job["workdir"],
                    job["eval_cmd"],
                    timeout_sec,
                )
            result["eval_script_elapsed_sec"] = time.monotonic() - eval_t0
            result["grade_elapsed_sec"] = 0.0
            result["reward"] = float(reward)
            result["test_resolved"] = bool(solved)
            return result
    except asyncio.TimeoutError as e:
        result["test_timed_out"] = True
        result["test_exec_timed_out"] = True
        result["test_error"] = f"TimeoutError: {e}"
        return result
    except Exception as e:
        result["test_error"] = f"{type(e).__name__}: {e}"
        return result
    finally:
        result["wall_elapsed_sec"] = time.monotonic() - wall_t0
        result.setdefault("provision_elapsed_sec", 0.0)
        result.setdefault("setup_elapsed_sec", 0.0)
        result.setdefault("apply_elapsed_sec", 0.0)
        result.setdefault("eval_script_elapsed_sec", 0.0)
        result.setdefault("grade_elapsed_sec", 0.0)


async def evaluate_jobs(
    jobs: list[dict[str, Any]],
    *,
    concurrency: int,
    timeout_sec: int,
) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(max(1, concurrency))

    async def one(job: dict[str, Any]) -> dict[str, Any]:
        async with sem:
            return await evaluate_gold_job(job, timeout_sec=timeout_sec)

    return await asyncio.gather(*(one(j) for j in jobs))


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
    parser.add_argument("--eval-timeout", type=int, default=int(os.environ.get("SWE_EVAL_TIMEOUT_SEC", "600")))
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
        "eval_timeout": args.eval_timeout,
        "sandbox_backend": os.environ.get("SLIME_AGENT_SANDBOX_BACKEND", ""),
        "output_dir": str(output_dir),
    }
    _write_json(output_dir / "metadata.json", metadata)
    _write_jsonl(output_dir / "instances.jsonl", jobs)
    if missing:
        _write_jsonl(output_dir / "missing.jsonl", missing)

    print(
        f"[gold-eval] selected rows={len(rows)} jobs={len(jobs)} "
        f"repeats={args.num_repeats} concurrency={args.concurrency} "
        f"backend={metadata['sandbox_backend']} output_dir={output_dir}",
        flush=True,
    )
    t0 = time.monotonic()
    results = asyncio.run(evaluate_jobs(jobs, concurrency=args.concurrency, timeout_sec=args.eval_timeout))
    elapsed = time.monotonic() - t0

    records: list[dict[str, Any]] = []
    by_run: dict[int, list[dict[str, Any]]] = {i: [] for i in range(1, args.num_repeats + 1)}
    for job, result in zip(jobs, results):
        rec = {k: v for k, v in job.items() if k not in {"gold_patch", "swe_smith_bug_patch", "swepro"}}
        rec["reward_result"] = result
        records.append(rec)
        by_run[int(job["run_idx"])].append(rec)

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

    _write_jsonl(output_dir / "results.jsonl", records)
    for run_idx, recs in by_run.items():
        _write_jsonl(output_dir / f"results_run_{run_idx}.jsonl", recs)
    _write_jsonl(output_dir / "failures.jsonl", summary["failures"])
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
