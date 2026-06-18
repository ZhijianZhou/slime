#!/usr/bin/env bash
# 4-node AGS launcher for the gold-verified SWE train split.
#
# This wrapper keeps the base launcher unchanged while defaulting rollout data
# to the filtered dataset whose gold patches were verified and whose
# unresolved/timeout instances were excluded.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
SLIME_DIR="${SLIME_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

GOLD_VERIFIED_PROMPT_DATA="${GOLD_VERIFIED_PROMPT_DATA:-/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/SWE/dataset/train/all.gold_verified.train.slime.jsonl}"
EXPECTED_GOLD_VERIFIED_ROWS="${EXPECTED_GOLD_VERIFIED_ROWS:-64298}"
SWE_BENCH_VERIFIED_EVAL_DATA="${SWE_BENCH_VERIFIED_EVAL_DATA:-/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/SWE/dataset/eval/swebench_verified.normalized.eval.slime.jsonl}"
EXPECTED_SWE_BENCH_VERIFIED_EVAL_ROWS="${EXPECTED_SWE_BENCH_VERIFIED_EVAL_ROWS:-484}"

export PROMPT_DATA="${PROMPT_DATA:-${GOLD_VERIFIED_PROMPT_DATA}}"
export EVAL_PROMPT_NAME="${EVAL_PROMPT_NAME:-swebench_verified}"
export EVAL_INTERVAL="${EVAL_INTERVAL:-10}"
export N_SAMPLES_PER_EVAL_PROMPT="${N_SAMPLES_PER_EVAL_PROMPT:-1}"
export EVAL_MAX_RESPONSE_LEN="${EVAL_MAX_RESPONSE_LEN:-32768}"
export EXP_TAG="${EXP_TAG:-claudecode_ags_4nodes_gold_verified}"
CC_PROJECT="${CC_PROJECT:-cc-ags}"
CC_EXPERIMENT="${CC_EXPERIMENT:-${EXP_TAG}}"
LOG_DIR="${LOG_DIR:-/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/${CC_PROJECT}/${CC_EXPERIMENT}}"
RUN_ROOT="${RUN_ROOT:-${LOG_DIR}}"
NORMALIZED_SWE_BENCH_VERIFIED_EVAL_DATA="${NORMALIZED_SWE_BENCH_VERIFIED_EVAL_DATA:-${RUN_ROOT}/eval_data/swebench_verified.normalized.slime.jsonl}"

if [[ -z "${EVAL_PROMPT_DATA:-}" ]]; then
  mkdir -p "$(dirname "${NORMALIZED_SWE_BENCH_VERIFIED_EVAL_DATA}")"
  python3 - "${SWE_BENCH_VERIFIED_EVAL_DATA}" "${NORMALIZED_SWE_BENCH_VERIFIED_EVAL_DATA}" "${EXPECTED_SWE_BENCH_VERIFIED_EVAL_ROWS}" <<'PY'
import json
import sys
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
expected_rows = int(sys.argv[3])

if not src.is_file():
    raise SystemExit(f"SWE_BENCH_VERIFIED_EVAL_DATA does not exist: {src}")

rows = 0
with src.open("r", encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
    for line_no, line in enumerate(fin, 1):
        if not line.strip():
            continue
        rows += 1
        row = json.loads(line)
        metadata = row.get("metadata")
        if not isinstance(metadata, dict):
            raise SystemExit(f"eval row {line_no} metadata must be object")
        metadata = dict(metadata)
        metadata.setdefault("data_source", "swe_bench_verified")
        metadata.setdefault("language", "python")
        cc_source = metadata.get("cc_source") if isinstance(metadata.get("cc_source"), dict) else {}
        cc_source = dict(cc_source)
        cc_source.setdefault("data_source", "swe_bench_verified")
        metadata["cc_source"] = cc_source
        row["metadata"] = metadata
        fout.write(json.dumps(row, ensure_ascii=False) + "\n")

if rows != expected_rows:
    raise SystemExit(f"SWE_BENCH_VERIFIED_EVAL_DATA row count mismatch: expected {expected_rows}, got {rows}")
print(f"[gold-verified launcher] normalized eval data: {dst} rows={rows}")
PY
  export EVAL_PROMPT_DATA="${NORMALIZED_SWE_BENCH_VERIFIED_EVAL_DATA}"
fi

if [[ -z "${SANDBOX_METADATA_FILE:-}" ]]; then
  cat >&2 <<'EOF'
SANDBOX_METADATA_FILE is required.

Set it to the AGS sandbox metadata JSON before launching, for example:
  export SANDBOX_METADATA_FILE=/path/to/ags_sandbox_metadata.json
EOF
  exit 2
fi

python3 - "${PROMPT_DATA}" "${EXPECTED_GOLD_VERIFIED_ROWS}" "${SANDBOX_METADATA_FILE}" "${EVAL_PROMPT_DATA}" "${EXPECTED_SWE_BENCH_VERIFIED_EVAL_ROWS}" <<'PY'
import collections
import json
import sys
from pathlib import Path

prompt_data = Path(sys.argv[1])
expected_rows = int(sys.argv[2])
sandbox_metadata = Path(sys.argv[3])
eval_prompt_data = Path(sys.argv[4])
expected_eval_rows = int(sys.argv[5])

if not prompt_data.is_file():
    raise SystemExit(f"PROMPT_DATA does not exist: {prompt_data}")
if not sandbox_metadata.is_file():
    raise SystemExit(f"SANDBOX_METADATA_FILE does not exist: {sandbox_metadata}")
if not eval_prompt_data.is_file():
    raise SystemExit(f"EVAL_PROMPT_DATA does not exist: {eval_prompt_data}")

rows = 0
data_sources: collections.Counter[str] = collections.Counter()
parsers: collections.Counter[tuple[str, str]] = collections.Counter()
missing = []

with prompt_data.open("r", encoding="utf-8") as f:
    for line_no, line in enumerate(f, 1):
        if not line.strip():
            continue
        rows += 1
        row = json.loads(line)
        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        official_eval = metadata.get("official_eval") if isinstance(metadata.get("official_eval"), dict) else {}
        data_source = str(metadata.get("data_source") or "")
        log_parser = str(official_eval.get("log_parser") or "")
        data_sources[data_source] += 1
        parsers[(data_source, log_parser)] += 1
        if not data_source or not log_parser:
            missing.append((line_no, row.get("label"), data_source, log_parser))

if rows != expected_rows:
    raise SystemExit(f"PROMPT_DATA row count mismatch: expected {expected_rows}, got {rows}")
if missing:
    sample = ", ".join(repr(item) for item in missing[:5])
    raise SystemExit(f"missing data_source/log_parser in {len(missing)} rows; sample={sample}")

required_sources = {"scale_swe", "swe_gym", "swe_rebench_v2", "swe_smith"}
missing_sources = sorted(required_sources - set(data_sources))
if missing_sources:
    raise SystemExit(f"PROMPT_DATA missing expected data_source values: {missing_sources}")

eval_rows = 0
eval_missing = []
eval_data_sources: collections.Counter[str] = collections.Counter()
with eval_prompt_data.open("r", encoding="utf-8") as f:
    for line_no, line in enumerate(f, 1):
        if not line.strip():
            continue
        eval_rows += 1
        row = json.loads(line)
        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        data_source = str(metadata.get("data_source") or "")
        if data_source:
            eval_data_sources[data_source] += 1
        if not row.get("prompt") or "label" not in row or not metadata or not data_source:
            eval_missing.append(line_no)

if eval_rows != expected_eval_rows:
    raise SystemExit(f"EVAL_PROMPT_DATA row count mismatch: expected {expected_eval_rows}, got {eval_rows}")
if eval_missing:
    sample = ", ".join(str(line_no) for line_no in eval_missing[:5])
    raise SystemExit(
        f"EVAL_PROMPT_DATA has invalid slime rows or missing metadata.data_source in "
        f"{len(eval_missing)} rows; sample line_no={sample}"
    )

print("[gold-verified launcher] PROMPT_DATA ok")
print(f"[gold-verified launcher] rows={rows}")
print("[gold-verified launcher] data_source=" + json.dumps(dict(sorted(data_sources.items())), sort_keys=True))
print(f"[gold-verified launcher] parser_pairs={len(parsers)}")
print("[gold-verified launcher] EVAL_PROMPT_DATA ok")
print(f"[gold-verified launcher] eval_rows={eval_rows}")
print("[gold-verified launcher] eval_data_source=" + json.dumps(dict(sorted(eval_data_sources.items())), sort_keys=True))
PY

echo "[gold-verified launcher] EXP_TAG=${EXP_TAG}"
echo "[gold-verified launcher] SANDBOX_METADATA_FILE=${SANDBOX_METADATA_FILE}"
echo "[gold-verified launcher] EVAL_PROMPT_DATA=${EVAL_PROMPT_DATA}"
echo "[gold-verified launcher] EVAL_PROMPT_NAME=${EVAL_PROMPT_NAME}"
echo "[gold-verified launcher] EVAL_INTERVAL=${EVAL_INTERVAL}"

if [[ "${GOLD_VERIFIED_VALIDATE_ONLY:-0}" == "1" ]]; then
  echo "[gold-verified launcher] validation-only mode; not launching training"
  exit 0
fi

exec "${SCRIPT_DIR}/run_qwen36_35b_a3b_swe_4nodes_ags.sh" "$@"
