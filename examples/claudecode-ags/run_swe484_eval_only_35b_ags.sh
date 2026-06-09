#!/usr/bin/env bash
# Roll out the 484 SWE-bench Verified samples once and summarize reward/F2P/P2P.
#
# This uses slime's rollout-only path:
#   train.py --debug-rollout-only
#
# Megatron training actors are skipped. The HF checkpoint is still required for
# tokenizer loading and SGLang inference.

set -euo pipefail

ROOT="${ROOT:-/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge}"
SLIME_DIR="${SLIME_DIR:-${ROOT}/slime}"
ENV_FILE="${ENV_FILE:-${SLIME_DIR}/examples/coding_agent_rl/.env}"
PROMPT_DATA="${PROMPT_DATA:-${SLIME_DIR}/examples/claudecode-ags/cc_swe493.eval_le300_max.official.report3x_resolved3_484.slime.jsonl}"
MODEL_PATH="${MODEL_PATH:-/opt/dlami/nvme/preload/Model/Qwen/Qwen3.5-35B-A3B}"
CC_PROJECT="${CC_PROJECT:-cc-ags}"
CC_EXPERIMENT="${CC_EXPERIMENT:-swe484-eval-only-35b-ags}"
RUN_ROOT="${RUN_ROOT:-/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/${CC_PROJECT}/${CC_EXPERIMENT}/eval_$(date -u +%Y%m%d_%H%M%S)}"

if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

DEFAULT_SLIME_ADAPTER_PUBLIC_URL="http://k8s-raysyste-ccagsrec-d90d08e637-1588391822.eu-north-1.elb.amazonaws.com"
SLIME_ADAPTER_PUBLIC_URL="${SLIME_ADAPTER_PUBLIC_URL:-${ANTHROPIC_BASE_URL:-${DEFAULT_SLIME_ADAPTER_PUBLIC_URL}}}"
SLIME_ADAPTER_PUBLIC_URL="${SLIME_ADAPTER_PUBLIC_URL%/}"

mkdir -p "${RUN_ROOT}"
EVAL_DATA="${RUN_ROOT}/eval_data.jsonl"
python3 - "$PROMPT_DATA" "$EVAL_DATA" <<'PY'
import json
import sys
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
rows = []
with src.open("r", encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        row = json.loads(line)
        prompt = row.get("prompt")
        if isinstance(prompt, list):
            content_parts = []
            for message in prompt:
                if isinstance(message, dict) and isinstance(message.get("content"), str):
                    content_parts.append(message["content"])
            row["prompt"] = "\n\n".join(content_parts)
        if not isinstance(row.get("prompt"), str) or not row["prompt"]:
            metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
            row["prompt"] = str(metadata.get("problem_statement") or "")
        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        if row.get("prompt") and not metadata.get("problem_statement"):
            metadata["problem_statement"] = row["prompt"]
            row["metadata"] = metadata
        rows.append(row)
if len(rows) != 484:
    raise SystemExit(f"expected 484 rows, got {len(rows)} from {src}")
with dst.open("w", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"[swe484-eval] wrote normalized rows={len(rows)} -> {dst}")
PY

DATASET_SIZE=484
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-512}"
N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-1}"
NUM_ROLLOUT="${NUM_ROLLOUT:-$(( (DATASET_SIZE + ROLLOUT_BATCH_SIZE - 1) / ROLLOUT_BATCH_SIZE ))}"

export SLIME_AGENT_SANDBOX_BACKEND="${SLIME_AGENT_SANDBOX_BACKEND:-ags}"
export SLIME_ADAPTER_PUBLIC_URL
export ANTHROPIC_BASE_URL="${SLIME_ADAPTER_PUBLIC_URL}"
export SHIM_BIND_HOST="${SHIM_BIND_HOST:-0.0.0.0}"
export SHIM_PORT="${SHIM_PORT:-9002}"
export SWE_TIME_BUDGET_SEC="${SWE_TIME_BUDGET_SEC:-1800}"
export SWE_EVAL_TIMEOUT_SEC="${SWE_EVAL_TIMEOUT_SEC:-600}"
export SWE_GENERATE_GUARD_SEC="${SWE_GENERATE_GUARD_SEC:-2700}"
export SWE_BOOT_CONCURRENCY="${SWE_BOOT_CONCURRENCY:-128}"
export SWE_BOOT_RETRIES="${SWE_BOOT_RETRIES:-2}"
export SWE_CONFIGURE_PACKAGE_MIRROR="${SWE_CONFIGURE_PACKAGE_MIRROR:-1}"
export SWE_TOOLCHAIN_INSTALL_MODE="${SWE_TOOLCHAIN_INSTALL_MODE:-cos}"
export SWE_AGS_COS_MOUNT="${SWE_AGS_COS_MOUNT:-/mnt/code_agent}"
export SWE_AGS_NODE_PACKAGE="${SWE_AGS_NODE_PACKAGE:-node-v20.18.1-linux-x64.tar.xz}"
export SWE_AGS_CC_PREFIX_PACKAGE="${SWE_AGS_CC_PREFIX_PACKAGE:-cc-prefix-2.1.104-linux-x64.tar.gz}"
export SWE_AGS_NODE_DIR="${SWE_AGS_NODE_DIR:-/opt/node-cos}"
export SWE_AGS_CC_DIR="${SWE_AGS_CC_DIR:-/opt/cc-cos}"
export SWE_AGS_TCP_SLOW_START_AFTER_IDLE="${SWE_AGS_TCP_SLOW_START_AFTER_IDLE:-0}"
export SWE_API_TIMEOUT_MS="${SWE_API_TIMEOUT_MS:-900000}"
export SWE_CLAUDE_CODE_MAX_OUTPUT_TOKENS="${SWE_CLAUDE_CODE_MAX_OUTPUT_TOKENS:-32768}"
export SWE_CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING="${SWE_CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING:-1}"
export SWE_CLAUDE_CODE_SKIP_PROMPT_HISTORY="${SWE_CLAUDE_CODE_SKIP_PROMPT_HISTORY:-1}"
export SWE_CLAUDE_CODE_DISABLE_TERMINAL_TITLE="${SWE_CLAUDE_CODE_DISABLE_TERMINAL_TITLE:-1}"
export SWE_BASH_DEFAULT_TIMEOUT_MS="${SWE_BASH_DEFAULT_TIMEOUT_MS:-300000}"
export SWE_BASH_MAX_TIMEOUT_MS="${SWE_BASH_MAX_TIMEOUT_MS:-900000}"
export SWE_BASH_MAX_OUTPUT_LENGTH="${SWE_BASH_MAX_OUTPUT_LENGTH:-131072}"
export SWE_CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS="${SWE_CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS:-0}"
export SWE_ROLLOUT_TIMELINE="${SWE_ROLLOUT_TIMELINE:-0}"
export SWE_ROLLOUT_TIMELINE_DIR="${SWE_ROLLOUT_TIMELINE_DIR:-}"
export VERL_REWARD_F2P_THRESHOLD="${VERL_REWARD_F2P_THRESHOLD:-1.0}"
export VERL_REWARD_P2P_THRESHOLD="${VERL_REWARD_P2P_THRESHOLD:-0.99}"

export SWE_CC_MODEL="${SWE_CC_MODEL:-slime-actor}"
SETTINGS_JSON='{"permissions":{"defaultMode":"bypassPermissions"},"autoCompactEnabled":true,"autoCompactWindow":80000}'
AGENTS_JSON='{"investigator":{"description":"Searches the repo for relevant files before any edit","prompt":"You are an investigator sub-agent. Use Grep/Read/Glob to find every file relevant to the user task, then return a short bulleted summary. Do NOT edit anything.","tools":["Grep","Read","Glob"]}}'
export SWE_CLAUDE_EXTRA_ARGS="${SWE_CLAUDE_EXTRA_ARGS:---settings '${SETTINGS_JSON}' --disable-slash-commands --agents '${AGENTS_JSON}' --disallowedTools WebFetch WebSearch}"
export SWE_EVAL_TEMPERATURE="${SWE_EVAL_TEMPERATURE:-0.6}"
export SWE_EVAL_TOP_P="${SWE_EVAL_TOP_P:-0.95}"
export SWE_EVAL_TOP_K="${SWE_EVAL_TOP_K:-20}"
export SWE_TRAIN_TEMPERATURE="${SWE_TRAIN_TEMPERATURE:-${SWE_EVAL_TEMPERATURE}}"
export SWE_TRAIN_TOP_P="${SWE_TRAIN_TOP_P:-${SWE_EVAL_TOP_P}}"
export SWE_TRAIN_TOP_K="${SWE_TRAIN_TOP_K:-${SWE_EVAL_TOP_K}}"

MASTER_ADDR="${MASTER_ADDR:-$(hostname -I | awk '{print $1}')}"
MASTER_PORT="${MASTER_PORT:-6379}"
RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-${SUBMIT_PORT:-8265}}"
SLIME_HEAD_HOST="${SLIME_HEAD_HOST:-${MASTER_ADDR}}"
SLIME_ROUTER_PORT="${SLIME_ROUTER_PORT:-18000}"
ROLLOUT_NUM_GPUS="${ROLLOUT_NUM_GPUS:-${ACTOR_NUM_GPUS_PER_NODE:-8}}"
ROLLOUT_TP_SIZE="${ROLLOUT_TP_SIZE:-${ROLLOUT_NUM_GPUS_PER_ENGINE:-8}}"
ROLLOUT_DP_SIZE="${ROLLOUT_DP_SIZE:-4}"
ROLLOUT_EP_SIZE="${ROLLOUT_EP_SIZE:-8}"
SGLANG_MEM_FRACTION_STATIC="${SGLANG_MEM_FRACTION_STATIC:-0.75}"
SGLANG_SERVER_CONCURRENCY="${SGLANG_SERVER_CONCURRENCY:-128}"
SLIME_PREFILL_NUM_SERVERS="${SLIME_PREFILL_NUM_SERVERS:-0}"
SLIME_SGLANG_ROUTER_POLICY="${SLIME_SGLANG_ROUTER_POLICY:-consistent_hashing}"
SLIME_SGLANG_ROUTER_PREFILL_POLICY="${SLIME_SGLANG_ROUTER_PREFILL_POLICY:-consistent_hashing}"
SLIME_SGLANG_ROUTER_DECODE_POLICY="${SLIME_SGLANG_ROUTER_DECODE_POLICY:-consistent_hashing}"
ROLLOUT_MAX_CONTEXT_LEN="${ROLLOUT_MAX_CONTEXT_LEN:-96000}"
ROLLOUT_MAX_RESPONSE_LEN="${ROLLOUT_MAX_RESPONSE_LEN:-4096}"
ROLLOUT_TASK_TIMEOUT_SEC="${ROLLOUT_TASK_TIMEOUT_SEC:-7200}"
RESTART_RAY="${RESTART_RAY:-0}"
USE_EXTERNAL_RAY="${USE_EXTERNAL_RAY:-0}"

export MASTER_ADDR MASTER_PORT SLIME_HEAD_HOST
export PYTHONPATH="/root/Megatron-LM:${SLIME_DIR}:${PYTHONPATH:-}"
export no_proxy="${no_proxy:-127.0.0.1,${MASTER_ADDR},${SLIME_HEAD_HOST}}"
export NO_PROXY="${NO_PROXY:-${no_proxy}}"
unset PYTORCH_CUDA_ALLOC_CONF

echo "=== SWE484 rollout-only eval ==="
echo "SLIME_DIR=${SLIME_DIR}"
echo "PROMPT_DATA=${PROMPT_DATA}"
echo "EVAL_DATA=${EVAL_DATA}"
echo "RUN_ROOT=${RUN_ROOT}"
echo "MODEL_PATH=${MODEL_PATH}"
echo "SLIME_ADAPTER_PUBLIC_URL=${SLIME_ADAPTER_PUBLIC_URL}"
echo "ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE}"
echo "N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT}"
echo "NUM_ROLLOUT=${NUM_ROLLOUT}"
echo "ROLLOUT_NUM_GPUS=${ROLLOUT_NUM_GPUS}"
echo "ROLLOUT_TP_SIZE=${ROLLOUT_TP_SIZE}"
echo "ROLLOUT_DP_SIZE=${ROLLOUT_DP_SIZE}"
echo "ROLLOUT_EP_SIZE=${ROLLOUT_EP_SIZE}"
echo "SGLANG_SERVER_CONCURRENCY=${SGLANG_SERVER_CONCURRENCY}"
echo "SLIME_PREFILL_NUM_SERVERS=${SLIME_PREFILL_NUM_SERVERS}"
echo "SWE_BOOT_CONCURRENCY=${SWE_BOOT_CONCURRENCY}"
echo "effective run concurrency=$(( SGLANG_SERVER_CONCURRENCY * (ROLLOUT_NUM_GPUS / ROLLOUT_TP_SIZE) ))"
if (( ROLLOUT_BATCH_SIZE > DATASET_SIZE )); then
  echo "WARN: ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE} > DATASET_SIZE=${DATASET_SIZE}; slime will fill the batch by wrapping the dataset. Metrics aggregate by instance_id."
fi

cd "${SLIME_DIR}"

if [[ "${USE_EXTERNAL_RAY}" != "1" ]]; then
  if [[ "${RESTART_RAY}" == "1" ]]; then
    ray stop --force || true
  fi
  if ! ray status >/dev/null 2>&1; then
    ray start --head \
      --node-ip-address "${MASTER_ADDR}" \
      --port "${MASTER_PORT}" \
      --num-gpus "${ROLLOUT_NUM_GPUS}" \
      --disable-usage-stats \
      --dashboard-host=0.0.0.0 \
      --dashboard-port "${RAY_DASHBOARD_PORT}"
  fi
fi

RUNTIME_ENV_JSON="$(python3 - <<'PY'
import json
import os

keys = (
    "SLIME_AGENT_SANDBOX_BACKEND",
    "SLIME_AGENT_AGS_ENV_FILE",
    "AGS_SECRET_ID",
    "AGS_SECRET_KEY",
    "SLIME_AGENT_AGS_TOOL_ID",
    "SLIME_AGENT_AGS_REGION",
    "SLIME_AGENT_AGS_DOMAIN",
    "SLIME_AGENT_AGS_ROLE_ARN",
    "SLIME_AGENT_AGS_HTTP_ENDPOINT",
    "SLIME_AGENT_AGS_IMAGE_REGISTRY_TYPE",
    "SLIME_AGENT_AGS_TIMEOUT",
    "SLIME_AGENT_AGS_BOOT_TIMEOUT_SEC",
    "SLIME_AGENT_AGS_RUNTIME_TIMEOUT_SEC",
    "SLIME_AGENT_AGS_CPU",
    "SLIME_AGENT_AGS_MEMORY",
    "SLIME_AGENT_AGS_PORT",
    "SLIME_ADAPTER_PUBLIC_URL",
    "ANTHROPIC_BASE_URL",
    "SHIM_BIND_HOST",
    "SHIM_PORT",
    "SWE_TIME_BUDGET_SEC",
    "SWE_EVAL_TIMEOUT_SEC",
    "SWE_GENERATE_GUARD_SEC",
    "SWE_BOOT_CONCURRENCY",
    "SWE_BOOT_RETRIES",
    "SWE_CONFIGURE_PACKAGE_MIRROR",
    "SWE_TOOLCHAIN_INSTALL_MODE",
    "SWE_AGS_COS_MOUNT",
    "SWE_AGS_NODE_PACKAGE",
    "SWE_AGS_CC_PREFIX_PACKAGE",
    "SWE_AGS_NODE_DIR",
    "SWE_AGS_CC_DIR",
    "SWE_AGS_TCP_SLOW_START_AFTER_IDLE",
    "SWE_API_TIMEOUT_MS",
    "SWE_CLAUDE_EXTRA_ARGS",
    "SWE_CLAUDE_CODE_MAX_OUTPUT_TOKENS",
    "SWE_CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING",
    "SWE_CLAUDE_CODE_SKIP_PROMPT_HISTORY",
    "SWE_CLAUDE_CODE_DISABLE_TERMINAL_TITLE",
    "SWE_BASH_DEFAULT_TIMEOUT_MS",
    "SWE_BASH_MAX_TIMEOUT_MS",
    "SWE_BASH_MAX_OUTPUT_LENGTH",
    "SWE_CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS",
    "SWE_ROLLOUT_TIMELINE",
    "SWE_ROLLOUT_TIMELINE_DIR",
    "SWE_CC_PROMPT",
    "SWE_CC_MODEL",
    "SWE_TRAIN_TEMPERATURE",
    "SWE_TRAIN_TOP_P",
    "SWE_TRAIN_TOP_K",
    "SLIME_PREFILL_NUM_SERVERS",
    "SLIME_SGLANG_ROUTER_POLICY",
    "SLIME_SGLANG_ROUTER_PREFILL_POLICY",
    "SLIME_SGLANG_ROUTER_DECODE_POLICY",
    "VERL_REWARD_F2P_THRESHOLD",
    "VERL_REWARD_P2P_THRESHOLD",
    "LD_LIBRARY_PATH",
    "FI_PROVIDER",
    "FI_EFA_USE_DEVICE_RDMA",
    "FI_EFA_FORK_SAFE",
    "FI_HMEM",
    "FI_HMEM_CUDA_USE_DMABUF",
    "FI_HMEM_CUDA_USE_GDRCOPY",
    "MOONCAKE_PROTOCOL",
    "NCCL_NET_PLUGIN",
    "NCCL_TUNER_PLUGIN",
    "NCCL_SOCKET_IFNAME",
    "NCCL_DEBUG",
    "TORCH_NCCL_ASYNC_ERROR_HANDLING",
    "MASTER_ADDR",
    "MASTER_PORT",
    "SLIME_HEAD_HOST",
    "no_proxy",
    "NO_PROXY",
    "PYTHONPATH",
)
env = {k: os.environ[k] for k in keys if k in os.environ}
print(json.dumps({"env_vars": env}))
PY
)"

LOG_FILE="${RUN_ROOT}/train_debug_rollout_only.log"
echo "=== Submit slime rollout-only eval job ==="
ray job submit --address="http://127.0.0.1:${RAY_DASHBOARD_PORT}" \
  --runtime-env-json="${RUNTIME_ENV_JSON}" \
  -- python3 -u "${SLIME_DIR}/train.py" \
    --debug-rollout-only \
    --hf-checkpoint "${MODEL_PATH}" \
    --custom-generate-function-path examples.coding_agent_rl.generate.generate \
    --prompt-data "${EVAL_DATA}" \
    --input-key prompt \
    --label-key label \
    --metadata-key metadata \
    --rollout-global-dataset \
    --num-rollout "${NUM_ROLLOUT}" \
    --rollout-batch-size "${ROLLOUT_BATCH_SIZE}" \
    --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT}" \
    --sglang-server-concurrency "${SGLANG_SERVER_CONCURRENCY}" \
    --rollout-task-timeout-sec "${ROLLOUT_TASK_TIMEOUT_SEC}" \
    --rollout-num-gpus "${ROLLOUT_NUM_GPUS}" \
    --rollout-num-gpus-per-engine "${ROLLOUT_TP_SIZE}" \
    --sglang-router-port "${SLIME_ROUTER_PORT}" \
    --router-policy "${SLIME_SGLANG_ROUTER_POLICY}" \
    --router-prefill-policy "${SLIME_SGLANG_ROUTER_PREFILL_POLICY}" \
    --router-decode-policy "${SLIME_SGLANG_ROUTER_DECODE_POLICY}" \
    --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION_STATIC}" \
    --sglang-enable-dp-attention \
    --sglang-dp-size "${ROLLOUT_DP_SIZE}" \
    --sglang-ep-size "${ROLLOUT_EP_SIZE}" \
    --sglang-enable-dp-lm-head \
    --sglang-moe-dense-tp-size 1 \
    --sglang-tool-call-parser qwen3_coder \
    --sglang-reasoning-parser qwen3 \
    --sglang-mamba-scheduler-strategy extra_buffer \
    --rollout-max-context-len "${ROLLOUT_MAX_CONTEXT_LEN}" \
    --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN}" \
    --rollout-temperature "${SWE_TRAIN_TEMPERATURE}" \
    --rollout-top-p "${SWE_TRAIN_TOP_P}" \
    --rollout-top-k "${SWE_TRAIN_TOP_K}" \
    --rollout-stop-token-ids 248046 248044 \
    --save-debug-rollout-data "${RUN_ROOT}/rollout_{rollout_id}.pt" \
    2>&1 | tee "${LOG_FILE}"

echo "=== Compute SWE-bench parser/report metrics ==="
python3 "${SLIME_DIR}/examples/claudecode-ags/swebench_rollout_metrics.py" \
  --rollout-glob "${RUN_ROOT}/rollout_*.pt" \
  --n "${N_SAMPLES_PER_PROMPT}" \
  --summary-out "${RUN_ROOT}/swebench_metrics.json" \
  --per-problem-out "${RUN_ROOT}/swebench_per_problem.jsonl"

echo "=== Eval output ==="
echo "LOG_FILE=${LOG_FILE}"
echo "ROLLOUT_DUMPS=${RUN_ROOT}/rollout_*.pt"
echo "SUMMARY=${RUN_ROOT}/swebench_metrics.json"
echo "PER_PROBLEM=${RUN_ROOT}/swebench_per_problem.jsonl"
