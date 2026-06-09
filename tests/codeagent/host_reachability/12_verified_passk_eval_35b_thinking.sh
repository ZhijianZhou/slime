#!/usr/bin/env bash
# Full/limited pass@k evaluation for Qwen3.5-35B-A3B thinking mode on the
# filtered SWE-bench Verified AGS dataset.
#
# This uses the same rollout-only path as the router-cache smoke:
#   train.py --debug-rollout-only
#     -> slime-managed SGLang router + engine
#     -> examples.coding_agent_rl.generate.generate
#     -> AGS Claude Code
#     -> AnthropicAdapter
#     -> SGLang router/engine
#
# The script saves rollout_*.pt dumps and computes pass@1/pass@n from all dumps.
# SGLang prefix/radix cache is left at its default enabled state.

set -euo pipefail

ROOT="${ROOT:-/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge}"
SLIME_DIR="${SLIME_DIR:-${ROOT}/slime}"
ENV_FILE="${ENV_FILE:-${SLIME_DIR}/examples/coding_agent_rl/.env}"
PROMPT_DATA="${PROMPT_DATA:-${ROOT}/slime_ours/examples/cc/cc_swe493.eval_le300_max.official.jsonl}"
MODEL_PATH="${MODEL_PATH:-/opt/dlami/nvme/preload/Model/Qwen/Qwen3.5-35B-A3B}"
RUN_ROOT="${RUN_ROOT:-/tmp/slime_verified_passk_35b_thinking_$(date +%Y%m%d_%H%M%S)}"

if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

DEFAULT_SLIME_ADAPTER_PUBLIC_URL="http://k8s-raysyste-slimerec-19cd5c1e6b-2029057563.eu-north-1.elb.amazonaws.com"
SLIME_ADAPTER_PUBLIC_URL="${SLIME_ADAPTER_PUBLIC_URL:-${ANTHROPIC_BASE_URL:-${DEFAULT_SLIME_ADAPTER_PUBLIC_URL}}}"
SLIME_ADAPTER_PUBLIC_URL="${SLIME_ADAPTER_PUBLIC_URL%/}"

mkdir -p "${RUN_ROOT}"
EVAL_DATA="${RUN_ROOT}/eval_data.jsonl"
python3 - "$PROMPT_DATA" "$EVAL_DATA" "${LIMIT_ROWS:-}" <<'PY'
import json
import sys
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
limit = int(sys.argv[3]) if sys.argv[3] else 0
rows = []
with src.open("r", encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        row = json.loads(line)
        if isinstance(row.get("prompt"), str):
            row["prompt"] = [{"role": "user", "content": row["prompt"]}]
        rows.append(row)
        if limit and len(rows) >= limit:
            break
if limit and len(rows) < limit:
    raise SystemExit(f"requested LIMIT_ROWS={limit}, but only found {len(rows)} rows in {src}")
with dst.open("w", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
limit_msg = f" LIMIT_ROWS={limit}" if limit else ""
print(f"[passk-35b] wrote normalized data rows={len(rows)}{limit_msg} -> {dst}")
PY

DATASET_SIZE="$(python3 - "$EVAL_DATA" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
count = 0
with path.open("r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            count += 1
print(count)
PY
)"
if [[ "${DATASET_SIZE}" -lt 1 ]]; then
  echo "ERROR: no rows in EVAL_DATA=${EVAL_DATA}" >&2
  exit 3
fi

# AGS + Claude Code env. These are propagated to the Ray job and then to AGS.
export SLIME_AGENT_SANDBOX_BACKEND="${SLIME_AGENT_SANDBOX_BACKEND:-ags}"
export SLIME_ADAPTER_PUBLIC_URL
export ANTHROPIC_BASE_URL="${SLIME_ADAPTER_PUBLIC_URL}"
export SHIM_BIND_HOST="${SHIM_BIND_HOST:-0.0.0.0}"
export SHIM_PORT="${SHIM_PORT:-9002}"
export SWE_TIME_BUDGET_SEC="${SWE_TIME_BUDGET_SEC:-420}"
export SWE_EVAL_TIMEOUT_SEC="${SWE_EVAL_TIMEOUT_SEC:-600}"
export SWE_GENERATE_GUARD_SEC="${SWE_GENERATE_GUARD_SEC:-1200}"
export SWE_BOOT_CONCURRENCY="${SWE_BOOT_CONCURRENCY:-2}"
export SWE_BOOT_RETRIES="${SWE_BOOT_RETRIES:-2}"
export SWE_AGS_TCP_SLOW_START_AFTER_IDLE="${SWE_AGS_TCP_SLOW_START_AFTER_IDLE:-0}"
export SWE_API_TIMEOUT_MS="${SWE_API_TIMEOUT_MS:-600000}"
export SWE_CLAUDE_CODE_MAX_OUTPUT_TOKENS="${SWE_CLAUDE_CODE_MAX_OUTPUT_TOKENS:-4096}"
export SWE_CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING="${SWE_CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING:-1}"
export SWE_CLAUDE_CODE_SKIP_PROMPT_HISTORY="${SWE_CLAUDE_CODE_SKIP_PROMPT_HISTORY:-1}"
export SWE_CLAUDE_CODE_DISABLE_TERMINAL_TITLE="${SWE_CLAUDE_CODE_DISABLE_TERMINAL_TITLE:-1}"
export SWE_BASH_DEFAULT_TIMEOUT_MS="${SWE_BASH_DEFAULT_TIMEOUT_MS:-300000}"
export SWE_BASH_MAX_TIMEOUT_MS="${SWE_BASH_MAX_TIMEOUT_MS:-900000}"
export SWE_BASH_MAX_OUTPUT_LENGTH="${SWE_BASH_MAX_OUTPUT_LENGTH:-131072}"
export SWE_CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS="${SWE_CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS:-0}"

# EFA/NCCL env. Keep this rollout-only eval aligned with the production p5e
# training launcher so SGLang's TP workers do not silently fall back to a
# different NCCL net path than training uses. Local single-node docker runs may
# not expose EFA; only default NCCL to OFI when an EFA provider is visible.
have_efa_provider() {
  command -v fi_info >/dev/null 2>&1 && fi_info -p efa >/dev/null 2>&1
}
EFA_PROVIDER_AVAILABLE=0
if have_efa_provider; then
  EFA_PROVIDER_AVAILABLE=1
fi

export FI_PROVIDER="${FI_PROVIDER:-efa}"
export FI_EFA_USE_DEVICE_RDMA="${FI_EFA_USE_DEVICE_RDMA:-1}"
export FI_EFA_FORK_SAFE="${FI_EFA_FORK_SAFE:-1}"
export FI_EFA_ENABLE_SHM_TRANSFER="${FI_EFA_ENABLE_SHM_TRANSFER:-1}"
export FI_EFA_DEF_AV_SIZE="${FI_EFA_DEF_AV_SIZE:-8192}"
export MOONCAKE_PROTOCOL="${MOONCAKE_PROTOCOL:-efa}"
export FI_HMEM="${FI_HMEM:-cuda}"
export FI_HMEM_CUDA_USE_DMABUF="${FI_HMEM_CUDA_USE_DMABUF:-1}"
export FI_HMEM_CUDA_USE_GDRCOPY="${FI_HMEM_CUDA_USE_GDRCOPY:-0}"
export SLIME_SGLANG_FLUSH_CACHE_RETRIES="${SLIME_SGLANG_FLUSH_CACHE_RETRIES:-180}"
if [[ -n "${NCCL_NET_PLUGIN+x}" ]]; then
  export NCCL_NET_PLUGIN
elif [[ "${EFA_PROVIDER_AVAILABLE}" == "1" ]]; then
  export NCCL_NET_PLUGIN=ofi
else
  export NCCL_NET_PLUGIN=none
fi
if [[ -n "${NCCL_TUNER_PLUGIN+x}" ]]; then
  export NCCL_TUNER_PLUGIN
elif [[ "${NCCL_NET_PLUGIN:-}" == "ofi" ]]; then
  export NCCL_TUNER_PLUGIN=ofi
else
  export NCCL_TUNER_PLUGIN=none
fi
export NCCL_AVOID_RECORD_STREAMS="${NCCL_AVOID_RECORD_STREAMS:-1}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-^docker,lo,veth}"
export NCCL_NET_GDR_LEVEL="${NCCL_NET_GDR_LEVEL:-PHB}"
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT,NET}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export TORCH_NCCL_DUMP_ON_TIMEOUT="${TORCH_NCCL_DUMP_ON_TIMEOUT:-1}"
if [[ -n "${EFA_LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="${EFA_LD_LIBRARY_PATH}:${LD_LIBRARY_PATH:-}"
elif [[ "${EFA_PROVIDER_AVAILABLE}" == "1" || "${NCCL_NET_PLUGIN:-}" == "ofi" ]]; then
  export LD_LIBRARY_PATH="/opt/amazon/openmpi/lib:/opt/nccl/build/lib:/opt/amazon/efa/lib:/opt/amazon/ofi-nccl/lib/x86_64-linux-gnu:/usr/local/cuda/lib64:/usr/local/lib:${LD_LIBRARY_PATH:-}"
else
  export LD_LIBRARY_PATH="/opt/amazon/openmpi/lib:/opt/nccl/build/lib:/usr/local/cuda/lib64:/usr/local/lib:${LD_LIBRARY_PATH:-}"
fi

# Thinking model alias used inside Claude Code. The adapter routes this alias to
# the slime router-backed SGLang model.
export CC_MODEL_SLUG="${CC_MODEL_SLUG:-qwen3.5-35b-a3b-think}"
export SWE_CC_MODEL="${SWE_CC_MODEL:-${CC_MODEL_SLUG}}"

# This script uses train.py's rollout-only generate path, where generate()
# receives evaluation=False. Pin the train profile to the eval recipe so pass@k
# uses validation sampling.
export SWE_EVAL_TEMPERATURE="${SWE_EVAL_TEMPERATURE:-0.6}"
export SWE_EVAL_TOP_P="${SWE_EVAL_TOP_P:-0.95}"
export SWE_EVAL_TOP_K="${SWE_EVAL_TOP_K:-20}"
export SWE_TRAIN_TEMPERATURE="${SWE_TRAIN_TEMPERATURE:-${SWE_EVAL_TEMPERATURE}}"
export SWE_TRAIN_TOP_P="${SWE_TRAIN_TOP_P:-${SWE_EVAL_TOP_P}}"
export SWE_TRAIN_TOP_K="${SWE_TRAIN_TOP_K:-${SWE_EVAL_TOP_K}}"

MASTER_ADDR="${MASTER_ADDR:-$(hostname -I | awk '{print $1}')}"
MASTER_PORT="${MASTER_PORT:-6379}"
SLIME_HEAD_HOST="${SLIME_HEAD_HOST:-${MASTER_ADDR}}"
RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8265}"
SLIME_ROUTER_PORT="${SLIME_ROUTER_PORT:-18000}"
ROLLOUT_NUM_GPUS="${ROLLOUT_NUM_GPUS:-${ACTOR_NUM_GPUS_PER_NODE:-8}}"
ROLLOUT_NUM_GPUS_PER_ENGINE="${ROLLOUT_NUM_GPUS_PER_ENGINE:-8}"
SGLANG_MEM_FRACTION_STATIC="${SGLANG_MEM_FRACTION_STATIC:-0.75}"
SGLANG_SERVER_CONCURRENCY="${SGLANG_SERVER_CONCURRENCY:-4}"
ROLLOUT_MAX_CONTEXT_LEN="${ROLLOUT_MAX_CONTEXT_LEN:-96000}"
ROLLOUT_MAX_RESPONSE_LEN="${ROLLOUT_MAX_RESPONSE_LEN:-4096}"
# The timeout starts when a rollout task is submitted, not when an AGS sandbox
# actually begins running it. Keep the batch near the AGS runtime concurrency so
# queued pass@8 trials are not marked aborted before they get a turn.
ROLLOUT_TASK_TIMEOUT_SEC="${ROLLOUT_TASK_TIMEOUT_SEC:-7200}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-2}"
N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-8}"
NUM_ROLLOUT="${NUM_ROLLOUT:-$(( (DATASET_SIZE + ROLLOUT_BATCH_SIZE - 1) / ROLLOUT_BATCH_SIZE ))}"
RESTART_RAY="${RESTART_RAY:-0}"
USE_EXTERNAL_RAY="${USE_EXTERNAL_RAY:-0}"

export MASTER_ADDR MASTER_PORT
export SLIME_HEAD_HOST
export PYTHONPATH="/root/Megatron-LM:${SLIME_DIR}:${PYTHONPATH:-}"
export no_proxy="${no_proxy:-127.0.0.1,${MASTER_ADDR},${SLIME_HEAD_HOST}}"
export NO_PROXY="${NO_PROXY:-${no_proxy}}"
unset PYTORCH_CUDA_ALLOC_CONF

echo "=== Verified pass@k 35B thinking eval inputs ==="
echo "SLIME_DIR=${SLIME_DIR}"
echo "PROMPT_DATA=${PROMPT_DATA}"
echo "EVAL_DATA=${EVAL_DATA}"
echo "DATASET_SIZE=${DATASET_SIZE}"
echo "MODEL_PATH=${MODEL_PATH}"
echo "SLIME_ADAPTER_PUBLIC_URL=${SLIME_ADAPTER_PUBLIC_URL}"
echo "CC_MODEL_SLUG=${CC_MODEL_SLUG}"
echo "MASTER_ADDR=${MASTER_ADDR}"
echo "SLIME_HEAD_HOST=${SLIME_HEAD_HOST}"
echo "SLIME_ROUTER_PORT=${SLIME_ROUTER_PORT}"
echo "ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE}"
echo "N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT}"
echo "NUM_ROLLOUT=${NUM_ROLLOUT}"
echo "ROLLOUT_TASK_TIMEOUT_SEC=${ROLLOUT_TASK_TIMEOUT_SEC}"
echo "SGLANG_SERVER_CONCURRENCY=${SGLANG_SERVER_CONCURRENCY}"
echo "SWE_BOOT_CONCURRENCY=${SWE_BOOT_CONCURRENCY}"
echo "sampling eval/train override: T=${SWE_TRAIN_TEMPERATURE} top_p=${SWE_TRAIN_TOP_P} top_k=${SWE_TRAIN_TOP_K}"
echo "RUN_ROOT=${RUN_ROOT}"
echo "SGLang prefix/radix cache: default enabled"
echo "NCCL_NET_PLUGIN=${NCCL_NET_PLUGIN:-<unset>} FI_PROVIDER=${FI_PROVIDER} NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME}"
echo "Mooncake EFA env: MOONCAKE_PROTOCOL=${MOONCAKE_PROTOCOL} FI_HMEM=${FI_HMEM} FI_HMEM_CUDA_USE_DMABUF=${FI_HMEM_CUDA_USE_DMABUF} FI_HMEM_CUDA_USE_GDRCOPY=${FI_HMEM_CUDA_USE_GDRCOPY}"

if command -v ss >/dev/null 2>&1 && ss -ltn "sport = :${SHIM_PORT}" | awk 'NR > 1 {found=1} END {exit found ? 0 : 1}'; then
  echo "ERROR: SHIM_PORT=${SHIM_PORT} is already in use; stop the existing adapter before running this eval." >&2
  ss -ltnp "sport = :${SHIM_PORT}" >&2 || true
  exit 4
elif ! command -v ss >/dev/null 2>&1; then
  echo "WARN: ss not found; skipping SHIM_PORT=${SHIM_PORT} preflight check."
fi

cd "${SLIME_DIR}"

if [[ "${USE_EXTERNAL_RAY}" != "1" ]]; then
  if [[ "${RESTART_RAY}" == "1" ]]; then
    echo "=== Restart Ray cluster ==="
    ray stop --force || true
  fi

  if ! ray status >/dev/null 2>&1; then
    echo "=== Start Ray head ==="
    ray start --head \
      --node-ip-address "${MASTER_ADDR}" \
      --port "${MASTER_PORT}" \
      --num-gpus "${ROLLOUT_NUM_GPUS}" \
      --disable-usage-stats \
      --dashboard-host=0.0.0.0 \
      --dashboard-port "${RAY_DASHBOARD_PORT}"
  else
    echo "=== Reuse existing Ray cluster ==="
    ray status
  fi
else
  echo "=== Use external Ray cluster ==="
  ray status --address="${MASTER_ADDR}:${MASTER_PORT}" || true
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
    "SLIME_AGENT_AGS_HARNESS_ROOT",
    "SWE_REX_ROOT",
    "SWE_TOOLCHAIN_INSTALL_MODE",
    "SWE_AGS_COS_MOUNT",
    "SWE_AGS_NODE_PACKAGE",
    "SWE_AGS_CC_PREFIX_PACKAGE",
    "SWE_AGS_NODE_DIR",
    "SWE_AGS_CC_DIR",
    "SWE_AGS_TCP_SLOW_START_AFTER_IDLE",
    "SLIME_ADAPTER_PUBLIC_URL",
    "ANTHROPIC_BASE_URL",
    "SHIM_BIND_HOST",
    "SHIM_PORT",
    "SWE_TIME_BUDGET_SEC",
    "SWE_EVAL_TIMEOUT_SEC",
    "SWE_GENERATE_GUARD_SEC",
    "SWE_BOOT_CONCURRENCY",
    "SWE_BOOT_RETRIES",
    "SWE_API_TIMEOUT_MS",
    "SWE_CLAUDE_CODE_MAX_OUTPUT_TOKENS",
    "SWE_CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING",
    "SWE_CLAUDE_CODE_SKIP_PROMPT_HISTORY",
    "SWE_CLAUDE_CODE_DISABLE_TERMINAL_TITLE",
    "SWE_BASH_DEFAULT_TIMEOUT_MS",
    "SWE_BASH_MAX_TIMEOUT_MS",
    "SWE_BASH_MAX_OUTPUT_LENGTH",
    "SWE_CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS",
    "SWE_CLAUDE_EXTRA_ARGS",
    "SWE_CC_PROMPT",
    "SWE_CC_MODEL",
    "SWE_TRAIN_TEMPERATURE",
    "SWE_TRAIN_TOP_P",
    "SWE_TRAIN_TOP_K",
    "SWE_EVAL_TEMPERATURE",
    "SWE_EVAL_TOP_P",
    "SWE_EVAL_TOP_K",
    "LD_LIBRARY_PATH",
    "FI_PROVIDER",
    "FI_EFA_USE_DEVICE_RDMA",
    "FI_EFA_FORK_SAFE",
    "FI_EFA_ENABLE_SHM_TRANSFER",
    "FI_EFA_DEF_AV_SIZE",
    "FI_HMEM",
    "FI_HMEM_CUDA_USE_DMABUF",
    "FI_HMEM_CUDA_USE_GDRCOPY",
    "MOONCAKE_PROTOCOL",
    "SLIME_SGLANG_FLUSH_CACHE_RETRIES",
    "NCCL_NET_PLUGIN",
    "NCCL_TUNER_PLUGIN",
    "NCCL_AVOID_RECORD_STREAMS",
    "NCCL_SOCKET_IFNAME",
    "NCCL_NET_GDR_LEVEL",
    "NCCL_DEBUG",
    "NCCL_DEBUG_SUBSYS",
    "NCCL_LAUNCH_MODE",
    "NCCL_NET_SHARED_COMMS",
    "NCCL_NVLS_ENABLE",
    "TORCH_NCCL_ASYNC_ERROR_HANDLING",
    "TORCH_NCCL_DUMP_ON_TIMEOUT",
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
echo "=== Submit slime rollout-only pass@k job ==="
ray job submit --address="http://127.0.0.1:${RAY_DASHBOARD_PORT}" \
  --runtime-env-json="${RUNTIME_ENV_JSON}" \
  -- python3 -u "${SLIME_DIR}/train.py" \
    --debug-rollout-only \
    --hf-checkpoint "${MODEL_PATH}" \
    --ref-load "${MODEL_PATH}" \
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
    --rollout-num-gpus-per-engine "${ROLLOUT_NUM_GPUS_PER_ENGINE}" \
    --sglang-router-port "${SLIME_ROUTER_PORT}" \
    --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION_STATIC}" \
    --sglang-tool-call-parser qwen3_coder \
    --sglang-reasoning-parser qwen3 \
    --rollout-max-context-len "${ROLLOUT_MAX_CONTEXT_LEN}" \
    --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN}" \
    --rollout-temperature "${SWE_TRAIN_TEMPERATURE}" \
    --rollout-top-p "${SWE_TRAIN_TOP_P}" \
    --rollout-top-k "${SWE_TRAIN_TOP_K}" \
    --rollout-stop-token-ids 248046 248044 \
    --save-debug-rollout-data "${RUN_ROOT}/rollout_{rollout_id}.pt" \
    2>&1 | tee "${LOG_FILE}"

echo "=== Compute pass metrics ==="
python3 "${SLIME_DIR}/tests/codeagent/host_reachability/verified_pass_metrics.py" \
  --rollout-glob "${RUN_ROOT}/rollout_*.pt" \
  --n "${N_SAMPLES_PER_PROMPT}" \
  --summary-out "${RUN_ROOT}/pass_metrics.json" \
  --per-problem-out "${RUN_ROOT}/per_problem_metrics.jsonl"

echo "=== Eval output ==="
echo "LOG_FILE=${LOG_FILE}"
echo "ROLLOUT_DUMPS=${RUN_ROOT}/rollout_*.pt"
echo "PASS_METRICS=${RUN_ROOT}/pass_metrics.json"
echo "PER_PROBLEM_METRICS=${RUN_ROOT}/per_problem_metrics.jsonl"
echo "OK: verified pass@${N_SAMPLES_PER_PROMPT} eval completed."
