#!/usr/bin/env bash
# Router-cache end-to-end smoke for AGS Claude Code on one SWE-bench Verified row.
#
# This intentionally uses slime's rollout-only training path:
#
#   train.py --debug-rollout-only
#     -> slime-managed SGLang router + engine
#     -> RolloutDataSource
#     -> sglang_rollout.generate_rollout
#     -> examples.coding_agent_rl.generate.generate
#     -> AGS Claude Code
#     -> AnthropicAdapter
#     -> SGLang router/engine
#
# Megatron training is skipped. SGLang prefix/radix cache remains at its default
# enabled state; do not add cache-disabling SGLang flags to this smoke.

set -euo pipefail

ROOT="${ROOT:-/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge}"
SLIME_DIR="${SLIME_DIR:-${ROOT}/slime}"
ENV_FILE="${ENV_FILE:-${SLIME_DIR}/examples/coding_agent_rl/.env}"
PROMPT_DATA="${PROMPT_DATA:-${ROOT}/slime_ours/examples/cc/cc_swe493.eval_le300_max.official.jsonl}"
INSTANCE_ID="${INSTANCE_ID:-astropy__astropy-7166}"
MODEL_PATH="${MODEL_PATH:-/opt/dlami/nvme/preload/Model/Qwen/Qwen3.5-35B-A3B}"
RUN_ROOT="${RUN_ROOT:-/tmp/slime_verified_router_cache_smoke_${INSTANCE_ID}_$(date +%Y%m%d_%H%M%S)}"

SLIME_ADAPTER_PUBLIC_URL="${SLIME_ADAPTER_PUBLIC_URL:-${ANTHROPIC_BASE_URL:-}}"
if [[ -z "${SLIME_ADAPTER_PUBLIC_URL}" ]]; then
  cat >&2 <<'MSG'
ERROR: set SLIME_ADAPTER_PUBLIC_URL to the public ALB URL that AGS can reach.
Example:
  export SLIME_ADAPTER_PUBLIC_URL=http://k8s-raysyste-slimerec-...elb.amazonaws.com
MSG
  exit 2
fi
SLIME_ADAPTER_PUBLIC_URL="${SLIME_ADAPTER_PUBLIC_URL%/}"

if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

mkdir -p "${RUN_ROOT}"
SELECTED_DATA="${RUN_ROOT}/selected_${INSTANCE_ID}.jsonl"

python3 - "$PROMPT_DATA" "$INSTANCE_ID" "$SELECTED_DATA" <<'PY'
import json
import sys
from pathlib import Path

src = Path(sys.argv[1])
instance_id = sys.argv[2]
dst = Path(sys.argv[3])

selected = None
with src.open("r", encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("metadata", {}).get("instance_id") == instance_id:
            selected = row
            break

if selected is None:
    raise SystemExit(f"instance_id not found in {src}: {instance_id}")

md = selected.get("metadata") or {}
cc_source = md.get("cc_source") or {}
print(f"[verified-router-cache-smoke] selected instance_id={md.get('instance_id')}")
print(f"[verified-router-cache-smoke] image={md.get('image')}")
print(f"[verified-router-cache-smoke] source_data={cc_source.get('data_path', src)}")
if isinstance(selected.get("prompt"), str):
    selected["prompt"] = [{"role": "user", "content": selected["prompt"]}]
dst.write_text(json.dumps(selected, ensure_ascii=False) + "\n", encoding="utf-8")
PY

# AGS + Claude Code env. These are propagated to the Ray job and then to AGS.
export SLIME_AGENT_SANDBOX_BACKEND="${SLIME_AGENT_SANDBOX_BACKEND:-ags}"
export SLIME_ADAPTER_PUBLIC_URL
export ANTHROPIC_BASE_URL="${SLIME_ADAPTER_PUBLIC_URL}"
export SHIM_BIND_HOST="${SHIM_BIND_HOST:-0.0.0.0}"
export SHIM_PORT="${SHIM_PORT:-9002}"
export SWE_TIME_BUDGET_SEC="${SWE_TIME_BUDGET_SEC:-420}"
export SWE_EVAL_TIMEOUT_SEC="${SWE_EVAL_TIMEOUT_SEC:-600}"
export SWE_GENERATE_GUARD_SEC="${SWE_GENERATE_GUARD_SEC:-1200}"
export SWE_BOOT_CONCURRENCY="${SWE_BOOT_CONCURRENCY:-1}"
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

# EFA/NCCL env. Keep this smoke aligned with the production p5e training
# launcher so SGLang's TP workers do not silently fall back to a different
# NCCL net path than training uses.
export FI_PROVIDER="${FI_PROVIDER:-efa}"
export FI_EFA_USE_DEVICE_RDMA="${FI_EFA_USE_DEVICE_RDMA:-1}"
export FI_EFA_FORK_SAFE="${FI_EFA_FORK_SAFE:-1}"
export FI_EFA_ENABLE_SHM_TRANSFER="${FI_EFA_ENABLE_SHM_TRANSFER:-1}"
export FI_EFA_DEF_AV_SIZE="${FI_EFA_DEF_AV_SIZE:-8192}"
export MOONCAKE_PROTOCOL="${MOONCAKE_PROTOCOL:-efa}"
export NCCL_NET_PLUGIN="${NCCL_NET_PLUGIN:-ofi}"
export NCCL_TUNER_PLUGIN="${NCCL_TUNER_PLUGIN:-ofi}"
export NCCL_AVOID_RECORD_STREAMS="${NCCL_AVOID_RECORD_STREAMS:-1}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-^docker,lo,veth}"
export NCCL_NET_GDR_LEVEL="${NCCL_NET_GDR_LEVEL:-PHB}"
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT,NET}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export TORCH_NCCL_DUMP_ON_TIMEOUT="${TORCH_NCCL_DUMP_ON_TIMEOUT:-1}"
export LD_LIBRARY_PATH="${EFA_LD_LIBRARY_PATH:-/opt/amazon/openmpi/lib:/opt/nccl/build/lib:/opt/amazon/efa/lib:/opt/amazon/ofi-nccl/lib/x86_64-linux-gnu:/usr/local/cuda/lib64:/usr/local/lib}:${LD_LIBRARY_PATH:-}"

MASTER_ADDR="${MASTER_ADDR:-$(hostname -I | awk '{print $1}')}"
MASTER_PORT="${MASTER_PORT:-6379}"
RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8265}"
SLIME_ROUTER_PORT="${SLIME_ROUTER_PORT:-18000}"
ROLLOUT_NUM_GPUS="${ROLLOUT_NUM_GPUS:-8}"
ROLLOUT_NUM_GPUS_PER_ENGINE="${ROLLOUT_NUM_GPUS_PER_ENGINE:-8}"
SGLANG_MEM_FRACTION_STATIC="${SGLANG_MEM_FRACTION_STATIC:-0.75}"
ROLLOUT_MAX_CONTEXT_LEN="${ROLLOUT_MAX_CONTEXT_LEN:-96000}"
ROLLOUT_MAX_RESPONSE_LEN="${ROLLOUT_MAX_RESPONSE_LEN:-4096}"
ROLLOUT_TASK_TIMEOUT_SEC="${ROLLOUT_TASK_TIMEOUT_SEC:-1500}"
N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-1}"
RESTART_RAY="${RESTART_RAY:-0}"

export MASTER_ADDR MASTER_PORT
export PYTHONPATH="/root/Megatron-LM:${SLIME_DIR}:${PYTHONPATH:-}"
export no_proxy="${no_proxy:-127.0.0.1,${MASTER_ADDR}}"
export NO_PROXY="${NO_PROXY:-${no_proxy}}"

echo "=== Verified router-cache smoke inputs ==="
echo "SLIME_DIR=${SLIME_DIR}"
echo "PROMPT_DATA=${PROMPT_DATA}"
echo "SELECTED_DATA=${SELECTED_DATA}"
echo "INSTANCE_ID=${INSTANCE_ID}"
echo "MODEL_PATH=${MODEL_PATH}"
echo "SLIME_ADAPTER_PUBLIC_URL=${SLIME_ADAPTER_PUBLIC_URL}"
echo "MASTER_ADDR=${MASTER_ADDR}"
echo "SLIME_ROUTER_PORT=${SLIME_ROUTER_PORT}"
echo "N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT}"
echo "RESTART_RAY=${RESTART_RAY}"
echo "RUN_ROOT=${RUN_ROOT}"
echo "SGLang prefix/radix cache: default enabled (no cache-disabling flags are passed)"
echo "NCCL_NET_PLUGIN=${NCCL_NET_PLUGIN} FI_PROVIDER=${FI_PROVIDER} NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME}"

if ss -ltn "sport = :${SHIM_PORT}" | awk 'NR > 1 {found=1} END {exit found ? 0 : 1}'; then
  echo "ERROR: SHIM_PORT=${SHIM_PORT} is already in use; stop the existing adapter before running this live smoke." >&2
  ss -ltnp "sport = :${SHIM_PORT}" >&2 || true
  exit 3
fi

cd "${SLIME_DIR}"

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
    "LD_LIBRARY_PATH",
    "FI_PROVIDER",
    "FI_EFA_USE_DEVICE_RDMA",
    "FI_EFA_FORK_SAFE",
    "FI_EFA_ENABLE_SHM_TRANSFER",
    "FI_EFA_DEF_AV_SIZE",
    "MOONCAKE_PROTOCOL",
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
    "no_proxy",
    "NO_PROXY",
    "PYTHONPATH",
)
env = {k: os.environ[k] for k in keys if k in os.environ}
print(json.dumps({"env_vars": env}))
PY
)"

LOG_FILE="${RUN_ROOT}/train_debug_rollout_only.log"
echo "=== Submit slime rollout-only job ==="
ray job submit --address="http://127.0.0.1:${RAY_DASHBOARD_PORT}" \
  --runtime-env-json="${RUNTIME_ENV_JSON}" \
  -- python3 -u "${SLIME_DIR}/train.py" \
    --debug-rollout-only \
    --hf-checkpoint "${MODEL_PATH}" \
    --ref-load "${MODEL_PATH}" \
    --custom-generate-function-path examples.coding_agent_rl.generate.generate \
    --prompt-data "${SELECTED_DATA}" \
    --input-key prompt \
    --label-key label \
    --metadata-key metadata \
    --rollout-global-dataset \
    --num-rollout 1 \
    --rollout-batch-size 1 \
    --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT}" \
    --sglang-server-concurrency 1 \
    --rollout-task-timeout-sec "${ROLLOUT_TASK_TIMEOUT_SEC}" \
    --rollout-num-gpus "${ROLLOUT_NUM_GPUS}" \
    --rollout-num-gpus-per-engine "${ROLLOUT_NUM_GPUS_PER_ENGINE}" \
    --sglang-router-port "${SLIME_ROUTER_PORT}" \
    --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION_STATIC}" \
    --sglang-tool-call-parser qwen3_coder \
    --sglang-reasoning-parser qwen3 \
    --rollout-max-context-len "${ROLLOUT_MAX_CONTEXT_LEN}" \
    --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN}" \
    --rollout-temperature 0.0 \
    --rollout-top-p 1.0 \
    --rollout-top-k -1 \
    --rollout-stop-token-ids 248046 248044 \
    --save-debug-rollout-data "${RUN_ROOT}/rollout_{rollout_id}.pt" \
    2>&1 | tee "${LOG_FILE}"

echo "=== Smoke output ==="
echo "LOG_FILE=${LOG_FILE}"
echo "ROLLOUT_DUMP=${RUN_ROOT}/rollout_0.pt"
test -s "${RUN_ROOT}/rollout_0.pt"
python3 "${SLIME_DIR}/tests/codeagent/host_reachability/verified_pass_metrics.py" \
  --rollout-dump "${RUN_ROOT}/rollout_0.pt" \
  --n "${N_SAMPLES_PER_PROMPT}" \
  --summary-out "${RUN_ROOT}/pass_metrics.json" \
  --per-problem-out "${RUN_ROOT}/per_problem_metrics.jsonl"
echo "PASS_METRICS=${RUN_ROOT}/pass_metrics.json"
echo "PER_PROBLEM_METRICS=${RUN_ROOT}/per_problem_metrics.jsonl"
echo "OK: verified sample reached slime router-backed SGLang rollout path with cache defaults intact."
