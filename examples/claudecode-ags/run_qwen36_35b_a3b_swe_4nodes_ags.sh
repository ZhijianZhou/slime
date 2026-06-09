#!/usr/bin/env bash
# End-to-end SWE coding-agent RL for Qwen3.6/Qwen3.5 35B-A3B on AGS.
#
# This is the 4-node AGS launcher derived from
# examples/coding_agent_rl/run_qwen36_35b_a3b_swe_8nodes.sh.
# It keeps the actor training topology TP2 x CP8 x PP1 with EP8, while scaling
# the actor and rollout resource requests down to 4 nodes / 32 GPUs.
#
# Parallelism at 4 x 8 GPUs:
#   regular DP = 32 / (TP2 * CP8 * PP1) = 2
#   expert DP  = 32 / (ETP1 * EP8 * PP1) = 4
#
# AGS concurrency defaults:
#   total running rollout trials ~= SGLANG_SERVER_CONCURRENCY * num_engines
#   num_engines = ROLLOUT_NUM_GPUS / ROLLOUT_TP_SIZE = 32 / 8 = 4
#   SGLANG_SERVER_CONCURRENCY=128 => about 512 running AGS trials.
#   SWE_BOOT_CONCURRENCY=128 limits sandbox boot/provision pressure.

set -euo pipefail

USE_EXTERNAL_RAY="${USE_EXTERNAL_RAY:-0}"

# Best-effort cleanup so a rerun does not collide with stale workers. When a
# PyTorchJob wrapper already brought Ray up, do not tear it down here.
if [[ "${USE_EXTERNAL_RAY}" != "1" ]]; then
  pkill -9 sglang 2>/dev/null || true
  sleep 3
  ray stop --force 2>/dev/null || true
  pkill -9 ray 2>/dev/null || true
  sleep 3
  pkill -9 ray 2>/dev/null || true
fi

set -x

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
SLIME_DIR="${SLIME_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

# ============ actor model parallelism ============
export TP_SIZE="${TP_SIZE:-2}"
export PP_SIZE="${PP_SIZE:-1}"
export CP_SIZE="${CP_SIZE:-8}"
export EP_SIZE="${EP_SIZE:-8}"
export ETP_SIZE="${ETP_SIZE:-1}"

# ============ rollout engine ============
ROLLOUT_NUM_GPUS="${ROLLOUT_NUM_GPUS:-32}"
ROLLOUT_TP_SIZE="${ROLLOUT_TP_SIZE:-8}"
ROLLOUT_DP_SIZE="${ROLLOUT_DP_SIZE:-4}"
ROLLOUT_EP_SIZE="${ROLLOUT_EP_SIZE:-8}"
ROLLOUT_MEM_UTILIZATION="${ROLLOUT_MEM_UTILIZATION:-0.75}"
SGLANG_SERVER_CONCURRENCY="${SGLANG_SERVER_CONCURRENCY:-128}"
SLIME_PREFILL_NUM_SERVERS="${SLIME_PREFILL_NUM_SERVERS:-1}"
SLIME_SGLANG_ROUTER_POLICY="${SLIME_SGLANG_ROUTER_POLICY:-consistent_hashing}"
SLIME_SGLANG_ROUTER_PREFILL_POLICY="${SLIME_SGLANG_ROUTER_PREFILL_POLICY:-consistent_hashing}"
SLIME_SGLANG_ROUTER_DECODE_POLICY="${SLIME_SGLANG_ROUTER_DECODE_POLICY:-consistent_hashing}"
if [[ "${SLIME_PREFILL_NUM_SERVERS}" == "0" ]]; then
  SGLANG_LAYOUT_DESC="regular non-PD"
else
  SGLANG_LAYOUT_DESC="PD prefill_num_servers=${SLIME_PREFILL_NUM_SERVERS}"
fi

# ============ Qwen3.5/3.6-35B-A3B architecture ============
NLAYERS=40
FIRST_K_DENSE_REPLACE=0

arr=()
for ((i=0; i<NLAYERS; i++)); do
  if (( i < FIRST_K_DENSE_REPLACE )); then
    arr+=(0)
  else
    arr+=(1)
  fi
done
printf -v MOE_LAYER_FREQ "[%s]" "$(IFS=', '; echo "${arr[*]}")"

# ============ context length ============
MAX_CONTEXT_LEN="${MAX_CONTEXT_LEN:-96000}"
MAX_GEN_LEN="${MAX_GEN_LEN:-32768}"

# ============ paths: override before launching ============
HF_CHECKPOINT="${HF_CHECKPOINT:-/path/to/Qwen3.6-35B-A3B}"
REF_MODEL_PATH="${REF_MODEL_PATH:-/path/to/Qwen3.6-35B-A3B_torch_dist}"
PROMPT_DATA="${PROMPT_DATA:-/path/to/swe_train.jsonl}"
SANDBOX_METADATA_FILE="${SANDBOX_METADATA_FILE:-/path/to/sandbox_metadata.json}"

EXP_TAG="${EXP_TAG:-claudecode_ags_4nodes}"
CC_PROJECT="${CC_PROJECT:-cc-ags}"
CC_EXPERIMENT="${CC_EXPERIMENT:-${EXP_TAG}}"
LOG_DIR="${LOG_DIR:-/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/${CC_PROJECT}/${CC_EXPERIMENT}}"
RUN_ROOT="${RUN_ROOT:-${LOG_DIR}}"
SAVE_INTERVAL="${SAVE_INTERVAL:-10}"

# ============ logging ============
mkdir -p \
  "${LOG_DIR}/slime_save" \
  "${LOG_DIR}/wandb" \
  "${LOG_DIR}/rollout_dumps" \
  "${LOG_DIR}/launcher_logs" \
  "${LOG_DIR}/recorder_logs" \
  "${LOG_DIR}/transcripts"
LOG_FILE="${LOG_DIR}/run.log"
echo "======================================================================"
echo "Training log: ${LOG_FILE}"
echo "RUN_ROOT=${RUN_ROOT}"
echo "LOG_DIR=${LOG_DIR}"
echo "======================================================================"

MODEL_ARGS=(
   --spec "slime_plugins.models.qwen3_5" "get_qwen3_5_spec"

   --disable-bias-linear
   --qk-layernorm
   --group-query-attention
   --num-attention-heads 16
   --num-query-groups 2
   --kv-channels 256
   --num-layers 40
   --hidden-size 2048
   --ffn-hidden-size 512
   --use-gated-attention

   --normalization RMSNorm
   --apply-layernorm-1p
   --position-embedding-type rope
   --norm-epsilon 1e-6
   --rotary-percent 0.25
   --swiglu
   --untie-embeddings-and-output-weights
   --vocab-size 248320
   --rotary-base 10000000

   --moe-ffn-hidden-size 512
   --moe-shared-expert-intermediate-size 512
   --moe-router-score-function softmax
   --moe-token-dispatcher-type alltoall
   --moe-router-topk 8
   --moe-layer-freq "$MOE_LAYER_FREQ"
   --num-experts 256
   --moe-grouped-gemm
   --moe-token-drop-policy probs
   --moe-router-dtype fp32
   --moe-permute-fusion
   --moe-aux-loss-coeff 0

   --attention-output-gate
   --moe-shared-expert-gate
)

CKPT_ARGS=(
   --hf-checkpoint "${HF_CHECKPOINT}"
   --ref-load "${REF_MODEL_PATH}"
   --load "${LOG_DIR}/slime_save"
   --save "${LOG_DIR}/slime_save"
   --save-interval "${SAVE_INTERVAL}"
)

ROLLOUT_ARGS=(
   --custom-generate-function-path examples.coding_agent_rl.generate.generate
   --prompt-data "${PROMPT_DATA}"
   --input-key prompt
   --label-key label
   --metadata-key metadata
   --num-rollout "${NUM_ROLLOUT:-100}"
   --rollout-batch-size "${ROLLOUT_BATCH_SIZE:-64}"
   --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT:-8}"
   --rollout-max-context-len "${MAX_CONTEXT_LEN}"
   --rollout-max-response-len "${MAX_GEN_LEN}"
   --rollout-temperature 1.0
   --rollout-top-p 1.0
   --rollout-top-k -1
   --eval-temperature 0.6
   --eval-top-p 0.95
   --eval-top-k 20
   --rollout-stop-token-ids 248046 248044
   --num-steps-per-rollout 1
   --global-batch-size "${GLOBAL_BATCH_SIZE:-512}"
   --micro-batch-size 1
   --save-debug-rollout-data "${RUN_ROOT}/rollout_dumps/rollout_{rollout_id}.pt"
)

PERF_ARGS=(
   --tensor-model-parallel-size "${TP_SIZE}"
   --sequence-parallel
   --pipeline-model-parallel-size "${PP_SIZE}"
   --context-parallel-size "${CP_SIZE}"
   --expert-model-parallel-size "${EP_SIZE}"
   --expert-tensor-parallel-size "${ETP_SIZE}"
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1
   --max-tokens-per-gpu "$((MAX_CONTEXT_LEN / CP_SIZE))"
   --log-probs-chunk-size 1024
   --use-dynamic-batch-size
)

ALGO_ARGS=(
   --advantage-estimator gspo
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --kl-coef 0.00
   --entropy-coef 0.00
   --eps-clip 1e-4
   --eps-clip-high 2e-4
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
   --optimizer-cpu-offload
   --overlap-cpu-optimizer-d2h-h2d
   --use-precision-aware-optimizer
)

WANDB_KEY="${WANDB_KEY:-da5360db23b60734a69b22a9acf5fcb915cba018}"
WANDB_PROJECT="${WANDB_PROJECT:-${CC_PROJECT}}"
WANDB_GROUP="${WANDB_GROUP:-${CC_EXPERIMENT}}"
WANDB_ARGS=()
if [[ -n "${WANDB_KEY}" ]]; then
   WANDB_ARGS=(
      --use-wandb
      --wandb-project "${WANDB_PROJECT}"
      --wandb-group "${WANDB_GROUP}"
      --wandb-key "${WANDB_KEY}"
      --wandb-dir "${LOG_DIR}/wandb"
   )
fi

SGLANG_ARGS=(
   --rollout-num-gpus "${ROLLOUT_NUM_GPUS}"
   --rollout-num-gpus-per-engine "${ROLLOUT_TP_SIZE}"
   --sglang-server-concurrency "${SGLANG_SERVER_CONCURRENCY}"
   --router-policy "${SLIME_SGLANG_ROUTER_POLICY}"
   --router-prefill-policy "${SLIME_SGLANG_ROUTER_PREFILL_POLICY}"
   --router-decode-policy "${SLIME_SGLANG_ROUTER_DECODE_POLICY}"
   --sglang-mem-fraction-static "${ROLLOUT_MEM_UTILIZATION}"
   --sglang-enable-dp-attention
   --sglang-dp-size "${ROLLOUT_DP_SIZE}"
   --sglang-ep-size "${ROLLOUT_EP_SIZE}"
   --sglang-enable-dp-lm-head
   --sglang-moe-dense-tp-size 1
   --sglang-tool-call-parser qwen3_coder
   --sglang-reasoning-parser qwen3
   --sglang-speculative-algorithm EAGLE
   --sglang-speculative-num-steps 3
   --sglang-speculative-eagle-topk 1
   --sglang-speculative-num-draft-tokens 4
   --sglang-mamba-scheduler-strategy extra_buffer
)
if [[ "${SLIME_PREFILL_NUM_SERVERS}" != "0" ]]; then
   SGLANG_ARGS+=(--prefill-num-servers "${SLIME_PREFILL_NUM_SERVERS}")
fi

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
   --moe-token-dispatcher-type flex
   --moe-enable-deepep
   --colocate
)

# ============ ray cluster network ============
export MASTER_ADDR="${MASTER_ADDR:-${MLP_WORKER_0_HOST:-$(hostname -I | awk '{print $1}')}}"
export MASTER_PORT="${MASTER_PORT:-${MLP_WORKER_0_PORT:-6379}}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${MLP_SOCKET_IFNAME:-eth0}}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-${MLP_SOCKET_IFNAME:-eth0}}"

# ============ AGS / Claude Code rollout knobs ============
export SLIME_AGENT_SANDBOX_BACKEND="${SLIME_AGENT_SANDBOX_BACKEND:-ags}"
export SLIME_AGENT_AGS_ENV_FILE="${SLIME_AGENT_AGS_ENV_FILE:-/mnt/fsx-c/youtu-agent/zhijianzhou/.cos_ags.conf}"
export SLIME_AGENT_AGS_TOOL_ID="${SLIME_AGENT_AGS_TOOL_ID:-sdt-2zrjzxyl}"
export SLIME_AGENT_AGS_REGION="${SLIME_AGENT_AGS_REGION:-ap-guangzhou}"
export SLIME_AGENT_AGS_DOMAIN="${SLIME_AGENT_AGS_DOMAIN:-ap-guangzhou.tencentags.com}"
export SLIME_AGENT_AGS_ROLE_ARN="${SLIME_AGENT_AGS_ROLE_ARN:-qcs::cam::uin/100034032793:roleName/AGS_cam}"
export SLIME_AGENT_AGS_HTTP_ENDPOINT="${SLIME_AGENT_AGS_HTTP_ENDPOINT:-ags.tencentcloudapi.com}"
export SLIME_AGENT_AGS_IMAGE_REGISTRY_TYPE="${SLIME_AGENT_AGS_IMAGE_REGISTRY_TYPE:-enterprise}"
export SLIME_AGENT_AGS_TIMEOUT="${SLIME_AGENT_AGS_TIMEOUT:-45m}"
export SLIME_AGENT_AGS_BOOT_TIMEOUT_SEC="${SLIME_AGENT_AGS_BOOT_TIMEOUT_SEC:-600}"
export SLIME_AGENT_AGS_RUNTIME_TIMEOUT_SEC="${SLIME_AGENT_AGS_RUNTIME_TIMEOUT_SEC:-2700}"

export SWE_TOOLCHAIN_INSTALL_MODE="${SWE_TOOLCHAIN_INSTALL_MODE:-cos}"
export SWE_AGS_COS_MOUNT="${SWE_AGS_COS_MOUNT:-/mnt/code_agent}"
export SWE_AGS_NODE_PACKAGE="${SWE_AGS_NODE_PACKAGE:-node-v20.18.1-linux-x64.tar.xz}"
export SWE_AGS_CC_PREFIX_PACKAGE="${SWE_AGS_CC_PREFIX_PACKAGE:-cc-prefix-2.1.104-linux-x64.tar.gz}"
export SWE_AGS_NODE_DIR="${SWE_AGS_NODE_DIR:-/opt/node-cos}"
export SWE_AGS_CC_DIR="${SWE_AGS_CC_DIR:-/opt/cc-cos}"
export SWE_AGS_TCP_SLOW_START_AFTER_IDLE="${SWE_AGS_TCP_SLOW_START_AFTER_IDLE:-0}"

export SWE_CC_MODEL="${SWE_CC_MODEL:-slime-actor}"
export SWE_SANDBOX_METADATA_FILE="${SANDBOX_METADATA_FILE}"
export SWE_SANDBOX_IMAGE_METADATA_KEY="${SWE_SANDBOX_IMAGE_METADATA_KEY:-glm-platform/image}"
export SWE_TIME_BUDGET_SEC="${SWE_TIME_BUDGET_SEC:-1800}"
export SWE_EVAL_TIMEOUT_SEC="${SWE_EVAL_TIMEOUT_SEC:-600}"
export SWE_GENERATE_GUARD_SEC="${SWE_GENERATE_GUARD_SEC:-2700}"
export SWE_BOOT_CONCURRENCY="${SWE_BOOT_CONCURRENCY:-128}"
export SWE_BOOT_RETRIES="${SWE_BOOT_RETRIES:-2}"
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

# Prefer ALB/public callback for AGS. If unset, generate.py falls back to
# SLIME_HEAD_HOST + SHIM_PORT.
export SLIME_HEAD_HOST="${SLIME_HEAD_HOST:-${MASTER_ADDR:-${MLP_WORKER_0_HOST:-127.0.0.1}}}"
export SHIM_BIND_HOST="${SHIM_BIND_HOST:-0.0.0.0}"
export SHIM_PORT="${SHIM_PORT:-9002}"
if [[ -z "${SLIME_ADAPTER_PUBLIC_URL:-${ANTHROPIC_BASE_URL:-}}" ]]; then
  if [[ "${USE_EXTERNAL_RAY}" == "1" ]]; then
    export SLIME_ADAPTER_PUBLIC_URL="http://k8s-raysyste-ccagsrec-d90d08e637-1588391822.eu-north-1.elb.amazonaws.com"
  else
    export SLIME_ADAPTER_PUBLIC_URL="http://k8s-raysyste-slimerec-19cd5c1e6b-2029057563.eu-north-1.elb.amazonaws.com"
  fi
else
  export SLIME_ADAPTER_PUBLIC_URL="${SLIME_ADAPTER_PUBLIC_URL:-${ANTHROPIC_BASE_URL:-}}"
fi
if [[ -n "${SLIME_ADAPTER_PUBLIC_URL}" ]]; then
  export ANTHROPIC_BASE_URL="${SLIME_ADAPTER_PUBLIC_URL}"
fi

# Optional: register a read-only investigator sub-agent.
SETTINGS_JSON='{"permissions":{"defaultMode":"bypassPermissions"},"autoCompactEnabled":true,"autoCompactWindow":80000}'
AGENTS_JSON='{"investigator":{"description":"Searches the repo for relevant files before any edit","prompt":"You are an investigator sub-agent. Use Grep/Read/Glob to find every file relevant to the user task, then return a short bulleted summary. Do NOT edit anything.","tools":["Grep","Read","Glob"]}}'
export SWE_CLAUDE_EXTRA_ARGS="${SWE_CLAUDE_EXTRA_ARGS:---settings '${SETTINGS_JSON}' --disable-slash-commands --agents '${AGENTS_JSON}' --disallowedTools WebFetch WebSearch}"

# ============ proxy bypass for in-cluster traffic ============
export no_proxy="127.0.0.1,${MASTER_ADDR},${SLIME_HEAD_HOST}"
export NO_PROXY="${no_proxy}"

cd "${SLIME_DIR}"

# ============ bring up ray cluster ============
HOSTFILE="${HOSTFILE:-/root/mpi_rack_hostfile}"
ACTOR_NUM_NODES="${ACTOR_NUM_NODES:-4}"
ACTOR_NUM_GPUS_PER_NODE="${ACTOR_NUM_GPUS_PER_NODE:-8}"

if [[ "${USE_EXTERNAL_RAY}" == "1" ]]; then
  echo "USE_EXTERNAL_RAY=1; reusing Ray cluster started by the multinode wrapper."
  ray status --address="${MASTER_ADDR}:${MASTER_PORT}" || ray status || true
else
  ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "${ACTOR_NUM_GPUS_PER_NODE}" \
     --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

  if [[ -f "${HOSTFILE}" ]]; then
    for WORKER_IP in $(awk '{print $1}' "${HOSTFILE}"); do
      [[ -z "${WORKER_IP}" ]] && continue
      [[ "${WORKER_IP}" == "${MASTER_ADDR}" ]] && continue
      echo "Starting Ray worker on ${WORKER_IP}"
      ssh -o StrictHostKeyChecking=no "root@${WORKER_IP}" \
        "pkill -9 sglang ; ray stop --force ; pkill -9 python ; \
         ray start --address=${MASTER_ADDR}:6379 --num-gpus ${ACTOR_NUM_GPUS_PER_NODE} \
           --node-ip-address ${WORKER_IP} --disable-usage-stats" &
    done
    wait
  fi

  echo "Waiting for Ray cluster to stabilize..."
  sleep 30
  ray status
fi

# ============ runtime env propagated to ray workers ============
export SLIME_DIR
export FI_EFA_FORK_SAFE="${FI_EFA_FORK_SAFE:-1}"
export MOONCAKE_PROTOCOL="${MOONCAKE_PROTOCOL:-efa}"
export FI_HMEM="${FI_HMEM:-cuda}"
export FI_HMEM_CUDA_USE_DMABUF="${FI_HMEM_CUDA_USE_DMABUF:-1}"
export FI_HMEM_CUDA_USE_GDRCOPY="${FI_HMEM_CUDA_USE_GDRCOPY:-0}"
export SLIME_SGLANG_FLUSH_CACHE_RETRIES="${SLIME_SGLANG_FLUSH_CACHE_RETRIES:-180}"
unset PYTORCH_CUDA_ALLOC_CONF
RUNTIME_ENV_JSON=$(python3 - <<PY
import json, os
keys = (
    "no_proxy", "NO_PROXY",
    "MASTER_ADDR", "MASTER_PORT", "GLOO_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME",
    "FI_PROVIDER", "FI_EFA_USE_DEVICE_RDMA", "FI_EFA_FORK_SAFE",
    "FI_HMEM", "FI_HMEM_CUDA_USE_DMABUF", "FI_HMEM_CUDA_USE_GDRCOPY",
    "MOONCAKE_PROTOCOL", "SLIME_SGLANG_FLUSH_CACHE_RETRIES",
    "SLIME_PAD_ROLLOUT_TO_GLOBAL_BATCH",
    "SGLANG_DISAGGREGATION_TRANSFER_TIMEOUT",
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT",
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT",
    "SLIME_SGLANG_ROUTER_POLICY",
    "SLIME_SGLANG_ROUTER_PREFILL_POLICY",
    "SLIME_SGLANG_ROUTER_DECODE_POLICY",
    "NCCL_NET_PLUGIN", "LD_LIBRARY_PATH",
    "TORCH_NCCL_ASYNC_ERROR_HANDLING", "NCCL_DEBUG",
    "NCCL_LAUNCH_MODE", "NCCL_NET_SHARED_COMMS",
    "SLIME_HEAD_HOST", "SHIM_BIND_HOST", "SHIM_PORT",
    "SLIME_ADAPTER_PUBLIC_URL", "ANTHROPIC_BASE_URL",
    "SLIME_AGENT_SANDBOX_BACKEND", "SLIME_AGENT_AGS_ENV_FILE",
    "AGS_SECRET_ID", "AGS_SECRET_KEY",
    "SLIME_AGENT_AGS_TOOL_ID", "SLIME_AGENT_AGS_REGION",
    "SLIME_AGENT_AGS_DOMAIN", "SLIME_AGENT_AGS_ROLE_ARN",
    "SLIME_AGENT_AGS_HTTP_ENDPOINT", "SLIME_AGENT_AGS_IMAGE_REGISTRY_TYPE",
    "SLIME_AGENT_AGS_TIMEOUT", "SLIME_AGENT_AGS_BOOT_TIMEOUT_SEC",
    "SLIME_AGENT_AGS_RUNTIME_TIMEOUT_SEC",
    "SWE_TOOLCHAIN_INSTALL_MODE", "SWE_AGS_COS_MOUNT",
    "SWE_AGS_NODE_PACKAGE", "SWE_AGS_CC_PREFIX_PACKAGE",
    "SWE_AGS_NODE_DIR", "SWE_AGS_CC_DIR",
    "SWE_AGS_TCP_SLOW_START_AFTER_IDLE",
    "SWE_CC_MODEL", "SWE_SANDBOX_METADATA_FILE", "SWE_SANDBOX_IMAGE_METADATA_KEY",
    "SWE_TIME_BUDGET_SEC", "SWE_EVAL_TIMEOUT_SEC", "SWE_GENERATE_GUARD_SEC",
    "SWE_BOOT_CONCURRENCY", "SWE_BOOT_RETRIES", "SWE_API_TIMEOUT_MS",
    "SWE_CLAUDE_EXTRA_ARGS", "SWE_CC_PROMPT",
    "SWE_CLAUDE_CODE_MAX_OUTPUT_TOKENS",
    "SWE_CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING",
    "SWE_CLAUDE_CODE_SKIP_PROMPT_HISTORY",
    "SWE_CLAUDE_CODE_DISABLE_TERMINAL_TITLE",
    "SWE_BASH_DEFAULT_TIMEOUT_MS", "SWE_BASH_MAX_TIMEOUT_MS",
    "SWE_BASH_MAX_OUTPUT_LENGTH",
    "SWE_CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS",
    "SWE_ROLLOUT_TIMELINE", "SWE_ROLLOUT_TIMELINE_DIR",
)
env = {k: os.environ[k] for k in keys if k in os.environ and os.environ[k] != ""}
env["TP_SOCKET_IFNAME"] = os.environ["GLOO_SOCKET_IFNAME"]
env["PYTHONPATH"] = f"/root/Megatron-LM/:{os.environ['SLIME_DIR']}"
env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
env["NCCL_NVLS_ENABLE"] = "0"
print(json.dumps({"env_vars": env}))
PY
)

verify_mooncake_efa_stack() {
  echo "=== Mooncake/SGLang EFA diagnostic ==="
  python3 - <<'PY' || true
import importlib.util
import os
import subprocess

env_keys = (
    "MOONCAKE_PROTOCOL",
    "FI_PROVIDER",
    "FI_EFA_USE_DEVICE_RDMA",
    "FI_EFA_FORK_SAFE",
    "FI_HMEM",
    "FI_HMEM_CUDA_USE_DMABUF",
    "FI_HMEM_CUDA_USE_GDRCOPY",
    "SLIME_SGLANG_FLUSH_CACHE_RETRIES",
    "PYTORCH_CUDA_ALLOC_CONF",
)
print("[env]")
for key in env_keys:
    print(f"{key}={os.environ.get(key)}")

print("[mooncake.engine]")
try:
    spec = importlib.util.find_spec("mooncake.engine")
    origin = spec.origin if spec else None
    print(f"origin={origin}")
    if origin and os.path.exists(origin):
        print(f"size={os.path.getsize(origin)}")
        for tool, args in (
            ("nm", ["nm", "-D", origin]),
            ("strings", ["strings", origin]),
        ):
            try:
                out = subprocess.run(args, check=False, text=True, capture_output=True, timeout=20)
                text = out.stdout + out.stderr
                print(f"{tool}.EfaTransport_count={text.count('EfaTransport')}")
                if tool == "strings":
                    marker = "EfaTransport: Initialized EFA device"
                    print(f"strings.has_efa_init_marker={marker in text}")
            except Exception as exc:
                print(f"{tool}.ERROR={type(exc).__name__}: {exc}")
except Exception as exc:
    print(f"mooncake.engine.ERROR={type(exc).__name__}: {exc}")

print("[sglang patch]")
try:
    import sglang

    base = os.path.dirname(sglang.__file__)
    print(f"sglang.__file__={sglang.__file__}")
    for rel in (
        "srt/distributed/device_communicators/mooncake_transfer_engine.py",
        "srt/model_executor/model_runner.py",
    ):
        path = os.path.join(base, rel)
        try:
            text = open(path, "r", encoding="utf-8").read()
            expr = 'os.environ.get("MOONCAKE_PROTOCOL", "rdma")'
            print(
                f"{rel}: exists=True "
                f"has_MOONCAKE_PROTOCOL={'MOONCAKE_PROTOCOL' in text} "
                f"has_protocol_expr={expr in text}"
            )
        except Exception as exc:
            print(f"{rel}: ERROR={type(exc).__name__}: {exc}")
except Exception as exc:
    print(f"sglang.ERROR={type(exc).__name__}: {exc}")
PY
  echo "=== End Mooncake/SGLang EFA diagnostic ==="
}

echo "=== claudecode-ags 4-node Qwen35B SWE run ==="
echo "ACTOR_NUM_NODES=${ACTOR_NUM_NODES}"
echo "ACTOR_NUM_GPUS_PER_NODE=${ACTOR_NUM_GPUS_PER_NODE}"
echo "train topology: TP=${TP_SIZE} PP=${PP_SIZE} CP=${CP_SIZE} EP=${EP_SIZE} ETP=${ETP_SIZE}"
echo "regular_dp=$(( ACTOR_NUM_NODES * ACTOR_NUM_GPUS_PER_NODE / (TP_SIZE * PP_SIZE * CP_SIZE) ))"
echo "expert_dp=$(( ACTOR_NUM_NODES * ACTOR_NUM_GPUS_PER_NODE / (ETP_SIZE * EP_SIZE * PP_SIZE) ))"
echo "rollout: gpus=${ROLLOUT_NUM_GPUS} tp=${ROLLOUT_TP_SIZE} dp=${ROLLOUT_DP_SIZE} ep=${ROLLOUT_EP_SIZE}"
echo "SGLang layout: ${SGLANG_LAYOUT_DESC} total_engines=$(( ROLLOUT_NUM_GPUS / ROLLOUT_TP_SIZE ))"
echo "AGS concurrency: run=$(( SGLANG_SERVER_CONCURRENCY * (ROLLOUT_NUM_GPUS / ROLLOUT_TP_SIZE) )) boot=${SWE_BOOT_CONCURRENCY}"
echo "[cc-ags] PD router affinity: policy=${SLIME_SGLANG_ROUTER_POLICY} prefill=${SLIME_SGLANG_ROUTER_PREFILL_POLICY} decode=${SLIME_SGLANG_ROUTER_DECODE_POLICY}"
echo "[cc-ags] Mooncake EFA env: MOONCAKE_PROTOCOL=${MOONCAKE_PROTOCOL} FI_HMEM=${FI_HMEM} FI_HMEM_CUDA_USE_DMABUF=${FI_HMEM_CUDA_USE_DMABUF} FI_HMEM_CUDA_USE_GDRCOPY=${FI_HMEM_CUDA_USE_GDRCOPY}"
echo "[cc-ags] rollout padding: SLIME_PAD_ROLLOUT_TO_GLOBAL_BATCH=${SLIME_PAD_ROLLOUT_TO_GLOBAL_BATCH:-0}"
echo "[cc-ags] disagg timeout: transfer=${SGLANG_DISAGGREGATION_TRANSFER_TIMEOUT:-<default>} bootstrap=${SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT:-<default>} waiting=${SGLANG_DISAGGREGATION_WAITING_TIMEOUT:-<default>}"
echo "PROMPT_DATA=${PROMPT_DATA}"
echo "SANDBOX_METADATA_FILE=${SANDBOX_METADATA_FILE}"
echo "SLIME_ADAPTER_PUBLIC_URL=${SLIME_ADAPTER_PUBLIC_URL:-<fallback-to-head-host>}"
echo "LOG_DIR=${LOG_DIR}"
verify_mooncake_efa_stack

ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 -u train.py \
   --actor-num-nodes "${ACTOR_NUM_NODES}" \
   --actor-num-gpus-per-node "${ACTOR_NUM_GPUS_PER_NODE}" \
   "${MODEL_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${ROLLOUT_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${WANDB_ARGS[@]}" \
   "${ALGO_ARGS[@]}" \
   "${PERF_ARGS[@]}" \
   "${SGLANG_ARGS[@]}" \
   "${MISC_ARGS[@]}" \
   2>&1 | tee "${LOG_FILE}"

echo "RUN_ROOT=${RUN_ROOT}"
