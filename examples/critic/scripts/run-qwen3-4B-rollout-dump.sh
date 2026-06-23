#!/bin/bash

set -ex

# Collect fixed-actor rollout batches for critic warmup.
# This script does not train actor or critic and does not update rollout weights.

pkill -9 sglang 2>/dev/null || true
sleep 3
ray stop --force 2>/dev/null || true
pkill -9 ray python 2>/dev/null || true
sleep 3

export PYTHONUNBUFFERED=1

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
HAS_NVLINK=$([ "$NVLINK_COUNT" -gt 0 ] && echo 1 || echo 0)
echo "HAS_NVLINK: $HAS_NVLINK (detected $NVLINK_COUNT NVLink references)"

if command -v nvidia-smi >/dev/null 2>&1; then
   DETECTED_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')
else
   DETECTED_GPUS=0
fi
NUM_GPUS=${NUM_GPUS:-${DETECTED_GPUS}}
if [ -z "$NUM_GPUS" ] || [ "$NUM_GPUS" -le 0 ]; then
   NUM_GPUS=8
fi
echo "NUM_GPUS: $NUM_GPUS"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." &>/dev/null && pwd)"
SINGLE_NODE_NCCL_ENV=${SINGLE_NODE_NCCL_ENV:-${REPO_ROOT}/examples/critic/single_node_nccl.env}
if [[ "${LOAD_SINGLE_NODE_NCCL_ENV:-1}" == "1" && -f "${SINGLE_NODE_NCCL_ENV}" ]]; then
   # Disable inherited EFA/ofi-nccl settings for local single-node Docker runs.
   source "${SINGLE_NODE_NCCL_ENV}"
fi
source "${REPO_ROOT}/scripts/models/qwen3-4B.sh"

MODEL_DIR=${MODEL_DIR:-/mnt/fsx-c/youtu-agent/zhijianzhou/Model/Qwen/Qwen3-4B}
REF_LOAD=${REF_LOAD:-/mnt/fsx-c/youtu-agent/zhijianzhou/Model_Megatron/Qwen/Qwen3-4B}
RUN_ROOT=${RUN_ROOT:-/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b}
DATA_PATH=${DATA_PATH:-/mnt/fsx-c/youtu-agent/zhijianzhou/datasets/dapo_17k/train.jsonl}

NUM_ROLLOUT=${NUM_ROLLOUT:-30}
START_ROLLOUT_ID=${START_ROLLOUT_ID:-0}
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-128}
N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT:-8}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-$((ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT))}
ROLLOUT_MAX_RESPONSE_LEN=${ROLLOUT_MAX_RESPONSE_LEN:-7168}
ROLLOUT_TEMPERATURE=${ROLLOUT_TEMPERATURE:-1}
ROLLOUT_TOP_P=${ROLLOUT_TOP_P:-1.0}
ROLLOUT_TOP_K=${ROLLOUT_TOP_K:--1}
ROLLOUT_TOP_LOGPROBS_NUM=${ROLLOUT_TOP_LOGPROBS_NUM:-10}

ROLLOUT_NUM_GPUS=${ROLLOUT_NUM_GPUS:-${NUM_GPUS}}
ROLLOUT_NUM_GPUS_PER_ENGINE=${ROLLOUT_NUM_GPUS_PER_ENGINE:-1}
SGLANG_MEM_FRACTION_STATIC=${SGLANG_MEM_FRACTION_STATIC:-0.7}
SGLANG_SERVER_CONCURRENCY=${SGLANG_SERVER_CONCURRENCY:-64}
OVER_SAMPLING_BATCH_SIZE=${OVER_SAMPLING_BATCH_SIZE:-${ROLLOUT_BATCH_SIZE}}

mkdir -p "${RUN_ROOT}/rollout_dumps"

CKPT_ARGS=(
   --hf-checkpoint "${MODEL_DIR}"
   --ref-load "${REF_LOAD}"
   --load "${REF_LOAD}"
   --save "${RUN_ROOT}/unused_train_ckpt"
   --save-interval 999999
)

ROLLOUT_ARGS=(
   --rollout-function-path slime.rollout.fully_async_rollout.generate_rollout_fully_async
   --prompt-data "${DATA_PATH}"
   --input-key prompt
   --label-key label
   --apply-chat-template
   --rollout-shuffle
   --rm-type deepscaler
   --num-rollout "${NUM_ROLLOUT}"
   --start-rollout-id "${START_ROLLOUT_ID}"
   --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
   --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT}"
   --over-sampling-batch-size "${OVER_SAMPLING_BATCH_SIZE}"
   --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN}"
   --rollout-temperature "${ROLLOUT_TEMPERATURE}"
   --rollout-top-p "${ROLLOUT_TOP_P}"
   --rollout-top-k "${ROLLOUT_TOP_K}"
   --rollout-top-logprobs-num "${ROLLOUT_TOP_LOGPROBS_NUM}"
   --global-batch-size "${GLOBAL_BATCH_SIZE}"
   --balance-data
)

PERF_ARGS=(
   --tensor-model-parallel-size 2
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1
   --use-dynamic-batch-size
   --max-tokens-per-gpu 9216
)

GRPO_PLACEHOLDER_ARGS=(
   --advantage-estimator grpo
   --kl-loss-coef 0.00
   --entropy-coef 0.00
)

OPTIMIZER_PLACEHOLDER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
)

SGLANG_ARGS=(
   --rollout-num-gpus "${ROLLOUT_NUM_GPUS}"
   --rollout-num-gpus-per-engine "${ROLLOUT_NUM_GPUS_PER_ENGINE}"
   --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION_STATIC}"
   --sglang-server-concurrency "${SGLANG_SERVER_CONCURRENCY}"
)

DEBUG_ARGS=(
   --debug-rollout-only
   --fully-async-include-aborted-groups
   --save-debug-rollout-data "${RUN_ROOT}/rollout_dumps/rollout_{rollout_id}.pt"
)

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
)

export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "${NUM_GPUS}" --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"/root/Megatron-LM/\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\"
  }
}"

ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 train.py \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node "${NUM_GPUS}" \
   "${MODEL_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${ROLLOUT_ARGS[@]}" \
   "${OPTIMIZER_PLACEHOLDER_ARGS[@]}" \
   "${GRPO_PLACEHOLDER_ARGS[@]}" \
   "${PERF_ARGS[@]}" \
   "${SGLANG_ARGS[@]}" \
   "${DEBUG_ARGS[@]}" \
   "${MISC_ARGS[@]}"
