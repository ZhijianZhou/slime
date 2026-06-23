#!/bin/bash

set -ex

# Replay rollout dumps and train only the PPO critic.

pkill -9 sglang 2>/dev/null || true
sleep 3
ray stop --force 2>/dev/null || true
pkill -9 ray python 2>/dev/null || true
sleep 3

export PYTHONUNBUFFERED=1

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
ACTOR_LOAD=${ACTOR_LOAD:-/mnt/fsx-c/youtu-agent/zhijianzhou/Model_Megatron/Qwen/Qwen3-4B}
CRITIC_LOAD=${CRITIC_LOAD:-${ACTOR_LOAD}}
RUN_ROOT=${RUN_ROOT:-/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b}
if [[ -z "${ROLLOUT_DUMP_TEMPLATE:-}" ]]; then
   ROLLOUT_DUMP_TEMPLATE="${RUN_ROOT}/rollout_dumps/rollout_{rollout_id}.pt"
fi

NUM_ROLLOUT=${NUM_ROLLOUT:-30}
NUM_CRITIC_ONLY_STEPS=${NUM_CRITIC_ONLY_STEPS:-${NUM_ROLLOUT}}
START_ROLLOUT_ID=${START_ROLLOUT_ID:-0}
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-128}
N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT:-8}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-$((ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT))}

ACTOR_LR=${ACTOR_LR:-1e-6}
CRITIC_LR=${CRITIC_LR:-1e-5}

mkdir -p "${RUN_ROOT}/critic_ckpt"

MEGATRON_CONFIG=$(mktemp /tmp/slime_qwen3_4b_critic_warmup.XXXXXX.yaml)
cat > "${MEGATRON_CONFIG}" <<EOF
megatron:
  - name: default
    role: critic
    overrides:
      lr: ${CRITIC_LR}
      load: ${CRITIC_LOAD}
      save: ${RUN_ROOT}/critic_ckpt
  - name: default
    role: actor
    overrides:
      lr: ${ACTOR_LR}
      load: ${ACTOR_LOAD}
      save: ${RUN_ROOT}/unused_actor_ckpt
EOF

CKPT_ARGS=(
   --hf-checkpoint "${MODEL_DIR}"
   --ref-load "${REF_LOAD}"
   --load "${ACTOR_LOAD}"
   --save "${RUN_ROOT}/unused_actor_ckpt"
   --save-interval 1
)

ROLLOUT_REPLAY_ARGS=(
   --load-debug-rollout-data "${ROLLOUT_DUMP_TEMPLATE}"
   --disable-rollout-global-dataset
   --start-rollout-id "${START_ROLLOUT_ID}"
   --num-rollout "${NUM_ROLLOUT}"
   --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
   --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT}"
   --global-batch-size "${GLOBAL_BATCH_SIZE}"
   --rollout-num-gpus 0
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

PPO_CRITIC_ARGS=(
   --advantage-estimator ppo
   --use-kl-loss
   --kl-loss-coef 0.00
   --kl-loss-type k1
   --kl-coef 0.00
   --entropy-coef 0.00
   --eps-clip 4e-4
   --num-critic-only-steps "${NUM_CRITIC_ONLY_STEPS}"
   --normalize-advantages
   --megatron-config-path "${MEGATRON_CONFIG}"
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr "${ACTOR_LR}"
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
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
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\"
  }
}"

RAY_SUBMIT_ARGS=(--address="http://127.0.0.1:8265")
if [[ "${RAY_JOB_NO_WAIT:-0}" == "1" ]]; then
   RAY_SUBMIT_ARGS+=(--no-wait)
fi

ray job submit "${RAY_SUBMIT_ARGS[@]}" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 train.py \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node "${NUM_GPUS}" \
   "${MODEL_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${ROLLOUT_REPLAY_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${PPO_CRITIC_ARGS[@]}" \
   "${PERF_ARGS[@]}" \
   "${MISC_ARGS[@]}"
