#!/bin/bash

set -ex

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
   source "${SINGLE_NODE_NCCL_ENV}"
fi
source "${REPO_ROOT}/scripts/models/qwen3-4B.sh"

MODEL_DIR=${MODEL_DIR:-/mnt/fsx-c/youtu-agent/zhijianzhou/Model/Qwen/Qwen3-4B}
REF_LOAD=${REF_LOAD:-/mnt/fsx-c/youtu-agent/zhijianzhou/Model_Megatron/Qwen/Qwen3-4B}
ACTOR_LOAD=${ACTOR_LOAD:-/mnt/fsx-c/youtu-agent/zhijianzhou/Model_Megatron/Qwen/Qwen3-4B}
RUN_ROOT=${RUN_ROOT:-/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b}
CRITIC_LOAD=${CRITIC_LOAD:-${RUN_ROOT}/critic_ckpt}
PROBE_ROLLOUT_DUMP=${PROBE_ROLLOUT_DUMP:-${RUN_ROOT}/rollout_dumps/rollout_0.pt}
PROBE_GROUP_INDEX=${PROBE_GROUP_INDEX:-}
PROBE_TARGET_CORRECT_LIST=${PROBE_TARGET_CORRECT_LIST:-1,4,7}
PROBE_GROUPS_PER_TARGET=${PROBE_GROUPS_PER_TARGET:-2}
PROBE_OUTPUT_DIR=${PROBE_OUTPUT_DIR:-${RUN_ROOT}/rb_probe/entropy_advantage_iter_0000029}
PROBE_POSITIONS_PER_SAMPLE=${PROBE_POSITIONS_PER_SAMPLE:-8}
PROBE_TOPM=${PROBE_TOPM:-10}
PROBE_ENTROPY_NUM_BUCKETS=${PROBE_ENTROPY_NUM_BUCKETS:-5}
CRITIC_LR=${CRITIC_LR:-1e-5}

MEGATRON_CONFIG=$(mktemp /tmp/slime_qwen3_4b_kvariance_probe.XXXXXX.yaml)
cat > "${MEGATRON_CONFIG}" <<EOF
megatron:
  - name: default
    role: critic
    overrides:
      lr: ${CRITIC_LR}
      load: ${CRITIC_LOAD}
      save: ${RUN_ROOT}/critic_probe_unused_save
  - name: default
    role: actor
    overrides:
      load: ${ACTOR_LOAD}
      save: ${RUN_ROOT}/critic_probe_unused_actor_save
EOF

CKPT_ARGS=(
   --hf-checkpoint "${MODEL_DIR}"
   --ref-load "${REF_LOAD}"
   --load "${ACTOR_LOAD}"
   --save "${RUN_ROOT}/critic_probe_unused_actor_save"
   --save-interval 1
   --no-load-optim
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

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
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
   --debug-train-only
   --megatron-config-path "${MEGATRON_CONFIG}"
   --rollout-batch-size 4
   --n-samples-per-prompt 1
   --global-batch-size 4
   --num-rollout 1
)

export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "${NUM_GPUS}" --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"/root/Megatron-LM/\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\"
  }
}"

PROBE_SELECTION_ARGS=(
   --probe-target-correct-list "${PROBE_TARGET_CORRECT_LIST}"
   --probe-groups-per-target "${PROBE_GROUPS_PER_TARGET}"
)
if [[ -n "${PROBE_GROUP_INDEX}" ]]; then
   PROBE_SELECTION_ARGS=(--probe-group-index "${PROBE_GROUP_INDEX}")
fi

ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 examples/critic/k_variance_probe.py \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node "${NUM_GPUS}" \
   "${MODEL_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${PERF_ARGS[@]}" \
   "${MISC_ARGS[@]}" \
   --probe-rollout-dump "${PROBE_ROLLOUT_DUMP}" \
   --probe-output-dir "${PROBE_OUTPUT_DIR}" \
   "${PROBE_SELECTION_ARGS[@]}" \
   --probe-positions-per-sample "${PROBE_POSITIONS_PER_SAMPLE}" \
   --probe-topm "${PROBE_TOPM}" \
   --probe-entropy-num-buckets "${PROBE_ENTROPY_NUM_BUCKETS}"
