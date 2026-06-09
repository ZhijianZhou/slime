#!/bin/bash
# =============================================================================
# 4-node Ray entrypoint for Qwen3.5-35B-A3B cc x slime AGS training.
#
# Run this SAME command in every pod. It configures the generic multinode Ray
# launcher, which branches by RANK and invokes run_qwen36_35b_a3b_swe_4nodes_ags.sh
# only on rank 0 with USE_EXTERNAL_RAY=1.
# =============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export NNODES="${NNODES:-4}"
export GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
export CC_TRAIN_SCRIPT="${CC_TRAIN_SCRIPT:-run_qwen36_35b_a3b_swe_4nodes_ags.sh}"

# The 35B checkpoint uses Model/Qwen/<name> and Model/Qwen/<name>_torch_dist.
# These overrides make run_ray_cc_ags_multinode.sh stage the correct layout on
# every node before workers join Ray.
export STAGE_MODEL_NAME="${STAGE_MODEL_NAME:-Qwen3.5-35B-A3B}"
export STAGE_DIST_NAME="${STAGE_DIST_NAME:-Qwen3.5-35B-A3B}"
export STAGE_HF_SRC="${STAGE_HF_SRC:-/mnt/fsx-c/youtu-agent/zhijianzhou/Model/Qwen/Qwen3.5-35B-A3B}"
export STAGE_DIST_SRC="${STAGE_DIST_SRC:-/mnt/fsx-c/youtu-agent/zhijianzhou/Model_Megatron/Qwen/Qwen3.5-35B-A3B}"
export STAGE_HF_DST="${STAGE_HF_DST:-/opt/dlami/nvme/preload/Model/Qwen/Qwen3.5-35B-A3B}"
export STAGE_DIST_DST="${STAGE_DIST_DST:-/opt/dlami/nvme/preload/Model_Megatron/Qwen/Qwen3.5-35B-A3B}"

# User-requested AGS concurrency for this 4-node run.
export CC_MAX_CONCURRENT_TRIALS="${CC_MAX_CONCURRENT_TRIALS:-512}"
export CC_MAX_CONCURRENT_SANDBOX_BOOT="${CC_MAX_CONCURRENT_SANDBOX_BOOT:-128}"

exec "${HERE}/run_ray_cc_ags_multinode.sh" "$@"
