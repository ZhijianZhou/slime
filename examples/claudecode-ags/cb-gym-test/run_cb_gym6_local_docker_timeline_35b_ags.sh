#!/usr/bin/env bash
# Host-side wrapper for a local-in-docker cb-gym 6-sample Claude Code rollout.

set -euo pipefail

CONTAINER="${CONTAINER:-qy-dexterzhou-gpu0_1_2_3_4_5_6_7}"
SCRIPT_PATH="${SCRIPT_PATH:-/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime/examples/claudecode-ags/cb-gym-test/run_cb_gym6_local_docker_timeline_35b_ags.sh}"

if [[ "${RUNNING_INSIDE_DOCKER:-0}" != "1" ]]; then
  echo "=== Re-enter Docker container ==="
  echo "CONTAINER=${CONTAINER}"
  echo "SCRIPT_PATH=${SCRIPT_PATH}"
  exec sudo docker exec \
    -e RUNNING_INSIDE_DOCKER=1 \
    -e CONTAINER="${CONTAINER}" \
    -e SCRIPT_PATH="${SCRIPT_PATH}" \
    "${CONTAINER}" /bin/bash -lc "bash ${SCRIPT_PATH@Q}"
fi

ROOT="${ROOT:-/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge}"
SLIME_DIR="${SLIME_DIR:-${ROOT}/slime}"
HANDOFF_DIR="${HANDOFF_DIR:-/mnt/fsx-c/youtu-agent/zhijianzhou/datasets/cb-gym/handoff_mvp6_20260605_1820}"
RUNNER="${SLIME_DIR}/examples/claudecode-ags/run_swe484_local_docker_timeline_35b_ags.sh"

export PROMPT_DATA="${PROMPT_DATA:-${HANDOFF_DIR}/data.slime_generate.jsonl}"
export EXPECTED_ROWS="${EXPECTED_ROWS:-6}"
export CC_PROJECT="${CC_PROJECT:-cc-ags}"
export CC_EXPERIMENT="${CC_EXPERIMENT:-cb-gym6-local-docker-timeline-35b-ags}"
export RUN_ROOT="${RUN_ROOT:-/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/${CC_PROJECT}/${CC_EXPERIMENT}/eval_$(date -u +%Y%m%d_%H%M%S)}"
export ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-6}"
export N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-1}"
export NUM_ROLLOUT="${NUM_ROLLOUT:-1}"
export SWE_TIME_BUDGET_SEC="${SWE_TIME_BUDGET_SEC:-1800}"
export SWE_EVAL_TIMEOUT_SEC="${SWE_EVAL_TIMEOUT_SEC:-900}"
export SWE_GENERATE_GUARD_SEC="${SWE_GENERATE_GUARD_SEC:-2700}"
export ROLLOUT_TASK_TIMEOUT_SEC="${ROLLOUT_TASK_TIMEOUT_SEC:-7200}"
export SWE_BOOT_CONCURRENCY="${SWE_BOOT_CONCURRENCY:-6}"
export SGLANG_SERVER_CONCURRENCY="${SGLANG_SERVER_CONCURRENCY:-128}"
export ROLLOUT_NUM_GPUS="${ROLLOUT_NUM_GPUS:-8}"
export ROLLOUT_TP_SIZE="${ROLLOUT_TP_SIZE:-2}"
export ROLLOUT_NUM_GPUS_PER_ENGINE="${ROLLOUT_NUM_GPUS_PER_ENGINE:-${ROLLOUT_TP_SIZE}}"
export SGLANG_MEM_FRACTION_STATIC="${SGLANG_MEM_FRACTION_STATIC:-0.90}"

echo "=== cb-gym6 local docker Claude Code rollout ==="
echo "SLIME_DIR=${SLIME_DIR}"
echo "HANDOFF_DIR=${HANDOFF_DIR}"
echo "PROMPT_DATA=${PROMPT_DATA}"
echo "RUN_ROOT=${RUN_ROOT}"
echo "EXPECTED_ROWS=${EXPECTED_ROWS}"
echo "ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE}"
echo "N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT}"
echo "SWE_TIME_BUDGET_SEC=${SWE_TIME_BUDGET_SEC}"
echo "SWE_EVAL_TIMEOUT_SEC=${SWE_EVAL_TIMEOUT_SEC}"
echo "SWE_BOOT_CONCURRENCY=${SWE_BOOT_CONCURRENCY}"
echo "SGLANG_SERVER_CONCURRENCY=${SGLANG_SERVER_CONCURRENCY}"
echo "ROLLOUT_NUM_GPUS=${ROLLOUT_NUM_GPUS}"
echo "ROLLOUT_TP_SIZE=${ROLLOUT_TP_SIZE}"

bash "${RUNNER}"

echo "=== Compute cb-gym error2task metrics ==="
python3 "${SLIME_DIR}/examples/claudecode-ags/cb-gym-test/cb_gym_rollout_metrics.py" \
  --rollout-glob "${RUN_ROOT}/rollout_*.pt" \
  --n "${N_SAMPLES_PER_PROMPT}" \
  --summary-out "${RUN_ROOT}/cb_gym_metrics.json" \
  --per-problem-out "${RUN_ROOT}/cb_gym_per_problem.jsonl"

echo "=== cb-gym eval output ==="
echo "RUN_ROOT=${RUN_ROOT}"
echo "CB_SUMMARY=${RUN_ROOT}/cb_gym_metrics.json"
echo "CB_PER_PROBLEM=${RUN_ROOT}/cb_gym_per_problem.jsonl"
echo "ROLLOUT_DUMPS=${RUN_ROOT}/rollout_*.pt"
echo "TIMELINE_HTML=${RUN_ROOT}/timeline_report.html"
