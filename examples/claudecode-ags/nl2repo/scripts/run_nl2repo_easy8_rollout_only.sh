#!/usr/bin/env bash
# Host-side NL2Repo Easy-8 rollout-only launcher.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export NL2REPO_TASK_PRESET="${NL2REPO_TASK_PRESET:-easy8}"
export ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-8}"
export N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-8}"
export CC_EXPERIMENT="${CC_EXPERIMENT:-nl2repo-easy8-rollout-only}"
export SCRIPT_PATH="${SCRIPT_PATH:-${SCRIPT_DIR}/run_nl2repo_easy8_rollout_only.sh}"

exec bash "${SCRIPT_DIR}/run_nl2repo_retrying_rollout_only.sh"
