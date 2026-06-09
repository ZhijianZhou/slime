#!/usr/bin/env bash
set -euo pipefail

SLIME_DIR="${SLIME_DIR:-/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime}"

cd "${SLIME_DIR}"

export SLIME_AGENT_SANDBOX_BACKEND="${SLIME_AGENT_SANDBOX_BACKEND:-ags}"
export SLIME_AGENT_AGS_ENV_FILE="${SLIME_AGENT_AGS_ENV_FILE:-/mnt/fsx-c/youtu-agent/zhijianzhou/.cos_ags.conf}"
export SLIME_AGENT_AGS_TIMEOUT="${SLIME_AGENT_AGS_TIMEOUT:-60m}"
export SLIME_AGENT_AGS_BOOT_TIMEOUT_SEC="${SLIME_AGENT_AGS_BOOT_TIMEOUT_SEC:-600}"
export SLIME_AGENT_AGS_RUNTIME_TIMEOUT_SEC="${SLIME_AGENT_AGS_RUNTIME_TIMEOUT_SEC:-120}"

python3 examples/claudecode-ags/cb-gym-test/direct_ags_deployment_debug.py \
  --diagnostic-wrapper \
  "$@"
