#!/usr/bin/env bash
# 3P1D variant for the 4-node / 32-GPU cc-ags colocate run.
# With 32 rollout GPUs and 8 GPUs per engine, there are 4 rollout engines:
# 3 prefill engines and 1 decode engine.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"

export SLIME_PREFILL_NUM_SERVERS="${SLIME_PREFILL_NUM_SERVERS:-3}"

exec "${SCRIPT_DIR}/run_qwen36_35b_a3b_swe_4nodes_ags.sh" "$@"
