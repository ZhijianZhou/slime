#!/bin/bash
# =============================================================================
# SWE-Agent AGS RL training with slime — Qwen3-30B-A3B-Coder/Instruct
#
# Pipeline overview (synchronous train.py):
#
#   (1) Start the slime rollout_buffer server in a separate process:
#           cd slime_plugins/rollout_buffer && python buffer.py
#   (2) Submit this script, which launches train.py with
#           --rollout-function-path slime_plugins.rollout_buffer.rollout_buffer_example.generate_rollout
#           --rollout-task-type swe_agent_ags
#           --rollout-buffer-url  http://$MASTER_ADDR:8889
#       train.py starts Ray + sglang engines and, each rollout, issues
#       POST /start_rollout with a payload {remote_engine_url, remote_buffer_url,
#           task_type=swe_agent_ags, sampling_params, input_file, ...}.
#   (3) buffer.py discovers ``generator/swe_agent_generator.py`` via TASK_TYPE
#       and spins up its worker pool.  Each worker runs one SWE-Agent episode
#       end-to-end (AGS sandbox + ModelProxy + SWE-Agent subprocess), hits
#       the sglang OpenAI endpoint for every LLM turn, and pushes the final
#       (messages, reward, extra_info) triple to POST /buffer/write.
#   (4) train.py waits for rollout to finish, drains /get_rollout_data, tokenises
#       the messages via MultiTurnLossMaskGenerator, runs GRPO, then updates weights
#       before the next rollout (no train_async overlap).
#
# Colocation (--colocate): SGLang rollout engines share the same GPU placement group
# as the Megatron actor; rollout_num_gpus is set to actor_num_nodes * gpus_per_node
# by slime (see slime/utils/arguments.py). Offload train/rollout defaults apply.
#
# Required environment:
#   * Tencent Cloud AGS credentials — baked into the agent-loop YAML or
#     passed via TENCENTCLOUD_SECRET_ID / TENCENTCLOUD_SECRET_KEY.
#
# Log artifacts (under SAVE_DIR with default SAVE_ROOT / names):
#   logs/train_<ts>_<pid>.log + logs/latest_train.log — launcher + ray job submit stream
#   logs/buffer.log — rollout_buffer.py (nohup)
#   logs/ray/ — RAY_TMPDIR session (worker .log / .err, etc.)
#   trajectories/rollout_*.jsonl — --save-debug-rollout-data (written in a
#       background thread by default: tokenizer decode + I/O overlap with
#       driver-side training; omit --save-debug-rollout-data-sync unless you
#       need the file to exist before the rollout actor returns).
# =============================================================================

set -xeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# When launched via run_rl_32gpu.sh, this script runs inside an existing
# Ray Job. In that mode we must NOT stop/start Ray or submit a nested Ray job.
#
# We distinguish three Ray bring-up scenarios (this script previously
# conflated B and A, see comments below):
#
#   A. ``USE_EXTERNAL_RAY=1`` — we are already executing INSIDE a
#      submitted Ray Job (e.g. ``run_rl_32gpu.sh`` did ``ray job submit
#      -- bash run-sweagent...``).  Detected by ``RAY_JOB_ID`` /
#      ``RAY_JOB_SUBMISSION_ID``.  We must NOT touch Ray lifecycle and
#      MUST NOT nest another ``ray job submit`` (Ray forbids nesting).
#      ``train.py`` is exec'd directly in this shell.
#
#   B. ``RAY_HEAD_PRESTARTED=1`` — Ray cluster has already been started
#      *outside* this script (typically by ``ray/run_ray_slime_rl.sh``
#      which does ``ray start --head`` + workers and exports
#      ``RAY_ADDRESS=http://127.0.0.1:8265`` as the **dashboard** URL),
#      but we are NOT yet inside a Ray Job.  This is the exact path
#      0521 ``run-glm5.1-744B-A40B-RL-singlestep.sh`` used, and the one
#      this 0528 script was failing on.  We must NOT stop/restart Ray
#      (would kill the 48-node cluster), but we MUST submit ``train.py``
#      via ``ray job submit`` so the Ray Job framework owns the
#      ``RAY_ADDRESS`` interpretation — otherwise the inherited
#      ``http://...:8265`` makes ``ray.init()`` mis-detect Ray Client
#      mode and abort with
#      ``AssertionError: Module: http does not have ClientBuilder``.
#
#   C. Standalone — no external Ray at all.  We start Ray head locally,
#      then ``ray job submit`` against ``http://127.0.0.1:8265``.
USE_EXTERNAL_RAY="${USE_EXTERNAL_RAY:-}"
RAY_HEAD_PRESTARTED="${RAY_HEAD_PRESTARTED:-}"
if [ -z "${USE_EXTERNAL_RAY}" ]; then
    if [ -n "${RAY_JOB_ID:-}" ] || [ -n "${RAY_JOB_SUBMISSION_ID:-}" ]; then
        USE_EXTERNAL_RAY="1"
    else
        USE_EXTERNAL_RAY="0"
    fi
fi
if [ -z "${RAY_HEAD_PRESTARTED}" ]; then
    if [ "${USE_EXTERNAL_RAY}" = "0" ] && [ -n "${RAY_ADDRESS:-}" ]; then
        RAY_HEAD_PRESTARTED="1"
    else
        RAY_HEAD_PRESTARTED="0"
    fi
fi

# ---- Clean up any stale processes from a previous attempt ----
# Only the standalone path (scenario C) owns the Ray lifecycle; in
# scenarios A (inside ray job) and B (head pre-started by
# run_ray_slime_rl.sh) running ``ray stop --force`` / ``pkill -9 ray``
# would tear down the cluster the outer launcher just brought up.
if [ "${USE_EXTERNAL_RAY}" = "0" ] && [ "${RAY_HEAD_PRESTARTED}" = "0" ]; then
    pkill -9 sglang 2>/dev/null || true
    sleep 2
    ray stop --force 2>/dev/null || true
    pkill -9 ray 2>/dev/null || true
    pkill -9 "buffer.py" 2>/dev/null || true
    sleep 2
else
    # In external-ray / pre-started-head mode we only clean local stale generators.
    pkill -9 "buffer.py" 2>/dev/null || true
fi

# ============================================================
# Model shape (GLM-5.1 744B-A40B MoE — DeepSeek-V3.2 style, NSA)
# ------------------------------------------------------------
# Topology + MoE / MLA / NSA hyper-params live in
# ``scripts/models/glm5-744B-A40B.sh``. Sourcing this populates
# the ``MODEL_ARGS`` bash array that is forwarded verbatim to
# ``train.py`` further down.
#
# Key consequences relative to the previous Qwen3-30B-A3B source:
#   * 80 transformer layers (3 dense + 75 MoE) — needs PP=16 + VPP=5
#     downstream; see PERF_ARGS.
#   * 256 routed experts + 1 shared expert; MoE_FFN_HIDDEN=2048.
#   * MLA + qk-pos-emb-head-dim=64 + qk-head-dim=192 (DeepSeek-V3.2
#     family); rollout side MUST use SGLang's NSA attention backend
#     (see SGLANG_ARGS, ``--sglang-attention-backend nsa``).
#   * --enable-experimental flag in MODEL_ARGS turns on the
#     DeepSeekV32 Megatron path required for the indexer.
# ============================================================
source "${SCRIPT_DIR}/models/glm5-744B-A40B.sh"

# ============================================================
# Project / experiment naming
#
# VERL parity (target: run_swebench.coder.testexec.64k.64gpu.tione0511
#                       _w_penalty_scratch.sh, the script-mix penalty
#                       variant atop the canonical 0511 scratch run):
#   verl exp:  qwen3-coder-30bA3b-gspo-64k-h20-96g-64gpus-scale-testexec-0514-script-penalty
#   slime exp: qwen3-coder-a3b-sweagent-test_exec-0516-script-penalty
# Two clusters write to *separate* SAVE_DIRs so wandb / checkpoints /
# rollout dirs never collide.
#
# ============================================================
# AUTO-RESUME (FRESH-START + RESUME-ON-INTERRUPT)
# ============================================================
# This script runs FROM SCRATCH on the very first launch and AUTO-RESUMES
# from the latest Megatron checkpoint on every subsequent (re-)launch
# without any manual env-var change.  Mechanism (slime/utils/arguments.py
# :1763-1788, validated 2026-05-16):
#
#   * --save "${SAVE_DIR}"        — save destination, written every
#                                   --save-interval rollouts.
#   * --load "${SAVE_DIR}"        — load source, slime probes for
#                                   ${SAVE_DIR}/latest_checkpointed_iteration.txt
#                                   to decide between two paths:
#       (a) FILE NOT PRESENT  ⇒ args.finetune=True, args.no_load_optim=True,
#                              args.start_rollout_id=0, args.load=ref_load.
#                              Megatron loads the BASE WEIGHTS from
#                              --ref-load (or --hf-checkpoint) and starts
#                              training from rollout 0.  This is the
#                              from-scratch path on the first launch.
#       (b) FILE PRESENT      ⇒ slime keeps args.load=${SAVE_DIR}; Megatron
#                              reads ``latest_checkpointed_iteration.txt``,
#                              loads the matching ``iter_<N>`` directory
#                              (weights + optimizer + RNG), and resumes
#                              from rollout N.  This is the resume path
#                              on every re-launch after the first save.
#
# Therefore EXPERIMENT_NAME (and hence SAVE_DIR) MUST stay stable across
# re-launches — DO NOT bake a timestamp into the default below, or every
# re-launch would create a new empty SAVE_DIR and silently retrain from
# scratch.  Override via env only when you intentionally want a fresh run:
#
#     EXPERIMENT_NAME=my-other-run bash scripts/run-sweagent-qwen3-30B-A3B.sh
#
# To FORCE a fresh start while keeping the same EXPERIMENT_NAME (e.g. you
# want to wipe a corrupted checkpoint), delete the marker file BEFORE
# launching:
#     rm -f "${SAVE_DIR}/latest_checkpointed_iteration.txt"
# (Or move the entire SAVE_DIR aside.)
# ============================================================
PROJECT_NAME="${PROJECT_NAME:-slime-swe-agent-ags-exp}"
# Stable name aligned with VERL's `0514-script-penalty` wrapper variant.
# 2026-05-16: bumped from `0516-scratch` to `0516-script-penalty` so
# script-mix penalty rollouts go to a SEPARATE SAVE_DIR — preserves the
# old scratch run's checkpoints + wandb history while letting auto-resume
# work cleanly on this new variant.
EXPERIMENT_NAME="glm5.1-744B-A40B-sweagent-grpo-fp8-pd-v2-3p1d-colocate2"

# ============================================================
# 2026-06-04: FP8 PD V2 — 3P:1D across ALL 512 rollout GPUs (RL, NOT a serving deploy)
# ============================================================
# This is an RL training run. During each rollout phase the FULL 512-GPU cluster
# (64 nodes × 8) is partitioned into PD-disaggregated SGLang engines at a 3:1
# prefill:decode GPU ratio; when rollout drains, the same GPUs are reused by the
# colocated Megatron actor for training (slime --colocate offload cycle).
#
# Topology (see data_analysis/sglang_server/yaml/glm-5-rl-fp8-pd-v2-3p1d.yaml):
#   Prefill: 384 GPU = 24 engines (16 GPU/engine: TP8×PP2, EP8, deepep normal,
#            dp-attn dp=8, flashmla_sparse, NSA prefill CP).
#   Decode : 128 GPU =  8 engines (16 GPU/engine: TP8×PP2, dp-attn dp=8, EP8,
#            deepep low_latency, flashmla_sparse decode).
#   384 + 128 = 512 = rollout_num_gpus (NO placeholder; every GPU serves rollout).
#   All P + D engines share ONE per-model router (prefill_round_robin_balance does
#   the global P→D handoff via mooncake bootstrap) — i.e. a single 384P+128D PD
#   pool, the slime analog of "8 × (3 prefill + 1 decode = 64-GPU server)", not 8
#   physically isolated servers.
#
#   KV PRECISION = BF16 (NOT fp8_e4m3). This is the bench-validated V2 winner from
#   scripts/docker/PD-test.html: V2 3P:1D TP8×PP2 dp=8 flashmla_sparse → 832 tok/s
#   (13.01 tok/s/GPU, BSZ=64 CTX=32K, system peak). PP=2 keeps DeepEP a2a inside the
#   node (NVLink 314 GB/s) and only crosses nodes for the hidden state at the PP
#   boundary (~MB/token). FP8 KV (flashmla_kv + --kv-cache-dtype fp8_e4m3) is
#   INCOMPATIBLE with PP=2: it needs dp_size=16 (tp_attn=1, h_q=64) ⇒ tp_size=16 ⇒
#   PP=1, and PD-test.html appendix C6 (flashmla_kv on PP=2 → "PD KV dtype 不对称"
#   FAIL) + A1 (TP16/DP16 → 9.7× slower, DEPRECATED) confirm that path loses. FP8
#   here applies to WEIGHTS only (--sglang-quantization fp8), not the KV cache.
#   KV: mooncake (not nixl). Image: ...-pd-v2-mooncake-sgl0512.post1 (scripts/docker/commit-pd-v2-mooncake-image.sh).
export SLIME_SGLANG_GPUS_PER_ENGINE="${SLIME_SGLANG_GPUS_PER_ENGINE:-16}"
export SLIME_SGLANG_EP_SIZE="${SLIME_SGLANG_EP_SIZE:-8}"
# dp_size=8 on a 16-GPU engine ⇒ tp_attn = tp_size(8)/dp_size(8) = 1 (TP8×PP2);
# matches the PD-test.html V2 winner. (BF16 KV path; flashmla_sparse, not flashmla_kv.)
export SLIME_SGLANG_DP_SIZE="${SLIME_SGLANG_DP_SIZE:-8}"
# RL colocate: deepep+dp-attn asserts uccl_ep topk_idx_ptr on empty DP ranks; none is
# intranode EP8 with PP=2 (yaml overrides win). Mooncake KV transfer is unchanged.
export SLIME_SGLANG_MOE_A2A_BACKEND="${SLIME_SGLANG_MOE_A2A_BACKEND:-none}"
export SLIME_SGLANG_ENABLE_DP_ATTENTION="${SLIME_SGLANG_ENABLE_DP_ATTENTION:-1}"
export SLIME_SGLANG_MEM_FRACTION_STATIC="${SLIME_SGLANG_MEM_FRACTION_STATIC:-0.65}"
export SLIME_SGLANG_CHUNKED_PREFILL_SIZE="${SLIME_SGLANG_CHUNKED_PREFILL_SIZE:-16384}"
export SLIME_SGLANG_CONFIG="${SLIME_SGLANG_CONFIG:-${REPO_ROOT}/data_analysis/sglang_server/yaml/glm-5-rl-fp8-pd-v2-3p1d.yaml}"
# PD prefill deepep normal needs JIT DeepGEMM (README §3.3 / skills.md 配方 C).
export SGLANG_ENABLE_JIT_DEEPGEMM="${SGLANG_ENABLE_JIT_DEEPGEMM:-1}"
export SGLANG_JIT_DEEPGEMM_PRECOMPILE="${SGLANG_JIT_DEEPGEMM_PRECOMPILE:-0}"
export SGLANG_JIT_DEEPGEMM_COMPILE_WORKERS="${SGLANG_JIT_DEEPGEMM_COMPILE_WORKERS:-32}"
export SGLANG_DG_CACHE_DIR="${SGLANG_DG_CACHE_DIR:-/opt/dlami/nvme/preload/sglang_dg_cache}"
export SLIME_DISAGG_TRANSFER_BACKEND="${SLIME_DISAGG_TRANSFER_BACKEND:-mooncake}"
# Mooncake EFA path (phase-c): protocol + dmabuf; set again here for train.py driver.
export MOONCAKE_PROTOCOL="${MOONCAKE_PROTOCOL:-efa}"
export FI_HMEM="${FI_HMEM:-cuda}"
export FI_HMEM_CUDA_USE_DMABUF="${FI_HMEM_CUDA_USE_DMABUF:-1}"
export FI_HMEM_CUDA_USE_GDRCOPY="${FI_HMEM_CUDA_USE_GDRCOPY:-0}"
export SLIME_SGLANG_PYTORCH_CUDA_ALLOC_CONF="${SLIME_SGLANG_PYTORCH_CUDA_ALLOC_CONF:-}"
# sgl0512.post1 image already bakes sglang 0.5.12.post1 + mooncake EFA patch; do NOT
# pip-upgrade (SLIME_RL_UPGRADE_SGLANG=1 only matters on pre-0.5.10 images).
export SLIME_RL_UPGRADE_SGLANG="${SLIME_RL_UPGRADE_SGLANG:-0}"
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK="${SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK:-1}"
export FLASHINFER_DISABLE_VERSION_CHECK="${FLASHINFER_DISABLE_VERSION_CHECK:-1}"
# FP8 HF rollout checkpoint on LOCAL NVMe (reclaimable page cache, no host
# OOM). config.json carries quantization_config (fp8/e4m3/dynamic, block
# [128,128]) so slime quantizes the synced BF16 Megatron weights to FP8 each
# weight update. --ref-load stays the BF16 Megatron dist ckpt (set below).
export HF_MODEL_PATH="${HF_MODEL_PATH:-/opt/dlami/nvme/preload/Model/zai-org/GLM-5.1-FP8}"

SAVE_ROOT="${SAVE_ROOT:-/mnt/sn-007/dexterzhou/checkpoints/}"
SAVE_DIR="${SAVE_ROOT}/${PROJECT_NAME}/${EXPERIMENT_NAME}"
# Export so child processes (notably ray/run_ray_slime_rl.sh on every worker)
# can resolve sidecar log root via $SAVE_DIR directly, instead of re-parsing
# this script. Without this, run_ray_slime_rl.sh falls back to the legacy
# ROOT_DIR/PROJECT scheme and writes worker logs under
# /mnt/sn-007/dexterzhou/checkpoints/RL/<EXPERIMENT_NAME>/log/workers/...
export SAVE_DIR
mkdir -p "${SAVE_DIR}/trajectories"

# Detect resume vs fresh-start (purely informational — the actual decision
# is made by slime in `parse_args` based on the same marker file).
if [[ -f "${SAVE_DIR}/latest_checkpointed_iteration.txt" ]]; then
    _resume_iter="$(cat "${SAVE_DIR}/latest_checkpointed_iteration.txt" 2>/dev/null || echo '?')"
    echo "[slime-sweagent] AUTO-RESUME mode: continuing from iter=${_resume_iter} in ${SAVE_DIR}"
else
    echo "[slime-sweagent] FRESH-START mode: SAVE_DIR has no latest_checkpointed_iteration.txt — will load BASE weights from --ref-load and train from rollout 0"
fi

# ---- Eval cadence (train.py ``--eval-interval``) ----
# slime fires eval when ``(rollout_id + 1) % EVAL_INTERVAL == 0`` after each
# full iteration: generate → train → ``actor_model.update_weights()`` (one
# weight sync to colocated SGLang per iteration).  This matches "every N
# parameter syncs" rather than micro-steps inside ``num_steps_per_rollout``.
EVAL_INTERVAL="${EVAL_INTERVAL:-20}"

# ---- Eval before first training rollout (train.py ``rollout_id == 0``) ----
# slime runs a baseline eval *before* rollout 0 trains unless
# ``--skip-eval-before-train`` is set (CLI flag is added below when this
# value is "1").
#
# 2026-05-16 — alignment confirmed, default re-flipped to "1" (skip).
# ----------------------------------------------------------------------
# History:
#   * Original:           default 0 (skip).
#   * 2026-05-16 morning: flipped to 1 (RUN baseline eval) so we could
#                         measure step-0 acc_testexec after the 5
#                         alignment patches (has_submit, generate_reminder,
#                         VERL_MAX_STEPS, single repeat_penalty,
#                         MAX_TOOL_RESPONSE_CHARS).
#   * 2026-05-16 11:21:   measurement complete.  Slime step-0
#                         acc_testexec=0.4689 (vs verl reference 0.466,
#                         vs old slime 0.208) — gap closed.  Trajectories
#                         499/500 (vs old 442) and has_submit_ratio
#                         90.58% (vs old anomalous 100%) both within
#                         noise of verl.  See logs/train_20260516_094119_12747.log
#                         line 5785 for the full eval/swe_agent_test/* dump.
#   * 2026-05-16 12:47:   training rollout 0 OOM-ed in actor_train.
#                         Re-launching needs to skip the (already-validated)
#                         baseline eval to save 100+ min per restart while
#                         we iterate on the OOM fix.  Defaulting back to
#                         skip (verl-byte-aligned val_before_train=False).
#
# To re-enable baseline eval (e.g. after another patch wave that needs
# fresh validation): export ``SKIP_EVAL_BEFORE_TRAIN=0``.
SKIP_EVAL_BEFORE_TRAIN="${SKIP_EVAL_BEFORE_TRAIN:-1}"

# ---- Launcher + Ray job client logs (stdout/stderr from here on) ----
LOG_DIR="${SAVE_DIR}/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S)_$$.log"
ln -sf "$(basename "${LOG_FILE}")" "${LOG_DIR}/latest_train.log"
BUFFER_LOG="${LOG_DIR}/buffer.log"
export RAY_TMPDIR="${LOG_DIR}/ray"
mkdir -p "${RAY_TMPDIR}"
exec > >(tee -a "${LOG_FILE}") 2>&1
echo "[slime-sweagent] train_log=${LOG_FILE} buffer_log=${BUFFER_LOG} ray_tmpdir=${RAY_TMPDIR} rollout_jsonl=${SAVE_DIR}/trajectories/ eval_interval=${EVAL_INTERVAL} skip_eval_before_train=${SKIP_EVAL_BEFORE_TRAIN}"

# ============================================================
# CUDA caching-allocator: long-context defragmentation
# ============================================================
# DO NOT set ``expandable_segments:True`` here — it is *incompatible*
# with ``torch_memory_saver``, which slime uses as the backbone of its
# ``--colocate`` offload path:
#
#   RuntimeError: TorchMemorySaver is disabled for the current process
#   because expandable_segments is not supported yet.
#
# This blew up immediately on actor init in the 2026-05-10 12:35 run
# (``slime/backends/megatron_utils/actor.py:101 →
# torch_memory_saver._ensure_initialized → _sanity_checks``).
# slime's offload + sglang ``release_memory_occupation`` both go through
# torch_memory_saver, so we must keep the allocator in its default
# (non-expandable) cuMalloc-based mode.
#
# Safe alternatives that DO work with torch_memory_saver:
#   * ``max_split_size_mb`` — caps the size of any single block the
#     allocator will split off the cache; small caps reduce internal
#     fragmentation when long-context activations free up.  We use
#     512 MiB which keeps small-tensor allocations grouped.
#   * ``garbage_collection_threshold`` — proactive GC of unused cached
#     blocks.  0.9 means: trigger collection when ≥90 % of the cache
#     is in use.
#
# These two together approximate ~70 % of the fragmentation relief
# expandable_segments would have given, without breaking offload.
# ============================================================
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:512,garbage_collection_threshold:0.9}"
echo "[slime-sweagent] PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF}"

# ============================================================
# SWE-Agent AGS runtime config.  The generator package is fully
# self-contained inside slime_plugins/rollout_buffer/generator/swe_agent/.
# The agent-loop YAML lives under that same directory (yamls/*.yaml) so
# no external repository checkout is required.
# ============================================================
SWE_AGENT_PKG_DIR="${REPO_ROOT}/slime_plugins/rollout_buffer/generator/swe_agent"
# ------------------------------------------------------------
# Loop config selection.
#
# Trajectory budget — aligned with verl 128k recipe
# (recipe/swe_agent_ags/example/run_swebench.coder.testexec.128k.32gpu.tione.sh
#  + recipe/swe_agent_ags/config/swe_agent_ags_config_swebench.confidential.fc.128k.yaml):
#
#     max_prompt_length   = 4160         (initial prompt only)
#     max_response_length = 126912       (= 131072 − 4160, cumulative multi-turn output)
#     max_steps / max_turns = 200        (tool-step cap; token-native uses max_steps)
#     swe_agent_timeout   = 7200 (2h)  (per-episode subprocess wall-clock)
#     runtime_timeout     = 7200 (2h)  (AGS sandbox runtime budget, yaml-aligned)
#     ags timeout         = 3h           (AGS sandbox lifetime)
#     test_timeout        = 900          (reward sandbox per-attempt)
#     max_retries         = 1            (reward sandbox extra attempts)
#     wall_timeout        = 7200         (reward whole-sample wall-clock; env default)
#
# yaml choice — **128k variant** to match verl exactly.
#   yaml file              max_steps  swe_agent_timeout  runtime_timeout  sandbox lifetime
#   swebench.fc.yaml          100         3600 (1h)         1800 (30m)         2h
#   swebench.fc.128k.yaml     200         7200 (2h)         7200 (2h)         3h
#
# max_steps=200 is passed into the SWE-Agent subprocess as VERL_MAX_STEPS
# (see agent_loop.py → extra_env["VERL_MAX_STEPS"] from run_cfg.max_steps).
# Do NOT confuse that ceiling with SLIME_SWE_AGENT_ACTIVE_TIMEOUT_S below:
# the 2026-06-01 colocate run averaged ~43 turns because ACTIVE defaulted to
# 3600 s (900 warmup + 3600 active < 7200 yaml cap), not because max_steps
# was stuck at 100.
#
# The 64K yaml's 1h subprocess timeout was triggering early kill on long
# repos (e.g. tensorflow/django) where a single late-turn forward call hit
# 10-30 min latency under high concurrency.  Concretely, run on
# 2026-05-09 04:57 with concurrency=512 saw 497/533 = 93% of episodes
# terminated by the 3600s ``swe_agent_timeout`` before submitting a patch.
# The 128k yaml lifts that to 7200s, matching verl, and gives long-tail
# episodes the budget they need.
#
# All other fields in the slime 128k yaml are byte-identical to verl's
# 128k yaml (deployment, AGS credentials, templates, tool bundles).
#
# NOTE: yaml choice has NO effect on SGLang's context window — that is
# controlled exclusively by ``--sglang-context-length`` in SGLANG_ARGS
# below (currently 131072, matching verl's ``max_model_len=131072``).
#
# Override:
#   SLIME_SWE_AGENT_LOOP_CONFIG=...swebench.fc.yaml ./script   # 64k variant
# ------------------------------------------------------------
export SLIME_SWE_AGENT_LOOP_CONFIG="${SLIME_SWE_AGENT_LOOP_CONFIG:-${SWE_AGENT_PKG_DIR}/config/yamls/swebench.fc.128k.yaml}"

# ------------------------------------------------------------
# Optional ``apply_chat_template`` kwargs forwarded to every
# ``tokenizer.apply_chat_template`` call inside the SWE-Agent
# subprocess (init prompt, well-formedness probe, system-prompt
# length probe, and every incremental tool-message encoding).
#
# Mirrors verl recipe ``VERL_APPLY_CHAT_TEMPLATE_KWARGS`` (commits
# 00864f96 + 65af0a05).  Slime accepts BOTH names — leave empty to
# use tokenizer defaults.
#
# Qwen3-Coder-30B-A3B-Instruct: NO kwargs are needed; the structural
# fix in ``rl_native_patch._probe_needs_user_role`` (well-formedness
# probe) is enough — it auto-enables the dummy-user diff path so
# every ``<tool_response>`` gets its enclosing
# ``<|im_start|>user\n ... <|im_end|>`` envelope, matching what the
# tokenizer's chat template would produce when called with a
# multi-message buffer.  The previous direct-encoding path produced
# malformed sequences (``<|im_end|>\n<tool_response>...
# </tool_response>\n<|im_end|>``) because Qwen3-Coder's template
# gates the user-opener on ``loop.previtem`` which is ``None`` in
# single-message ``apply_chat_template`` calls — the same bug
# acknowledged by the verl maintainer in
# ``recipe/swe_agent_ags/patches/rl_native_patch.py`` (still open).
#
# Qwen3.5/3.6-Thinking variants: set
# ``{"enable_thinking": false}`` to suppress the trailing
# ``<think>\n`` injected after ``<|im_start|>assistant\n``, so
# rollout token streams stay aligned with vLLM serving (vLLM:
# ``--default-chat-template-kwargs``).
# ------------------------------------------------------------
export SLIME_APPLY_CHAT_TEMPLATE_KWARGS_JSON="${SLIME_APPLY_CHAT_TEMPLATE_KWARGS_JSON:-}"
if [ -n "${SLIME_APPLY_CHAT_TEMPLATE_KWARGS_JSON}" ]; then
    echo "[slime-sweagent] SLIME_APPLY_CHAT_TEMPLATE_KWARGS_JSON=${SLIME_APPLY_CHAT_TEMPLATE_KWARGS_JSON}"
fi

# Reward mode: "patch_only" (fast, gold-patch similarity) or "test_execution"
# (launch a fresh AGS sandbox per sample and run F2P/P2P tests).
export SLIME_SWE_AGENT_REWARD_MODE="${SLIME_SWE_AGENT_REWARD_MODE:-test_execution}"
# 2026-05-29: concurrency default is finalised AFTER ROLLOUT_BATCH_SIZE /
# N_SAMPLES_PER_PROMPT are known — to rollout_bsz × group_size — in the
# finalisation block just below the N_SAMPLES_PER_PROMPT definition.  An
# explicit ``SLIME_SWE_AGENT_CONCURRENCY=<n>`` env value still wins.
export SLIME_SWE_AGENT_CONCURRENCY="${SLIME_SWE_AGENT_CONCURRENCY:-}"

# ------------------------------------------------------------
# Reward-stage timeouts (test_timeout / max_retries / wall_timeout)
# ------------------------------------------------------------
# VERL parity: run_swebench.coder.testexec.64k.64gpu.tione0511.sh:306 sets
#   reward_wall_timeout=${REWARD_WALL_TIMEOUT:-1800}
# i.e. hard wall-clock budget for the WHOLE reward of a single sample
# (test_timeout 900 × (1 + max_retries 1) = 1800s, exactly fits 1 retry).
# Slime previously used 7200 (4× more lenient) which silently hides reward
# stalls and inflates step time on degenerate samples.  Aligning to 1800
# matched verl exactly.
#
# ── 2026-05-26 update: tightened test=600 / wall=1200 (long-tail trim) ──
# Lifted from the 2026-05-21 incident review (train_20260521_094829_12749
# eval; documented in ``run-sweagent-qwen3-30B-A3B-testbonus_entropy.sh``
# at the matching block).  The VERL-parity 900s + 900s retry path means a
# single reward call can legitimately consume up to 1800 s of worker
# wall-clock — e.g. ``sphinx-doc__sphinx-8269`` once pinned 1 of 256 worker
# slots for 30 min by hitting BOTH 900 s timeouts in sequence.  Tightening
# to 600 + 600 retry = 1200 s ceiling saves up to 600 s per long-tail
# episode while keeping verl-parity semantics for the typical case.
# Trade-off: ~3 % of swebench-verified bench whose gold pytest suite
# legitimately needs >600 s will be (mis)classified as transient failure
# (score=0) instead of getting graded.  Acceptable at our run scale; revert
# to strict verl parity with
#   SLIME_SWE_AGENT_REWARD_TEST_TIMEOUT=900 \
#   SLIME_SWE_AGENT_REWARD_WALL_TIMEOUT=1800 \
#     bash scripts/run-sweagent-qwen3-30B-A3B_grpo.sh
# if you ever need a publishable eval number with strict parity.
#
# Override knobs:
#   SLIME_SWE_AGENT_REWARD_TEST_TIMEOUT=300  # very aggressive (debug)
#   SLIME_SWE_AGENT_REWARD_TEST_TIMEOUT=900  # restore VERL legacy
#   SLIME_SWE_AGENT_REWARD_MAX_RETRIES=0     # no retry, fail-fast
#   SLIME_SWE_AGENT_REWARD_MAX_RETRIES=2     # 3 attempts total (more tolerant)
#   SLIME_SWE_AGENT_REWARD_WALL_TIMEOUT=600  # tighter combined cap
#
# Verify in the next run (paths same as testbonus_entropy.sh):
#   grep 'Running eval script' "$BUF" | head -3
#   # expect:  Running eval script (timeout=600.0s)...
#   grep 'Async test-execution result' "$BUF" | awk -F'after ' '{print $2}' | sort | uniq -c
#   # expect:  most "1 attempt(s)"; a small handful "2 attempt(s)"
#   grep 'All 2 attempts failed' "$BUF" | wc -l
#   # acceptable:  ≤10 out of 500 instances (~2 %)
export SLIME_SWE_AGENT_REWARD_TEST_TIMEOUT="${SLIME_SWE_AGENT_REWARD_TEST_TIMEOUT:-600}"
export SLIME_SWE_AGENT_REWARD_MAX_RETRIES="${SLIME_SWE_AGENT_REWARD_MAX_RETRIES:-1}"
export SLIME_SWE_AGENT_REWARD_WALL_TIMEOUT="${SLIME_SWE_AGENT_REWARD_WALL_TIMEOUT:-1200}"

# ------------------------------------------------------------
# Two-phase per-episode wall-clock (2026-05-26 import from testbonus_entropy)
# ------------------------------------------------------------
# Adds an EARLY-KILL deadline on top of the legacy 7200 s
# ``swe_agent_timeout`` baked into ``swebench.fc.128k.yaml`` (see L36 of
# that yaml).  Without these knobs, a sandbox that fails to bring up
# (e.g. AGS region warm-up stall, git clone hang, slime-router down)
# still consumed the full 2 h budget before the subprocess_runner reaped
# it, holding a SLIME_SWE_AGENT_CONCURRENCY slot — and therefore an
# SGLang engine slot — idle for that entire window.  The two-phase
# deadline frees those slots within 30 min (warm-up phase) or 1 h
# (active phase) instead.
#
#   * SLIME_SWE_AGENT_WARMUP_TIMEOUT_S — max time from ``sweagent run``
#     subprocess start until the FIRST LLM response arrives back from
#     slime-router → SGLang.  Covers AGS sandbox bring-up, git clone,
#     env install, tool-bundle setup, and the first roundtrip.  900 s
#     (15 min) is the 2026-05-29 P1 default — typical cold-start is
#     60–600 s on a healthy AGS region, and the previous 1800 s default
#     was bleeding 15+ min into the slot for sandboxes that would have
#     never made it (we observed 56% of episodes in
#     train_20260528_143455_14811.log dying with mean elapsed ≈ 88 min
#     and turns p50 = 0).  Raise if your AGS region is slower.
#
#   * SLIME_SWE_AGENT_ACTIVE_TIMEOUT_S — max time from FIRST response
#     until the subprocess ends.  This is what the user *actually* means
#     by "per-episode budget" — it only starts counting when the agent
#     has proven the LLM pipe works end-to-end.  Default 6300 s so that
#     warmup (900 s) + active (6300 s) = 7200 s, matching the yaml
#     ``swe_agent_timeout`` hard cap and using the full 2 h rollout budget.
#     (The old 3600 s active default capped most episodes at ~40–50 turns
#     via ``active_timeout_graceful_shutdown``, well below max_steps=200.)
#
# The legacy ``swe_agent_timeout`` (7200 s in
# ``swebench.fc.128k.yaml:36``) is still honoured as a HARD UPPER BOUND
# inside ``subprocess_runner.py``: the effective deadline is clamped to
# ``min(swe_agent_timeout, warmup + active)``.  With the 2026-06-01
# defaults (900 + 6300 = 7200) this clamp is tight but aligned: the
# two-phase budget uses the full yaml episode window.
#
# Marker that fires the warmup→active transition:
#   ``[RL native patch] _single_shot_forward: forward() returned normally``
#   (or the proxy-mode mirror ``[RL patch] ...``).  See
#   ``slime_plugins/rollout_buffer/generator/swe_agent/runtime/subprocess_runner.py``
#   ``_FIRST_RESPONSE_MARKERS``.
#
# If the marker NEVER fires (subprocess died before any LLM roundtrip),
# the deadline stays at ``start + warmup_timeout_s`` and the runner
# kills the subprocess at 900 s — a clean failure mode that frees the
# slot for retry quickly instead of waiting the full 7200 s.
#
# Override knobs:
#   SLIME_SWE_AGENT_WARMUP_TIMEOUT_S=900   # tighter; only safe on
#                                          # a warm AGS region
#   SLIME_SWE_AGENT_WARMUP_TIMEOUT_S=3600  # tolerant; slow AGS regions
#   SLIME_SWE_AGENT_ACTIVE_TIMEOUT_S=3600  # old P1 default (~40–50 turns)
#   SLIME_SWE_AGENT_ACTIVE_TIMEOUT_S=6300  # default: 900+6300=7200 yaml cap
#   SLIME_SWE_AGENT_ACTIVE_TIMEOUT_S=5400  # partial restore if warmup raised
# Disable parent-side active graceful shutdown only (subprocess still timed):
#   SLIME_SWE_AGENT_ACTIVE_TIMEOUT_S=0
# To use a single 7200 s phase with no split, set warmup high and active=0 is
# NOT supported by subprocess_runner (env "0" falls back to 3600); instead use
#   SLIME_SWE_AGENT_WARMUP_TIMEOUT_S=1200 SLIME_SWE_AGENT_ACTIVE_TIMEOUT_S=6000
#
# Verify in the next run:
#   grep '_FIRST_RESPONSE_MARKERS' "$BUF" | head
#   grep 'warmup_timeout_s exceeded\|active_timeout_s exceeded' "$BUF"
#   # any non-zero count here = a sandbox was reaped EARLY by the
#   # two-phase deadline; that's the slot you would otherwise have
#   # waited 2 h on.
export SLIME_SWE_AGENT_WARMUP_TIMEOUT_S="${SLIME_SWE_AGENT_WARMUP_TIMEOUT_S:-900}"
# 6300 s active + 900 s warmup = 7200 s total, aligned with swebench.fc.128k.yaml
# swe_agent_timeout.  Lets max_steps=200 bind before the wall-clock cap when
# turn rate allows; the previous 3600 s active default stopped ~98% of episodes
# at ~43 turns via active_timeout_graceful_shutdown (not token / max_steps).
export SLIME_SWE_AGENT_ACTIVE_TIMEOUT_S="${SLIME_SWE_AGENT_ACTIVE_TIMEOUT_S:-6300}"
# ------------------------------------------------------------
# 2026-05-29 P1 fix (glm5_sweagent_rollout_slowdown_2026-05-28.md §5):
# Tighten parent↔subprocess socket message timeouts so a dead subprocess
# can no longer waste a concurrency slot for the full default
# (``SLIME_TOKEN_NATIVE_PER_MESSAGE_TIMEOUT_S=1800s``) period.  Combined
# with the ``_recv_msg_or_agent_done`` race in agent_loop.py (P0 fix),
# this caps the worst-case dead-slot dwell to ~5 s.
#
#   * SLIME_TOKEN_NATIVE_PER_MESSAGE_TIMEOUT_S — soft per-recv ceiling
#     (still raises ``token_native_socket_recv_timeout`` and triggers
#     the trajectory drain).  Raised 300 -> 600 s (2026-06-01): on
#     GLM5.1 long-trajectory SWE tasks a single ``swe-agent`` step
#     (slow sandbox tool call / test execution) can legitimately exceed
#     300 s; the old 300 s ceiling cut those turns off mid-flight and
#     recorded them as ``num_turns=0`` ``token_native_socket_recv_timeout``
#     infra failures.  600 s comfortably covers genuine long tool calls
#     while still bounding a truly dead subprocess (the
#     ``_recv_msg_or_agent_done`` race in agent_loop.py detects an exited
#     subprocess in ~5 s regardless of this ceiling).
#   * SLIME_TOKEN_NATIVE_SEND_TIMEOUT_S — hard per-send ceiling (NEW,
#     introduced alongside the agent_loop bounded-send helper).
#     A healthy 400 KB UNIX-domain ``sendall`` finishes in < 50 ms;
#     10 s is ~200x p99 so a deviation == subprocess gone.
# ------------------------------------------------------------
export SLIME_TOKEN_NATIVE_PER_MESSAGE_TIMEOUT_S="${SLIME_TOKEN_NATIVE_PER_MESSAGE_TIMEOUT_S:-1200}"
export SLIME_TOKEN_NATIVE_SEND_TIMEOUT_S="${SLIME_TOKEN_NATIVE_SEND_TIMEOUT_S:-10}"

# ============================================================
# Per-EPISODE HARD wall-clock guard (2026-06-01 long-tail-stall fix)
# ============================================================
# The WARMUP/ACTIVE knobs above bound only the agent (subprocess) phase, and
# REWARD_WALL_TIMEOUT bounds only the reward phase.  The FINALISATION tail of
# ``run_single_episode`` (drain the agent task → release the rollout AGS
# sandbox via the blocking StopSandboxInstance call → provision the reward
# sandbox) was UNBOUNDED, and under high SLIME_SWE_AGENT_CONCURRENCY it has
# wedged on a never-resolving ``await`` — the worker slot is then occupied
# FOREVER and no record is ever posted.  A handful of such wedges silently
# bleed the concurrency pool until the whole rollout stalls ("collected
# 63/64 complete groups, hangs forever").
#
# ``generator._process_one`` now wraps the WHOLE episode in
# ``asyncio.wait_for(..., SLIME_SWE_AGENT_EPISODE_HARD_TIMEOUT_S)``.  On
# timeout it ABANDONS the wedged task (best-effort cancel, NOT awaited) and
# posts a num_turns=0 ``non_model_failure_reason=episode_hard_timeout:Ns``
# record, so ``count_valid_samples`` marks the group short and the buffer
# BACKFILLS, while the worker slot is freed immediately.
#
# Default (when unset) is derived in code as
#   warmup + active + drain_backstop(2700) + reward_wall + margin(900).
# 12000 s (~3.3 h) is a generous backstop comfortably ABOVE the worst-case
# LEGITIMATE GLM5.1 episode so it only ever fires on a genuine wedge.  Set
# <=0 to disable the guard (NOT recommended — restores the stall risk).
#   grep 'episode HARD TIMEOUT' "$BUF"            # any hit = a wedge was reaped
#   grep 'episode_hard_timeout:' "$BUF" | wc -l   # → backfilled groups
export SLIME_SWE_AGENT_EPISODE_HARD_TIMEOUT_S="${SLIME_SWE_AGENT_EPISODE_HARD_TIMEOUT_S:-12000}"

# Defense-in-depth for the most common concrete wedge source: the blocking
# AGS StopSandboxInstance call in ``AGSSandboxManager.stop()`` is now wrapped
# in ``asyncio.wait_for`` so a throttled / stuck AGS API cannot hang sandbox
# release.  On timeout the orphaned stop thread is abandoned (AGS reaps the
# instance via its own lifetime timeout).  Set <=0 to disable the cap.
export SLIME_AGS_STOP_TIMEOUT_S="${SLIME_AGS_STOP_TIMEOUT_S:-120}"

# ------------------------------------------------------------
# Remaining timeout / recovery knobs — pinned EXPLICITLY (2026-06-02)
# ------------------------------------------------------------
# All have safe in-code defaults; pinned verbatim so the full episode /
# recovery budget is auditable from this one script.  The numbers EQUAL the
# current code defaults, so behaviour is unchanged.
#
# -- Episode finalisation / shutdown family (agent_loop.py) --------------
#   GRACEFUL_SHUTDOWN_MARGIN_S : soft pre-deadline (active - margin); code
#       derives clamp(active*0.1,120,600) → 600 for active=6300. Clamp ≥30.
export SLIME_SWE_AGENT_GRACEFUL_SHUTDOWN_MARGIN_S="${SLIME_SWE_AGENT_GRACEFUL_SHUTDOWN_MARGIN_S:-600}"
#   BUDGET_DRAIN_TIMEOUT_S : per-attempt drain deadline on the budget /
#       turn-limit terminal path (Plan-B git-diff auto-submit). Clamp ≥1.
export SLIME_SWE_AGENT_BUDGET_DRAIN_TIMEOUT_S="${SLIME_SWE_AGENT_BUDGET_DRAIN_TIMEOUT_S:-30}"
#   BUDGET_SHUTDOWN_DEADLINE_S : pure backstop for a wedged subprocess on the
#       budget path (the loop also races agent_task, returns in <16s normally).
export SLIME_SWE_AGENT_BUDGET_SHUTDOWN_DEADLINE_S="${SLIME_SWE_AGENT_BUDGET_SHUTDOWN_DEADLINE_S:-2700}"
#   DRAIN_CEILING_S + EPISODE_HARD_TIMEOUT_MARGIN_S : only feed the DERIVED
#       default of EPISODE_HARD_TIMEOUT_S (pinned to 12000 above, so inert
#       unless that is unset). Kept for visibility.
export SLIME_SWE_AGENT_DRAIN_CEILING_S="${SLIME_SWE_AGENT_DRAIN_CEILING_S:-2700}"
export SLIME_SWE_AGENT_EPISODE_HARD_TIMEOUT_MARGIN_S="${SLIME_SWE_AGENT_EPISODE_HARD_TIMEOUT_MARGIN_S:-900}"
#
# -- Sync (colocate) rollout step-time controls (rollout_buffer_example.py) --
#   STEP_DEADLINE_S : hard wall-clock ceiling for ONE whole rollout step. When
#       exceeded, the orchestrator stops waiting, aborts ALL in-flight episodes
#       (backfill + original), drains briefly so each force-terminated episode
#       posts its fallback-reward record, salvages whatever complete (==n_samples)
#       groups exist, and returns a short batch. 0 disables (stall watchdog only).
#   POST_ABORT_DRAIN_S : grace window after the deadline abort for in-flight
#       episodes to post their fallback records before the final collect.
#   BACKFILL_MULTIPLIER : per-round backfill = ceil(deficit * multiplier). With
#       SWE_AGENT_MAX_BACKFILL_ATTEMPTS=1 this is the main lever for closing a
#       short group in its single backfill round; bump higher if the per-episode
#       valid rate is low.
export SLIME_SWE_AGENT_SYNC_STEP_DEADLINE_S="${SLIME_SWE_AGENT_SYNC_STEP_DEADLINE_S:-7200}"
export SLIME_SWE_AGENT_SYNC_POST_ABORT_DRAIN_S="${SLIME_SWE_AGENT_SYNC_POST_ABORT_DRAIN_S:-120}"
export SLIME_SWE_AGENT_SYNC_BACKFILL_MULTIPLIER="${SLIME_SWE_AGENT_SYNC_BACKFILL_MULTIPLIER:-3.0}"
#
# -- SGLang generate HTTP retry (agent_loop.py token-native forward) -----
export SLIME_SGLANG_GENERATE_HTTP_RETRIES="${SLIME_SGLANG_GENERATE_HTTP_RETRIES:-3}"
export SLIME_SGLANG_GENERATE_RETRY_BACKOFF_S="${SLIME_SGLANG_GENERATE_RETRY_BACKOFF_S:-1.0}"
#
# -- AGS sandbox create-rate gate + startup retry (runtime/ags_sandbox.py)-
#   CREATE_QPS : client-side QPS gate (0 disables; clamp ≤128). START_MAX_
#   ATTEMPTS : 1 initial + 2 retries. START_RETRY_BASE_DELAY : backoff base.
export SLIME_AGS_SANDBOX_CREATE_QPS="${SLIME_AGS_SANDBOX_CREATE_QPS:-64}"
export SLIME_AGS_SANDBOX_START_MAX_ATTEMPTS="${SLIME_AGS_SANDBOX_START_MAX_ATTEMPTS:-3}"
export SLIME_AGS_SANDBOX_START_RETRY_BASE_DELAY="${SLIME_AGS_SANDBOX_START_RETRY_BASE_DELAY:-3.0}"
#
# -- Rollout buffer poll / backfill behaviour (rollout_buffer_example.py) -
#   *_POLL_INTERVAL_S : inner get / outer fetch loop sleeps (min 0.1).
#   DEPRIORITISE_INFRA_FAILURES=1 : infra failures de-ranked so genuine
#       completions are collected first (keep ON for backfill).
#   DISABLE_ABORT=0 : keep the SGLang /abort_request on group completion ON.
export SLIME_BUFFER_GET_POLL_INTERVAL_S="${SLIME_BUFFER_GET_POLL_INTERVAL_S:-1.0}"
export SLIME_BUFFER_FETCH_POLL_INTERVAL_S="${SLIME_BUFFER_FETCH_POLL_INTERVAL_S:-1.0}"
export SLIME_BUFFER_DEPRIORITISE_INFRA_FAILURES="${SLIME_BUFFER_DEPRIORITISE_INFRA_FAILURES:-1}"
export SLIME_ROLLOUT_BUFFER_DISABLE_ABORT="${SLIME_ROLLOUT_BUFFER_DISABLE_ABORT:-0}"

export SLIME_SWE_AGENT_PROJECT_NAME="${PROJECT_NAME}"
export SLIME_SWE_AGENT_EXPERIMENT="${EXPERIMENT_NAME}"

# ------------------------------------------------------------
# Eval / sync stall watchdogs + hard deadlines (rollout_buffer_example).
#
# All three 7200 s defaults align with AGS sandbox max lifetime and
# swebench.fc.128k.yaml ``swe_agent_timeout: 7200`` (900 s warmup +
# 6300 s active).  Stall timeouts are *no-progress* watchdogs (timer
# resets when a new unique instance / valid group arrives); hard
# deadlines are fixed wall-clock caps on the whole poll / train step.
#
#   SLIME_EVAL_STALL_TIMEOUT_S — abort eval poll when no NEW unique
#       instance_id for this long (code default was 1800 s = 30 min,
#       too short for GLM-5.1 744B where first real completion ≈ 32 min).
#   SLIME_SWE_AGENT_SYNC_STALL_TIMEOUT_S — train sync no-progress
#       watchdog (defaults to eval stall if unset; pinned here explicitly).
#   SLIME_EVAL_DEADLINE_S — hard eval poll ceiling (0 = schedule up to
#       8 h; 7200 = match sandbox cap so eval cannot outlive a sandbox).
#   SLIME_TOKEN_NATIVE_PER_MESSAGE_TIMEOUT_S — set above (~L535); per
#       subprocess socket recv ceiling (not sandbox lifetime).
# ------------------------------------------------------------
export SLIME_EVAL_STALL_TIMEOUT_S="${SLIME_EVAL_STALL_TIMEOUT_S:-7200}"
export SLIME_SWE_AGENT_SYNC_STALL_TIMEOUT_S="${SLIME_SWE_AGENT_SYNC_STALL_TIMEOUT_S:-7200}"
export SLIME_EVAL_DEADLINE_S="${SLIME_EVAL_DEADLINE_S:-7200}"

# ------------------------------------------------------------
# Eval retry deadline override (rollout_buffer_example._eval_rollout).
# Default schedule: ``min(1800, max(600, retry_target * 60))`` — i.e.
# 60 s per failed instance, floor 10 min, ceiling 30 min.  Use this
# env override to bypass the schedule entirely (debugging or unusually
# slow AGS regions):
#   * SLIME_EVAL_RETRY_DEADLINE_S=60     # cap @ 1 min — fast iteration
#   * SLIME_EVAL_RETRY_DEADLINE_S=300    # cap @ 5 min — quick smoke
#   * SLIME_EVAL_RETRY_DEADLINE_S=3600   # cap @ 1 h  — tolerant
# Leave unset (or "0") to use the default schedule.
# Surfaced in W&B as ``eval/<set>/retry/{recovered,permanent_fail,
# never_returned,recovery_ratio,permanent_ratio}`` plus
# ``eval/<set>/infra/final_non_model_failure_{count,ratio}``.
export SLIME_EVAL_RETRY_DEADLINE_S="${SLIME_EVAL_RETRY_DEADLINE_S:-0}"

# ------------------------------------------------------------
# Reward-shaping & truncation knobs — _grpo.sh "pure acc_testexec" mode.
# ------------------------------------------------------------
# This variant of the script intentionally turns OFF every reward-shaping
# channel except the test-execution outcome reward.  The training signal
# reduces to
#
#     score = acc_testexec     (1.0 if F2P+P2P both pass, else 0.0)
#
# which is what GRPO + TIS uses as the per-trajectory return.  All the
# usual "encourage tool use", "encourage submit", "penalize repeat
# calls", "penalize degenerate text", "penalize script-mix", "LID
# mask-zero" extras are switched off below.  Override any single knob
# back to the legacy default via env if you want a particular channel
# back on (each line documents the value to restore).
# ------------------------------------------------------------
# Auto-submit discount: 1.0 disables the multiplicative discount applied
# to outcome_reward when the model never explicitly called the submit
# tool.  Restore with VERL_AUTO_SUBMIT_DISCOUNT=0.5 (legacy default).
export VERL_AUTO_SUBMIT_DISCOUNT="${VERL_AUTO_SUBMIT_DISCOUNT:-1.0}"
# Conditional submit_bonus: kept ON for legacy parity, but since the
# submit_bonus VALUE itself is zeroed below (VERL_SUBMIT_BONUS_VALUE=0)
# this is now a no-op.  Leave as 1 to avoid resurrecting empty-submit
# bonus if someone later re-enables the bonus value.
export VERL_SUBMIT_BONUS_REQUIRES_OUTCOME="${VERL_SUBMIT_BONUS_REQUIRES_OUTCOME:-1}"
export VERL_RESTORE_OVERLENGTH_ZERO_MASK="${VERL_RESTORE_OVERLENGTH_ZERO_MASK:-0}"
# Score component weights / values — set to 0.0 here so ``score`` reduces
# to ``1.0 * outcome_reward`` (i.e. acc_testexec when reward_mode=
# test_execution).  Both knobs are READ by
# ``slime_plugins/.../swe_agent/reward/reward.py``
# (_resolve_tool_call_reward_weight / _resolve_submit_bonus_value).
# Restore the legacy mixed-reward formula via:
#   VERL_TOOL_CALL_REWARD_WEIGHT=0.1 VERL_SUBMIT_BONUS_VALUE=0.1
export VERL_TOOL_CALL_REWARD_WEIGHT="${VERL_TOOL_CALL_REWARD_WEIGHT:-0.0}"
export VERL_SUBMIT_BONUS_VALUE="${VERL_SUBMIT_BONUS_VALUE:-0.0}"
# Binarize outcome reward — strict {0.0, 1.0} score (vanilla-GRPO + pure
# acc_testexec).  Together with the two weights above this guarantees
#   score ∈ {0.0, 1.0}        (1.0 iff F2P + P2P all pass, else 0.0)
# Read by ``reward.reward._binarize_outcome_reward`` in BOTH sync and
# async reward paths; also remaps the legacy "no generated_patch"
# penalty branch from -1.0 → 0.0 so the soft -1.0 channel is gone.
# Restore the legacy {-1, 0, 1} score by setting this to 0.
#
# NOTE on interaction with VERL_REWARD_TESTEXEC_SHAPED (below): when the
# shaped knob is ON, the "binarize" step is RELAXED from "round to
# {0,1}" to "clamp to [0,1]" so the shaped value can flow through to
# the final ``score``.  Keep BINARIZE_OUTCOME_REWARD=1 in shaped mode
# to retain the no-patch / timed-out branch fallback to 0.0 (avoids
# the legacy -1.0 soft-penalty channel).
export VERL_BINARIZE_OUTCOME_REWARD="${VERL_BINARIZE_OUTCOME_REWARD:-1}"
# ── Shaped test-execution reward (imported from grpo_3 variant) ──
# Defaults aligned with run-sweagent-qwen3-30B-A3B_grpo_3.sh:
#   VERL_REWARD_TESTEXEC_SHAPED=1, W_F2P=0.25, W_P2P=0.25
# When VERL_REWARD_TESTEXEC_SHAPED=1:
#   reward_testexec = 1.0                                        if acc_testexec == 1
#                   = W_F2P * f2p_ratio + W_P2P * p2p_ratio       otherwise
# Produces a partial-credit continuous reward in [0, max(W_F2P+W_P2P, 1.0)]
# for trajectories that fix SOME f2p tests without breaking p2p — useful
# as an anti-zero-std signal when the policy stalls on the binary mountain
# (cf. the step-15 entropy-explosion investigation in the qwen3 grpo_3
# script).  ``acc_testexec`` stays binary in BOTH modes; only the reward
# channel driving the GRPO advantage is reshaped.
# Read by ``reward.reward._testexec_shaped_reward`` /
# ``_compute_shaped_testexec_reward``.
export VERL_REWARD_TESTEXEC_SHAPED="${VERL_REWARD_TESTEXEC_SHAPED:-1}"
export VERL_REWARD_TESTEXEC_SHAPED_W_F2P="${VERL_REWARD_TESTEXEC_SHAPED_W_F2P:-0.25}"
export VERL_REWARD_TESTEXEC_SHAPED_W_P2P="${VERL_REWARD_TESTEXEC_SHAPED_W_P2P:-0.25}"
# VERL canonical script (run_swebench.coder.testexec.64k.64gpu.tione0511.sh:365)
# pins this at 6000.  slime's rl_native_patch.py default was bumped to 8000
# (2026-05-15 alignment patch) to match the *non-canonical* verl recipe
# variant; keep it at 6000 here to stay byte-aligned with the canonical
# script (which is the parity target for this run).
#
# PERF LEVER (rollout-slowdown analysis, P1): trimming this shortens the
# multi-turn prompt and therefore cuts NSA per-step attention cost + KV
# growth, raising decode throughput at the same concurrency.  It is NOT
# lowered by default here because 6000 is a deliberate byte-parity target
# with the canonical verl recipe; changing it alters what the agent sees
# and must be A/B'd against task success, not flipped silently.  To test:
#   VERL_MAX_TOOL_RESPONSE_CHARS=3000 ./run-sweagent-glm5.1-744B-A40B-grpo.sh
export VERL_MAX_TOOL_RESPONSE_CHARS="${VERL_MAX_TOOL_RESPONSE_CHARS:-6000}"
export VERL_TOOL_RESPONSE_TRUNCATE_SIDE="${VERL_TOOL_RESPONSE_TRUNCATE_SIDE:-middle}"
# Aligned with verl recipe (run_swebench.coder.testexec.64k.64gpu.tione.sh:210):
# verl uses ``max_model_len=131072`` (128K) for the vLLM/SGLang engine context
# window, even though the *trajectory* budget is only 64K (prompt 4K + cumulative
# response 64K).  The 128K engine cap is generous headroom — a single multi-turn
# forward call can have an input close to 64K (cumulative prior turns) plus a
# few K of current-turn generation, so 72K is technically OK but cuts it close;
# 128K matches verl's parity and gives slack for unusually long tool returns.
#
# NOTE: slime/SGLang does NOT actually read this env var (only verl's wrapper
# did) — it's kept for documentation parity.  The real cap is enforced by
# ``--sglang-context-length`` in SGLANG_ARGS below.
#
# 2026-05-25: VERL_MAX_MODEL_LEN is now DEFERRED until after the
# ROLLOUT_MAX_RESPONSE_LEN block, where it is realigned to
# SLIME_SGLANG_MAX_REQUEST_TOKENS so the soft "[BUDGET WARNING]"
# injection fires at 0.9 × policy-budget (~42K) instead of at 0.9 ×
# SGLang's 131K physical ceiling (~118K, too late to act on).  Search
# for ``SLIME_SGLANG_MAX_REQUEST_TOKENS`` below for the actual export.
export VERL_BUDGET_WARN_TURN_RATIO="${VERL_BUDGET_WARN_TURN_RATIO:-0.8}"
export VERL_BUDGET_WARN_TOKEN_RATIO="${VERL_BUDGET_WARN_TOKEN_RATIO:-0.9}"

# ============================================================
# VERL alignment Phase-3: trajectory-quality filters & repeat-call penalty
# (mirrors recipe/swe_agent_ags/example/run_swebench.coder.testexec.64k.64gpu.tione0511.sh)
#
# All four detectors are wired in
# ``slime_plugins/rollout_buffer/generator/swe_agent/quality_filters.py``
# (loaded by ``agent_loop.run_single_episode`` end-of-episode and consumed by
# ``rollout_buffer_example._apply_trajectory_mask_zeroing`` with the verl
# precedence: degeneracy > script_mix > repeat > lid).  Repeat-tool-call
# penalty is also applied at reward time in
# ``slime_plugins/.../swe_agent/reward/reward.py``.
# ============================================================

# ── P2-1: repeat-tool-call penalty (reward-side deduction) ──
# DISABLED in this _grpo.sh variant ("pure acc_testexec" mode).
# Set VERL_ENABLE_REPEAT_PENALTY=1 to restore the legacy penalty channel
# (counts identical (tool_name, canonical_args) signatures, deducts
# PER_EXTRA per call beyond THRESHOLD-1, capped at CAP).  The remaining
# THRESHOLD/PER_EXTRA/CAP knobs are forwarded so wandb telemetry keeps
# emitting ``repeat_penalty``/``num_repeated_signatures`` for passive
# observability.
export VERL_ENABLE_REPEAT_PENALTY="${VERL_ENABLE_REPEAT_PENALTY:-0}"
export VERL_REPEAT_PENALTY_THRESHOLD="${VERL_REPEAT_PENALTY_THRESHOLD:-5}"
export VERL_REPEAT_PENALTY_PER_EXTRA="${VERL_REPEAT_PENALTY_PER_EXTRA:-0.05}"
export VERL_REPEAT_PENALTY_CAP="${VERL_REPEAT_PENALTY_CAP:-0.3}"

# ── P2-2: token-level degeneracy detector ──
# DISABLED in this _grpo.sh variant (mask-zero channel; not a true
# reward but it filters trajectories out of the gradient, which the
# user explicitly opted out of for the "pure acc" run).
export VERL_ENABLE_DEGENERACY_FILTER="${VERL_ENABLE_DEGENERACY_FILTER:-0}"
export VERL_DEGENERACY_LEN_RATIO="${VERL_DEGENERACY_LEN_RATIO:-0.5}"
export VERL_DEGENERACY_TAIL_TOKENS="${VERL_DEGENERACY_TAIL_TOKENS:-2048}"
export VERL_DEGENERACY_MAX_RUN="${VERL_DEGENERACY_MAX_RUN:-120}"
export VERL_DEGENERACY_UNIQUE_RATIO="${VERL_DEGENERACY_UNIQUE_RATIO:-0.05}"
export VERL_DEGENERACY_NGRAM_LEN="${VERL_DEGENERACY_NGRAM_LEN:-4}"
export VERL_DEGENERACY_NGRAM_REPEAT="${VERL_DEGENERACY_NGRAM_REPEAT:-40}"

# ── P2-2b: Unicode-block script-mix detector ──
# DISABLED in this _grpo.sh variant (mask-zero channel).
export VERL_ENABLE_SCRIPT_MIX_FILTER="${VERL_ENABLE_SCRIPT_MIX_FILTER:-0}"
export VERL_DEGENERACY_NONLATIN_RATIO="${VERL_DEGENERACY_NONLATIN_RATIO:-0.02}"
export VERL_DEGENERACY_NONLATIN_MAX_RUN="${VERL_DEGENERACY_NONLATIN_MAX_RUN:-20}"
export VERL_DEGENERACY_DISTINCT_SCRIPTS="${VERL_DEGENERACY_DISTINCT_SCRIPTS:-5}"
export VERL_DEGENERACY_MIN_TEXT_CHARS="${VERL_DEGENERACY_MIN_TEXT_CHARS:-512}"

# ── P2-2c: repeat-call mask-zero promotion ──
# DISABLED: threshold 0 turns off the promotion.  With the base
# VERL_ENABLE_REPEAT_PENALTY also 0, the entire repeat-call channel is
# inert (telemetry stays on).
export VERL_REPEAT_MASK_ZERO_THRESHOLD="${VERL_REPEAT_MASK_ZERO_THRESHOLD:-0}"

# ── P2-2d: fastText line-level LID ──
# DISABLED in this _grpo.sh variant.  The fastText pre-flight check
# below is gated on VERL_ENABLE_LID_FILTER, so it is also skipped.
export VERL_ENABLE_LID_FILTER="${VERL_ENABLE_LID_FILTER:-0}"
export VERL_FASTTEXT_LID_PATH="${VERL_FASTTEXT_LID_PATH:-/mnt/sn-007/youtu-agent/yuleiqin/models/fasttext_lid/lid.176.bin}"
export VERL_LID_TARGET_LANG="${VERL_LID_TARGET_LANG:-en}"
export VERL_LID_MIN_WORDS="${VERL_LID_MIN_WORDS:-8}"
export VERL_LID_NON_TARGET_THRESHOLD="${VERL_LID_NON_TARGET_THRESHOLD:-0.5}"
export VERL_LID_LOW_CONF_THRESHOLD="${VERL_LID_LOW_CONF_THRESHOLD:-0.25}"
export VERL_LID_MIN_TEXT_CHARS="${VERL_LID_MIN_TEXT_CHARS:-128}"
export VERL_LID_NON_TARGET_RATIO_TRIGGER="${VERL_LID_NON_TARGET_RATIO_TRIGGER:-0.25}"
export VERL_LID_LOW_CONF_RATIO_TRIGGER="${VERL_LID_LOW_CONF_RATIO_TRIGGER:-0.5}"
export VERL_LID_MIN_LINES_SCORED="${VERL_LID_MIN_LINES_SCORED:-3}"

# ============================================================
# P2-2b': SCRIPT-MIX REWARD PENALTY (VERL `_w_penalty_scratch` wrapper)
#
# Aligned with recipe/swe_agent_ags/example/run_swebench.coder.testexec.64k
# .64gpu.tione0511_w_penalty_scratch.sh — flips the script-mix detector
# from "silent mask=0" to "score = score − penalty (mask=1 retained)".
# Rationale (verl wrapper docstring lines 5-15):
#   "47% of training rollouts at step 51 were already being mask-zeroed by
#    the SimpleTIR script-mix filter, yet the dirty rate kept climbing —
#    the model was receiving NO learning signal away from these tokens."
# This penalty channel keeps mask=1 so GSPO advantage actively pushes the
# model away from non-Latin gibberish.
#
#   VERL_ENABLE_SCRIPT_MIX_PENALTY      master switch (1=on; reward.py
#                                       reads default "0", we force on).
#   VERL_SCRIPT_MIX_MASK_ZERO_DISABLE   1 = skip mask-zero branch in
#                                       quality_filters.py so leaky samples
#                                       keep mask=1 + flow gradient with
#                                       the REDUCED reward.  Detector
#                                       itself stays ON for telemetry.
#
# The penalty deduction is graduated:
#   penalty = min(CAP,
#                 PER_DISTINCT * (#distinct_nonlatin_scripts − 1)
#               + PER_RUN      * max(0, longest_nonlatin_run − 5)
#               + PER_RATIO_PCT * (nonlatin_chars * 100 / total_chars))
# Fired only when nonlatin_text >= MIN_CHARS.
#
# NOTE: slime's reward + filter stack does not yet IMPLEMENT either the
# ``_apply_script_mix_penalty`` deduction (reward.py) or the mask-zero
# disable branch (quality_filters.py).  Both ports are tracked as
# `port-script-mix-penalty` in the alignment plan.  We forward the env
# vars now so the moment those two functions land in slime, this script
# already supplies the correct values — no follow-up edit needed.  Until
# then these knobs are NO-OP from slime's side; the underlying P2-2b
# script-mix DETECTOR (VERL_ENABLE_SCRIPT_MIX_FILTER above, which IS
# implemented in slime) keeps running and will continue to mask-zero
# detected samples (the conservative behaviour that the verl wrapper
# explicitly opts OUT of via VERL_SCRIPT_MIX_MASK_ZERO_DISABLE=1).
# ============================================================
# Script-mix reward penalty — DISABLED in this _grpo.sh variant.
# The "pure acc_testexec" reward formula removes all penalty channels,
# so this knob is off.  Coefficients are forwarded for future re-enable.
export VERL_ENABLE_SCRIPT_MIX_PENALTY="${VERL_ENABLE_SCRIPT_MIX_PENALTY:-0}"
export VERL_SCRIPT_MIX_PENALTY_PER_DISTINCT="${VERL_SCRIPT_MIX_PENALTY_PER_DISTINCT:-0.05}"
export VERL_SCRIPT_MIX_PENALTY_PER_RUN="${VERL_SCRIPT_MIX_PENALTY_PER_RUN:-0.005}"
export VERL_SCRIPT_MIX_PENALTY_PER_RATIO_PCT="${VERL_SCRIPT_MIX_PENALTY_PER_RATIO_PCT:-0.10}"
export VERL_SCRIPT_MIX_PENALTY_CAP="${VERL_SCRIPT_MIX_PENALTY_CAP:-0.3}"
export VERL_SCRIPT_MIX_PENALTY_MIN_CHARS="${VERL_SCRIPT_MIX_PENALTY_MIN_CHARS:-128}"
export VERL_SCRIPT_MIX_MASK_ZERO_DISABLE="${VERL_SCRIPT_MIX_MASK_ZERO_DISABLE:-1}"

# ── Pre-flight: ensure fasttext-wheel is installed and the LID model loads ──
# We treat fastText as a HARD dep when LID is enabled because the user-side
# filter MUST run identically to verl — silently skipping would diverge
# from the trained-against distribution.  Disable explicitly via
# ``VERL_ENABLE_LID_FILTER=0`` if you cannot install.
#
# Defence-in-depth (this is the SECOND check; the first is in
# ``run_rl_32gpu.sh`` which installs once per pod before ``ray start``):
#   1) ``import fasttext`` must succeed.  Try ``--break-system-packages``
#      first to tolerate PEP 668-managed images.
#   2) ``VERL_FASTTEXT_LID_PATH`` must exist on disk.
#   3) The model must actually ``load_model`` + ``predict`` — a missing/
#      corrupt lid.176.bin would otherwise ImportError only at first use
#      deep inside an episode; we want a loud, fast crash here so user
#      sees it BEFORE Ray spends 30 minutes bringing up SGLang.
if [[ "${VERL_ENABLE_LID_FILTER}" =~ ^(1|true|yes|on)$ ]]; then
    if ! python3 -c "import fasttext" >/dev/null 2>&1; then
        echo "[slime-sweagent] fasttext not installed; installing fasttext-wheel..."
        pip install --quiet --break-system-packages fasttext-wheel >/dev/null 2>&1 \
            || pip install --quiet fasttext-wheel \
            || {
                echo "[slime-sweagent][ERROR] failed to install fasttext-wheel."
                echo "                       Either fix pip access (network/PEP668) or set VERL_ENABLE_LID_FILTER=0."
                exit 1
            }
        if ! python3 -c "import fasttext" >/dev/null 2>&1; then
            echo "[slime-sweagent][ERROR] fasttext-wheel installed but 'import fasttext' still fails (likely ABI mismatch)."
            echo "                       Either rebuild from source or set VERL_ENABLE_LID_FILTER=0."
            exit 1
        fi
    fi
    if [[ ! -f "${VERL_FASTTEXT_LID_PATH}" ]]; then
        echo "[slime-sweagent][ERROR] LID model not found at ${VERL_FASTTEXT_LID_PATH}"
        echo "                       Either fix the path or set VERL_ENABLE_LID_FILTER=0."
        exit 1
    fi
    if ! python3 - <<PY >/dev/null 2>&1
import os, sys, fasttext
m = fasttext.load_model(os.environ["VERL_FASTTEXT_LID_PATH"])
labels, probs = m.predict("hello world this is an english sentence", k=1)
sys.exit(0 if labels and labels[0].startswith("__label__") else 2)
PY
    then
        echo "[slime-sweagent][ERROR] failed to load/predict with fastText LID model at ${VERL_FASTTEXT_LID_PATH}"
        echo "                       Model may be corrupt. Re-download lid.176.bin or set VERL_ENABLE_LID_FILTER=0."
        exit 1
    fi
    echo "[slime-sweagent] LID filter ON: model=${VERL_FASTTEXT_LID_PATH} target=${VERL_LID_TARGET_LANG} (import+load+predict OK)"
else
    echo "[slime-sweagent] LID filter DISABLED (VERL_ENABLE_LID_FILTER=${VERL_ENABLE_LID_FILTER}); skipping fasttext pre-flight."
fi

# ── Pre-flight: ensure ``swebench`` is importable in the rollout/reward env ──
# The reward layer (``slime_plugins/.../reward/sandbox_test_runner.py``) calls
# ``swebench.harness.constants.MAP_REPO_VERSION_TO_SPECS`` to look up the
# correct ``test_cmd`` per repo/version.  Without this, ``django/django``
# silently falls through to ``python -m pytest -rA`` — but Django images
# don't ship pytest at all (they ship Django's own ``./tests/runtests.py``),
# so EVERY django instance grades as ``f2p=0/N, p2p=0/N`` even when the
# gold patch is applied.  Concretely measured (gold-patch test on
# swebench_verified, 100 instances): without swebench, only 16/100
# instances grade as resolved (django: 0/78); with swebench installed,
# 97/100 grade resolved (django: 77/78).  This is the single largest
# infra-side contributor to the slime-vs-verl eval gap.
#
# We treat swebench as a HARD pre-flight dependency for the same reason as
# fasttext above: silently degrading django/sphinx/sympy graders to "all
# fail" is far worse than a loud failure here.  Disable explicitly via
# ``VERL_REQUIRE_SWEBENCH=0`` if you really need to skip (e.g. running on
# a non-classic-SWE-bench dataset where the vendored fallback specs cover
# every repo).
export VERL_REQUIRE_SWEBENCH="${VERL_REQUIRE_SWEBENCH:-1}"
if [[ "${VERL_REQUIRE_SWEBENCH}" =~ ^(1|true|yes|on)$ ]]; then
    if ! python3 -c "from swebench.harness.constants import MAP_REPO_VERSION_TO_SPECS" >/dev/null 2>&1; then
        echo "[slime-sweagent] swebench not importable; installing swebench package..."
        pip install --quiet --break-system-packages swebench >/dev/null 2>&1 \
            || pip install --quiet swebench \
            || {
                echo "[slime-sweagent][ERROR] failed to install swebench."
                echo "                       Either fix pip access (network/PEP668) or set VERL_REQUIRE_SWEBENCH=0."
                exit 1
            }
        if ! python3 -c "from swebench.harness.constants import MAP_REPO_VERSION_TO_SPECS" >/dev/null 2>&1; then
            echo "[slime-sweagent][ERROR] swebench installed but import still fails."
            echo "                       Either re-install or set VERL_REQUIRE_SWEBENCH=0."
            exit 1
        fi
    fi
    # Spot-check a known django entry — swebench upstream version drift could
    # ship a release that drops Django 3.0 from its specs map; that would
    # silently regress to the same pytest fallback.
    if ! python3 - <<'PY' >/dev/null 2>&1
from swebench.harness.constants import MAP_REPO_VERSION_TO_SPECS
spec = MAP_REPO_VERSION_TO_SPECS.get("django/django", {}).get("3.0", {})
assert spec.get("test_cmd", "").startswith("./tests/runtests.py"), spec.get("test_cmd")
PY
    then
        echo "[slime-sweagent][ERROR] swebench imports but django/django 3.0 spec is missing or wrong."
        echo "                       This is the exact bug that caused 0/78 django gold-patch failure."
        echo "                       Pin to a known-good swebench version or set VERL_REQUIRE_SWEBENCH=0."
        exit 1
    fi
    echo "[slime-sweagent] swebench OK (django/django 3.0 → ./tests/runtests.py): import+spec sanity check passed"
else
    echo "[slime-sweagent] swebench pre-flight DISABLED (VERL_REQUIRE_SWEBENCH=${VERL_REQUIRE_SWEBENCH}); reward layer will use built-in fallback specs only."
fi

# ------------------------------------------------------------
# sweagent CLI pre-flight
# ------------------------------------------------------------
export VERL_REQUIRE_SWEAGENT="${VERL_REQUIRE_SWEAGENT:-1}"
if [[ "${VERL_REQUIRE_SWEAGENT}" =~ ^(1|true|yes|on)$ ]]; then
    if ! sweagent --help >/dev/null 2>&1; then
        echo "[slime-sweagent] sweagent CLI not runnable (likely 'No module named sweagent'); installing sweagent + swe-rex..."
        # Install both the SWE-Agent runner and its sandbox client; pin
        # neither here — pin in the image build if reproducibility is needed.
        pip install --quiet --break-system-packages sweagent swe-rex >/dev/null 2>&1 \
            || pip install --quiet sweagent swe-rex \
            || {
                echo "[slime-sweagent][ERROR] failed to install sweagent / swe-rex."
                echo "                       Either fix pip access (network/PEP668), bake the package"
                echo "                       into the training image, or set VERL_REQUIRE_SWEAGENT=0"
                echo "                       (every rollout will then come back with turns=0, which is"
                echo "                       useless for RL but at least won't crash Megatron — see the"
                echo "                       2026-05-28 incident comment above)."
                exit 1
            }
        if ! sweagent --help >/dev/null 2>&1; then
            echo "[slime-sweagent][ERROR] sweagent installed but CLI still fails."
            echo "                       Check that /usr/local/bin/sweagent's shebang points at"
            echo "                       the same python that has the package; otherwise pin a"
            echo "                       single python via PATH or use a venv-aware image."
            exit 1
        fi
    fi
    echo "[slime-sweagent] sweagent CLI OK ($(command -v sweagent))"
else
    echo "[slime-sweagent] sweagent pre-flight DISABLED (VERL_REQUIRE_SWEAGENT=${VERL_REQUIRE_SWEAGENT}); rollout will be empty unless the image already ships a working sweagent CLI."
fi

echo "[slime-sweagent] VERL alignment knobs:"
echo "    auto_submit_discount=${VERL_AUTO_SUBMIT_DISCOUNT} (1.0=no discount; expected for _grpo.sh pure-acc mode)"
echo "    submit_bonus_requires_outcome=${VERL_SUBMIT_BONUS_REQUIRES_OUTCOME}"
echo "    tool_call_reward_weight=${VERL_TOOL_CALL_REWARD_WEIGHT} submit_bonus_value=${VERL_SUBMIT_BONUS_VALUE} (both 0.0 ⇒ score = acc_testexec)"
echo "    binarize_outcome_reward=${VERL_BINARIZE_OUTCOME_REWARD} (1 ⇒ score strictly in {0.0, 1.0}; no -1.0 soft-penalty channel)"
echo "    testexec_shaped_reward=${VERL_REWARD_TESTEXEC_SHAPED} (1 ⇒ resolved=1.0 else ${VERL_REWARD_TESTEXEC_SHAPED_W_F2P}*f2p + ${VERL_REWARD_TESTEXEC_SHAPED_W_P2P}*p2p; in [0,1])"
echo "    restore_overlength_zero_mask=${VERL_RESTORE_OVERLENGTH_ZERO_MASK}"
echo "    max_tool_response_chars=${VERL_MAX_TOOL_RESPONSE_CHARS} (side=${VERL_TOOL_RESPONSE_TRUNCATE_SIDE})"
echo "    max_model_len=${VERL_MAX_MODEL_LEN:-<deferred; auto-set to SLIME_SGLANG_MAX_REQUEST_TOKENS after ROLLOUT_MAX_RESPONSE_LEN block>} budget_warn=${VERL_BUDGET_WARN_TURN_RATIO}/${VERL_BUDGET_WARN_TOKEN_RATIO}"
echo "    repeat_penalty=${VERL_ENABLE_REPEAT_PENALTY} thr=${VERL_REPEAT_PENALTY_THRESHOLD} per=${VERL_REPEAT_PENALTY_PER_EXTRA} cap=${VERL_REPEAT_PENALTY_CAP}"
echo "    degeneracy_filter=${VERL_ENABLE_DEGENERACY_FILTER} script_mix=${VERL_ENABLE_SCRIPT_MIX_FILTER} lid=${VERL_ENABLE_LID_FILTER}"
echo "    repeat_mask_zero=${VERL_REPEAT_MASK_ZERO_THRESHOLD}"
echo "    P2-2b' script_mix_penalty=${VERL_ENABLE_SCRIPT_MIX_PENALTY} mask_zero_disable=${VERL_SCRIPT_MIX_MASK_ZERO_DISABLE}"
echo "      per_distinct=${VERL_SCRIPT_MIX_PENALTY_PER_DISTINCT} per_run=${VERL_SCRIPT_MIX_PENALTY_PER_RUN} per_ratio_pct=${VERL_SCRIPT_MIX_PENALTY_PER_RATIO_PCT} cap=${VERL_SCRIPT_MIX_PENALTY_CAP} min_chars=${VERL_SCRIPT_MIX_PENALTY_MIN_CHARS}"

# ------------------------------------------------------------
# Adaptive ``max_new_tokens`` clamp for the SWE-Agent token-native bridge.
#
# Mirrors ``--sglang-context-length`` so ``agent_loop._forward_generate_to_sglang``
# can cap ``max_new_tokens`` to ``ctx - len(prompt) - margin`` before posting
# to SGLang's ``/generate`` endpoint.  Without this, multi-turn rollouts on
# large repos (e.g. ``compiler-explorer``) fail at SGLang with
#   "Requested token count exceeds the model's maximum context length of N"
# (n_input_messages 68k + completion 65k > ctx 131k) → episode is killed
# at turn 0 and contributes a -1 reward.  The clamp lets the model still
# finish its current step against whatever budget remains.
#
# Safety-margin (256 tokens by default) reserves headroom for chat-template
# wrappers and special-token boundary effects.
export SLIME_SGLANG_CONTEXT_LENGTH="${SLIME_SGLANG_CONTEXT_LENGTH:-131072}"
export SLIME_SGLANG_CONTEXT_SAFETY_MARGIN="${SLIME_SGLANG_CONTEXT_SAFETY_MARGIN:-256}"

# HF_LOCAL_PRELOAD_ROOT="/opt/dlami/nvme/preload/Model"
# if [ -d "${HF_LOCAL_PRELOAD_ROOT}/${MODEL}" ]; then
#     HUGGING_FACE_MODEL_PATH="${HF_LOCAL_PRELOAD_ROOT}"
#     echo "[hf-path] using LOCAL NVMe: ${HUGGING_FACE_MODEL_PATH}/${MODEL}"
# else
#     HUGGING_FACE_MODEL_PATH="${ROOT_DIR}/Model"
#     echo "[hf-path] LOCAL NVMe not populated, fallback to FSx: ${HUGGING_FACE_MODEL_PATH}/${MODEL}"
# fi

# ------------------------------------------------------------
# Dataset-level prompt-length filter (verl ``data.filter_overlong_prompts``
# parity).  Drops parquet rows whose ``extra_info.problem_statement``
# tokenizes to more than this many tokens.  DEFAULT: unset (disabled), to
# preserve the existing dataset count.
#
# WHY THIS EXISTS — context that ``--rollout-max-prompt-len 4160`` does
# NOT solve here:
#
#   * Slime's ``filter_long_prompt`` (slime/utils/data.py) is wired into
#     ``RolloutDataSource`` only when ``rollout_global_dataset=True``.
#   * SWE-Agent training runs with ``--disable-rollout-global-dataset``
#     (see the args block below), so slime's stock filter is a no-op.
#   * Real prompt assembly happens INSIDE the SWE-Agent subprocess at
#     runtime: system template + tool schemas + repo listing + problem
#     statement + observations.  ``problem_statement`` alone is the only
#     piece knowable from the parquet row.  Verl's
#     ``filter_overlong_prompts`` has the same fundamental limitation.
#
# When you DO need to filter (e.g. you want to enforce parity with the
# verl run that used ``data.max_prompt_length=4160``), set this to a
# value matching the upstream training-side prompt budget.  4160 is too
# tight for ``problem_statement`` on raw datasets — pick a value that
# reflects the *budget that's left over for problem_statement after the
# system+tools+repo overhead*; 8192 is a reasonable starting point.
#
# The runtime ``--sglang-context-length`` clamp in
# ``agent_loop._forward_generate_to_sglang`` is the actual safety net for
# overflow-at-runtime; this filter is the upstream (verl-style) cousin.
# export SLIME_SWE_AGENT_FILTER_PROBLEM_MAX_TOKENS="8192"

# ------------------------------------------------------------
# Tool-call / reasoning parser — GLM-5.1 specific.
#
# IMPORTANT: SWE-Agent runs slime in token-in / token-out
# (token-native) mode — see ``_forward_generate_to_sglang`` in
# ``slime_plugins/rollout_buffer/generator/swe_agent/agent_loop.py``.
# Every request hits SGLang's ``/generate`` endpoint with
# ``input_ids`` and reads back ``output_ids`` + logprobs.  SGLang's
# server-side ``--reasoning-parser`` only act on the OpenAI-compat
# *text* endpoints.  ``--sglang-tool-call-parser`` IS wired below so
# server logs match ``VERL_TOOL_PARSER_FORMAT``; ``--sglang-reasoning-parser``
# stays OFF (see SGLANG_ARGS comment — side effect on think_end_id).
#
# What the variables below DO control, in this token-native setup:
#   * ``SGLANG_TOOL_CALL_PARSER`` is exported as
#     ``VERL_TOOL_PARSER_FORMAT``, which is read by the swe-agent
#     buffer subprocess and by ``agent_loop.resolve_tool_parser_format``
#     to pick the registered parser in
#     ``patches/tool_parsers.py`` (Python-side, after decoding the
#     model's ``output_ids`` with the HF tokenizer).
#   * ``SGLANG_REASONING_PARSER`` is currently informational only
#     (the GLM-family token-native parser unconditionally strips
#     ``<think>...</think>`` before tool-call extraction — see
#     ``patches/tool_parsers.py`` L463).  We keep the variable so a
#     future text-mode / proxy-mode switch has a single source of
#     truth; do NOT rely on it actually wiring into SGLang server
#     side at the moment.
#
# GLM-5.1 inherits GLM-4.7's tool_call XML syntax
# (<tool_call>{name}<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>)
# and uses the GLM-4.5 reasoning protocol (think block delimited by
# ``<think>...</think>`` blocks injected by the chat template after
# ``<|assistant|>``).
#
# Per GLM-5.1 deployment recipe, the canonical names are:
#   tool-call parser  : glm47   (alias for the GLM-4.5/4.7/5.x XML
#                                 parser; ``glm5`` would be equally
#                                 valid — both dispatch to the same
#                                 ``Glm4MoeToolParser`` class in
#                                 ``patches/tool_parsers.py``).
#   reasoning parser  : glm45   (informational only here, see above).
#
# These are NOT auto-derivable from model name (no "coder"/"qwen3"
# heuristics apply), so we pin them explicitly here.  Override via
# env if you target a different GLM-family fine-tune.
#
# CAVEAT: the sweagent E2E pipeline has only ever been validated on
# Qwen3 / Qwen3.5 in this repo.  GLM-5.1 + sweagent has NOT been
# tested before this run; expect the first iteration to surface
# tokenizer / chat-template / parser mismatches.  Validate by
# spot-checking ``rollout_*.jsonl``: each turn's parsed tool_calls
# must be non-empty AND the assistant ``response_text`` must NOT
# contain a leaked ``<think>...</think>`` substring.
# ------------------------------------------------------------
HF_MODEL_PATH="${HF_MODEL_PATH:-/opt/dlami/nvme/preload/Model/zai-org/GLM-5.1-FP8}"
_MODEL_BASENAME_LOWER="$(basename "${HF_MODEL_PATH}" | tr '[:upper:]' '[:lower:]')"
SGLANG_TOOL_CALL_PARSER="${SGLANG_TOOL_CALL_PARSER:-glm47}"
SGLANG_REASONING_PARSER="${SGLANG_REASONING_PARSER:-glm45}"
echo "[slime-sweagent] tool-call-parser: ${SGLANG_TOOL_CALL_PARSER} (sglang + VERL_TOOL_PARSER_FORMAT; reasoning-parser ${SGLANG_REASONING_PARSER} Python-side only) (model: ${_MODEL_BASENAME_LOWER})"

# ------------------------------------------------------------
# Export the tool-parser hint to *all* descendant processes.
#
# The single consumer of this var in token-native mode is the
# rollout_buffer subprocess (``nohup python3 buffer.py`` at L624)
# and every SWE-Agent subprocess it spawns — they read
# ``VERL_TOOL_PARSER_FORMAT`` to seed
# ``patches/rl_native_patch._patched_setup`` and to override
# ``agent_loop.resolve_tool_parser_format`` (which otherwise
# inspects the tokenizer's ``chat_template`` for distinctive
# markers — for GLM-5.1 the chat template DOES contain
# ``<arg_key>`` / ``<arg_value>`` markers, so even without the
# explicit override the auto-detect would pick ``glm4_moe`` =
# same parser class.  We still pin it explicitly so a fine-tune
# with a stripped chat template can't silently fall back to
# ``hermes``).
#
# (sglang server-side reasoning-parser is intentionally NOT enabled;
# tool-call-parser IS — see SGLANG_ARGS block.)
#
# Historical note: this export used to be gated behind
# ``USE_EXTERNAL_RAY=1`` near the very bottom of the script, AFTER the
# buffer launch — so in standalone-Ray mode (default) buffer.py ran
# without it and every episode died at turn 1 with
# ``FunctionCallingFormatError`` because Qwen3-Coder's XML output was
# being fed to HermesToolParser.  Auto-detect now removes the time
# bomb; this export remains for explicit-control + SGLang-server use.
# ------------------------------------------------------------
export SGLANG_TOOL_CALL_PARSER
export SGLANG_REASONING_PARSER
export VERL_TOOL_PARSER_FORMAT="${SGLANG_TOOL_CALL_PARSER}"

# ------------------------------------------------------------
# Token-native (RL native patch) bridge.
#
# Two communication paths between the SWE-Agent subprocess and slime are
# wired in this codebase, switched purely by this env var (the YAML's
# ``enable_token_native`` field is informational; ``agent_loop.py:952``
# reads ONLY this env var):
#
#   SLIME_SWE_AGENT_ENABLE_TOKEN_NATIVE=0   (proxy mode)
#     subprocess → litellm/OpenAI HTTP → ModelProxy → sglang/v1/chat/completions
#     ↑ patches/rl_monkey_patch.py is injected via sitecustomize.py
#     ↑ slime training side re-tokenises ``messages`` via
#       ``MultiTurnLossMaskGenerator`` (text↔token boundary).
#
#   SLIME_SWE_AGENT_ENABLE_TOKEN_NATIVE=1   (token-native / "RL native patch")
#     subprocess → Unix domain socket → slime → sglang/generate
#       ↑ ``input_ids`` instead of text + ``return_logprob=true``
#     ↑ patches/rl_native_patch.py is injected via sitecustomize.py;
#       it replaces SWE-Agent's ``DefaultAgent.model.query`` with
#       ``TokenNativeChatModel`` so prompt_ids are built incrementally
#       inside the agent and never re-encoded from text.
#     ↑ slime training side uses
#       ``rollout_buffer_example._build_sample_token_native``
#       (skips ``MultiTurnLossMaskGenerator`` — uses
#       ``initial_prompt_ids + response_ids``,
#       ``response_mask``, ``response_logprobs`` directly).
#     ↑ ``--use-rollout-logprobs`` becomes truly "rollout-native":
#       π_β = exact per-token logprobs returned by sglang at sample
#       time (no later recompute).
#
# Requirements for native mode (already satisfied by this script):
#   * ``transformers`` installed in the buffer.py Python env (used by
#     ``rl_native_patch.TokenHistoryTracker`` for ``apply_chat_template``).
#   * ``VERL_TOKENIZER`` / ``HF_MODEL_PATH`` point to a loadable HF
#     tokenizer (set just below).
#   * sglang server has ``return_logprob`` enabled — slime's default.
#
# Default: 1 (token-native).  Override to 0 only for emergency rollback
# (e.g. if the native path regresses on a new tokenizer release).
# ------------------------------------------------------------
export SLIME_SWE_AGENT_ENABLE_TOKEN_NATIVE="${SLIME_SWE_AGENT_ENABLE_TOKEN_NATIVE:-1}"
export VERL_TOKENIZER="${VERL_TOKENIZER:-${HF_MODEL_PATH}}"
export HF_MODEL_PATH

# ------------------------------------------------------------
# Per-worker turn tracing for live monitoring.
#
# Each rollout dispatches up to ``SLIME_SWE_AGENT_CONCURRENCY`` (=64) episodes
# in parallel; each episode can run 20-50+ multi-turn LLM↔tool roundtrips.
# Echoing every turn from every episode would drown ``buffer.log``, but
# dropping them entirely makes it impossible to tell — at a glance — whether
# a rollout is "stuck on turn N" or actually progressing.
#
# This var picks one (or more) workers to surface their FULL per-turn trace
# under a ``[TRACE]`` tag: turn boundaries from
# ``agent_loop._token_native_interaction_loop`` (with prompt/completion token
# counts and elapsed-per-turn) and the SWE-Agent subprocess's stderr (agent
# thoughts, tool calls, observations) get promoted to INFO in buffer.log.
#
# Format:
#   "0"          → only worker 0 (default; first sample of every batch).
#   "0,1,2"      → workers 0, 1, 2.
#   "all" / "-1" → every worker (very verbose, debugging only).
#   ""           → tracing disabled.
#
# Worker 0 reliably tracks the first sample because the orchestrator fans
# the first prompt-instance group out across workers 0..(N_SAMPLES_PER_PROMPT-1)
# in episode-enqueue order (see ``generator._enqueue_episodes``).
# ------------------------------------------------------------
export SLIME_SWE_AGENT_TRACE_WORKER_IDS="${SLIME_SWE_AGENT_TRACE_WORKER_IDS:-0}"

# ============================================================
# Dataset — each file can be parquet/jsonl with per-instance fields described
# in the generator docstring. Multiple train files are merged by passing a
# comma-separated path list to rollout_buffer's SWE-Agent generator.
# ============================================================
# DATA_DIR="${DATA_DIR:-/mnt/sn-007/youtu-agent/yuleiqin/SWE_code/DataEng/RL_DATA/data_valid_reward_filtered}"
DATA_DIR="${DATA_DIR:-/mnt/sn-007/youtu-agent/yuleiqin/SWE_code/DataEng/RL_DATA/data_valid_reward_filtered_passk_0602}"
TRAIN_DATA_1="${TRAIN_DATA_1:-${DATA_DIR}/swe_agent_ags_scaleswe/train.keep.parquet}"
# TRAIN_DATA_2="${TRAIN_DATA_2:-${DATA_DIR}/swe_agent_ags_swerebenchv2/train.keep.parquet}"
TRAIN_DATA_3="${TRAIN_DATA_3:-${DATA_DIR}/swe_agent_ags_swesmith/train.keep.parquet}"
TRAIN_DATA_4="${TRAIN_DATA_4:-${DATA_DIR}/swe_agent_ags_swegym/train.keep.parquet}"
TEST_DATA="${TEST_DATA:-/mnt/sn-007/youtu-agent/yuleiqin/SWE_code/DataEng/RL_DATA/data_valid/swe_agent_ags_swebench_verified/test.parquet}"
# TRAIN_DATA_FILES=("${TEST_DATA}")  # overfit on test data to see if the RL infra is correct 
TRAIN_DATA_FILES=("${TRAIN_DATA_1}" "${TRAIN_DATA_3}" "${TRAIN_DATA_4}")
 
# if [ -n "${TRAIN_DATA:-}" ]; then
#     TRAIN_DATA_FILES=("${TRAIN_DATA}")
# else
#     TRAIN_DATA_FILES=("${TRAIN_DATA_1}" "${TRAIN_DATA_2}" "${TRAIN_DATA_3}" "${TRAIN_DATA_4}")
# fi

_train_data_csv=""
for fp in "${TRAIN_DATA_FILES[@]}"; do
    IFS=',' read -r -a _split_files <<< "${fp}"
    for one in "${_split_files[@]}"; do
        one="$(echo "${one}" | xargs)"
        if [ -z "${one}" ]; then
            continue
        fi
        if [ ! -f "${one}" ]; then
            echo "[ERROR] Training data not found at ${one}"
            echo "Please ensure all train dataset files exist, or set TRAIN_DATA explicitly."
            exit 1
        fi
        if [ -z "${_train_data_csv}" ]; then
            _train_data_csv="${one}"
        else
            _train_data_csv="${_train_data_csv},${one}"
        fi
    done
done
TRAIN_DATA="${_train_data_csv}"

if [ -z "${TRAIN_DATA}" ]; then
    echo "[ERROR] No valid training dataset paths resolved."
    exit 1
fi

# ============================================================
# CKPT args
# ============================================================
# HF_MODEL_PATH was already resolved above (used by the tool-parser auto-detect).
ROOT_DIR="/mnt/sn-007/dexterzhou"
MEGATRON_MODEL_PATH="${ROOT_DIR}/Model_Megatron"
MODEL=zai-org/GLM-5.1
MEGATRON_MODEL="${MEGATRON_MODEL_PATH}/${MODEL}"

CKPT_ARGS=(
    --hf-checkpoint "${HF_MODEL_PATH}"
    --ref-load "${MEGATRON_MODEL}"
    --load "${SAVE_DIR}"
    --save "${SAVE_DIR}"
    --save-interval 5
)

# ============================================================
# Rollout args (external rollout_buffer + generate_rollout)
# ============================================================
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
ROLLOUT_BUFFER_URL="${ROLLOUT_BUFFER_URL:-http://${MASTER_ADDR}:8889}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-64}"
N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-16}"

# 2026-05-29: default SLIME_SWE_AGENT_CONCURRENCY = full rollout batch
# (rollout_bsz × group_size = ROLLOUT_BATCH_SIZE × N_SAMPLES_PER_PROMPT) so
# every episode in a step is dispatched at once (kills the client-side wave
# tail that left the SGLang engines running ~4 reqs instead of saturated).
# Only safe because episodes are now spread one Ray actor per node
# (SLIME_SWE_AGENT_DISTRIBUTED=1, default ON in the generator); per-node
# subprocess load is therefore ~concurrency/num_nodes, NOT the full concurrency
# on the head node.  On small clusters cap per-node load explicitly with
# SLIME_SWE_AGENT_PER_ACTOR_CONCURRENCY.  Override the total by exporting
# SLIME_SWE_AGENT_CONCURRENCY before launch.
if [ -z "${SLIME_SWE_AGENT_CONCURRENCY:-}" ]; then
    export SLIME_SWE_AGENT_CONCURRENCY=$((ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT))
fi
export SLIME_SWE_AGENT_DISTRIBUTED="${SLIME_SWE_AGENT_DISTRIBUTED:-1}"
ROLLOUT_MAX_PROMPT_LEN="${ROLLOUT_MAX_PROMPT_LEN:-4160}"
# ============================================================
ROLLOUT_MAX_RESPONSE_LEN="${ROLLOUT_MAX_RESPONSE_LEN:-60000}"
NUM_STEPS_PER_ROLLOUT="${NUM_STEPS_PER_ROLLOUT:-1}"

# ============================================================
# SLIME_SGLANG_MAX_REQUEST_TOKENS — client-side prompt-length hard cap.
#
# 2026-05-25 import from ``_testbonus_entropy.sh``.  Closes the gap
# between slime's POLICY budget (4160 prompt + 40960 response = 45120
# tok) and SGLang's PHYSICAL context window (131072 tok).  Without
# this cap there's an 86k-token band where the episode is already
# over policy but is still hammering SGLang — long-prompt chunked-
# prefill (16K chunks × 30-90 s each = 60-270 s per request) can
# trip SGLang's 300 s scheduler watchdog → engine SIGQUIT → eval
# long-tail blocked for hours.
#
# Existing knobs (none of which actually cap the per-request size):
#   ROLLOUT_MAX_PROMPT_LEN (4160)         — initial prompt cap;
#                                           enforced PRE-rollout only.
#   VERL_MAX_TOOL_RESPONSE_CHARS (6000)   — char-level per-response
#                                           truncation; cumulative
#                                           growth is NOT bounded.
#   VERL_MAX_MODEL_LEN                    — soft "[BUDGET WARNING]"
#                                           injection only; ignorable.
#   --sglang-context-length (131072)      — SGLang server's PHYSICAL
#                                           ceiling, far above policy.
#   ROLLOUT_MAX_RESPONSE_LEN (40960)      — slime POST-MORTEM filter;
#                                           mask-zeros oversized
#                                           episodes after the fact.
#
# This new cap is enforced CLIENT-SIDE by ``agent_loop.py::
# _forward_generate_to_sglang`` on every outbound generate call:
# when prompt_ids crosses SLIME_SGLANG_MAX_REQUEST_TOKENS it raises
# ``prompt_exceeds_policy_budget`` and the episode terminates locally
# with reward=-1 + a distinct ``non_model_failure_reason``.  SGLang
# is never asked to process a doomed request.
#
# Default:  ROLLOUT_MAX_PROMPT_LEN + ROLLOUT_MAX_RESPONSE_LEN + 2048
#           = 4160 + 40960 + 2048 = 47168 tokens.
# The +2048 headroom covers chat-template per-turn overhead
# (system prompt re-injection, tools schema, special tokens) and the
# one-shot budget-warning user message.
#
# Override at cluster level:
#   SLIME_SGLANG_MAX_REQUEST_TOKENS=65536 ./script   # let episodes run longer
#   SLIME_SGLANG_MAX_REQUEST_TOKENS=0     ./script   # disable cap; fall back
#                                                    # to SGLang's 131072
#                                                    # ceiling (legacy
#                                                    # behaviour pre-fix)
# ============================================================
export SLIME_SGLANG_MAX_REQUEST_TOKENS="${SLIME_SGLANG_MAX_REQUEST_TOKENS:-$((ROLLOUT_MAX_PROMPT_LEN + ROLLOUT_MAX_RESPONSE_LEN + 2048))}"

# Realign the soft budget warning with the new hard ceiling so the
# model gets a "stop and submit" nudge BEFORE the policy kill fires.
# Without this realignment VERL_MAX_MODEL_LEN would stay at SGLang's
# 131072 physical ceiling → warning at 0.9 × 131072 = 117964 (way
# too late — the policy kill at ~47k fires long before the model
# ever sees the warning).
#
# After: warn at 0.9 × 47168 ≈ 42451 tokens → ~5k token grace until
# the hard kill, room for the model to wrap up and call ``submit``.
#
# Operator escape hatch: set VERL_MAX_MODEL_LEN_OVERRIDE (NOT
# VERL_MAX_MODEL_LEN — the latter is overwritten here unconditionally)
# to decouple the soft warning from the hard cap.
export VERL_MAX_MODEL_LEN="${VERL_MAX_MODEL_LEN_OVERRIDE:-${SLIME_SGLANG_MAX_REQUEST_TOKENS}}"

# ------------------------------------------------------------
# Train-time rollout sampling (verl `_w_penalty_scratch` parity).
#
# verl wrapper docstring lines 25-28:
#   "Tighter training rollout sampling: T=0.8, top_p=0.95
#    (canonical default is T=1.0, top_p=1.0; long-tail non-Latin tokens
#    are exponentially less likely under tighter sampling, complementing
#    the penalty channel)."
#
# Eval/validation continues to use the canonical verl values (T=0.7,
# top_p=0.8 — see EVAL_TEMPERATURE / EVAL_TOP_P just below).
# ------------------------------------------------------------
ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-0.8}"
ROLLOUT_TOP_P="${ROLLOUT_TOP_P:-0.95}"
# When NUM_STEPS_PER_ROLLOUT is set, slime computes
#   global_batch_size = rollout_batch_size * n_samples_per_prompt
#                       // num_steps_per_rollout
# (see ``slime/utils/arguments.py``).  We pass both ``--num-steps-per-rollout``
# and ``--global-batch-size`` below; slime asserts they match, which is the
# case as long as this expression matches the same formula.
# At defaults: 64 * 16 // 2 = 512  → 2 PG updates per rollout (near-on-policy).
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-$((ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT / NUM_STEPS_PER_ROLLOUT))}"
# GLM-5.1 eval sampling — per deployment recipe: T=0.7, top_p=0.95.
EVAL_TOP_P="${EVAL_TOP_P:-0.95}"
EVAL_TEMPERATURE="${EVAL_TEMPERATURE:-0.7}"

ROLLOUT_ARGS=(
    # Rollout buffer HTTP generator; task routing is handled by
    # rollout_buffer's TASK_TYPE discovery on the buffer side.
    --rollout-function-path slime_plugins.rollout_buffer.rollout_buffer_example.generate_rollout
    --rollout-task-type swe_agent_ags
    --rollout-buffer-url "${ROLLOUT_BUFFER_URL}"
    # Rollout orchestration mode (sync/async refactor).  'sync' (default,
    # colocate semantics): every step is a fresh, fully-produced, on-policy
    # batch — per-step buffer reset, num_repeat backfill + fresh-instance
    # substitution to keep the batch size exact, no cross-step carryover, and
    # a bounded stall timeout instead of the old retry=-1 infinite poll.
    # Override: SWE_AGENT_ROLLOUT_MODE=async ./script
    --swe-agent-rollout-mode "${SWE_AGENT_ROLLOUT_MODE:-sync}"
    --swe-agent-max-backfill-attempts "${SWE_AGENT_MAX_BACKFILL_ATTEMPTS:-1}"
    --swe-agent-max-staleness "${SWE_AGENT_MAX_STALENESS:--1}"
    # ------------------------------------------------------------
    # Verl-aligned wandb metrics for SWE-Agent rollout / eval.
    #
    # Slime's default ``compute_metrics_from_samples`` only logs
    # ``rollout/response_len/{mean,max,min}``, ``repetition_frac`` and
    # ``truncated_ratio`` — it skips most of the signals verl exposes
    # via ``compute_data_metrics`` (prompt_length, aborted_ratio,
    # num_turns, tool_call_counts, mask_zeroed/*, ...).  Many of those
    # values are already attached to ``sample.metadata`` by
    # ``agent_loop.run_single_episode`` but were never surfaced.
    #
    # The custom log functions below replicate slime's defaults *and*
    # emit the verl-parity block (see
    # ``slime_plugins/rollout_buffer/generator/swe_agent/wandb_metrics.py``).
    --custom-rollout-log-function-path slime_plugins.rollout_buffer.generator.swe_agent.wandb_metrics.log_rollout_data
    --custom-eval-rollout-log-function-path slime_plugins.rollout_buffer.generator.swe_agent.wandb_metrics.log_eval_rollout_data
    --disable-rollout-global-dataset
    --prompt-data "${TRAIN_DATA}"
    --input-key prompt
    --label-key label
    --num-rollout 2000
    --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
    --rollout-max-prompt-len "${ROLLOUT_MAX_PROMPT_LEN}"
    --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN}"
    # verl `_w_penalty_scratch` parity: train rollout uses T=0.8 / top_p=0.95.
    --rollout-temperature "${ROLLOUT_TEMPERATURE}"
    --rollout-top-p "${ROLLOUT_TOP_P}"
    --rollout-shuffle
    --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT}"
    --num-steps-per-rollout "${NUM_STEPS_PER_ROLLOUT}"
    --global-batch-size "${GLOBAL_BATCH_SIZE}"
    --use-dynamic-global-batch-size
    --use-dynamic-batch-size
    # ============================================================
    # 2026-05-10 (THIRD revision: 32768 → 16384 → 8192)
    # ------------------------------------------------------------
    # The 2026-05-10 14:55 run still OOM-ed inside
    # ``compute_entropy_from_logits → vocab_parallel_logits - logits_max``
    # at micro-batch boundary, allocating only 296 MiB but with
    # PyTorch already at 118.49 / 140 GiB.  Forensics:
    #
    #   1. ``slime/backends/megatron_utils/loss.py:656`` calls
    #      ``get_log_probs_and_entropy(..., with_entropy=True)``
    #      UNCONDITIONALLY — even with ``--entropy-coef 0.0003``
    #      (effectively zero), entropy is still computed AND saved
    #      for backward.
    #   2. ``_VocabParallelEntropy.forward`` saves THREE chunk-sized
    #      fp32 tensors per chunk via ``ctx.save_for_backward(...)``.
    #      For an entire micro-batch this aggregates to
    #          ``max_tokens_per_gpu × vocab × 4 B × 3 / CP``
    #          = 16 384 × 152 064 × 4 × 3 / 2 = 14.3 GiB.
    #   3. Megatron PP=4 1F1B keeps 4 micro-batches in flight, so
    #      saved tensors alone = 4 × 14.3 = 57 GiB BEFORE any
    #      forward activations / weights / grads / KV-cache residue.
    #   4. Adding weights+grads (~10 GiB) + 1F1B activations (~30 GiB)
    #      + sglang KV residue (~8 GiB observed) = ~105 GiB matches
    #      the OOM exactly.
    #
    # Halving ``max_tokens_per_gpu`` to 8192 cuts the entropy
    # save_for_backward total in half (28 GiB instead of 57 GiB),
    # which is the ONLY knob that actually moves the needle here:
    #
    # * ``--log-probs-chunk-size`` does NOT help — the per-chunk
    #   tensor is smaller but you also iterate over twice as many
    #   chunks, so the total ``save_for_backward`` footprint per
    #   micro-batch is identical (the underlying ``softmax_logits``
    #   covers the WHOLE micro-batch's logit positions either way).
    # * ``--entropy-coef 0`` was previously a no-op for memory (the
    #   loss line short-circuited on the multiplier but the forward
    #   path still ran).  As of the 2026-05-10 patch in
    #   ``slime/backends/megatron_utils/loss.py:policy_loss_function``,
    #   ``ENTROPY_COEF=0.0`` (the new default in this script) ALSO
    #   skips ``with_entropy=True`` entirely, freeing the full ~57 GiB
    #   of entropy ``save_for_backward``.  This is what allows us to
    #   actually fit the run on H200 140 GiB; halving ``MAX_TOKENS_
    #   PER_GPU`` alone would have left only ~80 GiB for the training
    #   step, still very tight.  The two changes are intentionally
    #   stacked.
    #
    # Wall-clock cost: ~2× more micro-batches per PG update.  At
    # ~15 min per PG update (rollout 0 first run) this means
    # ~30 min/PG update, still well inside the rollout cadence
    # (rollout takes ~2 h; train phase remains trainer-bottlenecked
    # but that is fine).
    #
    # ── 2026-05-16 update: dropped from 8192 → 4096 ──
    # 2026-05-16 07:27 run hit a hard CUDA OOM on PP last-stage rank 31
    # (GPU 7) inside ``compute_entropy_from_logits → vocab_parallel_logits
    # - logits_max`` during ``actor_train`` of rollout 0:
    #     Tried to allocate 294.00 MiB. GPU 7 ... 463.12 MiB free.
    #     PyTorch allocated 121.16 GiB / 139.80 GiB total.
    #
    # Forensics on rollout 0's sample-length distribution:
    #     response_length_non_aborted/mean = 26 037
    #     response_length_non_aborted/max  = 73 856  (= hard_cap)
    #     response_length/clip_ratio       =  0.0117 (12 samples at cap)
    #     prompt_length/max                =  2 162
    # Worst-case single-sample token count = 73 856 + 2 162 ≈ 76 K.
    # ``--use-dynamic-batch-size`` cannot split a single sample across
    # micro-batches (slime/utils/data.py:355-366), so a 76 K-token
    # sample lands ALONE in its own micro-batch.  With CP=2 splitting
    # the seq dim, the per-CP-rank micro-batch is ~38 K tokens and the
    # PP-last-stage fp32 logits buffer for that micro-batch is
    #     38 K × vocab=152 064 × 4 B = ~23 GiB
    # exactly matching the repeated 12-23 GiB allocations the
    # TorchMemorySaver log spammed for >2 minutes before the hard OOM.
    # PP=4 1F1B holds up to 4 such buffers in flight; even in the
    # single-long-sample case the steady-state budget on PP last
    # stage exceeded 100 GiB.
    #
    # Halving max_tokens_per_gpu (8192 → 4096):
    #   * shrinks every "average-length" micro-batch's logits buffer
    #     from ~5 GiB to ~2.5 GiB per in-flight 1F1B slot;
    #   * the 4 in-flight steady-state total drops from ~20 GiB to
    #     ~10 GiB, recovering the ~10 GiB of headroom the entropy
    #     forward needs;
    #   * the 76 K outlier still lands alone in its own micro-batch
    #     (max_tokens cannot bound a single sample), but with 3
    #     other micro-batches overlapping it on PP last stage in
    #     1F1B steady state, the 23 GiB tensor now fits the
    #     remaining ~110 GiB budget after weights + grads +
    #     activations + KV residue.
    # Cost: 2× more micro-batches per PG update. At ~15-30 min per
    # PG update (rollout 0 first run on the 8K config), train phase
    # is still bounded by rollout (~70 min target) so the extra
    # micro-batches do not push the cadence past acceptable.
    #
    # ── 2026-05-16 second update: dropped from 4096 → 2048 ──
    # 2026-05-16 12:47 run STILL OOM-ed in actor_train rollout 0 even
    # with max_tokens=4096 (train_20260516_094119_12747.log:9422):
    #     Tried to allocate 298.00 MiB. GPU 5 ... 333.12 MiB free.
    #     PyTorch allocated 119.74 GiB / 139.80 GiB total.
    #     SGLang residue 7.99 GiB, non-PyTorch 10.8 GiB.
    # The 2026-05-16 first-pass comment above ("with no other micro-
    # batch overlapping it") was *wrong*: PP=4 1F1B keeps 4 micro-
    # batches in flight on every stage (Megatron schedules.py
    # forward_backward_pipelining_with_interleaving), so even when
    # the long-sample MB is in BACKWARD on PP last stage (peak
    # 46 GiB = 23 GiB saved fwd logits + 23 GiB grad_logits), 3
    # OTHER micro-batches are concurrently in FORWARD on the same
    # stage holding their own logits buffers.
    #
    # At max_tokens=4096:
    #   * the 3 "other" in-flight MBs each carry up to 4096-token
    #     fp32 logits = 1.25 GiB each on PP last stage
    #   * 3 × 1.25 = 3.75 GiB overhead on top of the long-sample's
    #     46 GiB during backward
    #   * combined with weights+grads (13 GiB), activations (~30 GiB
    #     across PP-last layers), SGLang residue (8 GiB), CUDA ctx
    #     (11 GiB) the steady-state peaked at ~119 GiB (the OOM #).
    #
    # Halving max_tokens_per_gpu (4096 → 2048):
    #   * the 3 "other" in-flight MBs shrink to 0.625 GiB fp32 logits
    #     each on PP last stage → 3 × 0.625 = 1.88 GiB total
    #   * saves ~1.9 GiB at the long-sample-backward overlap moment
    #   * the 76 K outlier itself is unchanged (still 23 GiB; it
    #     still lands alone in its own MB regardless of cap)
    #   * the savings stack with the SGLang mem_fraction 0.65→0.55
    #     drop (~2-3 GiB more headroom from smaller KV pool +
    #     smaller cuda-graph residue) for a combined ~4-5 GiB
    #     trainer-side headroom — comfortably past the 333 MiB
    #     shortfall observed at the OOM.
    #
    # Cost compared to 4096: 2× more micro-batches per PG update
    # (~4× total vs the original 8192).  Rollout 0 first-train
    # PG update at max_tokens=4096 was projected ~30 min;
    # max_tokens=2048 will land at ~60 min/PG update, ≈ 2 PG
    # updates per rollout (NUM_STEPS_PER_ROLLOUT=2) × 60 min =
    # 2 h training per rollout vs 4-h rollout cadence — still
    # rollout-bound, so OK.
    #
    # Operator overrides:
    #   * ``MAX_TOKENS_PER_GPU=4096`` to try the previous default
    #     (only do this AFTER capping ROLLOUT_MAX_RESPONSE_LEN
    #     to ≤49152 so the 76 K outlier disappears).
    #   * ``MAX_TOKENS_PER_GPU=8192`` to restore the original value
    #     (REQUIRES dataset re-filter to drop samples above ~50 K
    #     cumulative tokens, OR ROLLOUT_MAX_RESPONSE_LEN cap).
    #   * ``MAX_TOKENS_PER_GPU=1024`` further escalation if 2 K
    #     STILL OOMs (would imply structural memory pressure
    #     unrelated to dynamic-batch packing — investigate
    #     entropy / optimizer / KV residue separately).
    # ============================================================
    # GLM-5.1 744B-A40B under PP=16 + CP=4 + full-recompute is OK at 16k
    # tokens/gpu per the RL-singlestep settings; the qwen3-30B-A3B
    # forensics block above is preserved for reference only — the GLM-5
    # topology has very different memory accounting (PP fanout × 4, CP
    # fanout × 2, vocab 154880 vs 152064).  Override down if OOMs reappear.
    --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-16000}"
    # ============================================================
    # LOG-PROB MEMORY: required for long swe-agent trajectories
    # ============================================================
    # ``compute_log_probs(logits.clone(), tokens, tp_group)`` in
    # ``slime/utils/ppo_utils.py:672`` materialises a *full copy* of
    # ``logits`` of shape ``[micro_batch_tokens, vocab_size]``.
    # For Qwen3-Coder-30B (vocab=152064, bf16, TP=1, no SP) that is
    # ``micro_batch_tokens × 304 KiB``. SWE-Agent regularly produces
    # single trajectories of >100k tokens (we saw
    # ``response_length_non_aborted/max=117295`` on 2026-05-09); the
    # dynamic-batch first-fit in ``slime/utils/data.py:355-366``
    # CANNOT split a sample whose own length already exceeds
    # ``max_tokens_per_gpu``, so the whole 117k-token sample lands
    # in one micro-batch and the ``logits.clone()`` tries to
    # allocate ~71 GiB on a 140 GiB H200, OOM-ing the actor.
    #
    # ``--log-probs-chunk-size 1024`` switches the codepath to the
    # chunked branch (``ppo_utils.py:656-670``): we slice the logits
    # along the sequence dim into 1024-token chunks, clone +
    # cross-entropy each chunk, then concat. Peak memory drops by
    # ~100x at the cost of a small Python overhead per chunk —
    # exactly how every other heavy-context slime script handles
    # it (e.g. ``run-glm5-744B-A40B.sh:77``,
    # ``run-glm5.1-744B-A40B-RL-singlestep.sh:359``).
    #
    # Tuning knobs:
    #   * lower ``--log-probs-chunk-size`` if you see OOM in the
    #     entropy branch (entropy is ~2x logits memory because of
    #     the softmax intermediate);
    #   * raise it if you see the chunked loop dominating step time
    #     in the wandb ``timer/`` block.
    #
    # NOTE: this is independent of ``--max-tokens-per-gpu`` and
    # ``--log-probs-max-tokens-per-gpu`` — those control how many
    # samples share a micro-batch; ``--log-probs-chunk-size``
    # controls how the logits *within* one micro-batch are sliced
    # for the cross-entropy/entropy reduction.
    #
    # 2026-05-10: dropped from 1024 → 512.  The 2026-05-10 10:09
    # OOM landed inside ``compute_entropy_from_logits(logits_chunk
    # .clone())`` trying to allocate exactly 594 MiB
    # (= 1024 tokens × 152064 vocab × 4 B), and the GPU had only
    # 1.15 GiB free at that moment.  Halving the chunk drops the
    # clone allocation to ~297 MiB and gives the entropy softmax
    # intermediate enough room to fit alongside the parent logits
    # tensor and the in-flight grad accumulators.
    # ============================================================
    # GLM-5.1: 1024 matches the RL-singlestep choice; CP=4 already
    # shrinks per-rank chunked logits by 4× vs the qwen3 baseline, so
    # 512 (qwen3 default) is unnecessarily granular here.
    --log-probs-chunk-size "${LOG_PROBS_CHUNK_SIZE:-1024}"
    --balance-data
    # Trajectory JSONL: slime/ray/rollout.py schedules async write by default
    # (tokenizer decode + json.dumps in a daemon thread) so this path does not
    # block ``generate`` while the driver runs actor update.  Pass
    # ``--save-debug-rollout-data-sync`` only if you need synchronous dumps.
    --save-debug-rollout-data "${SAVE_DIR}/trajectories/rollout_{rollout_id}.jsonl"
    # Retry fetching trajectories until we collect enough samples (SWE-Agent
    # episodes can take 10-30min each; being patient avoids starving the
    # training loop on transient AGS failures).
    --fetch-trajectory-retry-times -1
    # ------------------------------------------------------------
    # Off-policy correction strategy.
    #
    # Previously: ``--keep-old-actor`` (default ``update_weights_interval=1``).
    # That keeps three CPU pinned-memory copies of the actor weights
    # (actor / rollout_actor / old_actor) and, on every ``update_weights``,
    # rebuilds the queue (rollout_actor → old_actor, actor → rollout_actor)
    # — i.e. one full ~30B-param GPU→CPU pinned D2H **right after** the
    # CUDA IPC bucket push to colocated SGLang engines.  On Qwen3-Coder-
    # 30B-A3B-Instruct + ``--colocate`` + ``--rollout-num-gpus-per-engine 8``
    # this races with the (cross-process) IPC consumer close in SGLang and
    # all 32 ``MegatronTrainRayActor`` ranks segfault inside
    # ``cuMemcpyDtoHAsync_v2`` (see comment in
    # ``slime/utils/tensor_backper.py:_TensorBackuperNormal.backup``
    # and ``slime/backends/megatron_utils/actor.py:update_weights``).
    #
    # We now use ``--use-rollout-logprobs`` instead, which:
    #   * is mathematically more correct for off-policy PG: the PPO ratio
    #     denominator becomes π_β (the actual rollout sampling distribution
    #     produced by SGLang), not π_θ_old (the recomputed one).
    #     ratio = π_θ / π_β — exact off-policy importance weight.
    #   * does *not* require the actor.py:591 "model queue" rebuild, so the
    #     IPC-bucket → D2H race window is eliminated.
    #   * is safe to combine with our --advantage-estimator gspo (GSPO uses
    #     the same `old_log_probs` switch at loss.py:644).
    #
    # NOTE: ``--use-rollout-logprobs`` and ``--use-tis`` are mutually
    # exclusive (slime/utils/arguments.py:1783): both target the same
    # train↔infer mismatch.  TIS keeps π_θ_old in the denominator and
    # multiplies an extra (π_θ_old / π_β) clip on top of the PG loss;
    # rollout-logprobs puts π_β directly in the denominator instead.
    #
    # ── 2026-05-25: this ``_grpo.sh`` variant switches to TIS ──
    # GRPO advantage estimator is more sensitive to off-policy bias than
    # GSPO (sequence-mean importance ratio absorbs more drift than the
    # token-mean Dr.GRPO formulation).  TIS gives us a closed-form
    # train↔infer mismatch correction that we can additionally clip via
    # ``--custom-tis-function-path``, which is the channel that gates
    # the gradient on heavy-tail π_θ_old / π_β ratios.
    #
    # ``--use-rollout-logprobs`` is therefore COMMENTED OUT below
    # (mutually exclusive with TIS) and ``--use-tis`` + supporting
    # flags are added in the GRPO_ARGS block further down.  Note that
    # disabling rollout-logprobs re-introduces the keep-old-actor
    # pinned-memory + ``update_weights`` queue rebuild cost (see the
    # actor.py:591 comment above), but TIS still keeps the standard
    # π_θ_old denominator, so we accept that cost as the price of the
    # more correct GRPO mismatch correction.
    # ------------------------------------------------------------
    # --use-rollout-logprobs        # disabled: mutually exclusive with --use-tis (see GRPO_ARGS)
    # ------------------------------------------------------------
    # ROUTING (v0.3.0 migration): the self-hosted SlimeRouter was removed
    # upstream (slime/router/ deleted). slime now always uses sglang_router
    # (zhuzilin/sgl-router, sglang-router>=0.2.3). The PD ``/generate`` path
    # in slime/ray/rollout.py launches sglang_router with
    # ``disable_circuit_breaker=True`` + ``disable_health_check=True`` and
    # honours ``--sglang-router-request-timeout-secs`` below. ``--use-slime-router``
    # is intentionally dropped (it is now a no-op that only logs a deprecation
    # warning and is forced False in slime_validate_args).
    # ============================================================
    # SGLANG-ROUTER HTTP TIMEOUT — must exceed agent/swe-agent budgets
    # ============================================================
    # 2026-05-11: train log filled with
    #     httpx.ReadTimeout
    #     File ".../slime/router/router.py", line 465, in _forward_to_worker
    #         response = await self.client.send(req, stream=True)
    # immediately followed on the SGLang side by
    #     [http_server] Error: Request is disconnected from the
    #     client side (type 3). Abort request obj.rid='...'
    # — i.e. slime-router closed the TCP socket while SGLang was
    # still producing the response, so SGLang aborted that rid.
    #
    # ── Why the defaults bite this script specifically ────────────
    # ``slime/router/router.py:124-139`` defaults
    # ``ts = slime_router_timeout (300s)`` and
    # ``read_ts = ts`` whenever ``--use-rollout-routing-replay`` is
    # OFF (which is exactly our case — see the big ROUTING-REPLAY
    # block below). Meanwhile:
    #
    #   * yaml ``proxy_config.timeout = 7200`` (
    #     ``swebench.fc.128k.yaml``) is the swe-agent → router
    #     deadline used by ``_forward_generate_to_sglang``
    #     (``agent_loop.py:889``).
    #   * yaml ``sandbox_config.swe_agent_timeout = 7200`` is the
    #     SWE-Agent subprocess wall-clock cap.
    #
    # So the link looks like
    #     swe-agent (7200s) → slime-router (300s default!)
    #                       → SGLang /generate (no limit)
    # and the middle hop is the structural bottleneck.
    #
    # ── Why TTFB easily exceeds 300s here ────────────────────────
    # SWE-Agent calls SGLang's native ``/generate`` *non-streaming*
    # (``agent_loop._forward_generate_to_sglang`` posts JSON and
    # does ``await resp.json()``; no ``stream: true``). SGLang only
    # flushes response headers after the whole generation finishes.
    # At 128k context + concurrency=256 we routinely see late-turn
    # generations of 20-60k tokens at ~94 tok/s/seq (1024 trajs ÷
    # ~10 concurrent SGLang slots), i.e. 200-700s per turn. That
    # blows past the 300s read deadline → ReadTimeout on the
    # router side → SGLang sees ``client disconnect`` → Abort.
    #
    # ── Chosen values ────────────────────────────────────────────
    # Aim: router timeouts ≥ both the agent → router deadline AND
    # the worst-case SGLang generation time. We pad ~2× over
    # swe_agent_timeout to swallow scheduling jitter from very
    # large batches without cascading aborts.
    #
    #     --slime-router-timeout      600   s    (connect/write/pool)
    #     --slime-router-read-timeout 14400 s    (read response; ≥ 2× swe_agent_timeout)
    #
    # Keep ``read_timeout >= 2 × swe_agent_timeout`` when raising yaml caps.
    #
    # sglang_router exposes a single per-request deadline
    # (``--sglang-router-request-timeout-secs`` -> RouterArgs.request_timeout_secs,
    # consumed in slime/ray/rollout.py). Keep it >= 2x swe_agent_timeout (7200s)
    # so 20-60k-token late-turn generations at ~94 tok/s/seq do not trip a
    # router-side timeout -> SGLang client-disconnect -> Abort cascade.
    # ============================================================
    --sglang-router-request-timeout-secs 14400
    # ============================================================
    # ROUTING-REPLAY: DISABLED for swe-agent rollout-buffer path
    # ============================================================
    # --use-rollout-routing-replay
    #
    # ── Why this is the *only* routing flag we touch here ───────
    # In ``slime/utils/arguments.py:1919-1920`` setting
    # ``--use-rollout-routing-replay`` automatically sets
    # ``args.use_routing_replay = True`` and in
    # ``slime/backends/sglang_utils/sglang_engine.py:627-628`` it
    # also flips on the SGLang server's
    # ``enable_return_routed_experts``. So commenting out this
    # one flag is sufficient — there is no separate
    # ``--use-routing-replay`` / ``--enable-return-routed-experts``
    # to chase down in this script.
    #
    # ── Why it's disabled (failure mode if re-enabled today) ────
    # Routing replay requires every Sample to carry a
    # ``rollout_routed_experts`` ndarray of shape
    # ``(len(tokens) - 1, num_layers, topk)`` populated from
    # SGLang's ``meta_info.routed_experts``. The native
    # ``slime/rollout/sglang_rollout.py`` path does this in-process
    # (lines 208-216) because slime itself owns the ``/generate``
    # call. The swe-agent rollout-buffer path is structurally
    # different: ``agent_loop._token_native_interaction_loop``
    # makes the real ``/generate`` call (line 1067) and currently
    # *discards* the rest of ``meta_info``. Every Sample ends up
    # with ``sample.rollout_routed_experts = None``, and
    # ``MegatronTrainRayActor.fill_routing_replay`` (actor.py:317-321)
    # then raises:
    #     ValueError: rollout_routed_experts is required in
    #     rollout_data when use_rollout_routing_replay is set.
    # on the very first training step.
    #
    # ── How to re-enable end-to-end (full migration checklist) ──
    # If you decide the routing-replay benefit (R3 in
    # ``data_analysis/moe_aux_loss_and_router_replay.md``) is worth
    # the cost on this swe-agent setup, *all four* of the following
    # changes are required — partially landing them will silently
    # train on wrong / partial routing and is worse than the
    # current OFF state.
    #
    #   (1) Plumb the request flag end-to-end.
    #       In ``slime_plugins/rollout_buffer/generator/swe_agent/
    #       agent_loop.py``:
    #         * ``_forward_generate_to_sglang`` — add a
    #           ``return_routed_experts: bool`` parameter and put it
    #           into ``payload`` next to ``return_logprob``;
    #         * ``_token_native_interaction_loop`` — accept a
    #           ``return_routed_experts`` kwarg, pass it down on
    #           every ``/generate`` call;
    #         * top-level ``run_single_episode`` — read
    #           ``args.use_rollout_routing_replay`` from runtime
    #           config (currently not propagated; see
    #           ``swe_agent/config/runtime_config.py``) and forward
    #           it into the loop.
    #
    #   (2) Capture & accumulate routed_experts in the agent loop.
    #       Each ``/generate`` response now carries
    #       ``meta_info["routed_experts"]`` (base64-encoded int32
    #       of shape ``(input_len + output_len - 1, num_layers,
    #       topk)``). SGLang's prefill recomputes the *full*
    #       sequence routing on every turn, so it is enough to
    #       keep only the LAST turn's payload — that one already
    #       covers ``len(final_tokens) - 1``.
    #       Append ``out["routed_experts_b64"] = <last b64>`` and
    #       ``out["routed_experts_meta"] = {"num_layers": L,
    #       "topk": K, "rows_expected": len(out["response_ids"]) +
    #       len(out["initial_prompt_ids"]) - 1}`` so the slime
    #       side can sanity-check shape before reshape.
    #
    #   (3) Plumb through buffer → trainer.
    #       Currently ``rollout_buffer_example.py:218,292`` posts
    #       JSON over HTTP to / from ``rollout-buffer``. A typical
    #       SWE-Agent batch (1024 samples × 32k tokens × 48 layers
    #       × 8 topk × 4 bytes) is ~50 GB; the worst-case
    #       (117k tokens / sample) is ~180 GB. JSON-HTTP through
    #       ``aiohttp`` cannot carry that — you MUST add a
    #       Ray-plasma side-channel:
    #         * generator side: ``ray.put(np.frombuffer(b64,
    #           dtype=int32).reshape(...))`` and put the
    #           ObjectRef hex into the buffer record instead of
    #           the b64 string;
    #         * ``rollout_buffer_example._build_sample_token_native``:
    #           ``ray.get`` the ref and assign to
    #           ``sample.rollout_routed_experts``.
    #       Without this side-channel the buffer process will OOM
    #       (or get throttled by the HTTP body size limit) on
    #       step 1.
    #
    #   (4) Fix multi-turn re-tokenisation drift.
    #       ``actor.fill_routing_replay`` asserts per sample
    #       ``a.shape[0] == b.shape[0] - 1`` where ``a`` is the
    #       routing tensor and ``b`` is ``sample.tokens``. The
    #       swe-agent token-native pipeline currently re-tokenises
    #       each turn's ``messages`` to build the next prompt
    #       (``rl_native_patch.py``). Any chat-template / tool-
    #       message boundary mismatch makes the token sequence
    #       SGLang prefilled DIFFER from what the subprocess
    #       hands back as ``response_ids`` (we already see this
    #       indirectly as ``token_native_socket_recv_timeout``
    #       blowups under long contexts). Two acceptable fixes:
    #         (a) Make ``rl_native_patch`` keep concatenating
    #             token ids only (never re-tokenise messages) so
    #             that ``response_ids`` is byte-for-byte what
    #             SGLang saw, OR
    #         (b) Re-tokenise once at episode end and verify
    #             ``len(routed_experts) == len(final_tokens) - 1``;
    #             on mismatch, set
    #             ``sample.rollout_routed_experts = None`` AND
    #             zero ``sample.loss_mask`` so the trainer-side
    #             ``actor._get_rollout_data`` defensive guard
    #             (which substitutes zeros for None entries) does
    #             not poison the gradient.
    #
    #   Optional but recommended: enable a CI integration test
    #   ``tests/plugin_contracts/test_*routing_replay*.py`` that
    #   runs swe-agent on 2 instances with
    #   ``--use-rollout-routing-replay`` set and asserts the
    #   per-sample shape contract holds before merging any of the
    #   above.
    #
    # ── Side effects of leaving this disabled ───────────────────
    # SGLang's ``enable_return_routed_experts`` is gated on this
    # flag (``slime/backends/sglang_utils/sglang_engine.py:627``),
    # so disabling here also removes the corresponding decode-time
    # overhead in SGLang. The slime router's special routing branch
    # at ``slime/router/router.py:131`` is also bypassed. No other
    # functional regression — training falls back to recomputing
    # routing on the train forward, which is what most slime users
    # do today.
    # ============================================================
    # ``glm5`` selects the GLM-5 multi-turn loss-mask generator
    # (slime/utils/mask_utils.gen_multi_turn_loss_mask_glm5).  This
    # path respects GLM-5's chat template (``<|system|> / <|user|> /
    # <|assistant|><think>...</think>`` and tool_call XML syntax) and
    # is the supported choice for any GLM-5/GLM-4.7-family RL run.
    # See slime/utils/mask_utils.py for the full template-aware logic.
    --loss-mask-type glm5
)

EVAL_ARGS=(
    # Interval counts train.py rollout iterations (each ends with one
    # ``update_weights`` to rollout engines).  Override: EVAL_INTERVAL=50 ./script
    --eval-interval "${EVAL_INTERVAL}"
    --eval-prompt-data swe_agent_test "${TEST_DATA}"
    --n-samples-per-eval-prompt 1
    --eval-max-prompt-len "${ROLLOUT_MAX_PROMPT_LEN}"
    --eval-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN}"
    --eval-top-p "${EVAL_TOP_P}"
    --eval-temperature "${EVAL_TEMPERATURE}"
)
if [ "${SKIP_EVAL_BEFORE_TRAIN}" = "1" ]; then
    EVAL_ARGS+=(--skip-eval-before-train)
fi

# ============================================================
# Training perf / GRPO / optimizer (GLM-5.1 744B-A40B)
# ============================================================
# Aligned with ``scripts/run-glm5.1-744B-A40B-RL-singlestep.sh`` PERF block:
#   TP=1, PP=16, CP=4, EP=8, ETP=1, VPP=5
#
# Topology on 512 train GPUs (64 nodes × 8):
#     world = TP * PP * CP * DP_attn   →   DP_attn = 512 / (1*16*4)     = 8
#     ETP * EP * PP                     →   DP_moe  = 512 / (1*8*16)    = 4
#     layers = 78 + emb + lm_head = 80  =   PP(16) × VPP(5) × 1 layer
#
# CP=4 splits the sequence dimension across four ranks; combined with
# slime's ``--allgather-cp`` (set in MODEL_ARGS by glm5-744B-A40B.sh)
# this lets the long swe-agent trajectories (up to hard_cap≈49k tokens
# after the prompt + max-response budget) flow without the per-rank
# fp32 logits buffer blowing past H200 memory.
#
# Override knobs (kept for emergency retuning — do NOT change defaults
# unless you also re-shard the Megatron checkpoint):
#   MEGATRON_TP=1   MEGATRON_PP=16  MEGATRON_CP=4   MEGATRON_EP=8
#   MEGATRON_ETP=1  MEGATRON_VPP=5
# Sequence parallel requires TP>1 — auto-disabled when MEGATRON_TP=1.
# ============================================================
MEGATRON_TP="${MEGATRON_TP:-1}"
MEGATRON_PP="${MEGATRON_PP:-16}"
MEGATRON_CP="${MEGATRON_CP:-4}"
MEGATRON_EP="${MEGATRON_EP:-8}"
MEGATRON_ETP="${MEGATRON_ETP:-1}"
MEGATRON_VPP="${MEGATRON_VPP:-5}"

# Cheap topology sanity check — fail fast (before allocating GPUs) if the
# user picked a CP/EP combo that violates EP <= DP_attn on the canonical
# 512-GPU layout.  Skipped when WORLD_SIZE is unknown.
_world="${SLIME_TRAIN_WORLD_SIZE:-512}"
_tpcp=$(( MEGATRON_TP * MEGATRON_PP * MEGATRON_CP ))
if (( _world % _tpcp != 0 )); then
    echo "[slime-sweagent][FATAL] world=${_world} not divisible by TP*PP*CP=${_tpcp}" >&2
    exit 1
fi
_dp=$(( _world / _tpcp ))
# NOTE: with --expert-tensor-parallel-size > 1 this constraint is the
# MoE-side DP (DP_moe = world / (ETP * EP * PP)) not the attention-side
# DP. With ETP=1 (current default) the two coincide for EP partition
# purposes — slime's sanity check is therefore conservative.
if (( MEGATRON_EP > _dp )); then
    echo "[slime-sweagent][FATAL] EP=${MEGATRON_EP} > DP=${_dp} (world=${_world}, TP*PP*CP=${_tpcp})." \
         "Reduce MEGATRON_EP or lower MEGATRON_CP." >&2
    exit 1
fi

# ------------------------------------------------------------
# Megatron requires:  global_batch_size % (micro_batch_size * data_parallel) == 0
# (see ConstantNumMicroBatchesCalculator in
#  Megatron-LM/megatron/core/num_microbatches_calculator.py).
# slime fixes ``args.global_batch_size = ROLLOUT_BATCH_SIZE *
# N_SAMPLES_PER_PROMPT // NUM_STEPS_PER_ROLLOUT`` (utils/arguments.py
# :2080), and uses ``MICRO_BATCH_SIZE=1`` by default (utils/arguments.py
# :618; we never override it here).  So the constraint reduces to:
#   (RBS * NSP / NSPR)  %  DP  ==  0
# Catch the violation here (cheap) instead of crashing 1+ minute deep
# inside MegatronTrainRayActor.init() with a stack trace that takes the
# whole 384-GPU cluster down.
#
# History: 2026-05-28 a 384-GPU run with MEGATRON_CP=2 (DP=12), default
# RBS=64 / NSP=16 / NSPR=1 produced GBS=1024 which is NOT divisible by
# DP=12 -> assert fired in Megatron init.  Fix: use a RBS such that
# RBS*NSP/NSPR is a multiple of DP (e.g. RBS=48 -> GBS=768 = 64*DP at
# DP=12, also divisible by DP=8 on the 64-node canonical layout, so it
# survives both cluster sizes).
# ------------------------------------------------------------
_gbs_pre=$(( ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT / NUM_STEPS_PER_ROLLOUT ))
_mbs=1  # mirrors slime/utils/arguments.py:618 default; do NOT change.
if (( _gbs_pre % (_mbs * _dp) != 0 )); then
    echo "[slime-sweagent][FATAL] GBS=${_gbs_pre} (= RBS=${ROLLOUT_BATCH_SIZE} * NSP=${N_SAMPLES_PER_PROMPT} / NSPR=${NUM_STEPS_PER_ROLLOUT})" \
         "is not divisible by MBS=${_mbs} * DP=${_dp} (world=${_world}, TP*PP*CP=${_tpcp})." \
         "Adjust ROLLOUT_BATCH_SIZE so RBS*NSP/NSPR is a multiple of ${_dp}." >&2
    exit 1
fi
unset _gbs_pre _mbs

# ------------------------------------------------------------
# ``--train-memory-margin-bytes`` (slime → ``torch_memory_saver.memory_margin_bytes``)
#
# With ``--colocate``, slime defaults ``--offload-train`` on; Megatron actor init
# then forwards this value to torch_memory_saver (see
# ``slime/backends/megatron_utils/actor.py``).  The **CLI default** in
# ``slime/utils/arguments.py`` is 1 GiB (``1024**3``).
#
# A **large** margin reserves more headroom for the saver but **shrinks** the
# effective VRAM budget for forward/loss peaks.  On long-context + colocate
# runs that repeatedly brush that boundary, you can see "soft" pressure,
# allocator/cache churn, and slower actor updates.  We pin **256 MiB** here to
# match ``scripts/run-gpt-oss-20B.sh`` (``268435456``).  If transient train OOMs
# appear, raise margin (e.g. ``536870912`` for 512 MiB) via env override.
#
#   TRAIN_MEMORY_MARGIN_BYTES=536870912 ./run-sweagent-qwen3-30B-A3B.sh
#
# 2026-05-29 (OOM fix): raised 256 MiB -> 1 GiB (the slime CLI default).
# The step-0 backward OOM left only 685 MiB free at the failure point and
# the log_probs phase had already been warning
# ``return OOM since memory_margin_bytes=268435456``.  A 1 GiB margin
# gives the torch_memory_saver allocator enough slack to absorb the
# transient logits/grad peaks on this 128K + colocate topology.
# ------------------------------------------------------------
TRAIN_MEMORY_MARGIN_BYTES="${TRAIN_MEMORY_MARGIN_BYTES:-1073741824}"

PERF_ARGS=(
    --tensor-model-parallel-size "${MEGATRON_TP}"
    --pipeline-model-parallel-size "${MEGATRON_PP}"
    --num-layers-per-virtual-pipeline-stage 1
    # ------------------------------------------------------------
    # ``--microbatch-group-size-per-vp-stage 1``  (added 2026-05-28,
    # rationale rewritten 2026-05-28 to be source-accurate)
    #
    # WHAT THIS KNOB ACTUALLY CONTROLS  (physical meaning)
    # ----------------------------------------------------
    # Let
    #     PP   = pipeline-model-parallel size (=16 here)
    #     VPP  = num model chunks per PP rank, a.k.a. virtual pipeline
    #            size (=5 here, set via
    #            ``--num-layers-per-virtual-pipeline-stage 1``)
    #     M    = num_microbatches per DP rank per optimizer step
    #     mgs  = microbatch_group_size_per_vp_stage  (this flag)
    #
    # ``mgs`` is the *granularity at which the interleaved 1F1B
    # scheduler switches between model chunks*: each PP rank executes
    # ``mgs`` consecutive microbatches on the same VP chunk before
    # rotating to the next chunk.  Concretely (Megatron docstring
    # ``model_parallel_config.py: microbatch_group_size_per_vp_stage``):
    #
    #     PP=2 VPP=2 mgs=2 M=4:  rank0 | 0 1 0 1 2 3 2 3
    #                            rank1 |   0 1 0 1 2 3 2 3
    #     PP=2 VPP=2 mgs=3 M=5:  rank0 | 0 1 2 0 1 2 3 4 3 4
    #                            rank1 |   0 1 2 0 1 2 3 4 3 4
    #
    # So ``mgs`` is *not* just an assertion knob — it directly shapes
    # the schedule.  Megatron defaults ``mgs := PP`` (see
    # ``model_parallel_config.py.__post_init__``), the so-called
    # "depth-first" schedule that Megatron has tuned and tested most.
    #
    # WHERE ``mgs`` ENTERS THE SCHEDULE  (source pointers)
    # ---------------------------------------------------
    # All file/line references below are
    # ``Megatron-LM/megatron/core/pipeline_parallel/schedules.py``:
    #
    #   1. Range check (this is the assert that originally crashed us)
    #      ``schedules.py:980-988``:
    #          if (mgs > num_microbatches) or (mgs < PP):
    #              raise ValueError("... should range in [PP, M]")
    #      i.e. the *valid range* for ``mgs`` is ``[PP, M]``, so when M
    #      drops below PP the only way to keep this assert satisfied is
    #      to lower ``mgs`` itself.
    #
    #   2. Divisibility / "tail group" check
    #      ``schedules.py:992-1000``:
    #          tail = M % mgs
    #          if 0 < tail < PP:
    #              raise RuntimeError("... introduces dependency
    #                                  bubbles ... reduces throughput")
    #      i.e. either ``M`` is a multiple of ``mgs``, or the remainder
    #      is at least PP.  With ``mgs=1`` this is trivially satisfied
    #      (tail is always 0) for any integer M.
    #
    #   3. Warmup length of the interleaved 1F1B schedule
    #      ``schedules.py:733-734`` (training, ``forward_only=False``):
    #          num_warmup = 2*(PP - pp_rank - 1) + (VPP - 1) * mgs
    #      The ``(VPP-1)*mgs`` term *is* the bubble contribution that
    #      ``mgs`` controls: larger ``mgs`` → longer warmup → larger
    #      pipeline bubble per step (but also fewer chunk switches
    #      → coarser P2P, better activation/weight reuse).
    #
    #      For the ``forward_only=True`` path (ref / old log-prob,
    #      ``schedules.py:721-722``):
    #          num_warmup = total_num_microbatches
    #      i.e. ``mgs`` does *not* enter the warmup formula at all
    #      in forward-only mode.
    #
    #   4. Schedule lookup table
    #      ``schedules.py:758-785`` (``get_schedule_table``):
    #      iterates microbatch ids in groups of ``mgs``, choosing how
    #      many consecutive microbatches stay on the same model chunk
    #      before rotating.  This is the runtime realization of the
    #      "physical meaning" stated above.
    #
    #   5. Recv-buffer sizing for overlapped P2P (only used on the
    #      first/last PP stage when overlap is enabled)
    #      ``schedules.py:1383, 1389``:
    #          buf_size = mgs - PP + 1
    #      With ``mgs < PP`` this expression is non-positive and the
    #      enclosing buffered-overlap fast-path is effectively
    #      bypassed.  This is one of the trade-offs of ``mgs=1``: in
    #      exchange for being legal at small M, you give up some of
    #      the buffered P2P overlap that the default ``mgs=PP`` enables.
    #
    # WHY WE NEED ``mgs=1`` HERE
    # --------------------------
    # Slime's ``--use-dynamic-batch-size`` path
    # (``slime/backends/megatron_utils/data.py:371-396``) computes M
    # per local step from per-sample lengths, all-reduces it across
    # DP, and then for VPP>1 rounds it down to a multiple of ``mgs``,
    # clamped to ``min=1``.  When a rollout degenerates (e.g. the
    # early ``token_native_accept_timeout`` failure mode where 768/768
    # samples land at ``response_length=1``, so ``total_lengths`` is
    # tiny), the ref/old log-prob ``forward_only`` call
    # (``slime/backends/megatron_utils/model.py:265``) ends up with
    # ``M=1``, and Megatron's range check (item 1 above) fires:
    #     ValueError: The number of contiguous micro-batches in a
    #         virtual pipeline stage should range in [PP=16, M=1]
    # The actual training step is *not* normally affected, since
    # GBS=768 → DP=12 → ≥64 samples per DP rank.
    #
    # Setting ``mgs=1`` lowers the legal range to ``[1, M]`` so the
    # forward_only path stops crashing on degenerate rollouts.
    #
    # THROUGHPUT IMPACT  (be honest about it)
    # ---------------------------------------
    # This is *not* a free knob.  It changes the schedule shape:
    #
    #   * forward_only path (ref / old log-prob): no impact on bubble,
    #     because warmup = total_num_microbatches in that branch
    #     (``schedules.py:721-722``).  This is where we benefit.
    #
    #   * training path (1F1B with backward): per-step warmup goes
    #     from
    #         2*(PP - pp_rank - 1) + (VPP-1)*PP
    #         = 2*(16 - r - 1) + 4*16  =  2*(15 - r) + 64
    #     down to
    #         2*(PP - pp_rank - 1) + (VPP-1)*1
    #         = 2*(15 - r) + 4
    #     i.e. the bubble *contribution from this term* shrinks by
    #     (VPP-1)*(PP-1) = 4*15 = 60 microbatches of warmup per step.
    #     In isolation that *helps* throughput.  The cost is that
    #     chunk rotations now happen every microbatch instead of
    #     every PP microbatches, so:
    #       - P2P send/recv frequency between PP stages roughly
    #         multiplies by PP (more, smaller messages),
    #       - the buffered P2P overlap fast-path gated on
    #         ``mgs >= PP`` is disabled (item 5 above),
    #       - activation / weight reuse within a chunk is reduced.
    #     Net effect on the *training* step is workload- and
    #     network-dependent and should be measured; on a PP=16
    #     multi-host run with heavy MoE EP all-to-all, the comm-side
    #     loss often dominates and the net change is on the order of
    #     a few percent slowdown.  At M ≫ PP the *upper-bound*
    #     argument that "warmup is bounded by M" still applies, but
    #     the actual constant in front of the bubble term is exactly
    #     what ``mgs`` controls, so the impact is not zero.
    #
    # SCOPE / SAFETY
    # --------------
    # ``mgs`` is purely a 1F1B scheduler knob.  It does NOT change
    # pipeline/weight sharding, does NOT change tensor shapes, and
    # does NOT require a Megatron checkpoint re-shard.  It is read
    # at runtime from ``TransformerConfig`` only inside
    # ``forward_backward_pipelining_with_interleaving`` and the
    # cuda-graph capture path (``transformer/cuda_graphs.py``).
    #
    # COMPATIBILITY WITH SLIME'S VPP-AWARE CODE
    # -----------------------------------------
    #   * ``slime/backends/megatron_utils/data.py:391-394`` —
    #     ``num_microbatches // mgs * mgs`` collapses to
    #     ``num_microbatches // 1 * 1`` (identity).
    #   * Megatron's "M divisible by mgs (or remainder ≥ PP)" check
    #     (item 2 above) is trivially satisfied for any integer M.
    #
    # ALTERNATIVES CONSIDERED (not taken)
    # -----------------------------------
    # A more surgical fix is to keep the Megatron default ``mgs=PP``
    # for the training step and only relax the constraint for the
    # ref/old log-prob ``forward_only`` call.  That would require
    # patching ``slime/backends/megatron_utils/data.py`` to clamp
    # ``num_microbatches`` to at least ``mgs`` (instead of ``1``)
    # for the forward-only invocation, OR temporarily overriding
    # ``config.microbatch_group_size_per_vp_stage`` around the
    # forward_only call.  Both are intrusive; the global ``mgs=1``
    # fix is chosen for its simplicity, with the throughput caveat
    # above acknowledged.
    # ------------------------------------------------------------
    --microbatch-group-size-per-vp-stage 1
    --account-for-embedding-in-pipeline-split
    --account-for-loss-in-pipeline-split
    --expert-model-parallel-size "${MEGATRON_EP}"
    --expert-tensor-parallel-size "${MEGATRON_ETP}"
    --context-parallel-size "${MEGATRON_CP}"
    # Full recompute keeps activations bounded under PP=16 + CP=4 at
    # 744B; selective + 16k max-tokens has historically OOM'd on H200
    # for this topology (see RL-singlestep PERF comments).
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --train-memory-margin-bytes "${TRAIN_MEMORY_MARGIN_BYTES}"
)
if [ "${MEGATRON_TP}" != "1" ]; then
    PERF_ARGS+=(--sequence-parallel)
fi
_sp="$( [ "${MEGATRON_TP}" != "1" ] && echo on || echo off )"
echo "[slime-sweagent] Megatron TP=${MEGATRON_TP} PP=${MEGATRON_PP} VPP=${MEGATRON_VPP} (microbatch_group_size_per_vp_stage=1) CP=${MEGATRON_CP} EP=${MEGATRON_EP} ETP=${MEGATRON_ETP} DP=${_dp} (sequence-parallel=${_sp}) train_memory_margin_bytes=${TRAIN_MEMORY_MARGIN_BYTES}"

# ============================================================
# RL algorithm config — GRPO + TIS variant of the qwen3-coder recipe.
#
# This ``_grpo.sh`` script intentionally diverges from the GSPO-by-default
# baseline (``run-sweagent-qwen3-30B-A3B.sh``):
#
#   * ``--advantage-estimator grpo`` (Dr.GRPO-style group-relative
#     advantage with token-mean PG loss) instead of GSPO's
#     sequence-mean importance ratio.
#   * Off-policy correction switches from ``--use-rollout-logprobs``
#     (π_β directly in the denominator) to ``--use-tis`` (TIS
#     multiplier layered on top of the standard π_θ_old denominator).
#     These two flags are mutually exclusive in
#     ``slime/utils/arguments.py`` — see the ROLLOUT_ARGS block.
#
# Override via env (kept for back-compat; most users should NOT flip
# this — the rest of the script is tuned for the GRPO+TIS combo and a
# flip to GSPO would additionally require commenting ``--use-tis`` and
# re-enabling ``--use-rollout-logprobs``).
#
#   RL_ALGO=grpo  ./run-sweagent-qwen3-30B-A3B_grpo.sh   # DEFAULT here
#   RL_ALGO=gspo  ./run-sweagent-qwen3-30B-A3B_grpo.sh   # GSPO variant
# ============================================================
RL_ALGO="${RL_ALGO:-grpo}"
RL_KL_LOSS_COEF="${RL_KL_LOSS_COEF:-0.000}"  # 0.002
# ============================================================
# 2026-05-10 entropy bonus & memory-efficient entropy
# ------------------------------------------------------------
# Two entropy regimes are supported via env overrides:
#
#   (1) ENTROPY_COEF=0.0   (default in this script)
#       => slime's patched ``policy_loss_function`` short-circuits
#          ``with_entropy=True`` and skips the entropy compute
#          entirely.  Saves ~57 GiB of ``save_for_backward`` on
#          PP=4 1F1B / 30B-A3B / vocab=152064 / max_tokens=16384.
#          Use this only if you don't need an exploration bonus
#          (e.g. SFT-warm-started actors that haven't yet collapsed).
#
#   (2) ENTROPY_COEF>0     (recommended for long RL runs to
#                           prevent entropy collapse, e.g. 0.001)
#       => entropy is computed, BUT only if you ALSO export
#          ``SLIME_MEMORY_EFFICIENT_ENTROPY=1`` will the
#          activation-checkpointed entropy path kick in
#          (``slime/utils/ppo_utils.py::compute_entropy_from_logits
#          _memory_efficient``).  That path avoids saving
#          ``softmax_logits`` + ``sum_softmax_times_logits`` to the
#          autograd graph, recomputing them on backward instead.
#          Saved-tensor footprint per chunk drops from ~600 MiB to
#          ~300 MiB (a ~2x reduction), and total per-actor entropy
#          memory drops from ~19 GiB to ~10 GiB at the current
#          ``MAX_TOKENS_PER_GPU=8192`` setting.  Wall-clock cost is
#          ~2 % extra entropy backward FLOPs, which is dwarfed by
#          the ~98 % spent in attention / MLP backward.
#
# To run with the algorithmic entropy bonus enabled and memory
# efficient enough to fit on H200 140 GiB:
#
#   ENTROPY_COEF=0.001 SLIME_MEMORY_EFFICIENT_ENTROPY=1 \
#       bash scripts/run-sweagent-qwen3-30B-A3B.sh
#
# Memory budget at that setting (per GPU, post-fix):
#   weights/grads (PP=4, EP=4):      ~10 GiB
#   1F1B activations (max_tok=8k):   ~15 GiB
#   training fp32 logits in-flight:  ~10 GiB
#   entropy save_for_backward (mem-eff): ~10 GiB   (was ~19 GiB)
#   sglang KV residue:                ~8 GiB
#   CUDA context/buffers:             ~5 GiB
#   ─────────────────────────────────────
#   total:                           ~58 GiB / 140 GiB ⇒ ~80 GiB headroom ✓
#
# Default values below pick the safest combination:
#   - ENTROPY_COEF=0.0 so users see no surprises if they forget
#     to also export the memory-efficient flag.
#   - SLIME_MEMORY_EFFICIENT_ENTROPY=1 is exported unconditionally
#     because (a) it's a no-op when entropy is disabled, and (b)
#     it's the right default if anyone bumps ENTROPY_COEF above 0.
# ============================================================
# ``_grpo.sh`` defaults: ENTROPY_COEF=0.0, KL loss/penalty FULLY DISABLED.
# Rationale (vanilla GRPO):
#   * No entropy bonus — the patched ``policy_loss_function`` short-circuits
#     ``with_entropy=True`` and skips the entropy compute entirely.  Saves
#     ~57 GiB of ``save_for_backward`` on PP=4 1F1B / 30B-A3B (see the
#     memory budget block below).
#   * No KL loss term — ``--use-kl-loss`` and ``--kl-loss-coef`` are
#     intentionally OMITTED from GRPO_ARGS so the PG loss does not get
#     the ``+ kl_loss_coef * KL(π_θ || π_ref)`` penalty.
#   * No KL reward shaping — ``--kl-coef 0.0`` is passed explicitly to
#     ensure the reward-side ``- kl_coef * log(π_θ/π_ref)`` term is also
#     off (this is the slime default but pinning explicitly so a future
#     default-change can't silently turn it back on).
#
# Together with ENTROPY_COEF=0 these knobs reduce the actor loss to
#
#       L = - E[ ratio * A * tis_weight ]      (clipped PPO, dual-clip)
#
# which is the textbook GRPO objective (Group-Relative Policy
# Optimization, arXiv:2402.03300).  TIS is layered on top via
# ``--use-tis`` for the train↔infer mismatch correction (see the TIS
# block below) — that is orthogonal to vanilla GRPO and stays on.
#
# Override to bring KL back on (e.g. for ablations):
#   RL_KL_LOSS_COEF=0.002 ./run-sweagent-qwen3-30B-A3B_grpo.sh \
#       --use-kl-loss --kl-loss-coef "${RL_KL_LOSS_COEF}"
# Override to bring entropy bonus back on:
#   ENTROPY_COEF=0.001 ./run-sweagent-qwen3-30B-A3B_grpo.sh
# 2026-05-29 (OOM fix): default is 0.0, NOT 1e-10.  ``loss.py:671``
# disables the entropy autograd path only when ``entropy_coef == 0.0``
# exactly; 1e-10 is non-zero so the old default still materialised the
# entropy ``save_for_backward`` (~10-19 GiB on this topology) for a term
# that contributes ~0 to the loss — a pure waste that was a direct
# contributor to the step-0 backward OOM (130.8/139.8 GiB, only 685 MiB
# free).  0.0 short-circuits the compute entirely.  Override to a real
# value (e.g. ENTROPY_COEF=0.001) to bring the entropy bonus back.
ENTROPY_COEF="${ENTROPY_COEF:-0.0}"
export SLIME_MEMORY_EFFICIENT_ENTROPY="${SLIME_MEMORY_EFFICIENT_ENTROPY:-1}"
GRPO_ARGS=(
    --advantage-estimator "${RL_ALGO}"
    # KL loss / penalty FULLY DISABLED (vanilla GRPO; see comment above).
    # --use-kl-loss        # OFF: no actor-side KL penalty
    # --kl-loss-coef ...   # OFF
    # --kl-loss-type ...   # OFF (only matters when --use-kl-loss is set)
    --kl-coef 0.0
    # Entropy DISABLED (vanilla GRPO; coef=0 short-circuits the entropy
    # compute in slime's patched policy_loss_function).
    --entropy-coef "${ENTROPY_COEF}"
    # PPO/GRPO ratio clip range.  Asymmetric upper bound 0.28 widens the
    # positive-advantage side (DAPO/decouple-clip pattern) so that
    # confident-correct samples are not aggressively clipped away.
    --eps-clip 0.2
    --eps-clip-high 0.28
    # ============================================================
    # TIS (Truncated Importance Sampling) — train↔infer mismatch fix.
    # ------------------------------------------------------------
    # ``--use-rollout-logprobs`` is commented out in ROLLOUT_ARGS
    # above; the GRPO advantage estimator pairs with TIS instead.
    #
    # ``--get-mismatch-metrics`` populates wandb panels
    #   train/mismatch/{kl_old_β, ratio_p50, ratio_p99, clip_frac}
    # which are the primary signal for whether the TIS clip is biting.
    #
    # ``--custom-tis-function-path`` swaps slime's default TIS weight
    # computation for the Megatron context-parallel-aware variant
    # ``examples/train_infer_mismatch_helper/mis.py::
    #  compute_mis_weights_with_cp`` which gathers the rollout
    # logprobs across CP ranks before computing
    #   w_tis = min(C, π_θ_old / π_β)
    # at the cp-sharded token grid (handles MEGATRON_CP > 1).
    # See examples/train_infer_mismatch_helper/README.md for the
    # full derivation and clip-constant choice.
    #
    # ``--custom-config-path`` injects the YAML knobs that the helper
    # function reads off ``args`` directly (``tis_lower_bound``,
    # ``tis_upper_bound``, ``tis_mode``, ``tis_level``, ``use_rs``,
    # ``rs_lower_bound``, ``rs_upper_bound``, ``rs_veto_threshold``,
    # ``tis_batch_normalize``).  These are NOT registered in slime's
    # main argparse — without this flag the trainer crashes on the
    # first ``train_one_step`` with::
    #   AttributeError: 'Namespace' object has no attribute 'tis_lower_bound'
    # at ``examples/train_infer_mismatch_helper/mis.py:174``, AFTER
    # rollout 0 finishes (i.e. wastes a full rollout's GPU time).
    # The YAML loader at ``slime/utils/arguments.py`` (search
    # ``args.custom_config_path``) ``setattr``s each key onto args.
    # Defaults in mis.yaml: tis_mode=truncate, tis_upper_bound=2.0,
    # tis_batch_normalize=true, rs_veto_threshold=1.0e-4 — verl-parity.
    # ============================================================
    --use-tis
    --get-mismatch-metrics
    --custom-tis-function-path examples.train_infer_mismatch_helper.mis.compute_mis_weights_with_cp
    --custom-config-path examples/train_infer_mismatch_helper/mis.yaml
    # ============================================================
    # Dual-clip PPO upper-bound (parity with verl `clip_ratio_c=10.0`).
    # ------------------------------------------------------------
    # verl `run_swebench.coder.testexec.64k.64gpu.tione0511.sh:790` sets
    #     actor_rollout_ref.actor.clip_ratio_c=10.0
    # which switches verl's PPO loss to the dual-clip variant
    # (https://arxiv.org/pdf/1912.09729): on top of the standard ε-clip
    # at [1-ε_low, 1+ε_high], a HARD upper bound at C=10.0 prevents a
    # tiny slice of catastrophic positive-advantage samples from
    # dominating the gradient.  In slime this maps to ``--eps-clip-c``
    # (slime/utils/arguments.py:788; loss code at
    # slime/backends/megatron_utils/loss.py).  Slime default is None
    # (no dual-clip); we pin 10.0 here for exact verl parity.
    # ============================================================
    --eps-clip-c "${EPS_CLIP_C:-10.0}"
    # ============================================================
    # Reward / advantage normalization (2026-05-11 update)
    # ------------------------------------------------------------
    # We INTENTIONALLY no longer pass ``--disable-rewards-normalization``.
    #
    # The previous configuration disabled BOTH the group-mean baseline
    # subtraction AND the intra-group std division in
    # ``RolloutManager._post_process_rewards``, which left the policy
    # gradient running on raw shaped rewards in the [-1.0, 1.2] range.
    # That is mathematically not GSPO/GRPO — the algorithm explicitly
    # requires
    #
    #     advantage_i = (reward_i - mean_group(reward)) / std_group(reward)
    #
    # where ``mean_group`` / ``std_group`` are computed over the
    # ``n_samples_per_prompt`` trajectories sampled from the *same*
    # prompt.  Without it, success-on-an-easy-prompt and success-on-a-hard
    # prompt produce identical gradients, and the failure mode (reward
    # = -1.0 from the no-patch path) dominates the gradient norm because
    # most prompts are above the model's current capability.
    #
    # Now that ``select_rollout_data`` enforces the per-group sample-count
    # invariant (``n_samples_per_prompt`` exactly) and
    # ``_post_process_rewards`` hard-asserts the count + per-group key
    # consistency before reshape, the positional-reshape baseline is safe
    # to enable.  Defaults:
    #
    #   * ``rewards_normalization`` (CLI: ``--disable-rewards-normalization``
    #     to turn off) → True ⇒ subtract per-group mean.
    #   * ``grpo_std_normalization`` (CLI:
    #     ``--disable-grpo-std-normalization``) → True ⇒ divide by per-group
    #     std (Dr.GRPO, https://arxiv.org/pdf/2503.20783).
    #
    # If you ever need to roll back to raw rewards (e.g. debugging a
    # baseline regression), pass ``--disable-rewards-normalization``
    # explicitly here — the change MUST be paired with a note in the
    # commit message because it silently changes the loss surface.
    # ============================================================
    # Group-level filter (parity with VERL ray_trainer._filter_rollout):
    # drops std=0 / all-mask-zero groups before training.  Tunable via the
    # ``ROLLOUT_FILTER_RATIO`` and
    # ``ROLLOUT_FILTER_KEEPALL_STD_POSITIVE_GATE_RATIO`` env vars (read by
    # the plugin itself — slime does not yet expose them as CLI flags).
    --rollout-sample-filter-path slime_plugins.rollout_buffer.sample_filters.swe_agent_grpo_std.filter
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr "${ACTOR_LR:-3e-6}"
    --lr-decay-style constant
    --lr-warmup-init 0.0
    --lr-warmup-iters 10
    --weight-decay 0.01
    --adam-beta1 0.9
    --adam-beta2 0.999
    --optimizer-cpu-offload
    --overlap-cpu-optimizer-d2h-h2d
    --use-precision-aware-optimizer
)

WANDB_ARGS=()
# export WANDB_KEY="93f10205cb47031b72ddbd05e3489f25c89c545c"  # yuleiqin token
export WANDB_KEY="da5360db23b60734a69b22a9acf5fcb915cba018"   # dexterzhou token

if [ -n "${WANDB_KEY:-}" ]; then
    WANDB_ARGS=(
        --use-wandb
        --wandb-project "${PROJECT_NAME}"
        --wandb-group "${EXPERIMENT_NAME}"
        --wandb-key "${WANDB_KEY}"
    )
fi

# ============================================================
# SGLang rollout (per-engine GPU count) — GLM-5.1 / DeepSeek-V3.2 path.
#
# GLM-5.1 is a DeepSeek-V3.2 derivative that requires SGLang's
# NSA (Native Sparse Attention) backend + DP-attention + EP (MoE
# expert-parallel) + flashmla_sparse prefill/decode kernels.  The per-engine
# topology is fixed by SGLang's NSATokenToKVPool assertion
# (page_size must be 64) and by the model's shipped MoE kernel
# configurations:
#
#   --rollout-num-gpus-per-engine  32   (≡ 4 nodes × 8 GPUs per engine)
#   --sglang-enable-dp-attention
#   --sglang-dp-size               4    (tp_attn = 32/4 = 8, node-local)
#   --sglang-ep-size               32   (256 experts / 32 = 8 per rank)
#   --sglang-moe-dense-tp-size     1
#   --sglang-enable-dp-lm-head
#   --sglang-page-size             64
#   --sglang-attention-backend     nsa
#   --sglang-nsa-prefill-backend   flashmla_sparse
#   --sglang-nsa-decode-backend    flashmla_sparse
#
# At 64-node × 8 GPU = 512 GPUs total this yields
#   num_engines = 512 / 32 = 16 SGLang rollout engines (1 per 4 nodes).
#   (2026-05-29: EP 64→32 — halves cross-node MoE all-to-all hops
#    [8-node engine → 4-node engine] and doubles engine count [8→16]
#    for more router headroom.  Revert recipe in the GPUS_PER_ENGINE
#    block below.  Trade-off: per-card expert weight ~22.6→45 GB, so the
#    KV pool shrinks ~1/3 — watch #queue-req in the SGLang status logs.)
#
# These flags MUST stay paired — dropping any one of them produces a
# loud assertion-time crash on every scheduler rank at startup
# (see RL-singlestep comments around log/2026-04-25_18-46-37.log).
#
# Below knobs documenting the historic Qwen3-Coder TP=4 vs TP=8 trade
# off are kept for reference only — they apply to dense / qwen3-style
# MoE models, NOT to GLM-5.1.  Do NOT use ``SLIME_SGLANG_TP`` as the
# main throttle here; gpus-per-engine defaults to 32 below (was 64).
#
# ── Historical Qwen3-Coder note (kept for reference) ──
# 2026-05-25 fix: previously hard-coded to 8 here, which (a) places
# ONE SGLang engine per node spanning all 8 H200 GPUs, and (b) needs
# the un-tuned ``E=128,N=96,device_name=NVIDIA_H200{,_down}.json``
# MoE kernel (NOT shipped under any ``triton_3_x_x/`` dir in current
# SGLang) — both already documented in this script's 2026-05-17
# stability comment block (search ``illegal-access``) as a known
# crash + ``resume_memory_occupation`` OOM trap.
#
# TP=4 was the safe production default for Qwen3-Coder because:
#
#   1. SGLang's MoE kernel-config loader (``fused_moe_triton_config
#      .py:99-115``) walks a Triton-version fallback chain
#      ["3.4.0", "3.3.1", "3.2.0", "3.1.0"] for missing dirs.
#      At TP=4 each shard is N=192, so it picks up
#      ``triton_3_2_0/E=128,N=192,device_name=NVIDIA_H200.json``
#      (a tuned bf16 config that DOES ship with SGLang).  At TP=8
#      shard becomes N=96 and ALL fallback dirs miss → generic
#      ``get_default_config`` path that the 2026-05-17 crash was
#      rooted in.
#
#   2. Per-engine GPU count drops 8 → 4, so each SGLang engine only
#      needs to re-acquire ``mem_fraction_static`` worth of
#      *contiguous* physical memory on 4 GPUs (instead of 8) after
#      every weight sync.  On the master node — which co-hosts Ray
#      head + train.py driver + rollout_buffer + a local SGLang
#      engine — TP=8 causes ``resume_memory_occupation`` to OOM on
#      the most contended GPU; TP=4 avoids the worst-loaded GPUs by
#      placing engines on the freer 4-GPU half (slime's placement
#      group does this automatically).
#
#   3. Engine count doubles 4 → 8 (2 engines/node × 4 nodes), which
#      halves per-engine queue pressure at the same cluster-wide
#      concurrency and lets the slime-router route around a single
#      bad engine without cascading the whole rollout.
#
# Memory math at TP=4, mem_fraction_static=0.65, H200 140 GB:
#     model weight share / GPU : 60 GB / 4 = 15 GB
#     KV pool / engine          : (0.65 * 140 - 15) * 4 = 304 GB
#     max seqs / engine @ 128K  : 304 / 12.5 ≈ 24 seqs/engine
#     cluster ceiling           : 8 engines * 24 = 192 in-flight
#   — note: this 192 ceiling assumes EVERY in-flight episode is at the
#   full 128K context simultaneously, which is the absolute worst case.
#   In practice mid-trajectory episodes average ~10-30K cumulative tokens,
#   so SLIME_SWE_AGENT_CONCURRENCY=256 (current default, see ~L408) fits
#   with empirical headroom (validated by testbonus_entropy.sh @ conc=256).
#   If a future run starts hitting ``#queue-req > 0`` steady-state in the
#   SGLang status logs, step the ladder back down (256 → 192 → 128 → 96).
#
# Override:
#   SLIME_SGLANG_TP=8 ./script   # DANGEROUS — see 2026-05-17 crash
#                                # notes above; requires also
#                                # `SLIME_SGLANG_MEM_FRACTION_STATIC=0.55`
#                                # AND cuda-graph disabled (which
#                                # is already the default below).
# ============================================================
# GLM-5.1: GPUs-per-engine pairs with the NSA + DP-attn + EP topology.
# 2026-05-29: default lowered 64 → 32 (EP=32) to halve cross-node MoE
# all-to-all hops (8-node engine → 4-node engine) and double engine
# count (8 → 16) for more routing headroom.  MUST stay paired with
# EP_SIZE=32 and DP_SIZE=4 (tp_attn = 32/4 = 8, kept node-local on
# NVLink + satisfies the NSA MHA_ONE_SHOT dense-head assertion).
# To revert to the validated 8-node topology:
#   SLIME_SGLANG_GPUS_PER_ENGINE=64 SLIME_SGLANG_EP_SIZE=64 \
#   SLIME_SGLANG_DP_SIZE=8 ./run-sweagent-glm5.1-744B-A40B-grpo.sh
#
# ============================================================
# 2026-06-01 bench v2 conclusion (data: checkpoints/bench-glm5-v2-BACKUP-1527;
#            report: data_analysis/sglang_rollout_throughput_v2_zh.html)
# ============================================================
# 64-node parallel serving sweep (16 single-engine groups, 6 baseline repeats,
# CV<1%) found per-GPU output throughput scales INVERSELY with engine size,
# because cross-node EP all-to-all is a per-decode-step fixed cost:
#     16-GPU engine (2 nodes): ~22.3 tok/s/GPU   (≈2.5x at the REAL operating
#                                                  point bsz≈5; even higher abs
#                                                  per-engine than 32-GPU)
#     32-GPU engine (4 nodes): ~12.1 tok/s/GPU   (current default — KEEP)
#     64-GPU engine (8 nodes):  ~4.2 tok/s/GPU   (2.9x WORSE — never use)
#
# WHY THE DEFAULT STAYS 32 (not lowered to 16) FOR THIS COLOCATE RUN:
#   The v2 bench is --debug-rollout-only (no colocated trainer), so it CANNOT
#   vouch for the colocate memory envelope.  A 16-GPU engine needs
#   mem_fraction≈0.90 (744B BF16 weights = ~93 GB/GPU = 66% of HBM at 16 GPU),
#   far above the hard-won 0.68 here — high OOM risk across the offload/resume
#   cycle.  dp8 is throughput-neutral at the real low-concurrency operating
#   point and adds an unmeasured prefix-cache cost (more radix shards).  So the
#   current 32/ep32/dp4/0.68/chunk16384 is already the colocate-SAFE optimum.
#
# HIGHEST-PRIORITY NEXT STEP (≈2.5x rollout throughput) — validate in colocate
# first, then flip the default:
#   SLIME_SGLANG_GPUS_PER_ENGINE=16 SLIME_SGLANG_EP_SIZE=16 \
#   SLIME_SGLANG_DP_SIZE=2 SLIME_SGLANG_MEM_FRACTION_STATIC=0.90 ./<this script>
#   (tp_attn = 16/2 = 8, identical to the current 32/dp4 attention sharding so
#    the NSA MHA_ONE_SHOT dense-head assertion still holds; radix caches drop
#    4→2, i.e. cache locality IMPROVES.  Gate = a short colocate smoke run that
#    survives a few offload/resume cycles without OOM.)
# ============================================================
SLIME_SGLANG_GPUS_PER_ENGINE="${SLIME_SGLANG_GPUS_PER_ENGINE:-16}"

# ============================================================
# DP-attention toggle (hardcoded sglang config item).
# ============================================================
# 2026-05-29: The rollout-slowdown analysis identified DP-attention as a
# double penalty for THIS workload:
#   1. Latency: SWE-Agent runs at low real concurrency (per-engine
#      #running-req p50≈5), so splitting attention into dp=8 shards
#      leaves each shard with 1-2 seqs — too thin to amortise kernel
#      launch, and it widens the cuda-graph batch-size spread.
#   2. Cache locality: each DP rank keeps its OWN radix/prefix cache, so
#      even with consistent_hashing pinning an episode to an engine, a
#      turn can land on a different rank and miss the warm history. Live
#      runs measured only ~20% prefix-cache hit (p50=0).
# The official run-glm5 script needs DP-attention because it pairs it
# with deepep; THIS cluster has NO deepep, so DP-attention's main
# upside (cheap MoE all-to-all overlap) is unavailable here.
#
# ⚠️ 2026-05-29 CORRECTION — default is back to ON (1).  DO NOT set 0 for
# GLM-5.1.  The earlier "OFF for one shared radix cache" experiment CRASHED
# every SGLang engine on the 512-GPU run (train_20260529_140530):
#
#     File ".../sglang/srt/layers/attention/nsa_backend.py", line 1361,
#       in forward_extend
#         layer.tp_k_head_num == layer.tp_q_head_num > 1
#     AssertionError: MHA_ONE_SHOT requires dense multi-head config
#
# Why: GLM-5.1 is MLA (multi_latent_attention, kv_lora_rank=512 → a SINGLE
# latent KV head) running on a 32-GPU engine (GPUS_PER_ENGINE=32, EP=32).
# With DP-attention OFF, attention is sharded by TP across all 32 ranks, so
# the NSA flashmla_sparse prefill backend's MHA_ONE_SHOT path asserts
# tp_k_head_num == tp_q_head_num > 1 — impossible when the single MLA KV
# head cannot be split 32 ways.  DP-attention is therefore a HARD
# REQUIREMENT for the GLM-5.1 NSA topology, not an optional perf knob: it
# keeps each rank holding whole attention heads (dp_size=4 → TP-attn=8).
#
# The cache-locality win we were chasing (one shared radix cache) must come
# from the router side instead — keep cache_aware / consistent_hashing
# session affinity (X-SMG-Routing-Key) ON so each episode pins to one
# engine.  That is compatible with DP-attention; flipping DP-attention off
# is not.  Only set 0 on a NON-NSA / smaller-TP topology where the
# MHA_ONE_SHOT dense-head assertion can hold.
SLIME_SGLANG_ENABLE_DP_ATTENTION="${SLIME_SGLANG_ENABLE_DP_ATTENTION:-1}"
export SLIME_SGLANG_ENABLE_DP_ATTENTION

SGLANG_ARGS=(
    --rollout-num-gpus-per-engine "${SLIME_SGLANG_GPUS_PER_ENGINE}"
    # PP=2 (bench-validated V2 winner — scripts/docker/PD-test.html): TP8×PP2 keeps
    # DeepEP a2a inside the node (NVLink), crosses nodes only for the PP-boundary
    # hidden state (~MB/token). slime computes sglang tp_size = gpus_per_engine /
    # pp_size = 16/2 = 8; SGLang asserts tp_size % dp_size == 0, so dp_size MUST be
    # ≤ 8 and divide 8 (here dp_size=8 ⇒ tp_attn=1). dp_size=16 (the FP8-KV
    # flashmla_kv recipe) would need tp_size=16 ⇒ PP=1 and crashes here (8 % 16 != 0,
    # train_..._3p1d-0604 master log L3741) — that FP8-KV path is intentionally NOT
    # used (BF16 KV instead; see the KV PRECISION note in the header block).
    --sglang-pipeline-parallel-size 2
    # ------------------------------------------------------------
    # GLM-5.1 / DeepSeek-V3.2 NSA + EP topology (PD V2: PP=2 TP=8, EP=8 per 16-GPU engine).
    # DP-attention args (--sglang-enable-dp-attention / --sglang-dp-size
    # / --sglang-enable-dp-lm-head) are appended conditionally AFTER this
    # array, gated on SLIME_SGLANG_ENABLE_DP_ATTENTION (see above).
    # ------------------------------------------------------------
    # ------------------------------------------------------------
    # 2026-05-28: dp_size 8 -> 32 试验失败回滚 -> dp_size=8。
    #
    # 失败现象（log/train_20260528_132220_13056.log）:
    #   * SGLang 启动 ~44 min 后 (14:07:43) cluster 出现
    #     CUDA illegal memory access (cudaErrorIllegalAddress)，
    #     pid=1740 ip=10.255.119.15 的 SGLang engine 整个挂掉。
    #   * 启动期 SGLang 已警告 "Config file not found at
    #     triton_3_5_1/E=4,N=2048,device_name=NVIDIA_H200.json" —
    #     dp=32 + ep=64 时 per-rank expert 数 E=4，没有 tuned MoE
    #     kernel config，fallback 到 default kernel + 与 cuda_graph
    #     stale pointer 在某个 batch shape 上触发 illegal-access。
    #   * gen throughput mean=5.8 tok/s（与之前 dp=8+无graph 持平），
    #     #running-req per engine mean=1.56（dp=32 把 batch 摊到 32
    #     路 attention，每路只剩 1-2 seqs，cuda graph capture list
    #     [1,2,4,8,16,32,64,128] 大多数时段不命中 → 实际 graph 命中率
    #     仅 33%）。
    #   * 与 0523 RL-singlestep dp=8+graph 的 mean 28 / max 227 tok/s
    #     基线相差 5×。
    #
    # 本质教训：dp_size 不是越大越好。GLM-5.1 + sweagent 的 batch
    # 真实能见度是 8-12 in-flight，dp=8 时每 attention 实例分到 1-2
    # seqs 就是稳态，dp 调更大只会让 attention batch 更瘦，且触发
    # untuned kernel 配置。
    #
    # 回滚清单（与 dp=32 套装同步还原）:
    #   1. --sglang-dp-size 32 -> 8
    #   2. --sglang-chunked-prefill-size 65536 -> 16384 （per-rank 仍 = 2048）
    #   3. --sglang-cuda-graph-bs 1 2 4 8 16 32 64 128 -> 1 2 4 8 $(seq 16 8 256)
    # ------------------------------------------------------------
    # 2026-05-29: dp-size / ep-size are now env-overridable so the
    # Phase-0 benchmark (see tests_sweagent/bench/) can sweep the
    # "2-node low-latency" engine topology WITHOUT editing this file:
    #   SLIME_SGLANG_GPUS_PER_ENGINE=16 SLIME_SGLANG_DP_SIZE=2 \
    #   SLIME_SGLANG_EP_SIZE=16 ./run-sweagent-glm5.1-744B-A40B-grpo.sh
# 2026-05-29: production default is now dp=4 / ep=32 (4-node engine),
# which APPLIES the lesson below rather than violating it: do NOT raise
# dp blindly; shrink the *engine* instead to cut cross-node MoE
# all-to-all hops (8→4 nodes).  The hard lesson from the failed dp=32
# experiment (illegal-access from untuned MoE kernels at E=4/rank, batch
# smeared across 32 attn shards) is exactly why dp stays SMALL (4) while
# the engine shrinks: tp_attn stays 8 (32/4), so attention batch depth
# is PRESERVED, not thinned.  ⚠️ EP=32 ⇒ E=8 experts/rank: confirm the
# tuned MoE kernel "E=8,N=2048,device_name=NVIDIA_H200.json" loads at
# startup (grep "Config file not found" in the SGLang log); a miss
# repeats the E=4 untuned-kernel illegal-access trap.
    --sglang-ep-size "${SLIME_SGLANG_EP_SIZE:-8}"
    --sglang-moe-dense-tp-size 1
    # NOTE: --sglang-dp-size / --sglang-enable-dp-lm-head moved to the
    # DP-attention conditional block below (they are meaningless without
    # --sglang-enable-dp-attention).
    # 744B MoE weight load via mmap on shared FSx/Lustre kills the
    # async weight loader at scale (see RL-singlestep comments).
    --sglang-weight-loader-disable-mmap
    # ---------- DSA / NSA — GLM-5.1 (see data_analysis/sglang_server/attention_backend_glm5.md) ----------
    # page_size=64 mandatory (NSA pool + FlashMLA). BF16 KV => flashmla_sparse
    # prefill+decode (the PD-test.html V2 winner). flashmla_kv is the FP8-KV path
    # and is intentionally NOT used here (it forces dp=16/TP16/PP1; see header).
    --sglang-page-size 64
    --sglang-attention-backend nsa
    --sglang-nsa-prefill-backend flashmla_sparse
    --sglang-nsa-decode-backend flashmla_sparse
    # ---------- FP8 rollout (block e4m3, weight_block_size [128,128]) ----------
    # SGLang auto-detects FP8 from the hf-checkpoint config.json
    # quantization_config; we pass it explicitly to match the validated
    # standalone bench. --disable-shared-experts-fusion keeps GLM-5.1's
    # shared-expert gate_up UNFUSED, matching slime's HF weight-sync layout
    # (the converter emits unfused shared-expert tensors) and the bench.
    --sglang-quantization fp8
    --sglang-disable-shared-experts-fusion
    # ------------------------------------------------------------
    # SGLang context window — aligned with verl
    # (run_swebench.coder.testexec.64k.64gpu.tione.sh:210
    #  ``max_model_len=131072``).
    #
    # Without this flag, SGLang auto-detects from the model config
    # (``Qwen3-Coder-30B-A3B-Instruct/config.json:max_position_embeddings=262144``)
    # which gives a 256K window — twice what verl uses, and unnecessarily
    # large.  We pin to 128K so:
    #
    #   * single-forward input cap = 128K (covers prompt 4K + cumulative
    #     prior turns up to 64K + tool-return spikes with comfortable
    #     headroom);
    #   * cuda-graph capture buffers (which scale with the captured
    #     ``decode_seq_len`` schedule) stay bounded.
    #
    # NOTE: ``--sglang-context-length`` does NOT directly shrink the KV
    # cache pool (which is sized by ``mem_fraction_static`` — see the
    # comment on that flag below).  It caps per-sequence length and
    # certain decode-mode internal buffers.
    # ------------------------------------------------------------
    --sglang-context-length 131072
    # ------------------------------------------------------------
    # KV cache dtype: runtime BF16 via flashmla_sparse (NOT fp8_e4m3 KV).
    # sgl0512.post1 defaults server_args kv_cache_dtype=bfloat16, which
    # pre-allocates a 63 GB/decode-GPU KV pool and leaves ~20 GB for cuda-graph
    # capture → deep_gemm segfault at bs=64.  The PD yaml sets
    # kv_cache_dtype=auto so SGLANG_MEMORY_SAVER_CUDA_GRAPH can shrink KV to
    # ~33 GB before capture (validated 6/4 on 0.5.10: avail mem 46 GB, bs=128 OK).
    # Do NOT pass --sglang-kv-cache-dtype fp8_e4m3 here:
    # FP8 KV would ~halve KV bytes (~2x pool / concurrency) BUT it requires the
    # flashmla_kv DSA backend + dp_size=16 (tp_attn=1, h_q=64) ⇒ tp_size=16 ⇒ PP=1,
    # which forfeits the PP=2 NVLink-intranode-a2a win that makes V2 3P:1D the
    # bench-best topology (PD-test.html: 832 tok/s; appendix C6 shows flashmla_kv on
    # PP=2 FAILs with "PD KV dtype 不对称"). We keep BF16 KV + flashmla_sparse + PP=2.
    # If long-context concurrency (KV pool) becomes the bottleneck, the lever is
    # mem_fraction_static / engine sizing — NOT FP8 KV (which breaks PP=2).
    # ------------------------------------------------------------
    # mem-fraction-static — primary KV-pool sizing knob.
    #
    # ── Why this matters for throughput ──
    #   The KV pool is what bounds *how many concurrent sequences* SGLang
    #   can decode at full context.  At 128K context, each Qwen3-Coder-
    #   30B-A3B-Instruct sequence consumes ~12.5 GB of K+V cache; per-
    #   engine pool determines the running-request ceiling:
    #
    #     KV_per_engine = (per_GPU_mem * mem_fraction_static
    #                       - per_GPU_weight_share) * num_gpus_per_engine
    #     max_seqs_per_engine = KV_per_engine / 12.5 GB
    #
    #   On 8×H200 (96 GB/GPU) with ~7.5 GB weight share/GPU:
    #     0.60 → ~50 GB KV/GPU → ~400 GB pool/engine → ~32 seqs/engine
    #     0.75 → ~64.5 GB KV/GPU → ~516 GB pool/engine → ~41 seqs/engine
    #     0.85 → ~74 GB KV/GPU → ~592 GB pool/engine → ~47 seqs/engine
    #
    #   With 4 engines, that is a cluster ceiling of ~128 / ~164 / ~188
    #   concurrent decoding sequences respectively.
    #
    # ── Observed behaviour at 0.6 (2026-05-09 04:57 run, conc=512) ──
    #   ``#running-req max=112`` (exactly at the predicted 128 ceiling),
    #   ``#queue-req max=73``.  Per-turn elapsed climbed from ~5 s in
    #   early turns to 1707 s in late turns purely because of HOL queue
    #   buildup on the SGLang side.  Result: 497/533 = 93% of episodes
    #   timed out before patch submit.
    #
    # ── Why 0.6 was originally chosen — the 5/8 cuda-graph hang ──
    #   On a node where Megatron actor offload had not fully released
    #   GPU before SGLang started, the engine measured baseline
    #   ``avail mem=20.98 GB`` vs ``136.85 GB`` on healthy peers.  At
    #   ``mem_fraction_static=0.7`` it nonetheless allocated 5.38M KV
    #   tokens (123 GB K+V), leaving 1.84 GB right before cuda-graph
    #   capture.  Capture then silently emitted ``Registering 0 cuda
    #   graph addresses`` and the HTTP server never started, hanging
    #   RolloutManager.__init__ for >1h.  Capture peak on healthy peers
    #   was 3.02 GB.
    #
    # ── Why 0.75 is now safe ──
    #   The 5/8 hang's root cause was a Megatron offload race that has
    #   since been fixed (offload synchronously waits for GPU memory
    #   release before SGLang init).  All runs since 2026-05-09 03:41
    #   have shown clean cuda-graph capture (search the train log for
    #   ``cuda graph: True`` to verify) on every engine.  At 0.75:
    #     - Capture headroom = (1 - 0.75) × 96 = ~24 GB/GPU × 8 = ~192 GB
    #       per engine of free room before cuda-graph capture (well above
    #       the 3 GB observed peak + a fat safety margin).
    #     - KV pool grows by ~29% (from 50 → 64.5 GB/GPU).
    #     - Cluster decode ceiling rises from ~128 → ~164 sequences,
    #       which keeps ``#queue-req`` near zero at concurrency=512 and
    #       prevents the per-turn latency runaway documented above.
    #   This matches verl's vLLM ``gpu_memory_utilization=0.75`` — the
    #   two are NOT semantically identical (vLLM accounts activations
    #   separately, SGLang lumps them with KV), but at 8-GPU H200 with
    #   30B-A3B the effective capture headroom is comparable.
    #
    # ── 2026-05-10 update: dropped from 0.75 → 0.65 ──
    #   The 2026-05-10 10:09 run OOM-ed on the TRAINER side
    #   (``policy_loss_function`` allocating only 594 MiB but pytorch
    #   was already at 120 GiB / 140 GiB).  Megatron's slime/colocate
    #   wrapper calls ``release_memory_occupation`` on the SGLang
    #   engine before each train phase, which on paper releases
    #   weights+KV+cuda-graph to host memory.  In practice the cuda-
    #   graph slab and a small KV residual sometimes survive the
    #   release on H200 + sglang>=0.5.5 (we observed ``#used-tokens``
    #   non-zero in train phase).  Each 10 percentage-point drop in
    #   ``mem_fraction_static`` frees ~12 GB/GPU of *persistent*
    #   reservation, even when the offload path is buggy.
    #
    #   Trade-offs at 0.65:
    #     - KV pool shrinks ~13 % (64.5 → 56 GB/GPU); concurrency=256
    #       still fits (verified empirically — KV usage fraction was
    #       only 30-40 % at concurrency=256 on the 0.75 run).
    #     - Cuda-graph headroom rises to 35 GB/GPU.
    #     - Host-resident KV backup grows by ~12 GB; CPU mem is fine
    #       (300+ GB available per H200 box).
    #
    # ── 2026-05-16 update: dropped from 0.65 → 0.55 (second OOM) ──
    #   train_20260516_094119_12747.log:9422 — TRAINER OOM-ed *again*
    #   in actor_train rollout 0 even AFTER MAX_TOKENS_PER_GPU 8192→4096:
    #     GPU 5: 139.80 GiB total, 333.12 MiB free
    #     ├─ SGLang server (pid 1702): 7.99 GiB residue (post-release_memory_occupation)
    #     ├─ Non-PyTorch (NCCL/CUDA ctx): 10.8 GiB
    #     ├─ PyTorch allocated: 119.74 GiB
    #     └─ PyTorch reserved-but-unallocated: 902 MiB
    #   The 7.99 GiB SGLang residue is a known offload-leak on H200 + sglang>=0.5.5
    #   (cf. the 2026-05-10 note above — same pattern, slightly worse this run).
    #   Dropping mem_fraction 0.65 → 0.55 shrinks the persistent reservation
    #   another ~10 GB/GPU; the post-release residue should drop from
    #   ~8 GB → ~5-6 GB, freeing 2-3 GB/GPU for the trainer.  Combined with
    #   the next-section MAX_TOKENS_PER_GPU=2048 reduction, this should
    #   keep PP-last-stage allocated under 110 GiB/140 GiB even with
    #   long-tail samples (max response observed = 73856 tokens at clip).
    #
    #   Trade-offs at 0.55:
    #     - KV pool shrinks ~21 % vs 0.65 (56 → 44 GB/GPU); cluster decode
    #       ceiling drops from ~146 → ~115 concurrent sequences.  Train
    #       rollout ROLLOUT_BATCH_SIZE=64 × N_SAMPLES_PER_PROMPT=16 = 1024
    #       sequences spread over 4 SGLang engines = 256 per engine peak,
    #       so we WILL queue more, but per-engine #running-req max stayed
    #       under 80 in the 2026-05-16 11:21 eval (mem_fraction=0.65), so
    #       headroom is large.  Eval at concurrency=128 well within 115.
    #     - Per-turn latency may rise modestly when queue-req > 0; the
    #       trade-off is OOM-vs-throughput and OOM wins (every OOM costs
    #       a full training-job restart, ~30 min wall).
    #
    # ── Override ──
    #   SLIME_SGLANG_MEM_FRACTION_STATIC=0.50 ./script   # if 0.55 STILL
    #                                                     # OOMs (probably
    #                                                     # need to also
    #                                                     # cap response_len)
    #   SLIME_SGLANG_MEM_FRACTION_STATIC=0.65 ./script   # restore prior
    #                                                     # default (more
    #                                                     # KV pool, more
    #                                                     # OOM risk)
    #   SLIME_SGLANG_MEM_FRACTION_STATIC=0.75 ./script   # restore the
    #                                                     # original value
    # ------------------------------------------------------------
    # ── 2026-05-31 update: 0.65 → 0.68 (bench-driven, conservative) ──
    #   The tests_sweagent/bench/ throughput sweep (report_zh.html) found
    #   that at SLIME_SWE_AGENT_CONCURRENCY=1024 the rollout-side KV usage
    #   PEAKS at ~98% with mem_fraction=0.65 (mean 52%, queue-req mean 0.37
    #   / max 10) — i.e. occasional benign queueing, never a crash.  A small
    #   bump to 0.68 widens the KV pool to absorb those peaks.
    #   ⚠️ Deliberately NOT raising to 0.72: that bench ran with
    #   --debug-rollout-only (NO colocated trainer), so it cannot vouch for
    #   the trainer-OOM path that drove the 0.75→0.65→0.55 history above.
    #   0.68 is the cautious middle: a hard OOM costs a full ~30 min job
    #   restart, while KV queueing only adds latency, so we bias low.
    #   If colocate training OOMs, fall straight back to 0.65 via the env
    #   override; if KV preemption (queue-req climbing) hurts rollout, 0.70.
    --sglang-mem-fraction-static "${SLIME_SGLANG_MEM_FRACTION_STATIC:-0.68}"
    # ------------------------------------------------------------
    # 2026-05-28: dp=32 试验失败回滚到 dp=8，cuda_graph_bs 列表恢复
    # 36 个 bucket [1, 2, 4, 8, 16, 24, ..., 256]。dp=8 + attn_tp=8
    # 时单 bucket capture buffer 仅 ~150 MB，36 bucket 总 ~5 GB/卡，
    # mem_fraction=0.65 完全装得下。
    #
    # 2026-05-29 (cuda-graph hit-rate fix): the previous list
    # ``1 2 4 8 16 24 .. 256`` MISSED the per-rank batch sizes this
    # workload actually runs at.  Decode-batch aggregation over the two
    # train logs shows per-DP-rank #running-req: p50=5, p90=7, max=12 —
    # i.e. sizes 3,5,6,7,9,10,11,12 are common but were never captured,
    # forcing ~50% of decode steps onto the eager path (``cuda graph:
    # False``).  Capturing 1..16 contiguously makes the graph hit ~100%
    # of real decode batches; the large sparse tail (24..256) is kept
    # only for the rare prefill-padded / burst case.  Total buckets
    # 16+8=24 < the old 35, so capture memory actually DROPS.
    # ------------------------------------------------------------
    # 2026-06-02 FP8/TP16 no-dp-attn: attention is NOT dp-split, so a graph at
    # bs=B holds the FULL B-sequence attention buffer (≈2x the per-rank buffer
    # of the 32-GPU dp=8 engine). Cap the captured tail at bs=64 (matches the
    # validated fp8nccl16 bench --cuda-graph-max-bs 64) to bound capture memory;
    # 1..16 contiguous still covers the real decode batch (#running-req p90≈7).
    --sglang-cuda-graph-bs $(seq 1 1 16) 24 32 48 64
    # ------------------------------------------------------------
    # Chunked prefill — aligned with verl
    # (``rollout_max_num_batched_tokens=16384``).
    #
    # Caps the *per-step* prefill batch to 16K tokens so the activation
    # working set stays bounded even at 128K context.  Without this, a
    # single huge-prompt request can spike activations and eat into the
    # cuda-graph headroom we just reserved.  Default in slime is None
    # (auto), which on H200 picks something larger than 16K and is
    # fine for short-context training but not for 128K + colocate.
    # ------------------------------------------------------------
    # 2026-05-28: dp=32 试验失败回滚 dp=8，chunked-prefill 也回到 16384。
    # 此值会被 SGLang ``self.chunked_prefill_size //= self.dp_size``
    # 在 dp_attention 路径上自动除以 dp_size，最终 per-rank = 16384/8 = 2048。
    # 2026-05-30: env-overridable so tests_sweagent/bench/ can sweep it as an
    # Experiment-A axis (default unchanged = 16384).
    --sglang-chunked-prefill-size "${SLIME_SGLANG_CHUNKED_PREFILL_SIZE:-16384}"
    # Pin server-side tool-call parser to match ``VERL_TOOL_PARSER_FORMAT``
    # (glm47).  Token-native ``/generate`` does not invoke this parser on
    # the hot path, but it stops SGLang from auto-detecting ``glm45`` off
    # the chat-template rule name and makes server logs match slime config.
    --sglang-tool-call-parser "${SGLANG_TOOL_CALL_PARSER}"
    # ------------------------------------------------------------
    # WHY NO ``--sglang-reasoning-parser``
    # ------------------------------------------------------------
    # SWE-Agent runs slime in **token-in / token-out (token-native)**
    # mode: every request from
    # ``slime_plugins/rollout_buffer/generator/swe_agent/agent_loop.py``
    # hits SGLang's ``POST /generate`` with ``{"input_ids": [...],
    # "return_logprob": True, ...}`` and reads back ``output_ids`` +
    # per-token logprobs (see ``_forward_generate_to_sglang`` around
    # L1040-1215).  The model never sees a chat-template-rendered
    # text prompt and SGLang never tokenises a string for us.
    #
    # ``--reasoning-parser`` only takes effect on OpenAI-compat text
    # endpoints and makes the scheduler call
    # ``tokenizer.encode("</think>")[0]`` at startup to set
    # ``think_end_id`` (sglang/srt/managers/scheduler.py L599-606),
    # which is a side effect we don't want and don't read back.
    # Reasoning blocks are stripped in Python-side
    # ``patches/tool_parsers.py`` (L463) via ``VERL_TOOL_PARSER_FORMAT``.
    #
    # If you switch sweagent to proxy-mode (text-in / text-out via
    # ``/v1/chat/completions``), also add
    # ``--sglang-reasoning-parser "${SGLANG_REASONING_PARSER}"``.
    # ------------------------------------------------------------
    # No speculative / MTP decoding flags here — GLM-5.1 RL runs use
    # plain autoregressive sampling (RL-singlestep comments document
    # the same choice; speculative is intentionally OFF).
    # ------------------------------------------------------------
    # Fail-fast guard: ``slime/backends/sglang_utils/sglang_engine.py``
    # now bounds ``_wait_server_healthy`` by this env var (default 1800s).
    # If a TP worker dies silently during cuda-graph capture (the failure
    # mode that hung 8 nodes for 1h on 2026-05-08), the offending engine
    # raises within 30 min instead of locking RolloutManager.__init__
    # forever.  Keep at 1800 unless you intentionally need a longer
    # warm-up (e.g. cold weight load over slow network).
    # ------------------------------------------------------------
)

# ============================================================
# 2026-05-29: MoE all-to-all backend (deepep) — env-gated, default OFF
# ============================================================
# Root finding from the rollout-slowdown analysis: the live rollout
# engine ran with ``moe_a2a_backend='none'`` while the official
# ``scripts/run-glm5-744B-A40B.sh`` sets ``--sglang-moe-a2a-backend
# deepep --sglang-deepep-mode auto``.  With EP=32 spread across 4 nodes,
# every MoE layer does a cross-node expert dispatch/combine every decode
# step; the ``none`` path uses the generic (allgather/reduce) dispatch
# which is latency-bound at the small batches this workload runs at
# (per-DP-rank #running-req ~5), and is a prime suspect for the
# ~196 ms/token single-request decode floor.
#
# deepep's ``low_latency`` mode is purpose-built for the decode phase
# (small batch, latency-critical), unlike ``normal``/``auto`` which
# favour large-batch prefill throughput.
#
# Default is ``none`` to preserve the current STABLE baseline — deepep
# also needs the NVSHMEM runtime env and pulls in a different MoE kernel
# path, which interacts with the cuda-graph + release/resume cycle that
# caused prior illegal-access crashes.  Therefore: validate it in the
# Phase-0 standalone benchmark (tests_sweagent/bench/) FIRST, then flip
# the env var on for a live run:
#   SLIME_SGLANG_MOE_A2A_BACKEND=deepep ./run-sweagent-glm5.1-744B-A40B-grpo.sh
# ============================================================
# 2026-05-29: DP-attention args — gated on SLIME_SGLANG_ENABLE_DP_ATTENTION
# ============================================================
if [ "${SLIME_SGLANG_ENABLE_DP_ATTENTION}" = "1" ]; then
    SGLANG_ARGS+=(--sglang-enable-dp-attention)
    SGLANG_ARGS+=(--sglang-dp-size "${SLIME_SGLANG_DP_SIZE:-4}")
    SGLANG_ARGS+=(--sglang-enable-dp-lm-head)
    echo "[slime-sweagent] DP-attention = ON (dp_size=${SLIME_SGLANG_DP_SIZE:-4} on ${SLIME_SGLANG_GPUS_PER_ENGINE}-GPU engine ⇒ tp_attn=$(( SLIME_SGLANG_GPUS_PER_ENGINE / ${SLIME_SGLANG_DP_SIZE:-4} ))); per-DP-rank radix cache."
else
    # DP-attention OFF would shard attention by TP across all 64 engine
    # ranks.  For GLM-5.1 (MLA, single latent KV head) on this NSA
    # flashmla_sparse backend that trips the MHA_ONE_SHOT dense-head
    # assertion (tp_k_head_num==tp_q_head_num>1) and crashes every engine
    # at the first forward_extend — see the CORRECTION block above and the
    # 2026-05-29 train_20260529_140530 crash.  Fail fast with a clear
    # message instead of letting the operator wait 30 min for the cluster
    # of ConnectionError health-check timeouts that follow the crash.
    # 2026-06-02 CORRECTION (benchmark-validated): the MHA_ONE_SHOT assertion
    # does NOT fire for engines with TP<=16. The standalone serving sweep
    # fp8nccl16 (TP16, NSA flashmla_sparse prefill + fa3 decode, NO dp-attn)
    # served the FULL conc{1..64} x ctx{1K..64K} matrix 30/30 with prefill on
    # every cell — proving TP16 attention + single replicated MLA KV head is
    # fine without dp-attention. The crash the original guard cites was at
    # TP=32/64. So: allow dp-attn=0 for engines <=16 GPU; keep the hard fail
    # for the larger (>=32 GPU) engines where it genuinely asserts.
    if [ "${SLIME_SGLANG_GPUS_PER_ENGINE}" -le 16 ]; then
        echo "[slime-sweagent] DP-attention = OFF on a ${SLIME_SGLANG_GPUS_PER_ENGINE}-GPU engine (benchmark-validated TP<=16 NSA path; fp8nccl16 served 30/30). Cache locality from cache_aware/consistent_hashing routing."
    else
        echo "[slime-sweagent] FATAL: SLIME_SGLANG_ENABLE_DP_ATTENTION=0 is incompatible with GLM-5.1 MLA+NSA on a ${SLIME_SGLANG_GPUS_PER_ENGINE}-GPU engine (TP>16)." >&2
        echo "[slime-sweagent]   The NSA flashmla_sparse prefill kernel asserts MHA_ONE_SHOT 'tp_k_head_num==tp_q_head_num>1', which TP=${SLIME_SGLANG_GPUS_PER_ENGINE} attention cannot satisfy (single MLA KV head)." >&2
        echo "[slime-sweagent]   DP-attention is REQUIRED here. Unset SLIME_SGLANG_ENABLE_DP_ATTENTION (defaults to 1) or set =1." >&2
        exit 1
    fi
fi

SLIME_SGLANG_MOE_A2A_BACKEND="${SLIME_SGLANG_MOE_A2A_BACKEND:-none}"
if [ "${SLIME_SGLANG_MOE_A2A_BACKEND}" != "none" ]; then
    SGLANG_ARGS+=(--sglang-moe-a2a-backend "${SLIME_SGLANG_MOE_A2A_BACKEND}")
    # Per-group deepep_mode (prefill normal / decode low_latency) lives in --sglang-config overrides.
    if [ -z "${SLIME_SGLANG_CONFIG:-}" ]; then
        SGLANG_ARGS+=(--sglang-deepep-mode "${SLIME_SGLANG_DEEPEP_MODE:-low_latency}")
    fi
    # deepep / NVSHMEM runtime env (mirrors run-glm5-744B-A40B.sh).  These
    # are consumed by the SGLang engine process; exporting here ensures
    # they reach the colocated engines launched by train.py.
    export NVSHMEM_DISABLE_NCCL="${NVSHMEM_DISABLE_NCCL:-1}"
    export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK="${SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK:-32}"
    echo "[slime-sweagent] SGLang MoE a2a backend = ${SLIME_SGLANG_MOE_A2A_BACKEND} (deepep-mode=${SLIME_SGLANG_DEEPEP_MODE:-low_latency})"
fi

# ============================================================
# 2026-05-17: SGLang stability mitigations (CUDA illegal-access crash)
# ============================================================
# Triggered by the 17:47 run that crashed at step 22 offload:
#   * 20:07:30  pid 15686 (10.201.253.192) TP1  CUDA error: illegal memory
#               access in qwen3_moe.forward_normal → all_reduce
#   * 20:36:50  pid 1325  (10.201.211.105) TP0  CUDA error: illegal memory
#               access in logits_processor → _get_pruned_states
#   Both surfaced asynchronously at the next sync point; root cause is most
#   likely the un-tuned default Triton MoE kernel config on H200 (sglang
#   startup explicitly warns "Config file not found at
#   ../triton_3_5_1/E=128,N=96,device_name=NVIDIA_H200.json", same for
#   the corresponding _down.json) plus the cuda-graph + release/resume
#   memory cycle persisting stale captures across the ~22 weight syncs
#   that happened before the crash.
# ------------------------------------------------------------
# (a) Disable SGLang's decode-time cuda graph.  This eliminates the
#     "captured kernel sequence references stale GPU addresses across
#     release_memory_occupation / resume_memory_occupation cycles"
#     failure mode entirely — every decode forward now runs eagerly
#     (CPU-side kernel launch each step) and so always sees fresh
#     pointers.  Prefill already runs eager (``cuda graph: False`` in
#     decode logs), so this only affects decode.
#
#     Cost: ~25-35 % inference throughput on long-tail decode batches.
#     Acceptable here because rollout wall-clock is currently
#     dominated by SWE-Agent subprocess + AGS sandbox latency (per-turn
#     5-30 s), not raw decode speed.
#
#     Restore (after tuned MoE config is generated, see below):
#       SLIME_SGLANG_DISABLE_CUDA_GRAPH=0 ./script
#
#     Root-cause fix (one-off, eliminates need for this knob):
#       cd /sgl-workspace/sglang
#       python benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton.py \
#         --model "${HF_MODEL_PATH}" --tp-size 8 --dtype auto
#     This writes the missing
#     ``triton_3_5_1/E=128,N=96,device_name=NVIDIA_H200{,_down}.json``
#     under sglang's installed package; next launch loads tuned kernels.
SLIME_SGLANG_DISABLE_CUDA_GRAPH="${SLIME_SGLANG_DISABLE_CUDA_GRAPH:-0}"
if [ "${SLIME_SGLANG_DISABLE_CUDA_GRAPH}" = "1" ]; then
    SGLANG_ARGS+=(--sglang-disable-cuda-graph)
    echo "[slime-sweagent] SGLang cuda-graph DISABLED (illegal-access crash mitigation)"
fi

# (b) flush_cache drain budget during offload.  ``flush_cache`` polls
#     ``GET /flush_cache`` once per second up to ``max_retries`` times;
#     a 400 ("pending requests") just retries, while a real dead engine
#     short-circuits via the separate ``SLIME_SGLANG_FLUSH_CACHE_CONN_ERROR_S``
#     ConnectionError budget — so the retry count below only bounds the
#     *healthy-but-busy* case.
#
#     2026-05-29: restored to 180 (≈3 min).  The earlier fail-fast value
#     of 30 (≈30 s) mis-fired on this workload: at offload a few long-tail
#     SWE-Agent ``/generate`` requests (up to ROLLOUT_MAX_RESPONSE_LEN
#     tokens, tail decode ~20 tok/s) were still in flight on otherwise
#     healthy engines (#running-req 1-3, still serving 200 OK), so
#     ``flush_cache`` got 400 for 30 s straight and crashed the whole job
#     with ``Timeout while flushing cache after 30 attempts`` in
#     ``RolloutManager.offload`` (train_20260529_140948 step 21).  Dead
#     engines still recover quickly via the ConnectionError budget, so
#     180 does NOT reintroduce the old 15-min dead-engine stall.
#
#     Read by ``slime/backends/sglang_utils/sglang_engine.py::flush_cache``
#     (line 356).  Must be exported BEFORE TRAIN_ENV_VARS_JSON is built
#     because slime forwards the explicit train-env-vars list to the
#     MegatronTrainRayActor processes; the SGLang engine actor inherits
#     from the cluster runtime_env above.
export SLIME_SGLANG_FLUSH_CACHE_RETRIES="${SLIME_SGLANG_FLUSH_CACHE_RETRIES:-180}"

# 2026-06-04: kept at 3600 (bumped from 1800) as startup headroom for PD-v2 mooncake
#   on 512 GPU / 64 nodes — mooncake's EFA KV-buffer registration is genuinely slow
#   (~825 MB chunk = 5000-8000 ms × many, per the prefill worker.err EFA logs).
#   NOTE: a bigger timeout was NOT what fixed train_20260604_105245.  The real cause of
#   that run's health-timeout was the tokenizer_worker_num=8 uvicorn-multiworker bug:
#   uvicorn.run(workers=8) forks workers that do `os.fdopen(stdin_fileno)`, which throws
#   `OSError: [Errno 9] Bad file descriptor` because Ray actors have stdin closed, so the
#   HTTP server respawned its workers forever (3631x) and never served /health.  Fixed by
#   setting tokenizer_worker_num=1 in the --sglang-config YAML (data_analysis/sglang_server/
#   yaml/glm-5-rl-fp8-pd-v2-3p1d.yaml).  Leaving the timeout at 3600 only buys mooncake
#   registration headroom; engines that are truly dead still fail fast via the per-poll
#   ConnectionError path, so this ceiling does not mask crashes.
export SLIME_SGLANG_HEALTHY_WAIT_TIMEOUT_S="${SLIME_SGLANG_HEALTHY_WAIT_TIMEOUT_S:-3600}"

MISC_ARGS=(
    --colocate
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --attention-backend flash
    --use-fault-tolerance
    # PD eval mis-kill guard (Run #4 root cause, train_20260605_002945 L13249):
    #   under 64-way eval + long context the prefill detokenizer briefly stalls
    #   (last_heartbeat lag ~20s+) the instant 500 prompts hit. The old window
    #   (interval=60 / timeout=120) tripped health_monitor.health_generate, which
    #   ray.kill'd a live PD prefill engine (index 16/17). The killed prefill's
    #   :15002 bootstrap server died with it → router PD path hit it
    #   (RemoteProtocolError) and every decode already in KVPoll.Bootstrapping
    #   timed out after 300s then flooded /query_dp_ranks until the local
    #   ephemeral port range exhausted (Errno 99). Widen the window to tolerate
    #   transient detokenizer stalls and align with SGLang's own 300s scheduler
    #   watchdog; truly dead engines still fail fast via the per-poll
    #   ConnectionError path, so a bigger timeout does NOT mask real crashes.
    --rollout-health-check-interval "${SLIME_ROLLOUT_HEALTH_CHECK_INTERVAL:-120}"
    --rollout-health-check-timeout "${SLIME_ROLLOUT_HEALTH_CHECK_TIMEOUT:-300}"
    --rollout-health-check-first-wait "${SLIME_ROLLOUT_HEALTH_CHECK_FIRST_WAIT:-300}"
    # Require N consecutive failed probes before killing an engine, so one
    # transient detokenizer stall under 1024/2048-concurrent PD serving does not
    # mis-kill a live prefill (train_20260605_002945 root cause).
    --rollout-health-check-failure-threshold "${SLIME_ROLLOUT_HEALTH_CHECK_FAILURE_THRESHOLD:-2}"
)

# ============================================================
# Ray runtime env
# ============================================================
TRAIN_ENV_JSON=$(cat <<EOF
{
  "env_vars": {
    "PYTHONPATH": "/root/Megatron-LM/:${REPO_ROOT}",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "NCCL_CUMEM_ENABLE": "0",
    "INDEXER_ROPE_NEOX_STYLE": "0",
    "SLIME_SWE_AGENT_LOOP_CONFIG": "${SLIME_SWE_AGENT_LOOP_CONFIG}",
    "SLIME_SWE_AGENT_REWARD_MODE": "${SLIME_SWE_AGENT_REWARD_MODE}",
    "SLIME_SWE_AGENT_CONCURRENCY": "${SLIME_SWE_AGENT_CONCURRENCY}",
    "SLIME_SWE_AGENT_REWARD_TEST_TIMEOUT": "${SLIME_SWE_AGENT_REWARD_TEST_TIMEOUT}",
    "SLIME_SWE_AGENT_REWARD_MAX_RETRIES": "${SLIME_SWE_AGENT_REWARD_MAX_RETRIES}",
    "SLIME_SWE_AGENT_REWARD_WALL_TIMEOUT": "${SLIME_SWE_AGENT_REWARD_WALL_TIMEOUT}",
    "SLIME_SWE_AGENT_PROJECT_NAME": "${SLIME_SWE_AGENT_PROJECT_NAME}",
    "SLIME_SWE_AGENT_EXPERIMENT": "${SLIME_SWE_AGENT_EXPERIMENT}",
    "SLIME_EVAL_RETRY_DEADLINE_S": "${SLIME_EVAL_RETRY_DEADLINE_S:-0}",
    "SLIME_EVAL_STALL_TIMEOUT_S": "${SLIME_EVAL_STALL_TIMEOUT_S}",
    "SLIME_SWE_AGENT_SYNC_STALL_TIMEOUT_S": "${SLIME_SWE_AGENT_SYNC_STALL_TIMEOUT_S}",
    "SLIME_EVAL_DEADLINE_S": "${SLIME_EVAL_DEADLINE_S}",
    "SLIME_TOKEN_NATIVE_PER_MESSAGE_TIMEOUT_S": "${SLIME_TOKEN_NATIVE_PER_MESSAGE_TIMEOUT_S}",
    "SLIME_SWE_AGENT_SYNC_STEP_DEADLINE_S": "${SLIME_SWE_AGENT_SYNC_STEP_DEADLINE_S}",
    "SLIME_APPLY_CHAT_TEMPLATE_KWARGS_JSON": "${SLIME_APPLY_CHAT_TEMPLATE_KWARGS_JSON}",
    "VERL_AUTO_SUBMIT_DISCOUNT": "${VERL_AUTO_SUBMIT_DISCOUNT}",
    "VERL_SUBMIT_BONUS_REQUIRES_OUTCOME": "${VERL_SUBMIT_BONUS_REQUIRES_OUTCOME}",
    "VERL_TOOL_CALL_REWARD_WEIGHT": "${VERL_TOOL_CALL_REWARD_WEIGHT}",
    "VERL_SUBMIT_BONUS_VALUE": "${VERL_SUBMIT_BONUS_VALUE}",
    "VERL_BINARIZE_OUTCOME_REWARD": "${VERL_BINARIZE_OUTCOME_REWARD}",
    "VERL_REWARD_TESTEXEC_SHAPED": "${VERL_REWARD_TESTEXEC_SHAPED}",
    "VERL_REWARD_TESTEXEC_SHAPED_W_F2P": "${VERL_REWARD_TESTEXEC_SHAPED_W_F2P}",
    "VERL_REWARD_TESTEXEC_SHAPED_W_P2P": "${VERL_REWARD_TESTEXEC_SHAPED_W_P2P}",
    "VERL_RESTORE_OVERLENGTH_ZERO_MASK": "${VERL_RESTORE_OVERLENGTH_ZERO_MASK}",
    "VERL_MAX_TOOL_RESPONSE_CHARS": "${VERL_MAX_TOOL_RESPONSE_CHARS}",
    "VERL_TOOL_RESPONSE_TRUNCATE_SIDE": "${VERL_TOOL_RESPONSE_TRUNCATE_SIDE}",
    "SLIME_SGLANG_MAX_REQUEST_TOKENS": "${SLIME_SGLANG_MAX_REQUEST_TOKENS}",
    "VERL_MAX_MODEL_LEN": "${VERL_MAX_MODEL_LEN}",
    "VERL_BUDGET_WARN_TURN_RATIO": "${VERL_BUDGET_WARN_TURN_RATIO}",
    "VERL_BUDGET_WARN_TOKEN_RATIO": "${VERL_BUDGET_WARN_TOKEN_RATIO}",
    "VERL_ENABLE_REPEAT_PENALTY": "${VERL_ENABLE_REPEAT_PENALTY}",
    "VERL_REPEAT_PENALTY_THRESHOLD": "${VERL_REPEAT_PENALTY_THRESHOLD}",
    "VERL_REPEAT_PENALTY_PER_EXTRA": "${VERL_REPEAT_PENALTY_PER_EXTRA}",
    "VERL_REPEAT_PENALTY_CAP": "${VERL_REPEAT_PENALTY_CAP}",
    "VERL_ENABLE_DEGENERACY_FILTER": "${VERL_ENABLE_DEGENERACY_FILTER}",
    "VERL_DEGENERACY_LEN_RATIO": "${VERL_DEGENERACY_LEN_RATIO}",
    "VERL_DEGENERACY_TAIL_TOKENS": "${VERL_DEGENERACY_TAIL_TOKENS}",
    "VERL_DEGENERACY_MAX_RUN": "${VERL_DEGENERACY_MAX_RUN}",
    "VERL_DEGENERACY_UNIQUE_RATIO": "${VERL_DEGENERACY_UNIQUE_RATIO}",
    "VERL_DEGENERACY_NGRAM_LEN": "${VERL_DEGENERACY_NGRAM_LEN}",
    "VERL_DEGENERACY_NGRAM_REPEAT": "${VERL_DEGENERACY_NGRAM_REPEAT}",
    "VERL_ENABLE_SCRIPT_MIX_FILTER": "${VERL_ENABLE_SCRIPT_MIX_FILTER}",
    "VERL_DEGENERACY_NONLATIN_RATIO": "${VERL_DEGENERACY_NONLATIN_RATIO}",
    "VERL_DEGENERACY_NONLATIN_MAX_RUN": "${VERL_DEGENERACY_NONLATIN_MAX_RUN}",
    "VERL_DEGENERACY_DISTINCT_SCRIPTS": "${VERL_DEGENERACY_DISTINCT_SCRIPTS}",
    "VERL_DEGENERACY_MIN_TEXT_CHARS": "${VERL_DEGENERACY_MIN_TEXT_CHARS}",
    "VERL_REPEAT_MASK_ZERO_THRESHOLD": "${VERL_REPEAT_MASK_ZERO_THRESHOLD}",
    "VERL_ENABLE_LID_FILTER": "${VERL_ENABLE_LID_FILTER}",
    "VERL_FASTTEXT_LID_PATH": "${VERL_FASTTEXT_LID_PATH}",
    "VERL_LID_TARGET_LANG": "${VERL_LID_TARGET_LANG}",
    "VERL_LID_MIN_WORDS": "${VERL_LID_MIN_WORDS}",
    "VERL_LID_NON_TARGET_THRESHOLD": "${VERL_LID_NON_TARGET_THRESHOLD}",
    "VERL_LID_LOW_CONF_THRESHOLD": "${VERL_LID_LOW_CONF_THRESHOLD}",
    "VERL_LID_MIN_TEXT_CHARS": "${VERL_LID_MIN_TEXT_CHARS}",
    "VERL_LID_NON_TARGET_RATIO_TRIGGER": "${VERL_LID_NON_TARGET_RATIO_TRIGGER}",
    "VERL_LID_LOW_CONF_RATIO_TRIGGER": "${VERL_LID_LOW_CONF_RATIO_TRIGGER}",
    "VERL_LID_MIN_LINES_SCORED": "${VERL_LID_MIN_LINES_SCORED}",
    "VERL_ENABLE_SCRIPT_MIX_PENALTY": "${VERL_ENABLE_SCRIPT_MIX_PENALTY}",
    "VERL_SCRIPT_MIX_PENALTY_PER_DISTINCT": "${VERL_SCRIPT_MIX_PENALTY_PER_DISTINCT}",
    "VERL_SCRIPT_MIX_PENALTY_PER_RUN": "${VERL_SCRIPT_MIX_PENALTY_PER_RUN}",
    "VERL_SCRIPT_MIX_PENALTY_PER_RATIO_PCT": "${VERL_SCRIPT_MIX_PENALTY_PER_RATIO_PCT}",
    "VERL_SCRIPT_MIX_PENALTY_CAP": "${VERL_SCRIPT_MIX_PENALTY_CAP}",
    "VERL_SCRIPT_MIX_PENALTY_MIN_CHARS": "${VERL_SCRIPT_MIX_PENALTY_MIN_CHARS}",
    "VERL_SCRIPT_MIX_MASK_ZERO_DISABLE": "${VERL_SCRIPT_MIX_MASK_ZERO_DISABLE}",
    "VERL_TOOL_PARSER_FORMAT": "${SGLANG_TOOL_CALL_PARSER}",
    "SLIME_SWE_AGENT_ENABLE_TOKEN_NATIVE": "${SLIME_SWE_AGENT_ENABLE_TOKEN_NATIVE}",
    "SLIME_SWE_AGENT_TRACE_WORKER_IDS": "${SLIME_SWE_AGENT_TRACE_WORKER_IDS}",
    "VERL_TOKENIZER": "${VERL_TOKENIZER}",
    "HF_MODEL_PATH": "${HF_MODEL_PATH}",
    "ROLLOUT_FILTER_RATIO": "${ROLLOUT_FILTER_RATIO:-0.99}",
    "ROLLOUT_FILTER_KEEPALL_STD_POSITIVE_GATE_RATIO": "${ROLLOUT_FILTER_KEEPALL_STD_POSITIVE_GATE_RATIO:-0.5}",
    "SLIME_SGLANG_FLUSH_CACHE_RETRIES": "${SLIME_SGLANG_FLUSH_CACHE_RETRIES:-180}",
    "SLIME_SGLANG_HEALTHY_WAIT_TIMEOUT_S": "${SLIME_SGLANG_HEALTHY_WAIT_TIMEOUT_S:-3600}",
    "SLIME_SGLANG_ENABLE_DP_ATTENTION": "${SLIME_SGLANG_ENABLE_DP_ATTENTION:-1}",
    "TENCENTCLOUD_SECRET_ID": "${TENCENTCLOUD_SECRET_ID:-}",
    "TENCENTCLOUD_SECRET_KEY": "${TENCENTCLOUD_SECRET_KEY:-}",
    "TENCENTCLOUD_ROLE_ARN": "${TENCENTCLOUD_ROLE_ARN:-}"
  }
}
EOF
)

# ============================================================
# Start/attach Ray runtime
# ============================================================
if [ "${USE_EXTERNAL_RAY}" = "0" ] && [ "${RAY_HEAD_PRESTARTED}" = "0" ]; then
    # Standalone mode (scenario C): this script owns Ray lifecycle.
    export MASTER_ADDR
    ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus 8 --disable-usage-stats
elif [ "${RAY_HEAD_PRESTARTED}" = "1" ]; then
    echo "[slime-sweagent] RAY_HEAD_PRESTARTED=1 (RAY_ADDRESS=${RAY_ADDRESS:-<unset>}); skipping local 'ray start --head'."
else
    echo "[slime-sweagent] USE_EXTERNAL_RAY=1, skip local ray start/stop and nested ray job submit."
fi

# ============================================================
# Start rollout_buffer server in the background
# ============================================================
pushd "${REPO_ROOT}/slime_plugins/rollout_buffer" >/dev/null
# Unset RAY_ADDRESS for the buffer process: run_ray_slime_rl.sh exports
# RAY_ADDRESS=http://127.0.0.1:8265 (dashboard URL) which causes
# ray.init(address="auto") inside generator._run_distributed to misdetect
# Ray Client mode and crash with "Module: http does not have ClientBuilder".
# The buffer must connect via GCS (auto-discovered from /tmp/ray), not the
# dashboard HTTP endpoint.
env -u RAY_ADDRESS nohup python3 buffer.py > "${BUFFER_LOG}" 2>&1 &
BUFFER_PID=$!
popd >/dev/null
echo "[slime-sweagent] rollout_buffer server started (pid=${BUFFER_PID}, log=${BUFFER_LOG})"

cleanup() {
    echo "[slime-sweagent] cleanup: killing buffer server (pid=${BUFFER_PID})"
    kill -TERM "${BUFFER_PID}" 2>/dev/null || true
    sleep 2
    kill -KILL "${BUFFER_PID}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# Wait for buffer to be responsive before submitting the Ray job.
for i in $(seq 1 30); do
    if curl -fsS "${ROLLOUT_BUFFER_URL}/get_rollout_data" -X POST -d '{}' -H 'Content-Type: application/json' >/dev/null 2>&1; then
        break
    fi
    sleep 2
done

# ============================================================
# Launch train.py (standalone mode uses ray job submit, external mode runs directly)
# ============================================================
# With --colocate, do not pass --rollout-num-gpus: slime sets it to
# actor_num_nodes * actor_num_gpus_per_node (matches run-qwen3-30B-A3B.sh).
# 与 scripts/run-qwen3-30B-A3B-singlestep-wothink-0423.sh 对齐：把 NCCL/PG-NCCL
# watchdog 与 PYTHONPATH 等通过 slime 的 --train-env-vars 显式注入到
# MegatronTrainRayActor 的 runtime_env.env_vars。0423 能在同 yaml + 同 NCCL_*
# pod env 下跑通，而 sweagent 之前没传这串 → 是两个脚本最后剩下的一个差异。
#
# IMPORTANT (2026-05-10): the bash-level ``export PYTORCH_CUDA_ALLOC_CONF``
# at the top of this script does NOT propagate to Ray actors — slime
# spawns each ``MegatronTrainRayActor`` in its own runtime env whose
# environment variables are taken from this ``--train-env-vars`` JSON
# (see ``slime/ray/actor_group.py:62``).  Always add memory-allocator
# tweaks here, NOT just as a bash export.
#
# DO NOT use ``expandable_segments:True`` here — it crashes
# ``torch_memory_saver._sanity_checks`` (the backbone of slime's
# ``--colocate`` offload).  The 2026-05-10 12:35 run died at actor
# init for exactly this reason.  Use ``max_split_size_mb`` +
# ``garbage_collection_threshold`` instead — both are torch_memory_saver
# compatible and recover most of the fragmentation relief.
PYTORCH_CUDA_ALLOC_CONF_VAL="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:512,garbage_collection_threshold:0.9}"
# 2026-05-10: ``SLIME_MEMORY_EFFICIENT_ENTROPY`` is read inside the
# Ray actor process by ``slime/utils/ppo_utils.py::compute_entropy_
# from_logits``; the bash export above does NOT propagate (same
# reason as PYTORCH_CUDA_ALLOC_CONF — slime spawns each
# ``MegatronTrainRayActor`` with an explicit ``runtime_env.env_vars``
# from this JSON).  Always pin the value here so the actor sees it.
TRAIN_ENV_VARS_JSON='{"PYTHONPATH":"/root/Megatron-LM/","CUDA_DEVICE_MAX_CONNECTIONS":"1","NCCL_CUMEM_ENABLE":"0","INDEXER_ROPE_NEOX_STYLE":"0","TORCH_NCCL_ASYNC_ERROR_HANDLING":"1","TORCH_NCCL_DESYNC_DEBUG":"1","TORCH_NCCL_TRACE_BUFFER_SIZE":"2000","TORCH_NCCL_DUMP_ON_TIMEOUT":"1","NCCL_DEBUG":"'"${NCCL_DEBUG:-WARN}"'","PYTORCH_CUDA_ALLOC_CONF":"'"${PYTORCH_CUDA_ALLOC_CONF_VAL}"'","SLIME_MEMORY_EFFICIENT_ENTROPY":"'"${SLIME_MEMORY_EFFICIENT_ENTROPY:-1}"'"}'
echo "[slime-sweagent] train env-vars: ${TRAIN_ENV_VARS_JSON}"

# ============================================================
# SGLang router policy — prefix-cache / session affinity for multi-turn.
# ============================================================
# Multi-turn SWE-Agent re-sends a GROWING history every turn.  The live
# 3P1D runs measured only ~20.7% prefix-cache hit (median 0%, 86% of
# >2K-token prefills FULLY COLD): without affinity each turn re-prefills
# the whole history on a cold worker — a large, previously unmeasured
# chunk of rollout wall-clock (prefill, not decode).
#
# The fix is to pin every turn of one episode to the SAME worker so its
# radix/prefix cache stays warm.  HOW we pin differs by topology:
#
#   * Non-PD (plain FP8, single shared engine pool): ``cache_aware``
#     routes by request CONTENT prefix (radix tree).  Works for the
#     text/prefix path and is the safe default here.
#
#   * PD-disaggregation (token-native ``input_ids`` payload): cache_aware
#     keys off ``extract_text_for_routing``, which has no text to hash for
#     an input_ids body, so it degrades toward random.  The token-native
#     bridge instead emits an ``X-SMG-Routing-Key`` header (= the episode
#     ``session_id``; see agent_loop.py::_forward_generate_to_sglang).
#     That header is honoured ONLY by the ``consistent_hashing`` policy,
#     which hashes the routing key to a stable worker → true per-episode
#     pinning regardless of payload shape.
#
# HISTORY / VERSION NOTE (supersedes the 2026-05-29 comment): an earlier
# attempt to pass ``consistent_hashing`` crashed the 512-GPU run at
# startup because the THEN-bundled sgl-router argparse only accepted
# {random, round_robin, cache_aware, power_of_two, manual}.  The CURRENT
# training image (sgl-model-gateway 0.3.2, nightly-dev-20260530a) DOES
# accept consistent_hashing / prefix_hash for --router-policy and the PD
# split flags --router-prefill-policy / --router-decode-policy (verified
# in-container against the live RouterArgs.add_cli_args parser).  So the
# crash root-cause no longer applies on this image.
#
# Verify affinity is actually firing via the router's Prometheus metrics
# (port logged at launch, /metrics):
#   smg_consistent_hashing_policy_branch_total{branch="routing_key_hit"}  # up = pinned
#   smg_consistent_hashing_policy_branch_total{branch="random_fallback"}  # high = key ignored / degraded
#   smg_worker_routing_keys_active
#
# NOTE: with dp-attention ON the request may still land on a different DP
# rank inside the chosen engine (each rank has its own radix cache), so
# the full benefit needs dp-attention OFF (SLIME_SGLANG_ENABLE_DP_ATTENTION=0).
#
# Env overrides:
#   SLIME_SGLANG_ROUTER_POLICY        — force the (non-PD or fallback) policy
#   SLIME_SGLANG_ROUTER_PREFILL_POLICY/SLIME_SGLANG_ROUTER_DECODE_POLICY — PD per-side
# (ROUTER_ARGS is assembled AFTER the PD-detection block below so it can
#  pick the topology-correct default.)

# ============================================================
# PD (prefill/decode) disaggregation - env-gated, default OFF.
# ============================================================
# PD V2 3P:1D — --sglang-config (heterogeneous prefill/decode overrides).
# ============================================================
# Legacy --prefill-num-servers cannot express per-group decode dp-attn overrides; use YAML.
# Total rollout GPUs in yaml MUST equal colocate rollout_num_gpus (512): 384P + 128D (3:1, no placeholder).
if [ -n "${SLIME_SGLANG_CONFIG:-}" ]; then
    SGLANG_ARGS+=(--sglang-config "${SLIME_SGLANG_CONFIG}")
    if [ -n "${SLIME_DISAGG_TRANSFER_BACKEND:-}" ]; then
        SGLANG_ARGS+=(--sglang-disaggregation-transfer-backend "${SLIME_DISAGG_TRANSFER_BACKEND}")
    fi
    echo "[slime-sweagent] PD V2 ON: sglang_config=${SLIME_SGLANG_CONFIG}, transfer_backend=${SLIME_DISAGG_TRANSFER_BACKEND:-mooncake}"
elif [ -n "${SLIME_PREFILL_NUM_SERVERS:-}" ]; then
    ROLLOUT_ARGS+=(--prefill-num-servers "${SLIME_PREFILL_NUM_SERVERS}")
    if [ -n "${SLIME_DISAGG_TRANSFER_BACKEND:-}" ]; then
        SGLANG_ARGS+=(--sglang-disaggregation-transfer-backend "${SLIME_DISAGG_TRANSFER_BACKEND}")
    fi
    echo "[slime-sweagent] PD legacy ON: prefill_num_servers=${SLIME_PREFILL_NUM_SERVERS}"
fi

# ── Assemble ROUTER_ARGS now that PD mode (if any) is known. ────────────
# PD is ON when a --sglang-config (V2) or --prefill-num-servers (legacy)
# was supplied above.
if [ -n "${SLIME_SGLANG_CONFIG:-}" ] || [ -n "${SLIME_PREFILL_NUM_SERVERS:-}" ]; then
    _SLIME_PD_ON=1
else
    _SLIME_PD_ON=0
fi

if [ "${_SLIME_PD_ON}" = "1" ]; then
    # PD: pin episodes via X-SMG-Routing-Key → consistent_hashing on BOTH
    # sides (prefill is where the cold re-prefill cost lives; decode kept
    # consistent too so a session's KV stays put).  Overridable per-side.
    _ROUTER_PREFILL_POLICY="${SLIME_SGLANG_ROUTER_PREFILL_POLICY:-consistent_hashing}"
    _ROUTER_DECODE_POLICY="${SLIME_SGLANG_ROUTER_DECODE_POLICY:-consistent_hashing}"
    # Top-level --router-policy is the PD fallback / non-overridden default.
    _ROUTER_POLICY="${SLIME_SGLANG_ROUTER_POLICY:-consistent_hashing}"
    ROUTER_ARGS=(
        --router-policy "${_ROUTER_POLICY}"
        --router-prefill-policy "${_ROUTER_PREFILL_POLICY}"
        --router-decode-policy "${_ROUTER_DECODE_POLICY}"
    )
    echo "[slime-sweagent] PD router affinity: policy=${_ROUTER_POLICY} prefill=${_ROUTER_PREFILL_POLICY} decode=${_ROUTER_DECODE_POLICY} (X-SMG-Routing-Key per-episode pinning)"
else
    # Non-PD single pool: cache_aware (content-prefix radix) is the right
    # affinity choice; consistent_hashing would ignore prefix structure.
    _ROUTER_POLICY="${SLIME_SGLANG_ROUTER_POLICY:-cache_aware}"
    ROUTER_ARGS=(--router-policy "${_ROUTER_POLICY}")
    echo "[slime-sweagent] non-PD router policy: ${_ROUTER_POLICY}"
fi

TRAIN_CMD=(
   python3 "${REPO_ROOT}/train.py"
   --actor-num-nodes "${ACTOR_NUM_NODES:-64}"
   --actor-num-gpus-per-node 8
   "${MODEL_ARGS[@]}"
   "${CKPT_ARGS[@]}"
   "${ROLLOUT_ARGS[@]}"
   "${OPTIMIZER_ARGS[@]}"
   "${GRPO_ARGS[@]}"
   "${WANDB_ARGS[@]}"
   "${PERF_ARGS[@]}"
   "${EVAL_ARGS[@]}"
   "${SGLANG_ARGS[@]}"
   "${ROUTER_ARGS[@]}"
   --train-env-vars "${TRAIN_ENV_VARS_JSON}"
   "${MISC_ARGS[@]}"
)

# ============================================================
# Benchmark hook — tests_sweagent/bench (serving + agentic throughput)
# ============================================================
# When SLIME_BENCH_MODE is set, this script was launched by the bench
# orchestrator (tests_sweagent/bench/run_*_bench.sh via ray/run_ray_slime_rl.sh)
# rather than for real training.  Every arg array built above (MODEL/CKPT/
# ROLLOUT/SGLANG/ROUTER/...) is reused VERBATIM so the benchmarked engine
# topology is byte-for-byte identical to production; only the final launch
# diverges.  We dump the arrays to a sourceable env file and hand control to
# the orchestrator, which submits the engine-bring-up (serving) or a capped
# debug-rollout-only run (agentic) and drives the measurement.  Default
# (unset) preserves the normal training path below untouched.
if [ -n "${SLIME_BENCH_MODE:-}" ]; then
    export SLIME_BENCH_DIR="${SLIME_BENCH_DIR:-${SAVE_DIR}/bench/${BENCH_CONFIG_ID:-default}}"
    mkdir -p "${SLIME_BENCH_DIR}"
    _bench_launch_env="${SLIME_BENCH_DIR}/launch.env"
    {
        declare -p MODEL_ARGS CKPT_ARGS ROLLOUT_ARGS OPTIMIZER_ARGS GRPO_ARGS \
            WANDB_ARGS PERF_ARGS EVAL_ARGS SGLANG_ARGS ROUTER_ARGS MISC_ARGS
        printf 'REPO_ROOT=%q\n' "${REPO_ROOT}"
        printf 'SAVE_DIR=%q\n' "${SAVE_DIR}"
        printf 'ACTOR_NUM_NODES=%q\n' "${ACTOR_NUM_NODES:-64}"
        printf 'HF_MODEL_PATH=%q\n' "${HF_MODEL_PATH}"
        printf 'TRAIN_ENV_JSON=%q\n' "${TRAIN_ENV_JSON}"
        printf 'TRAIN_ENV_VARS_JSON=%q\n' "${TRAIN_ENV_VARS_JSON}"
        printf 'ROLLOUT_BUFFER_URL=%q\n' "${ROLLOUT_BUFFER_URL:-}"
        printf 'BUFFER_PID=%q\n' "${BUFFER_PID:-}"
    } > "${_bench_launch_env}"
    echo "[slime-sweagent] SLIME_BENCH_MODE=${SLIME_BENCH_MODE}: wrote ${_bench_launch_env}; handing off to bench orchestrator."
    case "${SLIME_BENCH_MODE}" in
        serving) exec bash "${REPO_ROOT}/tests_sweagent/bench/run_serving_bench.sh" ;;
        agentic) exec bash "${REPO_ROOT}/tests_sweagent/bench/run_agentic_bench.sh" ;;
        *) echo "[slime-sweagent] FATAL: unknown SLIME_BENCH_MODE='${SLIME_BENCH_MODE}' (expected serving|agentic)" >&2; exit 1 ;;
    esac
fi

# Diagnostic: dump NCCL/EFA env right before launching train.py so that, if
# SGLang's NCCL bootstrap still fails on a worker pod, we can confirm whether
# the K8s pod env (NCCL_SOCKET_IFNAME / FI_PROVIDER / NCCL_PROTO / ...)
# actually reached this shell. SGLangEngine actors then inherit these from
# the worker pod's raylet, not from this master shell, but a missing var here
# is a strong hint that the launcher / yaml lost the env.
echo "[slime-sweagent] env-snapshot before train.py:"
env | grep -E '^(NCCL_|FI_|GLOO_|TORCH_NCCL_|UCX_|CUDA_DEVICE_MAX_CONNECTIONS|RAY_ADDRESS)=' | sort || true

# 2026-05-10: explicit visibility for the algorithmic / memory knobs.
# These are the ones operators most often forget to ``export`` when
# starting via ``bash run_rl_32gpu.sh`` — this snapshot makes it
# trivial to confirm from the master log whether ENTROPY_COEF and
# SLIME_MEMORY_EFFICIENT_ENTROPY actually reached this shell (and
# therefore the actor via ``--train-env-vars``).  If you see
# ENTROPY_COEF=0.0 here but expected 0.001, you forgot the prefix.
echo "[slime-sweagent] algorithm/memory knobs:"
echo "  RL_ALGO=${RL_ALGO} (vanilla GRPO ⇒ expected 'grpo'; KL & entropy OFF below)"
echo "  ENTROPY_COEF=${ENTROPY_COEF} (0.0 ⇒ no entropy bonus)"
echo "  KL loss/penalty: --use-kl-loss OFF, --kl-loss-coef OFF, --kl-coef 0.0 (vanilla GRPO)"
echo "  SLIME_MEMORY_EFFICIENT_ENTROPY=${SLIME_MEMORY_EFFICIENT_ENTROPY:-<unset>}"
echo "  MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-16000 (default; matches RL-singlestep, full-recompute under PP=16+CP=4)}"
echo "  SLIME_SGLANG_GPUS_PER_ENGINE=${SLIME_SGLANG_GPUS_PER_ENGINE} (PD V2 3P:1D over all 512 GPU: 24×16P + 8×16D, no placeholder; per-engine PP=2 TP=8 dp=8 EP=${SLIME_SGLANG_EP_SIZE:-8}; BF16 KV / flashmla_sparse)"
echo "  SLIME_SGLANG_CONFIG=${SLIME_SGLANG_CONFIG:-<unset>}"
echo "  SLIME_SGLANG_ENABLE_DP_ATTENTION=${SLIME_SGLANG_ENABLE_DP_ATTENTION} (base; decode group overrides ON via yaml)"
echo "  SLIME_SGLANG_MEM_FRACTION_STATIC=${SLIME_SGLANG_MEM_FRACTION_STATIC:-0.68} (global; decode yaml override 0.58 for cuda-graph headroom on sgl0512; prefill 0.85)"
echo "  SLIME_DISAGG_TRANSFER_BACKEND=${SLIME_DISAGG_TRANSFER_BACKEND:-mooncake}"
echo "  MOONCAKE_PROTOCOL=${MOONCAKE_PROTOCOL:-efa} FI_HMEM_CUDA_USE_DMABUF=${FI_HMEM_CUDA_USE_DMABUF:-1}"
echo "  SLIME_SGLANG_PYTORCH_CUDA_ALLOC_CONF='${SLIME_SGLANG_PYTORCH_CUDA_ALLOC_CONF:-}' (SGLang actors; Megatron keeps PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF_VAL})"
echo "  ROLLOUT_MAX_RESPONSE_LEN=${ROLLOUT_MAX_RESPONSE_LEN} (default 60000 cumulative multi-turn response budget; hard_cap = ${ROLLOUT_MAX_RESPONSE_LEN} + 2*${ROLLOUT_MAX_PROMPT_LEN} = $((ROLLOUT_MAX_RESPONSE_LEN + 2 * ROLLOUT_MAX_PROMPT_LEN)))"
echo "  SLIME_SGLANG_MAX_REQUEST_TOKENS=${SLIME_SGLANG_MAX_REQUEST_TOKENS} (2026-05-25 imported from _entropy variant; client-side policy hard kill at this token ceiling — agent_loop raises prompt_exceeds_policy_budget instead of letting SGLang absorb a doomed long-prompt request; default = ROLLOUT_MAX_PROMPT_LEN + ROLLOUT_MAX_RESPONSE_LEN + 2048 = ${SLIME_SGLANG_MAX_REQUEST_TOKENS})"
echo "  VERL_MAX_MODEL_LEN=${VERL_MAX_MODEL_LEN} (2026-05-25 realigned to SLIME_SGLANG_MAX_REQUEST_TOKENS; soft budget warning now fires at ${VERL_BUDGET_WARN_TOKEN_RATIO}*${VERL_MAX_MODEL_LEN} = $((VERL_MAX_MODEL_LEN * 9 / 10)) tokens, giving ~$((VERL_MAX_MODEL_LEN / 10)) tokens grace before the hard kill at ${SLIME_SGLANG_MAX_REQUEST_TOKENS})"
echo "  SKIP_EVAL_BEFORE_TRAIN=${SKIP_EVAL_BEFORE_TRAIN} (1=skip; aligned w/ verl val_before_train=False)"
echo "  LOG_PROBS_CHUNK_SIZE=${LOG_PROBS_CHUNK_SIZE:-512 (default)}"
echo "  MEGATRON_CP=${MEGATRON_CP:-<default>}  MEGATRON_EP=${MEGATRON_EP:-<default>}"
echo "  PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF_VAL}"
echo "  SLIME_RL_UPGRADE_SGLANG=${SLIME_RL_UPGRADE_SGLANG:-0} (1=pip --no-deps sglang==0.5.10 for FP8 KV / PR #20606; set by kvfp8 script default)"
echo "  SLIME_SGLANG_DISABLE_CUDA_GRAPH=${SLIME_SGLANG_DISABLE_CUDA_GRAPH} (0=keep cuda graph ON; 1=eager decode — avoid unless debugging illegal-access)"
echo "  SLIME_SGLANG_FLUSH_CACHE_RETRIES=${SLIME_SGLANG_FLUSH_CACHE_RETRIES} (180 default; restored from 30 on 2026-05-29 — busy-but-healthy engines need time to drain long-tail /generate; dead engines still fail fast via the ConnectionError budget SLIME_SGLANG_FLUSH_CACHE_CONN_ERROR_S)"
echo "  SLIME_SWE_AGENT_CONCURRENCY=${SLIME_SWE_AGENT_CONCURRENCY} (default 256 since 2026-05-26 throughput recovery; rollback ladder: 192/128/96 — see SLIME_SWE_AGENT_CONCURRENCY block ~L408 for full history)"
echo "  reward stage: SLIME_SWE_AGENT_REWARD_TEST_TIMEOUT=${SLIME_SWE_AGENT_REWARD_TEST_TIMEOUT}s × (1 + SLIME_SWE_AGENT_REWARD_MAX_RETRIES=${SLIME_SWE_AGENT_REWARD_MAX_RETRIES}) ≤ SLIME_SWE_AGENT_REWARD_WALL_TIMEOUT=${SLIME_SWE_AGENT_REWARD_WALL_TIMEOUT}s (2026-05-26 tightened from 900/1800 → 600/1200; revert with SLIME_SWE_AGENT_REWARD_TEST_TIMEOUT=900 SLIME_SWE_AGENT_REWARD_WALL_TIMEOUT=1800)"
echo "  two-phase episode budget: SLIME_SWE_AGENT_WARMUP_TIMEOUT_S=${SLIME_SWE_AGENT_WARMUP_TIMEOUT_S}s (cold-start) + SLIME_SWE_AGENT_ACTIVE_TIMEOUT_S=${SLIME_SWE_AGENT_ACTIVE_TIMEOUT_S}s (post-first-LLM) = $((SLIME_SWE_AGENT_WARMUP_TIMEOUT_S + SLIME_SWE_AGENT_ACTIVE_TIMEOUT_S))s ≤ yaml swe_agent_timeout=7200s; max_steps=200 via ${SLIME_SWE_AGENT_LOOP_CONFIG:-swebench.fc.128k.yaml} → VERL_MAX_STEPS"
echo "  eval/sync timeouts: SLIME_EVAL_STALL_TIMEOUT_S=${SLIME_EVAL_STALL_TIMEOUT_S}s SLIME_SWE_AGENT_SYNC_STALL_TIMEOUT_S=${SLIME_SWE_AGENT_SYNC_STALL_TIMEOUT_S}s SLIME_EVAL_DEADLINE_S=${SLIME_EVAL_DEADLINE_S}s SLIME_SWE_AGENT_SYNC_STEP_DEADLINE_S=${SLIME_SWE_AGENT_SYNC_STEP_DEADLINE_S}s SLIME_TOKEN_NATIVE_PER_MESSAGE_TIMEOUT_S=${SLIME_TOKEN_NATIVE_PER_MESSAGE_TIMEOUT_S}s (stall=no-progress watchdog; deadlines=hard wall-clock caps; all 7200s-aligned with AGS sandbox max except token_native per-message recv)"

if [ "${USE_EXTERNAL_RAY}" = "1" ]; then
    # Mirror key runtime env vars that were previously injected via nested
    # ray job submit --runtime-env-json.
    export PYTHONPATH="/root/Megatron-LM/:${REPO_ROOT}"
    export CUDA_DEVICE_MAX_CONNECTIONS="1"
    export NCCL_CUMEM_ENABLE="0"
    export INDEXER_ROPE_NEOX_STYLE="0"
    export VERL_TOOL_PARSER_FORMAT="${SGLANG_TOOL_CALL_PARSER}"
    export ROLLOUT_FILTER_RATIO="${ROLLOUT_FILTER_RATIO:-0.99}"
    export ROLLOUT_FILTER_KEEPALL_STD_POSITIVE_GATE_RATIO="${ROLLOUT_FILTER_KEEPALL_STD_POSITIVE_GATE_RATIO:-0.5}"
    "${TRAIN_CMD[@]}"
else
    ray job submit --address="http://127.0.0.1:8265" \
      --runtime-env-json="${TRAIN_ENV_JSON}" \
      -- "${TRAIN_CMD[@]}"
fi
