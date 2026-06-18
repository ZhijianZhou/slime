# Claude Code AGS Training Example

This directory contains the AGS-oriented launchers, environment defaults, and
verification tools for running Claude Code based software-engineering RL with
slime. It extends the generic `examples/coding_agent_rl` path with the pieces
needed when each rollout sample runs in an AGS sandbox and calls back to a
slime-hosted Anthropic-compatible adapter.

Use this example when you want to train or evaluate a coding agent on
SWE-style tasks where the agent:

- boots a fresh sandbox per trial,
- runs Claude Code against a model served by slime/SGLang,
- captures the produced `git diff`,
- evaluates that diff in a clean sandbox, and
- returns token-level trajectories to slime for RL training.

The generic coding-agent loop lives in `examples/coding_agent_rl`. This
directory keeps the AGS deployment contract, production launchers, Claude Code
environment defaults, SWE-bench verification utilities, and cluster
reachability checks.

## Files

| File | Purpose |
| --- | --- |
| `README.md` | AGS deployment, launch, tuning, and verification notes. |
| `docs/reference/DATA_REQUIREMENTS.md` | Dataset schemas and metadata requirements for SWE rollout/eval rows. |
| `docs/reference/CLAUDE_CODE_ENV_VARS.md` | Claude Code environment variables and default policy. |
| `claude_code_env.sh` | Shared Claude Code environment defaults used by launchers. |
| `run_qwen36_35b_a3b_swe_4nodes_ags.sh` | Main multi-node AGS training launcher. |
| `run_swe484_eval_only_35b_ags.sh` | SWE-bench evaluation-only launcher. |
| `run_swe128_local_docker_timeline_35b_ags.sh` | Local Docker timeline/debug launcher for smaller SWE subsets. |
| `run_swe484_local_docker_timeline_35b_ags.sh` | Local Docker timeline/debug launcher for SWE-bench Verified scale. |
| `verify_gold_patches_pooled.py` | Fresh-sandbox gold-patch verifier for reward/eval metadata. |
| `swebench_rollout_metrics.py` | Aggregates rollout outputs into pass@k and per-problem metrics. |
| `visualize_rollout_timeline.py` | Builds timing views from rollout timeline logs. |

## Quick Start

1. Prepare the standard slime training environment, model checkpoint, and
   SGLang/Megatron conversion paths.
2. Prepare a SWE-style JSONL or parquet dataset that follows
   `docs/reference/DATA_REQUIREMENTS.md`.
3. Configure AGS credentials and Claude Code/runtime defaults. Start from
   `examples/coding_agent_rl/.env.example`, then apply
   `examples/claudecode-ags/claude_code_env.sh`.
4. Expose the Anthropic-compatible adapter to AGS sandboxes. In the HyperPod
   deployment used by this example, the public URL is provided by an ALB and is
   exported as `SLIME_ADAPTER_PUBLIC_URL` and `ANTHROPIC_BASE_URL`.
5. Run a reachability or one-sample rollout smoke before launching a full
   training/eval job.
6. Launch the appropriate script from this directory and keep the generated
   rollout dumps, timeline logs, and pass@k metrics with the run artifact.

For the common end-to-end training path, update the checkpoint, dataset,
runtime, and cluster-specific variables in:

```bash
examples/claudecode-ags/run_qwen36_35b_a3b_swe_4nodes_ags.sh
```

Then run it from the Ray head node:

```bash
cd slime
bash examples/claudecode-ags/run_qwen36_35b_a3b_swe_4nodes_ags.sh
```

For the shared adapter and sandbox contract, read
`examples/coding_agent_rl/README.md` first. Use this README for the AGS-specific
networking, timeout, concurrency, and verification details.

## Current status

The AGS callback path is verified:

```text
AGS sandbox
  -> public ALB
  -> nginx proxy pod 10.201.202.25:9002
  -> host docker-proxy 10.201.238.95:9002
  -> qy-dexterzhou-gpu0_1_2_3_4_5_6_7 container adapter
```

Successful public health check:

```bash
curl -fsS \
  http://k8s-raysyste-slimerec-19cd5c1e6b-1611303801.eu-north-1.elb.amazonaws.com/health
```

Expected response:

```json
{"ok": true, "path": "/health"}
```

Use the current ALB DNS from the helper script output. Do not keep using an old
ALB DNS after deleting/recreating the Ingress.

## Important IP distinction

- `10.201.238.95` is the host ENI IP. It belongs in nginx `proxy_pass` /
  upstream config only.
- `10.201.202.25` is the nginx proxy pod IP. It is the ALB TargetGroup target.

Do not try to register the host ENI IP directly as the ALB target. The bundled
HyperPod ALB controller only works reliably through a Kubernetes Service backend
and pod target in this cluster.

## HyperPod ALB controller requirement

The cluster is on Kubernetes 1.33+, where `EndpointSlice` is the modern API, but
the bundled HyperPod ALB controller still reconciles target registration from
legacy v1 `Endpoints`.

If the TargetGroup is empty and controller logs show an empty hash like
`47DEQpj8...` or `BackendNotFound: Endpoints "slime-recorder-host" not found`,
ensure the v1 `Endpoints` object exists and includes `targetRef` to the nginx
pod.

Use the fixer script:

```bash
REGION=eu-north-1 PORT=9002 \
bash slime/tests/codeagent/host_reachability/04_fix_slime_recorder_host_alb_targets.sh
```

The script:

- waits for the nginx proxy pod,
- writes v1 `Endpoints` with pod `targetRef`,
- applies the Ingress,
- checks TargetGroup health,
- recreates Ingress/TGB once if the target list remains empty,
- prints `SLIME_ADAPTER_PUBLIC_URL` and `ANTHROPIC_BASE_URL` on success.

## Host/container preflight

Before deploying or rechecking the ALB path:

```bash
CONTAINER=qy-dexterzhou-gpu0_1_2_3_4_5_6_7 PORT=9002 \
bash slime/tests/codeagent/host_reachability/01_check_docker_port.sh
```

Inside the container, the adapter/recorder must listen on `0.0.0.0:9002` and
serve `/health`.

## Launch env for official coding_agent_rl

When launching the official generate path, export the public URL as a complete
URL. This avoids incorrectly constructing `http://SLIME_HEAD_HOST:SHIM_PORT`
when the sandbox must use ALB port 80.

```bash
export SHIM_BIND_HOST=0.0.0.0
export SHIM_PORT=9002
export SLIME_ADAPTER_PUBLIC_URL=http://k8s-raysyste-slimerec-19cd5c1e6b-1611303801.eu-north-1.elb.amazonaws.com
export ANTHROPIC_BASE_URL="${SLIME_ADAPTER_PUBLIC_URL}"
```

`examples/coding_agent_rl/generate.py` now prefers
`SLIME_ADAPTER_PUBLIC_URL` and falls back to `SLIME_HEAD_HOST + SHIM_PORT`.

## AGS backend env

Use `examples/coding_agent_rl/.env.example` as the template. Key settings:

```bash
SLIME_AGENT_SANDBOX_BACKEND=ags
SWE_TOOLCHAIN_INSTALL_MODE=cos
SWE_CC_MODEL=slime-actor
```

AGS credentials can come from either exported `AGS_SECRET_ID` /
`AGS_SECRET_KEY` or an env file referenced by `SLIME_AGENT_AGS_ENV_FILE`.

## Claude Code environment defaults

`examples/coding_agent_rl/sandbox.py` injects Claude Code environment variables
inside the AGS/SWE-ReX shell before running `claude -p`. Use the `SWE_`-prefixed
names below to override them from the launcher:

For compact/window and tool-output tuning details, see
[`CLAUDE_CODE_ENV_VARS.md`](docs/reference/CLAUDE_CODE_ENV_VARS.md).
New launchers should use official Claude Code env names from
`.claude_code.env`; the `SWE_`-prefixed names below are kept as compatibility
fallbacks.

| Env | Default | Meaning |
| --- | ---: | --- |
| `SWE_CLAUDE_CODE_SKIP_PROMPT_HISTORY` | `1` | Disable local prompt history reads/writes so each trial is clean. |
| `SWE_CLAUDE_CODE_DISABLE_TERMINAL_TITLE` | `1` | Stop terminal-title escape sequences from entering logs/trajectories. |
| `SWE_CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING` | `1` | Avoid Claude Code adaptive-thinking heuristics for non-Claude SGLang model slugs. |
| `SWE_CLAUDE_CODE_MAX_OUTPUT_TOKENS` | `32768` | Claude Code per-request output cap. |
| `SWE_BASH_DEFAULT_TIMEOUT_MS` | `300000` | Default Bash tool timeout. |
| `SWE_BASH_MAX_TIMEOUT_MS` | `900000` | Maximum Bash tool timeout. |
| `SWE_BASH_MAX_OUTPUT_LENGTH` | `131072` | Maximum Bash tool output retained by Claude Code. |
| `SWE_CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS` | `0` | Passed as `CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS`; set to `1` only for runs that intentionally disable built-in agents. |
| `SWE_CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS` | unset | Optional file-read token cap. |
| `SWE_CLAUDE_CODE_MAX_RETRIES` | unset | Optional Claude Code API retry override. |
| `SWE_MAX_THINKING_TOKENS` | unset | Optional fixed thinking-token budget. |

## Concurrency limits

AGS has two independent limits:

- `SWE_BOOT_CONCURRENCY` limits sandbox boot plus COS/toolchain provisioning.
  The slot is released before Claude Code starts running.
- `--sglang-server-concurrency` limits running rollout trials. A running trial
  includes Claude Code, diff capture, eval, and cleanup.

For `rollout_batch_size=2` and `n_samples_per_prompt=4`, the rollout has 8
trials. Use `SWE_BOOT_CONCURRENCY=2` and `--sglang-server-concurrency 4` to
allow only 2 simultaneous AGS boots while up to 4 already-booted trials run.

## Sampling profiles

Use different sampling profiles for train and validation/eval:

| Mode | Temperature | Top-p | Top-k |
| --- | ---: | ---: | ---: |
| Train rollout | `1.0` | `1.0` | `-1` |
| Validation/eval | `0.6` | `0.95` | `20` |

The coding-agent adapter applies these as final overrides after Claude Code's
`/v1/messages` body, because Claude Code can omit or hard-code sampling knobs.
Override only through the corresponding env vars:
`SWE_TRAIN_TEMPERATURE`, `SWE_TRAIN_TOP_P`, `SWE_TRAIN_TOP_K`,
`SWE_EVAL_TEMPERATURE`, `SWE_EVAL_TOP_P`, and `SWE_EVAL_TOP_K`.

## Timeout defaults

Current defaults:

| Setting | Default | Meaning |
| --- | ---: | --- |
| `SLIME_AGENT_AGS_BOOT_TIMEOUT_SEC` | `600s` | AGS deployment startup timeout. `AGSSandbox.__aenter__` wraps startup with `startup_timeout + 60`, so the default outer wait is about `660s`. |
| `SLIME_AGENT_AGS_RUNTIME_TIMEOUT_SEC` | `600s` | Runtime timeout passed into the AGS config. |
| `SLIME_AGENT_AGS_TIMEOUT` | `30m` | AGS config timeout/lifetime field. |
| `SWE_BOOT_RETRIES` | `2` | Number of boot/provision attempts in `boot_agent_sandbox()`. |
| `SWE_BOOT_CONCURRENCY` | code `16`, launcher `6` | Simultaneous sandbox boot/provision cap. The official launcher exports `6` unless overridden. |
| COS toolchain install timeout | `180s` | `install_ags_cos_toolchain()` command timeout. |
| host tarball install timeout | `180s` | Non-COS Node/Claude Code install command timeout. |
| `SWE_TIME_BUDGET_SEC` | `1800s` | Claude Code agent run budget. |
| `SWE_EVAL_TIMEOUT_SEC` | `600s` | Eval sandbox test execution timeout. |
| `SWE_GENERATE_GUARD_SEC` | auto `2580s` | Total `generate()` wall-clock guard. Auto value is `SWE_TIME_BUDGET_SEC + SWE_EVAL_TIMEOUT_SEC + 180`. |

## AGS TCP upload tuning

All AGS experiments must keep this setting enabled:

```bash
export SWE_AGS_TCP_SLOW_START_AFTER_IDLE=0
```

Claude Code sends the full conversation body on each `/v1/messages` turn. On a
long RTT path such as AGS Guangzhou to an ALB-backed adapter, the default Linux
`net.ipv4.tcp_slow_start_after_idle=1` can reset the sender congestion window
between turns after local tool execution or model generation idle time.

For AGS sandboxes, `examples/coding_agent_rl/sandbox.py` now best-effort runs:

```bash
sysctl -w net.ipv4.tcp_slow_start_after_idle=0
```

This is AGS-only, non-fatal, and does not run for E2B. It is required for
normal AGS rollout/smoke runs because Claude Code repeatedly uploads large
request bodies across the WAN. Disable it only for an explicit A/B diagnostic,
and record that the run is intentionally using the slower default:

```bash
export SWE_AGS_TCP_SLOW_START_AFTER_IDLE=off
```

The original AGS smoke experiment measured server-side request-body receive
time improving from about `0.93s` to `0.22s` after this tune.

## Verification commands

Run the local/unit checks inside the training Docker container:

```bash
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc '
cd /mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge &&
PYTHONPATH=slime \
/mnt/fsx-c/youtu-agent/zhijianzhou/anaconda3/envs/youtu/bin/python \
  -m pytest slime/tests/codeagent/test_ags_sandbox_unit.py \
            slime/tests/codeagent/test_public_adapter_url.py \
            slime/tests/test_agent_adapters.py::test_anthropic_adapter_accepts_alb_health_path \
  -q
'
```

Run live AGS smoke only when credentials and quota are available. These should
also run inside the Docker container:

```bash
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc '
cd /mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge &&
CODEAGENT_AGS_LIVE=1 CODEAGENT_AGS_NUM_SAMPLES=1 \
PYTHONPATH=slime \
/mnt/fsx-c/youtu-agent/zhijianzhou/anaconda3/envs/youtu/bin/python \
  -m pytest slime/tests/codeagent/test_ags_claude_code_live.py::test_live_ags_claude_code_cos_install_speed -q -s
'
```

Check AGS-to-ALB adapter reachability:

```bash
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc '
cd /mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge &&
CODEAGENT_AGS_LIVE=1 CODEAGENT_AGS_NUM_SAMPLES=1 \
CODEAGENT_AGS_ADAPTER_URL=http://k8s-raysyste-slimerec-19cd5c1e6b-1611303801.eu-north-1.elb.amazonaws.com \
PYTHONPATH=slime \
/mnt/fsx-c/youtu-agent/zhijianzhou/anaconda3/envs/youtu/bin/python \
  -m pytest slime/tests/codeagent/test_ags_claude_code_live.py::test_live_ags_can_reach_adapter_health -q -s
'
```

Run the training-path smoke for one stage-0 SWE-bench Verified row. This starts
slime in rollout-only mode, so SGLang router and engine are launched by the
slime framework while Megatron training is skipped:

```bash
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc '
cd /mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge &&
export SLIME_ADAPTER_PUBLIC_URL=http://k8s-raysyste-slimerec-19cd5c1e6b-1611303801.eu-north-1.elb.amazonaws.com &&
export N_SAMPLES_PER_PROMPT=1 &&
bash slime/tests/codeagent/host_reachability/11_verified_rollout_router_cache_smoke.sh
'
```

This script reads the stage-0 official dataset
`slime_ours/examples/cc/cc_swe493.eval_le300_max.official.jsonl`, selects
`astropy__astropy-7166` by default, then runs
`train.py --debug-rollout-only` with
`examples.coding_agent_rl.generate.generate`. The expected path is:

```text
RolloutDataSource -> generate_rollout -> coding_agent_rl.generate
  -> AGS Claude Code -> AnthropicAdapter -> slime SGLang router -> SGLang engine
```

SGLang prefix/radix cache must stay enabled for this smoke and for training.
The script intentionally passes no cache-disabling SGLang flags. Override
`INSTANCE_ID`, `MODEL_PATH`, `ROLLOUT_NUM_GPUS`, or `SLIME_ROUTER_PORT` only when
the cluster layout requires it.

Set `N_SAMPLES_PER_PROMPT` to the sampling count `n` for pass@n runs, for
example `N_SAMPLES_PER_PROMPT=8`. After the rollout finishes the script writes:

| File | Contents |
| --- | --- |
| `${RUN_ROOT}/pass_metrics.json` | Overall `pass@1`, `pass@n`, total solved count, and trial-level accuracy. |
| `${RUN_ROOT}/per_problem_metrics.jsonl` | One row per `instance_id` with `num_trials`, `num_solved`, `accuracy`, `pass@1`, and `pass@n`. |

For coding-agent trajectories that fan out into multiple trainable segments,
metrics are grouped by `session_id`/`rollout_id` first, so one Claude Code trial
is counted once.

### Gold Patch Eval Sandbox Verification

Use `examples/claudecode-ags/verify_gold_patches_pooled.py` to verify that
gold patches pass through the same fresh eval sandbox path used by rollout
reward. This does not run Claude Code or the SGLang router; it replaces the
model-produced diff with the gold patch, then uses the rollout eval metadata
(`image`, `workdir`, `eval_cmd`/`swepro`, and `pre_commands`) and
`examples.coding_agent_rl.sandbox` eval primitives.

SWE-Smith rows need one extra initialization step when the AGS image starts
from the clean repo state: apply the stored `gold_patch` first to create the
buggy workspace, then apply `reverse_patch(gold_patch)` as the candidate fix.
The rollout path supports this through metadata key `swe_smith_bug_patch`; both
the work sandbox and the fresh eval sandbox apply it through
`initialize_swe_workspace()` before Claude Code or reward evaluation sees the
repository. In verifier timing output, this bug initialization is part of
`setup_elapsed_sec`; `apply_elapsed_sec` is the candidate fix patch only.
When prompt JSONL rows only carry a source parquet pointer
(`metadata.cc_source.data_path` or `metadata.data_path`) plus
`instance_index`, the rollout metadata loader lazily reads that parquet. If the
matched source row has `data_source=swe_smith`, it fills
`swe_smith_bug_patch` from `reward_model.gold_patch` before calling sandbox
initialization. This keeps compact training prompt files working even when they
do not duplicate `data_source` or the raw patch in every prompt row.

Run inside the AGS Docker environment:

```bash
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc '
cd /mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime &&
python3 examples/claudecode-ags/verify_gold_patches_pooled.py \
  --data /mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime_ours/examples/cc/cc_swe493.eval_le300_max.official.jsonl \
  --instance-id astropy__astropy-7166 \
  --num-repeats 1 \
  --concurrency 1 \
  --eval-timeout 600 \
  --output-dir /tmp/slime_gold_patch_eval_astropy_7166 \
  --require-all-solved
'
```

You can also verify the AGS parquet files directly:

```bash
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc '
cd /mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime &&
python3 examples/claudecode-ags/verify_gold_patches_pooled.py \
  --data-parquet /mnt/fsx-c/youtu-agent/zhijianzhou/datasets/swe/swe_agent_ags_swesmith.train.keep.parquet \
  --limit 1 \
  --num-repeats 1 \
  --concurrency 1 \
  --eval-timeout 600 \
  --output-dir /tmp/slime_gold_patch_eval_swesmith_one
'
```

For pooled timing, increase `--limit`, `--num-repeats`, and `--concurrency`.
The script flattens `num_repeats * rows` into one shared semaphore, matching
steady-state reward eval pressure better than serial repeat runs.

| File | Contents |
| --- | --- |
| `metadata.json` | Selected dataset, repeat count, concurrency, backend, timeout. |
| `instances.jsonl` | Eval jobs with `instance_id`, image, workdir, expected F2P/P2P counts, and gold patch size. |
| `results.jsonl` | One result per gold-patch eval job, excluding the raw patch body. |
| `results_run_{i}.jsonl` | Per-repeat split for timing comparison. |
| `summary.json` | Resolved/apply-failed/error/timeout counts and failure list. |
| `timing_summary.json` | Batch elapsed time, throughput, wall-time percentiles, and phase totals. |
| `slowest_instances.jsonl` | Slowest eval jobs with provision/setup/apply/eval wall-time breakdown. |

This is the check to run when gold patches unexpectedly fail during training:
if this script fails, the problem is in the rollout reward eval sandbox path
or dataset eval metadata, not in Claude Code generation.

Observed smoke results on 2026-06-05:

- AGS reachability sandbox `gv5c4ytyhx4poxicbxdqhr6frzv6wmo6qap3xbbp`: ALB `/health` returned `{"ok": true, "path": "/health"}`.
- AGS COS install sandbox `wjbofe2jaow7pat2enrlzg5bvffm2ymwjzlittl3`: boot 5.77s, install 4.54s, `claude --version` reported `2.1.104 (Claude Code)`.

## Phase assessment

This phase is complete when:

- AGS sandbox backend can be selected without breaking E2B imports,
- Claude Code toolchain installs from AGS COS packages,
- ALB public `/health` reaches the Docker container,
- `SLIME_ADAPTER_PUBLIC_URL` is used for sandbox callback,
- unit tests for AGS config and public adapter URL pass.
