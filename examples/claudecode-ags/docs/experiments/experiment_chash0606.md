# cc-ags 35B colocate chash0606 experiment record

Date: 2026-06-06

## Goal

Run a new 4-node / 32-GPU colocate AGS experiment for
`Qwen3.5-35B-A3B` with SGLang PD router affinity changed from the default
`cache_aware` policy to `consistent_hashing`.

This run is intended to improve prefix/KV cache locality for token-native
Claude Code requests and reduce random routing across prefill/decode workers.

## Previous run

Previous experiment:

```text
slime-claudecode-ags-35b-gold0604-colo32
```

Observed symptoms:

- SGLang router started with `policy='cache_aware'`, `prefill_policy=None`,
  `decode_policy=None`.
- Prefix cache hit rate looked very low.
- Queueing increased under high AGS/SGLang concurrency.
- One prefill scheduler later crashed with an internal SGLang cache assertion:

```text
AssertionError: req.cache_protected_len=33024, len(new_indices)=1,
len(page_aligned_token_ids)=1, mamba_exist=False
```

The assertion is inside SGLang cache state handling. It is not proven to be
caused only by router policy, but poor routing can increase cache churn and
pressure, so this experiment first fixes routing locality before changing
concurrency or disabling radix cache.

## Why consistent_hashing

The Claude Code / AGS path sends OpenAI-compatible requests that are effectively
token-native for SGLang routing. With PD disaggregation, `cache_aware` routing
depends on text-prefix extraction; when the router cannot reliably extract the
prefix from `input_ids`, routing becomes close to random.

`consistent_hashing` uses the stable routing key/session id, so requests from
the same coding-agent trajectory should stay on the same prefill/decode routing
bucket. This should improve cache locality for repeated long-context turns.

## Code changes

Training script:

```text
slime/examples/claudecode-ags/run_qwen36_35b_a3b_swe_4nodes_ags.sh
```

Added environment defaults:

```bash
SLIME_SGLANG_ROUTER_POLICY="${SLIME_SGLANG_ROUTER_POLICY:-consistent_hashing}"
SLIME_SGLANG_ROUTER_PREFILL_POLICY="${SLIME_SGLANG_ROUTER_PREFILL_POLICY:-consistent_hashing}"
SLIME_SGLANG_ROUTER_DECODE_POLICY="${SLIME_SGLANG_ROUTER_DECODE_POLICY:-consistent_hashing}"
```

Added SGLang launch args:

```bash
--router-policy "${SLIME_SGLANG_ROUTER_POLICY}"
--router-prefill-policy "${SLIME_SGLANG_ROUTER_PREFILL_POLICY}"
--router-decode-policy "${SLIME_SGLANG_ROUTER_DECODE_POLICY}"
```

Added these variables to the Ray runtime env allowlist so Ray workers inherit
the same routing configuration.

Added startup print:

```text
[cc-ags] PD router affinity: policy=... prefill=... decode=...
```

## YAML changes

Original YAML patched in place:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/kubeflow_examples/ray-job/cc_ags_recorder/rl.claudecode-ags.qwen35b-a3b.32gpu.colocate.gold0604.yaml
```

Master and Worker env now include:

```yaml
- name: SLIME_SGLANG_ROUTER_POLICY
  value: "consistent_hashing"
- name: SLIME_SGLANG_ROUTER_PREFILL_POLICY
  value: "consistent_hashing"
- name: SLIME_SGLANG_ROUTER_DECODE_POLICY
  value: "consistent_hashing"
```

New YAML for this experiment:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/kubeflow_examples/ray-job/cc_ags_recorder/rl.claudecode-ags.qwen35b-a3b.32gpu.colocate.gold0604-chash0606.yaml
```

New Kubernetes job name:

```text
dexterzhou-claudecode-35b-gold0604-chash0606
```

New experiment / checkpoint / W&B group tag:

```text
slime-claudecode-ags-35b-gold0604-colo32-chash0606
```

## Constants kept unchanged

The first chash0606 run intentionally keeps these unchanged so the routing
change is isolated:

```text
SGLANG_SERVER_CONCURRENCY=128
SWE_BOOT_CONCURRENCY=128
ROLLOUT_BATCH_SIZE=64
N_SAMPLES_PER_PROMPT=8
ROLLOUT_NUM_GPUS=32
ROLLOUT_TP_SIZE=8
ROLLOUT_DP_SIZE=4
ROLLOUT_EP_SIZE=8
MOONCAKE_PROTOCOL=efa
FI_EFA_USE_DEVICE_RDMA=1
FI_EFA_FORK_SAFE=1
```

If the scheduler assertion still appears after cache locality improves, the
next stability knobs to test are:

```text
SGLANG_SERVER_CONCURRENCY=64
SWE_BOOT_CONCURRENCY=64
--sglang-disable-radix-cache
```

Do not change these in the first chash0606 run unless the goal changes.

## Verification done before launch

Local syntax checks:

```bash
bash -n slime/examples/claudecode-ags/run_qwen36_35b_a3b_swe_4nodes_ags.sh
bash -n slime/examples/claudecode-ags/run_ray_cc_ags_35b_32gpu_colocate.sh
```

YAML parse check:

```bash
python3 -c "import yaml; [yaml.safe_load(open(p)) for p in [
'/mnt/fsx-c/youtu-agent/zhijianzhou/kubeflow_examples/ray-job/cc_ags_recorder/rl.claudecode-ags.qwen35b-a3b.32gpu.colocate.gold0604.yaml',
'/mnt/fsx-c/youtu-agent/zhijianzhou/kubeflow_examples/ray-job/cc_ags_recorder/rl.claudecode-ags.qwen35b-a3b.32gpu.colocate.gold0604-chash0606.yaml'
]]; print('YAML_OK')"
```

Expected output:

```text
YAML_OK
```

## Launch check

Submit the new YAML, not the old one:

```bash
kubectl apply -f /mnt/fsx-c/youtu-agent/zhijianzhou/kubeflow_examples/ray-job/cc_ags_recorder/rl.claudecode-ags.qwen35b-a3b.32gpu.colocate.gold0604-chash0606.yaml
```

After the job starts, check `run.log` and launcher logs for:

```text
[cc-ags] PD router affinity: policy=consistent_hashing prefill=consistent_hashing decode=consistent_hashing
```

Also check SGLang router startup for:

```text
policy='consistent_hashing'
prefill_policy='consistent_hashing'
decode_policy='consistent_hashing'
```

If the log still shows `cache_aware`, then either the image does not contain
the updated training script or the old YAML/job was submitted.

## Metrics to compare

Compare against `slime-claudecode-ags-35b-gold0604-colo32`:

- prefix cache hit rate,
- queue length / request waiting time,
- p50/p95 request latency,
- rollout throughput,
- number of AGS/task failures,
- whether the SGLang scheduler assertion reappears.

The expected first-order improvement is cache hit rate and lower queue pressure.
Reward quality may need more rollouts before it is meaningful.

## Notes

The script file currently appears as untracked inside the `slime` git repo:

```text
?? examples/claudecode-ags/run_qwen36_35b_a3b_swe_4nodes_ags.sh
```

Before rebuilding/pushing the image, confirm this script is included in the
image build context or committed/staged as intended.

## Follow-up: chash0606-p3d1 submitted

Submit time recorded: 2026-06-06 13:30:24 UTC

After the first `chash0606` run, early logs showed that routing affinity and
prefix cache were working, but prefill still looked like the bottleneck:

```text
prefill_lines=15793
avg_prefill_queue=18.81
max_prefill_queue=23
avg_pending_token=656348
max_pending_token=1052819
decode_lines=121
avg_decode_running=1.20
avg_decode_queue=0.00
max_decode_queue=0
avg_decode_tps=228.77
```

This suggests the 4-engine layout was too decode-heavy for long-context
Claude Code trajectories:

```text
chash0606 layout: prefill:decode = 1:3
```

A new 3P1D variant was created and submitted:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/kubeflow_examples/ray-job/cc_ags_recorder/rl.claudecode-ags.qwen35b-a3b.32gpu.colocate.gold0604-chash0606-p3d1.yaml
```

New experiment / checkpoint / W&B group tag:

```text
slime-claudecode-ags-35b-gold0604-colo32-chash0606-p3d1
```

New Kubernetes job name:

```text
dexterzhou-claudecode-35b-gold0604-chash0606-p3d1
```

The YAML sets:

```yaml
CC_TRAIN_SCRIPT: run_qwen36_35b_a3b_swe_4nodes_ags_3p1d.sh
SLIME_PREFILL_NUM_SERVERS: "3"
```

The script wrapper sets:

```bash
export SLIME_PREFILL_NUM_SERVERS="${SLIME_PREFILL_NUM_SERVERS:-3}"
```

With `ROLLOUT_NUM_GPUS=32` and `ROLLOUT_TP_SIZE=8`, this gives:

```text
total rollout engines = 32 / 8 = 4
prefill engines = 3
decode engines = 1
prefill:decode = 3:1
```

This matches the GLM5.1 3P1D note's direction: long-context SWE-Agent rollout
is prefill-heavy, so use more prefill capacity than decode capacity.

Startup checks for the p3d1 run:

```text
PD layout: prefill_num_servers=3 total_engines=4
[cc-ags] PD router affinity: policy=consistent_hashing prefill=consistent_hashing decode=consistent_hashing
--prefill-num-servers 3
--router-policy consistent_hashing
--router-prefill-policy consistent_hashing
--router-decode-policy consistent_hashing
```

Metrics to compare against `chash0606`:

- prefill `#queue-req`,
- prefill `#pending-token`,
- `#cached-token / #new-token`,
- decode `#queue-req`,
- rollout throughput,
- AGS/task failure rate,
- whether the SGLang scheduler assertion reappears.

Expected outcome: prefill queue and pending tokens should drop. If decode queue
starts growing from zero, then 3P1D may have over-shifted capacity toward
prefill and the next A/B point should be 2P2D.

## Follow-up: p3d1 early observation

Observation time: 2026-06-06 13:45 UTC

Run log:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/slime-claudecode-ags-35b-gold0604-colo32-chash0606-p3d1/run.log
```

Configuration was confirmed active:

```text
--prefill-num-servers 3
prefill_num_servers = 3
router_policy = consistent_hashing
router_prefill_policy = consistent_hashing
router_decode_policy = consistent_hashing
Engine group 'prefill' gpu_offset=0
Engine group 'decode' gpu_offset=24
```

This means the 32-GPU rollout layout is:

```text
prefill:decode = 3:1
```

Early metrics show that the prefill bottleneck was substantially reduced
compared with `chash0606`:

```text
metric                    chash0606      chash0606-p3d1
avg_prefill_queue          18.81          2.91
max_prefill_queue          23             15
avg_pending_token          656348         85761
max_pending_token          1052819        431167
cached_over_new            531.38%        827.91%
```

Current p3d1 rollout-engine metrics:

```text
prefill_lines=139
prefill_hit_lines=46
prefill_hit_line_rate=33.09%
prefill_new_tokens=242300
prefill_cached_tokens=2006014
prefill_cached_over_new=827.91%
avg_prefill_queue=2.91
max_prefill_queue=15
avg_pending_token=85761
max_pending_token=431167
decode_lines=2276
avg_decode_running=3.01
max_decode_running=12
avg_decode_queue=0.00
max_decode_queue=3
avg_decode_tps=664.70
```

Early task-level completion also looks healthier:

```text
completed=17
mean_reward=0.7647
solved=13
applied=17
avg_elapsed=461.0s
max_elapsed=508.7s
```

New risk observed: PD KV transfer/bootstrap timeouts around 13:42:59 UTC.

```text
KVTransferError=9
PrefillBootstrapFailed=7
DecodeTransferFailed=2
HTTP500=4
RouterDecode500=1
```

Representative errors:

```text
Prefill bootstrap failed ... KVTransferError(...): Request ... timed out after 300.0s in KVPoll.Bootstrapping
Decode transfer failed ... KVTransferError(...): Request ... timed out after 300.0s in KVPoll.WaitingForInput
```

SGLang suggested possible timeout relaxations:

```bash
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=600
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=600
```

Current interpretation:

- 3P1D is clearly better than 1P3D for prefill pressure on this long-context
  Claude Code workload.
- Decode is not obviously queueing yet.
- The remaining stability concern is PD KV transfer timing, not prefix cache
  locality.
- Do not immediately change more knobs if successful samples keep arriving and
  KVTransferError does not grow quickly.
- If KVTransferError continues increasing, test either:
  - 3P1D plus the two 600-second PD transfer timeout env vars, or
  - 2P2D as a less aggressive capacity split.

## Follow-up: p3d1-pad0606 zero-loss padding experiment

Record time: 2026-06-06 14:38 UTC

Motivation:

The `chash0606-p3d1` run completed rollout generation but failed before
training because the generated rollout count was below the fixed training
batch size:

```text
AssertionError: num_rollouts (501) < global_batch_size (512); need at least one rollout per step.
```

This is not the earlier SGLang radix-cache assertion. It is a slime DP schedule
shape assertion: `global_batch_size` is counted in distinct rollout ids, and
the scheduler requires at least one full step.

New YAML:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/kubeflow_examples/ray-job/cc_ags_recorder/rl.claudecode-ags.qwen35b-a3b.32gpu.colocate.gold0604-chash0606-p3d1-pad0606.yaml
```

Baseline YAML preserved unchanged:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/kubeflow_examples/ray-job/cc_ags_recorder/rl.claudecode-ags.qwen35b-a3b.32gpu.colocate.gold0604-chash0606-p3d1.yaml
```

New experiment identifiers:

```text
metadata.name = dexterzhou-cc35b-p3d1-pad0606
CC_EXPERIMENT = slime-claudecode-ags-35b-gold0604-colo32-chash0606-p3d1-pad0606
EXP_TAG       = slime-claudecode-ags-35b-gold0604-colo32-chash0606-p3d1-pad0606
WANDB_GROUP   = slime-claudecode-ags-35b-gold0604-colo32-chash0606-p3d1-pad0606
```

New env vars in the pad experiment:

```bash
SLIME_PAD_ROLLOUT_TO_GLOBAL_BATCH=1
SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=600
SGLANG_DISAGGREGATION_WAITING_TIMEOUT=600
```

Code change:

- Added `pad_train_data_to_global_batch(...)` in `slime/utils/dp_schedule.py`.
- `slime/ray/rollout.py` calls it only when
  `SLIME_PAD_ROLLOUT_TO_GLOBAL_BATCH=1`.
- Padding happens after reward post-processing and before DP schedule.
- Dummy rollout fields:
  - unique rollout id,
  - `tokens=[0, 0]`,
  - `response_lengths=1`,
  - `loss_masks=[0]`,
  - `rollout_mask_sums=0`,
  - `reward/raw_reward=0.0`,
  - metadata marks the sample as padding when metadata exists.

Expected behavior:

- If a few rollout requests timeout or fail, train data is padded up to
  `global_batch_size=512` with zero-loss dummy rollouts.
- The dummy rollouts contribute zero policy gradient because their loss mask is
  all zero.
- Debug rollout dumps are still saved before padding, so they preserve the
  real generated sample count.
- This should avoid the `num_rollouts < global_batch_size` assertion while
  keeping the 3P1D/cache-affinity setup unchanged.

Container validation:

```text
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 ...
tests/test_dp_schedule.py ......... [100%]
9 passed
```

YAML validation in the same container confirmed:

```text
...p3d1.yaml         -> dexterzhou-claudecode-35b-gold0604-chash0606-p3d1
...p3d1-pad0606.yaml -> dexterzhou-cc35b-p3d1-pad0606
```

Important deployment note:

The YAML env alone is not enough. The image must contain the new slime code
with `SLIME_PAD_ROLLOUT_TO_GLOBAL_BATCH` support; otherwise the new env var is
ignored and the run can still hit the same DP schedule assertion.

## Follow-up: p3d1-pad0606 failure and aiohttp shim fix

Observation time: 2026-06-06 15:27 UTC

Run log:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/slime-claudecode-ags-35b-gold0604-colo32-chash0606-p3d1-pad0606/run.log
```

Failure summary:

This run did not fail with the earlier DP schedule assertion and did not show
the SGLang radix-cache assertion as the terminal error. The terminal failure
was the `RolloutManager` Ray actor becoming unavailable after the process
received `SIGABRT`:

```text
*** SIGABRT received ...
Fatal Python error: Aborted
Stack:
  examples/coding_agent_rl/aiohttp_threaded.py, line 73 in _run
ray.exceptions.ActorUnavailableError: ... recvmsg:Connection reset by peer
```

The C stack pointed at:

```text
uv__epoll_ctl_flush.cold
```

Interpretation:

The Claude/Anthropic adapter shim runs an aiohttp server in a background
thread inside `RolloutManager`. The container has `uvloop` installed and the
global event-loop policy can make `asyncio.new_event_loop()` create a uvloop
loop even in that background thread. Under high request/disconnect churn, the
uvloop/libuv abort kills the whole Ray actor, which Python code cannot catch.

Code fix:

- `examples/coding_agent_rl/aiohttp_threaded.py` now creates a stdlib
  `asyncio.SelectorEventLoop()` for the background aiohttp thread instead of
  inheriting the global event-loop policy.
- Added `tests/codeagent/test_aiohttp_threaded.py` to verify that even when
  `uvloop.EventLoopPolicy()` is active, the shim thread uses
  `_UnixSelectorEventLoop`.

Container validation:

```text
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 ...
tests/codeagent/test_aiohttp_threaded.py .                               [ 10%]
tests/test_dp_schedule.py .........                                      [100%]
10 passed
```

Additional smoke in the same container:

```text
uvloop policy active -> run_app_in_thread -> _UnixSelectorEventLoop -> /health returns ok
```

Deployment note:

The next image should include both the zero-loss rollout padding change and
the aiohttp shim selector-loop change. Without the second fix, long AGS runs
can still die before reaching the padding path because `RolloutManager` itself
is aborted by the background uvloop server.

## Follow-up: p2d2-pad0606 experiment YAML

Record time: 2026-06-06 17:55 UTC

Motivation:

The latest `p3d1-pad0606` run advanced past rollout 0 and completed train step
0, so the zero-loss padding and aiohttp selector-loop fixes are no longer the
terminal blockers. The new bottleneck is Mooncake/EFA KV transfer stability
during rollout 1:

```text
EFA CQ error
EFA submitSlicesOnPeer: timed out waiting for CQ drain
Decode transfer failed
Prefill transfer failed
Failed to get kvcache from prefill instance, it might be dead
```

This suggests 3P1D has shifted too much pressure onto PD KV transfer. The next
A/B point is 2P2D.

New YAML:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/kubeflow_examples/ray-job/cc_ags_recorder/rl.claudecode-ags.qwen35b-a3b.32gpu.colocate.gold0604-chash0606-p2d2-pad0606.yaml
```

Identifiers:

```text
metadata.name = dexterzhou-cc35b-p2d2-pad0606
CC_EXPERIMENT = slime-claudecode-ags-35b-gold0604-colo32-chash0606-p2d2-pad0606
EXP_TAG       = slime-claudecode-ags-35b-gold0604-colo32-chash0606-p2d2-pad0606
WANDB_GROUP   = slime-claudecode-ags-35b-gold0604-colo32-chash0606-p2d2-pad0606
```

Key config changes from `p3d1-pad0606`:

```text
CC_TRAIN_SCRIPT=run_qwen36_35b_a3b_swe_4nodes_ags.sh
SLIME_PREFILL_NUM_SERVERS=2
```

Kept from the pad experiment:

```bash
SLIME_PAD_ROLLOUT_TO_GLOBAL_BATCH=1
SGLANG_DISAGGREGATION_TRANSFER_TIMEOUT=600
SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=600
SGLANG_DISAGGREGATION_WAITING_TIMEOUT=600
SLIME_SGLANG_ROUTER_POLICY=consistent_hashing
SLIME_SGLANG_ROUTER_PREFILL_POLICY=consistent_hashing
SLIME_SGLANG_ROUTER_DECODE_POLICY=consistent_hashing
```

Validation:

The YAML was parsed inside the training container and confirmed:

```text
metadata.name = dexterzhou-cc35b-p2d2-pad0606
Master: CC_TRAIN_SCRIPT=run_qwen36_35b_a3b_swe_4nodes_ags.sh
Master: SLIME_PREFILL_NUM_SERVERS=2
Master: SLIME_PAD_ROLLOUT_TO_GLOBAL_BATCH=1
Master: SGLANG_DISAGGREGATION_TRANSFER_TIMEOUT=600
```

Expected observation:

- Prefill queue may rise compared with 3P1D.
- Decode/transfer pressure should fall.
- Watch `EFA CQ error`, `timed out waiting for CQ drain`, and
  `Decode transfer failed` first; those were the terminal symptoms in 3P1D.

### 2026-06-06: Add Mooncake EFA HMEM env to p2d2-pad0606

`ref.sh` from the GLM5 PD-v2 setup uses the full Mooncake EFA/HMEM stack:

```bash
MOONCAKE_PROTOCOL=efa
FI_HMEM=cuda
FI_HMEM_CUDA_USE_DMABUF=1
FI_HMEM_CUDA_USE_GDRCOPY=0
```

The p2d2 YAML and generic cc-ags launcher were updated to propagate these
variables into SGLang/Ray actors and print them in `run.log`:

```text
[cc-ags] Mooncake EFA env: MOONCAKE_PROTOCOL=efa FI_HMEM=cuda FI_HMEM_CUDA_USE_DMABUF=1 FI_HMEM_CUDA_USE_GDRCOPY=0
```

This is intended to match the colleague's EFA Mooncake environment more closely
before rerunning the 2P2D experiment.

### 2026-06-06: p3d1-efa0606 retry YAML

Created a fresh 3P1D retry YAML after adding the full Mooncake EFA/HMEM env:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/kubeflow_examples/ray-job/cc_ags_recorder/rl.claudecode-ags.qwen35b-a3b.32gpu.colocate.gold0604-chash0606-p3d1-efa0606.yaml
```

Identifiers:

```text
metadata.name = dexterzhou-cc35b-p3d1-efa0606
CC_EXPERIMENT = slime-claudecode-ags-35b-gold0604-colo32-chash0606-p3d1-efa0606
EXP_TAG       = slime-claudecode-ags-35b-gold0604-colo32-chash0606-p3d1-efa0606
WANDB_GROUP   = slime-claudecode-ags-35b-gold0604-colo32-chash0606-p3d1-efa0606
```

Key config:

```bash
CC_TRAIN_SCRIPT=run_qwen36_35b_a3b_swe_4nodes_ags_3p1d.sh
SLIME_PREFILL_NUM_SERVERS=3
SLIME_PAD_ROLLOUT_TO_GLOBAL_BATCH=1
SGLANG_DISAGGREGATION_TRANSFER_TIMEOUT=600
SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=600
SGLANG_DISAGGREGATION_WAITING_TIMEOUT=600
MOONCAKE_PROTOCOL=efa
FI_HMEM=cuda
FI_HMEM_CUDA_USE_DMABUF=1
FI_HMEM_CUDA_USE_GDRCOPY=0
```

This retry keeps the p3d1 layout that had better prefill/cache behavior, while
matching the colleague's EFA Mooncake HMEM environment.

### 2026-06-08: non-PD retry YAML

The p3d1-efa0606 run completed rollout 0 but failed during SGLang offload:

```text
TimeoutError: Timeout while flushing cache.
```

Because the PD variants kept exposing transfer/offload instability, a non-PD
retry was created:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/kubeflow_examples/ray-job/cc_ags_recorder/rl.claudecode-ags.qwen35b-a3b.32gpu.colocate.gold0604-chash0606-nopd-efa0606.yaml
```

Repo copy:

```text
examples/claudecode-ags/yaml/rl.claudecode-ags.qwen35b-a3b.32gpu.colocate.gold0604-chash0606-nopd-efa0606.yaml
```

Identifiers:

```text
metadata.name = dexterzhou-cc35b-nopd-efa0606
CC_EXPERIMENT = slime-claudecode-ags-35b-gold0604-colo32-chash0606-nopd-efa0606
EXP_TAG       = slime-claudecode-ags-35b-gold0604-colo32-chash0606-nopd-efa0606
WANDB_GROUP   = slime-claudecode-ags-35b-gold0604-colo32-chash0606-nopd-efa0606
```

Key config:

```bash
CC_TRAIN_SCRIPT=run_qwen36_35b_a3b_swe_4nodes_ags.sh
SLIME_PREFILL_NUM_SERVERS=0
SLIME_PAD_ROLLOUT_TO_GLOBAL_BATCH=1
MOONCAKE_PROTOCOL=efa
FI_HMEM=cuda
FI_HMEM_CUDA_USE_DMABUF=1
FI_HMEM_CUDA_USE_GDRCOPY=0
```

Launcher behavior was updated so `SLIME_PREFILL_NUM_SERVERS=0` omits the
legacy `--prefill-num-servers` flag entirely. Without that, even the base
launcher would still create a legacy 1P3D PD layout.
