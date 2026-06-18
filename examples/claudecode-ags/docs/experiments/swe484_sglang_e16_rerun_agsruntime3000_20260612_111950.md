# SWE484 E16 Rerun - AGS Runtime 3000 - 2026-06-12

Purpose: rerun E16 c192 + HiCache64 with the AGS runtime timeout explicitly aligned with the 1800s agent budget.

## Command Log

### 2026-06-12 11:19:50 UTC - start rerun

```bash
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc 'cd /mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime && START_AT=16 STOP_AFTER=16 SWEEP_NAME=swe484-sglang-e16-rerun-agsruntime3000-20260612_111950 SWEEP_ROOT=/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-e16-rerun-agsruntime3000-20260612_111950 DOC_PATH=/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime/examples/claudecode-ags/swe484_sglang_e16_rerun_agsruntime3000_20260612_111950.md SUMMARY_JSONL=/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-e16-rerun-agsruntime3000-20260612_111950/summary.jsonl PER_RUN_TIMEOUT_SEC=5400 SLIME_AGENT_AGS_TIMEOUT=60m SLIME_AGENT_AGS_RUNTIME_TIMEOUT_SEC=3000 bash examples/claudecode-ags/run_swe484_sglang_efficiency_sweep_20260611_overnight.sh'
```

Key environment intent:

```text
START_AT=16
STOP_AFTER=16
PER_RUN_TIMEOUT_SEC=5400
SLIME_AGENT_AGS_TIMEOUT=60m
SLIME_AGENT_AGS_RUNTIME_TIMEOUT_SEC=3000
SWE_TIME_BUDGET_SEC=1800
SWE_EVAL_TIMEOUT_SEC=600
SWE_GENERATE_GUARD_SEC=2700
SWE_API_TIMEOUT_MS=600000
SGLANG_SERVER_CONCURRENCY=48
SGLANG_ENABLE_HIERARCHICAL_CACHE=1
SGLANG_HICACHE_SIZE=64
SWE_BOOT_CONCURRENCY=192
SWE_AGENT_ROLLOUT_CONCURRENCY=192
SWE_AGENT_EVAL_CONCURRENCY=512
```

Result: failed before launching Ray because this command executed the host-side branch from inside the container; the script attempted `sudo docker exec`, but `sudo` is not installed in the container. The script recorded `driver_status=127`.

### 2026-06-12 11:20:57 UTC - corrected container-side rerun

```bash
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc 'cd /mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime && RUNNING_INSIDE_DOCKER=1 START_AT=16 STOP_AFTER=16 SWEEP_NAME=swe484-sglang-e16-rerun-agsruntime3000-20260612_112057 SWEEP_ROOT=/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-e16-rerun-agsruntime3000-20260612_112057 DOC_PATH=/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime/examples/claudecode-ags/swe484_sglang_e16_rerun_agsruntime3000_20260612_111950.md SUMMARY_JSONL=/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-e16-rerun-agsruntime3000-20260612_112057/summary.jsonl PER_RUN_TIMEOUT_SEC=5400 SLIME_AGENT_AGS_TIMEOUT=60m SLIME_AGENT_AGS_RUNTIME_TIMEOUT_SEC=3000 bash examples/claudecode-ags/run_swe484_sglang_efficiency_sweep_20260611_overnight.sh'
```

Result: stopped manually after validation showed `config.runtime_timeout = 600.0`. Root cause: `examples/coding_agent_rl/.env` contains `SLIME_AGENT_AGS_RUNTIME_TIMEOUT_SEC=600` and the launcher sourced it after the outer environment was set. The launcher was patched to preserve a user-provided `SLIME_AGENT_AGS_RUNTIME_TIMEOUT_SEC` after sourcing `.env`.

### 2026-06-12 11:27:17 UTC - corrected after preserving user runtime timeout

```bash
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc 'cd /mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime && RUNNING_INSIDE_DOCKER=1 START_AT=16 STOP_AFTER=16 SWEEP_NAME=swe484-sglang-e16-rerun-agsruntime3000-20260612_112717 SWEEP_ROOT=/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-e16-rerun-agsruntime3000-20260612_112717 DOC_PATH=/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime/examples/claudecode-ags/swe484_sglang_e16_rerun_agsruntime3000_20260612_111950.md SUMMARY_JSONL=/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-e16-rerun-agsruntime3000-20260612_112717/summary.jsonl PER_RUN_TIMEOUT_SEC=5400 SLIME_AGENT_AGS_TIMEOUT=60m SLIME_AGENT_AGS_RUNTIME_TIMEOUT_SEC=3000 bash examples/claudecode-ags/run_swe484_sglang_efficiency_sweep_20260611_overnight.sh'
```


## 2026-06-12 11:20:44 UTC E16 - swe484-sglang-exp16b-c192-hicache64-1800s

Question:

```text
c192 with HiCache64; stable-latency candidate if c224/c256 HiCache still has tail issues.
```

Run root:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-e16-rerun-agsruntime3000-20260612_111950/16_swe484-sglang-exp16b-c192-hicache64-1800s
```

Status:

```text
driver_status=127
patches=0 timelines=0 finish=0 eval=0 sglang_generate_end=0
```

Rollout:

```text
solved=None / None accuracy=None reward_mean=None
```

Request metrics from timeline:

```text
requests=0 cache_hit=NA wall_p50/p95/p99=NA / NA / NA
<8K: n=0 cache=NA p50/p95/p99=NA / NA / NA
8-32K: n=0 cache=NA p50/p95/p99=NA / NA / NA
32-128K: n=0 cache=NA p50/p95/p99=NA / NA / NA
>128K: n=0 cache=NA p50/p95/p99=NA / NA / NA
```

Engine/headline metrics:

```text
cache_delta_ratio=None
queued_reqs_max=None retracted_delta=None running_reqs_max=None
gpu_util_avg_mean=None
session_wall_p50/p99=None / None ratio=None
```

Plot:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-e16-rerun-agsruntime3000-20260612_111950/16_swe484-sglang-exp16b-c192-hicache64-1800s/efficiency_plots/index.html
```

Log tail:

```text
examples/claudecode-ags/run_swe484_sglang_efficiency_sweep_20260611_overnight.sh: line 111: sudo: command not found
```

## 2026-06-12 11:26:59 UTC E16 - swe484-sglang-exp16b-c192-hicache64-1800s

Question:

```text
c192 with HiCache64; stable-latency candidate if c224/c256 HiCache still has tail issues.
```

Run root:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-e16-rerun-agsruntime3000-20260612_112057/16_swe484-sglang-exp16b-c192-hicache64-1800s
```

Status:

```text
driver_status=2
patches=0 timelines=192 finish=0 eval=0 sglang_generate_end=254
```

Rollout:

```text
solved=None / None accuracy=None reward_mean=None
```

Request metrics from timeline:

```text
requests=254 cache_hit=94.58% wall_p50/p95/p99=7.96s / 10.14s / 10.62s
<8K: n=0 cache=NA p50/p95/p99=NA / NA / NA
8-32K: n=253 cache=94.83% p50/p95/p99=7.94s / 10.06s / 10.52s
32-128K: n=1 cache=59.44% p50/p95/p99=11.62s / 11.62s / 11.62s
>128K: n=0 cache=NA p50/p95/p99=NA / NA / NA
```

Engine/headline metrics:

```text
cache_delta_ratio=0.9458242743913132
queued_reqs_max=0.0 retracted_delta=0.0 running_reqs_max=14.0
gpu_util_avg_mean=6.609913793103448
session_wall_p50/p99=102.12244666460901 / 105.28964468443766 ratio=1.031013730313673
```

Plot:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-e16-rerun-agsruntime3000-20260612_112057/16_swe484-sglang-exp16b-c192-hicache64-1800s/efficiency_plots/index.html
```

Log tail:

```text
[2026-06-12 11:26:28,347 E 471962 471962] logging.cc:474:     @           0x5d58bb        128  PyEval_EvalCode
[2026-06-12 11:26:28,347 E 471962 471962] logging.cc:474:     @           0x608b52         48  (unknown)
[2026-06-12 11:26:28,347 E 471962 471962] logging.cc:474:     @           0x6b5263         80  (unknown)
[2026-06-12 11:26:28,347 E 471962 471962] logging.cc:474:     @           0x6b4fca        128  _PyRun_SimpleFileObject
[2026-06-12 11:26:28,347 E 471962 471962] logging.cc:474:     @           0x6b4dff         64  _PyRun_AnyFileObject
[2026-06-12 11:26:28,347 E 471962 471962] logging.cc:474:     @           0x6bce65        288  Py_RunMain
[2026-06-12 11:26:28,347 E 471962 471962] logging.cc:474:     @           0x6bc94d         48  Py_BytesMain
[2026-06-12 11:26:28,347 E 471962 471962] logging.cc:474:     @     0x7fde528451ca        160  (unknown)
[2026-06-12 11:26:28,347 E 471962 471962] logging.cc:474:     @     0x7fde5284528b         96  __libc_start_main
[2026-06-12 11:26:28,347 E 471962 471962] logging.cc:474:     @           0x657b05  (unknown)  _start
[36m(RolloutManager pid=473672)[0m [2026-06-12 11:26:28] web_log.py:232 - 10.201.238.95 [12/Jun/2026:11:26:21 +0000] "POST /v1/messages?beta=true HTTP/1.1" 200 2192 "-" "claude-cli/2.1.104 (external, sdk-cli)"
[36m(RolloutManager pid=473672)[0m [2026-06-12 11:26:28] web_log.py:232 - 10.201.238.95 [12/Jun/2026:11:26:22 +0000] "POST /v1/messages?beta=true HTTP/1.1" 200 1683 "-" "claude-cli/2.1.104 (external, sdk-cli)"
[36m(RolloutManager pid=473672)[0m [2026-06-12 11:26:28] web_log.py:232 - 10.201.238.95 [12/Jun/2026:11:26:21 +0000] "POST /v1/messages?beta=true HTTP/1.1" 200 2128 "-" "claude-cli/2.1.104 (external, sdk-cli)"
[36m(RolloutManager pid=473672)[0m [2026-06-12 11:26:28] web_log.py:232 - 10.201.238.95 [12/Jun/2026:11:26:23 +0000] "POST /v1/messages?beta=true HTTP/1.1" 200 1686 "-" "claude-cli/2.1.104 (external, sdk-cli)"
[36m(RolloutManager pid=473672)[0m [2026-06-12 11:26:28] web_log.py:232 - 10.201.238.95 [12/Jun/2026:11:26:22 +0000] "POST /v1/messages?beta=true HTTP/1.1" 200 2817 "-" "claude-cli/2.1.104 (external, sdk-cli)"
[36m(SGLangEngine pid=474554)[0m [2026-06-12 11:26:29] INFO:     172.17.0.2:38274 - "POST /generate HTTP/1.1" 200 OK[32m [repeated 60x across cluster][0m
[36m(SGLangEngine pid=474557)[0m [2026-06-12 11:26:28 TP0] Prefill batch, #new-seq: 1, #new-token: 265, #cached-token: 22784, full token usage: 0.01, mamba usage: 0.00, #running-req: 0, #queue-req: 0, #pending-token: 0, cuda graph: False, input throughput (token/s): 224.74[32m [repeated 33x across cluster][0m
[36m(SGLangEngine pid=474554)[0m [2026-06-12 11:26:29 TP0] Decode batch, #running-req: 1, #full token: 23373, full token usage: 0.01, mamba num: 4, mamba usage: 0.00, cuda graph: True, gen throughput (token/s): 254.56, #queue-req: 0[32m [repeated 27x across cluster][0m
2026-06-12 11:26:34,485	WARN cli.py:84 -- [33mJob 'raysubmit_18JxhvMJ4ibZnbze' was stopped[39m
=== Compute SWE-bench parser/report metrics ===
usage: swebench_rollout_metrics.py [-h] [--rollout-dump ROLLOUT_DUMP]
                                   [--rollout-glob ROLLOUT_GLOB] [--n N]
                                   --summary-out SUMMARY_OUT --per-problem-out
                                   PER_PROBLEM_OUT
swebench_rollout_metrics.py: error: set at least one --rollout-dump or --rollout-glob
```

## 2026-06-12 12:35:26 UTC E16 - swe484-sglang-exp16b-c192-hicache64-1800s

Question:

```text
c192 with HiCache64; stable-latency candidate if c224/c256 HiCache still has tail issues.
```

Run root:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-e16-rerun-agsruntime3000-20260612_112717/16_swe484-sglang-exp16b-c192-hicache64-1800s
```

Status:

```text
driver_status=0
patches=484 timelines=485 finish=484 eval=484 sglang_generate_end=22257
```

Rollout:

```text
solved=293 / 484 accuracy=0.6053719008264463 reward_mean=0.5425619834710744
```

Request metrics from timeline:

```text
requests=22257 cache_hit=97.07% wall_p50/p95/p99=15.67s / 21.86s / 25.64s
<8K: n=5 cache=48.22% p50/p95/p99=12.62s / 17.58s / 17.66s
8-32K: n=3899 cache=96.76% p50/p95/p99=15.95s / 21.43s / 24.00s
32-128K: n=18353 cache=97.10% p50/p95/p99=15.61s / 22.06s / 26.02s
>128K: n=0 cache=NA p50/p95/p99=NA / NA / NA
```

Engine/headline metrics:

```text
cache_delta_ratio=0.9706497541540553
queued_reqs_max=16.0 retracted_delta=0.0 running_reqs_max=81.0
gpu_util_avg_mean=60.57385641677256
session_wall_p50/p99=923.1760967224836 / 1941.3179833191634 ratio=2.102868553693439
```

Plot:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-e16-rerun-agsruntime3000-20260612_112717/16_swe484-sglang-exp16b-c192-hicache64-1800s/efficiency_plots/index.html
```
