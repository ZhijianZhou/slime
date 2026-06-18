# SWE484 SGLang Efficiency Overnight Sweep - 2026-06-11

Goal: run 10 experiments for the c128/c256 agent rollout workload and find a better efficiency point by morning.

Baseline references:

- E4 c128 no HiCache: per-request cache hit 96.51%, generate p99 19.69s.
- E5 c256 no HiCache: per-request cache hit 92.52%, generate p99 39.02s.
- E6c c256 HiCache64 partial: cache hit 97.17%, generate p99 31.68s, but stalled at 482/484 finish/eval.

This sweep focuses on smaller HiCache sizes and c192/c224/c256 tradeoffs. A run is judged by request cache/E2E, queue/retraction, GPU utilization, and trajectory completion stability.


## 2026-06-12 10:47:04 UTC E16 - swe484-sglang-exp16b-c192-hicache64-1800s

Question:

```text
c192 with HiCache64; stable-latency candidate if c224/c256 HiCache still has tail issues.
```

Run root:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-e16-rerun-newmetrics-20260612_094945/16_swe484-sglang-exp16b-c192-hicache64-1800s
```

Status:

```text
driver_status=0
patches=314 timelines=484 finish=314 eval=314 sglang_generate_end=18629
```

Rollout:

```text
solved=204 / 484 accuracy=0.4214876033057851 reward_mean=0.38608815426997245
```

Request metrics from timeline:

```text
requests=18629 cache_hit=96.95% wall_p50/p95/p99=12.42s / 19.45s / 22.13s
<8K: n=6 cache=58.55% p50/p95/p99=12.82s / 14.82s / 15.07s
8-32K: n=3891 cache=96.78% p50/p95/p99=12.34s / 18.89s / 21.19s
32-128K: n=14732 cache=96.97% p50/p95/p99=12.46s / 19.60s / 22.37s
>128K: n=0 cache=NA p50/p95/p99=NA / NA / NA
```

Engine/headline metrics:

```text
cache_delta_ratio=0.9695552820829226
queued_reqs_max=11.0 retracted_delta=0.0 running_reqs_max=106.0
gpu_util_avg_mean=54.076893353941266
session_wall_p50/p99=696.9057214823551 / 1804.443058138025 ratio=2.589221185183958
```

Plot:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-e16-rerun-newmetrics-20260612_094945/16_swe484-sglang-exp16b-c192-hicache64-1800s/efficiency_plots/index.html
```
