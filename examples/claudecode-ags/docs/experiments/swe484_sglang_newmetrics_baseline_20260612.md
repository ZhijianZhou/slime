# SWE484 SGLang Efficiency Overnight Sweep - 2026-06-11

Goal: run 10 experiments for the c128/c256 agent rollout workload and find a better efficiency point by morning.

Baseline references:

- E4 c128 no HiCache: per-request cache hit 96.51%, generate p99 19.69s.
- E5 c256 no HiCache: per-request cache hit 92.52%, generate p99 39.02s.
- E6c c256 HiCache64 partial: cache hit 97.17%, generate p99 31.68s, but stalled at 482/484 finish/eval.

This sweep focuses on smaller HiCache sizes and c192/c224/c256 tradeoffs. A run is judged by request cache/E2E, queue/retraction, GPU utilization, and trajectory completion stability.


## 2026-06-12 08:24:19 UTC E16 - swe484-sglang-exp16b-c192-hicache64-1800s

Question:

```text
c192 with HiCache64; stable-latency candidate if c224/c256 HiCache still has tail issues.
```

Run root:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-newmetrics-baseline-20260612/16_swe484-sglang-exp16b-c192-hicache64-1800s
```

Status:

```text
driver_status=0
patches=484 timelines=484 finish=484 eval=484 sglang_generate_end=22371
```

Rollout:

```text
solved=291 / 484 accuracy=0.6012396694214877 reward_mean=0.5409320477502296
```

Request metrics from timeline:

```text
requests=22371 cache_hit=96.94% wall_p50/p95/p99=14.64s / 20.21s / 24.20s
<8K: n=2 cache=34.46% p50/p95/p99=11.92s / 13.59s / 13.73s
8-32K: n=4079 cache=96.77% p50/p95/p99=14.86s / 19.61s / 22.19s
32-128K: n=18290 cache=96.96% p50/p95/p99=14.58s / 20.38s / 24.68s
>128K: n=0 cache=NA p50/p95/p99=NA / NA / NA
```

Engine/headline metrics:

```text
cache_delta_ratio=0.9693461446959932
queued_reqs_max=20.0 retracted_delta=0.0 running_reqs_max=112.0
gpu_util_avg_mean=55.00909090909091
session_wall_p50/p99=864.3827235777862 / 1957.0207325457131 ratio=2.2640673849257005
```

Plot:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-newmetrics-baseline-20260612/16_swe484-sglang-exp16b-c192-hicache64-1800s/efficiency_plots/index.html
```
