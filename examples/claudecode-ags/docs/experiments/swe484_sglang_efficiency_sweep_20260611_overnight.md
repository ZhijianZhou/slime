# SWE484 SGLang Efficiency Overnight Sweep - 2026-06-11

Goal: run 10 experiments for the c128/c256 agent rollout workload and find a better efficiency point by morning.

Baseline references:

- E4 c128 no HiCache: per-request cache hit 96.51%, generate p99 19.69s.
- E5 c256 no HiCache: per-request cache hit 92.52%, generate p99 39.02s.
- E6c c256 HiCache64 partial: cache hit 97.17%, generate p99 31.68s, but stalled at 482/484 finish/eval.

This sweep focuses on smaller HiCache sizes and c192/c224/c256 tradeoffs. A run is judged by request cache/E2E, queue/retraction, GPU utilization, and trajectory completion stability.


## 2026-06-11 13:44:41 UTC E7 - swe484-sglang-exp07-c256-hicache16-1800s

Question:

```text
c256 with smaller CPU HiCache 16 GB per engine; test whether cache recovers without HiCache64 tail stall.
```

Run root:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-efficiency-sweep-20260611/7_swe484-sglang-exp07-c256-hicache16-1800s
```

Status:

```text
driver_status=1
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
gpu_util_avg_mean=3.005952380952381
session_wall_p50/p99=None / None ratio=None
```

Plot:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-efficiency-sweep-20260611/7_swe484-sglang-exp07-c256-hicache16-1800s/efficiency_plots/index.html
```

Log tail:

```text
[36m(SGLangEngine pid=2032426)[0m     scheduler = Scheduler([32m [repeated 4x across cluster][0m
[36m(SGLangEngine pid=2032426)[0m                 ^^^^^^^^^^[32m [repeated 4x across cluster][0m
[36m(SGLangEngine pid=2032426)[0m   File "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py", line 445, in __init__[32m [repeated 4x across cluster][0m
[36m(SGLangEngine pid=2032426)[0m     self.init_cache_with_memory_pool()[32m [repeated 4x across cluster][0m
[36m(SGLangEngine pid=2032426)[0m   File "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py", line 925, in init_cache_with_memory_pool[32m [repeated 4x across cluster][0m
[36m(SGLangEngine pid=2032426)[0m     self.tree_cache = HiMambaRadixCache([32m [repeated 4x across cluster][0m
[36m(SGLangEngine pid=2032426)[0m                       ^^^^^^^^^^^^^^^^^^[32m [repeated 4x across cluster][0m
[36m(SGLangEngine pid=2032426)[0m   File "/sgl-workspace/sglang/python/sglang/srt/mem_cache/hi_mamba_radix_cache.py", line 142, in __init__[32m [repeated 4x across cluster][0m
[36m(SGLangEngine pid=2032426)[0m     attach_hybrid_pool_to_mamba_cache([32m [repeated 4x across cluster][0m
[36m(SGLangEngine pid=2032426)[0m [2026-06-11 13:44:08] Received sigquit from a child process. It usually means the child failed.[32m [repeated 3x across cluster][0m
2026-06-11 13:44:14,725	ERR cli.py:73 -- [31m---------------------------------------[39m
2026-06-11 13:44:14,725	ERR cli.py:74 -- [31mJob 'raysubmit_a8C3XM4kPXwhy6uC' failed[39m
2026-06-11 13:44:14,725	ERR cli.py:75 -- [31m---------------------------------------[39m
2026-06-11 13:44:14,725	INFO cli.py:88 -- Status message: Job entrypoint command failed with exit code 1, last available logs (truncated to 20,000 chars):
[36m(SGLangEngine pid=2032426)[0m     scheduler = Scheduler([32m [repeated 4x across cluster][0m
[36m(SGLangEngine pid=2032426)[0m                 ^^^^^^^^^^[32m [repeated 4x across cluster][0m
[36m(SGLangEngine pid=2032426)[0m   File "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py", line 445, in __init__[32m [repeated 4x across cluster][0m
[36m(SGLangEngine pid=2032426)[0m     self.init_cache_with_memory_pool()[32m [repeated 4x across cluster][0m
[36m(SGLangEngine pid=2032426)[0m   File "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py", line 925, in init_cache_with_memory_pool[32m [repeated 4x across cluster][0m
[36m(SGLangEngine pid=2032426)[0m     self.tree_cache = HiMambaRadixCache([32m [repeated 4x across cluster][0m
[36m(SGLangEngine pid=2032426)[0m                       ^^^^^^^^^^^^^^^^^^[32m [repeated 4x across cluster][0m
[36m(SGLangEngine pid=2032426)[0m   File "/sgl-workspace/sglang/python/sglang/srt/mem_cache/hi_mamba_radix_cache.py", line 142, in __init__[32m [repeated 4x across cluster][0m
[36m(SGLangEngine pid=2032426)[0m     attach_hybrid_pool_to_mamba_cache([32m [repeated 4x across cluster][0m
[36m(SGLangEngine pid=2032426)[0m [2026-06-11 13:44:08] Received sigquit from a child process. It usually means the child failed.[32m [repeated 3x across cluster][0m

```

## 2026-06-11 13:47:29 UTC E8 - swe484-sglang-exp08-c256-hicache32-1800s

Question:

```text
c256 with CPU HiCache 32 GB per engine; middle point between no HiCache and partial HiCache64.
```

Run root:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-efficiency-sweep-20260611/8_swe484-sglang-exp08-c256-hicache32-1800s
```

Status:

```text
driver_status=1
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
gpu_util_avg_mean=3.0364583333333335
session_wall_p50/p99=None / None ratio=None
```

Plot:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-efficiency-sweep-20260611/8_swe484-sglang-exp08-c256-hicache32-1800s/efficiency_plots/index.html
```

Log tail:

```text
[36m(SGLangEngine pid=2054226)[0m     scheduler = Scheduler([32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2054226)[0m                 ^^^^^^^^^^[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2054226)[0m   File "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py", line 445, in __init__[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2054226)[0m     self.init_cache_with_memory_pool()[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2054226)[0m   File "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py", line 925, in init_cache_with_memory_pool[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2054226)[0m     self.tree_cache = HiMambaRadixCache([32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2054226)[0m                       ^^^^^^^^^^^^^^^^^^[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2054226)[0m   File "/sgl-workspace/sglang/python/sglang/srt/mem_cache/hi_mamba_radix_cache.py", line 142, in __init__[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2054226)[0m     attach_hybrid_pool_to_mamba_cache([32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2054226)[0m [2026-06-11 13:46:53] Received sigquit from a child process. It usually means the child failed.[32m [repeated 4x across cluster][0m
2026-06-11 13:47:02,003	ERR cli.py:73 -- [31m---------------------------------------[39m
2026-06-11 13:47:02,003	ERR cli.py:74 -- [31mJob 'raysubmit_CnvwBQVCprWksfNT' failed[39m
2026-06-11 13:47:02,003	ERR cli.py:75 -- [31m---------------------------------------[39m
2026-06-11 13:47:02,003	INFO cli.py:88 -- Status message: Job entrypoint command failed with exit code 1, last available logs (truncated to 20,000 chars):
[36m(SGLangEngine pid=2054226)[0m     scheduler = Scheduler([32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2054226)[0m                 ^^^^^^^^^^[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2054226)[0m   File "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py", line 445, in __init__[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2054226)[0m     self.init_cache_with_memory_pool()[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2054226)[0m   File "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py", line 925, in init_cache_with_memory_pool[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2054226)[0m     self.tree_cache = HiMambaRadixCache([32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2054226)[0m                       ^^^^^^^^^^^^^^^^^^[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2054226)[0m   File "/sgl-workspace/sglang/python/sglang/srt/mem_cache/hi_mamba_radix_cache.py", line 142, in __init__[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2054226)[0m     attach_hybrid_pool_to_mamba_cache([32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2054226)[0m [2026-06-11 13:46:53] Received sigquit from a child process. It usually means the child failed.[32m [repeated 4x across cluster][0m

```

## 2026-06-11 14:52:24 UTC E9 - swe484-sglang-exp09b-c256-hicache64-mixed-1800s

Question:

```text
c256 with HiCache64 plus mixed chunk; retry only the known-valid HiCache size and test whether mixed chunk improves request tail.
```

Run root:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-efficiency-sweep-20260611/9_swe484-sglang-exp09b-c256-hicache64-mixed-1800s
```

Status:

```text
driver_status=0
patches=484 timelines=484 finish=484 eval=484 sglang_generate_end=20613
```

Rollout:

```text
solved=286 / 484 accuracy=0.5909090909090909 reward_mean=0.5490702479338843
```

Request metrics from timeline:

```text
requests=20613 cache_hit=97.27% wall_p50/p95/p99=19.52s / 28.74s / 32.65s
<8K: n=8 cache=81.46% p50/p95/p99=16.51s / 20.87s / 21.58s
8-32K: n=4054 cache=96.83% p50/p95/p99=19.09s / 28.53s / 30.90s
32-128K: n=16551 cache=97.32% p50/p95/p99=19.63s / 28.81s / 33.21s
>128K: n=0 cache=NA p50/p95/p99=NA / NA / NA
```

Engine/headline metrics:

```text
cache_delta_ratio=0.9753244831460662
queued_reqs_max=14.0 retracted_delta=0.0 running_reqs_max=166.0
gpu_util_avg_mean=54.13412921348315
session_wall_p50/p99=1137.6651828354225 / 1992.5931841745137 ratio=1.751475930034476
```

Plot:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-efficiency-sweep-20260611/9_swe484-sglang-exp09b-c256-hicache64-mixed-1800s/efficiency_plots/index.html
```

## 2026-06-11 15:54:23 UTC E10 - swe484-sglang-exp10b-c256-hicache64-maxrun48-1800s

Question:

```text
c256 with HiCache64 and max_running_requests 48 per engine; reduce scheduler pressure while preserving high arrival concurrency.
```

Run root:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-efficiency-sweep-20260611/10_swe484-sglang-exp10b-c256-hicache64-maxrun48-1800s
```

Status:

```text
driver_status=0
patches=483 timelines=484 finish=483 eval=483 sglang_generate_end=20648
```

Rollout:

```text
solved=280 / 484 accuracy=0.5785123966942148 reward_mean=0.5270144628099174
```

Request metrics from timeline:

```text
requests=20648 cache_hit=97.15% wall_p50/p95/p99=19.25s / 29.68s / 33.43s
<8K: n=4 cache=69.76% p50/p95/p99=13.46s / 16.89s / 17.17s
8-32K: n=4042 cache=96.87% p50/p95/p99=19.03s / 29.28s / 31.90s
32-128K: n=16602 cache=97.18% p50/p95/p99=19.33s / 29.80s / 33.80s
>128K: n=0 cache=NA p50/p95/p99=NA / NA / NA
```

Engine/headline metrics:

```text
cache_delta_ratio=0.9714727497927467
queued_reqs_max=7.0 retracted_delta=0.0 running_reqs_max=109.0
gpu_util_avg_mean=54.23372933884298
session_wall_p50/p99=1135.2721436652355 / 1988.8142737074754 ratio=1.7518392262198665
```

Plot:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-efficiency-sweep-20260611/10_swe484-sglang-exp10b-c256-hicache64-maxrun48-1800s/efficiency_plots/index.html
```

## 2026-06-11 16:58:08 UTC E11 - swe484-sglang-exp11-c256-mem080-nohicache-1800s

Question:

```text
c256 no HiCache with mem_fraction_static 0.80; test if more GPU KV cache alone fixes eviction pressure.
```

Run root:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-efficiency-sweep-20260611/11_swe484-sglang-exp11-c256-mem080-nohicache-1800s
```

Status:

```text
driver_status=0
patches=484 timelines=484 finish=483 eval=483 sglang_generate_end=21124
```

Rollout:

```text
solved=281 / 484 accuracy=0.5805785123966942 reward_mean=0.5396694214876033
```

Request metrics from timeline:

```text
requests=21124 cache_hit=94.18% wall_p50/p95/p99=19.29s / 28.96s / 34.55s
<8K: n=4 cache=48.83% p50/p95/p99=15.23s / 17.05s / 17.09s
8-32K: n=4043 cache=96.34% p50/p95/p99=19.00s / 28.60s / 31.40s
32-128K: n=17077 cache=93.94% p50/p95/p99=19.39s / 29.07s / 35.24s
>128K: n=0 cache=NA p50/p95/p99=NA / NA / NA
```

Engine/headline metrics:

```text
cache_delta_ratio=0.9414939723156763
queued_reqs_max=24.0 retracted_delta=0.0 running_reqs_max=106.0
gpu_util_avg_mean=52.99975181998676
session_wall_p50/p99=1137.4616636112332 / 2007.2781681496654 ratio=1.7646996222948943
```

Plot:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-efficiency-sweep-20260611/11_swe484-sglang-exp11-c256-mem080-nohicache-1800s/efficiency_plots/index.html
```

## 2026-06-11 18:00:09 UTC E12 - swe484-sglang-exp12-c256-mem085-nohicache-1800s

Question:

```text
c256 no HiCache with mem_fraction_static 0.85; aggressive GPU KV pool increase, watch startup/OOM and retractions.
```

Run root:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-efficiency-sweep-20260611/12_swe484-sglang-exp12-c256-mem085-nohicache-1800s
```

Status:

```text
driver_status=0
patches=484 timelines=484 finish=484 eval=484 sglang_generate_end=20994
```

Rollout:

```text
solved=280 / 484 accuracy=0.5785123966942148 reward_mean=0.5347910927456382
```

Request metrics from timeline:

```text
requests=20994 cache_hit=94.27% wall_p50/p95/p99=18.49s / 29.20s / 36.03s
<8K: n=8 cache=44.68% p50/p95/p99=12.59s / 15.73s / 16.26s
8-32K: n=4065 cache=96.39% p50/p95/p99=17.68s / 27.86s / 34.43s
32-128K: n=16921 cache=94.02% p50/p95/p99=18.71s / 29.48s / 36.21s
>128K: n=0 cache=NA p50/p95/p99=NA / NA / NA
```

Engine/headline metrics:

```text
cache_delta_ratio=0.9425151224067299
queued_reqs_max=26.0 retracted_delta=0.0 running_reqs_max=126.0
gpu_util_avg_mean=51.88451733514616
session_wall_p50/p99=1083.3701262464747 / 1976.5597376306168 ratio=1.8244547175015373
```

Plot:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-efficiency-sweep-20260611/12_swe484-sglang-exp12-c256-mem085-nohicache-1800s/efficiency_plots/index.html
```

## 2026-06-11 19:03:06 UTC E13 - swe484-sglang-exp13-c224-nohicache-1800s

Question:

```text
c224 no HiCache; concurrency compromise to recover cache locality while keeping more throughput than c128.
```

Run root:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-efficiency-sweep-20260611/13_swe484-sglang-exp13-c224-nohicache-1800s
```

Status:

```text
driver_status=0
patches=484 timelines=484 finish=483 eval=483 sglang_generate_end=22033
```

Rollout:

```text
solved=290 / 484 accuracy=0.5991735537190083 reward_mean=0.5476584022038568
```

Request metrics from timeline:

```text
requests=22033 cache_hit=93.97% wall_p50/p95/p99=16.90s / 25.74s / 31.07s
<8K: n=10 cache=58.14% p50/p95/p99=13.83s / 21.70s / 23.72s
8-32K: n=4174 cache=96.49% p50/p95/p99=17.13s / 24.96s / 28.66s
32-128K: n=17849 cache=93.69% p50/p95/p99=16.83s / 25.95s / 31.64s
>128K: n=0 cache=NA p50/p95/p99=NA / NA / NA
```

Engine/headline metrics:

```text
cache_delta_ratio=0.9396217064896665
queued_reqs_max=19.0 retracted_delta=0.0 running_reqs_max=143.0
gpu_util_avg_mean=56.41543871399866
session_wall_p50/p99=1032.0818515275605 / 1964.3858556444384 ratio=1.9033237070654776
```

Plot:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-efficiency-sweep-20260611/13_swe484-sglang-exp13-c224-nohicache-1800s/efficiency_plots/index.html
```

## 2026-06-11 19:05:30 UTC E14 - swe484-sglang-exp14b-c224-hicache64-1800s

Question:

```text
c224 with HiCache64; test whether moderate concurrency plus known-valid CPU cache gives stable best E2E.
```

Run root:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-efficiency-sweep-20260611/14_swe484-sglang-exp14b-c224-hicache64-1800s
```

Status:

```text
driver_status=1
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
gpu_util_avg_mean=40.91304347826087
session_wall_p50/p99=None / None ratio=None
```

Plot:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-efficiency-sweep-20260611/14_swe484-sglang-exp14b-c224-hicache64-1800s/efficiency_plots/index.html
```

Log tail:

```text
[36m(SGLangEngine pid=2945453)[0m     config = configurator.calculate_pool_sizes(available_bytes, page_size)[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2945453)[0m              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2945453)[0m   File "/sgl-workspace/sglang/python/sglang/srt/model_executor/pool_configurator.py", line 187, in calculate_pool_sizes[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2945453)[0m     return MemoryPoolConfig(max_total_num_tokens=max_total_num_tokens)[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2945453)[0m            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2945453)[0m   File "<string>", line 12, in __init__[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2945453)[0m   File "/sgl-workspace/sglang/python/sglang/srt/model_executor/pool_configurator.py", line 56, in __post_init__[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2945453)[0m     raise RuntimeError(msg)[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2945453)[0m RuntimeError: Not enough memory. Please try to increase --mem-fraction-static.[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2945453)[0m [2026-06-11 19:04:55] Received sigquit from a child process. It usually means the child failed.[32m [repeated 3x across cluster][0m
2026-06-11 19:05:03,035	ERR cli.py:73 -- [31m---------------------------------------[39m
2026-06-11 19:05:03,035	ERR cli.py:74 -- [31mJob 'raysubmit_snD4gvMtEDvu68ka' failed[39m
2026-06-11 19:05:03,035	ERR cli.py:75 -- [31m---------------------------------------[39m
2026-06-11 19:05:03,035	INFO cli.py:88 -- Status message: Job entrypoint command failed with exit code 1, last available logs (truncated to 20,000 chars):
[36m(SGLangEngine pid=2945453)[0m     config = configurator.calculate_pool_sizes(available_bytes, page_size)[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2945453)[0m              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2945453)[0m   File "/sgl-workspace/sglang/python/sglang/srt/model_executor/pool_configurator.py", line 187, in calculate_pool_sizes[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2945453)[0m     return MemoryPoolConfig(max_total_num_tokens=max_total_num_tokens)[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2945453)[0m            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2945453)[0m   File "<string>", line 12, in __init__[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2945453)[0m   File "/sgl-workspace/sglang/python/sglang/srt/model_executor/pool_configurator.py", line 56, in __post_init__[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2945453)[0m     raise RuntimeError(msg)[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2945453)[0m RuntimeError: Not enough memory. Please try to increase --mem-fraction-static.[32m [repeated 6x across cluster][0m
[36m(SGLangEngine pid=2945453)[0m [2026-06-11 19:04:55] Received sigquit from a child process. It usually means the child failed.[32m [repeated 3x across cluster][0m

```

## 2026-06-11 20:13:02 UTC E15 - swe484-sglang-exp15-c192-nohicache-1800s

Question:

```text
c192 no HiCache; lower-pressure control to quantify cache/throughput tradeoff versus c256.
```

Run root:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-efficiency-sweep-20260611/15_swe484-sglang-exp15-c192-nohicache-1800s
```

Status:

```text
driver_status=0
patches=484 timelines=484 finish=484 eval=484 sglang_generate_end=24277
```

Rollout:

```text
solved=296 / 484 accuracy=0.6115702479338843 reward_mean=0.5286620078486107
```

Request metrics from timeline:

```text
requests=24277 cache_hit=95.00% wall_p50/p95/p99=14.57s / 22.01s / 27.37s
<8K: n=2 cache=49.47% p50/p95/p99=9.46s / 9.69s / 9.71s
8-32K: n=4095 cache=96.28% p50/p95/p99=14.51s / 20.77s / 24.22s
32-128K: n=20180 cache=94.88% p50/p95/p99=14.59s / 22.29s / 27.81s
>128K: n=0 cache=NA p50/p95/p99=NA / NA / NA
```

Engine/headline metrics:

```text
cache_delta_ratio=0.9499629229197626
queued_reqs_max=22.0 retracted_delta=0.0 running_reqs_max=88.0
gpu_util_avg_mean=57.618828125
session_wall_p50/p99=950.0740550141782 / 1961.1746166648995 ratio=2.0642334208733155
```

Plot:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-efficiency-sweep-20260611/15_swe484-sglang-exp15-c192-nohicache-1800s/efficiency_plots/index.html
```

## 2026-06-11 21:17:37 UTC E16 - swe484-sglang-exp16b-c192-hicache64-1800s

Question:

```text
c192 with HiCache64; stable-latency candidate if c224/c256 HiCache still has tail issues.
```

Run root:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-efficiency-sweep-20260611/16_swe484-sglang-exp16b-c192-hicache64-1800s
```

Status:

```text
driver_status=0
patches=484 timelines=484 finish=484 eval=484 sglang_generate_end=21905
```

Rollout:

```text
solved=295 / 484 accuracy=0.609504132231405 reward_mean=0.546900826446281
```

Request metrics from timeline:

```text
requests=21905 cache_hit=96.92% wall_p50/p95/p99=15.16s / 21.16s / 25.04s
<8K: n=8 cache=71.81% p50/p95/p99=12.67s / 16.87s / 16.92s
8-32K: n=4000 cache=96.76% p50/p95/p99=15.26s / 20.86s / 22.76s
32-128K: n=17897 cache=96.94% p50/p95/p99=15.13s / 21.27s / 25.68s
>128K: n=0 cache=NA p50/p95/p99=NA / NA / NA
```

Engine/headline metrics:

```text
cache_delta_ratio=0.9691622714205836
queued_reqs_max=11.0 retracted_delta=0.0 running_reqs_max=115.0
gpu_util_avg_mean=56.8279702970297
session_wall_p50/p99=852.167513308581 / 1940.1768410587313 ratio=2.276755228001948
```

Plot:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-sglang-efficiency-sweep-20260611/16_swe484-sglang-exp16b-c192-hicache64-1800s/efficiency_plots/index.html
```
