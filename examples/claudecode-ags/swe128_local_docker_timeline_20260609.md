# SWE128 Local Docker Timeline Eval - 2026-06-09

## Scope

Local-in-Docker SWE-bench eval for 128 samples with AGS sandbox timeline
recording enabled. The run used TP=2 with the no-EFA NCCL guard.

Script:

```bash
examples/claudecode-ags/run_swe128_local_docker_timeline_35b_ags.sh
```

Run root:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe128-local-docker-timeline-35b-ags-tp2-efaguard/eval_20260609_075042
```

## Script Changes

Added explicit Claude Code auto-compact envs:

```bash
export SWE_CLAUDE_CODE_AUTO_COMPACT_WINDOW="${SWE_CLAUDE_CODE_AUTO_COMPACT_WINDOW:-80000}"
export SWE_CLAUDE_AUTOCOMPACT_PCT_OVERRIDE="${SWE_CLAUDE_AUTOCOMPACT_PCT_OVERRIDE:-0.83}"
```

Also added both envs to the Ray runtime env passthrough list:

```text
SWE_CLAUDE_CODE_AUTO_COMPACT_WINDOW
SWE_CLAUDE_AUTOCOMPACT_PCT_OVERRIDE
```

The `0.83` default matches the existing 80k compact window against the 96k
rollout context cap (`80000 / 96000 ~= 0.833`).

## Run Result

This run was started before the new explicit auto-compact envs were added, so
it should be treated as the old-config baseline for the next comparison.

Ray job:

```text
raysubmit_sRhVmuf7XvZxsN4y
```

Ray job status:

```text
succeeded
```

Rollout:

```text
128 / 128 completed
```

Metrics:

```text
pass@1      0.4296875
solved      55 / 128
reward_mean 0.4088541666666667
F2P         564 / 695 = 0.8115107913669065
P2P         9449 / 13723 = 0.6885520658748087
```

Artifacts:

```text
rollout dump:
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe128-local-docker-timeline-35b-ags-tp2-efaguard/eval_20260609_075042/rollout_0.pt

metrics:
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe128-local-docker-timeline-35b-ags-tp2-efaguard/eval_20260609_075042/swebench_metrics.json
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe128-local-docker-timeline-35b-ags-tp2-efaguard/eval_20260609_075042/swebench_per_problem.jsonl

timeline:
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe128-local-docker-timeline-35b-ags-tp2-efaguard/eval_20260609_075042/timeline_report.html
```

## Timeline Summary

The generated timeline report contains:

```text
sessions       128
spans          14429
error markers 112
```

Key durations:

```text
rollout p50 / p90 / max       480.9s / 850.7s / 1534.2s
claude_run p50 / p90 / max    409.4s / 775.4s / 1460.6s
sandbox_boot p50 / p90 / max  48.3s / 50.1s / 51.0s
ags_exec p50 / p90 / max      1.13s / 2.83s / 71.7s
sglang_generate p50 / p90/max 5.60s / 9.63s / 34.1s
eval p50 / p90 / max          20.4s / 24.5s / 90.2s
```

Interpretation:

- Sandbox startup was not the bottleneck in this run.
- The long tail came from Claude Code multi-segment samples, mostly Django
  cases. Examples observed in stdout:
  - `django__django-11740`: solved, elapsed 1297.1s, segments=3.
  - `django__django-13346`: failed, elapsed 1398.3s, segments=2.
  - `django__django-10973`: failed, elapsed 1534.2s, segments=2.
- The timeline reported `sglang_generate_skipped=112`, consistent with context
  pressure near the 96k adapter cap.

## Connectivity Notes

No AGS `/execute 404` was observed in the collected timeline summary:

```text
ags_execute_404 0
```

During the run, HTTP 404 lines such as `HEAD /` or `GET /actuator/health`
appeared in adapter logs. Those are external/root-path probes and are not the
same as AGS `/execute` failures.

## Follow-up

The same 128 samples were rerun after the explicit auto-compact envs were
active.

Run root:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe128-local-docker-timeline-35b-ags-tp2-compactenv/eval_20260609_082900
```

Ray job:

```text
raysubmit_Hfrc18aHMyVKEm1i
```

Ray job status:

```text
succeeded
```

Metrics:

```text
pass@1      0.2578125
solved      33 / 128
reward_mean 0.06298828125
F2P         501 / 695 = 0.720863309352518
P2P         9849 / 13723 = 0.7177002113240545
```

Timeline:

```text
sessions       128
spans          5039
error markers 5
```

Key durations:

```text
rollout p50 / p90 / max       174.8s / 196.3s / 294.4s
claude_run p50 / p90 / max    104.2s / 123.6s / 221.2s
sandbox_boot p50 / p90 / max  49.4s / 51.0s / 52.6s
sandbox_enter p50 / p90 / max 35.9s / 38.3s / 41.7s
toolchain p50 / p90 / max     13.5s / 17.6s / 20.0s
ags_exec p50 / p90 / max      1.25s / 5.26s / 70.46s
sglang_generate p50/p90/max   4.09s / 25.49s / 44.58s
eval p50 / p90 / max          18.9s / 23.5s / 86.3s
```

Context pressure improved:

```text
sglang_generate_skipped 5
prompt exceeds max_context_tokens 5
AGS /execute 404 0
```

However, accuracy regressed sharply. The diagnostics JSON files contain the
Claude Code trajectory inline in `claude_trajectory_jsonl`; the final result for
most failed samples reports:

```text
Autocompact is thrashing: the context refilled to the limit within 3 turns of
the previous compact, 3 times in a row.
```

Exit code distribution:

```text
claude_exit_code=1  127
claude_exit_code=0  1
```

This means the explicit 80k / 0.83 auto-compact setting reduced adapter context
overflow, but caused Claude Code to terminate many trajectories early due to
autocompact thrashing. Do not lower the compact threshold further without also
changing the prompt/tool behavior that refills the context so quickly.
