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

## Pytest Parser Visibility Fix

During the TP=2 / 128k / official Claude env rerun, early completed samples
showed a suspicious repo split:

```text
Astropy completed 17 / solved 0
Django completed 68 / solved 44
```

`astropy__astropy-12907` was a clear counterexample to a pure model-capability
explanation: Claude Code made the expected `separable.py` edit and local tests
passed, but reward was still 0. A direct parser check showed the issue:
SWE-bench `parse_log_pytest_v2` cannot map quiet pytest output such as
`15 passed` back to F2P/P2P node ids. It requires per-test lines like
`path::test PASSED`.

Fix applied:

```text
examples/claudecode-ags/verify_gold_patches_pooled.py
  - default pytest eval command changed from `python -m pytest -q` to
    `python -m pytest -vv`
  - pytest commands from repo specs are normalized to remove `-q/--quiet` and
    ensure verbose output

examples/claudecode-ags/cc_swe493.eval_le300_max.official.report3x_resolved3_484.slime.jsonl
  - all 484 `metadata.eval_cmd` values rebuilt from SWE-bench metadata
  - 253 pytest-based rows now use verbose output
  - remaining quiet pytest commands: 0
```

The TP=2 run that was already in progress before this fix still used the old
quiet eval commands, so pytest-repo rewards from that run should be treated as
invalid. A fresh run is needed to measure accuracy after this fix.

## TP=2 Rerun After Pytest Verbose Parser Fix

Run:

```text
2026-06-09 10:59:58 UTC
direct docker exec inside qy-dexterzhou-gpu0_1_2_3_4_5_6_7
CC_EXPERIMENT=swe128-local-docker-timeline-35b-ags-tp2-rerun-20260609
RUNNING_INSIDE_DOCKER=1
ROLLOUT_TP_SIZE=2
ROLLOUT_NUM_GPUS_PER_ENGINE=2
ROLLOUT_NUM_GPUS=8
RESTART_RAY=1
```

The first host-wrapper attempt was stopped because the wrapper did not forward
the shell `ROLLOUT_TP_SIZE=2` override into Docker, so it launched with the
script default TP=8. The valid run is:

```text
run root   /mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe128-local-docker-timeline-35b-ags-tp2-rerun-20260609/eval_20260609_105958
ray job    raysubmit_yVQKb7iRRJpNUe6U
metrics    swebench_metrics.json
timeline   timeline_report.html
```

Runtime settings confirmed in log:

```text
TP=2, 4 SGLang engines on 8 GPUs
SGLANG_SERVER_CONCURRENCY=128
SWE_BOOT_CONCURRENCY=128
effective rollout concurrency=512
rollout_max_context_len=128000
SLIME_AGENT_AGS_TIMEOUT=60m
EFA unavailable locally, so NCCL_NET_PLUGIN=none and NCCL_TUNER_PLUGIN=none
sandbox tcp_slow_start_after_idle=0 applied
SWE-bench parser/report path enabled
```

Final metrics:

```text
num_problems 128
num_trials   128
num_solved   66
pass@1       0.515625
accuracy     0.515625
reward_mean  0.42176339285714287
F2P          586 / 695    pass_ratio 0.8431654676258993
P2P          10014 / 13723 pass_ratio 0.7297238213218684
```

Repo split:

```text
Astropy 22 / 0
Django  106 / 66
```

The Astropy 0/22 pattern is still systematic after verbose pytest output. One
representative case, `astropy__astropy-14365`, had a plausible edit and local
Astropy tests passing in the trajectory, but official grading still reported
reward 0. This points away from pure model capability and toward remaining
Astropy-specific eval command / parser / environment mismatch.

Timeline output:

```text
timeline_report.html: 128 sessions, 17278 spans, 0 error markers
raw timeline jsonl:   128 files, 53876 event rows
raw event rows per session: min 96, p50 278, p95 1172, max 2516
all sessions ended with finish_session_cleanup_end
```

Longest sessions by raw event count:

```text
django__django-11138    2516 events, 1837.3s, 10 segments, solved=False
django__django-10554    2328 events, 1881.5s, 24 segments, solved=False
django__django-13417    2144 events, 1525.0s,  2 segments, solved=True
astropy__astropy-7671   2060 events, 1511.1s,  3 segments, solved=False
django__django-13112    2054 events, 1678.0s,  7 segments, solved=True
django__django-11734    1826 events, 1637.6s, 18 segments, solved=False
```

Segment distribution from rollout log:

```text
1 segment: 82 samples
2 segments: 22 samples
3 segments: 7 samples
4 segments: 6 samples
5+ segments: 11 samples
max segments: 24 on django__django-10554
```

Key error counters from the final log:

```text
Autocompact is thrashing       0
prompt exceeds                 0
/execute                       0
Segmentation fault             0
Failed to send typed request   1
route=/generate failure marker 1
Traceback                      10
```

Interpretation:

```text
1. The 128k context / official Claude env path fixed the previous early
   autocompact-thrashing collapse.
2. The fresh verbose-pytest run improved measured pass@1 to 66/128, but Astropy
   remains 0/22 and should be debugged separately.
3. Runtime is dominated by a small long tail of multi-segment samples. The final
   few Django tasks drove total rollout time past 30 minutes despite most
   samples finishing much earlier.
4. No AGS /execute 404 showed up in this run. The single router /generate send
   failure did not abort the job.
```

## Patch And Eval Artifact Capture

Added before the next rerun:

```text
Claude Code exit -> git diff --binary -> save generated patch -> clean eval sandbox
```

The rollout path now persists per-rollout debugging artifacts next to the saved
rollout dump:

```text
generated_patches/{instance_id}__r{rollout_id}__{session_id}.patch
eval_outputs/{instance_id}__r{rollout_id}__{session_id}.stdout.txt
eval_outputs/{instance_id}__r{rollout_id}__{session_id}.stderr.txt
```

Sample metadata and the SWE-bench metric trial rows now include:

```text
model_patch_path
model_patch_bytes
model_patch_sha256
claude_exit_code
claude_diagnostic_path
eval_stdout_path
eval_stdout_bytes
eval_stdout_sha256
eval_stderr_path
eval_stderr_bytes
eval_stderr_sha256
```

This is intended to make Astropy and parser failures inspectable after sandbox
cleanup, without embedding large patch/stdout/stderr payloads into the rollout
`.pt` file.

Verification before rerun:

```text
python3 -m pytest \
  tests/codeagent/test_coding_agent_metadata_unit.py \
  tests/codeagent/test_swebench_rollout_metrics.py \
  tests/codeagent/test_coding_agent_sandbox_unit.py -q

33 passed
```

## TP=2 Parser-Fix Rerun After Astropy Pytest Progress Normalization

Root cause found from the previous artifact run:

```text
prior run root:
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe128-local-docker-timeline-35b-ags/eval_20260609_115335

case:
astropy__astropy-7671
```

The generated patch for `astropy__astropy-7671` was plausible and the raw eval
stdout showed all four target tests passing. The grade was still `0.0` because
SWE-bench's Astropy pytest parser did not recognize old pytest progress suffix
lines like:

```text
astropy/utils/tests/test_introspection.py::test_minversion PASSED        [100%]
```

The local fix normalizes parser input by stripping trailing pytest progress
suffixes of the form `[ 25%]`, `[100%]`, etc. before calling the official
SWE-bench parser.

Focused Docker verification before the rerun:

```text
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc \
  "cd /mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime && \
   python3 -m pytest \
     tests/codeagent/test_claudecode_ags_gold_verify.py::test_grade_swebench_eval_parses_pytest_progress_suffix_lines -q"

1 passed
```

Broader parser / metadata verification:

```text
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc \
  "cd /mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime && \
   python3 -m pytest \
     tests/codeagent/test_coding_agent_metadata_unit.py \
     tests/codeagent/test_swebench_rollout_metrics.py \
     tests/codeagent/test_claudecode_ags_gold_verify.py -q"

42 passed, 2 warnings
```

First fresh rerun attempt:

```text
experiment:
swe128-local-docker-timeline-35b-ags-tp2-parserfix-20260609

run root:
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe128-local-docker-timeline-35b-ags-tp2-parserfix-20260609/eval_20260609_130244

ray job:
raysubmit_fQ66HjpgE9Mkj4Cs

command shape:
RUNNING_INSIDE_DOCKER=1
ROLLOUT_TP_SIZE=2
ROLLOUT_NUM_GPUS_PER_ENGINE=2
RESTART_RAY=1
```

This failed before rollout during SGLang startup:

```text
RuntimeError: Not enough memory. Please try to increase --mem-fraction-static.
```

After `ray stop --force`, a residual model worker PID was still holding about
107 GiB per GPU. It was killed and all GPUs returned to `0 MiB` before the
second attempt.

Successful rerun:

```text
experiment:
swe128-local-docker-timeline-35b-ags-tp2-parserfix-20260609

run root:
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe128-local-docker-timeline-35b-ags-tp2-parserfix-20260609/eval_20260609_130633

ray job:
raysubmit_C8v4C1Ntm4bjxixJ

command shape:
RUNNING_INSIDE_DOCKER=1
ROLLOUT_TP_SIZE=2
ROLLOUT_NUM_GPUS_PER_ENGINE=2
SGLANG_MEM_FRACTION_STATIC=0.90
RESTART_RAY=1
```

SGLang passed `/health_generate`, `/health`, `/server_info`, and `/model_info`.
The rollout completed all 128 samples and wrote metrics, per-problem rows, patch
artifacts, eval outputs, and timeline HTML.

Final metrics:

```text
num_problems  128
num_trials    128
num_solved     72
accuracy   0.5625

F2P 565 / 695 pass_ratio 0.8129496402877698
P2P 11480 / 13723 pass_ratio 0.8365517743933543
missing_grade_trials 0
```

Repo split:

```text
Astropy 22 / 9
Django  106 / 63
```

Important Astropy check:

```text
astropy__astropy-7671
resolved        true
reward          1.0
reward_mean     1.0
status_map_size 4
F2P failures    0
P2P failures    0
claude_exit     0
segments        1
```

This confirms the prior `astropy__astropy-7671` failure was parser-side, not a
bad generated patch. The same Astropy pytest progress suffix pattern now grades
correctly.

Other selected Astropy checks:

```text
astropy__astropy-12907 resolved=true reward=1.0 status_map_size=15
astropy__astropy-7606  resolved=true reward=1.0 status_map_size=242
```

Exit and segment distribution:

```text
claude_exit_code:
0    125
1      2
-2     1

segments:
1     89
2     19
3      6
4      8
5      2
6      1
9      1
17     1
25     1
```

Artifacts:

```text
generated_patches/*.patch 128
rollout_*.pt                1
rollout_timelines files   128 json + 128 jsonl
timeline_report.html      10,775,904 bytes
```

Timeline summary:

```text
timeline_report.html: 128 sessions, 14858 spans, 1 error marker
time window: 2026-06-09T13:09:16.968Z to 2026-06-09T13:40:48.253Z
aborted_sessions: 0
skipped_sglang: 0
ags_execute_404: 0
error marker: sglang_generate_error 1
```

Key duration percentiles:

```text
rollout      p50 490.9s  p90 976.6s  p99 1459.7s  max 1890.4s
claude_run   p50 415.3s  p90 902.8s  p99 1380.1s  max 1817.9s
eval         p50  21.0s  p90  24.3s  p99   49.8s  max   89.4s
sandbox_boot p50  49.9s  p90  51.5s  p99   52.6s  max   54.7s
sglang_generate calls 7760, p50 5.22s, p90 9.67s, p99 13.54s
ags_exec calls       5690, p50 1.16s, p90 2.92s, p99  8.60s
```

Interpretation:

```text
1. The Astropy parser normalization materially changed the measured result:
   Astropy moved from 0/22 in the prior verbose-pytest run to 9/22 here.
2. astropy__astropy-7671 is now a clean solved case with all four target tests
   visible in the official parser status map.
3. The successful TP=2 rerun needed SGLANG_MEM_FRACTION_STATIC=0.90; the default
   memory setting failed before rollout.
4. Runtime is still dominated by the long tail of multi-segment samples. The
   job itself completed without aborted sessions.
```

## Failure Audit After Parser-Fix Rerun

Audit target:

```text
run root:
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe128-local-docker-timeline-35b-ags-tp2-parserfix-20260609/eval_20260609_130633

original measured result:
72 / 128 solved
Astropy 9 / 22
Django 63 / 106
```

Failure split before the second parser normalization:

```text
failed samples: 56

by repo:
Astropy 13
Django  43

by reward failure mode:
F2P-only failure       37
P2P-only failure        4
F2P and P2P failure    11
empty status_map        4
```

The `empty status_map` cases were all Astropy:

```text
astropy__astropy-14309
astropy__astropy-14508
astropy__astropy-14539
astropy__astropy-14995
```

Their eval stdout was not empty and was not a sandbox failure. It was normal
colored pytest output, for example:

```text
astropy/io/fits/tests/test_connect.py::test_is_fits_gh_14305 PASSED [100%]
142 passed, 8 skipped, 5 xfailed in 1.85s
```

Root cause:

```text
The first parser fix stripped pytest progress suffixes, but did not strip ANSI
color escape codes. For all-passing Astropy pytest output, the official parser
could still return an empty or severely incomplete status_map because the status
token was wrapped in color codes.
```

Local follow-up fix:

```text
examples/coding_agent_rl/swebench_eval.py now strips ANSI escape codes before
stripping pytest progress suffixes and before calling the official SWE-bench
parser.
```

Offline reparse impact using the same eval stdout/stderr:

```text
old solved 72
new solved 75

newly solved by ANSI normalization:
astropy__astropy-14309
astropy__astropy-14539
astropy__astropy-14995

expected split after reparse:
Astropy 12 / 22
Django  63 / 106
overall 75 / 128 = 58.59%
```

Additional Astropy cases with materially improved parser coverage but still not
reward-solved:

```text
astropy__astropy-13977 status_map 12 -> 347, still F2P 12/20
astropy__astropy-14096 status_map  2 -> 432, still F2P 0/1
astropy__astropy-14182 status_map  1 ->  10, still F2P 0/1
astropy__astropy-14365 status_map  1 ->   9, still F2P 0/1
astropy__astropy-14369 status_map  1 -> 735, F2P all pass but P2P remains below reward threshold
astropy__astropy-14508 status_map  0 -> 175, F2P passes but P2P still has missing/skipped targets
astropy__astropy-14598 status_map  1 -> 176, still F2P 0/1
```

The remaining failures mostly look like real target-test or regression failures,
not missing validation output. Representative examples:

```text
astropy__astropy-13033
F2P 0/1, P2P 20/20
stdout contains normal pytest FAILURES block and a failing target test.

django__django-10999
F2P 0/2, P2P 10/10
stdout contains unittest FAIL lines and AssertionError deltas for
utils_tests.test_dateparse.DurationParseTests.

django__django-10880
F2P 1/1, P2P 54/55
stdout contains FAILED (failures=1) for aggregation.tests.AggregateTestCase.

django__django-11490
F2P 1/1, P2P 21/23, claude_exit_code=-2
eval still produced a status_map and standard FAILED (errors=2) output.

django__django-11734
F2P 0/1, P2P 275/275, claude_exit_code=1
eval still produced a status_map and standard FAILED (errors=1) output.
```

Conclusion:

```text
1. There was one more systematic parser issue after the pytest progress suffix
   fix: ANSI color escapes in Astropy pytest output.
2. That issue accounts for +3 solved on this run without rerunning rollout.
3. Most Django failures and the remaining Astropy failures have standard
   failure/error output and non-empty status maps, so they look like model patch
   quality or legitimate regression failures rather than validation not running.
4. A future metrics recompute should use ANSI+progress normalized parser logs;
   otherwise Astropy all-pass cases can be undercounted.
```

## SWE484 Full Verified Run, Local Docker Timeline, TP=2 Parser Fix

User request:

```text
Run full 484 once with 128 concurrency, only changing the dataset.
```

Implementation:

```text
Copied the SWE128 local Docker timeline launcher to a local SWE484 launcher:

examples/claudecode-ags/run_swe484_local_docker_timeline_35b_ags.sh

Only the dataset handling and run labels were changed:
- removed the 128-row truncation
- require exactly 484 normalized rows
- DATASET_SIZE=484
- ROLLOUT_BATCH_SIZE default=484
- NUM_ROLLOUT default=1
- CC_EXPERIMENT default=swe484-local-docker-timeline-35b-ags
```

Validation before launch:

```text
bash -n examples/claudecode-ags/run_swe484_local_docker_timeline_35b_ags.sh
dataset rows 484
first astropy__astropy-12907
last  sympy__sympy-24661
```

Docker launch:

```text
container qy-dexterzhou-gpu0_1_2_3_4_5_6_7
RUNNING_INSIDE_DOCKER=1
CC_EXPERIMENT=swe484-local-docker-timeline-35b-ags-tp2-parserfix-20260609
ROLLOUT_TP_SIZE=2
ROLLOUT_NUM_GPUS_PER_ENGINE=2
SGLANG_MEM_FRACTION_STATIC=0.90
RESTART_RAY=1
SWE_BOOT_CONCURRENCY=128
SGLANG_SERVER_CONCURRENCY=128
```

Run identity:

```text
run root
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-local-docker-timeline-35b-ags-tp2-parserfix-20260609/eval_20260609_141336

Ray job
raysubmit_3rp9XjmjAMWbNj2d

status
Ray job succeeded
```

Final metrics:

```text
n=1
num_problems=484
num_trials=484
num_solved=167
accuracy/pass@1=0.3450413223140496
reward_mean=0.3227813852813853

F2P 933 / 1472 = 0.6338315217391305
P2P 24810 / 56403 = 0.4398702196691665
missing grade trials=2
missing grade instances:
  psf__requests-1142
  pydata__xarray-3993
```

Solved by repo:

```text
astropy        12 / 22
django        123 / 231
matplotlib      0 / 34
mwaskom         0 / 2
pallets         0 / 1
psf             0 / 4
pydata          0 / 22
pylint-dev      0 / 10
pytest-dev      0 / 19
scikit-learn   17 / 24
sphinx-doc     15 / 40
sympy           0 / 75
```

Exit codes:

```text
claude_exit_code=0    246 trials, 115 solved
claude_exit_code=-2   232 trials,  52 solved
claude_exit_code=1      6 trials,   0 solved
```

Artifacts:

```text
generated patches 484
eval stdout files 483
eval stderr files 483
rollout timeline jsonl 484
rollout_*.pt 1
timeline_report.html 47,353,401 bytes
```

Timeline summary:

```text
sessions 484
spans 60881
error markers 184
sglang_generate_error 175
sglang_generate_skipped 7
ags_exec_error 1
sandbox_toolchain_install_error 1

rollout wall window:
2026-06-09T14:16:43.801Z -> 2026-06-09T14:50:50.445Z

rollout p50 1912.13s, p90 1991.83s, p99 2017.31s
claude_run p50 1794.51s, p90 1835.86s, p99 1848.23s
eval p50 31.28s, p90 46.00s, p99 101.09s
sandbox_boot p50 97.90s, p90 139.81s, p99 153.08s
sglang_generate count 15280, p50 33.31s, p90 45.84s, p99 57.70s
```

Notes:

```text
1. This run used 128 sandbox/server concurrency. With TP=2 and 8 GPUs, the
   script reports a larger effective SGLang capacity because it has 4 engines.
2. The full 484 was run as one rollout batch to avoid dataset wraparound or
   duplicated samples.
3. The parser fix for pytest progress suffixes plus ANSI escape normalization
   was already in the working tree before this run.
```

## SWE484 Effective-512 Utilization Probe, TP=2, 900s Budget

Timestamp: 2026-06-09 15:32-16:04 UTC

Purpose: quick utilization probe for effective SGLang concurrency 512. This is
not a quality baseline because `SWE_TIME_BUDGET_SEC=900` is half of the 1800s
full run budget.

Command shape:

```text
RUNNING_INSIDE_DOCKER=1
CC_EXPERIMENT=swe484-local-docker-timeline-35b-ags-tp2-eff512-utilprobe-20260609
ROLLOUT_TP_SIZE=2
ROLLOUT_NUM_GPUS_PER_ENGINE=2
SGLANG_MEM_FRACTION_STATIC=0.90
SGLANG_SERVER_CONCURRENCY=128
SWE_TIME_BUDGET_SEC=900
SWE_GENERATE_GUARD_SEC=1500
RESTART_RAY=1
bash examples/claudecode-ags/run_swe484_local_docker_timeline_35b_ags.sh
```

Artifacts:

```text
run root /mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-local-docker-timeline-35b-ags-tp2-eff512-utilprobe-20260609/eval_20260609_153241
gpu csv  examples/claudecode-ags/artifacts/monitoring/monitor_512_probe_20260609/gpu_smi.csv
timeline_report.html sessions=484 spans=44209 error_markers=275
```

Quality metrics from the short probe:

```text
num_trials=484
num_solved=140
accuracy/pass@1=0.2892561983471074
F2P 857 / 1472 = 0.5822010869565217
P2P 23836 / 56403 = 0.42260429409783167
missing grade trials=2
missing grade instances:
  django__django-14539
  psf__requests-1142
```

Rollout and request timing:

```text
perf/rollout_time=1664.20s
perf/tokens_per_gpu_per_sec=865.44
perf/effective_tokens_per_gpu_per_sec=105.26

claude_exit_code=0    119
claude_exit_code=-2   362
claude_exit_code=1      3

rollout p50 1066.91s, p90 1102.83s, p99 1130.66s
claude_run p50 926.07s, p90 937.65s, p99 945.88s
eval p50 35.69s, p90 51.87s, p99 102.74s
sandbox_boot p50 101.15s, p90 138.71s, p99 153.61s

sglang_generate started=9941 completed=9671 open/error=270
sglang_generate duration p50 33.36s, p90 43.03s, p99 47.80s, max 79.75s
request active window 1028.03s
request active avg 292.08 / 512 = 57.05%
request active peak 463 / 512 = 90.43%
```

SGLang scheduler and cache:

```text
SGLang batch log window 2026-06-09 15:35:20 -> 2026-06-09 15:54:16 UTC

#running-req mean 10.54, p50 3, p90 33, p99 48, max 53
full token usage mean 0.052, p50 0.020, p90 0.160, p99 0.220, max 0.250
mamba usage mean 0.032, p50 0.010, p90 0.100, p99 0.140, max 0.150
#queue-req mean 0.60, p50 0, p90 1, p99 11, max 40, positive 10.45%
#pending-token mean 62618.80, p50 0, p90 151101, p99 987881, max 1526599, positive 29.29%

Prefill token cache from SGLang logs:
  cached tokens 9009850
  new tokens 851597
  cached / (cached + new) = 0.913644

Rollout-level prefix cache metric stayed at 0.0:
  rollout/prefix_cache_hit_rate=0.0
  rollout/avg_cached_tokens_per_sample=0.0
```

GPU utilization from `nvidia-smi` inside Docker:

```text
Sampler window 2026-06-09 15:32:26.687 -> 2026-06-09 16:04:09.247 UTC
Sampler rows 3048, GPUs 0-7

During SGLang batch window:
  GPU util mean 53.45%, p50 78%, p90 100%, p99 100%
  memory util mean 19.27%, p50 20%, p90 51%, p99 61%, max 64%
  memory used mean 133633 MiB, p50 132581 MiB, max 137096 MiB
  all-8-GPU power mean 2641 W, p50 2557 W, p90 4486 W, max 5283 W
  average-across-8-GPU util >90% for 21.59% of samples
  average-across-8-GPU util <10% for 20.70% of samples

Per-GPU mean util during SGLang batch window:
  gpu0 55.98%, gpu1 54.52%, gpu2 54.66%, gpu3 52.57%
  gpu4 57.39%, gpu5 55.45%, gpu6 49.02%, gpu7 48.02%
```

Interpretation:

```text
1. Effective 512 capacity is reachable but not saturated. Request active
   concurrency averaged 57% of 512 and peaked at 90%.
2. GPU compute is bursty rather than continuously full: p90 reaches 100%, but
   mean during active SGLang batching is only 53.45%.
3. KV/token cache is not the limiting factor. SGLang full token usage maxed at
   0.25 even though CUDA memory is mostly preallocated by mem_fraction_static.
4. Prefix/prefill reuse is high in SGLang logs: cached token ratio is 91.36%.
5. Scheduler waiting exists but is not dominant: #queue-req is zero at p50 and
   only positive in 10.45% of batch log lines. Pending tokens are nonzero in
   29.29% of Prefill lines, mostly from bursty long-context arrivals.
6. The 270 sglang_generate transport_or_cancel events all belong to
   claude_exit_code=-2 sessions and occur around 944s after claude_run_start,
   matching the 900s time budget plus cleanup/cancel latency.
```

## SWE-style Pytest Parser Merge

Timestamp: 2026-06-09 UTC

Reason:

```text
The full SWE484 audit showed pydata/xarray, pytest-dev/pytest, and parts of
matplotlib were undercounted by the old official pytest parsers. The rollout
eval output is SWE-style verbose pytest output such as:

  path/to/test.py::test_name PASSED [100%]

Older official parsers primarily expect:

  PASSED path/to/test.py::test_name

So required F2P/P2P tests could be present in stdout but absent from status_map,
which made them count as reward failures.
```

Code change:

```text
examples/coding_agent_rl/swebench_eval.py

- keep repo-specific SWE-bench parsers first for special formats like SymPy,
  Django, matplotlib failure summaries, and pytest option normalization
- normalize parser logs by stripping ANSI escapes and pytest progress suffixes
- add local SWE-style pytest parser for both forms:
    PASSED path/to/test.py::test_name
    path/to/test.py::test_name PASSED
- merge local SWE-style statuses without overriding repo-specific parser results
- expose merged parser name as e.g. parse_log_matplotlib+swe_pytest
```

Regression coverage:

```text
tests/codeagent/test_claudecode_ags_gold_verify.py

- Astropy colored progress suffix lines
- pydata/xarray nodeid-first verbose pytest lines
- matplotlib nodeid-first verbose pytest lines through parse_log_matplotlib+swe_pytest
- existing SymPy parser path still reports parse_log_sympy
```

Docker verification:

```text
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc \
  "cd /mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime && \
   python3 -m pytest \
     tests/codeagent/test_coding_agent_metadata_unit.py \
     tests/codeagent/test_claudecode_ags_gold_verify.py \
     tests/codeagent/test_swebench_rollout_metrics.py -q"

45 passed, 2 warnings in 11.48s
```

## SWE484 Full Rerun After SWE-style Parser Merge

Timestamp: 2026-06-09 17:00-17:43 UTC

Purpose:

```text
Rerun the full 484-sample SWE-bench Verified rollout after switching evaluation
parsing to the merged SWE-style pytest parser path. This checks whether the
previous systematic zero-score repos were parser/eval-command artifacts.
```

Run configuration:

```text
Container: qy-dexterzhou-gpu0_1_2_3_4_5_6_7
Experiment: swe484-local-docker-timeline-35b-ags-tp2-sweparser-20260609
Ray job: raysubmit_UCWncMuAzvKxRj3z
Run root: /mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-local-docker-timeline-35b-ags-tp2-sweparser-20260609/eval_20260609_170046

ROLLOUT_NUM_GPUS=8
ROLLOUT_TP_SIZE=2
ROLLOUT_NUM_GPUS_PER_ENGINE=2
SGLang engines: 4 ports, 15000/15002/15004/15006
SGLANG_SERVER_CONCURRENCY=128
SWE_BOOT_CONCURRENCY=128
Effective agent concurrency: 512 capacity, 484 samples in this run
SWE_TIME_BUDGET_SEC=1800
SWE_GENERATE_GUARD_SEC=2700
ROLLOUT_BATCH_SIZE=484
NUM_ROLLOUT=1
```

Command:

```bash
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc \
  'set -o pipefail; cd /mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime; \
   LOG=examples/claudecode-ags/swe484_sweparser_rerun_20260609.log; \
   RUNNING_INSIDE_DOCKER=1 \
   CC_EXPERIMENT=swe484-local-docker-timeline-35b-ags-tp2-sweparser-20260609 \
   ROLLOUT_TP_SIZE=2 \
   ROLLOUT_NUM_GPUS_PER_ENGINE=2 \
   ROLLOUT_NUM_GPUS=8 \
   SGLANG_MEM_FRACTION_STATIC=0.90 \
   SGLANG_SERVER_CONCURRENCY=128 \
   SWE_BOOT_CONCURRENCY=128 \
   SWE_TIME_BUDGET_SEC=1800 \
   SWE_GENERATE_GUARD_SEC=2700 \
   ROLLOUT_BATCH_SIZE=484 \
   NUM_ROLLOUT=1 \
   RESTART_RAY=1 \
   bash examples/claudecode-ags/run_swe484_local_docker_timeline_35b_ags.sh 2>&1 | tee "$LOG"'
```

Final status:

```text
Ray job: SUCCEEDED
GPU after completion: 0 MiB, 0% on all 8 GPUs

Accuracy: 234 / 484 = 0.4834710744
reward_mean: 0.4605583810
missing_grade_trials_total: 1

rollout_timelines/*.jsonl: 484
generated_patches/*.patch: 484
eval_outputs/*: 966
timeline_report.html: 484 sessions, 57504 spans, 167 error markers
timeline wall time from event timestamps: 2118.3s
session duration: min 235.3s, p50 1946.9s, p90 2005.3s, max 2111.0s
events per session: min 106, p50 352, p90 378, max 486
```

Repo split:

```text
astropy          13 / 22
django          118 / 231
matplotlib       12 / 34
mwaskom           0 / 2
pallets           1 / 1
psf               1 / 4
pydata           15 / 22
pylint-dev        3 / 10
pytest-dev        8 / 19
scikit-learn     22 / 24
sphinx-doc        2 / 40
sympy            39 / 75
```

Parser coverage:

```text
parse_log_django: 231
parse_log_sympy: 75
parse_log_pytest_v2: 72
parse_log_matplotlib+swe_pytest: 34
parse_log_pytest+swe_pytest: 33
parse_log_pytest_v2+swe_pytest: 14
parse_log_pytest: 9
parse_log_pytest_options: 7
parse_log_pytest_options+swe_pytest: 6
parse_log_seaborn+swe_pytest: 2
MISSING: 1
```

Interpretation:

```text
The previous full run's all-zero repo failures were systematic evaluation
artifacts, not all agent failures. The rerun no longer has all-zero scores for
sympy, matplotlib, pydata, pytest-dev, or pylint-dev. The score moved from the
previous 167/484 result to 234/484 after the eval_cmd and SWE-style parser fixes.

astropy__astropy-7671 is resolved in this run:
  F2P 1/1, P2P 3/3, claude_exit_code=0, parser=parse_log_pytest_v2
  patch=/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-local-docker-timeline-35b-ags-tp2-sweparser-20260609/eval_20260609_170046/generated_patches/astropy__astropy-7671__runknown__799ab3d2-fa33-4c46-950a-c0b8982e8002.patch

The only missing-grade sample in this run is psf__requests-1142.
```

## 2026-06-09 cb-gym handoff mvp6 Claude Code smoke run

Purpose:

```text
Run the 6-sample cb-gym handoff dataset through the same local Docker Claude
Code rollout path, using the cb error2task parser instead of SWE-bench parser
metrics.
```

Code changes used by this run:

```text
Added examples/claudecode-ags/cb-gym-test/cb_gym_rollout_metrics.py
Added examples/claudecode-ags/cb-gym-test/run_cb_gym6_local_docker_timeline_35b_ags.sh
Made EXPECTED_ROWS configurable in run_swe484_local_docker_timeline_35b_ags.sh
Added tests/codeagent/test_cb_gym_rollout_metrics.py
```

Command:

```bash
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc 'cd /mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime && RUNNING_INSIDE_DOCKER=1 bash examples/claudecode-ags/cb-gym-test/run_cb_gym6_local_docker_timeline_35b_ags.sh 2>&1 | tee examples/claudecode-ags/cb-gym-test/cb_gym6_claude_run_20260609.log'
```

Configuration:

```text
HANDOFF_DIR=/mnt/fsx-c/youtu-agent/zhijianzhou/datasets/cb-gym/handoff_mvp6_20260605_1820
PROMPT_DATA=$HANDOFF_DIR/data.slime_generate.jsonl
EXPECTED_ROWS=6
ROLLOUT_BATCH_SIZE=6
N_SAMPLES_PER_PROMPT=1
NUM_ROLLOUT=1
SWE_TIME_BUDGET_SEC=1800
SWE_EVAL_TIMEOUT_SEC=900
SWE_GENERATE_GUARD_SEC=2700
SWE_BOOT_CONCURRENCY=6
SGLANG_SERVER_CONCURRENCY=128
ROLLOUT_NUM_GPUS=8
ROLLOUT_TP_SIZE=2
SGLANG_MEM_FRACTION_STATIC=0.90
```

Artifacts:

```text
RUN_ROOT=/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/cb-gym6-local-docker-timeline-35b-ags/eval_20260609_182206
LOG=examples/claudecode-ags/cb-gym-test/cb_gym6_claude_run_20260609.log
CB_SUMMARY=$RUN_ROOT/cb_gym_metrics.json
CB_PER_PROBLEM=$RUN_ROOT/cb_gym_per_problem.jsonl
TIMELINE_HTML=$RUN_ROOT/timeline_report.html
```

Final status:

```text
Ray job: SUCCEEDED
GPU after completion: 0 MiB, 0% on all 8 GPUs

cb parser: parse_error2task_reward_marker for all 6 trials
missing_grade_trials: 0

Accuracy: 3 / 6 = 0.5
pass@1: 0.5
reward_mean: 0.6742507576

f2p: 18 / 33 = 0.5454545455
p2p: 71 / 71 = 1.0

rollout_timelines/*.jsonl: 6
generated_patches/*.patch: 6
eval_outputs/*: 12
timeline_report.html: 6 sessions, 778 spans, 0 error markers
```

Per-sample result:

```text
boltons_40a7b47c     solved  reward=1.0000000000  tests=12/12  f2p=5/5  p2p=7/7
filelock_721b37bc    solved  reward=1.0000000000  tests=42/42  f2p=8/8  p2p=34/34
tenacity_21189c74    solved  reward=1.0000000000  tests=10/10  f2p=5/5  p2p=5/5
construct_b67780c2   failed  reward=0.6667000000  tests=10/15  f2p=0/5  p2p=10/10
dynaconf_026a726e    failed  reward=0.3333500000  tests=10/15  f2p=0/5  p2p=10/10
urllib3_54b6f7eb     failed  reward=0.0454545455  tests=5/10   f2p=0/5  p2p=5/5
```

Interpretation:

```text
The cb parser path works: all 6 trials produced error2task reward JSON and no
grades were missing. P2P stayed clean for every generated patch. The remaining
failures are real F2P misses, not parser/verifier missing-output failures.

The rollout tail was dominated by urllib3_54b6f7eb. The first five samples had
patch/eval artifacts much earlier; urllib3 continued model/tool turns until the
end and finished with a very low reward. During the tail only one SGLang engine
was active, so this 6-sample smoke run is not a good throughput benchmark for
the 4-engine setup, but it does verify the cb-gym execution and parser wiring.
```

## 2026-06-10 Sphinx Metadata Install Failure Fix

Problem:

```text
In the 484-sample SWE run, 33 sphinx-doc/sphinx tasks failed before meaningful
test execution during project metadata/install:

error in Sphinx setup command: 'install_requires' must be a string or list of
strings containing valid project/version requirement specifiers
sphinxcontrib-applehelp<=1.0.7<=1.0.7
```

Root cause:

```text
These are legacy Sphinx 3.x/4.x tasks whose old setup metadata is accepted by
the intended old Python packaging toolchain but rejected by the current
setuptools/packaging parser. The generated patches did not touch Sphinx setup
metadata, so this is a verifier environment compatibility issue rather than a
model patch issue.
```

Code fix:

```text
examples/coding_agent_rl/sandbox.py
- add _swebench_metadata_compat_commands()
- for swebench repo=sphinx-doc/sphinx and version < 5, run before any
  swepro/pre_commands/install step:
  python -m pip install 'pip<24' 'setuptools<58' 'packaging<22'
- include conda testbed activation and pip mirror config in that compat step
- record timeline events: *_swebench_compat_start/end

examples/coding_agent_rl/generate.py
- pass md["swebench"] into run_claude_code(), so rollout workspaces get the
  same scoped Sphinx compatibility baseline.

examples/claudecode-ags/verify_gold_patches_pooled.py
- pass the gold-eval job metadata into initialize_swe_workspace(), so gold
  verifier runs use the same fix.
```

Validation:

```bash
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc "cd /mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime && /usr/local/bin/pytest tests/codeagent/test_coding_agent_sandbox_unit.py::test_swebench_metadata_compat_commands_scope_legacy_sphinx_only tests/codeagent/test_coding_agent_sandbox_unit.py::test_initialize_swe_workspace_pins_legacy_sphinx_toolchain_before_pre_commands -q"
```

Result:

```text
2 passed in Docker.

The full local test file currently still has two unrelated existing failures in
fake SWE-bench parser tests:
- test_evaluate_uses_swebench_parser_for_target_tests_when_metadata_present
- test_evaluate_with_details_exposes_swebench_grade

Those failures are from the fake stdout not grading as solved under the current
parser/test environment and are not caused by the Sphinx metadata compat change.
```

## 2026-06-10 SWE484 1800s Active-c128 Isolation Run

Purpose:

```text
Keep the current new harness, SWE prompt/env/parser, 4 SGLang engines, and
single full 484-sample batch unchanged, but raise Claude wall-time from 900s to
1800s while keeping active agent concurrency capped at 128. This isolates how
much of the remaining gap is time pressure versus model/service concurrency.
```

Run:

```text
Ray job: raysubmit_ELnBZ9zVV1isRzJJ
Run root:
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-local-docker-timeline-35b-ags-tp2-sweprompt-1800s-agentc128-20260610/eval_20260610_075632

SWE_TIME_BUDGET_SEC=1800
SWE_GENERATE_GUARD_SEC=2700
SWE_EVAL_TIMEOUT_SEC=600
SGLANG_SERVER_CONCURRENCY=32
4 engines, TP=2, effective active agent concurrency=128
```

Result:

```text
Ray status: SUCCEEDED
Score: 294 / 484 = 60.74%
Exit codes: {0: 443, -2: 33, 1: 8}
Missing grade: 4
  django__django-15128
  psf__requests-1142
  pydata__xarray-3993
  sympy__sympy-19040

GPU after completion: 8 / 8 at 0 MiB, 0% util
```

Timeline artifacts:

```text
Interactive full report:
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/swe484-local-docker-timeline-35b-ags-tp2-sweprompt-1800s-agentc128-20260610/eval_20260610_075632/timeline_report.html

Static host-rendered summary:
examples/claudecode-ags/artifacts/reports/swe484_1800s_agentc128_timeline_summary.svg
```

Repo split:

```text
astropy          14 /  22 =  63.6%
django          133 / 231 =  57.6%
matplotlib       19 /  34 =  55.9%
mwaskom           0 /   2 =   0.0%
pallets           1 /   1 = 100.0%
psf               2 /   4 =  50.0%
pydata           15 /  22 =  68.2%
pylint-dev        5 /  10 =  50.0%
pytest-dev       14 /  19 =  73.7%
scikit-learn     21 /  24 =  87.5%
sphinx-doc       23 /  40 =  57.5%
sympy            47 /  75 =  62.7%
```

Timing:

```text
claude wall all      n=484 p50=468.3s p90=1410.8s p95=1815.4s max=1833.8s
claude wall solved   n=294 p50=356.8s p90=961.1s  p95=1219.6s max=1822.8s
claude wall unsolved n=190 p50=720.4s p90=1817.3s p95=1818.6s max=1833.8s

exit -2 n=33 p50=1817.6s p90=1824.1s p95=1825.1s max=1833.8s
exit  0 n=443 p50=442.5s  p90=1061.8s p95=1271.4s max=1828.2s
exit  1 n=8   p50=780.6s  p90=1438.4s p95=1438.4s max=1621.7s

samples with claude_wall >= 850s: 120
samples with claude_wall >= 1750s: 34
rollout_abort: wall_clock_timeout=2
```

SGLang:

```text
sglang_generate_end count: 23229
HTTP total duration p50/p95/max: 9.304s / 14.122s / 42.633s
queue_time p50/p95/max: 0.0s / 0.0s / 0.0s
cached_tokens p50/p95/max: 50688 / 79616 / 101696
prompt_tokens p50/p95/max: 52425 / 80776 / 103418
completion_tokens p50/p95/max: 111 / 618 / 4096
```

AGS/control-plane tail:

```text
ags max exec duration per session p50/p95/max: 8.6s / 66.6s / 720.9s

The final sample was sympy__sympy-19040. Claude itself had already ended with
claude_exit_code=-2 and a 1286-byte patch. The run then entered eval:

09:05:02 UTC  ags_exec_start bash /workspace/__cagent_eval__.sh timeout=600
09:17:03 UTC  ags_exec_error TimeoutError
09:17:06 UTC  rollout_abort reason=wall_clock_timeout
09:17:31 UTC  Ray job SUCCEEDED

So the configured eval timeout did eventually fire, but the observed wall time
was about 721s, roughly 121s beyond the nominal 600s. This tail was AGS/eval
control-plane time, not SGLang generation.
```

Comparison:

```text
900s active-c128 run:
  283 / 484 = 58.47%
  exit -2: 112
  claude wall p50/p90/p95: 494s / 920s / 925s

1800s active-c128 run:
  294 / 484 = 60.74%
  exit -2: 33
  claude wall p50/p90/p95: 468s / 1411s / 1815s

old r6 c128 reference:
  307 / 484 = 63.43%
```

Interpretation:

```text
Raising Claude wall time from 900s to 1800s recovered 11 additional solved
samples and reduced timeout exits substantially, so time pressure is real.
However, it did not close the gap to the old r6 c128 run. SGLang still showed
queue_time=0, and HTTP latency stayed close to the 900s c128 run, so this
particular run does not support SGLang queueing as the main limiter.

The remaining gap is likely elsewhere: prompt/env behavior, Claude Code turn
behavior, eval/control-plane tails, or other harness differences. The long
tail also shows AGS exec/eval timeout accounting is not tight: a nominal 600s
eval command took about 721s before the TimeoutError was observed.
```

## 2026-06-10 cb-gym v2 round5 96 samples, one rollout batch

User clarification:

```text
96 个样本同一个 rollout batch，96 个样本同时 rollout。
```

Script:

```text
examples/claudecode-ags/cb-gym-test/run_cb_gym_v2_round5_96_local_docker_timeline_35b_ags.sh
```

Important config:

```text
PROMPT_DATA=/mnt/fsx-c/youtu-agent/zhijianzhou/datasets/cb-gym/v2/data.slime_generate_round5_96task.jsonl
EXPECTED_ROWS=96
ROLLOUT_BATCH_SIZE=96
NUM_ROLLOUT=1
N_SAMPLES_PER_PROMPT=1
SWE_TIME_BUDGET_SEC=1800
SWE_EVAL_TIMEOUT_SEC=900
SWE_BOOT_CONCURRENCY=96
SGLANG_SERVER_CONCURRENCY=128
ROLLOUT_NUM_GPUS=8
ROLLOUT_TP_SIZE=2
```

The script comment explicitly records the intended slime semantics:
`--rollout-batch-size 96 --num-rollout 1` means all 96 dataset rows enter the
same rollout generation step and run concurrently, subject to sandbox/model
limits. It is not rollout batch size 1.

Run:

```text
Ray job: raysubmit_WRMVPZYcD65WD9Wv
Status: SUCCEEDED
RUN_ROOT=/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/cb-gym-v2-round5-96-local-docker-timeline-35b-ags-bsz96/eval_20260610_095621
TIMELINE_HTML=/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/cb-gym-v2-round5-96-local-docker-timeline-35b-ags-bsz96/eval_20260610_095621/timeline_report.html
CB_SUMMARY=/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/cb-gym-v2-round5-96-local-docker-timeline-35b-ags-bsz96/eval_20260610_095621/cb_gym_metrics.json
CB_PER_PROBLEM=/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/cc-ags/cb-gym-v2-round5-96-local-docker-timeline-35b-ags-bsz96/eval_20260610_095621/cb_gym_per_problem.jsonl
```

Score:

```text
num_problems: 96
num_trials: 96
num_solved: 44
accuracy/pass@1: 44 / 96 = 45.83%
reward_mean: 0.6403
parser_counts: parse_error2task_reward_marker=96
missing_grade_trials: 0
```

cb-gym test-level metrics:

```text
F2P passed/failed/errors/skipped/missing/total: 332 / 160 / 0 / 0 / 63 / 555
F2P pass_ratio: 59.82%
P2P passed/failed/errors/skipped/missing/total: 1348 / 16 / 0 / 0 / 632 / 1996
P2P pass_ratio: 67.54%
```

Per-prefix solved counts:

```text
apscheduler            1 / 5
boltons                4 / 5
construct              1 / 5
dateparser             2 / 5
doit                   2 / 4
dynaconf               4 / 5
filelock               2 / 5
hypercorn              2 / 5
jsonschema             0 / 5
paramiko               1 / 5
plumbum                3 / 5
pygments               0 / 5
pyparsing              4 / 5
python-diskcache       5 / 5
python-dotenv          2 / 3
python-prompt-toolkit  4 / 5
scapy                  1 / 4
tenacity               4 / 5
tqdm                   0 / 5
urllib3                2 / 5
```

Timeline completeness:

```text
rollout timeline files: 96
rollout_start/end: 96 / 96
sandbox_boot_start/end: 96 / 96
claude_run_start/end: 96 / 96
eval_start/end: 96 / 96
final event finish_session_cleanup_end: 96
timeline_report.html: 96 sessions, 9570 spans, 0 error markers
```

Wall-time distribution:

```text
claude wall   n=96 p50=296.5s p90=753.7s p95=1070.0s max=1814.4s
rollout wall  n=96 p50=429.9s p90=910.1s p95=1210.7s max=1949.5s
sandbox boot  n=96 p50=113.0s p90=138.1s p95=142.7s max=148.2s
eval wall     n=96 p50=17.2s  p90=19.7s  p95=20.3s   max=23.2s
```

Rollout perf:

```text
perf/rollout_time: 1954.55s
rollout/response_len mean/median/max/min: 4187.9 / 2655.5 / 18445 / 38
rollout/truncated_ratio: 0.0
rollout/prefix_cache_hit_rate: 0.0
rollout/avg_cached_tokens_per_sample: 0.0
perf/tokens_per_gpu_per_sec: 151.03
perf/effective_tokens_per_gpu_per_sec: 38.57
```

SGLang log scan:

```text
#queue-req log samples: 740
#queue-req nonzero: 4
#queue-req max: 3
#queue-req p95: 0
full token usage p50/p95/max: 0.02 / 0.04 / 0.09
```

Interpretation:

```text
This run matches the intended 96-sample single rollout batch. There is no
systemic cb parser/eval failure: cb metrics have missing_grade_trials=0, all
96 sessions reached eval_end, and the timeline report has 0 error markers.

Under 96 concurrent agents, SGLang does not show sustained queue pressure. The
long tail is dominated by Claude agent wall time: p95 is about 1070s and the
max is about 1814s, while eval itself is short. Total rollout wall is larger
because it includes sandbox boot and cleanup around the Claude wall budget.
```
