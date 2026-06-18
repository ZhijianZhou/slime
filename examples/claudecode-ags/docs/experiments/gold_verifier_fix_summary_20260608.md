# Gold verifier fix summary - 2026-06-08

## Context

We used gold patches to align the ClaudeCode + AGS sandbox verifier with SWE-bench Verified semantics. The target dataset is:

- `examples/claudecode-ags/cc_swe493.eval_le300_max.official.report3x_resolved3_484.slime.jsonl`

The previous full run resolved 482/484. The two unresolved cases were:

- `astropy__astropy-8872`
- `astropy__astropy-8707`

Both patches applied cleanly, but legacy Astropy 3.x pytest collection failed under the current pytest environment.

## Fixes

- Rebuild SWE-bench eval commands from official metadata instead of trusting stale rollout commands.
- Use SWE-bench repo/version specs for install, environment, and test command selection.
- Scope test commands by repo and patch-derived test files, with Django runner handling for unittest display names.
- Grade with SWE-bench official parser/report, then map the parsed F2P/P2P report to reward-compatible thresholds.
- Preserve stdout/stderr tails in failure records for debugging.
- Stream `results.jsonl`, `results_run_N.jsonl`, and `failures.jsonl` as each job finishes.
- Add `--boot-concurrency`, `--cleanup-timeout`, and `--progress-interval`.
- Add a legacy Astropy 3.x pytest compatibility plugin to ignore environment warning failures during pytest configure/collection/setup.

## Verification

Unit tests were run inside the target Docker container:

```bash
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc 'cd /mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime && python3 -m pytest tests/codeagent/test_claudecode_ags_gold_verify.py'
```

Result:

- 23 passed in 1.66s

Full gold verification command:

```bash
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc 'cd /mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime && export SWE_CONFIGURE_PACKAGE_MIRROR=1 && python3 -u examples/claudecode-ags/verify_gold_patches_pooled.py --data examples/claudecode-ags/cc_swe493.eval_le300_max.official.report3x_resolved3_484.slime.jsonl --num-repeats 1 --concurrency 512 --boot-concurrency 128 --eval-timeout 600 --cleanup-timeout 120 --progress-interval 5 --output-dir examples/claudecode-ags/gold_484_report3x_resolved3_slime_astropycompat_20260608_084526'
```

Final summary:

- total: 484
- resolved: 484
- unresolved: 0
- applied_cleanly: 484
- apply_failed: 0
- timed_out: 0
- errors: 0
- sandbox cleanup timeout/errors: 0

Output directory:

- `examples/claudecode-ags/gold_484_report3x_resolved3_slime_astropycompat_20260608_084526`

