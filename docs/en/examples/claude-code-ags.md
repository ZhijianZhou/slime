# Claude Code AGS Coding-Agent RL

This example shows how to run Claude Code based software-engineering RL with
slime when each rollout trial executes inside an AGS sandbox. It builds on the
generic coding-agent loop in `examples/coding_agent_rl` and adds the AGS
launchers, environment defaults, network callback contract, and SWE-bench
verification tools.

## When to Use It

Use this path when you need agentic SWE rollouts instead of single-turn text
generation. Each trial boots a fresh sandbox, runs Claude Code against the
model served by slime/SGLang, captures the produced patch, evaluates that patch
in a clean sandbox, and exports token-level trajectory segments for RL
training.

## Main Entry Points

- `examples/coding_agent_rl/README.md`: shared coding-agent architecture,
  dataset format, Anthropic adapter contract, and sandbox interface.
- `examples/claudecode-ags/README.md`: AGS deployment notes, launch flow,
  public adapter URL setup, concurrency/timeout tuning, and smoke tests.
- `examples/claudecode-ags/DATA_REQUIREMENTS.md`: SWE dataset metadata
  requirements.
- `examples/claudecode-ags/CLAUDE_CODE_ENV_VARS.md`: Claude Code runtime
  environment defaults.

## Typical Flow

1. Prepare the standard slime training environment and model checkpoints.
2. Prepare SWE-style prompt data with `prompt`, `label`, and `metadata` fields.
3. Configure AGS credentials, sandbox metadata, Claude Code tarballs or COS
   packages, and the callback URL used by sandboxes.
4. Verify that AGS sandboxes can reach the Anthropic-compatible adapter.
5. Run a one-sample rollout or gold-patch eval smoke.
6. Launch the training or evaluation script in `examples/claudecode-ags`.

The main multi-node training launcher is:

```bash
bash examples/claudecode-ags/run_qwen36_35b_a3b_swe_4nodes_ags.sh
```

For evaluation-only SWE-bench runs, start from:

```bash
bash examples/claudecode-ags/run_swe484_eval_only_35b_ags.sh
```

## Verification

Before running a full job, verify the data and sandbox path:

- use `verify_gold_patches_pooled.py` to confirm that gold patches pass through
  the same fresh eval sandbox path used for rollout rewards;
- use the reachability checks documented in `examples/claudecode-ags/README.md`
  to confirm that AGS can call the slime-hosted adapter;
- inspect pass@k and per-problem metrics with
  `examples/claudecode-ags/swebench_rollout_metrics.py`.
