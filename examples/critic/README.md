# Critic Warmup From Rollout Dumps

This example collects fixed-actor rollout data first, then replays those dumps
for PPO critic warmup.

## Single-node NCCL env

`single_node_nccl.env` disables inherited EFA/ofi-nccl settings for local Docker
debug runs and forces NCCL onto the Socket path:

```bash
source examples/critic/single_node_nccl.env
```

The two scripts in this example source it by default. Override with
`SINGLE_NODE_NCCL_ENV=/path/to/env`, or set `LOAD_SINGLE_NODE_NCCL_ENV=0` to
skip it.

## Phase 1: Dump rollouts

`scripts/run-qwen3-4B-rollout-dump.sh` starts SGLang, keeps the rollout worker
full with `slime.rollout.fully_async_rollout.generate_rollout_fully_async`, and
saves each completed batch through the existing debug rollout format. This
script also enables slime's default-off `--rollout-top-logprobs-num 10`, so
each response position carries top-10 `(token_id, logprob)` data for later RB
experiments.

```bash
examples/critic/scripts/run-qwen3-4B-rollout-dump.sh
```

Default output:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rollout_dumps/rollout_0.pt
/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rollout_dumps/rollout_1.pt
...
```

Each file is the same format written by `--save-debug-rollout-data`:

```python
{"rollout_id": int, "samples": list[dict]}
```

Useful overrides:

```bash
NUM_ROLLOUT=30 \
ROLLOUT_BATCH_SIZE=128 \
N_SAMPLES_PER_PROMPT=8 \
ROLLOUT_MAX_RESPONSE_LEN=7168 \
ROLLOUT_TOP_LOGPROBS_NUM=10 \
SGLANG_SERVER_CONCURRENCY=512 \
RUN_ROOT=/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b \
examples/critic/scripts/run-qwen3-4B-rollout-dump.sh
```

## Phase 2: Critic warmup

`scripts/run-qwen3-4B-critic-warmup.sh` loads those dumps with
`--load-debug-rollout-data`, enables PPO, and sets
`--num-critic-only-steps >= --num-rollout` so only the critic trains.

```bash
examples/critic/scripts/run-qwen3-4B-critic-warmup.sh
```

The critic and actor role learning rates are written to a temporary Megatron
role config. The actor role is still initialized because the current PPO path
creates actor and critic groups together, but actor training and actor saving
are skipped while `rollout_id < num_critic_only_steps`.
