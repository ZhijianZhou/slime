# RB Candidate Scoring Optimization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify Plan B': an inference-service RB candidate-value scorer whose optimized served path is numerically equivalent to a served naive `/v1/score` baseline, and whose speedup comes from grouped top-m scoring plus prefix-cache/RadixAttention reuse.

**Architecture:** Treat RB candidate scoring as a no-grad inference workload, served by a critic value/reward model with LAST pooling; offline scoring uses a fixed critic checkpoint and rollout dumps, while live training later only adds critic-to-scorer weight synchronization. Plan A tree-mask remains as a disabled/fallback path because it is not oracle-equivalent in the current TE backend. The Megatron k-variance probe remains useful for algorithmic diagnostics, but it is no longer the Plan B' engineering gate because Megatron-TE-vs-SGLang/HF differences appear to be lower-level backend/kernel numerics.

**Tech Stack:** slime, SGLang scoring service, Qwen3 reward/value model, Megatron-to-HF/SGLang checkpoint conversion, PyTorch, Ray/Megatron probe oracle, pytest.

---

## Scope

This plan intentionally does **not** implement RB advantage injection or long training. The current mainline decision this phase must answer is:

1. Can an optimized served critic scorer reproduce a naive served `/v1/score` RB-value baseline within tolerance on the same fixed `(trajectory, response_position, candidate_token)` set?
2. Can the scorer batch candidates so grouped top-m scoring and prefix sharing make candidate scoring materially faster than naive per-candidate served scoring?

The served naive baseline is the engineering oracle for Plan B'. Megatron-vs-SGLang parity failures are recorded below as cross-backend diagnostics, but they are not a blocker for continuing the SGLang-native cache/grouping path unless a future human decision reopens Megatron-equivalent training integration as the gate.

## Current Mainline: Plan B' Inference Scoring Service

Status 2026-06-15: Plan B' is now the active route. RB candidate scoring is a detached no-grad forward pass, so the engineering target is a prefix-sharing inference scorer rather than an in-training arbitrary-mask forward. Offline scoring is the primary path; live PPO integration is a later extension that only adds a critic weight-sync line.

### Plan A Status: Disabled / Fallback Only

Plan A tree-mask is **not** the current route. It remains in this document as historical evidence and fallback code, but no further tree-mask optimization should be started unless a human explicitly reopens it. Evidence:

- `tree_mask_truncated_smoke`: `speedup=2.1540`, `max_abs_error=0.015625`, `passes_bf16_gate=false`.
- `tree_mask_no_env`: default TE backend cannot run the arbitrary-mask input (`No dot product attention backend is available`).
- `tree_mask_unfused`: runs fast (`speedup=3.1341`) but fails parity (`max_abs_error=0.015625`).
- `causal_unfused_probe`: even exact causal `[prefix,k,next]` scoring with only `NVTE_UNFUSED_ATTN=1` fails (`max_abs_error=0.017578125`), so the unfused TE backend itself is not oracle-equivalent.
- `causal_probe` remains a correctness fallback (`max_abs_error=0.0001221` on 128 candidates), but it does not deliver the full prefix-sharing acceleration target.

### Locked Plan B' Semantics

- Served scorer input: submit `[prefix_t, k]`; LAST pooling returns the k-position value. The in-framework oracle may use `[prefix,k,next]` and read k-position because of Megatron value-read conventions, but both paths must represent the same `V_theta(s_t oplus k)`.
- Alignment: sampled branch checks against `values[t + 1]`; base value uses `values[t]`.
- D1 tail: `V_RB(s_t)=sum_k pi(k) V_theta(s_t oplus k) + (1 - P(C)) V_theta(s_t)`.
- D2 live injection later: replace only the centering baseline in selected high-entropy positions; bootstrap remains original `V_theta`; non-selected positions are unchanged.
- `pi(k)` comes directly from stored `rollout_topm_logprobs`.
- Entropy subsampling uses fixed per-trajectory N to avoid rank-count divergence in live training.
- Phase 2 parity is now the SGLang-native hard gate: deterministic served naive `/v1/score` and deterministic grouped/cache `/v1/score` must match for candidate values and assembled `V_RB`. Megatron probe parity is a historical cross-backend diagnostic, not the current Plan B' blocker.

### Plan B' To-Do

- [x] **B' Phase 1: Verify top-m rollout data is present.**
  - Inspect rollout dumps used by the benchmark and confirm `rollout_topm_ids [R,m]`, `rollout_topm_logprobs [R,m]`, `rollout_log_probs [R]`, `tokens`, and `response_lengths` exist.
  - Sanity check sampled token consistency: when `y_t` appears in top-m, its top-m logprob should match `rollout_log_probs[t]` within tolerance.
  - Write the exact dump path, shape summary, and sampled-token consistency result in this plan.

  Result 2026-06-15: PASS on the benchmark default dump `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rollout_dumps/rollout_0.pt`. The dump is a dict with keys `rollout_id` and `samples`; it contains `1024` samples. Required fields are present for every sample: `tokens`, `response_length`, `rollout_log_probs`, `rollout_topm_ids`, and `rollout_topm_logprobs`; there were no length mismatches among these fields.

  Shape summary: response lengths are `min=1648`, `max=7168`, `mean=6187.4365`; token lengths are `min=1717`, `max=7454`. All inspected top-m rows have width `10` (`6335935` response positions total), matching the rollout configuration `ROLLOUT_TOP_LOGPROBS_NUM=10`.

  Sampled-token consistency: checked `6335935` response positions. The sampled token appeared in the stored top-10 at `6331826` positions (`hit_rate=0.9993515`). On all hits, `rollout_topm_logprobs[t][rank(y_t)]` matched `rollout_log_probs[t]` exactly (`max_abs_diff=0.0`, no diff examples). There were `4109` misses where the sampled token was outside top-10; these are tail-sample positions and do not block B' because the sampled token logprob is still retained separately in `rollout_log_probs`.

- [x] **B' Phase 2: Build served-critic parity gate.**
  - Identify the existing Megatron-to-HF/SGLang checkpoint conversion path for Qwen3-4B critic and document the command.
  - Confirm value head mapping from Megatron critic to SGLang/HF reward model, especially `LinearForLastLayer(1)` / reward head naming.
  - Start an SGLang scorer using the single-linear Qwen3 classification/value scorer with LAST pooling.
  - Score the same fixed descriptors used by `rb_scoring_benchmark.py` as `[prefix_t,k]` through `/v1/score`.
  - Compare deterministic optimized served values against deterministic naive served `/v1/score` values and record `max_abs_error`, `p99_abs_error`, `mean_abs_error`, dtype/backend details, and verdict.
  - Gate: if deterministic SGLang-native candidate/RB values differ above tolerance, stop and debug request shape, batching, cache mode, dtype, or deterministic serving before Phase 3/live work. Megatron probe parity is diagnostic only for the current Plan B' mainline.

  Investigation 2026-06-15: existing Megatron->HF conversion entrypoints are `tools/convert_torch_dist_to_hf.py` (raw/direct mapping through `slime.backends.megatron_utils.megatron_to_hf`) and `tools/convert_torch_dist_to_hf_bridge.py` (Megatron Bridge export). The trained critic checkpoint is `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/critic_ckpt`, latest iteration `29`, with args `hf_checkpoint=/mnt/fsx-c/youtu-agent/zhijianzhou/Model/Qwen/Qwen3-4B`, `tensor_model_parallel_size=2`, `pipeline_model_parallel_size=1`, `context_parallel_size=1`, `megatron_to_hf_mode=raw`, `use_critic=True`.

  Critic head metadata: dist checkpoint `iter_0000029/.metadata` contains `output_layer.weight` with shape `[1, 2560]` and `output_layer.bias` with shape `[1]`; this is the Megatron `LinearForLastLayer(input_size=hidden_size, output_size=1)` value head. The standard Qwen2/Qwen3 raw converter currently maps `module.module.output_layer.weight` to `lm_head.weight` and has no mapping for `output_layer.bias`, so the actor LM-head conversion path is not suitable for the critic scorer as-is.

  SGLang model support in the container: `/sgl-workspace/sglang/python/sglang/srt/models/qwen3_rm.py` defines `Qwen3ForRewardModel`, but its score head is a 2-layer MLP (`score.0: Linear(hidden, hidden)`, ReLU, `score.2: Linear(hidden, 1)`), which does not match slime's single linear critic head. `/sgl-workspace/sglang/python/sglang/srt/models/qwen3_classification.py` defines `Qwen3ForSequenceClassification` with a single `score = nn.Linear(hidden_size, num_labels)` and LAST pooling through `score_and_pool`; this is the structurally matching served model if we set `architectures=["Qwen3ForSequenceClassification"]`, `num_labels=1`, and map `output_layer.weight -> score.weight`, `output_layer.bias -> score.bias`.

  `/v1/score` request schema supports pre-tokenized inputs: `query: List[int]`, `items: List[List[int]]`, `item_first=false`, and no `label_token_ids` for non-generation scorer models. That matches B' scoring by sending `query=prefix_t` and `items=[[k_1], ..., [k_m]]`; the non-generation response returns `scores: List[List[float]]` from the pooled classification/reward logits.

  Phase 2 next step: add/choose a critic-HF export path that writes a single-linear Qwen3 scorer checkpoint, not a causal LM checkpoint. Candidate command shape after adding the mapping is `PYTHONPATH=/root/Megatron-LM python tools/convert_torch_dist_to_hf.py --input-dir /mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/critic_ckpt/iter_0000029 --output-dir /mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/critic_hf_scorer_iter29 --origin-hf-dir /mnt/fsx-c/youtu-agent/zhijianzhou/Model/Qwen/Qwen3-4B --model-name qwen3_critic_scorer -f`, plus config patching to `Qwen3ForSequenceClassification`/`num_labels=1` and explicit mapping of `output_layer.{weight,bias}` to `score.{weight,bias}`. Do not start SGLang parity until that conversion artifact exists.

  Implementation 2026-06-15: added a dedicated raw HF mapping for `model_name=qwen3_critic_scorer`. `module.module.output_layer.weight` now maps to `score.weight`, `module.module.output_layer.bias` maps to `score.bias`, and the rest of the Qwen3 backbone reuses the standard Qwen2/Qwen3 mapping. `tools/convert_torch_dist_to_hf.py` now patches copied `config.json` for this model name to `architectures=["Qwen3ForSequenceClassification"]`, `num_labels=1`, `id2label={"0":"VALUE"}`, and `label2id={"VALUE":0}`. TDD evidence: `tests/test_qwen3_critic_scorer_hf_mapping.py` first failed with missing `patch_config_for_model_name`; after implementation, targeted tests passed. Verification: Docker `python3 -m pytest tests/test_qwen3_critic_scorer_hf_mapping.py tests/utils/test_hf_checkpoint_saver.py -q` reported `9 passed, 25 warnings in 13.03s`; host `python3 -m py_compile tools/convert_torch_dist_to_hf.py slime/backends/megatron_utils/megatron_to_hf/__init__.py slime/backends/megatron_utils/megatron_to_hf/qwen3_critic_scorer.py tests/test_qwen3_critic_scorer_hf_mapping.py` exited 0.

  Export 2026-06-15: converted iter29 into `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/critic_hf_scorer_iter29` using `PYTHONPATH=/root/Megatron-LM python3 tools/convert_torch_dist_to_hf.py --input-dir /mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/critic_ckpt/iter_0000029 --output-dir /mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/critic_hf_scorer_iter29 --origin-hf-dir /mnt/fsx-c/youtu-agent/zhijianzhou/Model/Qwen/Qwen3-4B --model-name qwen3_critic_scorer --chunk-size 5368709120`. Conversion loaded the torch_dist checkpoint in `10.35s` and wrote `2` safetensor shards. Artifact verification passed: config has `architectures=["Qwen3ForSequenceClassification"]`, `num_labels=1`, `id2label={"0":"VALUE"}`, `label2id={"VALUE":0}`; weight map has `400` keys, includes `score.weight` and `score.bias`, excludes `lm_head.weight`; `score.weight` shape is `[1, 2560]` bf16 and `score.bias` shape is `[1]` bf16. Phase 2 remains open: SGLang `/v1/score` parity against the probe oracle has not yet been run.

  Parity helper 2026-06-15: added `examples/critic/rb_sglang_score_parity.py` to build the same fixed `(sample_index, response_index, candidate_token)` descriptors from the benchmark JSONL, submit `query=prefix_t`, `items=[[k_1], ...]`, and compare served `/v1/score` values against the benchmark `oracle_value`. Added unit coverage in `tests/test_rb_sglang_score_parity.py`; Docker `python3 -m pytest tests/test_rb_sglang_score_parity.py -q` passed (`3 passed, 2 warnings in 7.86s`). Script execution requires `PYTHONPATH=.` when run directly from the repo root.

  SGLang capacity result 2026-06-15: Qwen3-4B scorer loads as `Qwen3ForSequenceClassification` from `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/critic_hf_scorer_iter29`. With `CUDA_VISIBLE_DEVICES=7`, `--context-length 8192`, and `--mem-fraction-static 0.24`, the service started but profiled only `max_total_num_tokens=6594`; the parity client hung on the last long-prefix request `(sample=7, response=7010)` whose prefix length is about `7114`. Raising `--mem-fraction-static` to `0.26` yielded `max_total_num_tokens=11775`, and the full 32-request / 128-candidate parity run completed.

  Parity result 2026-06-15: **FAIL, do not enter Phase 3 yet.** Default FA3 attention backend, bf16, `mem_fraction_static=0.26`, `max_total_num_tokens=11775`, output dir `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_sglang_score_parity/iter29_causal_probe_128`: `num_values=128`, `num_score_requests=32`, `seconds=6.1766`, `max_abs_error=0.0263671875`, `p99_abs_error=0.0234375`, `mean_abs_error=0.0078256726`, `passes_gate=false` for `atol=1e-2`. The signed error is small but not one-sided (`signed_mean=-0.0014663`, `signed_median=-0.0019531`, min signed error `-0.0263671875`, max signed error `0.0234375`), so this does not look like a simple constant head-bias offset.

  Backend diagnostic 2026-06-15: reran the same parity with `--attention-backend triton`, same `mem_fraction_static=0.26`, output dir `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_sglang_score_parity/iter29_causal_probe_128_triton`. Result also failed: `num_values=128`, `num_score_requests=32`, `seconds=8.6994`, `max_abs_error=0.0244140625`, `p99_abs_error=0.022216796875`, `mean_abs_error=0.0080521107`, `passes_gate=false`. Switching FA3 -> Triton does not recover oracle parity.

  Request-schema diagnostic 2026-06-15: SGLang `enable_mis` is `False` by default, so `/v1/score` with tokenized `query` and `items` uses single-item scoring and builds `input_ids=[query + item for item in items]`; it does **not** insert the multi-item delimiter unless `--enable-mis` is set. The parity failure is therefore not caused by delimiter off-by-one pooling. SGLang `qwen3_classification.py` uses a single linear `score` head and disables embedding normalization when `id2label`/`label2id` are present, matching the exported config. A quick Transformers direct-load attempt is not a valid oracle substitute: official `Qwen3ForSequenceClassification` reported `score.bias` as `UNEXPECTED` and then refused batched inputs because `pad_token_id` is unset, while slime/SGLang critic uses a biased single linear head. Next debug should focus on Megatron->HF/SGLang numeric equivalence at the layer/checkpoint level or add a SGLang-native scorer model that exactly mirrors slime's critic module before Phase 3.

  Determinism diagnostic 2026-06-15: repeated the exact same SGLang `/v1/score` request 10 times on the worst FA3 parity descriptor `(sample_index=0, response_index=1469, candidate_index=1, candidate_token_id=421)`, with the same served checkpoint, `bf16`, `mem_fraction_static=0.26`, and query/item tokens. Output dir: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_sglang_score_parity/repeat_determinism_iter29_fa3`. Served values were `[0.14453125, 0.146484375, 0.146484375, 0.146484375, 0.146484375, 0.146484375, 0.146484375, 0.146484375, 0.146484375, 0.146484375]`, with `range=0.001953125`, `pstdev=0.0005859375`, and mean `0.1462890625`; the Megatron oracle for the same descriptor is `0.1708984375`. Conclusion: temperature/sampling is irrelevant for critic scoring, and same-server repeat noise is much smaller than the Megatron-vs-SGLang gap (`~0.0244-0.0264`), so the Phase 2 failure is primarily cross-implementation/checkpoint-path mismatch rather than stochastic inference jitter.

  Error decomposition 2026-06-15: joined the FA3/Triton parity outputs with the original benchmark descriptors and rollout rows. Output dir: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_sglang_score_parity/error_decomposition_iter29` (`error_decomposition_summary.json`, `error_decomposition_rows.jsonl`). FA3 overall remains `max_abs_error=0.0263671875`, `mean_abs_error=0.0078256726`, `median_abs_error=0.005859375`; Triton overall is similar (`max_abs_error=0.0244140625`, `mean_abs_error=0.0080521107`). The error is not isolated to sampled-token branches: sampled-token rows (`count=23`) have `mean_abs_error=0.0080361`, off-policy rows (`count=105`) have `mean_abs_error=0.0077796`. It is not concentrated only at long prefixes either: `lt_3k` mean `0.0072083`, `3k_5k` mean `0.0076716`, `ge_5k` mean `0.0085815`. Candidate rank has only modest spread (`candidate_index 0/1/2/3` mean abs error `0.00842/0.00897/0.00671/0.00720`). FA3-vs-Triton values themselves differ materially (`max_abs_diff=0.0255127`, `mean_abs_diff=0.0068446`), while neither backend passes the Megatron oracle gate. Conclusion: the mismatch is not a single sampled/off-policy alignment bug, not a simple length-only effect, and not fixed by swapping serving attention backend; continue investigating exact Megatron-vs-SGLang/HF numerical and model-implementation equivalence before Phase 3.

  Prefix/LAST semantic diagnostic 2026-06-15: added `causal_prefix_probe` as a Megatron-only diagnostic backend that constructs exactly the Plan B' served scorer shape `[prefix_t, k]` and reads the final token value. TDD evidence: the new unit test first failed with `ImportError: cannot import name 'build_prefix_candidate_last_inputs'`; after adding the builder, scorer, actor dispatch, and benchmark CLI choice, Docker `python3 -m pytest tests/test_rb_candidate_scoring.py tests/test_rb_sglang_score_parity.py -q` passed (`24 passed, 25 warnings in 13.06s`), and host `py_compile` for `slime/backends/megatron_utils/rb_candidate_scoring.py`, `slime/backends/megatron_utils/actor.py`, `examples/critic/rb_scoring_benchmark.py`, and `tests/test_rb_candidate_scoring.py` exited 0. Benchmark output: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_scoring_benchmark/causal_prefix_probe_128_smoke/rb_scoring_benchmark_summary.json`, using the same 8-sample / 32-position / 128-candidate descriptor set as `causal_probe_128_smoke`. Result: `backend=causal_prefix_probe`, `num_values=128`, `max_abs_error=0.0001220703125`, `p99_abs_error=0.0`, `mean_abs_error=9.5367431640625e-07`, `passes_bf16_gate=true`, `alignment_max_abs_error=0.0`, `std_guard_passed=true`, `oracle_nonzero_std_groups=32`, `optimized_zero_std_groups=0`, `max_oracle_std=0.3288508063`, `max_optimized_std=0.3288508063`. Interpretation: the Plan B' `[prefix,k]` LAST convention is equivalent to the Megatron probe oracle within bf16 tolerance; the SGLang parity gap is **not** explained by omitting `next_token`. Phase 2 remains blocked on SGLang/HF implementation or checkpoint numeric equivalence, not on the high-level served input convention.

  HF-direct diagnostic 2026-06-15: ran the same 128 `[prefix_t,k]` descriptors through exported `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/critic_hf_scorer_iter29` using official Transformers `Qwen3ForSequenceClassification`, bypassing SGLang HTTP, RadixAttention, and `/v1/score`. Output dir: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_hf_score_parity/iter29_causal_prefix_probe_128`. Result: `num_values=128`, `num_score_requests=32`, `torch_dtype=bfloat16`, `hf_model_class=Qwen3ForSequenceClassification`, `hf_score_has_bias=false`, `max_abs_error=0.0400390625`, `p99_abs_error=0.02734375`, `mean_abs_error=0.0091387033`, `passes_gate=false`. The official HF loader reports `score.bias` as `UNEXPECTED` because upstream `Qwen3ForSequenceClassification` constructs `score` with `bias=False`; the exported `score.bias` itself is only about `-4.69e-7`, so this missing bias is not large enough to explain the observed `0.02-0.04` value gap. Interpretation: the mismatch is already present in the HF checkpoint/model path, before SGLang serving. SGLang runtime is not the first suspect.

  HF dtype diagnostic 2026-06-15: reran only the worst 8 descriptors from the HF-direct bf16 failure in both HF bf16 and HF fp32. Output dir: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_hf_score_parity/iter29_worst8_dtype`. Result: bf16 worst8 `max_abs_error=0.0400390625`, `mean_abs_error=0.0263061523`, `passes_gate=false`; fp32 worst8 `max_abs_error=0.0218197554`, `mean_abs_error=0.0158219757`, `passes_gate=false`. fp32 improves the worst-case errors but still misses the `1e-2` Phase 2 gate. Interpretation: dtype/backend numerical precision contributes to the drift, but it is not sufficient to explain or fix parity. The remaining blocker is likely Megatron->HF conversion/layout semantics or HF/SGLang Qwen3 implementation equivalence against Megatron TE, not request construction or sampling stochasticity.

  SGLang-native baseline tool 2026-06-15: added `examples/critic/rb_sglang_cache_baseline.py` to stop using Megatron as the served-scoring optimization oracle. The tool compares two SGLang-only paths on the same fixed descriptors: (1) `naive_sglang`, one `/v1/score` request per candidate (`query=prefix_t`, `items=[[k]]`); (2) `grouped_sglang`, one `/v1/score` request per `(sample,response_index)` with all top-m candidates (`items=[[k1], [k2], ...]`) so the scorer can reuse the shared prefix. It also scores the D1 tail base once per position, computes `V_RB=sum_k pi(k)V(s_t+k)+(1-P(C))V(s_t)` for both candidate paths, and writes candidate/RB comparison JSONL plus a summary. TDD evidence: `tests/test_rb_sglang_cache_baseline.py` first failed with `ModuleNotFoundError: No module named 'examples.critic.rb_sglang_cache_baseline'`; after implementation, Docker `python3 -m pytest tests/test_rb_sglang_cache_baseline.py tests/test_rb_sglang_score_parity.py -q` passed (`7 passed, 2 warnings in 7.81s`), and host `python3 -m py_compile examples/critic/rb_sglang_cache_baseline.py tests/test_rb_sglang_cache_baseline.py` exited 0.

  GPU guard diagnostic 2026-06-15: initial sandbox-local `ps`/`gpu_guard.py status` was misleading because it could not see host PID namespace state. Host-level `sudo ps -efww` showed two live guard daemons: default app daemon PID `927112` (`/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/app/gpu_guard.py daemon --worker-backend docker --gpus all --mem-fraction 0.75 --duty-cycle 0.80 --refill-delay 600 --startup-grace 60`) and short smoke/chain daemon PID `610032` (`--state-dir /tmp/gpu_guard_chain_state --pause-file /tmp/gpu_guard_chain_pause daemon --worker-backend docker --gpus all --mem-fraction 0.01 --duty-cycle 0.10 --duration 1 --check-interval 2`). The large stale worker launched on 2026-06-14 18:54 UTC was stopped first. The short chain daemon then kept respawning `mem_fraction=0.01` workers until both daemon PIDs were terminated with user approval and the current docker worker was killed. Final verification: host `sudo ps` found no `gpu_guard` processes, and docker `nvidia-smi` showed `0 MiB` used on all 8 GPUs.

  SGLang-native baseline run 2026-06-15: launched the Qwen3-4B scorer on GPU 7 with `CUDA_VISIBLE_DEVICES=7`, `--dtype bfloat16`, `--context-length 8192`, `--mem-fraction-static 0.26`, `--max-running-requests 16`, default FA3 attention, and `critic_hf_scorer_iter29`. The service loaded as `Qwen3ForSequenceClassification`, allocated KV cache for `203794` tokens, and ran only `/v1/score` inference; no training was started.

  First run result: the original SGLang-native tool compared `single_item` naive requests (`items=[[k]]`, 128 requests) against `grouped` requests (`items=[[k1],...,[k4]]`, 32 requests). That comparison failed strict parity: `candidate max_abs_error=0.015625`, `mean_abs_error=0.0058542`; `RB max_abs_error=0.0054240`, `mean_abs_error=0.0017610`. A minimal duplicate-item diagnostic showed the root cause is request/batch shape, not temperature or sampling: for the same `(query,k)` at `(sample=1,response=3230,candidate=0)`, single item returned `0.5390625`, duplicated into 2 items returned `[0.53515625,0.53515625]`, and duplicated into 4 items returned `[0.53125]*4`. Repeated identical requests within the same shape were stable.

  Corrected baseline implementation 2026-06-15: updated `examples/critic/rb_sglang_cache_baseline.py` so the actual cache baseline keeps the same top-m grouped request shape on both sides: `grouped_flush` flushes SGLang cache before each grouped request, while `grouped_cache` flushes once and then sends grouped requests sequentially to allow RadixAttention prefix reuse. The older single-item comparison remains only as a batch-shape diagnostic. TDD evidence: added `test_score_requests_can_flush_before_each_request`; Docker first failed with `TypeError: score_requests() got an unexpected keyword argument 'flush_before_each'`, then passed after implementation. Verification: Docker `python3 -m pytest tests/test_rb_sglang_cache_baseline.py tests/test_rb_sglang_score_parity.py -q` reported `8 passed, 2 warnings in 7.98s`.

  Corrected SGLang-native baseline result 2026-06-15: output dir `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_sglang_cache_baseline/iter29_causal_prefix_probe_128`. Fixed descriptor set: `32` positions, `128` candidates. `grouped_flush_num_requests=32`, `grouped_cache_num_requests=32`, `base_num_requests=32`; `grouped_flush_seconds=11.5139`, `grouped_cache_seconds=5.3908`, so cache path speedup is `2.1358x`. Numeric result still fails the strict `atol=1e-3` gate: `cache_candidate_compare max_abs_error=0.017578125`, `p99_abs_error=0.01171875`, `mean_abs_error=0.00069046`; `cache_rb_compare max_abs_error=0.00246808`, `mean_abs_error=0.00015625`. Interpretation: prefix cache gives material speedup, but SGLang cached-prefill vs full-prefill bf16 paths are not exactly value-equivalent at the candidate level; the RB aggregate error is much smaller but still above the current `1e-3` gate. Plan B' remains blocked on deciding/validating an acceptable SGLang-native tolerance or finding a deterministic scoring mode.

  Deterministic SGLang-native baseline 2026-06-15: reran the same corrected baseline with a single serving-variable change: added `--enable-deterministic-inference` to the scorer command, keeping the same checkpoint, bf16 dtype, FA3 attention, `context_length=8192`, `mem_fraction_static=0.26`, and fixed descriptor set. SGLang reported `enable_deterministic_inference=True`, `sampling_backend=pytorch`, `disable_piecewise_cuda_graph=True`, and `max_total_num_tokens=207949`. Output dir: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_sglang_cache_baseline/iter29_causal_prefix_probe_128_deterministic`. Result: `cache_candidate_compare max_abs_error=0.0`, `p99_abs_error=0.0`, `mean_abs_error=0.0`, `passes_gate=true`; `cache_rb_compare max_abs_error=0.0`, `mean_abs_error=0.0`, `passes_gate=true`. Timing: `grouped_flush_seconds=9.2132`, `grouped_cache_seconds=8.4342`, `cache_speedup=1.0924`; `naive_seconds=58.5609`, `single_item_speedup=6.9433`; `request_reduction=4.0`. Interpretation: deterministic SGLang mode is the first served path that is internally exact between full-prefill and cached-prefix scoring on this descriptor set. It removes the cache/full-prefill numerical drift, but also reduces the incremental cache-only speedup; the practical win in this mode is mostly grouped top-m scoring versus per-candidate requests. This makes Plan B' viable as an SGLang-native baseline, while Megatron-vs-SGLang oracle parity remains a separate unresolved cross-backend issue.

  Deterministic Megatron-oracle parity 2026-06-15: reran `examples/critic/rb_sglang_score_parity.py` against the same Megatron `causal_prefix_probe_128_smoke` oracle while serving with `--enable-deterministic-inference`. Output dir: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_sglang_score_parity/iter29_causal_prefix_probe_128_deterministic`. Result: `num_values=128`, `num_score_requests=32`, `seconds=3.9239`, `max_abs_error=0.023681640625`, `p99_abs_error=0.021484375`, `mean_abs_error=0.0070473`, `passes_gate=false` for `atol=1e-2`. Compared with default FA3 (`max_abs_error=0.0263671875`, `mean_abs_error=0.0078257`), deterministic mode improves cross-backend parity slightly but does not pass the Phase 2 gate. Interpretation: deterministic mode fixes SGLang internal cache/full-prefill reproducibility, but the Megatron-vs-HF/SGLang model/backend mismatch remains. Served scorer should stay disabled for Megatron-oracle-equivalent training integration unless the tolerance is explicitly relaxed or a Megatron-equivalent SGLang scorer implementation is added.

  Dtype/backend diagnostic 2026-06-15: attempted the same deterministic parity run with `--dtype float32`. `float32 + FA3` is not a valid run because SGLang crashed on the first request with `RuntimeError: FlashAttention only supports fp16, bf16, and fp8_e4m3 data type`; no summary was produced. Reran with `--dtype float32 --attention-backend triton`, which started successfully (`KV cache dtype=torch.float32`, `max_total_num_tokens=76760`) and completed. Output dir: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_sglang_score_parity/iter29_causal_prefix_probe_128_deterministic_fp32_triton`. Result: `num_values=128`, `num_score_requests=32`, `seconds=20.6637`, `max_abs_error=0.0225737691`, `p99_abs_error=0.0176566541`, `mean_abs_error=0.00699927`, `passes_gate=false`. This is only a small improvement over deterministic bf16 (`max_abs_error=0.0236816406`, `mean_abs_error=0.0070473`) and still fails the `1e-2` max gate. Interpretation: serving dtype/attention precision contributes slightly but is not the root cause of the Megatron-vs-SGLang mismatch.

  Checkpoint weight-equivalence diagnostic 2026-06-15: compared the exported HF/SGLang scorer artifact against the original Megatron torch_dist checkpoint by loading `iter_0000029` with the same `WrappedStorageReader`/`EmptyStateDictLoadPlanner` used by `tools/convert_torch_dist_to_hf.py`, applying `convert_to_hf(..., model_name="qwen3_critic_scorer")` in memory, and comparing against `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/critic_hf_scorer_iter29` safetensors. Output dir: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_sglang_score_parity/weight_equivalence_iter29`. Compared 15 key tensors covering `score.weight`, `score.bias`, `model.embed_tokens.weight`, `model.norm.weight`, layer-0 Q/K/V/O projection weights, Q/K norms, input/post-attention norms, and MLP gate/up/down weights. Result: `all_exact_equal=true`, `max_abs_error=0.0`, `mean_abs_error_max=0.0`, `missing_sources=[]`. Interpretation: the exported scorer weights exactly match the converter's Megatron-source tensors for the checked head/backbone paths; the remaining parity gap is not explained by an incorrect value-head mapping, QKV split, MLP split, or safetensors save/load corruption.

  Config-equivalence diagnostic 2026-06-15: compared Megatron `common.pt["args"]` against exported `critic_hf_scorer_iter29/config.json` and SGLang `qwen3.py` assumptions. Output dir: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_sglang_score_parity/config_equivalence_iter29`. Core scorer fields match: `hidden_size=2560`, `ffn/intermediate_size=9728`, `num_layers=36`, `num_attention_heads=32`, `num_query_groups/num_key_value_heads=8`, `head_dim/kv_channels=128`, `layernorm_epsilon/rms_norm_eps=1e-6`, `rotary_base/rope_theta=1000000`, `attention_dropout=0.0`, `add_qkv_bias/attention_bias=false`, `swiglu/hidden_act=silu`, bf16 parameter dtype, and QK layernorm is enabled in Megatron while SGLang Qwen3 constructs and applies `q_norm/k_norm`. Two differences remain: Megatron args report `max_position_embeddings=4096` while HF config has `40960`, and Megatron `untie_embeddings_and_output_weights=True` is the inverse of HF `tie_word_embeddings=True`; the latter should not affect the scorer because there is no `lm_head`, and the former is unlikely to be the direct cause because the passing Megatron `causal_prefix_probe` already scores descriptors beyond 4096 tokens while RoPE-defining fields (`rope_theta`, `head_dim`) match. Interpretation: no obvious config mismatch explains the parity gap; the remaining suspect is forward implementation/numerics between Megatron TE and HF/SGLang Qwen3 rather than checkpoint config.

  Source-level forward diagnostic 2026-06-15: compared the local SGLang, HF Transformers, and Megatron-Core sources used in the container. SGLang source is `/sgl-workspace/sglang/python/sglang/srt/models/qwen3.py`; HF Qwen3 source is `/usr/local/lib/python3.12/dist-packages/transformers/models/qwen3/modeling_qwen3.py`; Megatron-Core is editable from `/root/Megatron-LM/megatron/core`. High-level forward semantics match across the three paths: input RMSNorm precedes QKV projection; q/k per-head RMSNorm is applied before RoPE; RoPE uses non-interleaved/NeoX-style rotation with `rope_theta=1000000`; attention scaling is `head_dim**-0.5`; residual order is attention residual first, then post-attention RMSNorm + gated MLP residual. Megatron args confirm `normalization=RMSNorm`, `qk_layernorm=True`, `layernorm_epsilon=1e-6`, `apply_rope_fusion=True`, `rotary_interleaved=False`, `attention_softmax_in_fp32=True`, `qkv_format=thd`, `sequence_parallel=True`, `add_bias_linear=False`, and `add_qkv_bias=False`. The torch-dist metadata contains q/k norm weights and TE `_extra_state`, but no q/k norm bias tensors, matching Qwen3 RMSNorm's bias-free structure.

  QKV-layout check in the same diagnostic: slime's raw converter splits Megatron `linear_qkv.weight` as `param.view(num_query_groups, -1, head_dim, hidden_size)` and then `[q_heads_per_group, k, v]` per group. This matches Megatron `SelfAttention.get_query_key_value_tensors`, whose comment documents the packed order as `q1 q2 k1 v1 | q3 q4 k2 v2 | ...`. SGLang `Qwen3ForSequenceClassification.load_weights` then loads already-split `q_proj/k_proj/v_proj` into `QKVParallelLinear` with shard ids `q/k/v`; the parity service runs single-GPU TP=1, so no additional Megatron TP=2 group slicing is introduced at serve time. Interpretation: this source pass did **not** find a high-level read-position, QK-norm-order, RoPE-order, MLP-order, or QKV-reorder bug. The unresolved Phase 2 gap is now narrowed to lower-level numerical/kernel equivalence between Megatron TE training forward and HF/SGLang inference forward (for example TE fused RMSNorm/LayerNormLinear/RoPE/attention accumulation behavior), or to a deeper untested converter invariant. Served backend should remain gated/disabled against the Megatron oracle until a layerwise numeric diagnostic identifies the first diverging boundary or tolerance is explicitly changed.

  Layerwise diagnostic feasibility 2026-06-15: inspected `examples/critic/rb_scoring_benchmark.py`, `slime/backends/megatron_utils/rb_candidate_scoring.py`, and `slime/backends/megatron_utils/actor.py`. The current Ray/Megatron benchmark can compare final candidate values through `async_probe_values` and `async_optimized_probe_values`, and `rb_candidate_scoring.py` has a local helper that manually calls `gpt_model._preprocess -> gpt_model.decoder -> gpt_model._postprocess`. It does **not** expose per-layer hidden states or attention/MLP boundary tensors. Therefore the next useful Phase 2 debug is a dedicated diagnostic path, not a training-path change: add a critic-only, no-grad layerwise probe that registers hooks (or manually iterates decoder layers) for a tiny descriptor set, dumps selected read-position activations after embedding/input norm, after q/k norm+RoPE or attention output if accessible, after each decoder layer, final norm, and score head; then run an HF/SGLang-side script on the same `[prefix_t,k]` tokens and compare layer by layer to identify the first divergent boundary. Keep this outside PPO/live integration and keep served backend disabled until that boundary is explained.

  Megatron layerwise trace implementation 2026-06-15: added a critic-only no-grad diagnostic path that traces the Megatron side of the first-divergent-boundary check. `trace_candidates_with_causal_prefix_probe_shape(...)` builds the Plan B' served input shape `[prefix_t,k]`, reads the LAST/k position value, registers per-layer forward hooks on `decoder.layers`, and writes the selected read-position hidden vector for each captured layer. `MegatronTrainRayActor.layerwise_probe_values(...)` exposes the trace behind a dedicated diagnostic method, `RayTrainGroup.async_layerwise_probe_values(...)` wires it through Ray, and `examples/critic/rb_layerwise_trace.py` reuses the fixed benchmark descriptor selection and rollout-data sharding to write `rb_layerwise_trace.jsonl` plus `rb_layerwise_trace_summary.json`. This is diagnostic-only and does not touch actor rollout, PPO training, advantage computation, or served scorer enablement.

  TDD / static verification 2026-06-15: added `test_trace_candidates_with_causal_prefix_probe_shape_returns_layer_vectors`, which first failed with `ImportError: cannot import name 'trace_candidates_with_causal_prefix_probe_shape'`; after implementation it verifies token construction `[10,11,20,999]`, read index `3`, final value `2099.0`, and two captured fake-layer vectors. Docker verification `python3 -m pytest tests/test_rb_candidate_scoring.py tests/test_rb_sglang_score_parity.py -q` passed with `25 passed, 25 warnings in 15.38s`. Host `python3 -m py_compile slime/backends/megatron_utils/rb_candidate_scoring.py slime/backends/megatron_utils/actor.py slime/ray/actor_group.py examples/critic/rb_layerwise_trace.py tests/test_rb_candidate_scoring.py` exited 0.

  Layerwise trace smoke status 2026-06-15: attempted a tiny 2-GPU Ray smoke with `--benchmark-positions-per-sample 1`, `--benchmark-topm 1`, `--trace-max-descriptors 1`, TP=2, PP=1, CP=1, and rollout dump `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rollout_dumps/rollout_0.pt`, writing to `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_layerwise_trace/iter29_trace1_smoke`. The first attempt exposed a script bug (`TypeError: 'ArgumentParser' object is not callable`) and was fixed by calling `parse_args(add_trace_arguments)`. The rerun reached placement group allocation and critic-role argument parsing, then was manually stopped during the process-cleanup check before producing `rb_layerwise_trace_summary.json`; the output directory contains no trace files. Final cleanup verification found no live `/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/app`, `gpu_guard`, `rb_layerwise_trace`, or SGLang scorer processes, and docker `nvidia-smi --query-compute-apps` returned `<none>`. Phase 2 remains open: the Megatron-side trace tool is implemented and unit-tested, but a completed GPU trace artifact and the matching HF/SGLang-side layerwise comparison have not yet been produced.

  Sequence-parallel trace fix 2026-06-15: the first completed GPU attempt failed with `IndexError: index 4797 is out of bounds for dimension 0 with size 2399` inside `_read_hidden_vector(...)`. Root cause: with `sequence_parallel=True`, decoder-layer hook outputs are local sequence shards of shape `[local_seq, batch, hidden]`, while the trace code was reading the global `read_position` on every TP rank. Fixed the trace helper to record read-position ownership metadata per TP rank (`shard_start`, `shard_end`, `local_index`, `owns_read_position`) and to write `read_vector=null` on ranks that do not own the token. `examples/critic/rb_layerwise_trace.py` now keeps trace rows from all TP ranks instead of only `tp_rank==0`, so the owning rank is available in the JSONL. Regression coverage: `test_read_hidden_vector_handles_sequence_parallel_local_shards` covers rank0 non-owner and rank1 owner behavior; Docker `python3 -m pytest tests/test_rb_candidate_scoring.py -q` passed with `23 passed, 25 warnings in 15.34s`, and host `py_compile` for the touched trace files exited 0.

  Layerwise trace smoke success 2026-06-15: reran the same critic-only tiny smoke after the sequence-parallel fix, writing to `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_layerwise_trace/iter29_trace1_spfix`. The Ray job succeeded; no actor training step was run. Summary: `num_candidate_descriptors_available=8`, `trace_max_descriptors=1`, `num_traces=2`, `seconds=1.6533`, selected group `{correct=4, group_index=12, num_samples=8}`, `positions_by_sample=[[4693],[3230],[2344],[2319],[3869],[3877],[3007],[2591]]`, rank summaries `tp_rank=0/1`, `pp_rank=0`, `dp_rank=0`. JSONL size is `1,181,214` bytes. Both TP ranks report `final_value=0.330078125` for the traced descriptor `(global_sample_index=0,response_index=4693,candidate_token_id=362,read_index=4797,tokens=4798)`. As expected under sequence parallel, `tp_rank=0` owns `0/36` layer read vectors (`36` nulls; shard `[0,2399)`), while `tp_rank=1` owns `36/36` layer read vectors (`0` nulls; shard containing read position 4797). Cleanup verification found no live `rb_layerwise_trace.py`, SGLang scorer, `gpu_guard`, or `/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/app` processes, and docker `nvidia-smi --query-compute-apps` returned `<none>`. Phase 2 next step remains the matching HF/SGLang-side layerwise trace and first-divergent-boundary comparison.

  HF-direct layerwise comparison 2026-06-15: added `examples/critic/rb_hf_layerwise_compare.py`, a no-training diagnostic that loads the exported HF scorer, replays the exact `[prefix_t,k]` tokens from the Megatron trace, requests `output_hidden_states=True`, and compares the owning Megatron TP-rank read vector against HF `hidden_states[layer_index+1][0,read_index]`. Unit coverage in `tests/test_rb_hf_layerwise_compare.py` verifies owner-trace selection and per-layer error summaries; Docker `python3 -m pytest tests/test_rb_hf_layerwise_compare.py -q` passed with `2 passed in 3.60s`, and host `py_compile` exited 0.

  HF-direct comparison result 2026-06-15: ran the new diagnostic on GPU 7 with bf16 against `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/critic_hf_scorer_iter29` and Megatron trace `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_layerwise_trace/iter29_trace1_spfix/rb_layerwise_trace.jsonl`. Output dir: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_hf_layerwise_compare/iter29_trace1_spfix_bf16`. The HF loader again reported `score.bias` as `UNEXPECTED` (expected for upstream HF `Qwen3ForSequenceClassification`, whose score layer has no bias; the exported bias is near zero and has not explained prior parity failures). Summary: `num_layers=36`, `num_tokens=4798`, `read_index=4797`, descriptor `(global_sample_index=0,response_index=4693,candidate_token_id=362)`, Megatron final value `0.330078125`, HF final value `0.34375`, `final_abs_error=0.013671875`, runtime `21.169s`. Layer comparison shows the first-layer boundary is already non-identical but small (`decoder.layers.0 max_abs_error=0.015625`, `mean_abs_error=0.0004004`), then mean error grows through the stack; examples: layer1 max `0.015625` mean `0.0005611`, layer4 max `0.015625` mean `0.0015143`, layer33 max `2.0` mean `0.0473343`, layer34 max `0.75` mean `0.0606369`, layer35 max `1584.75` mean `12.18771`. Cleanup verification found no live HF compare, trace, SGLang scorer, `gpu_guard`, or app processes, and docker `nvidia-smi --query-compute-apps` returned `<none>`. Interpretation: the high-level `[prefix,k]` convention is settled, and the cross-backend mismatch is visible at the first decoder-layer output at bf16 granularity, then amplifies. The anomalously large final-layer hidden-state delta needs a narrower boundary diagnostic (final norm / score-head input, and possibly per-layer norm/attention/MLP submodule hooks) before changing the Phase 2 gate or enabling served scoring against the Megatron oracle.

  HF layer-output alignment correction 2026-06-15: inspected the container's HF `Qwen3Model.forward`; it applies `self.norm(hidden_states)` after the decoder layers before returning the model output, and the `output_hidden_states` tuple is produced by Transformers decorators rather than being a direct per-layer-output API. Updated `examples/critic/rb_hf_layerwise_compare.py` to register forward hooks on `model.model.layers` and compare the actual decoder-layer outputs instead of indexing `outputs.hidden_states[layer_index+1]`. Unit verification stayed green: Docker `python3 -m pytest tests/test_rb_hf_layerwise_compare.py -q` passed with `2 passed in 3.59s`, and `py_compile` exited 0.

  Corrected HF-direct comparison result 2026-06-15: reran the comparison with layer forward hooks. Output dir: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_hf_layerwise_compare/iter29_trace1_spfix_bf16_layerhooks`. The final value mismatch is unchanged: Megatron `0.330078125`, HF `0.34375`, `final_abs_error=0.013671875`, runtime `10.932s`. Corrected layer-output comparison: `num_layers=36`, `max_layer_abs_error=16.0`, `mean_layer_abs_error=0.0167235`. Early layers are unchanged and already non-identical at bf16 granularity: layer0 max `0.015625` mean `0.0004004`, layer1 max `0.015625` mean `0.0005611`, layer2 max `0.015625` mean `0.0007256`, layer5 max `0.015625` mean `0.0019298`. Late layers still amplify, but not to the previous false `1584.75`: layer31 max `0.5` mean `0.0321290`, layer32 max `0.5` mean `0.0386485`, layer33 max `2.0` mean `0.0473343`, layer34 max `0.75` mean `0.0606369`, layer35 max `16.0` mean `0.1194786`. Cleanup again found no live HF compare, trace, SGLang scorer, `gpu_guard`, or app processes, and docker `nvidia-smi --query-compute-apps` returned `<none>`. Interpretation: the previous layer35 extreme was partly a comparison alignment artifact; the true layer-output comparison still shows the mismatch begins by decoder layer0 and compounds. Next useful boundary is inside decoder layer0 (input RMSNorm/QKV/QK-norm/RoPE/attention/MLP), not another end-to-end served run.

  Layer0 submodule trace implementation 2026-06-15: extended the Megatron critic-only trace to capture selected decoder-layer submodules in addition to whole decoder-layer outputs. For `rb_trace_detail_layers={0}`, the trace now hooks `input_layernorm`, `self_attention`, `pre_mlp_layernorm`, and `mlp`, while preserving sequence-parallel ownership metadata so only the TP rank owning the read token emits the vector. The HF-direct comparison now registers matching hooks on `model.model.layers.0.{input_layernorm,self_attn,post_attention_layernorm,mlp}` and writes `rb_hf_layerwise_compare_submodules.jsonl`. Regression coverage first failed on missing `submodules` / missing compare helper, then passed: Docker `python3 -m pytest tests/test_rb_hf_layerwise_compare.py tests/test_rb_candidate_scoring.py::test_trace_candidates_with_causal_prefix_probe_shape_returns_layer_vectors -q` reported `4 passed, 25 warnings in 15.50s`; host `py_compile` for the touched diagnostic/test files exited 0.

  Layer0 submodule trace smoke 2026-06-15: ran the critic-only tiny Ray smoke with `--benchmark-positions-per-sample 1`, `--benchmark-topm 1`, `--trace-max-descriptors 1`, TP=2, PP=1, CP=1, and rollout dump `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rollout_dumps/rollout_0.pt`, writing to `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_layerwise_trace/iter29_trace1_submodules`. The Ray job succeeded; no actor training step was run. Summary: `num_candidate_descriptors_available=8`, `trace_max_descriptors=1`, `num_traces=2`, `seconds=1.5906`, selected group `{correct=4, group_index=12, num_samples=8}`, rank summaries `tp_rank=0/1`, `pp_rank=0`, `dp_rank=0`. JSONL size is `1,353,614` bytes. Both TP ranks emitted `36` layer rows and `4` layer0 submodule rows; as expected under sequence parallel, `tp_rank=0` owned `0/4` submodule read vectors and `tp_rank=1` owned `4/4`.

  HF-direct layer0 submodule comparison result 2026-06-15: compared the new Megatron submodule trace against the exported HF scorer in bf16. Output dir: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_hf_layerwise_compare/iter29_trace1_submodules_bf16`. Final value mismatch stayed `Megatron=0.330078125`, `HF=0.34375`, `final_abs_error=0.013671875`; whole-layer summary stayed `layer0 max_abs_error=0.015625`, `mean_abs_error=0.0004004`, `layer35 max_abs_error=16.0`, `mean_abs_error=0.1194786`. Submodule rows for layer0: `input_layernorm max_abs_error=0.3249512`, `mean_abs_error=0.0043208`; `self_attention max_abs_error=0.015625`, `mean_abs_error=0.0001762`; `pre_mlp_layernorm/post_attention_layernorm max_abs_error=2.3145905`, `mean_abs_error=0.0421607`; `mlp max_abs_error=0.0078125`, `mean_abs_error=0.0003434`. Cleanup found no live trace/HF/SGLang/gpu_guard/app processes and no GPU compute apps. Interpretation: Plan B' is still blocked at Phase 2 for Megatron-oracle equivalence; the current evidence points to lower-level Megatron-TE-vs-HF normalization/residual-boundary numeric semantics or hook-boundary convention, not actor training, sampling temperature, request layout, checkpoint corruption, or missing prefix/k alignment.

  Submodule input/output boundary refinement 2026-06-15: extended the same diagnostic one step further so each traced submodule records both the read-position input and output vector (`input_read_vector`, `output_read_vector`) while preserving the existing output-compatible `read_vector`. HF comparison now uses `register_forward_hook(..., with_kwargs=True)` because HF `Qwen3Attention` receives `hidden_states` through kwargs; the first runtime attempt without kwargs failed with `ValueError: submodule hook for model.layers.0.self_attn received no inputs`, which confirmed the need for explicit input-capture semantics. Verification after the fix: Docker `python3 -m pytest tests/test_rb_hf_layerwise_compare.py tests/test_rb_candidate_scoring.py::test_trace_candidates_with_causal_prefix_probe_shape_returns_layer_vectors -q` reported `4 passed, 25 warnings in 15.94s`; host `py_compile` for the touched diagnostic/test files exited 0.

  Ray scheduling note 2026-06-15: the first hand-written rerun looked stuck because Ray was started without `--num-cpus`, detected `180` container CPUs, and prestarted `180` idle workers; it was stopped before GPU use. A second attempt with `--num-cpus 8` initially appeared stuck after `ray.init`, but logs showed this was the normal CPU-side rollout-dump/descriptor-selection phase: placement group allocation happened at `10:14:44`, then the critic-only trace finished at `10:15:21`. No actor training step was run. Final trace output dir: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_layerwise_trace/iter29_trace1_submodule_io_cpu8`. Summary: `num_candidate_descriptors_available=8`, `trace_max_descriptors=1`, `num_traces=2`, `seconds=1.6804`, selected group `{correct=4, group_index=12, num_samples=8}`. Both TP ranks emitted `36` layer rows and `4` layer0 submodule rows; `tp_rank=1` owned `4/4` submodule read vectors, and both ranks had input/output fields for all submodules. Cleanup found no live Ray/trace/SGLang/gpu_guard/app processes and no GPU compute apps.

  HF-direct layer0 input/output comparison result 2026-06-15: compared the input/output trace against the exported HF scorer in bf16. Output dir: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_hf_layerwise_compare/iter29_trace1_submodule_io_bf16`. Final mismatch stayed `Megatron=0.330078125`, `HF=0.34375`, `final_abs_error=0.013671875`; whole-layer comparison stayed `layer0 max_abs_error=0.015625`, `mean_abs_error=0.0004004`, `layer35 max_abs_error=16.0`, `mean_abs_error=0.1194786`. The refined boundary rows show the first real divergence is inside the first RMSNorm, not before it: `input_layernorm input max/mean=0.0/0.0`, output `0.3249512/0.0043208`; `self_attention` input `0.3249512/0.0043208`, output `0.015625/0.0001762`; `pre_mlp_layernorm/post_attention_layernorm` input `0.015625/0.0001716`, output `2.3145905/0.0421607`; `mlp` input `2.3145905/0.0421607`, output `0.0078125/0.0003434`. Interpretation: the Phase 2 Megatron-vs-HF/SGLang gap is now narrowed to RMSNorm implementation/numerics or RMSNorm hook-boundary convention. Attention and MLP are not the first-divergent boundary on this descriptor. Served scoring remains disabled against the Megatron oracle until RMSNorm equivalence is explained or a deliberate tolerance/backend decision is made.

  RMSNorm manual-formula check 2026-06-15: inspected Megatron source and found the relevant Qwen3 local layer spec maps `input_layernorm.` to `self_attention.linear_qkv.layer_norm_` and `pre_mlp_layernorm.` to `mlp.linear_fc1.layer_norm_`, which means the named outer layernorm modules can be identity placeholders while the actual norm is fused inside TE `LayerNormLinear`. Extended `rb_hf_layerwise_compare.py` to hand-compute Qwen3 RMSNorm from the captured Megatron input vector plus the HF norm weight/eps, and compare that manual result to the HF hook output. Output dir: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_hf_layerwise_compare/iter29_trace1_submodule_io_manual_rms_bf16`. Result: first norm input still matches exactly (`input_max_abs_error=0.0`), manual RMSNorm matches HF output exactly (`manual_rmsnorm_max_abs_error=0.0`), while Megatron outer placeholder output differs from manual/HF by `0.3249512`; second norm manual-vs-HF is bf16-level (`manual_rmsnorm_max_abs_error=0.00390625`, `mean=0.0004237`) while the placeholder-vs-manual gap is `2.3145752`. Interpretation update: the prior "RMSNorm divergence" was a hook-boundary artifact, not evidence that HF RMSNorm is wrong. The true next boundary to trace is the fused TE normalized output inside `self_attention.linear_qkv.layer_norm_` / `mlp.linear_fc1.layer_norm_`, or the linear outputs immediately after those fused modules. Verification: Docker `python3 -m pytest tests/test_rb_hf_layerwise_compare.py -q` reported `4 passed in 3.62s`; host `py_compile` passed for `rb_hf_layerwise_compare.py` and its test. Cleanup found no live Ray/trace/HF/SGLang/gpu_guard/app processes and no GPU compute apps.

  Fused TE module trace 2026-06-15: extended the Megatron layerwise trace to include nested `self_attention.linear_qkv` and `mlp.linear_fc1` plus `module_class`, so the diagnostic observes the actual TE fused `LayerNormLinear` boundary instead of only the outer placeholder modules. Unit coverage updated `test_trace_candidates_with_causal_prefix_probe_shape_returns_layer_vectors` to assert nested paths and class metadata; Docker targeted test passed (`1 passed, 25 warnings in 15.77s`) and host `py_compile` passed. Critic-only Ray trace output dir: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_layerwise_trace/iter29_trace1_fused_modules_cpu8`, with TP=2, PP=1, CP=1, `trace_max_descriptors=1`; job succeeded, no actor training step was run, forward seconds `1.6661`. Results: outer `decoder.layers.0.input_layernorm` and `decoder.layers.0.pre_mlp_layernorm` are `megatron.core.transformer.identity_op.IdentityOp`; actual fused modules are `megatron.core.extensions.transformer_engine.TELayerNormColumnParallelLinear`. `self_attention.linear_qkv` input shape is local sequence shard `[2399,1,2560]`, output shape `[4798,1,3072]`; `mlp.linear_fc1` input shape `[2399,1,2560]`, output shape `[4798,1,9728]`. The read token is owned by TP1 for the sequence-parallel inputs/identity placeholders, but by TP0 for the fused outputs, so subsequent HF comparison must use TP0's fused output vector and compare it to the corresponding HF TP shard/order, not TP1's placeholder norm output. Cleanup found no live Ray/trace/SGLang/gpu_guard/app processes and no GPU compute apps.

  Trace ownership correction 2026-06-15: found one more diagnostic bug in `_read_hidden_vector`. Fused `TELayerNormColumnParallelLinear` outputs can have shape `[full_sequence, batch, hidden_shard]` on every TP rank, while the previous heuristic treated any tensor with `tensor.size(0) * tp_size >= sequence_length` as a sequence-parallel local shard. That incorrectly made only one TP rank own the read position for full-sequence hidden-shard tensors. Fixed the classification order so `tensor.size(0) >= sequence_length` is treated as full sequence with `hidden_sharded=true`, and only shorter sequence-axis tensors are treated as sequence-parallel local shards. TDD evidence: the new `test_read_hidden_vector_handles_full_sequence_hidden_shards` failed before the fix with `vector is None`; after the fix, Docker targeted pytest passed for `test_read_hidden_vector_handles_sequence_parallel_local_shards`, `test_read_hidden_vector_handles_full_sequence_hidden_shards`, and `test_trace_candidates_with_causal_prefix_probe_shape_returns_layer_vectors` (`3 passed, 25 warnings in 15.24s`). Host `py_compile` passed for `slime/backends/megatron_utils/rb_candidate_scoring.py` and `tests/test_rb_candidate_scoring.py`. The older `iter29_trace1_fused_modules_cpu8` artifact should be read as pre-fix ownership metadata; next trace rerun should confirm both TP ranks own fused full-sequence output positions and then compare each hidden shard to the matching HF qkv/fc1 shard.

  Post-fix fused ownership trace 2026-06-15: reran the tiny critic-only Ray trace after the ownership fix, writing to `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_layerwise_trace/iter29_trace1_fused_modules_ownership_cpu8`. Configuration stayed TP=2, PP=1, CP=1, `--benchmark-positions-per-sample 1`, `--benchmark-topm 1`, `--trace-max-descriptors 1`, rollout dump `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rollout_dumps/rollout_0.pt`; Ray was started with `--num-cpus 8` to avoid excessive idle workers. The job succeeded; no actor training step was run. Summary: `num_candidate_descriptors_available=8`, `num_traces=2`, `seconds=1.7056`, selected group `{correct=4, group_index=12, num_samples=8}`, traced descriptor read index `4797`, token length `4798`, final value `0.330078125` on both TP ranks. Ownership result: sequence-parallel inputs and outer identity/attention/MLP outputs remain owned only by TP1 for this read position (`shard_start=2399`, `shard_end=4798`, `local_index=2398`), while fused `decoder.layers.0.self_attention.linear_qkv` outputs are full-sequence hidden shards on both TP ranks (`output_shape=[4798,1,3072]`, `owns_read_position=true`, `hidden_sharded=true`, `output_read_vector` length `3072`) and fused `decoder.layers.0.mlp.linear_fc1` outputs are also owned on both TP ranks (`output_shape=[4798,1,9728]`, `hidden_sharded=true`, `output_read_vector` length `9728`). Cleanup check found no live `rb_layerwise_trace.py`, Ray, SGLang scorer, `gpu_guard`, or `/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/app` processes, and docker `nvidia-smi --query-compute-apps` returned no compute apps. Next Phase 2 action: extend the HF comparison to pack/shard HF qkv and fc1 outputs in Megatron TP order, then compare against these fused output shards; served scoring remains disabled until that parity gate is explained.

  HF fused projection comparison 2026-06-15: extended `examples/critic/rb_hf_layerwise_compare.py` to capture HF `q_proj/k_proj/v_proj` and `gate_proj/up_proj`, pack them back into Megatron TP-local fused output order, and write `rb_hf_layerwise_compare_fused.jsonl`. TDD evidence: added tests for grouped qkv packing, fc1 candidate layouts, and fused compare row generation; the test file first failed with `ImportError: cannot import name 'compare_hf_fused_submodule_outputs'`, then passed after implementation (`Docker python3 -m pytest tests/test_rb_hf_layerwise_compare.py -q`: `7 passed in 3.70s`; host `py_compile` passed for the script and test). Runtime comparison output dir: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_hf_layerwise_compare/iter29_trace1_fused_modules_ownership_bf16`, using the post-fix Megatron trace above and the exported HF scorer `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/critic_hf_scorer_iter29` in bf16. Final value gap remains `Megatron=0.330078125`, `HF=0.34375`, `final_abs_error=0.013671875`. Fused projection parity is mostly good: `linear_qkv` grouped qkv layout matches within bf16 noise on both TP ranks (`tp0 max=0.00390625 mean=6.86e-05`; `tp1 max=0.00390625 mean=6.46e-05`). For `mlp.linear_fc1`, the correct Megatron local layout is `gate_up_sharded` (`tp0 max=0.0107421875 mean=0.0007563`; `tp1 max=0.00390625 mean=0.0006115`); the alternative `contiguous_global` layout is clearly wrong (`max≈1.44`, `mean≈0.067`). Interpretation: checkpoint conversion, value-head high-level mapping, qkv pack order, and fc1 TP-local pack order are no longer the leading suspects. The first unresolved gap is after fused qkv/fc1 boundaries, likely in attention internals (`q_norm/k_norm`, RoPE, attention kernel) or accumulated bf16 backend differences. Served scoring remains disabled because Phase 2 end-to-end parity still fails `atol=1e-2`; the next useful diagnostic is a layer0 attention-internal comparison rather than another SGLang request-layout run. Cleanup check found no live HF compare, trace, Ray, SGLang scorer, `gpu_guard`, or app processes, and no GPU compute apps.

  Q/K layernorm boundary trace 2026-06-15: inspected HF `Qwen3Attention.forward` and Megatron `SelfAttention.get_query_key_value_tensors`; both apply `q_proj/k_proj/v_proj -> q_norm/k_norm -> RoPE -> attention`. Extended the Megatron trace to include `self_attention.q_layernorm` and `self_attention.k_layernorm`, and extended `_read_hidden_vector` to read 4D `[seq,batch,heads,head_dim]` tensors at the response read position instead of flattening the whole tensor. TDD evidence: new tests `test_read_hidden_vector_handles_full_sequence_multihead_shards` and updated trace-submodule coverage first failed (`_read_hidden_vector` returned the flattened tensor and q/k layernorm rows were absent), then passed; Docker targeted pytest passed for the two RB candidate scoring tests (`2 passed, 25 warnings in 15.46s`), Docker HF compare tests passed after adding `pack_hf_head_norm_to_megatron_local` (`8 passed in 3.65s`), and host `py_compile` passed for the touched files. Critic-only trace output dir: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_layerwise_trace/iter29_trace1_qk_layernorm_cpu8`, TP=2/PP=1/CP=1, `trace_max_descriptors=1`, `seconds=1.6582`, no actor training step. Trace shapes: `q_layernorm` output `[4798,1,16,128]` per TP (`output_read_vector` length `2048`) and `k_layernorm` output `[4798,1,4,128]` per TP (`output_read_vector` length `512`), both owned on both TP ranks as full-sequence hidden/head shards. HF comparison output dir: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_hf_layerwise_compare/iter29_trace1_qk_layernorm_bf16`. Result: `linear_qkv` still matches at `max=0.00390625`, but q/k norm amplifies the difference: q_norm `tp0 max=0.03125 mean=0.0026587`, `tp1 max=0.0625 mean=0.0028895`; k_norm `tp0 max=0.125 mean=0.0026473`, `tp1 max=0.5 mean=0.0035309`. This narrows the first material internal mismatch to Q/K RMSNorm precision/semantics or head-shard normalization behavior, before RoPE/attention. Served scoring remains disabled; next useful diagnostic is to hand-compute HF/Megatron q_norm/k_norm from the already-matching qkv shards in fp32/bf16 to separate implementation precision from head-ordering. Cleanup check found no live HF compare, trace, Ray, SGLang scorer, `gpu_guard`, or app processes, and no GPU compute apps.

  Manual Q/K RMSNorm diagnostic 2026-06-15: added `unpack_megatron_qkv_local`, `manual_rmsnorm_heads_flat`, and `compare_manual_qk_norm_outputs` so the HF comparison can compute q/k RMSNorm directly from the Megatron `linear_qkv` output shard, using the exported HF `q_norm/k_norm` weights and eps. TDD evidence: tests for unpacking Megatron grouped qkv, per-head RMSNorm, manual q/k norm rows, and optional bf16 output mode first failed on missing helper/argument, then passed (`Docker python3 -m pytest tests/test_rb_hf_layerwise_compare.py -q`: `12 passed in 3.60s`; host `py_compile` passed). Runtime output dir: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_hf_layerwise_compare/iter29_trace1_qk_layernorm_manual_modes_bf16`; new file `rb_hf_layerwise_compare_manual_qk_norm.jsonl` contains fp32 and bf16 manual modes. Results from Megatron qkv input -> manual RMSNorm vs Megatron q/k layernorm: q_norm tp0 `fp32 max=0.01541 mean=0.001269`, `bf16 max=0.03125 mean=0.001306`; q_norm tp1 `fp32 max=0.02747 mean=0.001440`, `bf16 max=0.0625 mean=0.001386`; k_norm tp0 `fp32 max=0.42368 mean=0.003111`, `bf16 max=0.125 mean=0.001276`; k_norm tp1 `fp32 max=0.32274 mean=0.002772`, `bf16 max=0.5 mean=0.002368`. Interpretation: a simple HF-style fp32 RMSNorm or bf16-output RMSNorm over the already-matching Megatron qkv shard does **not** exactly reproduce Megatron TE `q_layernorm/k_layernorm`, especially for k_norm outliers. This points to TE RMSNorm implementation/precision or a subtler q/k head layout/normalization convention, not SGLang request layout, value head mapping, or qkv/fc1 checkpoint conversion. Phase 2 remains blocked; served scoring stays disabled until this boundary is explained or a deliberate tolerance decision is made. Cleanup found no live HF compare, trace, Ray, SGLang scorer, `gpu_guard`, or app processes, and no GPU compute apps.

  Plan B' gate revision 2026-06-15: per human decision, stop treating Megatron-vs-SGLang/HF parity as the engineering blocker for Plan B'. The cross-backend gap is likely caused by TE/HF/SGLang backend/kernel numeric differences, and the relevant production optimization question is whether SGLang's optimized served path matches a SGLang naive served baseline. The Megatron q/k norm diagnostics above are retained as evidence, but no further Megatron-vs-SGLang q/k norm debugging is required for the current Plan B' path.

  Current SGLang-native parity result 2026-06-15: deterministic SGLang mode is the accepted Phase 2 gate. On fixed descriptor set `32` positions / `128` candidates, output dir `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_sglang_cache_baseline/iter29_causal_prefix_probe_128_deterministic`, deterministic naive served `/v1/score` and deterministic grouped/cache served `/v1/score` match exactly: `single_item_candidate_compare max_abs_error=0.0 p99_abs_error=0.0 mean_abs_error=0.0 passes_gate=true`; `single_item_rb_compare max_abs_error=0.0 mean_abs_error=0.0 passes_gate=true`; `cache_candidate_compare max_abs_error=0.0 p99_abs_error=0.0 mean_abs_error=0.0 passes_gate=true`; `cache_rb_compare max_abs_error=0.0 mean_abs_error=0.0 passes_gate=true`. Phase 2 is therefore PASS under the revised SGLang-native oracle.

  Reproduction command:

  ```bash
  # terminal 1: scorer
  sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc 'cd /mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime && CUDA_VISIBLE_DEVICES=7 python3 -m sglang.launch_server --model-path /mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/critic_hf_scorer_iter29 --host 0.0.0.0 --port 30123 --dtype bfloat16 --context-length 8192 --mem-fraction-static 0.26 --max-running-requests 16 --trust-remote-code --skip-server-warmup --enable-deterministic-inference'

  # terminal 2: SGLang-native naive vs grouped baseline
  sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc 'cd /mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime && PYTHONPATH=. python3 examples/critic/rb_sglang_cache_baseline.py --endpoint http://127.0.0.1:30123 --rollout-dump /mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rollout_dumps/rollout_0.pt --benchmark-summary /mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_scoring_benchmark/causal_prefix_probe_128_smoke/rb_scoring_benchmark_summary.json --benchmark-values /mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_scoring_benchmark/causal_prefix_probe_128_smoke/rb_scoring_benchmark_values.jsonl --output-dir /mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_sglang_cache_baseline/iter29_causal_prefix_probe_128_deterministic --atol 0.001'
  ```

- [x] **B' Phase 3: Validate inference batching and prefix sharing.**
  - Batch candidates by trajectory / GRPO group so nested prefixes are submitted compactly while KV is hot.
  - Record throughput, latency, candidate count, and any available prefix-cache / KV-hit signal.
  - Assemble `V_RB` from served candidate values and compare against offline probe-derived `V_RB` on the same descriptors.
  - Gate: if parity fails, disable served backend; if speedup is absent, tune batching/KV budget before live work.

  Result 2026-06-15: PASS for the SGLang-native deterministic baseline on fixed descriptor set `32` positions / `128` candidates. The naive served path used `128` per-candidate `/v1/score` requests and took `58.5609s`; the optimized grouped/cache path used `32` grouped top-m `/v1/score` requests and took `8.4342s`, giving end-to-end `single_item_speedup=6.9433x` and `request_reduction=4.0x`. Isolating cache reuse with identical grouped request shape, `grouped_flush_seconds=9.2132`, `grouped_cache_seconds=8.4342`, so cache-only speedup is `1.0924x`. Candidate values and assembled RB values are exactly equal between deterministic naive, grouped flush, and grouped cache paths (`max_abs_error=0.0` for candidate and RB comparisons). Interpretation: in deterministic SGLang mode, Plan B' has a numerically exact served baseline and a material served-path speedup; most of the current win is grouped top-m scoring, with a smaller additional Radix/cache reuse gain on this descriptor set.

- [x] **B' Phase 4: Offline usage only.**
  - Produce an offline RB value / advantage-scale analysis for the fixed rollout data if requested.
  - Do not modify PPO training loop in this phase.

  Result 2026-06-15: no offline RB-advantage production run was requested after the SGLang-native Phase 2/3 gate passed, so no additional scoring job was launched. PPO/training-loop code was not modified in this phase. The reusable offline artifacts remain the deterministic SGLang-native candidate/RB comparison under `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_sglang_cache_baseline/iter29_causal_prefix_probe_128_deterministic`; a future offline analysis can consume those JSONL/summary files or rerun the documented deterministic command with a larger descriptor set.

- [ ] **B' Phase 5: Zero-error acceleration ceiling plan.**
  - Purpose: find the highest speedup available while preserving the current deterministic SGLang-native exactness (`candidate max_abs_error=0.0`, `RB max_abs_error=0.0`) against the naive served `/v1/score` baseline.
  - Workload correction 2026-06-15: the real RB experiment is **full response sequence top5**, not a sparse position probe. Every response position in each selected sampled sequence must score `topm=5` candidates from `rollout_topm_ids/logprobs`. The old fixed descriptor set `32` positions / `128` candidates is retained only as a smoke/debug baseline, not a performance conclusion.
  - Prior smoke baseline for reference: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_sglang_cache_baseline/iter29_causal_prefix_probe_128_deterministic`, fixed descriptor set `32` positions / `128` candidates, deterministic scorer, candidate-only `58.5609s -> 8.4342s` (`6.9433x`), cache-only `9.2132s -> 8.4342s` (`1.0924x`), and full candidate+base estimate `59.6752s -> 9.5485s` (`6.2497x`, using `base_seconds=1.1143`).
  - Hard invariant for every step below: do not accept a speedup if either candidate or assembled RB comparison has nonzero error. Non-deterministic fast mode is a separate accuracy/throughput tradeoff and is out of scope for this zero-error ceiling pass.

  Sequential implementation plan, not executed yet:

  0. **No-RB sampled-sequence value baselines.**
     - Add two no-RB baselines that score only real sampled trajectories, with no top-m candidate scoring and no RB assembly. Both baselines use the same selected rollout samples so their timings can be compared against RB candidate/base/full seconds.
     - **Baseline1: Megatron/slime per-token critic values.** Reuse the existing critic `forward_only` value path for the real rollout batch, because PPO training needs per-token values. Input shape is the real `tokens[:prompt_length + response_length]` span or the exact span used by the current critic value path. Output metrics: `baseline1_megatron_num_sequences`, `baseline1_megatron_num_tokens`, `baseline1_megatron_seconds`, `baseline1_megatron_tokens_per_second`, and any packed/THD batch shape metadata needed to reproduce the timing.
     - **Baseline2: SGLang served terminal-value proxy.** Use `/v1/score` with the same real sampled sequence prefix but LAST pooling only. This measures served scorer overhead for real trajectories, not PPO's per-token value cost. Output metrics: `baseline2_sglang_num_requests`, `baseline2_sglang_num_tokens`, `baseline2_sglang_seconds`, `baseline2_sglang_tokens_per_second`, deterministic serving flags, and cache mode.
     - Do not read `rollout_topm_ids` or expand by candidate tokens in either baseline. If a baseline needs response positions for filtering, it may read `response_length`, `tokens`, and `prompt_length` only.
     - Comparison table: report Baseline1 and Baseline2 side by side with RB candidate-only seconds, RB base seconds, and full RB seconds. This answers two different questions: Baseline1 estimates the ordinary PPO critic-value cost without RB; Baseline2 estimates the cheapest served-score proxy for real sampled trajectories.

  1. **Full-sequence top5 request construction.**
     - Extend `examples/critic/rb_sglang_cache_baseline.py` with a mode that builds records directly from rollout samples instead of `benchmark_values.jsonl`.
     - For each selected sample and every response index `0..response_length-1`, create exactly five candidate records from `rollout_topm_ids[response_index][:5]`; use `query=tokens[:prompt_length + response_index]` and `items=[[k1], ..., [k5]]`.
     - Request ordering default for full-sequence mode must be `(sample_index, response_index asc)` to keep prefixes hot in Radix cache.
     - The output summary must report `full_sequence=true`, `topm=5`, `num_response_positions`, `num_candidates`, `num_samples`, response length stats, and whether any positions had fewer than five candidates.
     - For developer smoke only, allow `--max-samples` and `--max-response-positions-per-sample`; any result using these limits must be labeled `is_smoke=true` and cannot be used as the full-sequence efficiency conclusion.

     Implementation 2026-06-15: added `build_full_sequence_topm_requests(...)` and `--mode full_sequence` to `examples/critic/rb_sglang_cache_baseline.py`. In full-sequence mode the script loads rollout samples directly, creates one grouped `/v1/score` request per `(sample_index,response_index)`, uses `query=tokens[:prompt_length + response_index]`, and takes `topm=5` candidates from `rollout_topm_ids`. Added smoke limit args `--max-samples` and `--max-response-positions-per-sample`; summary fields now include `mode`, `full_sequence`, `topm`, `is_smoke`, `num_positions`, `num_candidates`, `num_samples`, candidate-count min/max, and `positions_with_fewer_than_topm`. Also added Baseline2 served terminal-value proxy requests for real sampled sequences (`build_sampled_sequence_terminal_requests`) and summary fields `baseline2_sglang_*`. Verification: Docker `python3 -m pytest tests/test_rb_sglang_cache_baseline.py tests/test_rb_sglang_score_parity.py -q` passed (`11 passed, 2 warnings in 10.25s`); host `python3 -m py_compile examples/critic/rb_sglang_cache_baseline.py tests/test_rb_sglang_cache_baseline.py` exited 0. No GPU experiment has been run for this step yet.

     Smoke result 2026-06-15: ran deterministic SGLang full-sequence top5 smoke with `--max-samples 1 --max-response-positions-per-sample 128 --skip-naive --atol 0.0`, output dir `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_sglang_cache_baseline/fullseq_top5_smoke_s1_p128_skipnaive_deterministic_fix`. This is a labeled smoke (`is_smoke=true`), not the final efficiency conclusion. Workload: `num_positions=128`, `num_candidates=640`, `topm=5`, `positions_with_fewer_than_topm=0`, `request_reduction=5.0`. Zero-error gate: `cache_candidate_compare max_abs_error=0.0` over `640` values and `cache_rb_compare max_abs_error=0.0` over `128` positions. Timing: `grouped_flush_seconds=5.2946`, `grouped_cache_seconds=4.7881`, `base_seconds=4.2903`, `full_grouped_cache_seconds=9.0785`, `cache_speedup=1.1058`. Baseline2 terminal proxy for the same real sampled sequence: `baseline2_sglang_num_requests=1`, `baseline2_sglang_num_tokens=7336`, `baseline2_sglang_seconds=0.2030`, `baseline2_sglang_tokens_per_second=36135.8`. A summary bug found in the first smoke (`num_candidates=0` when `--skip-naive`) was fixed before this recorded run; verification after the fix: Docker `python3 -m pytest tests/test_rb_sglang_cache_baseline.py tests/test_rb_sglang_score_parity.py -q` passed (`12 passed, 2 warnings in 11.63s`) and host `py_compile` exited 0.

  2. **Measurement hygiene and full-RB timing.**
     - Extend `examples/critic/rb_sglang_cache_baseline.py` summary with explicit `full_naive_seconds = naive_seconds + base_seconds`, `full_grouped_cache_seconds = grouped_cache_seconds + base_seconds`, and `full_speedup = full_naive_seconds / full_grouped_cache_seconds`.
     - Add repeat support, e.g. `--repeat 3`, writing per-repeat JSONL plus median/min timing fields. Keep one scorer process warm across repeats.
     - Tests: add unit coverage that summary math reports candidate-only and full-RB speedups separately; no GPU needed.
     - First experiment after implementation: run a labeled full-sequence smoke with a tiny sample cap to verify the end-to-end path, then run the uncapped full-sequence top5 benchmark only after the smoke is exact.

  3. **Request ordering ceiling.**
     - Add request-order modes to the baseline client: `as_loaded`, `sample_position_asc`, and `sample_position_desc`.
     - Expected best zero-error mode is `sample_position_asc`: for each trajectory, submit increasing response positions so Radix cache can reuse growing prefixes while they are hot.
     - Gate: all order modes must compare exactly against deterministic naive rows; report candidate-only, cache-only, and full-RB timing. Keep the fastest exact mode as the new default.

  4. **HTTP/client overhead ceiling.**
     - Replace one-shot `requests.post(...)` calls with a persistent `requests.Session` path behind a flag, without changing request JSON shape.
     - Add an optional bounded-concurrency client mode only after the session mode passes exact parity. Start with deterministic-preserving conservative settings: concurrency `1,2,4`, same ordered request list, and no cache flush during grouped-cache timing.
     - Gate: if concurrency changes any candidate/RB value, disable that concurrency for zero-error mode. If it preserves exactness, record wall time and pick the fastest exact concurrency.

     Implementation/result 2026-06-15: added `--use-session` and `--concurrency` to `examples/critic/rb_sglang_cache_baseline.py`. `requests.Session` alone preserved zero error but did not materially improve the 128-position smoke (`full_grouped_cache_seconds=9.0592` vs `9.0785` without session), so TCP/session setup is not the main bottleneck. Bounded client concurrency preserved zero error and improved scheduler batching: on 256 positions / 1280 candidates / top5 with base reuse, `concurrency=4` gave `full_grouped_cache_seconds=11.8581`, `concurrency=8` gave `4.0163`, and `concurrency=16` gave `4.0020`. On 1024 positions / 5120 candidates / top5 with base reuse, `concurrency=16` gave `grouped_cache_seconds=31.7960`, `base_seconds=0.0352`, `full_grouped_cache_seconds=31.8312`, `cache_candidate_compare max_abs_error=0.0`, and `cache_rb_compare max_abs_error=0.0`. Interpretation: concurrency is necessary to keep SGLang's scheduler from seeing one tiny position request at a time, but GPU utilization remains limited because the workload is still one `/v1/score` request per response position.

  5. **Top-m amortization ceiling.**
     - Required production shape is `topm=5`. Optional sensitivity runs may compare `topm=1`, `topm=5`, and `topm=10` on the same full-sequence sample set using the rollout's stored top-10.
     - Report candidate throughput (`candidates/sec`), request count, and full-RB speedup. The request-reduction upper bound should scale roughly with `m`, but SGLang item-batch compute may become the bottleneck.
     - Gate: exact candidate/RB parity for every `topm`; the Phase 5 recommendation must include top5 because that is the requested RB experiment shape.

  6. **Base-value reuse ceiling.**
     - Add an accounting mode that checks whether `V(s_t)` can be reused from already scored sampled-token candidates at adjacent selected positions. Exact reuse is allowed only when `(sample_index, response_index - 1, sampled_token)` was scored in the same deterministic run and the key maps to the same token sequence ending at `s_t`.
     - Keep the current separate base request as fallback for all misses; never approximate missing base values.
     - Report base reuse hit rate, saved base requests, full-RB timing, and exact RB parity. This step targets the current `base_seconds=1.1143` tail, so expected absolute gain is bounded but useful for large position counts.

     Implementation/result 2026-06-15: added `--reuse-base-from-candidates`. On full-sequence top5 smoke with one sample and 1024 response positions, base reuse found `1023/1024` exact hits (`base_reuse_hit_rate=0.9990`) by reusing the previous position's scored sampled-token candidate as `V(s_t)`. Base requests dropped from `1024` to `1`; `base_seconds` dropped from `38.2795` to `0.0339`; `full_grouped_cache_seconds` dropped from `94.4860` to `56.7350` at concurrency 1. Zero-error gate remained true: candidate and RB `max_abs_error=0.0`.

  7. **Server capacity sweep under deterministic exactness.**
     - Sweep only deterministic-safe serving parameters: `--max-running-requests`, `--mem-fraction-static`, and client chunk size. Keep `--enable-deterministic-inference` fixed.
     - For each configuration, run the fastest exact client/order/topm settings from steps 1-5 and record max_total_num_tokens, OOM/hang status, candidate/RB parity, candidate-only speedup, cache-only speedup, and full-RB speedup.
     - Stop the sweep when two larger settings fail to improve median full-RB speed by at least `5%` or when memory pressure/OOM appears.

  8. **Ceiling report and recommendation.**
     - Write a compact table in this plan with the best exact configuration from each step: descriptor count, topm, requests, candidate seconds, base seconds, full seconds, speedups, and parity fields.
     - Declare the current zero-error acceleration ceiling as the fastest configuration with `candidate max_abs_error=0.0` and `RB max_abs_error=0.0`.
     - Do not change live training, weight sync, or advantage injection in this phase.

     Interim ceiling/status 2026-06-15: fastest exact single-scorer smoke was full-sequence top5, one sample, first 1024 positions, deterministic SGLang, `--skip-naive --use-session --reuse-base-from-candidates --concurrency 16`: `num_positions=1024`, `num_candidates=5120`, `grouped_cache_seconds=31.7960`, `base_seconds=0.0352`, `full_grouped_cache_seconds=31.8312`, `cache_candidate_compare max_abs_error=0.0`, `cache_rb_compare max_abs_error=0.0`. This was a large improvement over the no-reuse/no-concurrency full grouped-cache+base smoke (`94.4860s`), but GPU utilization stayed low because the workload still had one `/v1/score` request per response position.

     Bulk/block request experiments 2026-06-15: added `--bulk-full-prompts`, `--bulk-max-items-per-request`, `--block-suffix-prompts`, and `--block-size`. Both preserved deterministic exactness, but neither improved the 1024-position long-prefix workload. Bulk full prompts (`query=[]`, `items=[prefix_t+k]`) reduced request count to `80` for `5120` candidates but lost the explicit query-prefix shape and landed at `grouped_cache_seconds=32.3798`, `full_grouped_cache_seconds=32.4155`, `candidate/RB max_abs_error=0.0`. Block suffix prompts (`query=block_start_prefix`, item suffixes within block) reduced request count to `16` but landed at `grouped_cache_seconds=32.8197`, `full_grouped_cache_seconds=32.8565`, also with `candidate/RB max_abs_error=0.0`. Conclusion: on a single scorer, larger request packing does not beat the original grouped shape for full-sequence 1024-position top5; the bottleneck is not just HTTP request count.

     Multi-scorer capacity result 2026-06-15: added `--optimized-endpoints` to shard only the optimized candidate scoring path across multiple deterministic SGLang scorer services while keeping the exact grouped-flush baseline on one endpoint. Round-robin sharding preserved exactness. Four scorer endpoints on GPUs 4-7 produced `grouped_cache_seconds=5.8524`, `base_seconds=0.0373`, `full_grouped_cache_seconds=5.8897`, `cache_candidate_compare max_abs_error=0.0`, `cache_rb_compare max_abs_error=0.0` for the same 1024-position / 5120-candidate top5 workload. Eight scorer endpoints on GPUs 0-7 produced `grouped_cache_seconds=2.3646`, `base_seconds=0.0355`, `full_grouped_cache_seconds=2.4002`, with candidate and RB `max_abs_error=0.0`. Current recommendation: for the full-sequence top5 RB experiment, use the original grouped request shape plus base reuse, client concurrency 16, and one deterministic scorer per GPU; do not use bulk-full-prompt or block-suffix packing for this workload.

     Training-side cost measurement 2026-06-15: ran the requested 16-sample subset from `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rollout_dumps/rollout_0.pt`, using **all response positions** and `topm=5`. This subset has `16` sampled trajectories, `96,181` response positions, `480,905` RB candidates, `98,557` real sequence tokens, and response lengths `min=4237`, `mean=6011.3125`, `max=7168`.

     Baseline1, the PPO-relevant Megatron/slime critic `forward_only(get_values)` over the real sampled sequences, took `3.9425s` on 8 GPUs with `TP=2`, `PP=1`, `CP=1` (`24,396` response positions/s, `24,999` tokens/s). Output: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_training_cost/s16_naive_ppo_megatron_value/naive_ppo_value_cost_summary.json`. This is the baseline that estimates normal PPO per-token value cost without RB.

     Baseline2, the SGLang served terminal-value proxy over the same real sampled sequences, took `1.9280s` for `16` `/v1/score` requests and `98,557` tokens (`51,118` tokens/s). Output is embedded in `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_training_cost/s16_allresp_top5_8gpu_rb_extra/rb_sglang_cache_baseline_summary.json`. This is **not** the PPO per-token value baseline; it only measures served LAST-pooling overhead for the real trajectories.

     RB extra candidate scoring for the same 16-sample all-response top5 subset used 8 deterministic SGLang scorer endpoints, grouped top-m requests, client concurrency 16, base reuse, and skipped the slow grouped-flush/naive comparison baselines for runtime. It took `grouped_cache_seconds=932.2366s`, `base_seconds=5.9337s`, `full_grouped_cache_seconds=938.1703s`, with base reuse `95,896/96,181` hits (`0.9970`). Output: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_training_cost/s16_allresp_top5_8gpu_rb_extra/rb_sglang_cache_baseline_summary.json`.

     Training overhead conclusion from this subset: `rb_extra / naive_ppo_value = 938.1703 / 3.9425 = 237.96x`; total value-related time would be `3.9425 + 938.1703 = 942.1128s`, or `238.96x` the normal PPO value-forward cost. This makes the current full-token top5 implementation unacceptable as a live training add-on. The dominant issue is still the per-response-position `/v1/score` scheduling shape (`96,181` grouped requests), not the base-value tail. Future acceleration must change the inference job granularity or reduce selected positions; simply adding GPUs or HTTP concurrency is insufficient at all-token scale.

- [ ] **B' Optional Live Extension: add only after offline parity and batching pass.**
  - Add critic-to-scorer weight synchronization.
  - Add RB D2 advantage injection behind an on/off config.
  - Verify RB-off is elementwise identical to original PPO.
  - Run only <=10-step smoke; do not start a long training run.

  Status 2026-06-15: not started by design. The current deliverable is the offline/served scoring gate; live PPO integration still requires an explicit human go-ahead before changing weight-sync, advantage injection, or smoke-training paths.

## Files

- Create: `examples/critic/rb_candidate_scoring_optimization_plan.md`
  - This plan.
- Create: `examples/critic/rb_scoring_benchmark.py`
  - Offline benchmark entrypoint. Loads rollout, selects fixed high-entropy positions, runs oracle scorer and optimized scorer, writes report files.
- Create: `slime/backends/megatron_utils/rb_candidate_scoring.py`
  - Shared candidate selection, candidate descriptor building, oracle comparison helpers, and optimized scorer interface.
- Modify: `examples/critic/k_variance_probe.py`
  - Expose already-correct probe helpers without changing current CLI behavior.
- Modify: `slime/backends/megatron_utils/actor.py`
  - Add an optimized probe method only if the implementation needs a critic worker entrypoint. Do not change actor training or policy update code.
- Modify: `slime/ray/actor_group.py`
  - Add a Ray wrapper for optimized value probing only if `actor.py` needs it.
- Test: `tests/test_rb_candidate_scoring.py`
  - Unit tests for candidate descriptors, entropy selection, padding, and value comparison summaries.
- Test: `tests/test_critic_k_variance_probe.py`
  - Keep existing probe tests passing; add coverage only if extracting helpers changes imports.

## Fixed Definitions

Candidate value must use the corrected probe convention:

```python
# response position t, where response_tokens[t] is y_t
prefix = tokens[:prompt_length + t]
candidate_sequence = prefix + [candidate_token, next_token]
value = critic_forward(candidate_sequence).values[-2]
```

Alignment checks remain:

```python
base_value = full_trajectory_values[t]
sampled_candidate_value = full_trajectory_values[t + 1]
```

The optimized scorer must never read the prefix-last position. A position with exact `std_k == 0.0` across different candidate tokens is treated as a scorer bug unless the oracle also returns exact zero for the same candidates.

---

## Task 1: Extract a Stable Oracle Interface

**Files:**
- Modify: `examples/critic/k_variance_probe.py`
- Create: `tests/test_rb_candidate_scoring.py`

- [x] **Step 1: Add a candidate descriptor dataclass test**

Result 2026-06-13: Added `tests/test_rb_candidate_scoring.py` with entropy-position and `CandidateDescriptor` alignment tests.

Create `tests/test_rb_candidate_scoring.py` with:

```python
import math

from slime.backends.megatron_utils.rb_candidate_scoring import (
    CandidateDescriptor,
    select_entropy_positions,
)


def test_select_entropy_positions_uses_fixed_count_and_descending_entropy():
    topm_logprobs = [
        [math.log(0.90), math.log(0.05)],
        [math.log(0.30), math.log(0.25)],
        [math.log(0.60), math.log(0.20)],
    ]

    selected = select_entropy_positions(topm_logprobs, count=2)

    assert selected == [1, 2]


def test_candidate_descriptor_records_probe_alignment_indices():
    descriptor = CandidateDescriptor(
        sample_index=3,
        response_index=5,
        candidate_index=2,
        candidate_token_id=12345,
        next_token_id=678,
        base_value_index=5,
        sampled_value_index=6,
        is_sampled_token=False,
    )

    assert descriptor.base_value_index == descriptor.response_index
    assert descriptor.sampled_value_index == descriptor.response_index + 1
```

- [x] **Step 2: Run the failing test**

Run:

```bash
python3 -m pytest tests/test_rb_candidate_scoring.py -q
```

Expected: FAIL because `slime.backends.megatron_utils.rb_candidate_scoring` does not exist.

Result 2026-06-13: Host `python3 -m pytest ...` failed because pytest is not installed. Docker rerun failed as expected with `ModuleNotFoundError: No module named 'slime.backends.megatron_utils.rb_candidate_scoring'`.

- [x] **Step 3: Add the shared descriptor and entropy selector**

Create `slime/backends/megatron_utils/rb_candidate_scoring.py`:

```python
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class CandidateDescriptor:
    sample_index: int
    response_index: int
    candidate_index: int
    candidate_token_id: int
    next_token_id: int
    base_value_index: int
    sampled_value_index: int
    is_sampled_token: bool


def _entropy_from_logprobs(logprobs: Sequence[float]) -> float:
    probs = [math.exp(float(logprob)) for logprob in logprobs]
    mass = sum(probs)
    if mass <= 0.0:
        return 0.0
    return -sum(prob * math.log(max(prob, 1e-30)) for prob in probs)


def select_entropy_positions(topm_logprobs: Sequence[Sequence[float]], count: int) -> list[int]:
    scored = [
        (index, _entropy_from_logprobs(logprobs))
        for index, logprobs in enumerate(topm_logprobs)
        if len(logprobs) > 0
    ]
    scored.sort(key=lambda item: (-item[1], item[0]))
    return [index for index, _ in scored[:count]]
```

Result 2026-06-13: Created `slime/backends/megatron_utils/rb_candidate_scoring.py` with the minimal dataclass and entropy selector.

- [x] **Step 4: Run the test**

Run:

```bash
python3 -m pytest tests/test_rb_candidate_scoring.py -q
```

Expected: PASS.

Result 2026-06-13: Docker command passed: `2 passed, 25 warnings in 15.23s`.

- [x] **Step 5: Extract probe helpers without changing CLI output**

In `examples/critic/k_variance_probe.py`, expose the existing corrected candidate construction as importable functions. The functions must preserve `[prefix, k, next]` and `k`-position read semantics.

Add functions with these signatures near the existing probe candidate construction code:

```python
def build_probe_candidate_tokens(tokens: list[int], prompt_length: int, response_index: int, candidate_token: int) -> tuple[list[int], int]:
    next_token_index = prompt_length + response_index + 1
    if next_token_index >= len(tokens):
        raise ValueError("candidate probing requires a next token; terminal response positions are excluded")
    candidate_tokens = tokens[: prompt_length + response_index] + [candidate_token, tokens[next_token_index]]
    read_index = len(candidate_tokens) - 2
    return candidate_tokens, read_index
```

Result 2026-06-13: Added `build_probe_candidate_tokens(...)` to `examples/critic/k_variance_probe.py` and updated `_make_probe_samples` to call it. The helper returns the `k` read index as `len(candidate_tokens) - 2`.

- [x] **Step 6: Add a regression test for probe token construction**

Append to `tests/test_rb_candidate_scoring.py`:

```python
from examples.critic.k_variance_probe import build_probe_candidate_tokens


def test_build_probe_candidate_tokens_reads_candidate_position():
    tokens = [10, 11, 20, 21, 22, 23]
    candidate_tokens, read_index = build_probe_candidate_tokens(
        tokens=tokens,
        prompt_length=2,
        response_index=1,
        candidate_token=999,
    )

    assert candidate_tokens == [10, 11, 20, 999, 22]
    assert candidate_tokens[read_index] == 999
```

Result 2026-06-13: Added `test_build_probe_candidate_tokens_reads_candidate_position` to `tests/test_rb_candidate_scoring.py`.

- [x] **Step 7: Run regression tests**

Run:

```bash
python3 -m pytest tests/test_rb_candidate_scoring.py tests/test_critic_k_variance_probe.py -q
```

Expected: PASS.

Result 2026-06-13: Docker command passed: `10 passed, 25 warnings in 14.87s`.

- [x] **Step 8: Commit**

Run:

```bash
git add examples/critic/k_variance_probe.py slime/backends/megatron_utils/rb_candidate_scoring.py tests/test_rb_candidate_scoring.py tests/test_critic_k_variance_probe.py
git commit -m "test: expose rb probe oracle helpers"
```

Result 2026-06-13: Initial sandboxed commit failed because `.git/index.lock` could not be created on a read-only filesystem. Escalated commit succeeded: `cb7aa3ce test: expose rb probe oracle helpers`.

---

## Task 2: Build a Fixed Benchmark Batch

**Files:**
- Modify: `slime/backends/megatron_utils/rb_candidate_scoring.py`
- Test: `tests/test_rb_candidate_scoring.py`

- [x] **Step 1: Add tests for fixed candidate descriptor creation**

Append to `tests/test_rb_candidate_scoring.py`:

```python
from slime.backends.megatron_utils.rb_candidate_scoring import build_candidate_descriptors


def test_build_candidate_descriptors_skips_terminal_positions():
    sample = {
        "tokens": [1, 2, 10, 11, 12],
        "response_length": 3,
        "prompt_length": 2,
        "rollout_topm_ids": [[101, 102], [201, 202], [301, 302]],
        "rollout_topm_logprobs": [[-0.1, -2.0], [-1.0, -1.2], [-0.3, -1.5]],
    }

    descriptors = build_candidate_descriptors([sample], positions_per_sample=2, topm=2)

    assert [descriptor.response_index for descriptor in descriptors] == [1, 1, 0, 0]
    assert all(descriptor.response_index != 2 for descriptor in descriptors)
    assert [descriptor.candidate_token_id for descriptor in descriptors] == [201, 202, 101, 102]
```

Result 2026-06-13: Added `test_build_candidate_descriptors_skips_terminal_positions` to `tests/test_rb_candidate_scoring.py`.

- [x] **Step 2: Run the failing test**

Run:

```bash
python3 -m pytest tests/test_rb_candidate_scoring.py::test_build_candidate_descriptors_skips_terminal_positions -q
```

Expected: FAIL because `build_candidate_descriptors` does not exist.

Result 2026-06-13: Docker command failed as expected during collection with `ImportError: cannot import name 'build_candidate_descriptors'`.

- [x] **Step 3: Implement descriptor creation**

Add to `slime/backends/megatron_utils/rb_candidate_scoring.py`:

```python
def build_candidate_descriptors(
    samples: Sequence[dict],
    positions_per_sample: int,
    topm: int,
) -> list[CandidateDescriptor]:
    descriptors: list[CandidateDescriptor] = []
    for sample_index, sample in enumerate(samples):
        response_length = int(sample["response_length"])
        selected_positions = [
            position
            for position in select_entropy_positions(sample["rollout_topm_logprobs"], positions_per_sample + 1)
            if position < response_length - 1
        ][:positions_per_sample]

        sampled_tokens = sample["tokens"][sample["prompt_length"] : sample["prompt_length"] + response_length]
        for response_index in selected_positions:
            next_token_id = int(sampled_tokens[response_index + 1])
            sampled_token_id = int(sampled_tokens[response_index])
            for candidate_index, candidate_token_id in enumerate(sample["rollout_topm_ids"][response_index][:topm]):
                descriptors.append(
                    CandidateDescriptor(
                        sample_index=sample_index,
                        response_index=response_index,
                        candidate_index=candidate_index,
                        candidate_token_id=int(candidate_token_id),
                        next_token_id=next_token_id,
                        base_value_index=response_index,
                        sampled_value_index=response_index + 1,
                        is_sampled_token=int(candidate_token_id) == sampled_token_id,
                    )
                )
    return descriptors
```

Result 2026-06-13: Added `build_candidate_descriptors(...)`. Implementation derives `prompt_length` when absent, skips terminal response positions, and creates one descriptor per selected top-m token.

- [x] **Step 4: Run descriptor tests**

Run:

```bash
python3 -m pytest tests/test_rb_candidate_scoring.py -q
```

Expected: PASS.

Result 2026-06-13: Docker command passed: `4 passed, 25 warnings in 14.83s`.

- [x] **Step 5: Commit**

Run:

```bash
git add slime/backends/megatron_utils/rb_candidate_scoring.py tests/test_rb_candidate_scoring.py
git commit -m "feat: build fixed rb scoring benchmark descriptors"
```

Result 2026-06-13: Commit succeeded: `74c3068d feat: build fixed rb scoring benchmark descriptors`.

---

## Task 3: Add Oracle-vs-Optimized Comparison Utilities

**Files:**
- Modify: `slime/backends/megatron_utils/rb_candidate_scoring.py`
- Test: `tests/test_rb_candidate_scoring.py`

- [x] **Step 1: Add value comparison tests**

Append to `tests/test_rb_candidate_scoring.py`:

```python
from slime.backends.megatron_utils.rb_candidate_scoring import summarize_value_errors


def test_summarize_value_errors_reports_max_mean_and_p99():
    summary = summarize_value_errors(
        oracle_values=[1.0, 2.0, 3.0, 4.0],
        optimized_values=[1.001, 1.998, 3.003, 3.996],
    )

    assert round(summary["max_abs_error"], 6) == 0.004
    assert round(summary["mean_abs_error"], 6) == 0.0025
    assert summary["num_values"] == 4
    assert summary["passes_bf16_gate"] is True
```

Result 2026-06-13: Added `test_summarize_value_errors_reports_max_mean_and_p99` to `tests/test_rb_candidate_scoring.py`.

- [x] **Step 2: Run the failing test**

Run:

```bash
python3 -m pytest tests/test_rb_candidate_scoring.py::test_summarize_value_errors_reports_max_mean_and_p99 -q
```

Expected: FAIL because `summarize_value_errors` does not exist.

Result 2026-06-13: Docker command failed as expected during collection with `ImportError: cannot import name 'summarize_value_errors'`.

- [x] **Step 3: Implement summary helper**

Add to `slime/backends/megatron_utils/rb_candidate_scoring.py`:

```python
def summarize_value_errors(
    oracle_values: Sequence[float],
    optimized_values: Sequence[float],
    atol: float = 4e-3,
) -> dict[str, float | int | bool]:
    if len(oracle_values) != len(optimized_values):
        raise ValueError(f"value count mismatch: oracle={len(oracle_values)} optimized={len(optimized_values)}")
    if len(oracle_values) == 0:
        raise ValueError("cannot summarize an empty value set")

    errors = sorted(abs(float(left) - float(right)) for left, right in zip(oracle_values, optimized_values))
    p99_index = min(len(errors) - 1, int(math.ceil(len(errors) * 0.99)) - 1)
    return {
        "num_values": len(errors),
        "max_abs_error": max(errors),
        "mean_abs_error": sum(errors) / len(errors),
        "p99_abs_error": errors[p99_index],
        "passes_bf16_gate": max(errors) <= atol,
    }
```

Result 2026-06-13: Added `summarize_value_errors(...)` with count mismatch and empty-input validation, plus max/mean/p99 absolute error and bf16 gate output.

- [x] **Step 4: Run comparison tests**

Run:

```bash
python3 -m pytest tests/test_rb_candidate_scoring.py -q
```

Expected: PASS.

Result 2026-06-13: First docker run failed: `passes_bf16_gate` was false because the max error printed as `0.0040000000000000036`. Root cause was float representation at the exact `4e-3` boundary. After changing the comparison to `max_error <= atol + 1e-12`, docker command passed: `5 passed, 25 warnings in 15.17s`.

- [x] **Step 5: Commit**

Run:

```bash
git add slime/backends/megatron_utils/rb_candidate_scoring.py tests/test_rb_candidate_scoring.py
git commit -m "test: add rb scorer value comparison gates"
```

Result 2026-06-13: Commit succeeded: `7c12c1fa test: add rb scorer value comparison gates`.

---

## Task 4: Route Gate for Arbitrary Mask Feasibility

**Files:**
- Create: `examples/critic/rb_scoring_benchmark.py`
- Modify: `examples/critic/rb_candidate_scoring_report.md`

- [x] **Step 1: Record CP values from launch scripts**

Run:

```bash
rg -n -- '--context-parallel-size|CONTEXT_PARALLEL|CP_SIZE' examples/critic examples -S
```

Expected: output identifies whether Qwen3-4B/8B critic scripts use CP=1 or a larger value.

Result 2026-06-13: Original command order treated `-S` as a path and exited 2, but showed useful matches. Clean rerun with `rg -n -S -- ... examples/critic examples` exited 0. Critic Qwen3-4B scripts all use CP=1: `run-qwen3-4B-critic-warmup.sh:96`, `run-qwen3-4B-kvariance-probe.sh:76`, and `run-qwen3-4B-rollout-dump.sh:98`.

- [x] **Step 2: Inspect Megatron/TE arbitrary mask support inside the container**

Run inside the same docker image used for slime experiments:

```bash
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc 'python3 - <<PY
import inspect
from megatron.core.transformer.enums import AttnMaskType
print("AttnMaskType members:", list(AttnMaskType))
PY'
```

Expected: `arbitrary` appears in `AttnMaskType` if Path A may be possible.

Result 2026-06-13: Docker command exited 0. `AttnMaskType` members include `<AttnMaskType.arbitrary: 5>` and `has arbitrary: True`.

- [x] **Step 3: Locate the TE attention forward signature**

Run:

```bash
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc 'python3 - <<PY
import inspect
import megatron
print(megatron.__file__)
PY'
```

Then inspect the installed Megatron files reported by the command:

```bash
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc 'python3 - <<PY
import pathlib, megatron
root = pathlib.Path(megatron.__file__).resolve().parents[1]
for path in root.rglob("transformer_engine.py"):
    print(path)
for path in root.rglob("gpt_layer_specs.py"):
    print(path)
PY'
```

Expected: file paths for `transformer_engine.py` and `gpt_layer_specs.py`.

Result 2026-06-13: `megatron.__file__` is `None` because Megatron is installed as a namespace/editable package. Located files via module imports instead: `/root/Megatron-LM/megatron/core/extensions/transformer_engine.py` and `/root/Megatron-LM/megatron/core/models/gpt/gpt_layer_specs.py`. `TEDotProductAttention.forward` accepts `attention_mask: Optional[Tensor]` and passes it to TE `super().forward(...)` with `attn_mask_type=attn_mask_type.name`. TE `DotProductAttention.forward` signature accepts `attention_mask` and `attn_mask_type`; docstring says arbitrary masks must broadcast to `[batch_size, num_heads, max_seqlen_q, max_seqlen_kv]`. Minimal CUDA test with direct TE `DotProductAttention(attn_mask_type="arbitrary")` succeeded: output shape `(3, 1, 8)`, `max_diff=2.8125` between unmasked and masked arbitrary-mask runs, `mask_effective=True`.

- [x] **Step 4: Write route decision to report**

Create or update `examples/critic/rb_candidate_scoring_report.md` with:

```markdown
# RB Candidate Scoring Optimization Report

## Route Gate

- Context parallel size:
- `AttnMaskType.arbitrary` available:
- TE attention accepts custom mask without bypass:
- Decision: `PATH_A_TREE_MASK` or `PATH_B_SGLANG_CRITIC`
```

Result 2026-06-13: Created `examples/critic/rb_candidate_scoring_report.md`. Route decision is `PATH_A_TREE_MASK` because CP=1 and direct TE arbitrary-mask CUDA test showed `mask_effective=True`.

- [x] **Step 5: Commit route report**

Run:

```bash
git add examples/critic/rb_candidate_scoring_report.md
git commit -m "docs: record rb scoring optimization route gate"
```

Result 2026-06-13: Commit succeeded: `d0151774 docs: record rb scoring optimization route gate`.

---

## Task 5A: Implement Path A Tree-Mask Scorer

Status 2026-06-15: **disabled / fallback only**. This task was executed far enough to establish that the TE arbitrary/tree-mask path is not numerically equivalent to the probe oracle in the current environment. Do not continue this task unless a human explicitly reopens Plan A. The active mainline is now Plan B' inference-service scoring above.

Historical condition: only execute this task if Task 4 decides `PATH_A_TREE_MASK`.

**Files:**
- Modify: `slime/backends/megatron_utils/rb_candidate_scoring.py`
- Modify: `slime/backends/megatron_utils/actor.py`
- Modify: `slime/ray/actor_group.py`
- Test: `tests/test_rb_candidate_scoring.py`

- [x] **Step 1: Add a scorer interface**

Add to `slime/backends/megatron_utils/rb_candidate_scoring.py`:

```python
from typing import Protocol


class CandidateValueScorer(Protocol):
    name: str

    def score(self, rollout_data, descriptors: Sequence[CandidateDescriptor]) -> list[float]:
        ...
```

Result 2026-06-13: Added `CandidateValueScorer` Protocol to `slime/backends/megatron_utils/rb_candidate_scoring.py`.

- [x] **Step 2: Add a tree-mask scorer shell**

Add to `slime/backends/megatron_utils/rb_candidate_scoring.py`:

```python
class TreeMaskCandidateValueScorer(CandidateValueScorer):
    name = "tree_mask"

    def __init__(self, model, tokenizer, args):
        self.model = model
        self.tokenizer = tokenizer
        self.args = args

    def score(self, rollout_data, descriptors: Sequence[CandidateDescriptor]) -> list[float]:
        return score_candidates_with_tree_mask(self.model, rollout_data, descriptors, self.args)
```

Result 2026-06-13: Added `TreeMaskCandidateValueScorer(CandidateValueScorer)` shell. It is not wired into runtime yet; `score(...)` delegates to `score_candidates_with_tree_mask`, which is the next implementation step.

- [x] **Step 3: Implement tree-mask packing**

Implement `score_candidates_with_tree_mask` so that each original sequence is augmented with candidate tokens and custom attention mask. The implementation must call the normal critic forward path and must not hand-roll transformer layers.

```python
def score_candidates_with_tree_mask(model, rollout_data, descriptors: Sequence[CandidateDescriptor], args) -> list[float]:
    packed_tokens, position_ids, attention_mask, read_indices = build_tree_mask_inputs(rollout_data, descriptors, args)
    values = critic_forward_values(model, packed_tokens, position_ids, attention_mask, args)
    return [float(values[index]) for index in read_indices]
```

Add the helper functions used above in the same file:

```python
def build_tree_mask_inputs(rollout_data, descriptors: Sequence[CandidateDescriptor], args):
    # Construct packed tokens, logical position ids, an arbitrary attention mask, and value read indices.
    # Mask invariant:
    # - real tokens attend exactly as the original causal sequence;
    # - candidate token at response position t attends to original tokens <= prompt_length + t and itself;
    # - real tokens do not attend to candidate tokens;
    # - candidate tokens at the same response position do not attend to each other.
    ...


def critic_forward_values(model, packed_tokens, position_ids, attention_mask, args):
    # Use the same Megatron critic forward/value-head path as `probe_values`.
    ...
```

Result 2026-06-13: Implemented `build_tree_mask_inputs(...)`, `critic_forward_values(...)`, and `score_candidates_with_tree_mask(...)`. Added tests for mask construction and fake-model scorer flow. The builder appends candidate tokens to the original sequence, assigns candidate `position_ids` to `prompt_length + response_index`, masks candidate attention to `prefix+self`, masks real tokens away from candidate tokens, and returns flat candidate read indices. `critic_forward_values` calls the normal model forward with `packed_seq_params=None`, supplied `position_ids`, supplied arbitrary `attention_mask`, and temporarily switches modules with `attn_mask_type` to `AttnMaskType.arbitrary`, restoring them afterward. Regression command passed: `14 passed, 25 warnings in 15.17s`. Real-critic oracle comparison is still pending Task 5A Step 5 / Task 6.

Update 2026-06-13: Real-critic smoke exposed three implementation details:

- `--attention-backend flash` disables the TE fallback kernels needed by arbitrary masks. `_temporary_attention_mask_type(...)` now temporarily sets `NVTE_FUSED_ATTN=1` and `NVTE_UNFUSED_ATTN=1`, and restores the caller environment afterward.
- Qwen3/GPT RoPE ignores ordinary `position_ids` for `position_embedding_type="rope"` and builds RoPE from physical sequence length. Appended candidates therefore got wrong physical RoPE positions. Added a custom logical RoPE forward path that gathers RoPE by supplied logical `position_ids`.
- TE fused RoPE does not accept batch-specific RoPE tensors with batch dimension > 1. The scorer now runs one tree-mask forward per original sample and truncates each trunk to the largest selected candidate prefix before appending candidates. This keeps full-token per-sample candidate acceleration while avoiding irrelevant suffix tokens.

Verification after these changes: `python3 -m pytest tests/test_rb_candidate_scoring.py tests/test_critic_k_variance_probe.py -q` inside docker reports `16 passed, 25 warnings`; `python3 -m py_compile` for the scorer and benchmark exits 0.

- [x] **Step 4: Add optimized Ray entrypoint if needed**

If the current worker API cannot call the scorer directly, add to `slime/backends/megatron_utils/actor.py`:

```python
def optimized_probe_values(self, rollout_data_ref: Box):
    rollout_data = ray.get(rollout_data_ref)
    descriptors = build_candidate_descriptors(
        rollout_data,
        positions_per_sample=self.args.rb_positions_per_sample,
        topm=self.args.rb_candidate_topm,
    )
    scorer = TreeMaskCandidateValueScorer(self.model, self.tokenizer, self.args)
    return scorer.score(rollout_data, descriptors)
```

And add to `slime/ray/actor_group.py`:

```python
def async_optimized_probe_values(self, rollout_data_ref):
    return [actor.optimized_probe_values.remote(rollout_data_ref) for actor in self._actor_handlers]
```

Result 2026-06-13: Added `rollout_batch_to_samples(...)`, `MegatronTrainRayActor.optimized_probe_values(...)`, and `RayTrainGroup.async_optimized_probe_values(...)`. The actor method derives descriptors from rollout top-m fields, runs `TreeMaskCandidateValueScorer` on pipeline-last stage, and returns descriptor metadata plus candidate values. Verification passed: `python3 -m pytest tests/test_rb_candidate_scoring.py tests/test_critic_k_variance_probe.py -q` reported `15 passed, 25 warnings in 15.20s`; `py_compile` for `rb_candidate_scoring.py`, `actor.py`, and `actor_group.py` exited 0.

- [ ] **Step 5: Compare tree-mask values against oracle**

Run the benchmark from Task 6 with backend `tree_mask`.

Expected:

```text
passes_bf16_gate: true
max_abs_error <= 0.004
std_guard_passed: true
```

Result 2026-06-13: **FAIL, not committed as a passing optimized scorer.** Three 8-GPU Qwen3-4B smoke benchmarks were run against the existing probe oracle on rollout dump `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rollout_dumps/rollout_0.pt`, selected group `12` with `4/8` correct, `positions_per_sample=1`, `topm=2`, `num_candidates=16`.

- Original batch=8 tree-mask with physical RoPE fixed to logical RoPE: `oracle_seconds=2.3081`, `optimized_seconds=1.4840`, `speedup=1.56x`, `max_abs_error=0.0234375`, `mean_abs_error=0.0084009`, `passes_bf16_gate=false`.
- Per-sample tree-mask preserving single-sample fused RoPE shape: `oracle_seconds=2.2858`, `optimized_seconds=2.0484`, `speedup=1.12x`, `max_abs_error=0.017578125`, `mean_abs_error=0.0078726`, `passes_bf16_gate=false`.
- Per-sample tree-mask with trunk truncated to the largest selected candidate prefix: `oracle_seconds=2.2565`, `optimized_seconds=1.0476`, `speedup=2.15x`, `max_abs_error=0.015625`, `mean_abs_error=0.0060663`, `passes_bf16_gate=false`.
- Per-sample truncated tree-mask with an explicit candidate `next_token` appended after each candidate, matching the oracle token shape `[prefix,k,next]` while still reading the `k` position: `oracle_seconds=2.2751`, `optimized_seconds=1.1997`, `speedup=1.90x`, `max_abs_error=0.0227203`, `mean_abs_error=0.0079203`, `passes_bf16_gate=false`. This falsifies the hypothesis that the residual came from scoring terminal candidate tokens without the oracle's trailing next token; the default scorer was returned to the lower-error trunk-only variant.
- Diagnostic `arbitrary_probe` backend, which scores each candidate independently as the exact oracle token shape `[prefix,k,next]` but routes through the same arbitrary/non-packed forward helper instead of slime's packed `forward_only`: `oracle_seconds=2.2336`, `optimized_seconds=0.9758`, `speedup=2.29x`, `max_abs_error=0.015625`, `mean_abs_error=0.0060663`, `passes_bf16_gate=false`. This matches the truncated tree-mask error profile, so the current blocker is not candidate packing/tree-mask visibility. The mismatch is between the arbitrary/non-packed critic forward helper and the packed causal probe oracle.
- Diagnostic `arbitrary_probe` with candidate read-position-only `loss_mask` instead of all-ones `loss_mask`: `oracle_seconds=2.3128`, `optimized_seconds=0.9669`, `speedup=2.39x`, `max_abs_error=0.015625`, `mean_abs_error=0.0060663`, `passes_bf16_gate=false`. No numerical movement, so `loss_mask` is not the source of the oracle mismatch.
- Diagnostic `arbitrary_probe` with contiguous position ids routed through normal model forward instead of the hand-written logical-RoPE helper: `oracle_seconds=2.3252`, `optimized_seconds=0.9909`, `speedup=2.35x`, `max_abs_error=0.015625`, `mean_abs_error=0.0060663`, `passes_bf16_gate=false`. No numerical movement, so the hand-written logical-RoPE helper is not the source for ordinary `[prefix,k,next]` probe-shaped sequences.
- Diagnostic `causal_probe` backend, which scores each candidate independently as `[prefix,k,next]` with normal causal model forward (`position_ids=None`, `attention_mask=None`, `packed_seq_params=None`) and no arbitrary mask: `oracle_seconds=2.3664`, `optimized_seconds=0.6987`, `speedup=3.39x`, `max_abs_error=0.0001221`, `mean_abs_error=0.00000763`, `passes_bf16_gate=true`. This isolates the mismatch to the arbitrary attention-mask path rather than non-packed BSHD-shaped candidate forward in general. `causal_probe` is now the first numerically valid optimized backend; tree-mask remains disabled as a correctness failure.
- Expanded `causal_probe` benchmark with `positions_per_sample=4`, `topm=4`, `num_candidates=128`: `oracle_seconds=4.3912`, `optimized_seconds=4.2275`, `speedup=1.04x`, `max_abs_error=0.0001221`, `mean_abs_error=0.00000095`, `passes_bf16_gate=true`. This confirms `causal_probe` is a correct fallback at larger candidate count, but its speed advantage shrinks once oracle packing amortizes overhead.
- Diagnostic `causal_mask_probe` backend added 2026-06-15, which scores exact `[prefix,k,next]` sequences with explicit causal `attention_mask` and `AttnMaskType.causal`. Initial run with the shared mask-type helper forced `window_size=(-1,-1)` and emitted a TE warning that causal masks expect `window_size=(-1,0)`: `oracle_seconds=2.7279`, `optimized_seconds=2.5451`, `speedup=1.07x`, `max_abs_error=0.017578125`, `mean_abs_error=0.0063639`, `passes_bf16_gate=false`, `std_guard_passed=true`.
- After fixing the diagnostic helper so `causal_mask_probe` uses `window_size=(-1,0)`, reran the same 16-candidate smoke: `oracle_seconds=2.8127`, `optimized_seconds=1.4780`, `speedup=1.90x`, `max_abs_error=0.017578125`, `p99_abs_error=0.017578125`, `mean_abs_error=0.0063639`, `passes_bf16_gate=false`, `std_guard_passed=true`. The warning disappeared but the error did not move, so the blocker is not the causal diagnostic window size. Current narrowed hypothesis: any explicit attention-mask path (even causal, exact token shape) differs from the packed causal oracle; the successful path remains only `attention_mask=None` causal forward.

The residual is stable and no longer looks like off-by-one or key alignment: `alignment_max_abs_error=0.0`, and the mismatch appears on both sampled and non-sampled candidates. Current blocker: arbitrary-mask/non-packed tree-mask path still differs numerically from the packed causal probe oracle above the required `4e-3` gate. Do not proceed to full benchmark or training integration until this is resolved or the tolerance/backend decision is changed.

Update 2026-06-15: Re-checked the persisted summary files instead of re-running the GPU job. The best tree-mask evidence is still `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_scoring_benchmark/tree_mask_truncated_smoke/rb_scoring_benchmark_summary.json`: `num_candidates=16`, `oracle_seconds=2.2565`, `optimized_seconds=1.0476`, `speedup=2.1540`, `max_abs_error=0.015625`, `p99_abs_error=0.015625`, `mean_abs_error=0.0060663`, `passes_bf16_gate=false`, `alignment_max_abs_error=0.0`. The tree-mask todo remains failed, not complete.

- [x] **Step 6: Commit**

Run:

```bash
git add slime/backends/megatron_utils/rb_candidate_scoring.py slime/backends/megatron_utils/actor.py slime/ray/actor_group.py
git commit -m "feat: add tree-mask rb candidate scorer"
```

Result 2026-06-13: Did not commit tree-mask as a passing scorer because it fails the oracle gate. Committed the benchmark, diagnostics, and valid `causal_probe` fallback instead: `f7ec97de feat: add rb scoring benchmark fallback`.

---

## Task 5B: Implement Path B SGLang Critic Scorer

Status 2026-06-15: superseded by the revised Plan B' mainline above. The draft HTTP scorer shell below is historical and too thin for the current route because Phase 2 parity must first prove checkpoint conversion, value-head mapping, and LAST pooling semantics against the probe oracle.

Historical condition: only execute this task if Task 4 decides `PATH_B_SGLANG_CRITIC`.

**Files:**
- Modify: `slime/backends/megatron_utils/rb_candidate_scoring.py`
- Create: `examples/critic/scripts/run-rb-sglang-critic-score.sh`

- [ ] **Step 1: Add SGLang scorer shell**

Add to `slime/backends/megatron_utils/rb_candidate_scoring.py`:

```python
class SGLangCandidateValueScorer(CandidateValueScorer):
    name = "sglang"

    def __init__(self, endpoint: str):
        self.endpoint = endpoint.rstrip("/")

    def score(self, rollout_data, descriptors: Sequence[CandidateDescriptor]) -> list[float]:
        return score_candidates_with_sglang(self.endpoint, rollout_data, descriptors)
```

- [ ] **Step 2: Implement HTTP score call**

Add:

```python
def score_candidates_with_sglang(endpoint: str, rollout_data, descriptors: Sequence[CandidateDescriptor]) -> list[float]:
    import requests

    payload = {
        "sequences": [
            {
                "sample_index": descriptor.sample_index,
                "response_index": descriptor.response_index,
                "candidate_token_id": descriptor.candidate_token_id,
            }
            for descriptor in descriptors
        ]
    }
    response = requests.post(f"{endpoint}/v1/score", json=payload, timeout=300)
    response.raise_for_status()
    values = response.json()["values"]
    return [float(value) for value in values]
```

The final implementation must score `prefix_t oplus k` with LAST pooling equivalent to the probe `k`-position value. If the live SGLang score schema differs from this draft, update both the request builder and the benchmark test in the same commit.

- [ ] **Step 3: Add launch script**

Create `examples/critic/scripts/run-rb-sglang-critic-score.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${MODEL_PATH:?set MODEL_PATH to converted critic checkpoint}"
PORT="${PORT:-30080}"

python3 -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --port "${PORT}" \
  --trust-remote-code
```

- [ ] **Step 4: Compare served values against oracle**

Run benchmark with backend `sglang`.

Expected:

```text
max_abs_error <= 0.01
mean_abs_error is reported
std_guard_passed: true
```

If `max_abs_error > 0.01`, leave backend disabled and record the mismatch in `examples/critic/rb_candidate_scoring_report.md`.

- [ ] **Step 5: Commit**

Run:

```bash
git add slime/backends/megatron_utils/rb_candidate_scoring.py examples/critic/scripts/run-rb-sglang-critic-score.sh examples/critic/rb_candidate_scoring_report.md
git commit -m "feat: add sglang rb candidate scorer path"
```

---

## Task 6: Benchmark Harness

**Files:**
- Create: `examples/critic/rb_scoring_benchmark.py`
- Modify: `examples/critic/rb_candidate_scoring_report.md`

- [x] **Step 1: Create benchmark CLI**

Create `examples/critic/rb_scoring_benchmark.py`:

```python
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from slime.backends.megatron_utils.rb_candidate_scoring import (
    build_candidate_descriptors,
    summarize_value_errors,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare optimized RB candidate scoring against the k-variance probe oracle.")
    parser.add_argument("--rollout-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--positions-per-sample", type=int, default=64)
    parser.add_argument("--topm", type=int, default=10)
    parser.add_argument("--backend", choices=["tree_mask", "sglang"], required=True)
    parser.add_argument("--atol", type=float, default=4e-3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rollout_data = torch_load_rollout(args.rollout_path)
    descriptors = build_candidate_descriptors(rollout_data, args.positions_per_sample, args.topm)

    oracle_start = time.perf_counter()
    oracle_values = run_probe_oracle(rollout_data, descriptors)
    oracle_seconds = time.perf_counter() - oracle_start

    optimized_start = time.perf_counter()
    optimized_values = run_optimized_backend(args.backend, rollout_data, descriptors)
    optimized_seconds = time.perf_counter() - optimized_start

    error_summary = summarize_value_errors(oracle_values, optimized_values, atol=args.atol)
    result = {
        **error_summary,
        "backend": args.backend,
        "num_candidates": len(descriptors),
        "oracle_seconds": oracle_seconds,
        "optimized_seconds": optimized_seconds,
        "speedup": oracle_seconds / optimized_seconds if optimized_seconds > 0 else None,
    }
    (output_dir / "rb_scoring_benchmark_summary.json").write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
```

Add the three helper functions referenced by `main()` in the same file:

```python
def torch_load_rollout(path: str):
    import torch

    data = torch.load(path, map_location="cpu")
    if isinstance(data, dict) and "samples" in data:
        return data["samples"]
    if isinstance(data, list):
        return data
    raise ValueError(f"unsupported rollout format at {path}: {type(data)!r}")


def run_probe_oracle(rollout_data, descriptors):
    from examples.critic.k_variance_probe import score_descriptors_with_probe_oracle

    return score_descriptors_with_probe_oracle(rollout_data, descriptors)


def run_optimized_backend(backend: str, rollout_data, descriptors):
    from slime.backends.megatron_utils.rb_candidate_scoring import get_candidate_value_scorer

    scorer = get_candidate_value_scorer(backend)
    return scorer.score(rollout_data, descriptors)
```

Result 2026-06-13: Created `examples/critic/rb_scoring_benchmark.py` as a Ray/Megatron benchmark that reuses the k-variance probe oracle (`async_probe_values`) and compares it against `async_optimized_probe_values`. It writes `rb_scoring_benchmark_summary.json` and `rb_scoring_benchmark_values.jsonl` for per-candidate debugging.

- [x] **Step 2: Run syntax check**

Run:

```bash
python3 -m py_compile examples/critic/rb_scoring_benchmark.py slime/backends/megatron_utils/rb_candidate_scoring.py
```

Expected: PASS.

Result 2026-06-13: PASS for `python3 -m py_compile examples/critic/rb_scoring_benchmark.py slime/backends/megatron_utils/rb_candidate_scoring.py`.

- [x] **Step 3: Run small benchmark**

Run inside docker with an existing rollout dump:

```bash
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc 'cd /mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime && python3 examples/critic/rb_scoring_benchmark.py --rollout-path /mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/rollout_0.pt --output-dir /mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/rb_scoring_benchmark --positions-per-sample 8 --topm 10 --backend tree_mask'
```

Expected:

```text
"passes_bf16_gate": true
"speedup": value greater than 1.0 for a useful optimized scorer
```

Result 2026-06-13: Small benchmark runs end-to-end and reports speedup, but verdict is FAIL because the optimized tree-mask scorer does not meet the oracle tolerance. Best current run (`tree_mask_truncated_smoke`) reports `speedup=2.15x`, `max_abs_error=0.015625`, `mean_abs_error=0.0060663`, `passes_bf16_gate=false`.

- [ ] **Step 4: Run full benchmark**

Run with several hundred positions:

```bash
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc 'cd /mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime && python3 examples/critic/rb_scoring_benchmark.py --rollout-path /mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/rollout_0.pt --output-dir /mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/rb_scoring_benchmark_full --positions-per-sample 64 --topm 10 --backend tree_mask'
```

Expected:

```text
max_abs_error <= 0.004
p99_abs_error <= 0.004
speedup is reported
```

Status 2026-06-13: Not run. The small benchmark has not passed the oracle gate, so scaling to the full benchmark would only spend more GPU time confirming the same blocker.

Update 2026-06-15: Still not run for `tree_mask`. Before launching any new GPU job, the container process check showed only historical `<defunct>` Ray/SGLang processes, but the benchmark wrapper intentionally runs `pkill ray/sglang/python`; because the small tree-mask gate is already a deterministic FAIL, no full tree-mask job was started. The largest passing persisted run is the `causal_probe` fallback at `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_scoring_benchmark/causal_probe_128_smoke/rb_scoring_benchmark_summary.json`: `num_candidates=128`, `oracle_seconds=4.3912`, `optimized_seconds=4.2275`, `speedup=1.0387`, `max_abs_error=0.0001221`, `p99_abs_error=0.0`, `mean_abs_error=9.5367e-07`, `passes_bf16_gate=true`, `alignment_max_abs_error=0.0`. This is a correctness fallback, not the required full-token/tree-mask speedup.

- [x] **Step 5: Update report**

Append to `examples/critic/rb_candidate_scoring_report.md`:

```markdown
## Benchmark

- Backend:
- Rollout path:
- Positions per sample:
- Top-m:
- Number of candidate values:
- Oracle seconds:
- Optimized seconds:
- Speedup:
- Max abs error:
- P99 abs error:
- Mean abs error:
- Verdict: `PASS` or `FAIL`
```

Result 2026-06-13: Updated this plan with the benchmark evidence and blocker. The standalone route report still records `PATH_A_TREE_MASK`; final PASS report is intentionally not written because the backend has not passed the numerical gate.

Update 2026-06-15: Added explicit `std_k` guard reporting to the benchmark summary via `summarize_std_guard(...)`. New unit coverage first failed with `ImportError: cannot import name 'summarize_std_guard'`, then passed after adding the helper. Full regression now reports `19 passed, 25 warnings in 13.74s`; py_compile for `examples/critic/rb_scoring_benchmark.py`, `slime/backends/megatron_utils/rb_candidate_scoring.py`, `slime/backends/megatron_utils/actor.py`, and `slime/ray/actor_group.py` exited 0.

Update 2026-06-15: Added `causal_mask_probe` as a diagnostic benchmark backend and kept it disabled by default. TDD evidence: the new test first failed with `ImportError: cannot import name 'score_candidates_with_causal_mask_probe_shape'`; after implementation it passed. A follow-up test forced the diagnostic path to use causal-compatible `window_size=(-1,0)`; it first failed with observed `(-1,-1)`, then passed after `_temporary_attention_mask_type(...)` learned an optional `window_size` argument. Full regression after the diagnostic backend reports `20 passed, 25 warnings in 12.65s`; py_compile for `examples/critic/rb_scoring_benchmark.py`, `slime/backends/megatron_utils/rb_candidate_scoring.py`, and `slime/backends/megatron_utils/actor.py` exited 0.

Update 2026-06-15: Added `position_probe` as a diagnostic backend to separate explicit `position_ids` from explicit `attention_mask`. TDD evidence: the new unit test first failed with `ImportError: cannot import name 'score_candidates_with_position_probe_shape'`; after implementation and actor/benchmark wiring it passed. Full RB regression reports `21 passed, 25 warnings in 14.04s`; py_compile for `examples/critic/rb_scoring_benchmark.py`, `slime/backends/megatron_utils/rb_candidate_scoring.py`, and `slime/backends/megatron_utils/actor.py` exited 0. Small benchmark output: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_scoring_benchmark/position_probe_smoke/rb_scoring_benchmark_summary.json`, with `backend=position_probe`, `num_candidates=16`, `oracle_seconds=3.1048`, `optimized_seconds=1.5753`, `speedup=1.9710`, `max_abs_error=0.0001221`, `p99_abs_error=0.0001221`, `mean_abs_error=7.6294e-06`, `passes_bf16_gate=true`, `alignment_max_abs_error=0.0`, `std_guard_passed=true`, `oracle_nonzero_std_groups=8`, `optimized_zero_std_groups=0`, `max_oracle_std=0.1325073`, `max_optimized_std=0.1325684`. Interpretation: explicit `position_ids` alone matches the probe oracle; the remaining tree-mask mismatch is caused by the explicit attention-mask path, not by the position-id/RoPE path.

Update 2026-06-15: Added `causal_temp_probe` as an even narrower diagnostic: exact `[prefix,k,next]`, no explicit `position_ids`, no explicit `attention_mask`, but wrapped in `_temporary_attention_mask_type(..., AttnMaskType.causal, window_size=(-1,0))`. TDD evidence: the new test first failed with `ImportError: cannot import name 'score_candidates_with_causal_temp_probe_shape'`; after implementation and actor/benchmark wiring it passed. Full RB regression reports `22 passed, 25 warnings in 13.00s`; py_compile for `examples/critic/rb_scoring_benchmark.py`, `slime/backends/megatron_utils/rb_candidate_scoring.py`, and `slime/backends/megatron_utils/actor.py` exited 0. Small benchmark output: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_scoring_benchmark/causal_temp_probe_smoke/rb_scoring_benchmark_summary.json`, with `backend=causal_temp_probe`, `num_candidates=16`, `oracle_seconds=2.6047`, `optimized_seconds=1.3837`, `speedup=1.8825`, `max_abs_error=0.017578125`, `p99_abs_error=0.017578125`, `mean_abs_error=0.0063639`, `passes_bf16_gate=false`, `alignment_max_abs_error=0.0`, `std_guard_passed=true`, `oracle_nonzero_std_groups=8`, `optimized_zero_std_groups=0`, `max_oracle_std=0.1325073`, `max_optimized_std=0.1345215`. Interpretation: the mismatch reproduces even without passing an explicit mask tensor, so the current minimal failing boundary is the temporary attention-mask context/backend mutation itself, not the causal mask contents.

Update 2026-06-15: Added `causal_type_probe` to separate the `window_size` mutation from the rest of `_temporary_attention_mask_type`: exact `[prefix,k,next]`, no explicit `position_ids`, no explicit `attention_mask`, wrapped in `_temporary_attention_mask_type(..., AttnMaskType.causal, window_size=None)`. TDD evidence: the new test first failed with `ImportError: cannot import name 'score_candidates_with_causal_type_probe_shape'`; after implementation and actor/benchmark wiring it passed. Full RB regression reports `23 passed, 25 warnings in 12.71s`; py_compile for `examples/critic/rb_scoring_benchmark.py`, `slime/backends/megatron_utils/rb_candidate_scoring.py`, and `slime/backends/megatron_utils/actor.py` exited 0. Small benchmark output: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_scoring_benchmark/causal_type_probe_smoke/rb_scoring_benchmark_summary.json`, with `backend=causal_type_probe`, `num_candidates=16`, `oracle_seconds=3.4188`, `optimized_seconds=2.0232`, `speedup=1.6898`, `max_abs_error=0.017578125`, `p99_abs_error=0.017578125`, `mean_abs_error=0.0063639`, `passes_bf16_gate=false`, `alignment_max_abs_error=0.0`, `std_guard_passed=true`, `oracle_nonzero_std_groups=8`, `optimized_zero_std_groups=0`, `max_oracle_std=0.1325073`, `max_optimized_std=0.1345215`. Interpretation: keeping `window_size=None` does not fix the mismatch; the remaining suspects are the temporary `attn_mask_type` mutation and/or the `NVTE_FUSED_ATTN`/`NVTE_UNFUSED_ATTN` environment forcing in that context.

Update 2026-06-15: Added `causal_env_probe` to isolate the `NVTE_FUSED_ATTN`/`NVTE_UNFUSED_ATTN` forcing from `_temporary_attention_mask_type`: exact `[prefix,k,next]`, no explicit `position_ids`, no explicit `attention_mask`, and no module `attn_mask_type` or `window_size` mutation; it only sets those two NVTE env vars during forward. TDD evidence: the new test first failed with `ImportError: cannot import name 'score_candidates_with_causal_env_probe_shape'`; after implementation and actor/benchmark wiring it passed. Full RB regression reports `24 passed, 25 warnings in 12.73s`; py_compile for `examples/critic/rb_scoring_benchmark.py`, `slime/backends/megatron_utils/rb_candidate_scoring.py`, and `slime/backends/megatron_utils/actor.py` exited 0. Small benchmark output: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_scoring_benchmark/causal_env_probe_smoke/rb_scoring_benchmark_summary.json`, with `backend=causal_env_probe`, `num_candidates=16`, `oracle_seconds=3.3381`, `optimized_seconds=2.1432`, `speedup=1.5575`, `max_abs_error=0.017578125`, `p99_abs_error=0.017578125`, `mean_abs_error=0.0063639`, `passes_bf16_gate=false`, `alignment_max_abs_error=0.0`, `std_guard_passed=true`, `oracle_nonzero_std_groups=8`, `optimized_zero_std_groups=0`, `max_oracle_std=0.1325073`, `max_optimized_std=0.1345215`. Interpretation: setting the NVTE fused/unfused env vars alone is sufficient to reproduce the same oracle mismatch; tree-mask should not force these env vars if it needs numerical equivalence to the normal causal oracle.

Update 2026-06-15: Added `tree_mask_no_env` to test arbitrary/tree-mask forward without forcing NVTE attention env vars. TDD evidence: the new test first failed with `ImportError: cannot import name 'score_candidates_with_tree_mask_no_env'`; after implementation and actor/benchmark wiring it passed. Full RB regression reports `25 passed, 25 warnings in 12.81s`; py_compile for `examples/critic/rb_scoring_benchmark.py`, `slime/backends/megatron_utils/rb_candidate_scoring.py`, and `slime/backends/megatron_utils/actor.py` exited 0. Small benchmark did not produce a summary because TE failed at runtime with `ValueError: No dot product attention backend is available for the provided inputs`. Interpretation: default TE backend selection cannot run this arbitrary-mask input in the current container; some backend forcing is required for tree-mask execution.

Update 2026-06-15: Added `tree_mask_unfused` to test arbitrary/tree-mask forward with only `NVTE_UNFUSED_ATTN=1` and no `NVTE_FUSED_ATTN`. TDD evidence: the new unit test first failed with `ImportError: cannot import name 'score_candidates_with_tree_mask_unfused'`; after implementation it passed. Full RB regression reports `26 passed, 25 warnings in 12.75s`; py_compile exited 0. Small benchmark output: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_scoring_benchmark/tree_mask_unfused_smoke/rb_scoring_benchmark_summary.json`, with `backend=tree_mask_unfused`, `num_candidates=16`, `oracle_seconds=2.9099`, `optimized_seconds=0.9285`, `speedup=3.1341`, `max_abs_error=0.015625`, `p99_abs_error=0.015625`, `mean_abs_error=0.0060663`, `passes_bf16_gate=false`, `alignment_max_abs_error=0.0`, `std_guard_passed=true`, `oracle_nonzero_std_groups=8`, `optimized_zero_std_groups=0`, `max_oracle_std=0.1325073`, `max_optimized_std=0.1337891`. Interpretation: unfused-only makes arbitrary/tree-mask run fast, but still fails the oracle gate.

Update 2026-06-15: Added `causal_unfused_probe` to isolate whether `NVTE_UNFUSED_ATTN=1` alone causes drift even on exact causal `[prefix,k,next]` scoring with no explicit mask and no attention-type mutation. TDD evidence: the new unit test first failed with `ImportError: cannot import name 'score_candidates_with_causal_unfused_probe_shape'`; after implementation it passed. Full RB regression reports `27 passed, 25 warnings in 13.06s`; py_compile exited 0. Small benchmark output: `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_scoring_benchmark/causal_unfused_probe_smoke/rb_scoring_benchmark_summary.json`, with `backend=causal_unfused_probe`, `num_candidates=16`, `oracle_seconds=3.1620`, `optimized_seconds=1.3506`, `speedup=2.3412`, `max_abs_error=0.017578125`, `p99_abs_error=0.017578125`, `mean_abs_error=0.0063639`, `passes_bf16_gate=false`, `alignment_max_abs_error=0.0`, `std_guard_passed=true`, `oracle_nonzero_std_groups=8`, `optimized_zero_std_groups=0`, `max_oracle_std=0.1325073`, `max_optimized_std=0.1345215`. Interpretation: the unfused TE backend alone is enough to diverge from the normal causal oracle. Since arbitrary/tree-mask requires this backend to run, PATH_A tree-mask remains disabled unless the tolerance/backend decision changes or a numerically matching arbitrary-mask backend is found.

- [x] **Step 6: Commit**

Run:

```bash
git add examples/critic/rb_scoring_benchmark.py examples/critic/rb_candidate_scoring_report.md
git commit -m "feat: benchmark optimized rb candidate scoring"
```

Result 2026-06-13: Commit succeeded as part of `f7ec97de feat: add rb scoring benchmark fallback`.

---

## Verification Checklist

- [x] `python3 -m pytest tests/test_rb_candidate_scoring.py tests/test_critic_k_variance_probe.py -q` passes.
  - Result 2026-06-15: Docker command passed: `18 passed, 25 warnings in 12.99s`.
  - Result 2026-06-15: After adding `position_probe`, Docker command passed: `21 passed, 25 warnings in 14.04s`.
  - Result 2026-06-15: After adding `causal_temp_probe`, Docker command passed: `22 passed, 25 warnings in 13.00s`.
  - Result 2026-06-15: After adding `causal_type_probe`, Docker command passed: `23 passed, 25 warnings in 12.71s`.
  - Result 2026-06-15: After adding `causal_env_probe`, Docker command passed: `24 passed, 25 warnings in 12.73s`.
  - Result 2026-06-15: After adding `tree_mask_no_env`, Docker command passed: `25 passed, 25 warnings in 12.81s`.
  - Result 2026-06-15: After adding `tree_mask_unfused`, Docker command passed: `26 passed, 25 warnings in 12.75s`.
  - Result 2026-06-15: After adding `causal_unfused_probe`, Docker command passed: `27 passed, 25 warnings in 13.06s`.
  - Result 2026-06-15: After adding `causal_prefix_probe`, Docker command `python3 -m pytest tests/test_rb_candidate_scoring.py tests/test_rb_sglang_score_parity.py -q` passed: `24 passed, 25 warnings in 13.06s`.
  - Result 2026-06-15: After adding `rb_sglang_cache_baseline.py`, Docker command `python3 -m pytest tests/test_rb_sglang_cache_baseline.py tests/test_rb_sglang_score_parity.py -q` passed: `7 passed, 2 warnings in 7.81s`.
  - Result 2026-06-15: After adding the corrected grouped-flush vs grouped-cache SGLang baseline, Docker command `python3 -m pytest tests/test_rb_sglang_cache_baseline.py tests/test_rb_sglang_score_parity.py -q` passed: `8 passed, 2 warnings in 7.98s`.
  - Result 2026-06-15: Deterministic SGLang baseline used the already-tested `rb_sglang_cache_baseline.py` path; no code changes were needed for this run.
  - Result 2026-06-15: Deterministic SGLang-vs-Megatron parity used the already-tested `rb_sglang_score_parity.py` path; no code changes were needed for this run.
  - Result 2026-06-15: Deterministic fp32/triton SGLang-vs-Megatron parity also used the already-tested `rb_sglang_score_parity.py` path; no code changes were needed for this run.
  - Result 2026-06-15: Checkpoint weight-equivalence diagnostic was a read-only one-off script using existing conversion helpers; no code changes were needed for this run.
  - Result 2026-06-15: Config-equivalence diagnostic was a read-only one-off script comparing `common.pt["args"]`, HF config, and SGLang Qwen3 assumptions; no code changes were needed for this run.
- [x] `python3 -m py_compile examples/critic/rb_scoring_benchmark.py slime/backends/megatron_utils/rb_candidate_scoring.py` passes.
  - Result 2026-06-15: Host command also included `slime/backends/megatron_utils/actor.py` and `slime/ray/actor_group.py`; it exited 0.
  - Result 2026-06-15: After adding `position_probe`, host command included `examples/critic/rb_scoring_benchmark.py`, `slime/backends/megatron_utils/rb_candidate_scoring.py`, and `slime/backends/megatron_utils/actor.py`; it exited 0.
  - Result 2026-06-15: After adding `causal_temp_probe`, host command included `examples/critic/rb_scoring_benchmark.py`, `slime/backends/megatron_utils/rb_candidate_scoring.py`, and `slime/backends/megatron_utils/actor.py`; it exited 0.
  - Result 2026-06-15: After adding `causal_type_probe`, host command included `examples/critic/rb_scoring_benchmark.py`, `slime/backends/megatron_utils/rb_candidate_scoring.py`, and `slime/backends/megatron_utils/actor.py`; it exited 0.
  - Result 2026-06-15: After adding `causal_env_probe`, host command included `examples/critic/rb_scoring_benchmark.py`, `slime/backends/megatron_utils/rb_candidate_scoring.py`, and `slime/backends/megatron_utils/actor.py`; it exited 0.
  - Result 2026-06-15: After adding the tree-mask env-mode diagnostics and `causal_unfused_probe`, the same py_compile command exited 0.
  - Result 2026-06-15: After adding `causal_prefix_probe`, host command included `slime/backends/megatron_utils/rb_candidate_scoring.py`, `slime/backends/megatron_utils/actor.py`, `examples/critic/rb_scoring_benchmark.py`, and `tests/test_rb_candidate_scoring.py`; it exited 0.
  - Result 2026-06-15: After adding the SGLang-native baseline tool, host command `python3 -m py_compile examples/critic/rb_sglang_cache_baseline.py tests/test_rb_sglang_cache_baseline.py` exited 0.
  - Result 2026-06-15: After adding grouped cache flushing support, host command `python3 -m py_compile examples/critic/rb_sglang_cache_baseline.py tests/test_rb_sglang_cache_baseline.py` exited 0.
- [x] Optimized backend reports `max_abs_error <= 4e-3` against the probe oracle, or is left disabled.
  - Result 2026-06-15: `causal_probe` fallback passes (`max_abs_error=0.0001221` on 128 candidates). `tree_mask` is left disabled as a correctness failure (`max_abs_error=0.015625` on the best persisted smoke).
  - Result 2026-06-15: `position_probe` passes (`max_abs_error=0.0001221` on 16 candidates), confirming explicit `position_ids` are not the source of the tree-mask oracle mismatch.
  - Result 2026-06-15: `causal_temp_probe` fails (`max_abs_error=0.017578125` on 16 candidates), showing the temporary attention context/backend mutation alone is enough to diverge from the oracle.
  - Result 2026-06-15: `causal_type_probe` also fails (`max_abs_error=0.017578125` on 16 candidates), ruling out `window_size=(-1,0)` as the sole cause.
  - Result 2026-06-15: `causal_env_probe` also fails (`max_abs_error=0.017578125` on 16 candidates), isolating the immediate mismatch trigger to the forced NVTE fused/unfused attention env vars rather than `attn_mask_type` or `window_size` mutation.
  - Result 2026-06-15: `tree_mask_no_env` cannot run in TE default backend selection (`No dot product attention backend is available`), so it is not a valid optimized backend.
  - Result 2026-06-15: `tree_mask_unfused` runs and is fast (`speedup=3.1341`) but fails (`max_abs_error=0.015625` on 16 candidates).
  - Result 2026-06-15: `causal_unfused_probe` also fails (`max_abs_error=0.017578125` on 16 candidates), showing the unfused TE backend alone diverges from the normal causal oracle.
  - Result 2026-06-15: `causal_prefix_probe` passes (`max_abs_error=0.0001221`, `p99_abs_error=0.0`, `mean_abs_error=9.5367e-07` on 128 candidates), proving Megatron `[prefix,k]` LAST is equivalent to the `[prefix,k,next]` read-k probe oracle.
  - Result 2026-06-15: HF direct scorer remains disabled as a served-backend candidate: official Transformers `Qwen3ForSequenceClassification` on the exported scorer fails on the same 128 descriptors (`max_abs_error=0.0400391`, `p99_abs_error=0.02734375`, `mean_abs_error=0.0091387`). Worst8 fp32 improves but still fails (`max_abs_error=0.0218198`, `mean_abs_error=0.0158220`).
  - Result 2026-06-15: Deterministic SGLang internal cache/full-prefill baseline passes exactly (`cache_candidate_compare max_abs_error=0.0`, `cache_rb_compare max_abs_error=0.0`), but deterministic SGLang-vs-Megatron parity still fails (`max_abs_error=0.0236816`, `p99_abs_error=0.0214844`, `mean_abs_error=0.0070473`). Served backend remains disabled for Megatron-oracle-equivalent training integration.
  - Result 2026-06-15: Deterministic `float32 + triton` SGLang-vs-Megatron parity also fails (`max_abs_error=0.0225738`, `p99_abs_error=0.0176567`, `mean_abs_error=0.0069993`); `float32 + FA3` is unsupported by FlashAttention. Dtype/backend precision is not sufficient to recover the Megatron oracle gate.
  - Result 2026-06-15: Exported HF/SGLang scorer weights match the Megatron-source converter output exactly for 15 checked tensors (`all_exact_equal=true`, `max_abs_error=0.0`), covering value head, embedding/norm, layer-0 QKV/O, MLP, and norm paths. Checkpoint conversion/save corruption is not the current blocker.
  - Result 2026-06-15: Megatron args and HF/SGLang config match for core scorer fields (dimensions, RoPE theta/head_dim, RMSNorm eps, QK norm, attention bias, activation, dtype). Remaining differences are `max_position_embeddings` and tied-embedding config, neither a strong explanation for the served value gap.
- [x] `std_k` guard passes for candidate groups where the oracle has nonzero spread.
  - Result 2026-06-15: Added `summarize_std_guard(...)` to future benchmark summaries and recomputed the guard from existing `rb_scoring_benchmark_values.jsonl` files without using GPU. `tree_mask_truncated_smoke`: `std_guard_passed=true`, `std_guard_groups=8`, `oracle_nonzero_std_groups=8`, `optimized_zero_std_groups=0`, `max_oracle_std=0.1325073`, `max_optimized_std=0.1337891`. `causal_probe_128_smoke`: `std_guard_passed=true`, `std_guard_groups=32`, `oracle_nonzero_std_groups=32`, `optimized_zero_std_groups=0`, `max_oracle_std=0.3288508`, `max_optimized_std=0.3288508`.
  - Result 2026-06-15: `position_probe_smoke` summary reports `std_guard_passed=true`, `std_guard_groups=8`, `oracle_nonzero_std_groups=8`, `optimized_zero_std_groups=0`, `max_oracle_std=0.1325073`, `max_optimized_std=0.1325684`.
  - Result 2026-06-15: `causal_temp_probe_smoke` summary reports `std_guard_passed=true`, `std_guard_groups=8`, `oracle_nonzero_std_groups=8`, `optimized_zero_std_groups=0`, `max_oracle_std=0.1325073`, `max_optimized_std=0.1345215`.
  - Result 2026-06-15: `causal_type_probe_smoke` summary reports `std_guard_passed=true`, `std_guard_groups=8`, `oracle_nonzero_std_groups=8`, `optimized_zero_std_groups=0`, `max_oracle_std=0.1325073`, `max_optimized_std=0.1345215`.
  - Result 2026-06-15: `causal_env_probe_smoke` summary reports `std_guard_passed=true`, `std_guard_groups=8`, `oracle_nonzero_std_groups=8`, `optimized_zero_std_groups=0`, `max_oracle_std=0.1325073`, `max_optimized_std=0.1345215`.
  - Result 2026-06-15: `tree_mask_unfused_smoke` summary reports `std_guard_passed=true`, `std_guard_groups=8`, `oracle_nonzero_std_groups=8`, `optimized_zero_std_groups=0`, `max_oracle_std=0.1325073`, `max_optimized_std=0.1337891`.
  - Result 2026-06-15: `causal_unfused_probe_smoke` summary reports `std_guard_passed=true`, `std_guard_groups=8`, `oracle_nonzero_std_groups=8`, `optimized_zero_std_groups=0`, `max_oracle_std=0.1325073`, `max_optimized_std=0.1345215`.
  - Result 2026-06-15: `causal_prefix_probe_128_smoke` summary reports `std_guard_passed=true`, `std_guard_groups=32`, `oracle_nonzero_std_groups=32`, `optimized_zero_std_groups=0`, `max_oracle_std=0.3288508`, `max_optimized_std=0.3288508`.
- [x] Benchmark reports `oracle_seconds`, `optimized_seconds`, and `speedup`.
  - Result 2026-06-15: Persisted summaries report these fields for both failing `tree_mask` and passing `causal_probe` runs.
- [x] No long training run is started.
  - Result 2026-06-15: Only unit tests, py_compile, process inspection, and persisted benchmark-summary inspection were run in this continuation.
  - Result 2026-06-15: Also ran one 16-candidate `position_probe` value-scoring benchmark; no training run was started.
  - Result 2026-06-15: Also ran one 16-candidate `causal_temp_probe` value-scoring benchmark; no training run was started.
  - Result 2026-06-15: Also ran one 16-candidate `causal_type_probe` value-scoring benchmark; no training run was started.
  - Result 2026-06-15: Also ran one 16-candidate `causal_env_probe` value-scoring benchmark; no training run was started.
  - Result 2026-06-15: Also ran 16-candidate `tree_mask_no_env` (failed before summary), `tree_mask_unfused`, and `causal_unfused_probe` value-scoring benchmarks; no training run was started.
  - Result 2026-06-15: Also ran one 128-candidate `causal_prefix_probe` value-scoring benchmark; no training run was started.
  - Result 2026-06-15: Also ran HF direct parity diagnostics on fixed rollout descriptors (`128` bf16 values plus `8` worst-case bf16/fp32 values); no training run was started.
  - Result 2026-06-15: Added SGLang-native naive-vs-grouped baseline tooling and tests only; the scorer experiment was not started because all GPUs were occupied by `gpu_guard.py worker --gpus all` at `100%` utilization.
  - Result 2026-06-15: With user approval, stopped stale/short `gpu_guard.py worker` processes, ran only SGLang `/v1/score` inference diagnostics and the SGLang-native cache baseline on fixed rollout descriptors, then stopped scorer/worker processes. No training run was started.
  - Result 2026-06-15: Also ran one deterministic SGLang `/v1/score` cache-baseline experiment on the same 32-position / 128-candidate descriptor set; no training run was started.
  - Result 2026-06-15: Also ran one deterministic SGLang-vs-Megatron `/v1/score` parity experiment on the same 32-position / 128-candidate descriptor set; no training run was started.
  - Result 2026-06-15: Also ran deterministic fp32 SGLang parity diagnostics (`FA3` crashed before summary due unsupported dtype; `triton` completed) on the same fixed descriptor set; no training run was started.
  - Result 2026-06-15: Also ran one read-only checkpoint weight-equivalence diagnostic against `critic_ckpt/iter_0000029` and `critic_hf_scorer_iter29`; no training run was started.
  - Result 2026-06-15: Also ran one read-only config-equivalence diagnostic against `common.pt`, `critic_hf_scorer_iter29/config.json`, and SGLang Qwen3 source; no training run was started.
- [x] No actor/policy update path is modified.
  - Result 2026-06-15: The only actor-group code in scope is diagnostic value probing (`get_train_parallel_config`, `async_probe_values`, `async_optimized_probe_values`). No train/update path was changed in this continuation.
- [x] No production checkpoint is modified or deleted.
  - Result 2026-06-15: Checkpoints were read only; no checkpoint write/delete command was run.
  - Result 2026-06-15: HF direct diagnostics loaded `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/critic_hf_scorer_iter29` read-only and wrote only analysis summaries under `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_hf_score_parity/`.
  - Result 2026-06-15: Weight-equivalence diagnostics loaded `critic_ckpt/iter_0000029` and `critic_hf_scorer_iter29` read-only and wrote only analysis summaries under `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_sglang_score_parity/weight_equivalence_iter29/`.
  - Result 2026-06-15: Config-equivalence diagnostics loaded `common.pt` and `critic_hf_scorer_iter29/config.json` read-only and wrote only analysis summaries under `/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/critics/qwen3_4b/rb_sglang_score_parity/config_equivalence_iter29/`.

## Final Deliverables

- `examples/critic/rb_scoring_benchmark.py`
- `slime/backends/megatron_utils/rb_candidate_scoring.py`
- `tests/test_rb_candidate_scoring.py`
- `examples/critic/rb_candidate_scoring_report.md`
- Benchmark output directory containing `rb_scoring_benchmark_summary.json`

## Success Criteria

The phase succeeds only if:

```text
optimized_candidate_value ~= probe_candidate_value
max_abs_error <= 4e-3
p99_abs_error <= 4e-3
std_guard_passed == true
speedup > 1.0
```

If the value gate fails, do not proceed to advantage integration. Fix the optimized scorer or keep it disabled.
