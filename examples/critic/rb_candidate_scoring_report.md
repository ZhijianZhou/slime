# RB Candidate Scoring Optimization Report

## Route Gate

- Context parallel size: `1` for the Qwen3-4B critic scripts checked:
  - `examples/critic/scripts/run-qwen3-4B-critic-warmup.sh:96`
  - `examples/critic/scripts/run-qwen3-4B-kvariance-probe.sh:76`
  - `examples/critic/scripts/run-qwen3-4B-rollout-dump.sh:98`
- `AttnMaskType.arbitrary` available: yes, container Megatron reports `<AttnMaskType.arbitrary: 5>`.
- TE attention accepts custom mask without bypass: yes. `TEDotProductAttention.forward` takes `attention_mask` and passes it into TE `super().forward(...)` with `attn_mask_type=attn_mask_type.name`.
- Minimal mask-effect test: direct TE `DotProductAttention(attn_mask_type="arbitrary")` on CUDA returned output shape `(3, 1, 8)` and `max_diff=2.8125` between unmasked and masked arbitrary-mask runs.
- Decision: `PATH_A_TREE_MASK`.

## Candidate Scoring Benchmarks

- Tree-mask/arbitrary-mask backend is not numerically valid yet. Best tree-mask run on 16 candidates: `speedup=2.15x`, `max_abs_error=0.015625`, `mean_abs_error=0.0060663`, `passes_bf16_gate=false`.
- Diagnostics isolated the mismatch to arbitrary attention masks. `arbitrary_probe` uses exact `[prefix,k,next]` token shape but arbitrary mask and still fails with `max_abs_error=0.015625`; `causal_probe` uses the same token shape with normal causal forward and passes.
- `causal_mask_probe` was added as a narrower diagnostic. Exact `[prefix,k,next]` with explicit causal mask still fails after fixing causal `window_size=(-1,0)`: `max_abs_error=0.017578125`, `passes_bf16_gate=false`. This points at the explicit attention-mask path rather than the arbitrary mask type alone.
- `position_probe` was added to isolate explicit `position_ids` from explicit masks. Exact `[prefix,k,next]` with `position_ids` but `attention_mask=None` passes: `speedup=1.97x`, `max_abs_error=0.0001221`, `p99_abs_error=0.0001221`, `mean_abs_error=7.6294e-06`, `passes_bf16_gate=true`, `std_guard_passed=true`. This confirms the position-id/RoPE path is not the source of the tree-mask mismatch.
- `causal_temp_probe` was added to isolate the temporary attention context from the explicit mask tensor. Exact `[prefix,k,next]` with no `position_ids` and no `attention_mask`, but wrapped in `_temporary_attention_mask_type(... causal, window_size=(-1,0))`, fails: `speedup=1.88x`, `max_abs_error=0.017578125`, `p99_abs_error=0.017578125`, `mean_abs_error=0.0063639`, `passes_bf16_gate=false`, `std_guard_passed=true`. The current minimal failing boundary is the temporary attention-context/backend mutation itself.
- `causal_type_probe` keeps `window_size=None` while still using the temporary causal context and also fails: `speedup=1.69x`, `max_abs_error=0.017578125`, `p99_abs_error=0.017578125`, `mean_abs_error=0.0063639`, `passes_bf16_gate=false`, `std_guard_passed=true`. This rules out `window_size=(-1,0)` as the sole cause; remaining suspects are `attn_mask_type` mutation and/or `NVTE_FUSED_ATTN`/`NVTE_UNFUSED_ATTN` forcing.
- `causal_env_probe` sets only `NVTE_FUSED_ATTN=1` and `NVTE_UNFUSED_ATTN=1`, while leaving the normal causal token shape, `attention_mask=None`, `position_ids=None`, `attn_mask_type` unchanged, and `window_size` unchanged. It also fails: `speedup=1.56x`, `max_abs_error=0.017578125`, `p99_abs_error=0.017578125`, `mean_abs_error=0.0063639`, `passes_bf16_gate=false`, `std_guard_passed=true`. This isolates the immediate mismatch trigger to the forced NVTE attention env vars.
- `causal_probe` 16-candidate smoke: `speedup=3.39x`, `max_abs_error=0.0001221`, `passes_bf16_gate=true`.
- `causal_probe` 128-candidate smoke: `speedup=1.04x`, `max_abs_error=0.0001221`, `passes_bf16_gate=true`.
- `std_k` guard is now emitted by the benchmark summary. Recomputed from existing JSONL outputs: `tree_mask_truncated_smoke` has `std_guard_passed=true` over 8 nonzero-spread groups; `causal_probe_128_smoke` has `std_guard_passed=true` over 32 nonzero-spread groups.
- Verdict: `causal_probe` is a correct fallback backend; tree-mask remains disabled until arbitrary-mask forward matches the probe oracle within `4e-3`. The next optimization attempt should avoid forcing `NVTE_FUSED_ATTN`/`NVTE_UNFUSED_ATTN` and re-test arbitrary-mask/tree-mask under the default TE backend selection.

## Commit

- Branch: `slime-3.0-cc-ags`
- Commit: `f7ec97de feat: add rb scoring benchmark fallback`
