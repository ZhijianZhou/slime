from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tests/codeagent/host_reachability/11_verified_rollout_router_cache_smoke.sh"


def test_verified_rollout_router_cache_smoke_uses_slime_rollout_path():
    body = SCRIPT.read_text(encoding="utf-8")

    assert "train.py" in body
    assert 'python3 -u "${SLIME_DIR}/train.py"' in body
    assert "--debug-rollout-only" in body
    assert "--custom-generate-function-path" in body
    assert "examples.coding_agent_rl.generate.generate" in body
    assert "cc_swe493.eval_le300_max.official.jsonl" in body
    assert "astropy__astropy-7166" in body
    assert "SLIME_ADAPTER_PUBLIC_URL" in body
    assert "--sglang-router-ip" not in body
    assert "--sglang-router-port" in body
    assert "N_SAMPLES_PER_PROMPT" in body
    assert "--n-samples-per-prompt" in body
    assert "verified_pass_metrics.py" in body
    assert "pass_metrics.json" in body
    assert "per_problem_metrics.jsonl" in body
    assert '"role": "user"' in body
    assert '"content": selected["prompt"]' in body
    assert 'PYTHONPATH="/root/Megatron-LM:${SLIME_DIR}' in body


def test_verified_rollout_router_cache_smoke_keeps_sglang_prefix_cache_enabled():
    body = SCRIPT.read_text(encoding="utf-8").lower()

    forbidden = (
        "disable-radix-cache",
        "disable_radix_cache",
        "disable-cache",
        "disable_cache",
        "flush-cache",
        "flush_cache",
    )
    assert not any(token in body for token in forbidden)
