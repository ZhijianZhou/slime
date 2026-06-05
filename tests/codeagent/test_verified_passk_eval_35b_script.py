from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tests/codeagent/host_reachability/12_verified_passk_eval_35b_thinking.sh"
RAY_VERIFY = (
    ROOT.parent
    / "slime_ours/examples/cc/run_ray_verify_cc_ags_multinode.sh"
)


def test_verified_passk_eval_35b_script_uses_full_rollout_path_and_pass8_metrics():
    body = SCRIPT.read_text(encoding="utf-8")

    assert "Qwen3.5-35B-A3B" in body
    assert "cc_swe493.eval_le300_max.official.jsonl" in body
    assert 'N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-8}"' in body
    assert "--debug-rollout-only" in body
    assert "--custom-generate-function-path" in body
    assert "examples.coding_agent_rl.generate.generate" in body
    assert "--num-rollout" in body
    assert "--rollout-batch-size" in body
    assert "--save-debug-rollout-data" in body
    assert "--rollout-glob" in body
    assert "pass_metrics.json" in body
    assert "per_problem_metrics.jsonl" in body
    assert "SWE_TRAIN_TEMPERATURE" in body
    assert "SWE_EVAL_TEMPERATURE" in body
    assert "qwen3.5-35b-a3b-think" in body


def test_verified_passk_eval_35b_script_always_normalizes_prompt_jsonl():
    body = SCRIPT.read_text(encoding="utf-8")

    assert 'EVAL_DATA="${RUN_ROOT}/eval_data.jsonl"' in body
    assert "row[\"prompt\"] = [{\"role\": \"user\", \"content\": row[\"prompt\"]}]" in body
    assert "requested LIMIT_ROWS=" in body


def test_verified_passk_eval_35b_script_keeps_sglang_prefix_cache_enabled():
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


def test_multinode_verify_launcher_allows_custom_verify_script():
    body = RAY_VERIFY.read_text(encoding="utf-8")

    assert "CC_VERIFY_SCRIPT" in body
    assert "VERIFY_ENTRYPOINT" in body
    assert 'run_verify_live_cc_ags_9b.sh' in body
    assert 'bash "${VERIFY_ENTRYPOINT}"' in body
