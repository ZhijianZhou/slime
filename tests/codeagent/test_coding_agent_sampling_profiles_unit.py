from examples.coding_agent_rl import generate as cagent_generate


def test_coding_agent_train_and_eval_sampling_profiles_default_to_old_recipes(monkeypatch):
    monkeypatch.delenv("SWE_TRAIN_TEMPERATURE", raising=False)
    monkeypatch.delenv("SWE_TRAIN_TOP_P", raising=False)
    monkeypatch.delenv("SWE_TRAIN_TOP_K", raising=False)
    monkeypatch.delenv("SWE_EVAL_TEMPERATURE", raising=False)
    monkeypatch.delenv("SWE_EVAL_TOP_P", raising=False)
    monkeypatch.delenv("SWE_EVAL_TOP_K", raising=False)

    assert cagent_generate.sampling_overrides_for_mode(evaluation=False) == {
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": -1,
    }
    assert cagent_generate.sampling_overrides_for_mode(evaluation=True) == {
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
    }


def test_coding_agent_sampling_profiles_can_be_overridden_by_env(monkeypatch):
    monkeypatch.setenv("SWE_TRAIN_TEMPERATURE", "0.8")
    monkeypatch.setenv("SWE_TRAIN_TOP_P", "0.9")
    monkeypatch.setenv("SWE_TRAIN_TOP_K", "40")
    monkeypatch.setenv("SWE_EVAL_TEMPERATURE", "0.4")
    monkeypatch.setenv("SWE_EVAL_TOP_P", "0.7")
    monkeypatch.setenv("SWE_EVAL_TOP_K", "12")

    assert cagent_generate.sampling_overrides_for_mode(evaluation=False) == {
        "temperature": 0.8,
        "top_p": 0.9,
        "top_k": 40,
    }
    assert cagent_generate.sampling_overrides_for_mode(evaluation=True) == {
        "temperature": 0.4,
        "top_p": 0.7,
        "top_k": 12,
    }
