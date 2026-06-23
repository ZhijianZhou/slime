import json
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "examples/claudecode-ags/make_swe_train_slime_dataset.py"


def load_module():
    spec = importlib.util.spec_from_file_location("make_swe_train_slime_dataset", SCRIPT)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_parquet(path: Path, rows: list[dict]):
    pd.DataFrame(rows).to_parquet(path)


def _chat_prompt(text: str) -> str:
    return json.dumps([{"role": "user", "content": text}])


def test_convert_parquet_matches_swebench_verified_slime_shape(tmp_path):
    mod = load_module()
    src = tmp_path / "train.keep.parquet"
    test_patch = "diff --git a/tests/test_example.py b/tests/test_example.py\n"
    gold_patch = "diff --git a/pkg/example.py b/pkg/example.py\n--- a/pkg/example.py\n+++ b/pkg/example.py\n"
    _write_parquet(
        src,
        [
            {
                "prompt": _chat_prompt("fix it"),
                "data_source": "swe_gym",
                "ability": "software_engineering",
                "agent_name": "swe_agent_ags",
                "reward_model": json.dumps(
                    {
                        "style": "swe_bench",
                        "instance_id": "owner__repo-1",
                        "test_patch": test_patch,
                        "gold_patch": gold_patch,
                    }
                ),
                "extra_info": json.dumps(
                    {
                        "index": 7,
                        "instance_id": "owner__repo-1",
                        "repo": "owner/repo",
                        "base_commit": "abc123",
                        "version": "1.0",
                        "problem_statement": "fix it",
                        "workdir": "/testbed",
                        "sandbox_overrides": {"docker_image": "registry/image:tag"},
                        "test_patch": test_patch,
                        "FAIL_TO_PASS": ["tests/test_example.py::test_fixed"],
                        "PASS_TO_PASS": ["tests/test_example.py::test_existing"],
                    }
                ),
            }
        ],
    )

    rows = mod.convert_parquet(src, dataset_name="swegym")

    assert len(rows) == 1
    row = rows[0]
    assert set(row) == {"prompt", "label", "metadata", "gold_patch"}
    assert row["prompt"] == "fix it"
    assert row["label"] == "owner__repo-1"
    assert row["gold_patch"] == gold_patch

    metadata = row["metadata"]
    assert list(metadata) == [
        "instance_id",
        "image",
        "workdir",
        "problem_statement",
        "pre_commands",
        "eval_cmd",
        "swebench",
        "cc_source",
        "data_source",
    ]
    assert metadata["instance_id"] == "owner__repo-1"
    assert metadata["image"] == "registry/image:tag"
    assert metadata["workdir"] == "/testbed"
    assert metadata["problem_statement"] == "fix it"
    assert metadata["pre_commands"] == ""
    assert "git checkout abc123 tests/test_example.py || true" in metadata["eval_cmd"]
    assert "git apply --whitespace=nowarn /tmp/swe_test.patch" in metadata["eval_cmd"]
    assert "python -m pytest -vv tests/test_example.py" in metadata["eval_cmd"]
    assert metadata["swebench"]["repo"] == "owner/repo"
    assert metadata["swebench"]["instance_id"] == "owner__repo-1"
    assert metadata["swebench"]["base_commit"] == "abc123"
    assert metadata["swebench"]["version"] == "1.0"
    assert metadata["swebench"]["fail_to_pass"] == ["tests/test_example.py::test_fixed"]
    assert metadata["swebench"]["pass_to_pass"] == ["tests/test_example.py::test_existing"]
    assert metadata["swebench"]["test_patch_b64"]
    assert metadata["cc_source"]["data_path"] == str(src)
    assert metadata["cc_source"]["instance_index"] == 7
    assert metadata["cc_source"]["agent_name"] == "swe_agent_ags"
    assert metadata["data_source"] == "swe_gym"


def test_convert_parquet_allows_gold_patch_only_training_rows(tmp_path):
    mod = load_module()
    src = tmp_path / "train.keep.parquet"
    gold_patch = "diff --git a/pkg/example.py b/pkg/example.py\n--- a/pkg/example.py\n+++ b/pkg/example.py\n"
    _write_parquet(
        src,
        [
            {
                "prompt": _chat_prompt("fix generated bug"),
                "data_source": "scale_swe",
                "ability": "software_engineering",
                "agent_name": "swe_agent_ags",
                "reward_model": json.dumps(
                    {
                        "style": "swe_bench",
                        "instance_id": "owner_repo_pr1",
                        "test_patch": "",
                        "gold_patch": gold_patch,
                    }
                ),
                "extra_info": json.dumps(
                    {
                        "index": 3,
                        "instance_id": "owner_repo_pr1",
                        "repo": "owner/repo",
                        "problem_statement": "fix generated bug",
                        "workdir": "/testbed",
                        "pre_commands": "python -m pip install -e .",
                        "f2p_script": "def test_fixed():\n    assert True\n",
                        "install_config": {
                            "test_cmd": ["python -m pytest -rA --tb=short test_fail_to_pass.py tests/test_generated.py"],
                            "log_parser": "parse_log_pytest",
                            "install": [],
                        },
                        "sandbox_overrides": {"docker_image": "registry/generated:tag"},
                        "FAIL_TO_PASS": ["tests/test_generated.py::test_fixed"],
                        "PASS_TO_PASS": [],
                    }
                ),
            }
        ],
    )

    rows = mod.convert_parquet(src, dataset_name="scaleswe")

    row = rows[0]
    assert row["metadata"]["pre_commands"] == "python -m pip install -e ."
    assert row["metadata"]["swebench"]["base_commit"] == ""
    assert row["metadata"]["swebench"]["version"] == ""
    assert row["metadata"]["swebench"]["test_patch_b64"] == ""
    assert "git apply --whitespace=nowarn /tmp/swe_test.patch" not in row["metadata"]["eval_cmd"]
    assert "base64 -d > test_fail_to_pass.py" in row["metadata"]["eval_cmd"]
    assert "python -m pytest -rA --tb=short test_fail_to_pass.py tests/test_generated.py" in row["metadata"]["eval_cmd"]
    assert row["metadata"]["official_eval"]["log_parser"] == "parse_log_pytest"
    assert row["metadata"]["official_eval"]["test_cmd"] == [
        "python -m pytest -rA --tb=short test_fail_to_pass.py tests/test_generated.py"
    ]
    assert row["metadata"]["official_eval"]["f2p_script_b64"]
    assert row["metadata"]["cc_source"]["filtered_jsonl"] == ""
    assert row["metadata"]["cc_source"]["filtered_line"] is None


def test_convert_parquet_preserves_swerebench_official_eval_contract(tmp_path):
    mod = load_module()
    src = tmp_path / "train.keep.parquet"
    test_patch = "diff --git a/tests/feature.feature b/tests/feature.feature\n"
    gold_patch = "diff --git a/src/parser.php b/src/parser.php\n--- a/src/parser.php\n+++ b/src/parser.php\n"
    _write_parquet(
        src,
        [
            {
                "prompt": _chat_prompt("fix php parser"),
                "data_source": "swe_rebench_v2",
                "ability": "software_engineering",
                "agent_name": "swe_agent_ags",
                "reward_model": json.dumps(
                    {
                        "style": "swe_bench",
                        "instance_id": "behat__gherkin-343",
                        "test_patch": test_patch,
                        "gold_patch": gold_patch,
                    }
                ),
                "extra_info": json.dumps(
                    {
                        "index": 1,
                        "instance_id": "behat__gherkin-343",
                        "repo": "Behat/Gherkin",
                        "base_commit": "abc123",
                        "problem_statement": "fix php parser",
                        "workdir": "/Gherkin",
                        "language": "php",
                        "sandbox_overrides": {"docker_image": "registry/php:tag"},
                        "test_patch": test_patch,
                        "FAIL_TO_PASS": ["Feature background cannot come after first scenario"],
                        "PASS_TO_PASS": ["Feature files parse"],
                        "install_config": {
                            "install": ["composer install --no-interaction"],
                            "test_cmd": ["./vendor/bin/phpunit --testdox --display-skipped"],
                            "log_parser": "parse_log_phpunit",
                            "base_image_name": "php_8.3.16",
                        },
                    }
                ),
            }
        ],
    )

    rows = mod.convert_parquet(src, dataset_name="swerebenchv2")

    metadata = rows[0]["metadata"]
    assert metadata["language"] == "php"
    assert "python -m pytest" not in metadata["eval_cmd"]
    assert "git apply -v --3way --recount --ignore-space-change --whitespace=nowarn /tmp/swe_test.patch" in metadata["eval_cmd"]
    assert "composer install --no-interaction" not in metadata["eval_cmd"]
    assert "./vendor/bin/phpunit --testdox --display-skipped" in metadata["eval_cmd"]
    assert metadata["official_eval"]["log_parser"] == "parse_log_phpunit"
    assert metadata["official_eval"]["install"] == ["composer install --no-interaction"]
    assert metadata["official_eval"]["install_in_eval"] is False
    assert metadata["official_eval"]["run_user"] == "root"
    assert metadata["eval_user"] == "root"
    assert metadata["official_eval"]["test_cmd"] == ["./vendor/bin/phpunit --testdox --display-skipped"]


def test_convert_parquet_keeps_safe_swerebench_setup_commands_in_eval_cmd(tmp_path):
    mod = load_module()
    src = tmp_path / "train.keep.parquet"
    test_patch = "diff --git a/specutils/tests/test_correlation.py b/specutils/tests/test_correlation.py\n"
    gold_patch = "diff --git a/specutils/correlation.py b/specutils/correlation.py\n--- a/specutils/correlation.py\n+++ b/specutils/correlation.py\n"
    _write_parquet(
        src,
        [
            {
                "prompt": _chat_prompt("fix specutils"),
                "data_source": "swe_rebench_v2",
                "ability": "software_engineering",
                "agent_name": "swe_agent_ags",
                "reward_model": json.dumps(
                    {
                        "style": "swe_bench",
                        "instance_id": "astropy__specutils-1118",
                        "test_patch": test_patch,
                        "gold_patch": gold_patch,
                    }
                ),
                "extra_info": json.dumps(
                    {
                        "index": 1,
                        "instance_id": "astropy__specutils-1118",
                        "repo": "astropy/specutils",
                        "problem_statement": "fix specutils",
                        "workdir": "/specutils",
                        "language": "python",
                        "sandbox_overrides": {"docker_image": "registry/python:tag"},
                        "test_patch": test_patch,
                        "FAIL_TO_PASS": ["specutils/tests/test_correlation.py::test_autocorrelation"],
                        "PASS_TO_PASS": [],
                        "install_config": {
                            "install": [
                                "pip install -q -e .[test]",
                                "sed -i 's/asdf_schema_root/# asdf_schema_root/' setup.cfg",
                            ],
                            "test_cmd": ["pytest specutils/tests/test_correlation.py"],
                            "log_parser": "parse_log_pytest",
                        },
                    }
                ),
            }
        ],
    )

    metadata = mod.convert_parquet(src, dataset_name="swerebenchv2")[0]["metadata"]

    assert "pip install -q -e" not in metadata["eval_cmd"]
    assert "sed -i 's/asdf_schema_root/# asdf_schema_root/' setup.cfg" in metadata["eval_cmd"]
    assert "pytest specutils/tests/test_correlation.py" in metadata["eval_cmd"]


def test_convert_parquet_rejects_rows_missing_required_runtime_fields(tmp_path):
    mod = load_module()
    src = tmp_path / "train.keep.parquet"
    _write_parquet(
        src,
        [
            {
                "prompt": _chat_prompt("fix it"),
                "data_source": "swe_gym",
                "ability": "software_engineering",
                "agent_name": "swe_agent_ags",
                "reward_model": json.dumps({"instance_id": "bad", "gold_patch": "diff --git a/a b/a\n"}),
                "extra_info": json.dumps(
                    {
                        "instance_id": "bad",
                        "repo": "owner/repo",
                        "problem_statement": "fix it",
                        "workdir": "/testbed",
                        "FAIL_TO_PASS": ["tests/test_example.py::test_fixed"],
                    }
                ),
            }
        ],
    )

    with pytest.raises(ValueError, match="missing image"):
        mod.convert_parquet(src, dataset_name="broken")
