import asyncio
import importlib
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest


NUM_GPUS = 0

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "examples/claudecode-ags/verify_gold_patches_pooled.py"
EVAL_CMD_MODULE = ROOT / "examples/claudecode-ags/swebench_eval_cmd.py"


def load_module():
    spec = importlib.util.spec_from_file_location("claudecode_ags_verify_gold", SCRIPT)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_eval_cmd_module():
    module_dir = str(EVAL_CMD_MODULE.parent)
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)
    return importlib.import_module("swebench_eval_cmd")


def test_swebench_eval_cmd_public_module_builds_parser_visible_pytest_commands():
    mod = load_eval_cmd_module()

    cmd = mod.build_eval_cmd(
        repo="astropy/astropy",
        version="5.1",
        test_patch="",
        fail_to_pass=["astropy/io/ascii/tests/test_qdp.py::test_roundtrip[True]"],
        pass_to_pass=["astropy/io/ascii/tests/test_qdp.py::test_get_lines_from_qdp"],
    )

    assert "python -m pytest -vv" in cmd or "pytest -vv" in cmd
    assert "-q" not in cmd
    assert "'astropy/io/ascii/tests/test_qdp.py::test_roundtrip[True]'" in cmd


def test_swebench_eval_cmd_builds_mypy_case_selection_with_k_expression():
    mod = load_eval_cmd_module()
    test_patch = (
        "diff --git a/test-data/unit/check-selftype.test b/test-data/unit/check-selftype.test\n"
        "--- a/test-data/unit/check-selftype.test\n"
        "+++ b/test-data/unit/check-selftype.test\n"
        "@@ -1,2 +1,4 @@\n"
        "+[case testSelfTypeOverrideCompatibilityTypeVar]\n"
        "+[case testSelfTypeOverrideCompatibilitySelfTypeVar]\n"
    )

    cmd = mod.build_eval_cmd(
        repo="python/mypy",
        version="1.3",
        test_patch=test_patch,
        fail_to_pass=[
            "mypy/test/testcheck.py::TypeCheckSuite::check-selftype.test::testSelfTypeOverrideCompatibilityTypeVar",
            "mypy/test/testcheck.py::TypeCheckSuite::check-selftype.test::testSelfTypeOverrideCompatibilitySelfTypeVar",
        ],
        pass_to_pass=[
            "mypy/test/testcheck.py::TypeCheckSuite::check-selftype.test::testSelfTypeSuper"
        ],
    )

    assert "python -m pytest -vv mypy/test/testcheck.py -k " in cmd
    assert "testSelfTypeOverrideCompatibilityTypeVar" in cmd
    assert "testSelfTypeOverrideCompatibilitySelfTypeVar" in cmd
    assert "python -m pytest -vv \"testSelfType" not in cmd


def test_gold_verifier_reuses_public_swebench_eval_cmd_builder():
    mod = load_module()
    eval_cmd_mod = load_eval_cmd_module()

    assert mod.build_eval_cmd is eval_cmd_mod.build_eval_cmd


def test_build_eval_jobs_extracts_gold_patch_and_rollout_eval_metadata():
    mod = load_module()
    rows = [
        {
            "prompt": "issue text",
            "label": "astropy__astropy-7166",
            "metadata": {
                "instance_id": "astropy__astropy-7166",
                "image": "swebench/image:latest",
                "workdir": "/testbed",
                "eval_cmd": "python -m pytest -q",
                "pre_commands": "git reset --hard",
                "gold_patch": "diff --git a/a.py b/a.py\n+expected\n",
                "swebench": {
                    "repo": "astropy/astropy",
                    "fail_to_pass": ["test_fixed"],
                    "pass_to_pass": ["test_still_passes"],
                },
            },
        }
    ]

    jobs, missing = mod.build_eval_jobs(
        rows,
        num_repeats=2,
        source_parquet="",
    )

    assert missing == []
    assert len(jobs) == 2
    assert jobs[0]["instance_id"] == "astropy__astropy-7166"
    assert jobs[0]["run_idx"] == 1
    assert jobs[1]["run_idx"] == 2
    assert jobs[0]["image"] == "swebench/image:latest"
    assert jobs[0]["workdir"] == "/testbed"
    assert jobs[0]["eval_cmd"] == "python -m pytest -q"
    assert jobs[0]["pre_commands"] == "git reset --hard"
    assert jobs[0]["gold_patch"].startswith("diff --git")
    assert jobs[0]["repo"] == "astropy/astropy"
    assert jobs[0]["f2p_expected_total"] == 1
    assert jobs[0]["p2p_expected_total"] == 1


def test_build_eval_jobs_rebuilds_swebench_eval_cmd_from_test_patch_metadata():
    mod = load_module()
    test_patch = "diff --git a/tests/utils_tests/test_dateparse.py b/tests/utils_tests/test_dateparse.py\n"
    rows = [
        {
            "label": "django__django-10999",
            "metadata": {
                "instance_id": "django__django-10999",
                "image": "swebench/image:latest",
                "workdir": "/testbed",
                "eval_cmd": "python -m pytest -q 'test_negative (utils_tests.test_dateparse.DurationParseTests)'",
                "gold_patch": "diff --git a/django/utils/dateparse.py b/django/utils/dateparse.py\n+fix\n",
                "swebench": {
                    "repo": "django/django",
                    "version": "3.0",
                    "fail_to_pass": ["test_negative (utils_tests.test_dateparse.DurationParseTests)"],
                    "pass_to_pass": [],
                    "test_patch_b64": mod._b64(test_patch),
                },
            },
        }
    ]

    jobs, missing = mod.build_eval_jobs(rows, num_repeats=1, source_parquet="")

    assert missing == []
    assert jobs[0]["eval_cmd"].endswith(
        "./tests/runtests.py --verbosity 2 --settings=test_sqlite --parallel 1 utils_tests.test_dateparse"
    )
    assert "python -m pytest -q 'test_negative" not in jobs[0]["eval_cmd"]


def test_build_eval_jobs_prefers_official_eval_command_metadata():
    mod = load_module()
    rows = [
        {
            "label": "behat__gherkin-343",
            "gold_patch": "diff --git a/src/parser.php b/src/parser.php\n+fix\n",
            "metadata": {
                "instance_id": "behat__gherkin-343",
                "image": "registry/php:tag",
                "workdir": "/Gherkin",
                "language": "php",
                "eval_cmd": "python -m pytest -vv fallback",
                "official_eval": {
                    "install": ["composer install --no-interaction"],
                    "test_cmd": ["./vendor/bin/phpunit --testdox"],
                    "log_parser": "parse_log_phpunit",
                },
                "swebench": {
                    "repo": "Behat/Gherkin",
                    "base_commit": "abc123",
                    "fail_to_pass": ["Feature background cannot come after first scenario"],
                    "pass_to_pass": ["Feature files parse"],
                    "test_patch_b64": mod._b64("diff --git a/tests/feature.feature b/tests/feature.feature\n"),
                },
            },
        }
    ]

    jobs, missing = mod.build_eval_jobs(rows, num_repeats=1, source_parquet="")

    assert missing == []
    assert jobs[0]["official_eval"]["log_parser"] == "parse_log_phpunit"
    assert "python -m pytest" not in jobs[0]["eval_cmd"]
    assert "composer install --no-interaction" in jobs[0]["eval_cmd"]
    assert "./vendor/bin/phpunit --testdox" in jobs[0]["eval_cmd"]


def test_official_eval_cmd_repairs_agent_writable_paths_after_test_patch():
    mod = load_eval_cmd_module()

    cmd = mod.official_eval_cmd(
        {
            "test_patch_b64": mod._b64("diff --git a/test/baseline.json b/test/baseline.json\n"),
            "install": ["export DEBIAN_FRONTEND=noninteractive"],
            "test_cmd": ["npm test -- --reporter spec --no-colors"],
            "install_in_eval": False,
            "run_user": "root",
        }
    )

    assert "git apply -v --3way" in cmd
    assert "chown -R agent:agent . /tmp/slime-home /tmp/slime-node-tmp /tmp/slime-npm-cache" in cmd
    assert cmd.index("git apply -v --3way") < cmd.index("chown -R agent:agent")
    assert cmd.index("chown -R agent:agent") < cmd.index("npm test -- --reporter spec --no-colors")


def test_build_eval_jobs_skips_swerebench_runtime_install_commands():
    mod = load_module()
    rows = [
        {
            "label": "cuyz__valinor-507",
            "gold_patch": "diff --git a/src/Mapper.php b/src/Mapper.php\n+fix\n",
            "metadata": {
                "instance_id": "cuyz__valinor-507",
                "image": "registry/php:tag",
                "workdir": "/Valinor",
                "language": "php",
                "data_source": "swe_rebench_v2",
                "eval_cmd": "python -m pytest -vv fallback",
                "official_eval": {
                    "install": [
                        "composer install --no-interaction",
                        "chown nonroot:nonroot vendor",
                    ],
                    "test_patch_b64": mod._b64(
                        "diff --git a/tests/LocalTypeAliasMappingTest.php b/tests/LocalTypeAliasMappingTest.php\n"
                    ),
                    "test_cmd": [
                        'su nonroot -c "cd /Valinor && php vendor/bin/phpunit --testdox --no-progress"'
                    ],
                    "log_parser": "parse_log_phpunit",
                },
                "swebench": {
                    "repo": "cuyz/valinor",
                    "base_commit": "abc123",
                    "fail_to_pass": ["Local type alias is mapped"],
                    "pass_to_pass": ["Existing aliases still map"],
                    "test_patch_b64": mod._b64("diff --git a/tests/LocalTypeAliasMappingTest.php b/tests/LocalTypeAliasMappingTest.php\n"),
                },
            },
        }
    ]

    jobs, missing = mod.build_eval_jobs(rows, num_repeats=1, source_parquet="")

    assert missing == []
    assert "composer install --no-interaction" not in jobs[0]["eval_cmd"]
    assert "chown nonroot:nonroot vendor" not in jobs[0]["eval_cmd"]
    assert "git apply -v --3way --recount --ignore-space-change --whitespace=nowarn /tmp/swe_test.patch" in jobs[0]["eval_cmd"]
    assert "php vendor/bin/phpunit --testdox --no-progress" in jobs[0]["eval_cmd"]


def test_build_eval_jobs_keeps_safe_swerebench_setup_commands_when_skipping_install():
    mod = load_module()
    rows = [
        {
            "label": "astropy__specutils-1118",
            "gold_patch": "diff --git a/specutils/correlation.py b/specutils/correlation.py\n+fix\n",
            "metadata": {
                "instance_id": "astropy__specutils-1118",
                "image": "registry/python:tag",
                "workdir": "/specutils",
                "language": "python",
                "data_source": "swe_rebench_v2",
                "official_eval": {
                    "install": [
                        "pip install -q -e .[test]",
                        "mv old_module.py new_module.py",
                        "cp .env.example .env",
                        "sed -i 's/asdf_schema_root/# asdf_schema_root/' setup.cfg",
                        "sed -i 's/asdf_schema_tests_enabled/# asdf_schema_tests_enabled/' setup.cfg",
                    ],
                    "test_patch_b64": mod._b64(
                        "diff --git a/specutils/tests/test_correlation.py b/specutils/tests/test_correlation.py\n"
                    ),
                    "test_cmd": ["pytest specutils/tests/test_correlation.py"],
                    "log_parser": "parse_log_pytest",
                },
                "swebench": {
                    "repo": "astropy/specutils",
                    "fail_to_pass": ["specutils/tests/test_correlation.py::test_autocorrelation"],
                    "pass_to_pass": [],
                },
            },
        }
    ]

    jobs, missing = mod.build_eval_jobs(rows, num_repeats=1, source_parquet="")

    assert missing == []
    assert "pip install -q -e" not in jobs[0]["eval_cmd"]
    assert "mv old_module.py new_module.py" in jobs[0]["eval_cmd"]
    assert "cp .env.example .env" in jobs[0]["eval_cmd"]
    assert "sed -i 's/asdf_schema_root/# asdf_schema_root/' setup.cfg" in jobs[0]["eval_cmd"]
    assert "sed -i 's/asdf_schema_tests_enabled/# asdf_schema_tests_enabled/' setup.cfg" in jobs[0]["eval_cmd"]


def test_official_eval_cmd_keeps_service_start_when_skipping_install():
    mod = load_eval_cmd_module()

    cmd = mod.official_eval_cmd(
        {
            "install": [
                "export DEBIAN_FRONTEND=noninteractive && apt-get update -qq",
                "export DEBIAN_FRONTEND=noninteractive && apt-get install -y -qq redis-server",
                "service redis-server start",
                "export HOME=/root && export GOPATH=$HOME/go",
            ],
            "test_cmd": ["go test -v ./..."],
            "install_in_eval": False,
            "run_user": "root",
        }
    )

    assert "apt-get install -y -qq redis-server" not in cmd
    assert "service redis-server start" in cmd
    assert cmd.index("service redis-server start") < cmd.index("go test -v ./...")


def test_official_eval_cmd_keeps_julia_pkg_setup_when_skipping_install():
    mod = load_eval_cmd_module()

    cmd = mod.official_eval_cmd(
        {
            "install": [
                "apt-get update -qq",
                "npm ci --quiet",
                "julia --project=. -e 'using Pkg; Pkg.instantiate()'",
                "julia --project=test -e 'using Pkg; Pkg.develop(path=\".\"); Pkg.instantiate()'",
                "julia --project=. -e 'using Pkg; Pkg.add(\"DataStructures\")'",
            ],
            "test_cmd": ["julia --project=. test/runtests.jl"],
            "install_in_eval": False,
            "run_user": "root",
        }
    )

    assert "apt-get update" not in cmd
    assert "npm ci" not in cmd
    assert "Pkg.instantiate()" in cmd
    assert "Pkg.develop" in cmd
    assert "Pkg.add(\"DataStructures\")" in cmd
    assert cmd.index("Pkg.instantiate()") < cmd.index("julia --project=. test/runtests.jl")


def test_grade_official_eval_uses_named_reference_log_parser():
    mod = load_module()

    grade = mod.grade_official_eval(
        log_parser="parse_log_phpunit",
        fail_to_pass=["Compatibility > Bad features do not parse with data set \"background_after_scenario.feature\""],
        pass_to_pass=["Compatibility > Good features parse"],
        stdout=(
            "Compatibility (Test\\Cucumber\\CompatibilityTest)\n"
            " ✔ Bad features do not parse with data set \"background_after_scenario.feature\"\n"
            " ✔ Good features parse\n"
        ),
        stderr="",
    )

    assert grade["resolved"] is True
    assert grade["reward"] == 1.0
    assert grade["parser"] == "parse_log_phpunit"


def test_grade_official_eval_falls_back_to_verbose_pytest_nodeids():
    mod = load_module()

    grade = mod.grade_official_eval(
        log_parser="parse_log_pytest",
        fail_to_pass=["tests/test_model.py::test_fixed"],
        pass_to_pass=["tests/test_model.py::test_existing"],
        stdout=(
            "============================= test session starts ==============================\n"
            "tests/test_model.py::test_existing PASSED [ 50%]\n"
            "tests/test_model.py::test_fixed PASSED [100%]\n"
            "============================== 2 passed in 0.12s ===============================\n"
        ),
        stderr="",
    )

    assert grade["resolved"] is True
    assert grade["official_tests_status"]["FAIL_TO_PASS"]["success"] == [
        "tests/test_model.py::test_fixed"
    ]
    assert grade["official_tests_status"]["PASS_TO_PASS"]["success"] == [
        "tests/test_model.py::test_existing"
    ]


def test_grade_official_eval_trusts_all_passed_pytest_summary_for_truncated_output():
    mod = load_module()

    grade = mod.grade_official_eval(
        log_parser="parse_log_pytest",
        fail_to_pass=["tests/test_model.py::test_fixed"],
        pass_to_pass=[
            "tests/test_model.py::test_existing_before_truncation",
            "tests/test_model.py::test_existing_visible",
        ],
        stdout=(
            "tests/test_model.py::test_fixed PASSED [ 66%]\n"
            "tests/test_model.py::test_existing_visible PASSED [100%]\n"
            "============================== 3 passed in 0.12s ===============================\n"
        ),
        stderr="",
    )

    assert grade["resolved"] is True
    assert grade["pytest_passed_summary_count"] == 3
    assert grade["trusted_all_passed_summary"] is True
    assert grade["official_tests_status"]["PASS_TO_PASS"]["failure"] == []


def test_grade_official_eval_ignores_non_target_error_logs_when_pytest_summary_passed():
    mod = load_module()

    grade = mod.grade_official_eval(
        log_parser="parse_log_pytest",
        fail_to_pass=["tests/test_parser.py::TestParser::test_fixed_case[hidden-param]"],
        pass_to_pass=["tests/test_parser.py::TestParser::test_existing_case[hidden-param]"],
        stdout=(
            "ERROR    dockerfile_parse.parser:parser.py:135 "
            "Could not inspect generated Dockerfile\n"
            "tests/test_parser.py::TestParser::test_visible_case PASSED [100%]\n"
            "======================== 30 passed, 1 warning in 0.14s =========================\n"
        ),
        stderr="",
    )

    assert grade["resolved"] is True
    assert grade["trusted_all_passed_summary"] is True


def test_grade_official_eval_parses_colored_status_first_pytest_lines():
    mod = load_module()

    grade = mod.grade_official_eval(
        log_parser="parse_log_pytest",
        fail_to_pass=["tests/unit/test_generic.py::test_record_load"],
        pass_to_pass=["tests/unit/test_generic.py::test_record_state_dict"],
        stdout=(
            "\x1b[32mPASSED\x1b[0m tests/unit/test_generic.py::"
            "\x1b[1mtest_record_load\x1b[0m\n"
            "\x1b[32mPASSED\x1b[0m tests/unit/test_generic.py::"
            "\x1b[1mtest_record_state_dict\x1b[0m\n"
            "\x1b[32m============================== "
            "\x1b[32m\x1b[1m2 passed\x1b[0m\x1b[32m in 0.12s"
            "\x1b[0m\x1b[32m ===============================\x1b[0m\n"
        ),
        stderr="",
    )

    assert grade["resolved"] is True
    assert grade["status_map"] == {
        "tests/unit/test_generic.py::test_record_load": "PASSED",
        "tests/unit/test_generic.py::test_record_state_dict": "PASSED",
    }


def test_grade_official_eval_trusts_colored_all_passed_summary_for_truncated_output():
    mod = load_module()

    grade = mod.grade_official_eval(
        log_parser="parse_log_pytest",
        fail_to_pass=["tests/unit/test_generic.py::test_fixed_before_truncation"],
        pass_to_pass=["tests/unit/test_generic.py::test_existing_visible"],
        stdout=(
            "\x1b[32mPASSED\x1b[0m tests/unit/test_generic.py::"
            "\x1b[1mtest_existing_visible\x1b[0m\n"
            "\x1b[32m============================== "
            "\x1b[32m\x1b[1m2 passed\x1b[0m\x1b[32m in 0.12s"
            "\x1b[0m\x1b[32m ===============================\x1b[0m\n"
        ),
        stderr="",
    )

    assert grade["resolved"] is True
    assert grade["pytest_passed_summary_count"] == 2
    assert grade["trusted_all_passed_summary"] is True


def test_grade_official_eval_trusts_pytest_summary_with_warning_and_wall_clock_duration():
    mod = load_module()

    grade = mod.grade_official_eval(
        log_parser="parse_log_pytest",
        fail_to_pass=["tests/test_client.py::SSHClientTest::test_auth_timeout"],
        pass_to_pass=["tests/test_config.py::TestSSHConfigDict::test_SSHConfigDict_as_int_failures[not"],
        stdout=(
            "tests/test_client.py::SSHClientTest\n"
            "    auth timeout\n"
            "tests/test_config.py::TestSSHConfigDict\n"
            "    SSHConfigDict as int failures[not]\n"
            "================== 554 passed, 1 warning in 74.73s (0:01:14) ==================\n"
        ),
        stderr="",
    )

    assert grade["resolved"] is True
    assert grade["pytest_passed_summary_count"] == 554
    assert grade["trusted_all_passed_summary"] is True


def test_grade_official_eval_matches_pytest_parameter_ids_truncated_at_spaces():
    mod = load_module()

    grade = mod.grade_official_eval(
        log_parser="parse_log_pytest",
        fail_to_pass=[],
        pass_to_pass=[
            "tests/test_protocol.py::test_add_file[non partitioned]",
            "tests/test_protocol.py::test_add_file[no stats]",
        ],
        stdout=(
            "PASSED tests/test_protocol.py::test_add_file[non partitioned]\n"
            "PASSED tests/test_protocol.py::test_add_file[no stats]\n"
            "=================== 28 passed, 8 skipped, 1 warning in 0.35s ===================\n"
        ),
        stderr="",
    )

    assert grade["resolved"] is True
    assert grade["official_tests_status"]["PASS_TO_PASS"]["failure"] == []


def test_grade_official_eval_matches_nested_bracket_parameter_ids_truncated_at_spaces():
    mod = load_module()

    grade = mod.grade_official_eval(
        log_parser="parse_log_pytest",
        fail_to_pass=[],
        pass_to_pass=[
            "tests/test_evaluation.py::test_member_index"
            "[ListType([StringType('hello'), StringType('world')])[IntType(42)] == "
            "<class 'celpy.evaluation.CELEvalError'>]",
            "tests/test_transpilation.py::test_core_transpile"
            "[_.[_] Using '[\"hello\", \"world\"][0]' ==> hello]",
        ],
        stdout=(
            "PASSED tests/test_evaluation.py::test_member_index"
            "[ListType([StringType('hello'),\n"
            "PASSED tests/test_transpilation.py::test_core_transpile[_.[_]\n"
        ),
        stderr="",
    )

    assert grade["resolved"] is True
    assert grade["official_tests_status"]["PASS_TO_PASS"]["failure"] == []


def test_grade_official_eval_matches_leading_space_parameter_ids_truncated_at_spaces():
    mod = load_module()

    grade = mod.grade_official_eval(
        log_parser="parse_log_pytest",
        fail_to_pass=[],
        pass_to_pass=[
            "tests/test_patterns.py::test_is_data[ leading_space]",
            "tests/test_transform.py::TestImportTransformer::"
            "test_multiline_parenthesized_whitespace[    ]",
        ],
        stdout=(
            "PASSED tests/test_patterns.py::test_is_data[ leading_space]\n"
            "PASSED tests/test_transform.py::TestImportTransformer::"
            "test_multiline_parenthesized_whitespace[    ]\n"
        ),
        stderr="",
    )

    assert grade["resolved"] is True
    assert grade["official_tests_status"]["PASS_TO_PASS"]["failure"] == []


def test_grade_official_eval_matches_colon_prefixed_parameterized_js_names(monkeypatch):
    mod = load_module()

    monkeypatch.setattr(
        mod,
        "_official_parser",
        lambda _name: lambda _log: {
            "does not prefix animation-duration:3s": "PASSED",
        },
    )

    grade = mod.grade_official_eval(
        log_parser="parse_log_js_4",
        fail_to_pass=[],
        pass_to_pass=["does not prefix animation-duration:"],
        stdout="PASS packages/core/src/prefixer.test.ts\n",
        stderr="",
    )

    assert grade["resolved"] is True
    assert grade["official_tests_status"]["PASS_TO_PASS"]["failure"] == []


def test_grade_official_eval_fails_colon_prefix_when_matching_variant_fails(monkeypatch):
    mod = load_module()

    monkeypatch.setattr(
        mod,
        "_official_parser",
        lambda _name: lambda _log: {
            "does not prefix animation-duration:3s": "FAILED",
        },
    )

    grade = mod.grade_official_eval(
        log_parser="parse_log_js_4",
        fail_to_pass=[],
        pass_to_pass=["does not prefix animation-duration:"],
        stdout="FAIL packages/core/src/prefixer.test.ts\n",
        stderr="",
    )

    assert grade["resolved"] is False
    assert grade["official_tests_status"]["PASS_TO_PASS"]["failure"] == [
        "does not prefix animation-duration:"
    ]


def test_grade_official_eval_trusts_js_total_success_summary_for_renamed_targets(monkeypatch):
    mod = load_module()

    monkeypatch.setattr(
        mod,
        "_official_parser",
        lambda _name: lambda _log: {
            "returns RENDITION-REPORT query values for the selected playlist URI with additional query params": "PASSED",
        },
    )

    grade = mod.grade_official_eval(
        log_parser="parse_log_js",
        fail_to_pass=[
            "should have a value matching generics convention for event type: MEDIA_ATTACHING",
            "returns RENDITION-REPORT query values for the selected playlist URI with additional query params",
        ],
        pass_to_pass=["should return correct next auto level"],
        stdout=(
            "  BaseAudioDemuxer\n"
            "    initPTSFn\n"
            "      ✔ should use the timestamp if it is valid\n"
            "\n"
            "SUMMARY:\n"
            "✔ 343 tests completed\n"
            "TOTAL: 343 SUCCESS\n"
        ),
        stderr="",
    )

    assert grade["resolved"] is True
    assert grade["trusted_all_passed_summary"] is True
    assert grade["official_tests_status"]["FAIL_TO_PASS"]["failure"] == []


def test_reward_report_matches_pytest_parameter_ids_truncated_at_spaces():
    from examples.coding_agent_rl import swebench_eval

    report = swebench_eval.reward_compatible_tests_report(
        {
            "tests/repository/test_abbreviation_expansion.py::"
            "test_abbreviation_expansion[Correct": "PASSED",
            "test/test_partitioner.py::test_murmur2_java_compatibility[\\x00": "PASSED",
        },
        fail_to_pass=[],
        pass_to_pass=[
            "tests/repository/test_abbreviation_expansion.py::"
            "test_abbreviation_expansion[Correct expansion for builtin abbreviations (gitlab)]",
            "test/test_partitioner.py::test_murmur2_java_compatibility[\\x00 -742]",
        ],
    )

    assert report["PASS_TO_PASS"]["failure"] == []
    assert report["PASS_TO_PASS"]["pass_ratio"] == 1.0


def test_reward_report_matches_colon_prefixed_parameterized_js_names():
    from examples.coding_agent_rl import swebench_eval

    report = swebench_eval.reward_compatible_tests_report(
        {
            "does not prefix animation-duration:3s": "PASSED",
        },
        fail_to_pass=[],
        pass_to_pass=["does not prefix animation-duration:"],
    )

    assert report["PASS_TO_PASS"]["failure"] == []
    assert report["PASS_TO_PASS"]["pass_ratio"] == 1.0


def test_reward_report_fails_colon_prefix_when_matching_variant_fails():
    from examples.coding_agent_rl import swebench_eval

    report = swebench_eval.reward_compatible_tests_report(
        {
            "does not prefix animation-duration:3s": "FAILED",
        },
        fail_to_pass=[],
        pass_to_pass=["does not prefix animation-duration:"],
    )

    assert report["PASS_TO_PASS"]["failure"] == ["does not prefix animation-duration:"]
    assert report["PASS_TO_PASS"]["pass_ratio"] == 0.0


def test_reward_report_matches_nested_bracket_parameter_ids_truncated_at_spaces():
    from examples.coding_agent_rl import swebench_eval

    report = swebench_eval.reward_compatible_tests_report(
        {
            "tests/test_evaluation.py::test_member_index"
            "[ListType([StringType('hello'),": "PASSED",
            "tests/test_transpilation.py::test_core_transpile[_.[_]": "PASSED",
        },
        fail_to_pass=[],
        pass_to_pass=[
            "tests/test_evaluation.py::test_member_index"
            "[ListType([StringType('hello'), StringType('world')])[IntType(42)] == "
            "<class 'celpy.evaluation.CELEvalError'>]",
            "tests/test_transpilation.py::test_core_transpile"
            "[_.[_] Using '[\"hello\", \"world\"][0]' ==> hello]",
        ],
    )

    assert report["PASS_TO_PASS"]["failure"] == []
    assert report["PASS_TO_PASS"]["pass_ratio"] == 1.0


def test_reward_report_matches_leading_space_parameter_ids_truncated_at_spaces():
    from examples.coding_agent_rl import swebench_eval

    report = swebench_eval.reward_compatible_tests_report(
        {
            "tests/test_patterns.py::test_is_data[": "PASSED",
            "tests/test_transform.py::TestImportTransformer::"
            "test_multiline_parenthesized_whitespace[": "PASSED",
        },
        fail_to_pass=[],
        pass_to_pass=[
            "tests/test_patterns.py::test_is_data[ leading_space]",
            "tests/test_transform.py::TestImportTransformer::"
            "test_multiline_parenthesized_whitespace[    ]",
        ],
    )

    assert report["PASS_TO_PASS"]["failure"] == []
    assert report["PASS_TO_PASS"]["pass_ratio"] == 1.0


def test_build_eval_cmd_uses_django_runner_for_unittest_display_names():
    mod = load_module()

    cmd = mod.build_eval_cmd(
        repo="django/django",
        version="3.0",
        test_patch="diff --git a/tests/utils_tests/test_dateparse.py b/tests/utils_tests/test_dateparse.py\n",
        fail_to_pass=["test_negative (utils_tests.test_dateparse.DurationParseTests)"],
        pass_to_pass=["test_parse_date (utils_tests.test_dateparse.DateParseTests)"],
    )

    assert "./tests/runtests.py --verbosity 2 --settings=test_sqlite --parallel 1" in cmd
    assert "utils_tests.test_dateparse" in cmd
    assert "utils_tests.test_dateparse.DurationParseTests.test_negative" not in cmd
    assert "utils_tests.test_dateparse.DateParseTests.test_parse_date" not in cmd
    assert "python -m pytest -q 'test_negative (utils_tests.test_dateparse.DurationParseTests)'" not in cmd


def test_build_eval_cmd_uses_pytest_nodeids_for_astropy():
    mod = load_module()

    cmd = mod.build_eval_cmd(
        repo="astropy/astropy",
        version="5.1",
        test_patch="",
        fail_to_pass=["astropy/io/ascii/tests/test_qdp.py::test_roundtrip[True]"],
        pass_to_pass=["astropy/io/ascii/tests/test_qdp.py::test_get_lines_from_qdp"],
    )

    assert "pytest -vv -rA" in cmd
    assert "'astropy/io/ascii/tests/test_qdp.py::test_roundtrip[True]'" in cmd
    assert "python -m pip install" in cmd


def test_build_eval_cmd_prefers_patch_file_directive_over_all_pytest_nodeids():
    mod = load_module()

    cmd = mod.build_eval_cmd(
        repo="pytest-dev/pytest",
        version="5.4",
        test_patch=(
            "diff --git a/testing/test_unittest.py b/testing/test_unittest.py\n"
            "--- a/testing/test_unittest.py\n"
            "+++ b/testing/test_unittest.py\n"
        ),
        fail_to_pass=["testing/test_unittest.py::test_pdb_teardown_skipped[@unittest.skip]"],
        pass_to_pass=[
            "testing/test_unittest.py::test_setup_inheritance_skipping[test_setup_skip.py-1]",
            "testing/test_unittest.py::test_simple_unittest",
        ],
    )

    assert "pytest -vv -rA testing/test_unittest.py" in cmd
    assert "test_pdb_teardown_skipped[@unittest.skip]" not in cmd
    assert "test_setup_inheritance_skipping[test_setup_skip.py-1]" not in cmd


def test_build_eval_cmd_skips_unsafe_pre_install_commands_already_in_image():
    mod = load_module()

    cmd = mod.build_eval_cmd(
        repo="matplotlib/matplotlib",
        version="3.5",
        test_patch="diff --git a/lib/matplotlib/tests/test_category.py b/lib/matplotlib/tests/test_category.py\n",
        fail_to_pass=["lib/matplotlib/tests/test_category.py::test_no_deprecation_on_empty_data"],
        pass_to_pass=[],
    )

    assert "apt-get" not in cmd
    assert "wget -O" not in cmd
    assert "tar -xvzf" not in cmd
    assert "pytest -vv -rA lib/matplotlib/tests/test_category.py" in cmd


def test_build_eval_cmd_skips_pre_install_that_writes_system_locale_files():
    mod = load_module()

    cmd = mod.build_eval_cmd(
        repo="django/django",
        version="1.11",
        base_commit="abc123",
        test_patch="diff --git a/tests/migrations/test_commands.py b/tests/migrations/test_commands.py\n",
        fail_to_pass=["test_foo (migrations.test_commands.CommandTests)"],
        pass_to_pass=[],
    )

    assert "/etc/locale.gen" not in cmd
    assert "locale-gen" not in cmd
    assert "python setup.py install" not in cmd
    assert "export LANG=en_US.UTF-8" in cmd
    assert "git checkout abc123 tests/migrations/test_commands.py || true" in cmd


def test_build_eval_cmd_falls_back_to_patch_modules_for_unresolved_django_docstrings():
    mod = load_module()

    cmd = mod.build_eval_cmd(
        repo="django/django",
        version="3.0",
        test_patch=(
            "diff --git a/tests/admin_filters/tests.py b/tests/admin_filters/tests.py\n"
            "--- a/tests/admin_filters/tests.py\n"
            "+++ b/tests/admin_filters/tests.py\n"
        ),
        fail_to_pass=["RelatedFieldListFilter ordering respects Model.ordering."],
        pass_to_pass=[],
    )

    assert "./tests/runtests.py --verbosity 2 --settings=test_sqlite --parallel 1" in cmd
    assert "admin_filters.tests" in cmd


def test_build_eval_cmd_falls_back_to_django_modules_when_patch_has_no_py_tests():
    mod = load_module()

    cmd = mod.build_eval_cmd(
        repo="django/django",
        version="3.0",
        test_patch=(
            "diff --git a/tests/validators/invalid_urls.txt b/tests/validators/invalid_urls.txt\n"
            "--- a/tests/validators/invalid_urls.txt\n"
            "+++ b/tests/validators/invalid_urls.txt\n"
        ),
        fail_to_pass=["test_invalid_url (validators.tests.URLValidatorTests)"],
        pass_to_pass=[],
    )

    assert "./tests/runtests.py --verbosity 2 --settings=test_sqlite --parallel 1" in cmd
    assert "validators.tests" in cmd
    assert "test_invalid_url (validators.tests.URLValidatorTests)" not in cmd


def test_build_eval_cmd_uses_swebench_specs_for_sympy():
    mod = load_module()

    cmd = mod.build_eval_cmd(
        repo="sympy/sympy",
        version="1.5",
        test_patch="diff --git a/sympy/polys/tests/test_rings.py b/sympy/polys/tests/test_rings.py\n",
        fail_to_pass=["test_PolyElement_as_expr"],
        pass_to_pass=[],
    )

    assert "python -m pip install mpmath==1.3.0 flake8-comprehensions" in cmd
    assert "python -m pip install -e ." in cmd
    assert "bin/test -C --verbose sympy/polys/tests/test_rings.py" in cmd
    assert "python -m pytest" not in cmd
    assert "test_PolyElement_as_expr" not in cmd


def test_build_eval_cmd_collapses_empty_pytest_parameter_nodeids():
    mod = load_module()

    cmd = mod.build_eval_cmd(
        repo="astropy/astropy",
        version="1.3",
        test_patch="",
        fail_to_pass=["astropy/units/tests/test_units.py::test_unknown_unit3"],
        pass_to_pass=[
            "astropy/units/tests/test_units.py::test_compose_roundtrip[]",
            "astropy/units/tests/test_units.py::test_compose_roundtrip[%]",
        ],
    )

    assert "astropy/units/tests/test_units.py::test_compose_roundtrip[]" not in cmd
    assert "astropy/units/tests/test_units.py::test_compose_roundtrip " in cmd
    assert "'astropy/units/tests/test_units.py::test_compose_roundtrip[%]'" in cmd


def test_build_eval_cmd_collapses_whitespace_pytest_parameter_nodeids():
    mod = load_module()

    cmd = mod.build_eval_cmd(
        repo="paramiko/paramiko",
        version="3.4",
        test_patch="",
        fail_to_pass=[
            "tests/test_config.py::TestSSHConfigDict::test_SSHConfigDict_as_int_failures[not",
            "tests/test_config.py::TestMatchExec::test_accepts_single_possibly_quoted_argument[quoted argument]",
        ],
        pass_to_pass=[],
    )

    assert "test_SSHConfigDict_as_int_failures[not" not in cmd
    assert "test_accepts_single_possibly_quoted_argument[quoted argument]" not in cmd
    assert "tests/test_config.py::TestSSHConfigDict::test_SSHConfigDict_as_int_failures" in cmd
    assert "tests/test_config.py::TestMatchExec::test_accepts_single_possibly_quoted_argument" in cmd


def test_grade_swebench_eval_uses_official_parser_for_target_tests_only():
    mod = load_module()

    grade = mod.grade_swebench_eval(
        repo="sympy/sympy",
        instance_id="sympy__sympy-11618",
        fail_to_pass=["test_issue_11617"],
        pass_to_pass=["test_point3D", "test_Point2D", "test_issue_9214", "test_transform"],
        stdout=(
            "test_point E\n"
            "test_point3D ok\n"
            "test_Point2D ok\n"
            "test_issue_9214 ok\n"
            "test_issue_11617 ok\n"
            "test_transform ok\n"
            "RecursionError: maximum recursion depth exceeded in comparison\n"
        ),
        stderr="",
    )

    assert grade is not None
    assert grade["resolved"] is True
    assert grade["reward"] == 1.0
    assert grade["status_map"]["test_point"] == "ERROR"
    assert grade["status_map"]["test_issue_11617"] == "PASSED"
    assert grade["tests_status"]["FAIL_TO_PASS"]["success"] == ["test_issue_11617"]
    assert grade["tests_status"]["PASS_TO_PASS"]["failure"] == []


def test_grade_swebench_eval_exposes_reward_compatible_p2p_threshold():
    mod = load_module()
    pass_to_pass = [f"tests/test_sample.py::test_ok_{i}" for i in range(100)]
    stdout = "\n".join(
        ["PASSED tests/test_sample.py::test_fix"]
        + [f"PASSED tests/test_sample.py::test_ok_{i}" for i in range(99)]
        + ["FAILED tests/test_sample.py::test_ok_99 - flaky"]
    )

    grade = mod.grade_swebench_eval(
        repo="astropy/astropy",
        instance_id="astropy__threshold",
        fail_to_pass=["tests/test_sample.py::test_fix"],
        pass_to_pass=pass_to_pass,
        stdout=stdout,
        stderr="",
    )

    assert grade is not None
    assert grade["official_resolved"] is False
    assert grade["resolved"] is True
    assert grade["reward"] == 1.0
    assert grade["reward_tests_status"]["PASS_TO_PASS"]["failure"] == ["tests/test_sample.py::test_ok_99"]


def test_grade_swebench_eval_uses_shaped_reward_for_unresolved_partial_pass():
    mod = load_module()

    grade = mod.grade_swebench_eval(
        repo="astropy/astropy",
        instance_id="astropy__partial",
        fail_to_pass=[
            "astropy/tests/test_fix.py::test_fix_a",
            "astropy/tests/test_fix.py::test_fix_b",
        ],
        pass_to_pass=[
            "astropy/tests/test_existing.py::test_existing_a",
            "astropy/tests/test_existing.py::test_existing_b",
        ],
        stdout=(
            "PASSED astropy/tests/test_fix.py::test_fix_a\n"
            "FAILED astropy/tests/test_fix.py::test_fix_b - still failing\n"
            "PASSED astropy/tests/test_existing.py::test_existing_a\n"
            "PASSED astropy/tests/test_existing.py::test_existing_b\n"
        ),
        stderr="",
    )

    assert grade is not None
    assert grade["resolved"] is False
    assert grade["reward_tests_status"]["FAIL_TO_PASS"]["pass_ratio"] == 0.5
    assert grade["reward_tests_status"]["PASS_TO_PASS"]["pass_ratio"] == 1.0
    assert grade["reward"] == pytest.approx(0.6)
    assert grade["shaped_reward"]["w_f2p"] == 0.8
    assert grade["shaped_reward"]["w_p2p"] == 0.2


def test_coding_agent_grade_falls_back_to_pytest_parser_for_unknown_repo():
    from examples.coding_agent_rl import swebench_eval

    grade = swebench_eval.grade_swebench_eval(
        repo="qontract-reconcile",
        instance_id="qontract-reconcile_pr1",
        fail_to_pass=["tests/test_reconcile.py::test_fix"],
        pass_to_pass=["tests/test_reconcile.py::test_existing"],
        stdout=(
            "tests/test_reconcile.py::test_existing PASSED [ 50%]\n"
            "tests/test_reconcile.py::test_fix PASSED [100%]\n"
        ),
        stderr="",
    )

    assert grade is not None
    assert grade["parser"] == "swe_pytest_fallback"
    assert grade["resolved"] is True
    assert grade["reward"] == 1.0
    assert grade["reward_tests_status"]["FAIL_TO_PASS"]["failure"] == []
    assert grade["reward_tests_status"]["PASS_TO_PASS"]["failure"] == []


def test_coding_agent_grade_reports_parser_error_for_unknown_unparseable_repo():
    from examples.coding_agent_rl import swebench_eval

    grade = swebench_eval.grade_swebench_eval(
        repo="qontract-reconcile",
        instance_id="qontract-reconcile_pr1",
        fail_to_pass=["tests/test_reconcile.py::test_fix"],
        pass_to_pass=["tests/test_reconcile.py::test_existing"],
        stdout="2 passed in 0.12s\n",
        stderr="",
    )

    assert grade is not None
    assert grade["reward"] == 0.0
    assert grade["resolved"] is False
    assert grade["parser_error"]["type"] == "missing_repo_parser"
    assert grade["parser_error"]["repo"] == "qontract-reconcile"
    assert grade["reward_tests_status"]["FAIL_TO_PASS"]["failure"] == ["tests/test_reconcile.py::test_fix"]


def test_coding_agent_official_grade_matches_gold_verifier_pytest_parser():
    from examples.coding_agent_rl import swebench_eval

    mod = load_module()
    kwargs = {
        "log_parser": "parse_log_pytest",
        "fail_to_pass": ["tests/test_reconcile.py::test_fix"],
        "pass_to_pass": ["tests/test_reconcile.py::test_existing"],
        "stdout": (
            "tests/test_reconcile.py::test_existing PASSED [ 50%]\n"
            "tests/test_reconcile.py::test_fix PASSED [100%]\n"
        ),
        "stderr": "",
    }

    rollout_grade = swebench_eval.grade_official_eval(**kwargs)
    verifier_grade = mod.grade_official_eval(**kwargs)

    assert rollout_grade is not None
    assert verifier_grade is not None
    assert rollout_grade["parser"] == verifier_grade["parser"] == "parse_log_pytest"
    assert rollout_grade["resolved"] is verifier_grade["resolved"] is True
    assert rollout_grade["official_tests_status"] == verifier_grade["official_tests_status"]
    assert rollout_grade["status_map"] == verifier_grade["status_map"]


def test_shaped_testexec_reward_sanitizes_inputs_and_clamps(monkeypatch):
    from examples.coding_agent_rl import swebench_eval

    assert swebench_eval._compute_shaped_testexec_reward(True, 0.0, 0.0) == 1.0
    assert swebench_eval._compute_shaped_testexec_reward(False, float("nan"), float("inf")) == 0.0

    monkeypatch.setenv("SLIME_TESTEXEC_REWARD_W_F2P", "1.5")
    monkeypatch.setenv("SLIME_TESTEXEC_REWARD_W_P2P", "1.5")
    assert swebench_eval._compute_shaped_testexec_reward(False, 1.0, 1.0) == 1.0

    monkeypatch.setenv("SLIME_TESTEXEC_REWARD_W_F2P", "-1.0")
    monkeypatch.setenv("SLIME_TESTEXEC_REWARD_W_P2P", "0.0")
    assert swebench_eval._compute_shaped_testexec_reward(False, 1.0, 1.0) == 0.0


def test_grade_swebench_eval_parses_pytest_progress_suffix_lines():
    mod = load_module()

    grade = mod.grade_swebench_eval(
        repo="astropy/astropy",
        instance_id="astropy__astropy-7671",
        fail_to_pass=["astropy/utils/tests/test_introspection.py::test_minversion"],
        pass_to_pass=[
            "astropy/utils/tests/test_introspection.py::test_pkg_finder",
            "astropy/utils/tests/test_introspection.py::test_find_current_mod",
            "astropy/utils/tests/test_introspection.py::test_find_mod_objs",
        ],
        stdout=(
            "astropy/utils/tests/test_introspection.py::test_pkg_finder \x1b[32mPASSED\x1b[0m\x1b[32m [ 25%]\x1b[0m\n"
            "astropy/utils/tests/test_introspection.py::test_find_current_mod \x1b[32mPASSED\x1b[0m\x1b[32m [ 50%]\x1b[0m\n"
            "astropy/utils/tests/test_introspection.py::test_find_mod_objs \x1b[32mPASSED\x1b[0m\x1b[32m [ 75%]\x1b[0m\n"
            "astropy/utils/tests/test_introspection.py::test_minversion \x1b[32mPASSED\x1b[0m\x1b[32m [100%]\x1b[0m\n"
        ),
        stderr="",
    )

    assert grade is not None
    assert grade["resolved"] is True
    assert grade["reward"] == 1.0
    assert grade["status_map"]["astropy/utils/tests/test_introspection.py::test_minversion"] == "PASSED"
    assert grade["tests_status"]["FAIL_TO_PASS"]["failure"] == []
    assert grade["tests_status"]["PASS_TO_PASS"]["failure"] == []


def test_grade_swebench_eval_falls_back_for_status_after_pytest_nodeid_lines():
    mod = load_module()

    grade = mod.grade_swebench_eval(
        repo="pydata/xarray",
        instance_id="pydata__xarray-2905",
        fail_to_pass=["xarray/tests/test_variable.py::TestAsCompatibleData::test_unsupported_type"],
        pass_to_pass=["xarray/tests/test_variable.py::TestVariable::test_properties"],
        stdout=(
            "xarray/tests/test_variable.py::TestVariable::test_properties PASSED [  1%]\n"
            "xarray/tests/test_variable.py::TestAsCompatibleData::test_unsupported_type PASSED [100%]\n"
            "==================== 2 passed in 0.12s ====================\n"
        ),
        stderr="",
    )

    assert grade is not None
    assert grade["resolved"] is True
    assert grade["reward"] == 1.0
    assert grade["status_map"]["xarray/tests/test_variable.py::TestAsCompatibleData::test_unsupported_type"] == "PASSED"
    assert grade["tests_status"]["FAIL_TO_PASS"]["failure"] == []
    assert grade["tests_status"]["PASS_TO_PASS"]["failure"] == []


def test_grade_swebench_eval_uses_swe_style_parser_for_matplotlib_verbose_lines():
    mod = load_module()

    grade = mod.grade_swebench_eval(
        repo="matplotlib/matplotlib",
        instance_id="matplotlib__matplotlib-18869",
        fail_to_pass=["lib/matplotlib/tests/test_axes.py::test_fixed_aspect"],
        pass_to_pass=["lib/matplotlib/tests/test_axes.py::test_twinx"],
        stdout=(
            "lib/matplotlib/tests/test_axes.py::test_twinx PASSED [ 50%]\n"
            "lib/matplotlib/tests/test_axes.py::test_fixed_aspect PASSED [100%]\n"
            "==================== 2 passed in 0.12s ====================\n"
        ),
        stderr="",
    )

    assert grade is not None
    assert grade["resolved"] is True
    assert grade["reward"] == 1.0
    assert grade["parser"] == "parse_log_matplotlib+swe_pytest"
    assert grade["tests_status"]["FAIL_TO_PASS"]["failure"] == []
    assert grade["tests_status"]["PASS_TO_PASS"]["failure"] == []


def test_progress_line_reports_counts_rate_eta_and_bar():
    mod = load_module()

    line = mod.format_progress_line(
        done=5,
        total=10,
        resolved=3,
        applied=4,
        timed_out=1,
        errors=2,
        elapsed=2.5,
    )

    assert "[gold-eval progress]" in line
    assert "5/10" in line
    assert "50.0%" in line
    assert "resolved=3" in line
    assert "applied=4" in line
    assert "timed_out=1" in line
    assert "errors=2" in line
    assert "rate=2.00/s" in line
    assert "eta=2.5s" in line
    assert "[" in line and "]" in line


def test_write_streamed_result_appends_result_and_failure_immediately(tmp_path):
    mod = load_module()
    output_dir = tmp_path / "stream"
    mod.prepare_stream_files(output_dir, num_repeats=1)

    rec = mod.write_streamed_result(
        output_dir,
        {
            "row_index": 7,
            "run_idx": 1,
            "instance_id": "sympy__sympy-1",
            "repo": "sympy/sympy",
            "gold_patch": "diff --git a/a.py b/a.py\n",
            "swe_smith_bug_patch": "",
            "swepro": None,
        },
        {
            "test_resolved": False,
            "applied_cleanly": True,
            "test_timed_out": False,
            "test_error": "AssertionError",
            "test_stdout_tail": "stdout tail",
            "test_stderr_tail": "stderr tail",
        },
    )

    assert "gold_patch" not in rec
    result_lines = (output_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    run_lines = (output_dir / "results_run_1.jsonl").read_text(encoding="utf-8").splitlines()
    failure_lines = (output_dir / "failures.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(result_lines) == 1
    assert len(run_lines) == 1
    assert len(failure_lines) == 1
    failure = json.loads(failure_lines[0])
    assert failure["instance_id"] == "sympy__sympy-1"
    assert failure["test_stdout_tail"] == "stdout tail"
    assert failure["test_stderr_tail"] == "stderr tail"


@pytest.mark.anyio
async def test_run_gold_eval_records_eval_stdout_stderr_tail():
    mod = load_module()

    class FakeRolloutSandbox:
        async def initialize_swe_workspace(self, *args, **kwargs):
            return True

        async def _apply_diff(self, *args, **kwargs):
            return True

        async def _run_eval_cmd(self, *args, **kwargs):
            return 0.0, False, "x" * 5000 + "pytest failure stdout", "y" * 5000 + "pytest failure stderr"

    result = {
        "reward": 0.0,
        "test_resolved": False,
        "applied_cleanly": False,
        "test_timed_out": False,
        "test_attempts": 1,
    }

    out = await mod._run_gold_eval_in_sandbox(
        object(),
        FakeRolloutSandbox(),
        {
            "workdir": "/testbed",
            "gold_patch": "diff --git a/a.py b/a.py\n",
            "eval_cmd": "python -m pytest -q",
        },
        result,
        timeout_sec=600,
    )

    assert out["test_resolved"] is False
    assert out["test_stdout_tail"].endswith("pytest failure stdout")
    assert out["test_stderr_tail"].endswith("pytest failure stderr")
    assert len(out["test_stdout_tail"]) <= 4096
    assert len(out["test_stderr_tail"]) <= 4096


@pytest.mark.anyio
async def test_run_gold_eval_uses_swebench_parser_report_instead_of_exit_code():
    mod = load_module()

    class FakeRolloutSandbox:
        async def initialize_swe_workspace(self, *args, **kwargs):
            return True

        async def _apply_diff(self, *args, **kwargs):
            return True

        async def _run_eval_cmd(self, *args, **kwargs):
            return (
                0.0,
                False,
                (
                    "test_point E\n"
                    "test_point3D ok\n"
                    "test_Point2D ok\n"
                    "test_issue_9214 ok\n"
                    "test_issue_11617 ok\n"
                    "test_transform ok\n"
                    "RecursionError: maximum recursion depth exceeded in comparison\n"
                ),
                "",
            )

    result = {
        "reward": 0.0,
        "test_resolved": False,
        "applied_cleanly": False,
        "test_timed_out": False,
        "test_attempts": 1,
    }

    out = await mod._run_gold_eval_in_sandbox(
        object(),
        FakeRolloutSandbox(),
        {
            "instance_id": "sympy__sympy-11618",
            "repo": "sympy/sympy",
            "workdir": "/testbed",
            "gold_patch": "diff --git a/a.py b/a.py\n",
            "eval_cmd": "bin/test -C --verbose sympy/geometry/tests/test_point.py",
            "fail_to_pass": ["test_issue_11617"],
            "pass_to_pass": ["test_point3D", "test_Point2D", "test_issue_9214", "test_transform"],
        },
        result,
        timeout_sec=600,
    )

    assert out["test_resolved"] is True
    assert out["reward"] == 1.0
    assert out["swebench_grade"]["parser"] == "parse_log_sympy"
    assert out["swebench_grade"]["tests_status"]["PASS_TO_PASS"]["failure"] == []


@pytest.mark.anyio
async def test_evaluate_gold_job_records_cleanup_timeout_without_losing_eval_result(monkeypatch):
    mod = load_module()
    from examples.coding_agent_rl import sandbox as rollout_sandbox

    class HangingSandbox:
        async def __aenter__(self):
            return object()

        async def __aexit__(self, exc_type, exc, tb):
            await asyncio.sleep(60)

    async def initialize_swe_workspace(*args, **kwargs):
        return True

    async def apply_diff(*args, **kwargs):
        return True

    async def run_eval_cmd(*args, **kwargs):
        return 1.0, True, "passed", ""

    monkeypatch.setattr(rollout_sandbox, "make_sandbox", lambda image: HangingSandbox())
    monkeypatch.setattr(rollout_sandbox, "initialize_swe_workspace", initialize_swe_workspace)
    monkeypatch.setattr(rollout_sandbox, "_apply_diff", apply_diff)
    monkeypatch.setattr(rollout_sandbox, "_run_eval_cmd", run_eval_cmd)

    out = await mod.evaluate_gold_job(
        {
            "image": "image",
            "workdir": "/testbed",
            "gold_patch": "diff --git a/a.py b/a.py\n",
            "eval_cmd": "python -m pytest -q",
        },
        timeout_sec=1,
        cleanup_timeout_sec=0.01,
    )

    assert out["test_resolved"] is True
    assert out["reward"] == 1.0
    assert out["sandbox_cleanup_timed_out"] is True
    assert "sandbox cleanup timed out" in out["sandbox_cleanup_error"]


def test_build_eval_jobs_loads_gold_patch_from_source_parquet(tmp_path):
    mod = load_module()
    parquet = tmp_path / "source.parquet"
    pd.DataFrame(
        [
            {
                "data_source": "swe_bench_verified",
                "extra_info": {"instance_id": "django__django-11099"},
                "reward_model": {"ground_truth": {"gold_patch": "diff --git a/x b/x\n+fix\n"}},
            }
        ]
    ).to_parquet(parquet)
    rows = [
        {
            "label": "django__django-11099",
            "metadata": {
                "instance_id": "django__django-11099",
                "image": "swebench/image:latest",
                "workdir": "/testbed",
                "eval_cmd": "python -m pytest -q",
                "cc_source": {
                    "data_path": str(parquet),
                    "instance_index": 0,
                },
            },
        }
    ]

    jobs, missing = mod.build_eval_jobs(rows, num_repeats=1, source_parquet="")

    assert missing == []
    assert jobs[0]["gold_patch"] == "diff --git a/x b/x\n+fix\n"
    assert jobs[0]["source_data_source"] == "swe_bench_verified"


def test_build_eval_jobs_preserves_swebench_base_commit():
    mod = load_module()
    rows = [
        {
            "label": "matplotlib__matplotlib-25287",
            "metadata": {
                "instance_id": "matplotlib__matplotlib-25287",
                "image": "image",
                "workdir": "/testbed",
                "gold_patch": "diff --git a/lib/matplotlib/axes/_axes.py b/lib/matplotlib/axes/_axes.py\n",
                "swebench": {
                    "repo": "matplotlib/matplotlib",
                    "version": "3.7",
                    "base_commit": "f8ffce6d44127d4ea7d6491262ab30046b03294b",
                    "test_patch_b64": mod._b64(
                        "diff --git a/lib/matplotlib/tests/test_axes.py b/lib/matplotlib/tests/test_axes.py\n"
                    ),
                    "fail_to_pass": ["lib/matplotlib/tests/test_axes.py::test_new"],
                    "pass_to_pass": [],
                },
            },
        }
    ]

    jobs, missing = mod.build_eval_jobs(rows, num_repeats=1, source_parquet="")

    assert missing == []
    assert jobs[0]["base_commit"] == "f8ffce6d44127d4ea7d6491262ab30046b03294b"
    assert "git checkout f8ffce6d44127d4ea7d6491262ab30046b03294b lib/matplotlib/tests/test_axes.py || true" in jobs[0]["eval_cmd"]


def test_build_eval_jobs_runs_swerebenchv2_official_eval_as_root():
    mod = load_module()
    rows = [
        {
            "label": "php__pie-103",
            "metadata": {
                "instance_id": "php__pie-103",
                "data_source": "swe_rebench_v2",
                "image": "image",
                "workdir": "/repo",
                "gold_patch": "diff --git a/a.php b/a.php\n",
                "official_eval": {
                    "test_cmd": ["su nonroot -c 'vendor/bin/phpunit'"],
                    "log_parser": "parse_log_phpunit",
                },
                "swebench": {
                    "fail_to_pass": ["UnitTest::testFix"],
                    "pass_to_pass": [],
                },
            },
        }
    ]

    jobs, missing = mod.build_eval_jobs(rows, num_repeats=1, source_parquet="")

    assert missing == []
    assert jobs[0]["eval_user"] == "root"


@pytest.mark.anyio
async def test_run_gold_eval_records_apply_failure_diagnostics():
    mod = load_module()

    class FakeEv:
        def __init__(self):
            self.commands = []
            self.files = {}

        async def write_file(self, path, body, user=None):
            self.files[path] = (body, user)

        async def exec(self, cmd, **kwargs):
            self.commands.append(cmd)
            return 1, "apply stdout detail", "error: patch failed: src/file.py:12"

    class FakeRolloutSandbox:
        async def initialize_swe_workspace(self, *args, **kwargs):
            return True

        async def _apply_diff(self, *args, **kwargs):
            return False

    result = {"reward": 0.0, "test_resolved": False, "applied_cleanly": False, "test_timed_out": False}

    out = await mod._run_gold_eval_in_sandbox(
        FakeEv(),
        FakeRolloutSandbox(),
        {
            "workdir": "/repo",
            "gold_patch": "diff --git a/src/file.py b/src/file.py\n",
            "eval_cmd": "python -m pytest",
        },
        result,
        timeout_sec=10,
    )

    assert out["applied_cleanly"] is False
    assert out["test_stdout_tail"] == "apply stdout detail"
    assert out["test_stderr_tail"] == "error: patch failed: src/file.py:12"
    assert out["test_error"] == "gold patch did not apply"


@pytest.mark.anyio
async def test_run_gold_eval_applies_gold_patch_with_space_change_tolerance():
    mod = load_module()
    apply_commands = []

    class FakeEv:
        async def write_file(self, path, body, user=None):
            pass

        async def exec(self, cmd, **kwargs):
            apply_commands.append(cmd)
            if "--ignore-space-change" in cmd:
                return 0, "applied with whitespace tolerance", ""
            return 1, "", "different line endings"

    class FakeRolloutSandbox:
        async def initialize_swe_workspace(self, *args, **kwargs):
            return True

        async def _apply_diff(self, *args, **kwargs):
            return False

        async def _run_eval_cmd(self, *args, **kwargs):
            return 1.0, True, "PASSED tests/test_example.py::test_ok", ""

    result = {"reward": 0.0, "test_resolved": False, "applied_cleanly": False, "test_timed_out": False}

    out = await mod._run_gold_eval_in_sandbox(
        FakeEv(),
        FakeRolloutSandbox(),
        {
            "workdir": "/repo",
            "gold_patch": "diff --git a/tests/test_interface.py b/tests/test_interface.py\n",
            "eval_cmd": "python -m pytest",
        },
        result,
        timeout_sec=10,
    )

    assert out["applied_cleanly"] is True
    assert any("--ignore-space-change" in cmd for cmd in apply_commands)


@pytest.mark.anyio
async def test_run_gold_eval_retries_patch_after_line_ending_normalization():
    mod = load_module()
    commands = []
    patch_attempts = 0

    class FakeEv:
        async def write_file(self, path, body, user=None):
            pass

        async def exec(self, cmd, **kwargs):
            nonlocal patch_attempts
            commands.append(cmd)
            if "patch -p1" in cmd:
                patch_attempts += 1
                if patch_attempts == 1:
                    return 1, "Hunk #1 FAILED at 238 (different line endings).", ""
                return 0, "patching file tests/test_interface.py", ""
            if "git apply" in cmd:
                return 1, "", "error: patch failed: tests/test_interface.py:238"
            return 0, "", ""

    class FakeRolloutSandbox:
        async def initialize_swe_workspace(self, *args, **kwargs):
            return True

        async def _apply_diff(self, *args, **kwargs):
            return False

        async def _run_eval_cmd(self, *args, **kwargs):
            return 1.0, True, "PASSED tests/test_example.py::test_ok", ""

    result = {"reward": 0.0, "test_resolved": False, "applied_cleanly": False, "test_timed_out": False}

    out = await mod._run_gold_eval_in_sandbox(
        FakeEv(),
        FakeRolloutSandbox(),
        {
            "workdir": "/repo",
            "gold_patch": "diff --git a/tests/test_interface.py b/tests/test_interface.py\n",
            "eval_cmd": "python -m pytest",
        },
        result,
        timeout_sec=10,
    )

    assert out["applied_cleanly"] is True
    assert any("Path('.').rglob('*')" in cmd for cmd in commands)
    assert patch_attempts == 2


@pytest.mark.anyio
async def test_run_gold_eval_resets_to_base_commit_before_applying_gold_patch(monkeypatch):
    mod = load_module()
    calls = []

    class FakeEv:
        async def exec(self, cmd, **kwargs):
            calls.append(("exec", cmd))
            return 0, "", ""

    class FakeRolloutSandbox:
        async def initialize_swe_workspace(self, *args, **kwargs):
            calls.append(("init", None))
            return True

        async def _apply_diff(self, *args, **kwargs):
            calls.append(("apply", kwargs if kwargs else args))
            return True

        async def _run_eval_cmd(self, *args, **kwargs):
            calls.append(("eval", args))
            return 1.0, True, "PASSED tests/test_x.py::test_y", ""

    result = {"reward": 0.0, "test_resolved": False, "applied_cleanly": False, "test_timed_out": False}

    out = await mod._run_gold_eval_in_sandbox(
        FakeEv(),
        FakeRolloutSandbox(),
        {
            "workdir": "/testbed",
            "base_commit": "abc123",
            "gold_patch": "diff --git a/a.py b/a.py\n",
            "eval_cmd": "pytest -rA tests/test_x.py",
        },
        result,
        timeout_sec=10,
    )

    assert out["base_reset_cleanly"] is True
    assert calls[0] == ("init", None)
    assert calls[1] == ("exec", "cd /testbed && git reset --hard abc123")
    assert calls[2][0] == "apply"


@pytest.mark.anyio
async def test_run_gold_eval_forwards_eval_user_to_rollout_sandbox():
    mod = load_module()
    eval_kwargs = {}

    class FakeEv:
        async def exec(self, cmd, **kwargs):
            return 0, "", ""

    class FakeRolloutSandbox:
        async def initialize_swe_workspace(self, *args, **kwargs):
            return True

        async def _apply_diff(self, *args, **kwargs):
            return True

        async def _run_eval_cmd(self, *args, **kwargs):
            eval_kwargs.update(kwargs)
            return 1.0, True, "UnitTest::testFix PASSED", ""

    result = {"reward": 0.0, "test_resolved": False, "applied_cleanly": False, "test_timed_out": False}

    await mod._run_gold_eval_in_sandbox(
        FakeEv(),
        FakeRolloutSandbox(),
        {
            "workdir": "/repo",
            "gold_patch": "diff --git a/a.php b/a.php\n",
            "eval_cmd": "su nonroot -c 'vendor/bin/phpunit'",
            "eval_user": "root",
        },
        result,
        timeout_sec=10,
    )

    assert eval_kwargs["run_user"] == "root"


def test_build_eval_jobs_for_swesmith_initializes_bug_then_uses_reversed_fix():
    mod = load_module()
    bug_patch = (
        "diff --git a/src/foo.py b/src/foo.py\n"
        "--- a/src/foo.py\n"
        "+++ b/src/foo.py\n"
        "@@ -1,3 +1,3 @@\n"
        " def f():\n"
        "-    return 1\n"
        "+    return 2\n"
    )
    rows = [
        {
            "label": "repo__repo.func__abc",
            "data_source": "swe_smith",
            "reward_model": {"gold_patch": bug_patch},
            "metadata": {
                "instance_id": "repo__repo.func__abc",
                "data_source": "swe_smith",
                "image": "image",
                "workdir": "/testbed",
                "eval_cmd": "python -m pytest -q",
            },
        }
    ]

    jobs, missing = mod.build_eval_jobs(rows, num_repeats=1, source_parquet="")

    assert missing == []
    assert jobs[0]["swe_smith_bug_patch"] == bug_patch
    assert jobs[0]["gold_patch"] == mod.reverse_patch(bug_patch)
    assert jobs[0]["source_data_source"] == "swe_smith"


def test_timing_summary_reports_percentiles_and_slowest_instances():
    mod = load_module()
    records = [
        {
            "instance_id": "fast",
            "run_idx": 1,
            "reward_result": {
                "test_resolved": True,
                "wall_elapsed_sec": 10.0,
                "provision_elapsed_sec": 2.0,
                "setup_elapsed_sec": 1.5,
                "eval_script_elapsed_sec": 7.0,
                "grade_elapsed_sec": 1.0,
                "test_attempts": 1,
            },
        },
        {
            "instance_id": "slow",
            "run_idx": 1,
            "reward_result": {
                "test_resolved": False,
                "wall_elapsed_sec": 30.0,
                "provision_elapsed_sec": 5.0,
                "setup_elapsed_sec": 3.5,
                "eval_script_elapsed_sec": 20.0,
                "grade_elapsed_sec": 2.0,
                "test_timed_out": True,
                "test_attempts": 2,
            },
        },
    ]

    summary, slowest = mod.build_timing_summary(
        records,
        elapsed_seconds=35.0,
        total_tasks=2,
        slowest_limit=1,
    )

    assert summary["total_tasks"] == 2
    assert summary["resolved_tasks"] == 1
    assert summary["timed_out_tasks"] == 1
    assert summary["throughput_tasks_per_sec"] == 2 / 35.0
    assert summary["wall_elapsed_sec"]["p50"] == 20.0
    assert summary["wall_elapsed_sec"]["max"] == 30.0
    assert summary["phase_totals_sec"]["provision"] == 7.0
    assert summary["phase_totals_sec"]["setup"] == 5.0
    assert summary["phase_totals_sec"]["eval_script"] == 27.0
    assert slowest == [
        {
            "instance_id": "slow",
            "run_idx": 1,
            "wall_elapsed_sec": 30.0,
            "provision_elapsed_sec": 5.0,
            "setup_elapsed_sec": 3.5,
            "apply_elapsed_sec": 0.0,
            "eval_script_elapsed_sec": 20.0,
            "grade_elapsed_sec": 2.0,
            "test_resolved": False,
            "test_timed_out": True,
            "test_attempts": 2,
        }
    ]
