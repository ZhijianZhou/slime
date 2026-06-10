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
