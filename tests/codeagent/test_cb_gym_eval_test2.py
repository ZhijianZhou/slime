from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "examples" / "claudecode-ags" / "cb-gym-test" / "cb_gym_ags_eval_test2.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("cb_gym_ags_eval_test2", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_baseline_checks_require_f2p_failures_and_p2p_passes():
    mod = _load_script()

    checks = mod.baseline_checks(
        {
            "overall": 0.7,
            "tests_passed": 7,
            "tests_failed": 3,
            "tests_errors": 0,
            "tests_total": 10,
            "f2p": {"total": 3, "passed": 0, "failed": 3},
            "p2p": {"total": 7, "passed": 7, "failed": 0},
        },
        f2p_count=3,
        p2p_count=7,
    )

    assert checks == {
        "f2p_parser_present": True,
        "p2p_parser_present": True,
        "f2p_total_matches_targets": True,
        "p2p_total_matches_targets": True,
        "f2p_failed": True,
        "p2p_normal": True,
        "not_solved": True,
    }


def test_gold_checks_require_all_targets_to_pass():
    mod = _load_script()

    checks = mod.gold_checks(
        {
            "overall": 1.0,
            "tests_passed": 10,
            "tests_failed": 0,
            "tests_errors": 0,
            "tests_total": 10,
            "f2p": {"total": 3, "passed": 3, "failed": 0},
            "p2p": {"total": 7, "passed": 7, "failed": 0},
        },
        f2p_count=3,
        p2p_count=7,
    )

    assert checks == {
        "f2p_parser_present": True,
        "p2p_parser_present": True,
        "f2p_total_matches_targets": True,
        "p2p_total_matches_targets": True,
        "f2p_all_pass": True,
        "p2p_all_pass": True,
        "no_failures": True,
        "solved": True,
    }
