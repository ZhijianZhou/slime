from __future__ import annotations

import os
import re
from types import SimpleNamespace
from typing import Any


_TEST_ID_TIMING_SUFFIX_RE = re.compile(r"\s*\[\s*\d+(?:\.\d+)?\s*(?:ms|s)\s*\]\s*$", re.IGNORECASE)
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_PYTEST_PROGRESS_SUFFIX_RE = re.compile(r"\s+\[\s*\d+%\]\s*$", re.MULTILINE)
_PYTEST_STATUS_VALUES = ("FAILED", "PASSED", "SKIPPED", "ERROR", "XFAIL")
_PYTEST_STATUS_PATTERN = "|".join(_PYTEST_STATUS_VALUES)
_SWE_PYTEST_STATUS_FIRST_RE = re.compile(
    rf"^\s*(?P<status>{_PYTEST_STATUS_PATTERN})\s+(?P<test_id>.+?)\s*$"
)
_SWE_PYTEST_NODEID_FIRST_RE = re.compile(
    rf"^\s*(?P<test_id>.+?)\s+(?P<status>{_PYTEST_STATUS_PATTERN})(?:\s+.*)?$"
)
_PASS_STATUSES = {"PASSED", "XFAIL"}


def parse_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return value if isinstance(value, list) else []


def _normalize_reward_test_id(name: str) -> str:
    if not isinstance(name, str):
        return name
    return _TEST_ID_TIMING_SUFFIX_RE.sub("", name).strip()


def _status_for_test_id(test_id: str, status_map: dict[str, str]) -> str | None:
    if test_id in status_map:
        return status_map[test_id]
    normalized = _normalize_reward_test_id(test_id)
    return status_map.get(normalized)


def _reward_bucket_report(status_map: dict[str, str], test_ids: list[str]) -> dict[str, Any]:
    success: list[str] = []
    failure: list[str] = []
    for test_id in test_ids:
        status = _status_for_test_id(test_id, status_map)
        if status in _PASS_STATUSES:
            success.append(test_id)
        else:
            # Match the reward harness: absent parser keys count as failures
            # for F2P/P2P lookup.
            failure.append(test_id)
    total = len(test_ids)
    return {
        "success": success,
        "failure": failure,
        "success_count": len(success),
        "failure_count": len(failure),
        "total": total,
        "pass_ratio": len(success) / total if total else 1.0,
    }


def reward_compatible_tests_report(
    status_map: dict[str, str],
    fail_to_pass: list[str],
    pass_to_pass: list[str],
) -> dict[str, Any]:
    return {
        "FAIL_TO_PASS": _reward_bucket_report(status_map, fail_to_pass),
        "PASS_TO_PASS": _reward_bucket_report(status_map, pass_to_pass),
    }


def _normalize_parser_log(log: str) -> str:
    log = _ANSI_ESCAPE_RE.sub("", log)
    return _PYTEST_PROGRESS_SUFFIX_RE.sub("", log)


def _looks_like_swe_pytest_test_id(test_id: str) -> bool:
    return "::" in test_id or bool(re.search(r"(^|/)[^/\s]+\.py(?::|$)", test_id))


def _clean_swe_pytest_test_id(test_id: str) -> str:
    return test_id.split(" - ", 1)[0].strip()


def _parse_swe_style_pytest_log(log: str) -> dict[str, str]:
    status_map: dict[str, str] = {}
    for line in log.splitlines():
        line = line.strip()
        if not line:
            continue
        match = _SWE_PYTEST_STATUS_FIRST_RE.match(line)
        if match is None:
            match = _SWE_PYTEST_NODEID_FIRST_RE.match(line)
        if match is None:
            continue
        test_id = _clean_swe_pytest_test_id(match.group("test_id"))
        if _looks_like_swe_pytest_test_id(test_id):
            status_map[test_id] = match.group("status")
    return status_map


def _merge_swe_style_pytest_statuses(status_map: dict[str, str], parser_log: str) -> bool:
    merged = False
    for test_id, status in _parse_swe_style_pytest_log(parser_log).items():
        if test_id not in status_map:
            status_map[test_id] = status
            merged = True
    return merged


def _f2p_pass_threshold() -> float:
    try:
        return float(os.environ.get("VERL_REWARD_F2P_THRESHOLD", "1.0"))
    except (TypeError, ValueError):
        return 1.0


def _p2p_pass_threshold() -> float:
    try:
        return float(os.environ.get("VERL_REWARD_P2P_THRESHOLD", "0.99"))
    except (TypeError, ValueError):
        return 0.99


def swebench_metadata_from_mapping(value: Any, *, instance_id: str = "") -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    repo = str(value.get("repo") or "")
    fail_to_pass = [str(x) for x in parse_list(value.get("fail_to_pass") or value.get("FAIL_TO_PASS"))]
    pass_to_pass = [str(x) for x in parse_list(value.get("pass_to_pass") or value.get("PASS_TO_PASS"))]
    if not repo or (not fail_to_pass and not pass_to_pass):
        return {}
    return {
        "repo": repo,
        "instance_id": str(value.get("instance_id") or instance_id or ""),
        "version": str(value.get("version") or ""),
        "fail_to_pass": fail_to_pass,
        "pass_to_pass": pass_to_pass,
    }


def grade_swebench_eval(
    *,
    repo: str,
    instance_id: str,
    fail_to_pass: list[str],
    pass_to_pass: list[str],
    stdout: str,
    stderr: str,
) -> dict[str, Any] | None:
    if not repo or (not fail_to_pass and not pass_to_pass):
        return None
    try:
        from swebench.harness.constants import FAIL_TO_PASS, PASS_TO_PASS, ResolvedStatus
        from swebench.harness.grading import get_eval_tests_report, get_resolution_status
        from swebench.harness.log_parsers import MAP_REPO_TO_PARSER
    except Exception:
        return None

    parser = MAP_REPO_TO_PARSER.get(repo)
    if parser is None:
        return None

    test_spec = SimpleNamespace(
        instance_id=instance_id,
        repo=repo,
        FAIL_TO_PASS=fail_to_pass,
        PASS_TO_PASS=pass_to_pass,
    )
    parser_log = _normalize_parser_log("\n".join([stdout or "", stderr or ""]))
    status_map = parser(parser_log, test_spec)
    parser_name = getattr(parser, "__name__", str(parser))
    # SWE-style rollout commands emit parser-visible pytest node ids in both
    # "PASSED path::test" and "path::test PASSED" forms. Merge this normalized
    # view after the repo-specific parser so special parsers can still own their
    # bespoke formats and failure details.
    if _merge_swe_style_pytest_statuses(status_map, parser_log):
        parser_name = f"{parser_name}+swe_pytest"
    gold_results = {
        FAIL_TO_PASS: fail_to_pass,
        PASS_TO_PASS: pass_to_pass,
    }
    report = get_eval_tests_report(status_map, gold_results)
    official_resolved = get_resolution_status(report) == ResolvedStatus.FULL.value
    reward_report = reward_compatible_tests_report(status_map, fail_to_pass, pass_to_pass)
    resolved = bool(
        reward_report["FAIL_TO_PASS"]["pass_ratio"] >= _f2p_pass_threshold()
        and reward_report["PASS_TO_PASS"]["pass_ratio"] >= _p2p_pass_threshold()
    )
    return {
        "resolved": bool(resolved),
        "reward": 1.0 if resolved else 0.0,
        "official_resolved": bool(official_resolved),
        "status_map": status_map,
        "tests_status": report,
        "reward_tests_status": reward_report,
        "parser": parser_name,
    }
