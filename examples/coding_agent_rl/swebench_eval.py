from __future__ import annotations

import importlib
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any


_TEST_ID_TIMING_SUFFIX_RE = re.compile(r"\s*\[\s*\d+(?:\.\d+)?\s*(?:ms|s)\s*\]\s*$", re.IGNORECASE)
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_OFFICIAL_ANSI_ESCAPE_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
_OFFICIAL_TIMING_NORMALIZE_RES = [
    re.compile(r"\s*\[\s*\d+(?:\.\d+)?\s*(?:ms|s)\s*\]\s*$", re.IGNORECASE),
    re.compile(r"\s+in\s+\d+(?:\.\d+)?\s+(?:msec|sec)\b", re.IGNORECASE),
    re.compile(r"\s*\(\s*\d+(?:\.\d+)?\s*(?:ms|s)\s*\)\s*$", re.IGNORECASE),
]
_PYTEST_PROGRESS_SUFFIX_RE = re.compile(r"\s+\[\s*\d+%\]\s*$", re.MULTILINE)
_PYTEST_STATUS_VALUES = ("FAILED", "PASSED", "SKIPPED", "ERROR", "XFAIL")
_PYTEST_STATUS_PATTERN = "|".join(_PYTEST_STATUS_VALUES)
_SWE_PYTEST_STATUS_FIRST_RE = re.compile(
    rf"^\s*(?P<status>{_PYTEST_STATUS_PATTERN})\s+(?P<test_id>.+?)\s*$"
)
_SWE_PYTEST_NODEID_FIRST_RE = re.compile(
    rf"^\s*(?P<test_id>.+?)\s+(?P<status>{_PYTEST_STATUS_PATTERN})(?:\s+.*)?$"
)
_OFFICIAL_PYTEST_NODEID_FIRST_STATUS_RE = re.compile(
    r"^(?P<test>\S+::\S+)\s+(?P<status>PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)(?:\s|\[|$)"
)
_OFFICIAL_PYTEST_STATUS_FIRST_STATUS_RE = re.compile(
    r"^(?P<status>PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\s+(?P<test>\S+::\S+)(?:\s|$)"
)
_JS_TOTAL_SUCCESS_RE = re.compile(r"\bTOTAL:\s*(\d+)\s+SUCCESS\b", re.IGNORECASE)
_PASS_STATUSES = {"PASSED", "XFAIL"}
DEFAULT_SWEREBENCH_V2_REF = Path(
    "/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/SWE/ref/SWE-rebench-V2"
)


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


def _pytest_space_truncated_test_id(test_id: str) -> str:
    if "::" not in test_id:
        return ""
    last_node_sep = test_id.rfind("::")
    param_start = test_id.find("[", last_node_sep)
    if param_start <= last_node_sep or not test_id.endswith("]"):
        return ""
    param_id = test_id[param_start + 1 : -1]
    if not any(ch.isspace() for ch in param_id):
        return ""
    if param_id and param_id[0].isspace():
        return test_id[: param_start + 1]
    tokens = param_id.split(None, 1)
    if not tokens:
        return ""
    return f"{test_id[:param_start + 1]}{tokens[0]}"


def _status_for_test_id(test_id: str, status_map: dict[str, str]) -> str | None:
    if test_id in status_map:
        return status_map[test_id]
    normalized = _normalize_reward_test_id(test_id)
    if normalized in status_map:
        return status_map[normalized]
    truncated = _pytest_space_truncated_test_id(normalized)
    if truncated:
        status = status_map.get(truncated)
        if status is not None:
            return status
    if normalized.endswith(":"):
        matching_statuses = [
            status
            for name, status in status_map.items()
            if name != normalized and name.startswith(normalized)
        ]
        if matching_statuses:
            bad_statuses = [status for status in matching_statuses if status not in _PASS_STATUSES]
            return bad_statuses[0] if bad_statuses else "PASSED"
    return None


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


def _normalize_official_test_name(name: str) -> str:
    for pattern in _OFFICIAL_TIMING_NORMALIZE_RES:
        name = pattern.sub("", name)
    return name.strip()


def _strip_official_ansi(text: str) -> str:
    return _OFFICIAL_ANSI_ESCAPE_RE.sub("", text)


def _parse_official_pytest_verbose_status(log: str) -> dict[str, str]:
    status_map: dict[str, str] = {}
    for raw_line in log.splitlines():
        line = _strip_official_ansi(raw_line).strip()
        match = _OFFICIAL_PYTEST_NODEID_FIRST_STATUS_RE.match(line) or _OFFICIAL_PYTEST_STATUS_FIRST_STATUS_RE.match(line)
        if match:
            status_map[match.group("test")] = match.group("status")
    return status_map


def _pytest_passed_summary_count(log: str) -> int:
    for raw_line in reversed(log.splitlines()):
        line = _strip_official_ansi(raw_line).strip()
        match = re.search(r"=+\s*(\d+)\s+passed\b([^=]*)\bin\s+[\d.]+s(?:\s+\([^)]+\))?\s*=+", line)
        if not match:
            continue
        tail = match.group(2).lower()
        if any(word in tail for word in ("failed", "error", "skipped", "xfailed", "xpassed")):
            continue
        return int(match.group(1))
    return 0


def _js_total_success_summary_count(log: str) -> int:
    count = 0
    for match in _JS_TOTAL_SUCCESS_RE.finditer(_strip_official_ansi(log)):
        count = int(match.group(1))
    return count


def _swerebench_log_parsers_module():
    root = Path(os.environ.get("SWEREBENCH_V2_REF", str(DEFAULT_SWEREBENCH_V2_REF)))
    for path in (root, root / "lib"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return importlib.import_module("agent.log_parsers")


def _official_parser(log_parser: str):
    if not log_parser:
        return None
    try:
        log_parsers = _swerebench_log_parsers_module()
    except Exception:
        return None
    parser = getattr(log_parsers, "NAME_TO_PARSER", {}).get(log_parser)
    if parser is None:
        parser = getattr(log_parsers, log_parser, None)
    return parser


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if not (out == out) or out in (float("inf"), float("-inf")):
        return default
    return out


def _resolve_shaped_testexec_weights() -> tuple[float, float]:
    return (
        _finite_float(os.environ.get("SLIME_TESTEXEC_REWARD_W_F2P"), 0.8),
        _finite_float(os.environ.get("SLIME_TESTEXEC_REWARD_W_P2P"), 0.2),
    )


def _compute_shaped_testexec_reward(
    resolved: bool,
    f2p_ratio: float,
    p2p_ratio: float,
) -> float:
    """Compute the shaped test-execution reward."""
    if resolved:
        return 1.0
    f2p = _finite_float(f2p_ratio)
    p2p = _finite_float(p2p_ratio)
    w_f2p, w_p2p = _resolve_shaped_testexec_weights()
    shaped = w_f2p * f2p + w_p2p * p2p
    if shaped < 0.0:
        return 0.0
    if shaped > 1.0:
        return 1.0
    return shaped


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


def grade_official_eval(
    *,
    log_parser: str,
    fail_to_pass: list[str],
    pass_to_pass: list[str],
    stdout: str,
    stderr: str,
) -> dict[str, Any] | None:
    parser = _official_parser(log_parser)
    if parser is None:
        return None
    parser_log = "\n".join([stdout or "", stderr or ""])
    status_map = parser(parser_log)
    if log_parser.startswith("parse_log_pytest"):
        status_map = {**status_map, **_parse_official_pytest_verbose_status(parser_log)}
    normalized_status_map = {
        _normalize_official_test_name(str(name)): str(status)
        for name, status in status_map.items()
    }
    f2p = [_normalize_official_test_name(str(x)) for x in fail_to_pass]
    p2p = [_normalize_official_test_name(str(x)) for x in pass_to_pass]
    target_tests = set(f2p) | set(p2p)

    def _target_status(test_id: str) -> str | None:
        status = normalized_status_map.get(test_id)
        if status is not None:
            return status
        truncated = _pytest_space_truncated_test_id(test_id)
        if truncated:
            status = normalized_status_map.get(truncated)
            if status is not None:
                return status
        if test_id.endswith(":"):
            matching_statuses = [
                status
                for name, status in normalized_status_map.items()
                if name != test_id and name.startswith(test_id)
            ]
            if matching_statuses:
                bad_statuses = [status for status in matching_statuses if status not in _PASS_STATUSES]
                return bad_statuses[0] if bad_statuses else "PASSED"
        return None

    target_bad_status_seen = any(
        (status := _target_status(test_id)) is not None and status not in _PASS_STATUSES
        for test_id in target_tests
    )
    summary_passed_count = _pytest_passed_summary_count(parser_log) if log_parser.startswith("parse_log_pytest") else 0
    js_total_success_count = _js_total_success_summary_count(parser_log) if log_parser.startswith("parse_log_js") else 0
    parser_bad_status_seen = any(status not in _PASS_STATUSES for status in normalized_status_map.values())
    can_trust_all_passed_summary = (
        summary_passed_count >= len(f2p) + len(p2p)
        and not target_bad_status_seen
    ) or (
        js_total_success_count > 0
        and not target_bad_status_seen
        and not parser_bad_status_seen
    )

    def _test_passed(test_id: str) -> bool:
        status = _target_status(test_id)
        return status in _PASS_STATUSES or (status is None and can_trust_all_passed_summary)

    f2p_passed = [test_id for test_id in f2p if _test_passed(test_id)]
    p2p_passed = [test_id for test_id in p2p if _test_passed(test_id)]
    f2p_failed = [test_id for test_id in f2p if test_id not in f2p_passed]
    p2p_failed = [test_id for test_id in p2p if test_id not in p2p_passed]
    f2p_ratio = len(f2p_passed) / len(f2p) if f2p else 1.0
    p2p_ratio = len(p2p_passed) / len(p2p) if p2p else 1.0
    resolved = bool(
        f2p_ratio >= _f2p_pass_threshold()
        and p2p_ratio >= _p2p_pass_threshold()
    )
    w_f2p, w_p2p = _resolve_shaped_testexec_weights()
    reward = _compute_shaped_testexec_reward(resolved, f2p_ratio, p2p_ratio)
    reward_tests_status = {
        "FAIL_TO_PASS": {
            "success": f2p_passed,
            "failure": f2p_failed,
            "success_count": len(f2p_passed),
            "failure_count": len(f2p_failed),
            "total": len(f2p),
            "pass_ratio": f2p_ratio,
        },
        "PASS_TO_PASS": {
            "success": p2p_passed,
            "failure": p2p_failed,
            "success_count": len(p2p_passed),
            "failure_count": len(p2p_failed),
            "total": len(p2p),
            "pass_ratio": p2p_ratio,
        },
    }
    return {
        "resolved": resolved,
        "reward": reward,
        "official_resolved": resolved,
        "parser": log_parser,
        "status_map": normalized_status_map,
        "pytest_passed_summary_count": summary_passed_count,
        "js_total_success_summary_count": js_total_success_count,
        "trusted_all_passed_summary": can_trust_all_passed_summary,
        "official_tests_status": {
            "FAIL_TO_PASS": {
                "success": f2p_passed,
                "failure": f2p_failed,
                "total": len(f2p),
            },
            "PASS_TO_PASS": {
                "success": p2p_passed,
                "failure": p2p_failed,
                "total": len(p2p),
            },
        },
        "tests_status": reward_tests_status,
        "reward_tests_status": reward_tests_status,
        "shaped_reward": {
            "f2p_ratio": f2p_ratio,
            "p2p_ratio": p2p_ratio,
            "w_f2p": w_f2p,
            "w_p2p": w_p2p,
        },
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
    parser_log = _normalize_parser_log("\n".join([stdout or "", stderr or ""]))
    parser_error: dict[str, Any] | None = None
    if parser is None:
        status_map = _parse_swe_style_pytest_log(parser_log)
        parser_name = "swe_pytest_fallback"
        if not status_map:
            parser_error = {
                "type": "missing_repo_parser",
                "repo": repo,
                "instance_id": instance_id,
                "message": "repo is absent from swebench parser map and generic pytest status parsing found no test statuses",
            }
    else:
        test_spec = SimpleNamespace(
            instance_id=instance_id,
            repo=repo,
            FAIL_TO_PASS=fail_to_pass,
            PASS_TO_PASS=pass_to_pass,
        )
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
    f2p_ratio = float(reward_report["FAIL_TO_PASS"]["pass_ratio"])
    p2p_ratio = float(reward_report["PASS_TO_PASS"]["pass_ratio"])
    resolved = bool(
        f2p_ratio >= _f2p_pass_threshold()
        and p2p_ratio >= _p2p_pass_threshold()
    )
    w_f2p, w_p2p = _resolve_shaped_testexec_weights()
    reward = _compute_shaped_testexec_reward(resolved, f2p_ratio, p2p_ratio)
    grade = {
        "resolved": bool(resolved),
        "reward": reward,
        "official_resolved": bool(official_resolved),
        "status_map": status_map,
        "tests_status": report,
        "reward_tests_status": reward_report,
        "shaped_reward": {
            "f2p_ratio": f2p_ratio,
            "p2p_ratio": p2p_ratio,
            "w_f2p": w_f2p,
            "w_p2p": w_p2p,
        },
        "parser": parser_name,
    }
    if parser_error is not None:
        grade["parser_error"] = parser_error
    return grade
