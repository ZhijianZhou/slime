"""Build SWE-bench eval commands shared by rollout datasets and gold verifier."""

from __future__ import annotations

import base64
import json
import re
import shlex
from typing import Any


def _json_loads_maybe(value: Any) -> Any:
    if isinstance(value, str):
        return json.loads(value)
    return value


def _parse_list(value: Any) -> list[Any]:
    try:
        value = _json_loads_maybe(value)
    except Exception:
        return []
    return value if isinstance(value, list) else []


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _unb64(text: str) -> str:
    try:
        return base64.b64decode(text.encode("ascii")).decode("utf-8")
    except Exception:
        return ""


_DJANGO_UNITTEST_ID_RE = re.compile(r"^(?P<method>[A-Za-z_]\w*)\s+\((?P<class_path>[A-Za-z_][\w.]+)\)$")
_DIFF_TEST_PATH_RE = re.compile(r"^diff --git a/(.+?) b/(.+)$")
_NON_TEST_EXTS = frozenset(
    [
        ".json",
        ".png",
        ".csv",
        ".txt",
        ".md",
        ".jpg",
        ".jpeg",
        ".pkl",
        ".yml",
        ".yaml",
        ".toml",
    ]
)


def _dedupe(items: list[str]) -> list[str]:
    out: list[str] = []
    seen = set()
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _test_ids(fail_to_pass: list[str], pass_to_pass: list[str]) -> list[str]:
    return _dedupe([str(test_id) for test_id in [*fail_to_pass, *pass_to_pass] if test_id])


def _modified_files(patch: str) -> list[str]:
    files: list[str] = []
    for line in patch.splitlines():
        m = _DIFF_TEST_PATH_RE.match(line)
        if m:
            files.append(m.group(2))
    return _dedupe(files)


def _test_directives_from_patch(test_patch: str, *, repo: str) -> list[str]:
    if repo == "python/mypy":
        cases = re.findall(r"\[case ([^\]]+)\]", test_patch)
        if cases:
            return ["mypy/test/testcheck.py", "-k", " or ".join(cases)]

    directives = [
        path for path in _modified_files(test_patch) if not any(path.endswith(ext) for ext in _NON_TEST_EXTS)
    ]

    if repo == "django/django":
        transformed: list[str] = []
        for path in directives:
            if path.endswith(".py"):
                path = path[: -len(".py")]
            if path.startswith("tests/"):
                path = path[len("tests/") :]
            transformed.append(path.replace("/", "."))
        directives = transformed

    return _dedupe(directives)


def _django_modules_from_test_cases(test_cases: list[str]) -> list[str]:
    modules: list[str] = []
    for case in test_cases:
        m = _DJANGO_UNITTEST_ID_RE.match(str(case).strip())
        if not m:
            continue
        module = m.group("class_path").rsplit(".", 1)[0]
        if module:
            modules.append(module)
    return _dedupe(modules)


def _looks_like_pytest_directive(test_id: str) -> bool:
    return "::" in test_id or "/" in test_id or test_id.endswith(".py")


def _normalize_pytest_directive(test_id: str) -> str:
    if "::" in test_id and test_id.endswith("[]"):
        return test_id[:-2]
    if "::" in test_id:
        param_start = test_id.rfind("[")
        if param_start > test_id.rfind("::"):
            if not test_id.endswith("]"):
                return test_id[:param_start]
            param_id = test_id[param_start + 1 : -1]
            if any(ch.isspace() for ch in param_id):
                return test_id[:param_start]
    return test_id


def _quote_test_directive(directive: str) -> str:
    directive = str(directive)
    if len(directive) >= 2 and directive[0] == directive[-1] and directive[0] in {"'", '"'}:
        return directive
    return shlex.quote(directive)


def _append_test_directives(test_cmd: str, test_directives: list[str]) -> str:
    if not test_directives:
        return test_cmd
    return " ".join([test_cmd] + [_quote_test_directive(d) for d in test_directives])


def _swebench_specs(repo: str, version: str) -> dict[str, Any]:
    if not repo or not version:
        return {}
    try:
        from swebench.harness.constants import MAP_REPO_VERSION_TO_SPECS
    except Exception:
        return {}
    specs = MAP_REPO_VERSION_TO_SPECS.get(repo, {}).get(version, {})
    return specs if isinstance(specs, dict) else {}


def _spec_commands(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if item]
    return []


def _spec_pip_install_command(packages: list[str]) -> str:
    return "python -m pip install " + " ".join(shlex.quote(pkg) for pkg in packages)


_SAFE_SERVICE_RE = re.compile(r"^service\s+[A-Za-z0-9_.@-]+\s+(?:start|restart)\s*$")
_UNSAFE_NON_INSTALL_RE = re.compile(
    r"\b(?:apt-get|apt|yum|dnf|apk|pip|pip3|npm|yarn|pnpm|composer|bundle|gem|go\s+mod\s+download)\b"
)
_SAFE_JULIA_PKG_FUNCS = {"add", "develop", "instantiate"}


def _safe_export_prefix(command: str) -> str:
    parts = [part.strip() for part in command.split("&&")]
    exports: list[str] = []
    for part in parts:
        if not part.startswith("export "):
            break
        exports.append(part)
    return " && ".join(exports)


def _is_safe_julia_pkg_setup(command: str) -> bool:
    if not command.startswith("julia ") or "using Pkg" not in command:
        return False
    funcs = set(re.findall(r"\bPkg\.([A-Za-z_]\w*)\s*\(", command))
    return bool(funcs) and funcs <= _SAFE_JULIA_PKG_FUNCS


def _safe_non_install_setup_commands(commands: list[Any]) -> list[str]:
    safe_prefixes = ("sed ", "sed\t", "mv ", "mv\t", "cp ", "cp\t")
    safe: list[str] = []
    for command in commands:
        command = str(command).strip()
        if command.startswith("export "):
            exports = _safe_export_prefix(command)
            if exports:
                safe.append(exports)
            continue
        if _SAFE_SERVICE_RE.match(command):
            safe.append(command)
            continue
        if _is_safe_julia_pkg_setup(command):
            safe.append(command)
            continue
        if command.startswith(safe_prefixes) and not _UNSAFE_NON_INSTALL_RE.search(command):
            safe.append(command)
    return safe


def official_eval_cmd(official_eval: dict[str, Any]) -> str:
    """Build an official eval command used by converter, rollout, and gold verifier."""
    test_cmd = [str(x) for x in _parse_list(official_eval.get("test_cmd")) if str(x).strip()]
    if not test_cmd:
        return ""

    chunks = ["set -e"]
    f2p_script_b64 = str(official_eval.get("f2p_script_b64") or "")
    if f2p_script_b64:
        chunks.append(f"printf %s {shlex.quote(f2p_script_b64)} | base64 -d > test_fail_to_pass.py")

    test_patch_b64 = str(official_eval.get("test_patch_b64") or "")
    if test_patch_b64:
        chunks.append(f"printf %s {shlex.quote(test_patch_b64)} | base64 -d > /tmp/swe_test.patch")
        chunks.append("git apply -v --3way --recount --ignore-space-change --whitespace=nowarn /tmp/swe_test.patch")
        if str(official_eval.get("run_user") or "").strip() == "root":
            chunks.append(
                "if id agent >/dev/null 2>&1; then "
                "chown -R agent:agent . /tmp/slime-home /tmp/slime-node-tmp /tmp/slime-npm-cache "
                "/tmp/slime-config /tmp/slime-cache 2>/dev/null || true; "
                "chmod -R u+rwX,go+rwX . /tmp/slime-home /tmp/slime-node-tmp /tmp/slime-npm-cache "
                "/tmp/slime-config /tmp/slime-cache 2>/dev/null || true; "
                "fi"
            )

    install = _parse_list(official_eval.get("install"))
    if official_eval.get("install_in_eval", True):
        chunks.extend(str(x) for x in install if str(x).strip())
    else:
        chunks.extend(_safe_non_install_setup_commands(install))
    chunks.extend(test_cmd)
    return "; ".join(chunks)


_SAFE_PRE_INSTALL_PREFIXES = (
    "sed ",
    "sed\t",
    "echo ",
    "chmod ",
    "ln ",
    "git submodule",
    "git remote add",
    "git fetch",
    "[ -f ",
    "[ -d ",
)


def _safe_pre_install_commands(commands: list[str]) -> list[str]:
    safe: list[str] = []
    for command in commands:
        stripped = command.strip()
        if "/etc/" in stripped or "locale-gen" in stripped:
            continue
        if any(stripped.startswith(prefix) for prefix in _SAFE_PRE_INSTALL_PREFIXES):
            safe.append(command)
    return safe


def _safe_install_commands(repo: str, commands: list[str]) -> list[str]:
    safe: list[str] = []
    for command in commands:
        stripped = command.strip()
        if repo == "django/django" and stripped == "python setup.py install":
            continue
        safe.append(command)
    return safe


def _swebench_test_directives(
    *,
    test_ids: list[str],
    test_patch: str,
    repo: str,
) -> list[str]:
    if repo == "django/django":
        directives = _test_directives_from_patch(test_patch, repo=repo)
        if not directives:
            directives = _django_modules_from_test_cases(test_ids)
        return directives

    patch_directives = _test_directives_from_patch(test_patch, repo=repo)
    if patch_directives:
        return patch_directives

    directives = test_ids
    if not directives or all(not _looks_like_pytest_directive(test_id) for test_id in directives):
        directives = patch_directives or directives
    return _dedupe([_normalize_pytest_directive(directive) for directive in directives])


def _build_django_test_command(test_ids: list[str], test_patch: str) -> str:
    directives = _swebench_test_directives(test_ids=test_ids, test_patch=test_patch, repo="django/django")
    return _append_test_directives("./tests/runtests.py --verbosity=2", directives)


def _build_pytest_command(test_ids: list[str], test_patch: str, *, repo: str) -> str:
    directives = _swebench_test_directives(test_ids=test_ids, test_patch=test_patch, repo=repo)
    return _append_test_directives("python -m pytest -vv", directives)


def _pytest_parser_visible_command(test_cmd: str) -> str:
    """Make pytest output include node ids so SWE-bench parsers can grade it."""
    if "pytest" not in test_cmd:
        return test_cmd

    test_cmd = re.sub(r"(?<!\S)(?:-q|--quiet)(?!\S)", "", test_cmd)
    if re.search(r"(?<!\S)(?:-v+|--verbose)(?!\S)", test_cmd):
        return test_cmd

    pytest_invocation = re.compile(r"(^|[;&|]\s*)(python\s+-m\s+pytest|pytest)(?=\s|$)")
    updated = pytest_invocation.sub(lambda match: f"{match.group(1)}{match.group(2)} -vv", test_cmd, count=1)
    if updated != test_cmd:
        return updated
    return re.sub(r"(?<!\S)pytest(?=\s|$)", "pytest -vv", test_cmd, count=1)


def _is_legacy_astropy_pytest(repo: str, version: str, test_cmd: str) -> bool:
    if repo != "astropy/astropy" or "pytest" not in test_cmd:
        return False
    try:
        major = int(str(version).lstrip("v").split(".", 1)[0])
    except (TypeError, ValueError):
        return False
    return major == 3


def _legacy_astropy_pytest_compat_commands() -> list[str]:
    plugin = (
        "def _ignore_legacy_astropy_env_warnings():\n"
        "    import warnings\n"
        "    warnings.filterwarnings('ignore', category=DeprecationWarning)\n"
        "    try:\n"
        "        import pytest\n"
        "    except Exception:\n"
        "        return\n"
        "    warning_cls = getattr(pytest, 'PytestRemovedIn8Warning', None)\n"
        "    if warning_cls is not None:\n"
        "        warnings.filterwarnings('ignore', category=warning_cls)\n"
        "\n"
        "def pytest_configure(config):\n"
        "    _ignore_legacy_astropy_env_warnings()\n"
        "\n"
        "def pytest_collection(session):\n"
        "    _ignore_legacy_astropy_env_warnings()\n"
        "\n"
        "def pytest_runtest_setup(item):\n"
        "    _ignore_legacy_astropy_env_warnings()\n"
    )
    return [
        "mkdir -p /tmp/reward_pytest_compat",
        f"printf %s {shlex.quote(_b64(plugin))} | base64 -d > /tmp/reward_pytest_compat/reward_pytest_compat.py",
        'export PYTHONPATH="/tmp/reward_pytest_compat:${PYTHONPATH:-}"',
    ]


def _adjust_test_command_for_repo(test_cmd: str, *, repo: str, version: str) -> tuple[list[str], str]:
    if repo != "django/django" and "pytest" in test_cmd:
        test_cmd = _pytest_parser_visible_command(test_cmd)
    if _is_legacy_astropy_pytest(repo, version, test_cmd) and "reward_pytest_compat" not in test_cmd:
        return _legacy_astropy_pytest_compat_commands(), f"{test_cmd} -p reward_pytest_compat"
    return [], test_cmd


def build_eval_cmd(
    *,
    test_patch: str,
    fail_to_pass: list[str],
    pass_to_pass: list[str],
    repo: str = "",
    version: str = "",
    base_commit: str = "",
) -> str:
    test_ids = _test_ids(fail_to_pass, pass_to_pass)
    specs = _swebench_specs(repo, version)
    test_directives = _swebench_test_directives(test_ids=test_ids, test_patch=test_patch, repo=repo)
    chunks = ["set -e"]

    chunks.extend(_safe_pre_install_commands(_spec_commands(specs.get("pre_install"))))
    for command in _spec_commands(specs.get("eval_commands")):
        if command.strip().startswith("export "):
            chunks.append(command)

    pip_packages = _spec_commands(specs.get("pip_packages"))
    if pip_packages:
        chunks.append(_spec_pip_install_command(pip_packages))
    chunks.extend(_safe_install_commands(repo, _spec_commands(specs.get("install"))))

    if test_patch:
        test_files = _modified_files(test_patch)
        if base_commit and test_files:
            quoted_files = " ".join(shlex.quote(path) for path in test_files)
            chunks.append(f"git checkout {shlex.quote(base_commit)} {quoted_files} || true")
        chunks.append(f"printf %s {shlex.quote(_b64(test_patch))} | base64 -d > /tmp/swe_test.patch")
        chunks.append("git apply --whitespace=nowarn /tmp/swe_test.patch")

    test_commands = _spec_commands(specs.get("test_cmd"))
    if test_commands:
        chunks.extend(test_commands[:-1])
        test_command = _append_test_directives(test_commands[-1], test_directives)
    elif repo == "django/django":
        test_command = _build_django_test_command(test_ids, test_patch)
    else:
        test_command = _build_pytest_command(test_ids, test_patch, repo=repo)
    compat_commands, test_command = _adjust_test_command_for_repo(test_command, repo=repo, version=version)
    chunks.extend(compat_commands)
    chunks.append(test_command)
    return "; ".join(chunks)


def eval_cmd_from_swebench_metadata(swebench: dict[str, Any], fallback: str = "") -> str:
    test_patch = str(swebench.get("test_patch") or "")
    if not test_patch and swebench.get("test_patch_b64"):
        test_patch = _unb64(str(swebench.get("test_patch_b64") or ""))
    repo = str(swebench.get("repo") or "")
    if not test_patch or not repo:
        return fallback
    return build_eval_cmd(
        test_patch=test_patch,
        fail_to_pass=[str(x) for x in _parse_list(swebench.get("fail_to_pass", []))],
        pass_to_pass=[str(x) for x in _parse_list(swebench.get("pass_to_pass", []))],
        repo=repo,
        version=str(swebench.get("version") or ""),
        base_commit=str(swebench.get("base_commit") or ""),
    )
