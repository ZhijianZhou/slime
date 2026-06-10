#!/usr/bin/env bash
# Shared Claude Code env loader for claudecode-ags launchers.

CLAUDE_CODE_ENV_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"

CLAUDE_CODE_RUNTIME_ENV_KEY_NAMES=(
  API_TIMEOUT_MS
  CLAUDE_CODE_AUTO_COMPACT_WINDOW
  CLAUDE_AUTOCOMPACT_PCT_OVERRIDE
  CLAUDE_CODE_MAX_OUTPUT_TOKENS
  CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING
  CLAUDE_CODE_SKIP_PROMPT_HISTORY
  CLAUDE_CODE_DISABLE_TERMINAL_TITLE
  CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS
  CLAUDE_CODE_MAX_RETRIES
  CLAUDE_CODE_MAX_TURNS
  CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS
  BASH_DEFAULT_TIMEOUT_MS
  BASH_MAX_TIMEOUT_MS
  BASH_MAX_OUTPUT_LENGTH
  TASK_MAX_OUTPUT_LENGTH
  MAX_MCP_OUTPUT_TOKENS
  MAX_THINKING_TOKENS
  ANTHROPIC_CUSTOM_HEADERS
)

load_claude_code_env() {
  local env_file="${CLAUDE_CODE_ENV_FILE:-${CLAUDE_CODE_ENV_SCRIPT_DIR}/.claude_code.env}"

  if [[ -f "${env_file}" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "${env_file}"
    set +a
  fi

  # Backward-compatible fallbacks from older SWE_* launcher names. New configs
  # should use the official Claude Code env names directly.
  export API_TIMEOUT_MS="${API_TIMEOUT_MS:-${SWE_API_TIMEOUT_MS:-900000}}"
  export CLAUDE_CODE_MAX_OUTPUT_TOKENS="${CLAUDE_CODE_MAX_OUTPUT_TOKENS:-${SWE_CLAUDE_CODE_MAX_OUTPUT_TOKENS:-32768}}"
  export CLAUDE_CODE_MAX_TURNS="${CLAUDE_CODE_MAX_TURNS:-${SWE_CLAUDE_CODE_MAX_TURNS:-100}}"
  export CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING="${CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING:-${SWE_CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING:-1}}"
  export CLAUDE_CODE_SKIP_PROMPT_HISTORY="${CLAUDE_CODE_SKIP_PROMPT_HISTORY:-${SWE_CLAUDE_CODE_SKIP_PROMPT_HISTORY:-1}}"
  export CLAUDE_CODE_DISABLE_TERMINAL_TITLE="${CLAUDE_CODE_DISABLE_TERMINAL_TITLE:-${SWE_CLAUDE_CODE_DISABLE_TERMINAL_TITLE:-1}}"
  export BASH_DEFAULT_TIMEOUT_MS="${BASH_DEFAULT_TIMEOUT_MS:-${SWE_BASH_DEFAULT_TIMEOUT_MS:-300000}}"
  export BASH_MAX_TIMEOUT_MS="${BASH_MAX_TIMEOUT_MS:-${SWE_BASH_MAX_TIMEOUT_MS:-900000}}"
  export BASH_MAX_OUTPUT_LENGTH="${BASH_MAX_OUTPUT_LENGTH:-${SWE_BASH_MAX_OUTPUT_LENGTH:-131072}}"
  export CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS="${CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS:-${SWE_CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS:-1}}"

  if [[ -n "${SWE_CLAUDE_CODE_AUTO_COMPACT_WINDOW:-}" && -z "${CLAUDE_CODE_AUTO_COMPACT_WINDOW:-}" ]]; then
    export CLAUDE_CODE_AUTO_COMPACT_WINDOW="${SWE_CLAUDE_CODE_AUTO_COMPACT_WINDOW}"
  fi
  if [[ -n "${SWE_CLAUDE_AUTOCOMPACT_PCT_OVERRIDE:-}" && -z "${CLAUDE_AUTOCOMPACT_PCT_OVERRIDE:-}" ]]; then
    export CLAUDE_AUTOCOMPACT_PCT_OVERRIDE="${SWE_CLAUDE_AUTOCOMPACT_PCT_OVERRIDE}"
  fi

  local context_limit="${ROLLOUT_MAX_CONTEXT_LEN:-${MAX_CONTEXT_LEN:-}}"
  if [[ "${context_limit}" =~ ^[0-9]+$ && "${CLAUDE_CODE_AUTO_COMPACT_WINDOW:-}" =~ ^[0-9]+$ ]]; then
    if (( CLAUDE_CODE_AUTO_COMPACT_WINDOW > context_limit )); then
      export CLAUDE_CODE_AUTO_COMPACT_WINDOW="${context_limit}"
    fi
  fi

  local joined
  printf -v joined '%s,' "${CLAUDE_CODE_RUNTIME_ENV_KEY_NAMES[@]}"
  export CLAUDE_CODE_RUNTIME_ENV_KEYS="${joined%,}"
}

build_claude_extra_args() {
  local settings_json default_append_prompt append_prompt_quoted extra_args
  settings_json='{"permissions":{"defaultMode":"bypassPermissions"},"autoCompactEnabled":true}'
  default_append_prompt="You are running inside a SWE-bench evaluation sandbox. The repository under test is at /testbed and is the only directory you should be writing to. A conda env containing the project's test dependencies is already active when claude starts. Always begin Bash commands with \`cd /testbed && \` so subsequent commands run in the right working directory; per-invocation subshells do not persist cwd across Bash tool calls in this sandbox."$'\n\n'"Workflow:"$'\n'"1. Locate the buggy code; focus on the file(s) most relevant to the reported issue."$'\n'"2. Apply your fix with Edit/Write to source code. DO NOT modify any test file; the existing tests are the oracle used to evaluate your fix."$'\n'"3. Optionally verify with the project's test framework, for example \`cd /testbed && python -m pytest <path>\` or \`python -m django test <app>\`."$'\n'"4. When the patch is in place, end with a short text-only summary and no more tool calls. The working-tree diff is submitted automatically."$'\n\n'"Hard limits: at most about 100 agentic turns and about 30min wall-clock per task in this runner. Read-only exploration without making code changes is the most common failure mode; converge on a fix early. Continuing to call tools after the patch is complete risks accidentally reverting or breaking it; once satisfied, STOP."
  if [[ -z "${SWE_CLAUDE_APPEND_SYSTEM_PROMPT+x}" ]]; then
    export SWE_CLAUDE_APPEND_SYSTEM_PROMPT="${default_append_prompt}"
  fi

  extra_args="--settings '${settings_json}' --disable-slash-commands --disallowedTools WebFetch WebSearch"
  if [[ -n "${SWE_CLAUDE_APPEND_SYSTEM_PROMPT:-}" ]]; then
    printf -v append_prompt_quoted "%q" "${SWE_CLAUDE_APPEND_SYSTEM_PROMPT}"
    extra_args+=" --append-system-prompt ${append_prompt_quoted}"
  fi
  export SWE_CLAUDE_EXTRA_ARGS="${SWE_CLAUDE_EXTRA_ARGS:-${extra_args}}"
}
