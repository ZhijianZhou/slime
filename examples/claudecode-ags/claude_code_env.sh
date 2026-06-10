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
  export CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING="${CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING:-${SWE_CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING:-1}}"
  export CLAUDE_CODE_SKIP_PROMPT_HISTORY="${CLAUDE_CODE_SKIP_PROMPT_HISTORY:-${SWE_CLAUDE_CODE_SKIP_PROMPT_HISTORY:-1}}"
  export CLAUDE_CODE_DISABLE_TERMINAL_TITLE="${CLAUDE_CODE_DISABLE_TERMINAL_TITLE:-${SWE_CLAUDE_CODE_DISABLE_TERMINAL_TITLE:-1}}"
  export BASH_DEFAULT_TIMEOUT_MS="${BASH_DEFAULT_TIMEOUT_MS:-${SWE_BASH_DEFAULT_TIMEOUT_MS:-300000}}"
  export BASH_MAX_TIMEOUT_MS="${BASH_MAX_TIMEOUT_MS:-${SWE_BASH_MAX_TIMEOUT_MS:-900000}}"
  export BASH_MAX_OUTPUT_LENGTH="${BASH_MAX_OUTPUT_LENGTH:-${SWE_BASH_MAX_OUTPUT_LENGTH:-131072}}"
  export CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS="${CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS:-${SWE_CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS:-0}}"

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
  local settings_json agents_json
  settings_json='{"permissions":{"defaultMode":"bypassPermissions"},"autoCompactEnabled":true}'
  agents_json='{"investigator":{"description":"Searches the repo for relevant files before any edit","prompt":"You are an investigator sub-agent. Use Grep/Read/Glob to find every file relevant to the user task, then return a short bulleted summary. Do NOT edit anything.","tools":["Grep","Read","Glob"]}}'
  export SWE_CLAUDE_EXTRA_ARGS="${SWE_CLAUDE_EXTRA_ARGS:---settings '${settings_json}' --disable-slash-commands --agents '${agents_json}' --disallowedTools WebFetch WebSearch}"
}
