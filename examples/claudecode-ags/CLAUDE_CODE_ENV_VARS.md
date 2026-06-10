# Claude Code Environment Variables for SWE/AGS

This note records the Claude Code environment variables that matter for
SWE-bench rollouts through AGS/SWE-ReX, especially context compaction and tool
output size.

Reference: https://code.claude.com/docs/en/env-vars

## Where Env Vars Are Applied

Claude Code runs inside the sandbox, not on the Ray driver. The relevant path is:

```text
launcher/yaml -> Ray runtime_env -> examples/coding_agent_rl/sandbox.py -> sandbox shell -> claude -p
```

Shared launcher config lives in:

```text
examples/claudecode-ags/.claude_code.env
examples/claudecode-ags/claude_code_env.sh
```

Launch scripts should source `claude_code_env.sh`, call `load_claude_code_env`,
and append `CLAUDE_CODE_RUNTIME_ENV_KEYS` to their Ray `runtime_env` key list.
This keeps Claude Code env vars in one place instead of repeating them in every
launcher.

`examples/coding_agent_rl/sandbox.py` injects default Claude Code env vars before
running `claude -p`:

```text
CLAUDE_CODE_SKIP_PROMPT_HISTORY=1
CLAUDE_CODE_DISABLE_TERMINAL_TITLE=1
CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING=1
CLAUDE_CODE_MAX_OUTPUT_TOKENS=32768
CLAUDE_CODE_MAX_TURNS=100
BASH_DEFAULT_TIMEOUT_MS=300000
BASH_MAX_TIMEOUT_MS=900000
BASH_MAX_OUTPUT_LENGTH=131072
CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS=1
```

It also passes through these official Claude Code env vars when they are present
in the Ray runtime environment:

```text
API_TIMEOUT_MS
CLAUDE_CODE_AUTO_COMPACT_WINDOW
CLAUDE_AUTOCOMPACT_PCT_OVERRIDE
CLAUDE_CODE_DISABLE_THINKING
CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS
CLAUDE_CODE_MAX_RETRIES
CLAUDE_CODE_MAX_TURNS
MAX_THINKING_TOKENS
ANTHROPIC_CUSTOM_HEADERS
```

Use the official `CLAUDE_*` names for compact-related settings. `SWE_*` launcher
variables are useful only when the launcher or sandbox explicitly translates
them to official Claude Code env vars.

## Context And Autocompact

There are two independent limits:

```text
SGLang hard limit:      --rollout-max-context-len
Per-turn output limit:  --rollout-max-response-len / CLAUDE_CODE_MAX_OUTPUT_TOKENS
Claude Code compact:    CLAUDE_CODE_AUTO_COMPACT_WINDOW * CLAUDE_AUTOCOMPACT_PCT_OVERRIDE / 100
```

Official Claude Code variables:

| Env | Meaning |
| --- | --- |
| `CLAUDE_CODE_AUTO_COMPACT_WINDOW` | Token capacity used by Claude Code for autocompact calculations. It is capped by the model's actual context window. |
| `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE` | Percentage, from `1` to `100`, of the compact window at which autocompact triggers. Default is about `95`. Values above the default threshold have no effect. |
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS` | Override Claude Code's assumed model context size only when `DISABLE_COMPACT` is also set. Do not use this for normal autocompact tuning. |

Important: `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE` is a percentage, not a decimal.

```bash
# Correct: trigger near 95% of the compact window.
export CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=95

# Wrong for official Claude Code semantics.
export CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=0.95
```

Example for a 128k SGLang rollout window and compacting near 96k:

```bash
export ROLLOUT_MAX_CONTEXT_LEN=128000
export ROLLOUT_MAX_RESPONSE_LEN=4096
export CLAUDE_CODE_AUTO_COMPACT_WINDOW=101000
export CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=95
```

This triggers compact at about:

```text
101000 * 95 / 100 = 95950 tokens
```

With `ROLLOUT_MAX_CONTEXT_LEN=128000` and `ROLLOUT_MAX_RESPONSE_LEN=4096`, the
SGLang adapter has roughly this hard input budget:

```text
128000 - 4096 = 123904 input tokens
```

That leaves about 28k tokens of buffer between Claude Code's compact trigger and
the SGLang hard limit.

## Tool Output Controls

Large Bash output, file reads, MCP responses, and subagent summaries can refill
context immediately after compaction. That is the usual cause of:

```text
Autocompact is thrashing: the context refilled to the limit within 3 turns...
```

Useful official variables:

| Env | Default / local value | Meaning |
| --- | ---: | --- |
| `BASH_MAX_OUTPUT_LENGTH` | local default `131072` chars | Maximum Bash output shown to Claude Code before the full output is saved to a file and only a preview/path is returned. |
| `BASH_DEFAULT_TIMEOUT_MS` | local default `300000` | Default Bash tool timeout. |
| `BASH_MAX_TIMEOUT_MS` | local default `900000` | Maximum Bash timeout the model can request. |
| `CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS` | unset | Optional cap for file reads. Set this when large `Read` calls are filling context. |
| `CLAUDE_CODE_MAX_OUTPUT_TOKENS` | local default `32768` | Maximum output tokens for most Claude Code model requests. Larger values reduce effective context headroom before compaction. |
| `MAX_MCP_OUTPUT_TOKENS` | official default `25000` | Maximum MCP tool response tokens. Relevant only when MCP tools are used. |
| `TASK_MAX_OUTPUT_LENGTH` | official default `32000` chars | Maximum subagent output before truncation. Relevant when subagents are used. |

Recommended SWE/AGS starting point for long-context local eval:

```bash
export CLAUDE_CODE_AUTO_COMPACT_WINDOW=101000
export CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=95
export CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096
export BASH_MAX_OUTPUT_LENGTH=65536
export CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS=16000
export TASK_MAX_OUTPUT_LENGTH=32000
```

For debugging prompt/context failures, also keep timeline diagnostics enabled:

```bash
export SWE_ROLLOUT_TIMELINE=1
```

Then inspect:

```text
rollout_timelines/*.jsonl
claude_diagnostics/*.json
```

## Current Local Pitfall

Some local launchers still define `SWE_CLAUDE_CODE_AUTO_COMPACT_WINDOW` and
`SWE_CLAUDE_AUTOCOMPACT_PCT_OVERRIDE`. Those are not official Claude Code env
vars. They must be translated to:

```text
CLAUDE_CODE_AUTO_COMPACT_WINDOW
CLAUDE_AUTOCOMPACT_PCT_OVERRIDE
```

Also, the official percentage uses `1-100`, so a local value such as `0.83` is
not equivalent to `83%`.

`claude_code_env.sh` now provides backward-compatible fallbacks from older
`SWE_*` names, but new configs should use official Claude Code names directly.
The helper also caps `CLAUDE_CODE_AUTO_COMPACT_WINDOW` to `ROLLOUT_MAX_CONTEXT_LEN`
or `MAX_CONTEXT_LEN` when either hard context limit is available.

When changing compact settings, verify both places:

```text
1. Ray runtime_env includes the official CLAUDE_* env vars.
2. SWE_CLAUDE_EXTRA_ARGS / --settings does not hard-code a conflicting
   autoCompactWindow value. The shared helper intentionally omits
   autoCompactWindow from --settings and uses env vars instead.
```

## Practical Tuning Rules

- Keep `CLAUDE_CODE_AUTO_COMPACT_WINDOW` below the adapter hard input budget.
- Leave response headroom: `rollout_max_context_len - rollout_max_response_len`
  is the approximate maximum prompt/input size SGLang can accept.
- Avoid compacting too early. Early compact can reduce context overflow but make
  Claude Code terminate with autocompact thrashing.
- Reduce tool output before lowering compact thresholds. For SWE-bench, pytest
  output and large file reads are usually the fastest way to refill context.
- If SGLang can run `128k`, prefer `128k` hard limit plus compact around
  `91k-96k` over a `96k` hard limit plus compact around `66k`.
