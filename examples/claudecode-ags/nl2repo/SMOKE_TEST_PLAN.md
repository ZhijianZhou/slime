# NL2Repo Claude Code + AGS Smoke Test Plan

Date: 2026-06-22

This plan defines the first small end-to-end validation for running NL2RepoBench tasks with Claude Code in an AGS cloud sandbox, then evaluating the generated workspace in a fresh AGS test sandbox.

## Goal

Validate the smallest useful path before refactoring the full runner:

1. Start one rollout sandbox from a prebuilt NL2Repo task image.
2. Run Claude Code against the task prompt.
3. Preserve the generated workspace and trajectory.
4. Build an eval overlay without official tests or package manager files from the rollout workspace.
5. Start a fresh test sandbox from the same task base image.
6. Overlay the generated source and run the task test commands.
7. Save stdout, stderr, parsed pytest result, and artifact paths.

This first pass should prove the cloud sandbox workflow, not maximize score.

## First Task

Use `retrying` as the first smoke task.

Reasons:

- Simple image tag: `swebenchdocker.tencentcloudcr.com/swebench/nl2repo:retrying-1.0`
- Single official test file: `test_retrying.py`
- Standard commands:

```bash
pip install -e .
pytest --continue-on-collection-errors test_retrying.py
```

- The target project is small: mostly `retrying.py` and `setup.py`.
- It is less platform-dependent than `pyperclip` and lighter than `jsonlines`.

## Existing Inputs

NL2RepoBench provides task metadata under:

```text
/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/NL2RepoBench/test_files/retrying/
```

Required files:

- `start.md`: natural language task prompt for Claude Code.
- `test_commands.json`: commands to run during eval.
- `test_files.json`: official test file paths to exclude from the generated overlay.
- `test_case_count.txt`: denominator for the parsed score.

The task base image should already be mirrored to Tencent TCR:

```text
swebenchdocker.tencentcloudcr.com/swebench/nl2repo:retrying-1.0
```

## Rollout Sandbox Flow

Start an AGS sandbox with the task base image.

Inside the sandbox:

1. Ensure the Claude Code toolchain is available, using the same install pattern as `examples/coding_agent_rl/sandbox.py`.
2. Prepare `/workspace`.
3. Copy or write `start.md` into `/workspace/PROBLEM_STATEMENT.md`.
4. Optionally remove official test files from the visible workspace before rollout. For the first smoke, prefer strict mode:
   - remove `test_retrying.py`
   - keep package files from the base image unless they interfere with generation
5. Run Claude Code as the `agent` user.
6. Poll for the done marker.
7. Persist:
   - Claude Code trajectory JSONL
   - raw `/workspace` archive
   - rollout logs and command metadata

The first smoke can use the existing slime Claude Code environment path:

```text
SLIME_AGENT_AGS_ENV_FILE
SLIME_AGENT_AGS_HARNESS_ROOT
SWE_REX_ROOT
SWE_CC_MODEL
ANTHROPIC_BASE_URL
ANTHROPIC_AUTH_TOKEN
```

## Eval Overlay

Do not evaluate by copying the full rollout workspace over `/workspace`.

Create two artifacts:

```text
raw_workspace.tar.gz
eval_overlay.tar.gz
```

`raw_workspace.tar.gz` is for debugging and trajectory collection only.

`eval_overlay.tar.gz` is made from a copy of the rollout workspace after removing:

- official test files listed in `test_files.json`
- package and environment files that should come from the base image, including `setup.py`, `pyproject.toml`, `setup.cfg`, `requirements*.txt`, `tox.ini`, `pytest.ini`, `Pipfile`, `Pipfile.lock`, `poetry.lock`, `environment.yml`, `MANIFEST.in`

This mirrors the current NL2RepoBench local eval behavior in `openhands/post_processor.py`, while avoiding mutation of the raw rollout workspace.

## Test Sandbox Flow

Start a fresh AGS sandbox with the same base image:

```text
swebenchdocker.tencentcloudcr.com/swebench/nl2repo:retrying-1.0
```

Inside the test sandbox:

1. Restore `eval_overlay.tar.gz` into `/workspace`.
2. Run each command from `test_commands.json` in order:

```bash
cd /workspace
pip install -e .
pytest --continue-on-collection-errors test_retrying.py
```

3. Capture command-level:
   - command string
   - exit code
   - stdout
   - stderr
   - duration

4. Parse pytest output using the same basic counters as the current post-processor:
   - passed
   - failed
   - errors
   - total from `test_case_count.txt`
   - success rate as `passed / total`

## Artifact Layout

For the smoke, write results under the slime example directory:

```text
examples/claudecode-ags/nl2repo/runs/retrying/<run_id>/
  metadata.json
  claude_code_trajectory.jsonl
  raw_workspace.tar.gz
  eval_overlay.tar.gz
  rollout_stdout.log
  rollout_stderr.log
  eval_stdout.log
  eval_stderr.log
  result.json
```

If AGS COS mount is writable, these files can later move to COS-backed storage. For the first validation, local controller-side artifacts are enough as long as the sandbox transfer path is explicit and reproducible.

## Implementation Scope For First Smoke

Add only the minimum pieces under:

```text
examples/claudecode-ags/nl2repo/
```

Expected modules:

- `task_data.py`: load `start.md`, `test_commands.json`, `test_files.json`, and `test_case_count.txt`.
- `images.py`: compute the lowercase TCR image ref.
- `artifacts.py`: create raw workspace and eval overlay archives.
- `eval.py`: run task commands in a sandbox and parse pytest output.
- `rollout.py`: run Claude Code in an AGS sandbox for one NL2Repo task.
- `run_smoke_retrying.py`: one-task CLI entrypoint for the first smoke.

Unit tests should live in:

```text
tests/codeagent/test_nl2repo_*.py
```

The first unit tests should avoid live AGS calls and cover:

- image ref normalization
- task metadata loading from a temp `test_files` tree
- overlay cleanup without mutating the raw workspace
- pytest result parsing

## Validation Order

Validate in this order:

1. Unit tests for metadata, image naming, overlay cleanup, and pytest parsing.
2. Dry-run CLI for `retrying` that prints image ref, commands, test files, and planned artifact paths.
3. AGS boot smoke using the `retrying` base image, without Claude Code.
4. Claude Code rollout smoke, saving raw workspace and trajectory.
5. Eval overlay creation smoke.
6. Fresh AGS eval smoke.
7. Inspect `result.json` and compare parsed counts against raw pytest output.

## Risks And Checks

Main risks:

- The `retrying-1.0` image may not exist in TCR yet. Check with a sandbox boot or `docker pull` on a host with access.
- Claude Code may need slime adapter envs rather than direct Anthropic-compatible envs. Follow the existing `examples/coding_agent_rl/sandbox.py` pattern first.
- AGS file transfer may be slow or COS mount may be read-only. For the first smoke, controller-side upload through sandbox file APIs is acceptable for small artifacts.
- Overlay cleanup must not remove generated implementation files needed by tests. For `retrying`, removing `setup.py` is expected because the base image supplies the official package file.
- The raw workspace must remain unchanged after eval overlay generation.

## Success Criteria

The smoke is successful when:

1. A `retrying` rollout sandbox runs Claude Code to completion or records a clear failure.
2. Raw workspace and trajectory artifacts are saved.
3. An eval overlay is created without official tests or package manager files.
4. A fresh test sandbox runs the official `retrying` test commands.
5. `result.json` contains command logs and parsed pytest counters.

Passing all tests is useful but not required for the first infrastructure smoke. A failing pytest result is acceptable if the eval path is reproducible and the failure is captured clearly.
