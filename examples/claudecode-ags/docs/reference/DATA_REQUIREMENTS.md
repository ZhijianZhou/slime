# Claude Code AGS Data Requirements

This document defines the JSONL contract for Claude Code + AGS SWE-bench
rollout/eval data. The reference file is:

```text
examples/claudecode-ags/cc_swe493.eval_le300_max.official.report3x_resolved3_484.slime.jsonl
```

The reference file has 484 rows and passes:

```bash
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc '
cd /mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime &&
python3 examples/claudecode-ags/check_swe484_eval_dataset.py \
  examples/claudecode-ags/cc_swe493.eval_le300_max.official.report3x_resolved3_484.slime.jsonl \
  --expected-rows 484
'
```

## File Format

The data file must be JSONL: one valid JSON object per line. Empty lines should
not be emitted.

Each row uses this shape:

```json
{
  "prompt": "issue/problem statement",
  "label": "repo__repo-issue",
  "metadata": {
    "instance_id": "repo__repo-issue",
    "image": "swebenchdocker.tencentcloudcr.com/swebench/...",
    "workdir": "/testbed",
    "problem_statement": "issue/problem statement",
    "pre_commands": "",
    "eval_cmd": "set -e; ...",
    "swebench": {
      "repo": "owner/repo",
      "base_commit": "git commit sha",
      "version": "repo version string",
      "fail_to_pass": ["target test id"],
      "pass_to_pass": ["regression test id"],
      "test_patch_b64": "base64 encoded official SWE-bench test patch"
    },
    "cc_source": {
      "filtered_jsonl": "optional source JSONL path",
      "filtered_line": 1,
      "data_path": "optional source parquet path",
      "instance_index": 0,
      "agent_name": "swe_agent_ags"
    }
  },
  "gold_patch": "diff --git a/... b/...\n..."
}
```

The reference file is intentionally compact. Top-level keys are exactly:

- `prompt`
- `label`
- `metadata`
- `gold_patch`

Reference metadata keys are exactly:

- `instance_id`
- `image`
- `workdir`
- `problem_statement`
- `pre_commands`
- `eval_cmd`
- `swebench`
- `cc_source`

## Required Fields

These fields are required for the SWE484 gold verifier and AGS eval path:

| Field | Type | Requirement |
| --- | --- | --- |
| `prompt` | string | Non-empty issue/problem statement. |
| `label` | string | Non-empty sample id. In the reference data this equals `metadata.instance_id`. |
| `metadata.instance_id` | string | Stable SWE-bench instance id, for example `astropy__astropy-12907`. |
| `metadata.image` | string | AGS/SWE sandbox image. |
| `metadata.workdir` | string | Repository path inside the sandbox. The reference data uses `/testbed`. |
| `metadata.problem_statement` | string | Same text as `prompt` in the reference data. |
| `metadata.pre_commands` | string or list | Setup commands before agent/eval. The reference data uses empty string `""`. |
| `metadata.eval_cmd` | string | Shell command used for fallback eval and schema validation. |
| `metadata.swebench` | object | SWE-bench metadata used to rebuild official eval commands and parse grading. |
| `metadata.swebench.repo` | string | Repository name, for example `django/django`. |
| `metadata.swebench.base_commit` | string | Base commit of the task repository. |
| `metadata.swebench.version` | string | SWE-bench repo version key. |
| `metadata.swebench.fail_to_pass` | list[string] | Official FAIL_TO_PASS target tests. |
| `metadata.swebench.pass_to_pass` | list[string] | Official PASS_TO_PASS regression tests. |
| `metadata.swebench.test_patch_b64` | string | Base64 encoded official test patch. |
| `gold_patch` | string | Gold solution patch as a unified git diff. |

`metadata.cc_source` is recommended for traceability but is not part of the
hard verifier contract.

## Field Rules

Keep these invariants unless there is a deliberate format migration:

- `label == metadata.instance_id`.
- `prompt == metadata.problem_statement`.
- `metadata.workdir == "/testbed"` for SWE-bench images.
- `metadata.pre_commands == ""` if no setup command is needed.
- `gold_patch` must be a solution patch, not the test patch.
- `metadata.swebench.test_patch_b64` must decode to the official SWE-bench test
  patch.
- `metadata.eval_cmd` should apply the test patch and then run the target tests.

The reference `eval_cmd` follows this pattern:

```bash
set -e;
printf %s <test_patch_b64> | base64 -d > /tmp/swe_test.patch;
git apply --whitespace=nowarn /tmp/swe_test.patch;
python -m pytest -vv <FAIL_TO_PASS tests> <PASS_TO_PASS tests>
```

For Django tasks, the verifier may rebuild the command to use Django's test
runner instead of raw pytest node ids. For pytest-based repos, commands must use
verbose output (`-v`/`-vv`) so SWE-bench log parsers can see per-test node ids
and map results back to F2P/P2P tests. For other repos, the verifier can scope
pytest commands using `fail_to_pass`, `pass_to_pass`, and files from
`test_patch_b64`.

## Gold Patch Semantics

`gold_patch` is applied in a fresh eval sandbox after the repository is reset to
the base state. The verifier then applies the official test patch and runs the
rebuilt eval command.

For normal SWE-bench data:

- `gold_patch` is the fix patch.
- `metadata.swebench.test_patch_b64` is the test patch.

For SWE-smith style data, there is special handling in the verifier for
`swe_smith_bug_patch`, but the SWE484 reference data does not use it.

## Validation

Run the schema checker inside the target Docker container:

```bash
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc '
cd /mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime &&
python3 examples/claudecode-ags/check_swe484_eval_dataset.py \
  <your_dataset.jsonl> \
  --expected-rows <row_count>
'
```

For the reference file:

```bash
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc '
cd /mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime &&
python3 examples/claudecode-ags/check_swe484_eval_dataset.py \
  examples/claudecode-ags/cc_swe493.eval_le300_max.official.report3x_resolved3_484.slime.jsonl \
  --expected-rows 484
'
```

Expected output:

```text
SWE484 eval dataset check passed: rows=484
```

Use this quick inspection command to compare a generated file with the
reference shape:

```bash
sudo docker exec qy-dexterzhou-gpu0_1_2_3_4_5_6_7 /bin/bash -lc '
cd /mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime &&
python3 - <<'"'"'PY'"'"'
import json
from collections import Counter

p = "<your_dataset.jsonl>"
rows = [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]
print("rows", len(rows))
print("top_keys", sorted(set().union(*(r.keys() for r in rows))))
print("metadata_keys", sorted(set().union(*(r["metadata"].keys() for r in rows))))
print("swebench_keys", sorted(set().union(*(r["metadata"]["swebench"].keys() for r in rows))))
print("label_eq_instance", sum(r["label"] == r["metadata"]["instance_id"] for r in rows))
print("prompt_eq_problem_statement", sum(r["prompt"] == r["metadata"]["problem_statement"] for r in rows))
print("workdirs", sorted({r["metadata"]["workdir"] for r in rows}))
print("pre_commands", sorted({repr(r["metadata"]["pre_commands"]) for r in rows}))
print("repos", dict(sorted(Counter(r["metadata"]["swebench"]["repo"] for r in rows).items())))
PY
'
```

## Common Rejection Reasons

The checker or verifier should reject or skip rows with these issues:

- Missing or empty `prompt`.
- Missing or empty `label`.
- Missing `metadata`.
- Missing `metadata.instance_id`.
- Missing `metadata.image`.
- Missing `metadata.workdir`.
- Missing `metadata.problem_statement`.
- Missing `metadata.eval_cmd`.
- Missing `metadata.swebench`.
- Missing `metadata.swebench.repo`.
- Missing `metadata.swebench.base_commit`.
- Missing `metadata.swebench.version`.
- Missing `metadata.swebench.fail_to_pass`.
- Missing `metadata.swebench.test_patch_b64`.
- Missing top-level `gold_patch`.
- `gold_patch` accidentally contains the test patch instead of the solution
  patch.
- `test_patch_b64` is not valid base64 or decodes to an empty/non-patch string.
- `eval_cmd` references tests that do not exist in the image/version.

## Current Reference Statistics

The current reference file has:

- 484 rows.
- 12 repositories.
- 51 SWE-bench version keys.
- 1475 total FAIL_TO_PASS entries.
- 58806 total PASS_TO_PASS entries.
- `label == metadata.instance_id` for all 484 rows.
- `prompt == metadata.problem_statement` for all 484 rows.
- `metadata.workdir == "/testbed"` for all 484 rows.
- `metadata.pre_commands == ""` for all 484 rows.
