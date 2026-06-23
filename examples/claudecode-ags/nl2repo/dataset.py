from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_IMAGE = "swebenchdocker.tencentcloudcr.com/swebench/nl2repo:retrying-1.0"
DEFAULT_IMAGE_REPOSITORY = "swebenchdocker.tencentcloudcr.com/swebench/nl2repo"
DEFAULT_IMAGE_VERSION = "1.0"
DEFAULT_WORKDIR = "/workspace"
EASY8_TASKS = (
    "retrying",
    "unittest-parametrize",
    "jsonlines",
    "markupsafe",
    "pss",
    "icecream",
    "frontmatter",
    "schedule-master",
)


def image_for_task(task: str) -> str:
    return f"{DEFAULT_IMAGE_REPOSITORY}:{task.lower()}-{DEFAULT_IMAGE_VERSION}"


def build_task_row(nl2repo_root: Path | str, task: str) -> dict[str, Any]:
    root = Path(nl2repo_root)
    task = task.strip()
    task_dir = root / "test_files" / task
    prompt = (task_dir / "start.md").read_text(encoding="utf-8")
    test_commands = json.loads((task_dir / "test_commands.json").read_text(encoding="utf-8"))
    test_files = json.loads((task_dir / "test_files.json").read_text(encoding="utf-8"))
    test_case_count = int((task_dir / "test_case_count.txt").read_text(encoding="utf-8").strip())

    metadata = {
        "benchmark": "nl2repo",
        "task": task,
        "instance_id": f"nl2repo__{task}",
        "image": image_for_task(task),
        "workdir": DEFAULT_WORKDIR,
        "problem_statement": prompt,
        "test_commands": test_commands,
        "test_files": test_files,
        "test_case_count": test_case_count,
        "nl2repo_root": str(root),
    }
    return {
        "prompt": prompt,
        "label": task,
        "metadata": metadata,
    }


def tasks_for_preset(preset: str) -> tuple[str, ...]:
    if preset == "retrying":
        return ("retrying",)
    if preset == "easy8":
        return EASY8_TASKS
    raise ValueError(f"unknown NL2Repo dataset preset: {preset}")


def build_dataset_rows(
    nl2repo_root: Path | str,
    *,
    preset: str = "retrying",
    tasks: list[str] | tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    selected = tuple(tasks) if tasks is not None else tasks_for_preset(preset)
    return [build_task_row(nl2repo_root, task) for task in selected]


def build_retrying_row(nl2repo_root: Path | str) -> dict[str, Any]:
    row = build_task_row(nl2repo_root, "retrying")
    row["metadata"]["image"] = DEFAULT_IMAGE
    return row


def write_dataset(
    nl2repo_root: Path | str,
    output_path: Path | str,
    *,
    preset: str = "retrying",
    tasks: list[str] | tuple[str, ...] | None = None,
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = build_dataset_rows(nl2repo_root, preset=preset, tasks=tasks)
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return output


def write_retrying_dataset(nl2repo_root: Path | str, output_path: Path | str) -> Path:
    return write_dataset(nl2repo_root, output_path, preset="retrying")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--nl2repo-root",
        default="/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/NL2RepoBench",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--preset", choices=("retrying", "easy8"), default="retrying")
    parser.add_argument("--tasks", nargs="*", help="explicit task names; overrides --preset")
    args = parser.parse_args()
    path = write_dataset(args.nl2repo_root, args.output, preset=args.preset, tasks=args.tasks)
    row_count = len(build_dataset_rows(args.nl2repo_root, preset=args.preset, tasks=args.tasks))
    print(f"wrote NL2Repo {args.preset} dataset: {path} rows={row_count}")


if __name__ == "__main__":
    main()
