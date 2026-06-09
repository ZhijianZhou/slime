from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "examples" / "claudecode-ags" / "cb-gym-test" / "cb_gym_ags_sandbox_smoke.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("cb_gym_ags_sandbox_smoke", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_load_tasks_reads_instance_image_and_workdir(tmp_path):
    data = tmp_path / "data.jsonl"
    rows = [
        {
            "label": "task-a",
            "metadata": {
                "instance_id": "task-a",
                "image": "registry.example/task-a:latest",
                "workdir": "/workspace",
            },
        },
        {
            "label": "task-b",
            "metadata": {
                "instance_id": "task-b",
                "image": "registry.example/task-b:latest",
            },
        },
    ]
    data.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    mod = _load_script()

    tasks = mod.load_tasks(data, limit=0)

    assert [(task.instance_id, task.image, task.workdir) for task in tasks] == [
        ("task-a", "registry.example/task-a:latest", "/workspace"),
        ("task-b", "registry.example/task-b:latest", "/workspace"),
    ]


def test_build_parser_defaults_to_registered_ags_backend():
    mod = _load_script()

    args = mod.build_parser().parse_args(["--dry-run"])

    assert args.backend == "ags"
    assert args.boot_timeout == 180
    assert args.ags_timeout == "60m"
    assert args.dry_run is True
