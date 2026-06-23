#!/usr/bin/env python3
"""Convert reward-filtered SWE train parquet files to Claude-Code AGS JSONL."""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from swebench_eval_cmd import build_eval_cmd, official_eval_cmd


DEFAULT_SOURCE_ROOT = Path(
    "/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/SWE/"
    "dataset/data_valid_reward_filtered_20260527"
)
DEFAULT_OUT_DIR = Path(
    "/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/SWE/dataset/train"
)

DATASETS = {
    "scaleswe": "swe_agent_ags_scaleswe",
    "swegym": "swe_agent_ags_swegym",
    "swerebenchv2": "swe_agent_ags_swerebenchv2",
    "swesmith": "swe_agent_ags_swesmith",
}


def _json_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _json_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value if item]
    if isinstance(value, tuple):
        return [str(item) for item in value if item]
    if isinstance(value, str):
        if not value:
            return []
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return [value]
        if isinstance(parsed, list):
            return [str(item) for item in parsed if item]
        return [str(parsed)] if parsed else []
    return [str(value)]


def _prompt_text(value: Any) -> str:
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return value
        value = parsed
    if isinstance(value, list):
        for message in value:
            if not isinstance(message, dict) or message.get("role") != "user":
                continue
            content = message.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return "\n".join(
                    str(part.get("text") or "")
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                )
    return str(value or "")


def _b64(text: str) -> str:
    if not text:
        return ""
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _pick_image(extra: dict[str, Any]) -> str:
    sandbox_overrides = _json_dict(extra.get("sandbox_overrides"))
    return str(
        sandbox_overrides.get("docker_image")
        or sandbox_overrides.get("image")
        or extra.get("image")
        or extra.get("image_url")
        or ""
    )


def _first_non_empty(*values: Any) -> Any:
    for value in values:
        if value not in (None, "", [], {}):
            return value
    return ""


def _row_error(instance_id: str, ordinal: int, message: str) -> ValueError:
    label = instance_id or f"row {ordinal}"
    return ValueError(f"{label}: {message}")


def _is_swerebenchv2_dataset(dataset_name: str, data_source: str = "") -> bool:
    values = {dataset_name.strip().lower(), data_source.strip().lower()}
    return bool(values & {"swerebenchv2", "swe_rebench_v2", "swerebench_v2", "swe-rebench-v2"})


def _official_eval_metadata(
    extra: dict[str, Any],
    *,
    test_patch: str,
    install_in_eval: bool = True,
) -> dict[str, Any]:
    install_config = _json_dict(extra.get("install_config"))
    f2p_script = str(extra.get("f2p_script") or "")
    test_cmd = _json_list(install_config.get("test_cmd"))
    install = _json_list(install_config.get("install"))
    log_parser = str(install_config.get("log_parser") or "")
    if not (f2p_script or test_cmd or install or log_parser):
        return {}
    return {
        "install": install,
        "test_cmd": test_cmd,
        "log_parser": log_parser,
        "base_image_name": str(install_config.get("base_image_name") or ""),
        "f2p_script_b64": _b64(f2p_script),
        "test_patch_b64": _b64(test_patch),
        "install_in_eval": install_in_eval,
    }


def _build_official_eval_cmd(official_eval: dict[str, Any]) -> str:
    return official_eval_cmd(official_eval)


def convert_record(raw: dict[str, Any], *, source_path: Path, dataset_name: str, ordinal: int) -> dict[str, Any]:
    extra = _json_dict(raw.get("extra_info"))
    reward = _json_dict(raw.get("reward_model"))

    instance_id = str(_first_non_empty(extra.get("instance_id"), reward.get("instance_id")))
    problem = str(_first_non_empty(extra.get("problem_statement"), _prompt_text(raw.get("prompt"))))
    image = _pick_image(extra)
    workdir = str(_first_non_empty(extra.get("workdir"), extra.get("workspace_dir"), "/testbed"))
    pre_commands = _first_non_empty(extra.get("pre_commands"), "")
    repo = str(_first_non_empty(extra.get("repo"), reward.get("repo")))
    base_commit = str(_first_non_empty(extra.get("base_commit"), reward.get("base_commit")))
    version = str(_first_non_empty(extra.get("version"), reward.get("version")))
    test_patch = str(_first_non_empty(reward.get("test_patch"), extra.get("test_patch")))
    gold_patch = str(_first_non_empty(reward.get("gold_patch"), extra.get("gold_patch")))
    data_source = str(_first_non_empty(raw.get("data_source"), extra.get("data_source"), dataset_name))
    fail_to_pass = _json_list(_first_non_empty(extra.get("FAIL_TO_PASS"), reward.get("FAIL_TO_PASS")))
    pass_to_pass = _json_list(_first_non_empty(extra.get("PASS_TO_PASS"), reward.get("PASS_TO_PASS")))
    official_eval = _official_eval_metadata(
        extra,
        test_patch=test_patch,
        install_in_eval=not _is_swerebenchv2_dataset(dataset_name, data_source),
    )
    eval_user = "root" if _is_swerebenchv2_dataset(dataset_name, data_source) else "agent"
    if official_eval and eval_user == "root":
        official_eval.setdefault("run_user", "root")

    if not instance_id:
        raise _row_error(instance_id, ordinal, "missing instance_id")
    if not problem:
        raise _row_error(instance_id, ordinal, "missing problem_statement")
    if not image:
        raise _row_error(instance_id, ordinal, "missing image")
    if not workdir:
        raise _row_error(instance_id, ordinal, "missing workdir")
    if not repo:
        raise _row_error(instance_id, ordinal, "missing repo")
    if not fail_to_pass:
        raise _row_error(instance_id, ordinal, "missing FAIL_TO_PASS")
    if not gold_patch:
        raise _row_error(instance_id, ordinal, "missing gold_patch")

    eval_cmd = _build_official_eval_cmd(official_eval) or build_eval_cmd(
        test_patch=test_patch,
        fail_to_pass=fail_to_pass,
        pass_to_pass=pass_to_pass,
        repo=repo,
        version=version,
        base_commit=base_commit,
    )
    instance_index = extra.get("index")
    if instance_index in (None, ""):
        instance_index = ordinal

    metadata = {
        "instance_id": instance_id,
        "image": image,
        "workdir": workdir,
        "problem_statement": problem,
        "pre_commands": pre_commands,
        "eval_cmd": eval_cmd,
        "swebench": {
            "repo": repo,
            "instance_id": instance_id,
            "base_commit": base_commit,
            "version": version,
            "fail_to_pass": fail_to_pass,
            "pass_to_pass": pass_to_pass,
            "test_patch_b64": _b64(test_patch),
        },
        "cc_source": {
            "filtered_jsonl": "",
            "filtered_line": None,
            "data_path": str(source_path),
            "instance_index": int(instance_index),
            "agent_name": str(raw.get("agent_name") or ""),
        },
    }
    if data_source:
        metadata["data_source"] = data_source
    if eval_user != "agent":
        metadata["eval_user"] = eval_user
    language = str(extra.get("language") or "")
    if language:
        metadata["language"] = language
    if official_eval:
        metadata["official_eval"] = official_eval

    return {
        "prompt": problem,
        "label": instance_id,
        "metadata": metadata,
        "gold_patch": gold_patch,
    }


def convert_parquet(path: Path, *, dataset_name: str) -> list[dict[str, Any]]:
    df = pd.read_parquet(path)
    rows: list[dict[str, Any]] = []
    for ordinal, (_, record) in enumerate(df.iterrows()):
        rows.append(
            convert_record(
                record.to_dict(),
                source_path=path,
                dataset_name=dataset_name,
                ordinal=ordinal,
            )
        )
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--dataset", choices=sorted(DATASETS), action="append")
    parser.add_argument("--combined-name", default="all.train.slime.jsonl")
    parser.add_argument("--no-combined", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    selected = args.dataset or list(DATASETS)
    combined: list[dict[str, Any]] = []

    for dataset_name in selected:
        source_path = args.source_root / DATASETS[dataset_name] / "train.keep.parquet"
        rows = convert_parquet(source_path, dataset_name=dataset_name)
        out_path = args.out_dir / f"{dataset_name}.train.slime.jsonl"
        write_jsonl(out_path, rows)
        combined.extend(rows)
        print(f"wrote {len(rows)} rows -> {out_path}")

    if not args.no_combined:
        combined_path = args.out_dir / args.combined_name
        write_jsonl(combined_path, combined)
        print(f"wrote {len(combined)} rows -> {combined_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
