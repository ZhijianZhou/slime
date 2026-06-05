import json

import pandas as pd

from examples.coding_agent_rl import generate as cagent_generate
from slime.utils.types import Sample


def test_metadata_loads_swesmith_bug_patch_from_source_parquet(tmp_path):
    bug_patch = (
        "diff --git a/src/foo.py b/src/foo.py\n"
        "--- a/src/foo.py\n"
        "+++ b/src/foo.py\n"
        "@@ -1,3 +1,3 @@\n"
        " def f():\n"
        "-    return 1\n"
        "+    return 2\n"
    )
    source = tmp_path / "train.parquet"
    pd.DataFrame(
        [
            {
                "data_source": "swe_smith",
                "reward_model": {
                    "style": "swe_bench",
                    "instance_id": "repo__repo.func__abc",
                    "gold_patch": bug_patch,
                },
                "extra_info": {"instance_id": "repo__repo.func__abc"},
            }
        ]
    ).to_parquet(source)

    sample = Sample(
        prompt=[{"role": "user", "content": "fix bug"}],
        label="repo__repo.func__abc",
        metadata={
            "data_path": str(source),
            "instance_index": 0,
            "instance_id": "repo__repo.func__abc",
            "data_source": "swe_smith",
            "image": "image",
            "workdir": "/testbed",
        },
    )

    md = cagent_generate._metadata(sample)

    assert md["swe_smith_bug_patch"] == bug_patch


def test_metadata_detects_swesmith_from_source_parquet_when_prompt_metadata_lacks_data_source(tmp_path):
    bug_patch = (
        "diff --git a/src/foo.py b/src/foo.py\n"
        "--- a/src/foo.py\n"
        "+++ b/src/foo.py\n"
        "@@ -1,3 +1,3 @@\n"
        " def f():\n"
        "-    return 'clean'\n"
        "+    return 'bug'\n"
    )
    source = tmp_path / "train.parquet"
    pd.DataFrame(
        [
            {
                "data_source": "swe_smith",
                "reward_model": {
                    "style": "swe_bench",
                    "ground_truth": {"gold_patch": bug_patch},
                },
                "extra_info": {"instance_id": "repo__repo.func__abc"},
            }
        ]
    ).to_parquet(source)

    sample = Sample(
        prompt=[{"role": "user", "content": "fix bug"}],
        label="repo__repo.func__abc",
        metadata={
            "cc_source": {
                "data_path": str(source),
                "instance_index": 0,
            },
            "instance_id": "repo__repo.func__abc",
            "image": "image",
            "workdir": "/testbed",
        },
    )

    md = cagent_generate._metadata(sample)

    assert md["swe_smith_bug_patch"] == bug_patch


def test_metadata_loads_swesmith_bug_patch_from_actual_source_json_strings(tmp_path):
    bug_patch = (
        "diff --git a/oauthlib/oauth2/rfc6749/utils.py b/oauthlib/oauth2/rfc6749/utils.py\n"
        "index 7dc27b3..c5db6ba 100644\n"
        "--- a/oauthlib/oauth2/rfc6749/utils.py\n"
        "+++ b/oauthlib/oauth2/rfc6749/utils.py\n"
        "@@ -15,8 +15,8 @@ def list_to_scope(scope):\n"
        "-    return ' '.join(scope)\n"
        "+    return ' '.join(reversed(scope))\n"
    )
    instance_id = "oauthlib__oauthlib.1fd52536.combine_file__09vlzwgc"
    source = tmp_path / "swe_agent_ags_swesmith.train.keep.parquet"
    pd.DataFrame(
        [
            {
                "prompt": json.dumps([{"role": "user", "content": "fix OAuth2 scope handling"}]),
                "data_source": "swe_smith",
                "reward_model": json.dumps(
                    {
                        "style": "swe_bench",
                        "instance_id": instance_id,
                        "test_patch": "",
                        "gold_patch": bug_patch,
                    }
                ),
                "extra_info": json.dumps(
                    {
                        "index": 0,
                        "split": "train",
                        "instance_id": instance_id,
                        "data_source": "swe_smith",
                    }
                ),
            }
        ]
    ).to_parquet(source)

    sample = Sample(
        prompt=[{"role": "user", "content": "fix OAuth2 scope handling"}],
        label=instance_id,
        metadata={
            "cc_source": {"data_path": str(source), "instance_index": 0},
            "instance_id": instance_id,
            "image": "image",
            "workdir": "/testbed",
        },
    )

    md = cagent_generate._metadata(sample)

    assert md["swe_smith_bug_patch"] == bug_patch
