import os
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# This test only exercises generate._public_adapter_url. Avoid importing the
# heavy tokenizer stack in minimal Docker smoke environments.
processing_utils = types.ModuleType("slime.utils.processing_utils")
processing_utils.load_tokenizer = lambda *args, **kwargs: None
sys.modules.setdefault("slime.utils.processing_utils", processing_utils)

from examples.coding_agent_rl import generate


@pytest.mark.unit
def test_public_adapter_url_overrides_host_port(monkeypatch):
    monkeypatch.setenv("SLIME_ADAPTER_PUBLIC_URL", "http://alb.example.com")
    monkeypatch.setenv("SLIME_HEAD_HOST", "10.201.238.95")

    assert generate._public_adapter_url(9002) == "http://alb.example.com"


@pytest.mark.unit
def test_public_adapter_url_falls_back_to_head_host(monkeypatch):
    monkeypatch.delenv("SLIME_ADAPTER_PUBLIC_URL", raising=False)
    monkeypatch.setenv("SLIME_HEAD_HOST", "10.201.238.95")

    assert generate._public_adapter_url(9002) == "http://10.201.238.95:9002"


@pytest.mark.unit
def test_public_adapter_url_requires_reachable_host(monkeypatch):
    monkeypatch.delenv("SLIME_ADAPTER_PUBLIC_URL", raising=False)
    monkeypatch.delenv("SLIME_HEAD_HOST", raising=False)

    with pytest.raises(RuntimeError, match="SLIME_HEAD_HOST"):
        generate._public_adapter_url(9002)
