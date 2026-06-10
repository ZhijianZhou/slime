import importlib
import sys
import types

import pytest


def _import_sglang_engine(monkeypatch):
    sglang_router = types.ModuleType("sglang_router")
    sglang_router.__version__ = "0.3.0"
    monkeypatch.setitem(sys.modules, "sglang_router", sglang_router)

    sglang = types.ModuleType("sglang")
    srt = types.ModuleType("sglang.srt")
    server_args = types.ModuleType("sglang.srt.server_args")
    server_args.ServerArgs = object
    utils = types.ModuleType("sglang.srt.utils")
    utils.kill_process_tree = lambda pid: None
    monkeypatch.setitem(sys.modules, "sglang", sglang)
    monkeypatch.setitem(sys.modules, "sglang.srt", srt)
    monkeypatch.setitem(sys.modules, "sglang.srt.server_args", server_args)
    monkeypatch.setitem(sys.modules, "sglang.srt.utils", utils)

    ray_actor = types.ModuleType("slime.ray.ray_actor")
    ray_actor.RayActor = object
    monkeypatch.setitem(sys.modules, "slime.ray.ray_actor", ray_actor)

    return importlib.import_module("slime.backends.sglang_utils.sglang_engine")


@pytest.mark.unit
def test_flush_cache_uses_retry_count_from_environment(monkeypatch):
    module = _import_sglang_engine(monkeypatch)
    monkeypatch.setenv("SLIME_SGLANG_FLUSH_CACHE_RETRIES", "3")

    calls = []

    class Response:
        status_code = 503
        text = "busy"

    def fake_get(url):
        calls.append(url)
        return Response()

    engine = module.SGLangEngine.__new__(module.SGLangEngine)
    engine.node_rank = 0
    engine.server_host = "127.0.0.1"
    engine.server_port = 30000

    monkeypatch.setattr(module.requests, "get", fake_get)
    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)

    with pytest.raises(TimeoutError, match="Timeout while flushing cache"):
        engine.flush_cache()

    assert len(calls) == 3
