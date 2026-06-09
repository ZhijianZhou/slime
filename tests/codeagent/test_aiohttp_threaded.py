import asyncio

import pytest
from aiohttp import web

from examples.coding_agent_rl.aiohttp_threaded import run_app_in_thread


@pytest.mark.unit
def test_run_app_in_thread_uses_selector_loop_when_uvloop_policy_is_active():
    uvloop = pytest.importorskip("uvloop")
    old_policy = asyncio.get_event_loop_policy()
    handle = None
    try:
        asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
        app = web.Application()
        handle = run_app_in_thread(app, host="127.0.0.1", port=0)

        assert "uvloop" not in type(handle.loop).__module__
        assert isinstance(handle.loop, asyncio.SelectorEventLoop)
    finally:
        if handle is not None:
            handle.stop()
        asyncio.set_event_loop_policy(old_policy)
