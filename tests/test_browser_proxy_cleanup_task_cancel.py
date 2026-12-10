"""A server task cancellation must not abandon owned HTTP resources."""

import asyncio

import pytest
from test_browser_proxy_cancellation_boundaries import _proxy, _upstream


@pytest.mark.anyio
async def test_repeated_task_cancel_during_cleanup_drains_both_resources(monkeypatch):
    entered = asyncio.Event()
    closed = []

    async def read():
        if False:
            yield b"unreachable"

    async def close_upstream():
        entered.set()
        await asyncio.sleep(0.03)
        closed.append("upstream")

    async def close_client():
        await asyncio.sleep(0)
        closed.append("client")

    response = await _proxy(monkeypatch, _upstream(read, close_upstream), close_client)
    task = asyncio.create_task(anext(response.body_iterator))
    await asyncio.wait_for(entered.wait(), timeout=1)
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=1)
    assert task.done()
    assert closed == ["upstream", "client"]
