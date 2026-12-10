"""Transport failure and real cancellation at the browser media boundary."""

import asyncio
from types import SimpleNamespace

import anyio
import httpx
import pytest
from pydantic import SecretStr
from starlette.requests import Request

from smartsite_ai.browser_worker_control import proxy_browser_media

CAMERA = "00000000-0000-4000-8000-000000000001"
GENERATION = "00000000-0000-4000-8000-000000000002"


async def _proxy(monkeypatch, upstream, close_client):
    async def send(*args, **kwargs):
        return upstream

    client = SimpleNamespace(
        send=send,
        build_request=lambda *args, **kwargs: httpx.Request(*args, **kwargs),
        aclose=close_client,
    )
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client)
    manager = SimpleNamespace(active_preview_slot=lambda external: (CAMERA, GENERATION, 12345))
    request = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/v1/realtime/video-stream",
            "query_string": b"cameraExternalId=permitted-fake-camera",
            "headers": [(b"x-smartsite-camera-id", CAMERA.encode())],
        }
    )
    return await proxy_browser_media(
        manager, SecretStr("synthetic-preview-token"), request, "video-stream"
    )


def _upstream(read, close):
    return SimpleNamespace(
        status_code=200,
        headers=httpx.Headers({"X-SmartSite-Worker-Generation": GENERATION}),
        aiter_bytes=read,
        aclose=close,
    )


@pytest.mark.anyio
async def test_read_timeout_ends_empty_stream_but_programming_error_remains_visible(monkeypatch):
    closed = []

    async def close_upstream():
        closed.append("upstream")

    async def close_client():
        closed.append("client")

    async def timeout():
        raise httpx.ReadTimeout("synthetic timeout")
        yield b"unreachable"

    response = await _proxy(monkeypatch, _upstream(timeout, close_upstream), close_client)
    assert [chunk async for chunk in response.body_iterator] == []
    assert closed == ["upstream", "client"]
    closed.clear()

    async def broken_code():
        raise ValueError("programming bug")
        yield b"unreachable"

    response = await _proxy(monkeypatch, _upstream(broken_code, close_upstream), close_client)
    with pytest.raises(ValueError, match="programming bug"):
        await anext(response.body_iterator)
    assert closed == ["upstream", "client"]


@pytest.mark.anyio
async def test_cancel_blocked_read_closes_both_and_propagates(monkeypatch):
    entered = asyncio.Event()
    exited = asyncio.Event()
    closed = []

    async def read():
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            exited.set()
        yield b"unreachable"

    async def close_upstream():
        await asyncio.sleep(0)
        closed.append("upstream")

    async def close_client():
        await asyncio.sleep(0)
        closed.append("client")

    response = await _proxy(monkeypatch, _upstream(read, close_upstream), close_client)
    task = asyncio.create_task(anext(response.body_iterator))
    await asyncio.wait_for(entered.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=1)
    assert task.done() and exited.is_set()
    assert closed == ["upstream", "client"]


@pytest.mark.anyio
async def test_cancel_during_cleanup_still_finishes_both_closes(monkeypatch):
    entered_close = asyncio.Event()
    closed = []

    async def read():
        if False:
            yield b"unreachable"

    async def close_upstream():
        entered_close.set()
        await anyio.sleep(0.01)
        closed.append("upstream")

    async def close_client():
        await anyio.sleep(0)
        closed.append("client")

    response = await _proxy(monkeypatch, _upstream(read, close_upstream), close_client)

    async def cancel_after_cleanup_starts(scope):
        await entered_close.wait()
        scope.cancel()

    async with anyio.create_task_group() as group:
        with anyio.CancelScope() as scope:
            group.start_soon(cancel_after_cleanup_starts, scope)
            assert [chunk async for chunk in response.body_iterator] == []
    assert closed == ["upstream", "client"]
