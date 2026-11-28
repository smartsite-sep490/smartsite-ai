from collections.abc import AsyncIterator

import pytest
from starlette.responses import StreamingResponse
from starlette.types import Message, Receive, Scope, Send

from smartsite_ai.camera_media_api import _DeadlineStreamingResponse


@pytest.mark.anyio
async def test_deadline_does_not_send_a_second_final_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def content() -> AsyncIterator[bytes]:
        yield b"frame\n"

    async def stream_then_time_out(
        self: StreamingResponse, scope: Scope, receive: Receive, send: Send
    ) -> None:
        await self.stream_response(send)
        raise TimeoutError

    monkeypatch.setattr(StreamingResponse, "__call__", stream_then_time_out)
    messages: list[Message] = []

    async def send(message: Message) -> None:
        messages.append(message)

    async def receive() -> Message:
        raise AssertionError("Unexpected receive")

    await _DeadlineStreamingResponse(content(), 1.0)({"type": "http"}, receive, send)

    assert messages[1:] == [
        {"type": "http.response.body", "body": b"frame\n", "more_body": True},
        {"type": "http.response.body", "body": b"", "more_body": False},
    ]
