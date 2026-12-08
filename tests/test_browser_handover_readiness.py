"""Connection readiness must follow valid frames from the current socket epoch."""

import asyncio
import threading
from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from test_browser_push_ingest import _make_jpeg, _utc_iso
from test_browser_worker_wss_mount import _http_packet

from smartsite_ai.ingestion import browser_uplink as module
from smartsite_ai.ingestion.browser_uplink import (
    BrowserPushFrameError,
    BrowserPushFrameSource,
    BrowserUplinkFrameSource,
    HybridBrowserFrameSource,
    encode_browser_push_binary_frame,
)
from smartsite_ai.ingestion.envelope import FrameEnvelope


def source_and_payload() -> tuple[BrowserPushFrameSource, bytes]:
    lease = uuid4()
    now = datetime.now(UTC)
    return BrowserPushFrameSource(
        stream_id="handover-epoch",
        camera_external_id="cam-epoch",
        session_id=lease,
        clock=lambda: now,
    ), encode_browser_push_binary_frame(
        lease_id=lease,
        sequence=1,
        captured_at=_utc_iso(now),
        width=32,
        height=24,
        jpeg_bytes=_make_jpeg(32, 24),
    )


@pytest.mark.anyio
async def test_close_reopen_does_not_restore_old_ws_readiness() -> None:
    push, payload = source_and_payload()
    await push.connect()
    push.mark_ws_connected()
    await push.push_payload(payload)
    await push.close()
    await push.connect()
    try:
        assert push.has_active_ws_client  # Transient source close does not close the socket.
        assert not push.has_streaming_ws_client
    finally:
        await push.close()


@pytest.mark.anyio
async def test_new_socket_rejects_old_socket_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    push, payload = source_and_payload()
    await push.connect()
    push.mark_ws_connected()
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    decode = module.decode_browser_push_payload

    def delayed_decode(
        payload: bytes,
        *,
        stream_id: str,
        camera_external_id: str,
        session_id: UUID,
        now: datetime,
    ) -> FrameEnvelope:
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(2)
        return decode(
            payload,
            stream_id=stream_id,
            camera_external_id=camera_external_id,
            session_id=session_id,
            now=now,
        )

    monkeypatch.setattr(module, "decode_browser_push_payload", delayed_decode)
    pending = asyncio.create_task(push.push_payload(payload))
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        push.mark_ws_disconnected()
        push.mark_ws_connected()
        release.set()
        with pytest.raises(BrowserPushFrameError):
            await pending
        assert not push.has_streaming_ws_client
        assert push.last_accepted_sequence == 0
    finally:
        release.set()
        await asyncio.gather(pending, return_exceptions=True)
        await push.close()


@pytest.mark.anyio
async def test_http_floor_superseding_first_push_keeps_fallback_ready() -> None:
    push, payload = source_and_payload()
    await push.connect()
    push.mark_ws_connected()
    try:
        await push.push_payload(payload)
        push.advance_sequence_floor(2)
        assert not push.has_streaming_ws_client
    finally:
        await push.close()


@pytest.mark.anyio
async def test_disconnect_after_readiness_wakes_keeps_inflight_http() -> None:
    push, payload = source_and_payload()
    entered = asyncio.Event()
    packets: asyncio.Queue[dict[str, object]] = asyncio.Queue()

    async def read_packet(after_sequence: int) -> dict[str, object]:
        entered.set()
        return await packets.get()

    fallback = BrowserUplinkFrameSource.from_frame_reader(
        read_packet,
        stream_id=push.source_id,
        camera_external_id=push.camera_external_id,
        session_id=push.assigned_session_id,
    )
    hybrid = HybridBrowserFrameSource(push_source=push, fallback_source=fallback)
    await hybrid.connect()
    push.mark_ws_connected()
    reading = asyncio.create_task(hybrid.read_frame())
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        await push.push_payload(payload)
        push.mark_ws_disconnected()  # Set/clear readiness before its waiter resumes.
        await packets.put(
            _http_packet(
                camera_external_id=push.camera_external_id,
                lease_id=push.assigned_session_id,
                sequence=2,
            )
        )
        frame = await asyncio.wait_for(reading, timeout=1)
        assert frame is not None and frame.sequence_number == 2
    finally:
        await hybrid.close()
        await asyncio.gather(reading, return_exceptions=True)
