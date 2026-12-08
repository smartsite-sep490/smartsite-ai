"""TDD tests for AI child worker WS mount, site_source_operator proxy, and hybrid browser source."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from uuid import UUID, uuid4

import httpx
import pytest
import websockets
from fastapi import FastAPI
from PIL import Image
from pydantic import SecretStr
from test_browser_push_ingest import _ingest_headers, _make_jpeg, _serve_asgi, _utc_iso
from test_browser_worker_control import (
    PREVIEW_TOKEN,
    _auth_headers,
    _free_ports,
    _payload,
    _StubProcess,
)
from test_camera_media_observer import until
from test_multi_camera_runtime import _clean_result, _StopPoller
from test_source_operator import _op, _operator_bundle
from test_tracked_runtime_selection import document
from websockets.exceptions import ConnectionClosed, InvalidStatus

from smartsite_ai.browser_push_ingest_api import (
    BROWSER_PUSH_RECOMMENDED_INTERVAL_MS,
    BrowserPushIngestBinding,
    browser_push_ingest_router,
)
from smartsite_ai.config import Settings
from smartsite_ai.inference.protocol import DetectorProtocol
from smartsite_ai.ingestion.browser_uplink import (
    BrowserPushFrameError,
    BrowserPushFrameSource,
    BrowserUplinkFrameSource,
    HybridBrowserFrameSource,
    encode_browser_push_binary_frame,
)
from smartsite_ai.ingestion.config import StreamConfig
from smartsite_ai.ingestion.queue import PreviewFrameQueue
from smartsite_ai.ingestion.source import SourceConnectionError, SourceReadError
from smartsite_ai.ingestion.status import StreamState
from smartsite_ai.ingestion.worker import StreamWorker
from smartsite_ai.integrations.backend_client import BackendClient
from smartsite_ai.integrations.backend_configuration_client import BackendConfigurationClient
from smartsite_ai.integrations.worker_generation import GenerationBoundSource
from smartsite_ai.runtime.media_host import run_with_camera_preview
from smartsite_ai.runtime.media_preview import CameraPreviewObserver
from smartsite_ai.runtime.supervisor import CameraOutcome, CameraSession, RuntimePlan, RuntimeReport
from smartsite_ai.tools import run_camera_runtime as cli


def _http_packet(
    *,
    camera_external_id: str,
    lease_id: UUID,
    sequence: int,
    width: int = 32,
    height: int = 24,
    captured_at: datetime | None = None,
) -> dict[str, object]:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (30, 120, 200)).save(buf, format="JPEG", quality=75)
    return {
        "type": "media-frame",
        "mediaVersion": 1,
        "cameraExternalId": camera_external_id,
        "sessionId": str(lease_id),
        "sequenceNumber": str(sequence),
        "capturedAt": _utc_iso(captured_at),
        "width": width,
        "height": height,
        "imageDataUrl": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(),
    }


def _build_site_operator(
    tmp_path: Path,
    *,
    browser_ports: list[int] | None,
) -> tuple[FastAPI, object, dict[str, object]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path, doc, env = _operator_bundle(tmp_path)
    host = Path(str(doc["hostManifest"]))
    host_doc = json.loads(host.read_text())
    host_doc["scopes"] = [[doc["siteId"], "*"]]
    host.write_text(json.dumps(host_doc))
    doc["enrollmentPreviewPorts"] = _free_ports(2)
    if browser_ports is not None:
        doc["browserWorkerPreviewPorts"] = browser_ports
    path.write_text(json.dumps(doc))
    env["SMARTSITE_AI_PREVIEW_SERVICE_TOKEN"] = PREVIEW_TOKEN
    app, owners = _op().build_operator_app(path, env)
    return app, owners, doc


@pytest.mark.anyio
async def test_hybrid_keeps_http_frames_until_first_valid_ws_frame() -> None:
    """An upstream socket handshake must not silence still-active HTTP capture."""
    lease = uuid4()
    now = datetime.now(UTC)
    packets: asyncio.Queue[dict[str, object]] = asyncio.Queue()
    cursors: list[int] = []

    async def read_packet(after_sequence: int) -> dict[str, object]:
        cursors.append(after_sequence)
        return await packets.get()

    push = BrowserPushFrameSource(
        stream_id="handover",
        camera_external_id="cam-handover",
        session_id=lease,
        clock=lambda: now,
        read_timeout_seconds=1.0,
    )
    fallback = BrowserUplinkFrameSource.from_frame_reader(
        read_packet,
        stream_id="handover",
        camera_external_id="cam-handover",
        session_id=lease,
    )
    hybrid = HybridBrowserFrameSource(push_source=push, fallback_source=fallback)
    await hybrid.connect()
    try:
        push.mark_ws_connected()
        # Backend still has auth/lease checks before the browser receives READY.
        await packets.put(
            _http_packet(
                camera_external_id="cam-handover",
                lease_id=lease,
                sequence=1,
                captured_at=now,
            )
        )
        first = await asyncio.wait_for(hybrid.read_frame(), timeout=0.2)
        assert first is not None and first.sequence_number == 1
        with pytest.raises(BrowserPushFrameError):
            await push.push_payload(b"invalid frame")
        assert not push.has_streaming_ws_client
        await packets.put(
            _http_packet(
                camera_external_id="cam-handover",
                lease_id=lease,
                sequence=2,
                captured_at=now,
            )
        )
        second = await asyncio.wait_for(hybrid.read_frame(), timeout=0.2)
        assert second is not None and second.sequence_number == 2

        jpeg = _make_jpeg(32, 24)
        await push.push_payload(
            encode_browser_push_binary_frame(
                lease_id=lease,
                sequence=3,
                captured_at=_utc_iso(now),
                width=32,
                height=24,
                jpeg_bytes=jpeg,
            )
        )
        calls_before_push_read = len(cursors)
        third = await asyncio.wait_for(hybrid.read_frame(), timeout=0.2)
        assert third is not None and third.sequence_number == 3
        assert len(cursors) == calls_before_push_read  # No HTTP after actual push starts.

        # A newly attached socket must also wait for its own first frame.
        push.mark_ws_disconnected()
        push.mark_ws_connected()
        await packets.put(
            _http_packet(
                camera_external_id="cam-handover",
                lease_id=lease,
                sequence=4,
                captured_at=now,
            )
        )
        fourth = await asyncio.wait_for(hybrid.read_frame(), timeout=0.2)
        assert fourth is not None and fourth.sequence_number == 4
    finally:
        await hybrid.close()


@pytest.mark.anyio
@pytest.mark.parametrize("termination", ["revoke", "cancel"])
async def test_hybrid_handshake_http_wait_cancels_and_revokes(termination: str) -> None:
    lease = uuid4()
    entered = asyncio.Event()
    released = asyncio.Event()

    async def read_packet(after_sequence: int) -> dict[str, object] | None:
        entered.set()
        await released.wait()
        return None

    push = BrowserPushFrameSource(
        stream_id="pending-handover",
        camera_external_id="cam-pending",
        session_id=lease,
    )
    fallback = BrowserUplinkFrameSource.from_frame_reader(
        read_packet,
        stream_id="pending-handover",
        camera_external_id="cam-pending",
        session_id=lease,
    )
    hybrid = HybridBrowserFrameSource(push_source=push, fallback_source=fallback)
    await hybrid.connect()
    push.mark_ws_connected()
    reading = asyncio.create_task(hybrid.read_frame())
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        if termination == "revoke":
            hybrid.revoke()
            assert await asyncio.wait_for(reading, timeout=1) is None
            assert not push.has_active_ws_client
            assert not push.has_streaming_ws_client
        else:
            reading.cancel()
            with pytest.raises(asyncio.CancelledError):
                await reading
            assert hybrid.is_connected
    finally:
        await hybrid.close()
        if not reading.done():
            reading.cancel()
        await asyncio.gather(reading, return_exceptions=True)


@pytest.mark.anyio
async def test_hybrid_source_ws_active_zero_http_poll_and_fallback_transitions() -> None:
    lease = uuid4()
    now = datetime.now(UTC)
    http_cursors: list[int] = []
    http_queue: dict[int, dict[str, object]] = {
        1: _http_packet(camera_external_id="cam-h1", lease_id=lease, sequence=1, captured_at=now),
        2: _http_packet(camera_external_id="cam-h1", lease_id=lease, sequence=2, captured_at=now),
    }

    async def read_packet(after_sequence: int) -> dict[str, object] | None:
        http_cursors.append(after_sequence)
        for seq in sorted(http_queue):
            if seq > after_sequence:
                return http_queue.pop(seq)
        return None

    push = BrowserPushFrameSource(
        stream_id="stream-h1",
        camera_external_id="cam-h1",
        session_id=lease,
        clock=lambda: now,
        read_timeout_seconds=0.5,
    )
    fallback = BrowserUplinkFrameSource.from_frame_reader(
        read_packet,
        stream_id="stream-h1",
        camera_external_id="cam-h1",
        session_id=lease,
    )
    hybrid = HybridBrowserFrameSource(push_source=push, fallback_source=fallback)
    assert isinstance(hybrid, BrowserUplinkFrameSource)

    await hybrid.connect()
    try:
        # 1. No WS client -> falls back to HTTP pull cleanly.
        f1 = await hybrid.read_frame()
        f2 = await hybrid.read_frame()
        assert f1 is not None and f1.sequence_number == 1
        assert f2 is not None and f2.sequence_number == 2
        assert http_cursors == [0, 1]

        # 2. HTTP -> WS transition: attach WS client; ZERO HTTP polling while connected.
        #    Also start a pending HTTP read that gets preempted immediately when WS attaches.
        http_count_before_ws = len(http_cursors)
        read_task = asyncio.create_task(hybrid.read_frame())
        await asyncio.sleep(0.02)
        push.mark_ws_connected()
        assert push.has_active_ws_client is True
        await asyncio.sleep(0.02)
        http_count_after_attach = len(http_cursors)

        # Non-monotonic WS push <= last HTTP seq (2) is rejected fail-closed!
        jpeg = _make_jpeg(32, 24)
        for bad_seq in (1, 2):
            with pytest.raises(BrowserPushFrameError) as exc_info:
                await push.push_payload(
                    encode_browser_push_binary_frame(
                        lease_id=lease,
                        sequence=bad_seq,
                        captured_at=_utc_iso(now),
                        width=32,
                        height=24,
                        jpeg_bytes=jpeg,
                    )
                )
            assert exc_info.value.code == "NON_MONOTONIC_SEQUENCE"

        # Valid advancing WS push delivers seq=3 and seq=4 with ZERO HTTP polls.
        await push.push_payload(
            encode_browser_push_binary_frame(
                lease_id=lease,
                sequence=3,
                captured_at=_utc_iso(now),
                width=32,
                height=24,
                jpeg_bytes=jpeg,
            )
        )
        f3 = await asyncio.wait_for(read_task, timeout=1.0)
        assert f3 is not None and f3.sequence_number == 3

        await push.push_payload(
            encode_browser_push_binary_frame(
                lease_id=lease,
                sequence=4,
                captured_at=_utc_iso(now),
                width=32,
                height=24,
                jpeg_bytes=jpeg,
            )
        )
        f4 = await asyncio.wait_for(hybrid.read_frame(), timeout=1.0)
        assert f4 is not None and f4.sequence_number == 4
        assert len(http_cursors) == http_count_after_attach
        assert http_count_after_attach <= http_count_before_ws + 1

        # 3. WS -> HTTP transition: start waiting on WS, then disconnect WS -> immediate fallback
        #    passing afterSequence=4 (strictly monotonic 4 -> 5 -> 6).
        http_queue[5] = _http_packet(
            camera_external_id="cam-h1", lease_id=lease, sequence=5, captured_at=now
        )
        http_queue[6] = _http_packet(
            camera_external_id="cam-h1", lease_id=lease, sequence=6, captured_at=now
        )
        fallback_read = asyncio.create_task(hybrid.read_frame())
        await asyncio.sleep(0.02)
        push.clear()
        push.mark_ws_disconnected()
        assert push.has_active_ws_client is False

        f5 = await asyncio.wait_for(fallback_read, timeout=1.0)
        f6 = await asyncio.wait_for(hybrid.read_frame(), timeout=1.0)
        assert f5 is not None and f5.sequence_number == 5
        assert f6 is not None and f6.sequence_number == 6
        assert http_cursors[-2:] == [4, 5]
    finally:
        await hybrid.close()


@pytest.mark.anyio
async def test_hybrid_source_zero_http_polls_when_ws_already_connected() -> None:
    lease = uuid4()
    now = datetime.now(UTC)
    http_calls = 0

    async def forbidden_http(_after_sequence: int) -> dict[str, object] | None:
        nonlocal http_calls
        http_calls += 1
        return None

    push = BrowserPushFrameSource(
        stream_id="stream-zero-http",
        camera_external_id="cam-zero-http",
        session_id=lease,
        clock=lambda: now,
        read_timeout_seconds=0.5,
    )
    fallback = BrowserUplinkFrameSource.from_frame_reader(
        forbidden_http,
        stream_id="stream-zero-http",
        camera_external_id="cam-zero-http",
        session_id=lease,
    )
    hybrid = HybridBrowserFrameSource(push_source=push, fallback_source=fallback)
    await hybrid.connect()
    try:
        push.mark_ws_connected()
        jpeg = _make_jpeg(32, 24)
        for seq in (1, 2, 3):
            await push.push_payload(
                encode_browser_push_binary_frame(
                    lease_id=lease,
                    sequence=seq,
                    captured_at=_utc_iso(now),
                    width=32,
                    height=24,
                    jpeg_bytes=jpeg,
                )
            )
            frame = await asyncio.wait_for(hybrid.read_frame(), timeout=1.0)
            assert frame is not None and frame.sequence_number == seq
        assert http_calls == 0
        assert fallback.is_connected is False
    finally:
        await hybrid.close()


@pytest.mark.anyio
async def test_hybrid_source_rejects_stale_http_sequence_after_ws_advance() -> None:
    lease = uuid4()
    now = datetime.now(UTC)

    async def stale_packets() -> AsyncIterator[dict[str, object]]:
        yield _http_packet(
            camera_external_id="cam-stale", lease_id=lease, sequence=3, captured_at=now
        )

    push = BrowserPushFrameSource(
        stream_id="stream-stale",
        camera_external_id="cam-stale",
        session_id=lease,
        clock=lambda: now,
        read_timeout_seconds=0.5,
    )
    fallback = BrowserUplinkFrameSource(
        stale_packets,
        stream_id="stream-stale",
        camera_external_id="cam-stale",
        session_id=lease,
    )
    hybrid = HybridBrowserFrameSource(push_source=push, fallback_source=fallback)
    await hybrid.connect()
    try:
        push.mark_ws_connected()
        await push.push_payload(
            encode_browser_push_binary_frame(
                lease_id=lease,
                sequence=5,
                captured_at=_utc_iso(now),
                width=32,
                height=24,
                jpeg_bytes=_make_jpeg(32, 24),
            )
        )
        frame = await hybrid.read_frame()
        assert frame is not None and frame.sequence_number == 5
        push.mark_ws_disconnected()
        with pytest.raises(SourceReadError, match="sequence"):
            await hybrid.read_frame()
    finally:
        await hybrid.close()


@pytest.mark.anyio
async def test_hybrid_source_deterministic_close_reconnect_and_revoke_cleanup() -> None:
    lease = uuid4()
    now = datetime.now(UTC)
    generator_closed = asyncio.Event()
    entered_http = asyncio.Event()

    async def blocking_packets() -> AsyncIterator[dict[str, object]]:
        try:
            entered_http.set()
            await asyncio.Event().wait()
            yield _http_packet(
                camera_external_id="cam-clean", lease_id=lease, sequence=1, captured_at=now
            )
        finally:
            generator_closed.set()

    push = BrowserPushFrameSource(
        stream_id="stream-clean",
        camera_external_id="cam-clean",
        session_id=lease,
        clock=lambda: now,
        read_timeout_seconds=2.0,
    )
    fallback = BrowserUplinkFrameSource(
        blocking_packets,
        stream_id="stream-clean",
        camera_external_id="cam-clean",
        session_id=lease,
    )
    hybrid = HybridBrowserFrameSource(push_source=push, fallback_source=fallback)
    await hybrid.connect()
    pending = asyncio.create_task(hybrid.read_frame())
    await asyncio.wait_for(entered_http.wait(), timeout=1.0)

    # close() cancels pending read and cleanly closes both sources.
    await asyncio.wait_for(hybrid.close(), timeout=1.0)
    assert await pending is None
    assert generator_closed.is_set()
    assert not hybrid.is_connected
    assert not push.is_connected
    assert not fallback.is_connected

    # Reconnect after close() works (StreamWorker timeout-backoff compatibility).
    await hybrid.connect()
    assert hybrid.is_connected and push.is_connected
    push.mark_ws_connected()
    ws_pending = asyncio.create_task(hybrid.read_frame())
    await asyncio.sleep(0.02)
    await asyncio.wait_for(hybrid.close(), timeout=1.0)
    assert await ws_pending is None
    assert not hybrid.is_connected and not push.is_connected and not fallback.is_connected

    # Identity mismatch between push and fallback is rejected fail-closed.
    with pytest.raises(ValueError, match="share stream"):
        HybridBrowserFrameSource(
            push_source=BrowserPushFrameSource(
                stream_id="other-stream",
                camera_external_id="cam-clean",
                session_id=lease,
            ),
            fallback_source=fallback,
        )

    # Reconnect again, buffer a WS frame, then verify revoke() permanently blocks both sources.
    await hybrid.connect()
    push.mark_ws_connected()
    await push.push_payload(
        encode_browser_push_binary_frame(
            lease_id=lease,
            sequence=10,
            captured_at=_utc_iso(now),
            width=32,
            height=24,
            jpeg_bytes=_make_jpeg(32, 24),
        )
    )
    # Revoke wipes buffered pixels and permanently blocks both sources.
    hybrid.revoke()
    assert not hybrid.is_connected
    assert not push.is_connected
    assert not fallback.is_connected
    assert not push.has_active_ws_client
    assert await hybrid.read_frame() is None
    with pytest.raises(BrowserPushFrameError) as exc_info:
        await push.push_payload(
            encode_browser_push_binary_frame(
                lease_id=lease,
                sequence=11,
                captured_at=_utc_iso(now),
                width=32,
                height=24,
                jpeg_bytes=_make_jpeg(32, 24),
            )
        )
    assert exc_info.value.code == "GENERATION_REVOKED"
    with pytest.raises(SourceConnectionError):
        await hybrid.connect()
    with pytest.raises(SourceConnectionError):
        await push.connect()
    with pytest.raises(SourceConnectionError):
        await fallback.connect()
    await hybrid.close()


@pytest.mark.anyio
async def test_media_host_mounts_browser_push_router_and_streams_hybrid_ws_to_http_fallback() -> (
    None
):
    camera_id = str(uuid4())
    generation_id = str(uuid4())
    lease = uuid4()
    http_calls = 0
    http_ready = asyncio.Event()
    http_sent = False

    async def read_packet(after_sequence: int) -> dict[str, object] | None:
        nonlocal http_calls, http_sent
        http_calls += 1
        if http_ready.is_set() and not http_sent and after_sequence >= 2:
            http_sent = True
            return _http_packet(
                camera_external_id="cam-media-hybrid",
                lease_id=lease,
                sequence=after_sequence + 1,
                width=64,
                height=48,
            )
        return None

    push = BrowserPushFrameSource(
        stream_id="stream-media-hybrid",
        camera_external_id="cam-media-hybrid",
        session_id=lease,
        read_timeout_seconds=1.5,
    )
    fallback = BrowserUplinkFrameSource.from_frame_reader(
        read_packet,
        stream_id="stream-media-hybrid",
        camera_external_id="cam-media-hybrid",
        session_id=lease,
    )
    hybrid = HybridBrowserFrameSource(push_source=push, fallback_source=fallback)
    binding = BrowserPushIngestBinding(
        camera_id=camera_id,
        camera_external_id="cam-media-hybrid",
        generation_id=generation_id,
        lease_id=str(lease),
        source=push,
    )
    queue = PreviewFrameQueue()
    stream = StreamWorker(
        StreamConfig(
            stream_id="stream-media-hybrid",
            camera_external_id="cam-media-hybrid",
            source_url="browser://cam-media-hybrid",
            is_live=True,
        ),
        source=hybrid,
        preview_frames=queue,
        browser_uplink_session_id=lease,
    )
    observer = CameraPreviewObserver(
        "cam-media-hybrid",
        queue,
        source_kind="LIVE",
        is_streaming=lambda: stream.state == StreamState.STREAMING,
    )
    observers: dict[str, CameraPreviewObserver] = {}
    stop, bound = asyncio.Event(), asyncio.Event()
    ports: list[int] = []
    seen_seqs: list[int] = []

    class Worker:
        async def run(self):
            await stream.start()
            try:
                while not stop.is_set():
                    try:
                        frame = await asyncio.wait_for(stream.get_frame(), timeout=0.05)
                        seen_seqs.append(frame.sequence_number)
                    except TimeoutError:
                        continue
                return replace(_clean_result(), frames_processed=len(seen_seqs))
            finally:
                await stream.stop()

    async def preflight():
        return None

    async def open_model():
        return cast(DetectorProtocol, object())

    async def close_model():
        return None

    def sessions(_detector):
        observers["cam-media-hybrid"] = observer
        return (
            CameraSession(
                "stream-media-hybrid", "cam-media-hybrid", Worker(), _StopPoller(), preview=observer
            ),
        )

    def on_bound(port: int) -> None:
        ports.append(port)
        bound.set()

    host_task = asyncio.create_task(
        run_with_camera_preview(
            RuntimePlan(preflight, open_model, close_model, sessions),
            observers,
            SecretStr(PREVIEW_TOKEN),
            host="127.0.0.1",
            port=0,
            on_bound=on_bound,
            worker_generation_ids={"cam-media-hybrid": generation_id},
            browser_push_bindings={"cam-media-hybrid": binding},
        )
    )
    try:
        await asyncio.wait_for(bound.wait(), timeout=2.0)
        await until(lambda: push.is_connected)
        ws_url = f"ws://127.0.0.1:{ports[0]}/v1/realtime/browser-ingest"
        headers = _ingest_headers(
            camera_id=camera_id,
            generation_id=generation_id,
            lease_id=lease,
            camera_external_id="cam-media-hybrid",
        )

        # Unauthorized WS rejected fail-closed.
        with pytest.raises((InvalidStatus, ConnectionClosed)):
            async with websockets.connect(
                ws_url,
                additional_headers={**headers, "Authorization": "Bearer wrong-token"},
                proxy=None,
            ):
                pass

        # Connect authenticated WS push client and push seq 1 & 2 -> acked & streamed to preview.
        async with websockets.connect(ws_url, additional_headers=headers, proxy=None) as ws:
            assert ws.response.headers.get("x-smartsite-worker-generation") == generation_id
            assert push.has_active_ws_client is True
            http_calls_after_first_push: int | None = None
            jpeg = _make_jpeg(64, 48)
            for seq in (1, 2):
                await ws.send(
                    encode_browser_push_binary_frame(
                        lease_id=lease,
                        sequence=seq,
                        captured_at=_utc_iso(),
                        width=64,
                        height=48,
                        jpeg_bytes=jpeg,
                    )
                )
                ack = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.0))
                assert ack["type"] == "ack"
                assert ack["v"] == 1
                assert ack["sequence"] == seq
                assert ack["recommendedIntervalMs"] == BROWSER_PUSH_RECOMMENDED_INTERVAL_MS
                # BrowserPushFrameSource is a 1-slot latest-only buffer; synchronize on consumer
                # receipt before pushing the next frame so seq=2 cannot overwrite seq=1.
                await until(lambda s=seq: s in seen_seqs)
                if seq == 1:
                    # Hybrid handover suppresses HTTP fallback upon the first validated WS frame.
                    http_calls_after_first_push = http_calls
            assert http_calls_after_first_push is not None
            assert http_calls == http_calls_after_first_push

            # Verify live /v1/realtime/video-stream serves the pushed frame.
            await until(lambda: observer.latest() is not None)
            async with (
                httpx.AsyncClient(
                    base_url=f"http://127.0.0.1:{ports[0]}", trust_env=False, timeout=2.0
                ) as client,
                client.stream(
                    "GET",
                    "/v1/realtime/video-stream?cameraExternalId=cam-media-hybrid",
                    headers={"Authorization": f"Bearer {PREVIEW_TOKEN}"},
                ) as resp,
            ):
                assert resp.status_code == 200
                line = json.loads(await resp.aiter_lines().__anext__())
                assert int(line["sequenceNumber"]) in (1, 2)
            assert http_calls == http_calls_after_first_push

        # After WS closes, push.has_active_ws_client flips False and HTTP fallback delivers seq 3.
        await until(lambda: not push.has_active_ws_client)
        http_ready.set()
        await until(lambda: 3 in seen_seqs)
        assert seen_seqs == [1, 2, 3]
        stop.set()
        report = await asyncio.wait_for(host_task, timeout=3.0)
        assert report.cameras[0].frames_processed == 3
    finally:
        stop.set()
        if not host_task.done():
            host_task.cancel()
            await asyncio.gather(host_task, return_exceptions=True)
    assert not push.is_connected


@pytest.mark.anyio
async def test_site_source_operator_ws_proxy_and_fail_closed_when_missing_or_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Fail-closed (WS close 1008) when browser_workers is None.
    app_no_bw, owners_no_bw, doc_no_bw = _build_site_operator(
        tmp_path / "no-bw", browser_ports=None
    )
    assert owners_no_bw.browser_workers is None
    try:
        async with _serve_asgi(app_no_bw) as port_no_bw:
            with pytest.raises((InvalidStatus, ConnectionClosed)):
                async with websockets.connect(
                    f"ws://127.0.0.1:{port_no_bw}/v1/realtime/browser-ingest",
                    additional_headers=_ingest_headers(
                        camera_id=str(uuid4()),
                        generation_id=str(uuid4()),
                        lease_id=uuid4(),
                        camera_external_id="cam-missing",
                    ),
                    proxy=None,
                ):
                    pass
    finally:
        await owners_no_bw.close()

    # 2. Active WS proxy through site_source_operator -> child browser_push_ingest_router,
    #    then fail-closed on owners.close().
    child_ports = _free_ports(2)
    app, owners, doc = _build_site_operator(tmp_path / "with-bw", browser_ports=child_ports)
    assert owners.browser_workers is not None

    async def spawn_stub(*args, **kwargs):
        return _StubProcess()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_stub)

    site_id = str(doc["siteId"])
    camera_id = str(uuid4())
    generation_id = str(uuid4())
    lease_id = uuid4()
    camera_external_id = "cam-site-ws"

    push = BrowserPushFrameSource(
        stream_id="stream-site-ws",
        camera_external_id=camera_external_id,
        session_id=lease_id,
        read_timeout_seconds=1.0,
    )
    await push.connect()
    child_app = FastAPI()
    child_app.include_router(
        browser_push_ingest_router(
            {
                camera_external_id: BrowserPushIngestBinding(
                    camera_id=camera_id,
                    camera_external_id=camera_external_id,
                    generation_id=generation_id,
                    lease_id=str(lease_id),
                    source=push,
                )
            },
            SecretStr(PREVIEW_TOKEN),
        )
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://operator"
        ) as client:
            start_resp = await client.post(
                f"/v1/browser-workers/{site_id}/{camera_id}/{generation_id}/start",
                headers=_auth_headers(camera_id),
                json=_payload(
                    site_id=site_id,
                    camera_id=camera_id,
                    generation_id=generation_id,
                    lease_id=str(lease_id),
                    camera_external_id=camera_external_id,
                    expires_at=datetime.now(UTC) + timedelta(seconds=120),
                ),
            )
            assert start_resp.status_code == 200, start_resp.text

        active = owners.browser_workers.active_preview_slot(camera_external_id)
        assert active is not None
        _, _, allocated_child_port = active

        async with (
            _serve_asgi(child_app, port=allocated_child_port),
            _serve_asgi(app) as operator_port,
        ):
            ws_url = f"ws://127.0.0.1:{operator_port}/v1/realtime/browser-ingest"
            headers = _ingest_headers(
                camera_id=camera_id,
                generation_id=generation_id,
                lease_id=lease_id,
                camera_external_id=camera_external_id,
            )
            async with websockets.connect(ws_url, additional_headers=headers, proxy=None) as ws:
                assert ws.response.headers.get("x-smartsite-worker-generation") == generation_id
                await ws.send(
                    encode_browser_push_binary_frame(
                        lease_id=lease_id,
                        sequence=1,
                        captured_at=_utc_iso(),
                        width=32,
                        height=24,
                        jpeg_bytes=_make_jpeg(32, 24),
                    )
                )
                ack = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.0))
                assert ack["type"] == "ack" and ack["sequence"] == 1
                frame = await asyncio.wait_for(push.read_frame(), timeout=1.0)
                assert frame is not None and frame.sequence_number == 1

                # Marking owners.closed=True fails closed on new WS connects even before slot stop.
                owners.closed = True
                with pytest.raises((InvalidStatus, ConnectionClosed)):
                    async with websockets.connect(ws_url, additional_headers=headers, proxy=None):
                        pass

                # Closing owners immediately closes active WS and rejects new WS connections.
                await owners.close()
                assert owners.closed is True
                with pytest.raises(ConnectionClosed):
                    while True:
                        await asyncio.wait_for(ws.recv(), timeout=1.0)

            with pytest.raises((InvalidStatus, ConnectionClosed)):
                async with websockets.connect(ws_url, additional_headers=headers, proxy=None):
                    pass
    finally:
        await push.close()
        if not owners.closed:
            await owners.close()


@pytest.mark.anyio
async def test_run_camera_runtime_wires_hybrid_source_and_push_binding_when_preview_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, bundle = document(tmp_path)
    camera = manifest["cameras"][0]
    camera["source"] = {"kind": "browser"}
    camera["sampledContinuity"] = {"maxSourceSequenceGap": 64, "maxCaptureGapMs": 2000}
    generation = json.loads((tmp_path / "generation.json").read_text())
    assignment = {
        "siteId": camera["trackedV17"]["siteId"],
        "cameraId": camera["cameraId"],
        "leaseId": generation["streamSessionId"],
        "readerSecret": "r" * 43,
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    assignment_path = tmp_path / "browser.json"
    assignment_path.write_text(json.dumps(assignment))
    assignment_path.chmod(0o600)

    http_calls: list[str] = []

    def http(request: httpx.Request) -> httpx.Response:
        http_calls.append(request.url.path)
        return httpx.Response(204)

    def runtime_backend(_settings: Settings) -> BackendClient:
        return BackendClient("https://backend.test", "service", transport=httpx.MockTransport(http))

    def runtime_config(_settings: Settings, **options: object) -> BackendConfigurationClient:
        assert options == {"policy_v2": True}
        return BackendConfigurationClient(
            "https://backend.test",
            "service",
            policy_v2=True,
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200,
                    json=bundle.model_dump(mode="json", by_alias=True),
                    headers={"ETag": f'"sha256:{bundle.bundle_sha256}"'},
                )
            ),
        )

    captured: dict[str, object] = {}

    async def fake_run_with_camera_preview(
        plan: RuntimePlan,
        observers: dict[str, CameraPreviewObserver],
        service_token: SecretStr,
        *,
        host: str,
        port: int,
        worker_generation_ids: dict[str, str] | None = None,
        browser_push_bindings: dict[str, BrowserPushIngestBinding] | None = None,
    ) -> RuntimeReport:
        captured["port"] = port
        captured["worker_generation_ids"] = worker_generation_ids
        captured["browser_push_bindings"] = browser_push_bindings
        assert browser_push_bindings is not None
        assert camera["cameraExternalId"] in browser_push_bindings
        binding = browser_push_bindings[camera["cameraExternalId"]]
        assert binding.camera_id == camera["cameraId"].lower()
        assert binding.generation_id == generation["workerGenerationId"]
        assert binding.lease_id == assignment["leaseId"].lower()
        assert binding.is_current is not None and binding.is_current() is True

        assert await plan.preflight() is None
        session = plan.build_sessions(cast(DetectorProtocol, SimpleNamespace()))[0]
        stream = session.worker._stream
        assert isinstance(stream.source, GenerationBoundSource)
        assert isinstance(stream.source._source, HybridBrowserFrameSource)
        assert stream.source._source._push is binding.source
        assert stream._browser_uplink_session_id == UUID(assignment["leaseId"])

        # A connected socket may still use HTTP until its first validated push frame.
        binding.source.mark_ws_connected()
        await stream.start()
        try:
            await until(lambda: binding.source.is_connected)
            assert binding.source.has_active_ws_client is True
            await binding.source.push_payload(
                encode_browser_push_binary_frame(
                    lease_id=UUID(assignment["leaseId"]),
                    sequence=7,
                    captured_at=_utc_iso(),
                    width=32,
                    height=24,
                    jpeg_bytes=_make_jpeg(32, 24),
                )
            )
            frame = await asyncio.wait_for(stream.get_frame(), timeout=1.0)
            assert frame.sequence_number == 7
            assert str(frame.session_id) == assignment["leaseId"]
            captured["http_calls_after_first_push"] = len(http_calls)
            await binding.source.push_payload(
                encode_browser_push_binary_frame(
                    lease_id=UUID(assignment["leaseId"]),
                    sequence=8,
                    captured_at=_utc_iso(),
                    width=32,
                    height=24,
                    jpeg_bytes=_make_jpeg(32, 24),
                )
            )
            assert (await asyncio.wait_for(stream.get_frame(), timeout=1)).sequence_number == 8
        finally:
            await stream.stop()
        return RuntimeReport(
            (CameraOutcome(camera["streamId"], camera["cameraExternalId"], "stopped"),),
            model_loaded=True,
            model_closed=True,
        )

    monkeypatch.setattr(cli.BackendClient, "from_settings", runtime_backend)
    monkeypatch.setattr(cli.BackendConfigurationClient, "from_settings", runtime_config)
    monkeypatch.setattr(cli, "run_with_camera_preview", fake_run_with_camera_preview)

    settings = Settings(_env_file=None, preview_service_token=SecretStr(PREVIEW_TOKEN))
    await cli.run_manifest(
        manifest_path,
        settings=settings,
        browser_reader_assignment_file=assignment_path,
        preview_port=62111,
    )
    assert captured["port"] == 62111
    bindings = cast(dict[str, BrowserPushIngestBinding], captured["browser_push_bindings"])
    # On exit, runtime revokes push source cleanly.
    assert not bindings[camera["cameraExternalId"]].source.is_connected
    with pytest.raises(SourceConnectionError):
        await bindings[camera["cameraExternalId"]].source.connect()
    assert len(http_calls) == captured["http_calls_after_first_push"]
