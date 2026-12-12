"""Lean deterministic regression tests for Finding 1 browser frame-gap & HTTP 503 recovery."""

from __future__ import annotations

import asyncio
import json
import ssl
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import httpx
import pytest
import websockets
from fastapi import FastAPI
from pydantic import SecretStr
from test_browser_push_ingest import _ingest_headers, _make_jpeg, _serve_asgi, _utc_iso
from test_browser_worker_control import PREVIEW_TOKEN
from test_hybrid_heartbeat_multiviewer import _generation_credential, _http_packet
from websockets.exceptions import ConnectionClosed, InvalidStatus

from smartsite_ai.browser_push_ingest_api import (
    BrowserPushIngestBinding,
    browser_push_ingest_router,
)
from smartsite_ai.ingestion.browser_uplink import (
    BrowserPushFrameError,
    BrowserPushFrameSource,
    BrowserUplinkFrameSource,
    HybridBrowserFrameSource,
    encode_browser_push_binary_frame,
)
from smartsite_ai.ingestion.config import StreamConfig
from smartsite_ai.ingestion.source import (
    SourceConnectionError,
    SourceReadError,
    SourceTimeoutError,
    SourceTransientTransportError,
)
from smartsite_ai.ingestion.status import StreamState
from smartsite_ai.ingestion.testing import FakeSleeper
from smartsite_ai.ingestion.worker import StreamWorker
from smartsite_ai.integrations.backend_client import (
    BackendClient,
    TransientBrowserFrameReadError,
)
from smartsite_ai.integrations.worker_generation import GenerationBoundSource
from smartsite_ai.runtime.browser_reader_assignment import BrowserReaderAssignment
from smartsite_ai.tools.run_camera_runtime import _read_browser_frame_packet


async def _wait_for(predicate: Callable[[], bool], *, timeout: float = 3.0) -> None:
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.01)


@pytest.mark.anyio
async def test_browser_push_close_reconnect_preserves_live_ws_but_revoke_clears_it() -> None:
    now = datetime(2026, 12, 7, 1, 0, 0, tzinfo=UTC)
    lease = uuid4()
    jpeg = _make_jpeg(32, 24)
    push = BrowserPushFrameSource(
        stream_id="stream-close-reconnect",
        camera_external_id="cam-close-reconnect",
        session_id=lease,
        clock=lambda: now,
        read_timeout_seconds=0.1,
    )

    await push.connect()
    try:
        push.mark_ws_connected()
        await push.push_payload(
            encode_browser_push_binary_frame(
                lease_id=lease,
                sequence=1,
                captured_at=_utc_iso(now),
                width=32,
                height=24,
                jpeg_bytes=jpeg,
            )
        )
        await push.close()
        assert not push.is_connected and not push.has_active_ws_client
        with pytest.raises(BrowserPushFrameError) as closed_exc:
            await push.push_payload(
                encode_browser_push_binary_frame(
                    lease_id=lease,
                    sequence=2,
                    captured_at=_utc_iso(now),
                    width=32,
                    height=24,
                    jpeg_bytes=jpeg,
                )
            )
        assert closed_exc.value.code == "GENERATION_REVOKED"

        # Transient close/reconnect preserves the live WS client and wipes old buffered pixels.
        await push.connect()
        assert push.is_connected is True and push.has_active_ws_client is True
        await push.push_payload(
            encode_browser_push_binary_frame(
                lease_id=lease,
                sequence=2,
                captured_at=_utc_iso(now),
                width=32,
                height=24,
                jpeg_bytes=jpeg,
            )
        )
        frame = await push.read_frame()
        assert frame is not None and frame.sequence_number == 2

        # Permanent fail-closed revoke clears WS state and forbids reconnect.
        push.revoke()
        assert not push.is_connected and not push.has_active_ws_client
        with pytest.raises(SourceConnectionError):
            await push.connect()
    finally:
        await push.close()


@pytest.mark.anyio
async def test_live_ws_short_gap_avoids_reconnect_and_http_fallback_until_recovery(
    monkeypatch,
) -> None:
    camera_id, generation_id, lease = str(uuid4()), str(uuid4()), uuid4()
    external = "cam-ws-short-gap"
    generation = _generation_credential(
        camera_id=camera_id, generation_id=generation_id, lease_id=lease
    )
    http_calls = 0

    async def failing_http(_after_sequence: int) -> dict[str, object] | None:
        nonlocal http_calls
        http_calls += 1
        await asyncio.sleep(0.1)
        raise SourceTransientTransportError("Browser frame transport failed")

    push = BrowserPushFrameSource(
        stream_id="stream-ws-gap",
        camera_external_id=external,
        session_id=lease,
        read_timeout_seconds=0.03,
    )
    fallback = BrowserUplinkFrameSource.from_frame_reader(
        failing_http, stream_id="stream-ws-gap", camera_external_id=external, session_id=lease
    )
    hybrid = HybridBrowserFrameSource(push_source=push, fallback_source=fallback)
    original_read = hybrid.read_frame
    first_read = True

    async def read_established_stream():
        nonlocal first_read
        if first_read:
            # This case measures gaps after establishment; startup has separate coverage.
            await asyncio.wait_for(push.wait_ws_streaming(), timeout=3)
            first_read = False
        return await original_read()

    monkeypatch.setattr(hybrid, "read_frame", read_established_stream)
    bound_source = GenerationBoundSource(hybrid, generation, browser_uplink_session_id=lease)
    stream = StreamWorker(
        StreamConfig(
            stream_id="stream-ws-gap",
            camera_external_id=external,
            source_url=f"browser://{external}",
            is_live=True,
            max_queue_size=1,
            max_consecutive_failures=3,
        ),
        source=bound_source,
        sleeper=FakeSleeper(),
        browser_uplink_session_id=lease,
    )
    app = FastAPI()
    app.include_router(
        browser_push_ingest_router(
            {
                external: BrowserPushIngestBinding(
                    camera_id=camera_id,
                    camera_external_id=external,
                    generation_id=generation_id,
                    lease_id=str(lease),
                    source=push,
                )
            },
            SecretStr(PREVIEW_TOKEN),
            idle_timeout_seconds=5.0,
        )
    )
    jpeg = _make_jpeg(32, 24)
    async with _serve_asgi(app) as port:
        await stream.start()
        try:
            await _wait_for(lambda: push.is_connected)
            ws_url = f"ws://127.0.0.1:{port}/v1/realtime/browser-ingest"
            headers = _ingest_headers(
                camera_id=camera_id,
                generation_id=generation_id,
                lease_id=lease,
                camera_external_id=external,
            )
            async with websockets.connect(ws_url, additional_headers=headers, proxy=None) as ws:
                await _wait_for(lambda: push.has_active_ws_client)
                for seq in (1, 2):
                    await ws.send(
                        encode_browser_push_binary_frame(
                            lease_id=lease,
                            sequence=seq,
                            captured_at=_utc_iso(),
                            width=32,
                            height=24,
                            jpeg_bytes=jpeg,
                        )
                    )
                    ack = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.0))
                    assert ack["type"] == "ack" and ack["sequence"] == seq
                    assert (
                        await asyncio.wait_for(stream.get_frame(), timeout=1.0)
                    ).sequence_number == seq

                # PR #164 keeps HTTP fallback active until the first validated push frame;
                # pre-first-push startup timeouts/reconnects are not measured by this
                # post-establishment short-gap check.
                calls_after_first_push = http_calls
                reconnects_after_first_push = stream.reconnect_attempts
                # Pause past max_consecutive_failures=3 while WS remains open below idle_timeout.
                await _wait_for(
                    lambda: (
                        getattr(stream, "_idle_timeouts", 0) >= 4
                        or stream.state == StreamState.ERROR
                    )
                )
                assert push.has_active_ws_client is True
                assert stream.state == StreamState.STREAMING
                assert stream.reconnect_attempts == reconnects_after_first_push
                assert http_calls == calls_after_first_push

                for seq in (3, 4):
                    await ws.send(
                        encode_browser_push_binary_frame(
                            lease_id=lease,
                            sequence=seq,
                            captured_at=_utc_iso(),
                            width=32,
                            height=24,
                            jpeg_bytes=jpeg,
                        )
                    )
                    ack = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.0))
                    assert ack["type"] == "ack" and ack["sequence"] == seq
                    assert (
                        await asyncio.wait_for(stream.get_frame(), timeout=1.0)
                    ).sequence_number == seq
                assert stream.reconnect_attempts == reconnects_after_first_push
                assert http_calls == calls_after_first_push

                # Lease/monotonic invariants remain intact after gap recovery.
                await ws.send(
                    encode_browser_push_binary_frame(
                        lease_id=lease,
                        sequence=4,
                        captured_at=_utc_iso(),
                        width=32,
                        height=24,
                        jpeg_bytes=jpeg,
                    )
                )
                err = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.0))
                assert err == {"type": "error", "v": 1, "code": "NON_MONOTONIC_SEQUENCE"}
                with pytest.raises(ConnectionClosed) as closed:
                    await asyncio.wait_for(ws.recv(), timeout=1.0)
                assert closed.value.rcvd is not None and closed.value.rcvd.code == 1008
        finally:
            await stream.stop()


@pytest.mark.anyio
async def test_actual_ws_disconnect_idle_hung_and_generation_expiry_stay_bounded() -> None:
    clock_now = [datetime(2026, 12, 7, 1, 0, 0, tzinfo=UTC)]
    jpeg = _make_jpeg(32, 24)

    # 1. Actual WS disconnect with empty HTTP uplink terminates at max_consecutive_failures=3.
    lease_1 = uuid4()
    push_1 = BrowserPushFrameSource(
        stream_id="s-disc",
        camera_external_id="c-disc",
        session_id=lease_1,
        clock=lambda: clock_now[0],
        read_timeout_seconds=0.03,
    )
    fallback_1 = BrowserUplinkFrameSource.from_frame_reader(
        lambda _after: asyncio.sleep(0, result=None),
        stream_id="s-disc",
        camera_external_id="c-disc",
        session_id=lease_1,
    )
    stream_1 = StreamWorker(
        StreamConfig(
            stream_id="s-disc",
            camera_external_id="c-disc",
            source_url="browser://c-disc",
            is_live=True,
            max_queue_size=1,
            max_consecutive_failures=3,
        ),
        source=HybridBrowserFrameSource(push_source=push_1, fallback_source=fallback_1),
        sleeper=FakeSleeper(),
        browser_uplink_session_id=lease_1,
    )
    await stream_1.start()
    try:
        await _wait_for(lambda: push_1.is_connected)
        push_1.mark_ws_connected()
        await push_1.push_payload(
            encode_browser_push_binary_frame(
                lease_id=lease_1,
                sequence=1,
                captured_at=_utc_iso(clock_now[0]),
                width=32,
                height=24,
                jpeg_bytes=jpeg,
            )
        )
        assert (await asyncio.wait_for(stream_1.get_frame(), timeout=1.0)).sequence_number == 1
        push_1.mark_ws_disconnected()
        await _wait_for(lambda: stream_1.state == StreamState.ERROR)
        assert push_1.is_connected is False
    finally:
        await stream_1.stop()

    # 2. Hung WS that neither pushes nor closes is bounded (no infinite retry).
    lease_2 = uuid4()
    push_2 = BrowserPushFrameSource(
        stream_id="s-hung",
        camera_external_id="c-hung",
        session_id=lease_2,
        read_timeout_seconds=0.03,
    )
    fallback_2 = BrowserUplinkFrameSource.from_frame_reader(
        lambda _after: asyncio.sleep(0, result=None),
        stream_id="s-hung",
        camera_external_id="c-hung",
        session_id=lease_2,
    )
    stream_2 = StreamWorker(
        StreamConfig(
            stream_id="s-hung",
            camera_external_id="c-hung",
            source_url="browser://c-hung",
            is_live=True,
            max_queue_size=1,
            max_consecutive_failures=2,
        ),
        source=HybridBrowserFrameSource(push_source=push_2, fallback_source=fallback_2),
        sleeper=FakeSleeper(),
        browser_uplink_session_id=lease_2,
        max_idle_timeouts=3,
    )
    await stream_2.start()
    try:
        await _wait_for(lambda: push_2.is_connected)
        push_2.mark_ws_connected()
        await _wait_for(lambda: stream_2.state == StreamState.ERROR)
        assert push_2.is_connected is False
    finally:
        await stream_2.stop()

    # 3. Generation expiry during silent WS frame gap fails closed immediately on next tick.
    cam_3, gen_3, lease_3 = str(uuid4()), str(uuid4()), uuid4()
    cred_3 = _generation_credential(
        camera_id=cam_3, generation_id=gen_3, lease_id=lease_3
    ).model_copy(update={"expires_at": _utc_iso(clock_now[0] + timedelta(seconds=30))})
    push_3 = BrowserPushFrameSource(
        stream_id="s-exp",
        camera_external_id="c-exp",
        session_id=lease_3,
        clock=lambda: clock_now[0],
        read_timeout_seconds=0.04,
    )
    fallback_3 = BrowserUplinkFrameSource.from_frame_reader(
        lambda _after: asyncio.sleep(0, result=None),
        stream_id="s-exp",
        camera_external_id="c-exp",
        session_id=lease_3,
    )
    bound_3 = GenerationBoundSource(
        HybridBrowserFrameSource(push_source=push_3, fallback_source=fallback_3),
        cred_3,
        clock=lambda: clock_now[0],
        browser_uplink_session_id=lease_3,
    )
    stream_3 = StreamWorker(
        StreamConfig(
            stream_id="s-exp",
            camera_external_id="c-exp",
            source_url="browser://c-exp",
            is_live=True,
            max_queue_size=1,
            max_consecutive_failures=1,
        ),
        source=bound_3,
        sleeper=FakeSleeper(),
        browser_uplink_session_id=lease_3,
    )
    await stream_3.start()
    try:
        await _wait_for(lambda: push_3.is_connected)
        push_3.mark_ws_connected()
        await push_3.push_payload(
            encode_browser_push_binary_frame(
                lease_id=lease_3,
                sequence=1,
                captured_at=_utc_iso(clock_now[0]),
                width=32,
                height=24,
                jpeg_bytes=jpeg,
            )
        )
        assert (await asyncio.wait_for(stream_3.get_frame(), timeout=1.0)).sequence_number == 1
        clock_now[0] += timedelta(seconds=31)
        await _wait_for(lambda: stream_3.state == StreamState.ERROR)
        assert push_3.is_connected is False
    finally:
        await stream_3.stop()

    # 4. Real WS router INGEST_IDLE_TIMEOUT (1001) clears WS state and stops StreamWorker.
    cam_4, gen_4, lease_4 = str(uuid4()), str(uuid4()), uuid4()
    ext_4 = "c-idle"
    push_4 = BrowserPushFrameSource(
        stream_id="s-idle", camera_external_id=ext_4, session_id=lease_4, read_timeout_seconds=0.05
    )
    fallback_4 = BrowserUplinkFrameSource.from_frame_reader(
        lambda _after: asyncio.sleep(0, result=None),
        stream_id="s-idle",
        camera_external_id=ext_4,
        session_id=lease_4,
    )
    stream_4 = StreamWorker(
        StreamConfig(
            stream_id="s-idle",
            camera_external_id=ext_4,
            source_url=f"browser://{ext_4}",
            is_live=True,
            max_queue_size=1,
            max_consecutive_failures=3,
        ),
        source=HybridBrowserFrameSource(push_source=push_4, fallback_source=fallback_4),
        sleeper=FakeSleeper(),
        browser_uplink_session_id=lease_4,
    )
    app_4 = FastAPI()
    app_4.include_router(
        browser_push_ingest_router(
            {
                ext_4: BrowserPushIngestBinding(
                    camera_id=cam_4,
                    camera_external_id=ext_4,
                    generation_id=gen_4,
                    lease_id=str(lease_4),
                    source=push_4,
                )
            },
            SecretStr(PREVIEW_TOKEN),
            idle_timeout_seconds=0.25,
        )
    )
    async with _serve_asgi(app_4) as port:
        await stream_4.start()
        try:
            await _wait_for(lambda: push_4.is_connected)
            ws_url = f"ws://127.0.0.1:{port}/v1/realtime/browser-ingest"
            hdrs = _ingest_headers(
                camera_id=cam_4, generation_id=gen_4, lease_id=lease_4, camera_external_id=ext_4
            )
            async with websockets.connect(ws_url, additional_headers=hdrs, proxy=None) as ws:
                err = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.5))
                assert err == {"type": "error", "v": 1, "code": "INGEST_IDLE_TIMEOUT"}
            await _wait_for(lambda: stream_4.state == StreamState.ERROR)
            assert push_4.has_active_ws_client is False and push_4.is_connected is False
        finally:
            await stream_4.stop()


@pytest.mark.anyio
async def test_http_503_temporary_failure_recovers_and_persistent_503_is_bounded() -> None:
    site_id, camera_id = uuid4(), uuid4()
    generation_id = str(uuid4())
    secret = SecretStr("s" * 43)

    # 1. Counter-driven transient 503 outage via real BackendClient -> _read_browser_frame_packet.
    lease_a, external_a = uuid4(), "cam-503-recover"
    attempts_a = 0
    assignment_a = BrowserReaderAssignment(
        siteId=site_id, cameraId=camera_id, leaseId=lease_a, readerSecret=secret
    )

    def handle_transient_503(request: httpx.Request) -> httpx.Response:
        nonlocal attempts_a
        attempts_a += 1
        if attempts_a <= 4:
            return httpx.Response(503, request=request)
        # Keep mock idempotent by afterSequence so a timed-out HTTP retry cannot skip seq 2.
        after_sequence = int(request.url.params.get("afterSequence", "0"))
        if after_sequence < 2:
            return httpx.Response(
                200,
                json=_http_packet(
                    camera_external_id=external_a,
                    lease_id=lease_a,
                    sequence=after_sequence + 1,
                ),
                request=request,
            )
        return httpx.Response(204, request=request)

    # Use 0.40s so transient 503s still cross both inner backoff and an outer StreamWorker
    # keep_connected=True window while avoiding JPEG threadpool and 0.15s poll starvation.
    push_a = BrowserPushFrameSource(
        stream_id="s-503-a",
        camera_external_id=external_a,
        session_id=lease_a,
        read_timeout_seconds=0.40,
    )
    async with BackendClient(
        "https://backend.test",
        "test-service-token",
        transport=httpx.MockTransport(handle_transient_503),
    ) as client_a:
        fallback_a = BrowserUplinkFrameSource.from_frame_reader(
            lambda after: _read_browser_frame_packet(client_a, assignment_a, after),
            stream_id="s-503-a",
            camera_external_id=external_a,
            session_id=lease_a,
        )
        stream_a = StreamWorker(
            StreamConfig(
                stream_id="s-503-a",
                camera_external_id=external_a,
                source_url=f"browser://{external_a}",
                is_live=True,
                max_queue_size=5,
                max_consecutive_failures=3,
            ),
            source=HybridBrowserFrameSource(push_source=push_a, fallback_source=fallback_a),
            sleeper=FakeSleeper(),
            browser_uplink_session_id=lease_a,
        )
        await stream_a.start()
        try:
            f1 = await asyncio.wait_for(stream_a.get_frame(), timeout=2.0)
            f2 = await asyncio.wait_for(stream_a.get_frame(), timeout=2.0)
            assert (f1.sequence_number, f2.sequence_number) == (1, 2)
            assert attempts_a > 4 and stream_a.state == StreamState.STREAMING
        finally:
            await stream_a.stop()

    # 2. Persistent 503 leaves WS attachable during backoff & terminates cleanly at limit=3.
    lease_b = uuid4()
    external_b = "cam-503-ws-attach"
    assignment_b = BrowserReaderAssignment(
        siteId=site_id, cameraId=camera_id, leaseId=lease_b, readerSecret=secret
    )
    http_calls_b = 0

    def handle_always_503(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls_b
        http_calls_b += 1
        return httpx.Response(503, request=request)

    push_b = BrowserPushFrameSource(
        stream_id="s-503-b",
        camera_external_id=external_b,
        session_id=lease_b,
        read_timeout_seconds=0.05,
    )
    app_b = FastAPI()
    app_b.include_router(
        browser_push_ingest_router(
            {
                external_b: BrowserPushIngestBinding(
                    camera_id=str(camera_id),
                    camera_external_id=external_b,
                    generation_id=generation_id,
                    lease_id=str(lease_b),
                    source=push_b,
                )
            },
            SecretStr(PREVIEW_TOKEN),
        )
    )
    jpeg = _make_jpeg(32, 24)
    async with BackendClient(
        "https://backend.test",
        "test-service-token",
        transport=httpx.MockTransport(handle_always_503),
    ) as client_b:
        fallback_b = BrowserUplinkFrameSource.from_frame_reader(
            lambda after: _read_browser_frame_packet(client_b, assignment_b, after),
            stream_id="s-503-b",
            camera_external_id=external_b,
            session_id=lease_b,
        )
        stream_b = StreamWorker(
            StreamConfig(
                stream_id="s-503-b",
                camera_external_id=external_b,
                source_url=f"browser://{external_b}",
                is_live=True,
                max_queue_size=5,
                max_consecutive_failures=3,
                reconnect_initial_delay=1.0,
                reconnect_jitter=0.0,
            ),
            source=HybridBrowserFrameSource(push_source=push_b, fallback_source=fallback_b),
            browser_uplink_session_id=lease_b,
        )
        async with _serve_asgi(app_b) as port:
            await stream_b.start()
            try:
                await _wait_for(lambda: stream_b.read_errors >= 1)
                ws_url = f"ws://127.0.0.1:{port}/v1/realtime/browser-ingest"
                headers = _ingest_headers(
                    camera_id=str(camera_id),
                    generation_id=generation_id,
                    lease_id=lease_b,
                    camera_external_id=external_b,
                )
                async with websockets.connect(ws_url, additional_headers=headers, proxy=None) as ws:
                    assert push_b.has_active_ws_client is True
                    calls_at_ws = http_calls_b
                    await ws.send(
                        encode_browser_push_binary_frame(
                            lease_id=lease_b,
                            sequence=1,
                            captured_at=_utc_iso(),
                            width=32,
                            height=24,
                            jpeg_bytes=jpeg,
                        )
                    )
                    ack = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.0))
                    assert ack["type"] == "ack" and ack["sequence"] == 1
                    assert (
                        await asyncio.wait_for(stream_b.get_frame(), timeout=0.6)
                    ).sequence_number == 1
                    assert http_calls_b == calls_at_ws
            finally:
                await stream_b.stop()

    lease_c, external_c = uuid4(), "cam-503-bound"
    assignment_c = BrowserReaderAssignment(
        siteId=site_id, cameraId=camera_id, leaseId=lease_c, readerSecret=secret
    )
    push_c = BrowserPushFrameSource(
        stream_id="s-503-c",
        camera_external_id=external_c,
        session_id=lease_c,
        read_timeout_seconds=0.05,
    )
    async with BackendClient(
        "https://backend.test",
        "test-service-token",
        transport=httpx.MockTransport(handle_always_503),
    ) as client_c:
        fallback_c = BrowserUplinkFrameSource.from_frame_reader(
            lambda after: _read_browser_frame_packet(client_c, assignment_c, after),
            stream_id="s-503-c",
            camera_external_id=external_c,
            session_id=lease_c,
        )
        hybrid_c = HybridBrowserFrameSource(push_source=push_c, fallback_source=fallback_c)
        stream_c = StreamWorker(
            StreamConfig(
                stream_id="s-503-c",
                camera_external_id=external_c,
                source_url=f"browser://{external_c}",
                is_live=True,
                max_queue_size=1,
                max_consecutive_failures=3,
            ),
            source=hybrid_c,
            sleeper=FakeSleeper(),
            browser_uplink_session_id=lease_c,
        )
        await stream_c.start()
        try:
            await _wait_for(lambda: stream_c.state == StreamState.ERROR)
            assert stream_c.read_errors == 3
            assert (
                not hybrid_c.is_connected
                and not push_c.is_connected
                and not fallback_c.is_connected
            )
        finally:
            await stream_c.stop()


@pytest.mark.anyio
async def test_backend_browser_frame_retry_classification_and_tls_exclusion() -> None:
    site_id, camera_id, lease_id = uuid4(), uuid4(), uuid4()
    secret = SecretStr("z" * 43)

    def _run_case(responder: Callable[[httpx.Request], httpx.Response]):
        async def _call():
            async with BackendClient(
                "https://backend.test",
                "test-service-token",
                transport=httpx.MockTransport(responder),
            ) as client:
                with pytest.raises(ValueError) as exc_info:
                    await client.read_browser_frame(site_id, camera_id, lease_id, 0, secret)
                assert secret.get_secret_value() not in str(exc_info.value)
                return exc_info.value

        return _call()

    for transient_status in (408, 429, 500, 502, 503, 504):
        exc = await _run_case(lambda req, code=transient_status: httpx.Response(code, request=req))
        assert isinstance(exc, TransientBrowserFrameReadError)

    for net_exc_factory in (
        lambda req: httpx.RemoteProtocolError("peer disconnected", request=req),
        lambda req: httpx.ReadTimeout("timed out", request=req),
        lambda req: httpx.ConnectError("connection reset", request=req),
    ):

        def _raise_net(req: httpx.Request, factory=net_exc_factory) -> httpx.Response:
            raise factory(req)

        exc = await _run_case(_raise_net)
        assert isinstance(exc, TransientBrowserFrameReadError)

    def _raise_tls(req: httpx.Request) -> httpx.Response:
        try:
            raise ssl.SSLCertVerificationError(1, "certificate verify failed")
        except ssl.SSLCertVerificationError as tls_err:
            raise httpx.ConnectError("tls verification failed", request=req) from tls_err

    non_transient_cases: list[Callable[[httpx.Request], httpx.Response]] = [
        lambda req: httpx.Response(401, request=req),
        lambda req: httpx.Response(403, request=req),
        lambda req: httpx.Response(404, request=req),
        lambda req: httpx.Response(307, headers={"Location": "https://other.test"}, request=req),
        lambda req: httpx.Response(
            200, headers={"Content-Type": "text/plain"}, content=b"{}", request=req
        ),
        lambda req: httpx.Response(
            200, headers={"Content-Type": "application/json"}, content=b"{bad-json", request=req
        ),
        lambda req: httpx.Response(
            200,
            headers={"Content-Type": "application/json"},
            content=b'{"a":1,"a":2}',
            request=req,
        ),
        lambda req: httpx.Response(
            200, headers={"Content-Type": "application/json"}, content=b"[]", request=req
        ),
        lambda req: httpx.Response(
            200,
            headers={"Content-Type": "application/json"},
            content=b"x" * 182_001,
            request=req,
        ),
        _raise_tls,
    ]
    for responder in non_transient_cases:
        exc = await _run_case(responder)
        assert not isinstance(exc, TransientBrowserFrameReadError)


@pytest.mark.anyio
@pytest.mark.parametrize("failure_kind", ["http_401", "http_403", "invalid_json", "tls_cert"])
async def test_non_transient_auth_invalid_json_and_tls_skip_keep_connected_branch(
    failure_kind: str,
) -> None:
    site_id, camera_id, lease_id = uuid4(), uuid4(), uuid4()
    secret = SecretStr("k" * 43)
    assignment = BrowserReaderAssignment(
        siteId=site_id, cameraId=camera_id, leaseId=lease_id, readerSecret=secret
    )
    calls = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if failure_kind == "http_401":
            return httpx.Response(401, request=request)
        if failure_kind == "http_403":
            return httpx.Response(403, request=request)
        if failure_kind == "invalid_json":
            return httpx.Response(
                200,
                headers={"Content-Type": "application/json"},
                content=b"{invalid",
                request=request,
            )
        try:
            raise ssl.SSLCertVerificationError(1, "verify failed")
        except ssl.SSLCertVerificationError as tls_err:
            raise httpx.ConnectError("tls verify failed", request=request) from tls_err

    async with BackendClient(
        "https://backend.test", "test-service-token", transport=httpx.MockTransport(handle)
    ) as client:
        # 1. HybridBrowserFrameSource does zero internal retries and emits ordinary SourceReadError.
        push_1 = BrowserPushFrameSource(
            stream_id="s-non-trans-1",
            camera_external_id="cam-non-trans",
            session_id=lease_id,
            read_timeout_seconds=0.2,
        )
        hybrid_1 = HybridBrowserFrameSource(
            push_source=push_1,
            fallback_source=BrowserUplinkFrameSource.from_frame_reader(
                lambda after: _read_browser_frame_packet(client, assignment, after),
                stream_id="s-non-trans-1",
                camera_external_id="cam-non-trans",
                session_id=lease_id,
            ),
        )
        await hybrid_1.connect()
        try:
            with pytest.raises(SourceReadError) as exc_info:
                await hybrid_1.read_frame()
            assert not isinstance(exc_info.value, SourceTransientTransportError)
            assert calls == 1
        finally:
            await hybrid_1.close()

        # 2. StreamWorker closes source immediately (does not take keep_connected=True branch).
        calls = 0
        push_connected_at_backoff: list[bool] = []
        push_2 = BrowserPushFrameSource(
            stream_id="s-non-trans-2",
            camera_external_id="cam-non-trans",
            session_id=lease_id,
            read_timeout_seconds=0.2,
        )

        async def record_sleep(_delay: float) -> None:
            push_connected_at_backoff.append(push_2.is_connected)

        stream = StreamWorker(
            StreamConfig(
                stream_id="s-non-trans-2",
                camera_external_id="cam-non-trans",
                source_url="browser://cam-non-trans",
                is_live=True,
                max_queue_size=1,
                max_consecutive_failures=2,
            ),
            source=HybridBrowserFrameSource(
                push_source=push_2,
                fallback_source=BrowserUplinkFrameSource.from_frame_reader(
                    lambda after: _read_browser_frame_packet(client, assignment, after),
                    stream_id="s-non-trans-2",
                    camera_external_id="cam-non-trans",
                    session_id=lease_id,
                ),
            ),
            sleeper=record_sleep,
            browser_uplink_session_id=lease_id,
        )
        await stream.start()
        try:
            await _wait_for(lambda: stream.state == StreamState.ERROR)
            assert calls == 2 and stream.read_errors == 2
            assert push_connected_at_backoff == [False]
            assert push_2.is_connected is False
        finally:
            await stream.stop()


class _FastTimeoutBrowserUplinkSource(BrowserUplinkFrameSource):
    """Mirror production's 2.0s _next_frame timeout at fast deterministic test scale."""

    _fast_timeout_seconds: float = 0.05

    async def _next_frame(self, stream):
        try:
            async with asyncio.timeout(self._fast_timeout_seconds):
                return await super()._next_frame(stream)
        except TimeoutError:
            raise SourceTimeoutError("browser uplink did not supply a frame in time") from None


@pytest.mark.anyio
async def test_ws_disconnect_http_204_backoff_recovers_and_stays_bounded() -> None:
    site_id, camera_id = uuid4(), uuid4()
    generation_id = str(uuid4())
    secret = SecretStr("r" * 43)
    jpeg = _make_jpeg(32, 24)

    # 1. WS disconnects, HTTP fallback returns 204 and hits _next_frame SourceTimeoutError
    #    before Hybrid's outer deadline (the production 2.0s vs 2.0s race). Scaled 5s WS
    #    reconnect arrives during backoff #2 and must recover on the same active lease.
    lease_a = uuid4()
    external_a = "cam-http204-ws-return"
    assignment_a = BrowserReaderAssignment(
        siteId=site_id, cameraId=camera_id, leaseId=lease_a, readerSecret=secret
    )
    http_204_calls = 0

    def handle_always_204(request: httpx.Request) -> httpx.Response:
        nonlocal http_204_calls
        http_204_calls += 1
        return httpx.Response(204, request=request)

    push_a = BrowserPushFrameSource(
        stream_id="s-204-recover",
        camera_external_id=external_a,
        session_id=lease_a,
        read_timeout_seconds=0.15,
    )
    gen_a = _generation_credential(
        camera_id=str(camera_id), generation_id=generation_id, lease_id=lease_a
    )
    app_a = FastAPI()
    app_a.include_router(
        browser_push_ingest_router(
            {
                external_a: BrowserPushIngestBinding(
                    camera_id=str(camera_id),
                    camera_external_id=external_a,
                    generation_id=generation_id,
                    lease_id=str(lease_a),
                    source=push_a,
                )
            },
            SecretStr(PREVIEW_TOKEN),
            idle_timeout_seconds=5.0,
        )
    )
    async with BackendClient(
        "https://backend.test",
        "test-service-token",
        transport=httpx.MockTransport(handle_always_204),
    ) as client_a:
        fallback_a = _FastTimeoutBrowserUplinkSource.from_frame_reader(
            lambda after: _read_browser_frame_packet(client_a, assignment_a, after),
            stream_id="s-204-recover",
            camera_external_id=external_a,
            session_id=lease_a,
        )
        hybrid_a = HybridBrowserFrameSource(push_source=push_a, fallback_source=fallback_a)
        bound_a = GenerationBoundSource(hybrid_a, gen_a, browser_uplink_session_id=lease_a)
        stream_a = StreamWorker(
            StreamConfig(
                stream_id="s-204-recover",
                camera_external_id=external_a,
                source_url=f"browser://{external_a}",
                is_live=True,
                max_queue_size=4,
                max_consecutive_failures=3,
                reconnect_initial_delay=0.12,
                reconnect_backoff_factor=2.0,
                reconnect_jitter=0.0,
            ),
            source=bound_a,
            browser_uplink_session_id=lease_a,
        )
        async with _serve_asgi(app_a) as port:
            ws_url = f"ws://127.0.0.1:{port}/v1/realtime/browser-ingest"
            headers = _ingest_headers(
                camera_id=str(camera_id),
                generation_id=generation_id,
                lease_id=lease_a,
                camera_external_id=external_a,
            )
            await stream_a.start()
            try:
                await _wait_for(lambda: push_a.is_connected)
                async with websockets.connect(
                    ws_url, additional_headers=headers, proxy=None
                ) as ws1:
                    await _wait_for(lambda: push_a.has_active_ws_client)
                    await ws1.send(
                        encode_browser_push_binary_frame(
                            lease_id=lease_a,
                            sequence=1,
                            captured_at=_utc_iso(),
                            width=32,
                            height=24,
                            jpeg_bytes=jpeg,
                        )
                    )
                    ack1 = json.loads(await asyncio.wait_for(ws1.recv(), timeout=1.0))
                    assert ack1["type"] == "ack" and ack1["sequence"] == 1
                    assert (
                        await asyncio.wait_for(stream_a.get_frame(), timeout=1.0)
                    ).sequence_number == 1

                # Wait into backoff #2 (scaled 5s WS reconnect window after two HTTP-204 timeouts).
                await _wait_for(
                    lambda: (
                        (
                            stream_a.consecutive_failures == 2
                            and stream_a.state == StreamState.BACKOFF
                        )
                        or stream_a.state == StreamState.ERROR
                    )
                )
                assert stream_a.state == StreamState.BACKOFF
                assert push_a.is_connected is True
                assert http_204_calls >= 2

                # Reconnect on the same active authorized lease during backoff #2.
                async with websockets.connect(
                    ws_url, additional_headers=headers, proxy=None
                ) as ws2:
                    await _wait_for(lambda: push_a.has_active_ws_client)
                    await ws2.send(
                        encode_browser_push_binary_frame(
                            lease_id=lease_a,
                            sequence=2,
                            captured_at=_utc_iso(),
                            width=32,
                            height=24,
                            jpeg_bytes=jpeg,
                        )
                    )
                    ack2 = json.loads(await asyncio.wait_for(ws2.recv(), timeout=1.0))
                    assert ack2["type"] == "ack" and ack2["sequence"] == 2
                    assert (
                        await asyncio.wait_for(stream_a.get_frame(), timeout=1.0)
                    ).sequence_number == 2
                    assert stream_a.state == StreamState.STREAMING

                    # Monotonic sequence invariant remains enforced on the recovered lease.
                    await ws2.send(
                        encode_browser_push_binary_frame(
                            lease_id=lease_a,
                            sequence=2,
                            captured_at=_utc_iso(),
                            width=32,
                            height=24,
                            jpeg_bytes=jpeg,
                        )
                    )
                    err = json.loads(await asyncio.wait_for(ws2.recv(), timeout=1.0))
                    assert err == {"type": "error", "v": 1, "code": "NON_MONOTONIC_SEQUENCE"}
                    with pytest.raises(ConnectionClosed) as closed:
                        await asyncio.wait_for(ws2.recv(), timeout=1.0)
                    assert closed.value.rcvd is not None and closed.value.rcvd.code == 1008
            finally:
                await stream_a.stop()

    # 2. If WS never returns while HTTP stays 204, max_consecutive_failures=3 still terminates.
    lease_b = uuid4()
    external_b = "cam-http204-bounded-error"
    assignment_b = BrowserReaderAssignment(
        siteId=site_id, cameraId=camera_id, leaseId=lease_b, readerSecret=secret
    )
    push_b = BrowserPushFrameSource(
        stream_id="s-204-bound",
        camera_external_id=external_b,
        session_id=lease_b,
        read_timeout_seconds=0.15,
    )
    async with BackendClient(
        "https://backend.test",
        "test-service-token",
        transport=httpx.MockTransport(handle_always_204),
    ) as client_b:
        fallback_b = _FastTimeoutBrowserUplinkSource.from_frame_reader(
            lambda after: _read_browser_frame_packet(client_b, assignment_b, after),
            stream_id="s-204-bound",
            camera_external_id=external_b,
            session_id=lease_b,
        )
        hybrid_b = HybridBrowserFrameSource(push_source=push_b, fallback_source=fallback_b)
        stream_b = StreamWorker(
            StreamConfig(
                stream_id="s-204-bound",
                camera_external_id=external_b,
                source_url=f"browser://{external_b}",
                is_live=True,
                max_queue_size=1,
                max_consecutive_failures=3,
                reconnect_initial_delay=0.01,
                reconnect_jitter=0.0,
            ),
            source=hybrid_b,
            sleeper=FakeSleeper(),
            browser_uplink_session_id=lease_b,
        )
        await stream_b.start()
        try:
            await _wait_for(lambda: stream_b.state == StreamState.ERROR)
            assert stream_b.consecutive_failures == 3
            assert not hybrid_b.is_connected and not push_b.is_connected
        finally:
            await stream_b.stop()

    # 3. Generation expiry during HTTP-204 backoff still fails closed and rejects WS reconnect.
    clock_now = [datetime(2026, 12, 8, 6, 0, 0, tzinfo=UTC)]
    lease_c = uuid4()
    external_c = "cam-http204-expired-gen"
    assignment_c = BrowserReaderAssignment(
        siteId=site_id, cameraId=camera_id, leaseId=lease_c, readerSecret=secret
    )
    gen_c = _generation_credential(
        camera_id=str(camera_id), generation_id=generation_id, lease_id=lease_c
    ).model_copy(update={"expires_at": _utc_iso(clock_now[0] + timedelta(seconds=30))})
    push_c = BrowserPushFrameSource(
        stream_id="s-204-exp",
        camera_external_id=external_c,
        session_id=lease_c,
        clock=lambda: clock_now[0],
        read_timeout_seconds=0.15,
    )

    def gen_c_current() -> bool:
        try:
            gen_c.ensure_current(clock_now[0])
        except RuntimeError:
            return False
        return True

    app_c = FastAPI()
    app_c.include_router(
        browser_push_ingest_router(
            {
                external_c: BrowserPushIngestBinding(
                    camera_id=str(camera_id),
                    camera_external_id=external_c,
                    generation_id=generation_id,
                    lease_id=str(lease_c),
                    source=push_c,
                    is_current=gen_c_current,
                )
            },
            SecretStr(PREVIEW_TOKEN),
            idle_timeout_seconds=5.0,
        )
    )
    async with BackendClient(
        "https://backend.test",
        "test-service-token",
        transport=httpx.MockTransport(handle_always_204),
    ) as client_c:
        fallback_c = _FastTimeoutBrowserUplinkSource.from_frame_reader(
            lambda after: _read_browser_frame_packet(client_c, assignment_c, after),
            stream_id="s-204-exp",
            camera_external_id=external_c,
            session_id=lease_c,
        )
        hybrid_c = HybridBrowserFrameSource(push_source=push_c, fallback_source=fallback_c)
        bound_c = GenerationBoundSource(
            hybrid_c, gen_c, clock=lambda: clock_now[0], browser_uplink_session_id=lease_c
        )
        stream_c = StreamWorker(
            StreamConfig(
                stream_id="s-204-exp",
                camera_external_id=external_c,
                source_url=f"browser://{external_c}",
                is_live=True,
                max_queue_size=1,
                max_consecutive_failures=3,
                reconnect_initial_delay=0.05,
                reconnect_jitter=0.0,
            ),
            source=bound_c,
            browser_uplink_session_id=lease_c,
        )
        async with _serve_asgi(app_c) as port:
            ws_url = f"ws://127.0.0.1:{port}/v1/realtime/browser-ingest"
            headers = _ingest_headers(
                camera_id=str(camera_id),
                generation_id=generation_id,
                lease_id=lease_c,
                camera_external_id=external_c,
            )
            await stream_c.start()
            try:
                await _wait_for(lambda: stream_c.consecutive_failures >= 1)
                clock_now[0] += timedelta(seconds=31)
                with pytest.raises((ConnectionClosed, InvalidStatus)):
                    async with websockets.connect(
                        ws_url, additional_headers=headers, proxy=None
                    ) as ws_late:
                        await asyncio.wait_for(ws_late.recv(), timeout=1.0)
                await _wait_for(lambda: stream_c.state == StreamState.ERROR)
                assert push_c.is_connected is False
            finally:
                await stream_c.stop()

    # 4. Direct contract check: fallback HTTP-204 timeout preserves keep_connected + wait_ready.
    lease_d = uuid4()
    external_d = "cam-http204-timeout-attrs"
    assignment_d = BrowserReaderAssignment(
        siteId=site_id, cameraId=camera_id, leaseId=lease_d, readerSecret=secret
    )
    push_d = BrowserPushFrameSource(
        stream_id="s-204-attrs",
        camera_external_id=external_d,
        session_id=lease_d,
        read_timeout_seconds=0.15,
    )
    async with BackendClient(
        "https://backend.test",
        "test-service-token",
        transport=httpx.MockTransport(handle_always_204),
    ) as client_d:
        hybrid_d = HybridBrowserFrameSource(
            push_source=push_d,
            fallback_source=_FastTimeoutBrowserUplinkSource.from_frame_reader(
                lambda after: _read_browser_frame_packet(client_d, assignment_d, after),
                stream_id="s-204-attrs",
                camera_external_id=external_d,
                session_id=lease_d,
            ),
        )
        await hybrid_d.connect()
        try:
            with pytest.raises(SourceTimeoutError) as exc_info:
                await hybrid_d.read_frame()
            assert exc_info.value.keep_connected is True
            assert exc_info.value.wait_ready == push_d.wait_ws_streaming
            assert push_d.is_connected is True
        finally:
            await hybrid_d.close()
