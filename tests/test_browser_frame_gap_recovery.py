"""Lean deterministic regression tests for Finding 1 browser frame-gap & HTTP 503 recovery."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
import websockets
from fastapi import FastAPI
from pydantic import SecretStr
from test_browser_push_ingest import _ingest_headers, _make_jpeg, _serve_asgi, _utc_iso
from test_browser_worker_control import PREVIEW_TOKEN
from test_hybrid_heartbeat_multiviewer import _generation_credential, _http_packet
from websockets.exceptions import ConnectionClosed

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
from smartsite_ai.ingestion.source import SourceConnectionError
from smartsite_ai.ingestion.status import StreamState
from smartsite_ai.ingestion.testing import FakeSleeper
from smartsite_ai.ingestion.worker import StreamWorker
from smartsite_ai.integrations.worker_generation import GenerationBoundSource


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
async def test_live_ws_short_gap_avoids_reconnect_and_http_fallback_until_recovery() -> None:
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
        raise ValueError("Browser frame transport failed")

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
                calls_at_ws_open = http_calls
                reconnects_at_ws_open = stream.reconnect_attempts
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

                # Pause past max_consecutive_failures=3 while WS remains open below idle_timeout.
                await _wait_for(
                    lambda: (
                        getattr(stream, "_idle_timeouts", 0) >= 4
                        or stream.state == StreamState.ERROR
                    )
                )
                assert push.has_active_ws_client is True
                assert stream.state == StreamState.STREAMING
                assert stream.reconnect_attempts == reconnects_at_ws_open
                assert http_calls == calls_at_ws_open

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
                assert http_calls == calls_at_ws_open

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
    # 1. Counter-driven transient 503 outage (>3 HTTP errors) recovers without failing StreamWorker.
    lease_a, external_a = uuid4(), "cam-503-recover"
    attempts_a = 0

    async def transient_503(after_sequence: int) -> dict[str, object] | None:
        nonlocal attempts_a
        attempts_a += 1
        if attempts_a <= 4:
            raise ValueError("Browser frame transport failed")
        if after_sequence < 2:
            return _http_packet(
                camera_external_id=external_a, lease_id=lease_a, sequence=after_sequence + 1
            )
        return None

    push_a = BrowserPushFrameSource(
        stream_id="s-503-a",
        camera_external_id=external_a,
        session_id=lease_a,
        read_timeout_seconds=0.08,
    )
    fallback_a = BrowserUplinkFrameSource.from_frame_reader(
        transient_503, stream_id="s-503-a", camera_external_id=external_a, session_id=lease_a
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
    camera_id, generation_id, lease_b = str(uuid4()), str(uuid4()), uuid4()
    external_b = "cam-503-ws-attach"
    http_calls_b = 0

    async def always_503(_after_sequence: int) -> dict[str, object] | None:
        nonlocal http_calls_b
        http_calls_b += 1
        raise ValueError("Browser frame transport failed")

    push_b = BrowserPushFrameSource(
        stream_id="s-503-b",
        camera_external_id=external_b,
        session_id=lease_b,
        read_timeout_seconds=0.05,
    )
    fallback_b = BrowserUplinkFrameSource.from_frame_reader(
        always_503, stream_id="s-503-b", camera_external_id=external_b, session_id=lease_b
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
    app_b = FastAPI()
    app_b.include_router(
        browser_push_ingest_router(
            {
                external_b: BrowserPushIngestBinding(
                    camera_id=camera_id,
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
    async with _serve_asgi(app_b) as port:
        await stream_b.start()
        try:
            await _wait_for(lambda: stream_b.read_errors >= 1)
            ws_url = f"ws://127.0.0.1:{port}/v1/realtime/browser-ingest"
            headers = _ingest_headers(
                camera_id=camera_id,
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
    push_c = BrowserPushFrameSource(
        stream_id="s-503-c",
        camera_external_id=external_c,
        session_id=lease_c,
        read_timeout_seconds=0.05,
    )
    fallback_c = BrowserUplinkFrameSource.from_frame_reader(
        always_503, stream_id="s-503-c", camera_external_id=external_c, session_id=lease_c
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
        assert not hybrid_c.is_connected and not push_c.is_connected and not fallback_c.is_connected
    finally:
        await stream_c.stop()
