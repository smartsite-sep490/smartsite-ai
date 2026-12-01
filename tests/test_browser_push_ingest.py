"""TDD tests for authenticated WSS browser push ingest (zero Postgres, zero timer cache)."""

from __future__ import annotations

import asyncio
import base64
import inspect
import io
import json
import socket
import struct
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
import uvicorn
import websockets
from fastapi import FastAPI
from PIL import Image
from pydantic import SecretStr
from test_browser_worker_control import (
    CONTROL_TOKEN,
    PREVIEW_TOKEN,
    _auth_headers,
    _configure,
    _free_ports,
    _payload,
    _StubProcess,
)
from test_source_operator import _op
from websockets.exceptions import ConnectionClosed, InvalidStatus

from smartsite_ai.browser_push_ingest_api import (
    BrowserPushIngestBinding,
    browser_push_ingest_router,
)
from smartsite_ai.browser_worker_control import (
    BrowserWorkerHostManager,
    HostManifest,
    browser_worker_router,
)
from smartsite_ai.ingestion.browser_uplink import (
    BROWSER_PUSH_MAX_ENVELOPE_BYTES,
    BROWSER_PUSH_MAX_JPEG_BYTES,
    BrowserPushFrameSource,
    encode_browser_push_binary_frame,
)
from smartsite_ai.ingestion.queue import PreviewFrameQueue
from smartsite_ai.ingestion.source import SourceReadError, SourceTimeoutError
from smartsite_ai.runtime.media_preview import CameraPreviewObserver


def _make_jpeg(
    width: int = 64, height: int = 48, color: tuple[int, int, int] = (20, 80, 140)
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="JPEG", quality=75)
    return buf.getvalue()


def _utc_iso(dt: datetime | None = None) -> str:
    value = dt or datetime.now(UTC)
    return value.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _json_media_frame_text(
    *,
    camera_external_id: str,
    lease_id: UUID,
    sequence: int,
    captured_at: datetime | None = None,
    width: int = 64,
    height: int = 48,
    jpeg: bytes | None = None,
) -> str:
    raw_jpeg = jpeg if jpeg is not None else _make_jpeg(width, height)
    return json.dumps(
        {
            "type": "media-frame",
            "mediaVersion": 1,
            "cameraExternalId": camera_external_id,
            "sessionId": str(lease_id),
            "sequenceNumber": str(sequence),
            "capturedAt": _utc_iso(captured_at),
            "width": width,
            "height": height,
            "imageDataUrl": "data:image/jpeg;base64," + base64.b64encode(raw_jpeg).decode("ascii"),
        },
        separators=(",", ":"),
    )


class _QuietServer(uvicorn.Server):
    def install_signal_handlers(self) -> None:
        return


@asynccontextmanager
async def _serve_asgi(app: FastAPI, port: int = 0) -> AsyncIterator[int]:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", port))
    listener.setblocking(False)
    bound_port = int(listener.getsockname()[1])
    server = _QuietServer(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=bound_port,
            log_level="error",
            access_log=False,
            lifespan="off",
            ws_max_size=262_144,
            timeout_graceful_shutdown=1,
        )
    )
    task = asyncio.create_task(server.serve(sockets=[listener]))
    try:
        async with asyncio.timeout(3):
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("ASGI test server exited early")
                await asyncio.sleep(0.01)
        yield bound_port
    finally:
        server.should_exit = True
        with suppress(Exception):
            await asyncio.wait_for(task, timeout=3)
        listener.close()


@pytest.mark.anyio
async def test_browser_push_frame_source_latest_only_backpressure_and_validation() -> None:
    now = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)
    lease = uuid4()
    other_lease = uuid4()
    source = BrowserPushFrameSource(
        stream_id="browser-push-1",
        camera_external_id="cam-push-1",
        session_id=lease,
        clock=lambda: now,
        read_timeout_seconds=0.1,
    )
    await source.connect()
    try:
        jpeg1 = _make_jpeg(64, 48, (10, 20, 30))
        jpeg2 = _make_jpeg(64, 48, (40, 50, 60))
        jpeg3 = _make_jpeg(64, 48, (70, 80, 90))

        # Push 3 frames before any consumer reads -> bounded 1-slot overwrite drops seq 1 and 2
        await source.push_payload(
            encode_browser_push_binary_frame(
                camera_external_id="cam-push-1",
                lease_id=lease,
                sequence=1,
                captured_at=_utc_iso(now),
                width=64,
                height=48,
                jpeg_bytes=jpeg1,
            )
        )
        await source.push_payload(
            _json_media_frame_text(
                camera_external_id="cam-push-1",
                lease_id=lease,
                sequence=2,
                captured_at=now + timedelta(milliseconds=50),
                width=64,
                height=48,
                jpeg=jpeg2,
            )
        )
        await source.push_payload(
            encode_browser_push_binary_frame(
                camera_external_id="cam-push-1",
                lease_id=lease,
                sequence=3,
                captured_at=_utc_iso(now + timedelta(milliseconds=100)),
                width=64,
                height=48,
                jpeg_bytes=jpeg3,
            )
        )
        assert source.accepted_count == 3
        assert source.dropped_count == 2

        latest = await source.read_frame()
        assert latest is not None
        assert latest.sequence_number == 3
        assert latest.camera_external_id == "cam-push-1"
        assert latest.session_id == lease
        assert latest.width == 64 and latest.height == 48
        assert len(latest.payload) == 64 * 48 * 3

        # Empty slot times out cleanly without returning stale frames
        with pytest.raises(SourceTimeoutError):
            await source.read_frame()

        # Fail-closed rejections: duplicate/reordered seq, wrong camera, wrong lease, stale, future,
        # bad JPEG, mismatched dims, oversize JPEG, oversize envelope, duplicate JSON keys, BOM
        bad_payloads: list[bytes | str] = [
            encode_browser_push_binary_frame(
                camera_external_id="cam-push-1",
                lease_id=lease,
                sequence=3,  # duplicate
                captured_at=_utc_iso(now),
                width=64,
                height=48,
                jpeg_bytes=jpeg1,
            ),
            encode_browser_push_binary_frame(
                camera_external_id="cam-push-1",
                lease_id=lease,
                sequence=2,  # reordered
                captured_at=_utc_iso(now),
                width=64,
                height=48,
                jpeg_bytes=jpeg1,
            ),
            encode_browser_push_binary_frame(
                camera_external_id="wrong-cam",
                lease_id=lease,
                sequence=4,
                captured_at=_utc_iso(now),
                width=64,
                height=48,
                jpeg_bytes=jpeg1,
            ),
            encode_browser_push_binary_frame(
                camera_external_id="cam-push-1",
                lease_id=other_lease,
                sequence=4,
                captured_at=_utc_iso(now),
                width=64,
                height=48,
                jpeg_bytes=jpeg1,
            ),
            encode_browser_push_binary_frame(
                camera_external_id="cam-push-1",
                lease_id=lease,
                sequence=4,
                captured_at=_utc_iso(now - timedelta(seconds=2.0)),  # stale >= 2s
                width=64,
                height=48,
                jpeg_bytes=jpeg1,
            ),
            encode_browser_push_binary_frame(
                camera_external_id="cam-push-1",
                lease_id=lease,
                sequence=4,
                captured_at=_utc_iso(now + timedelta(seconds=1.1)),  # future > 1s
                width=64,
                height=48,
                jpeg_bytes=jpeg1,
            ),
            encode_browser_push_binary_frame(
                camera_external_id="cam-push-1",
                lease_id=lease,
                sequence=4,
                captured_at=_utc_iso(now),
                width=64,
                height=48,
                jpeg_bytes=b"\xff\xd8\xffnot-a-valid-jpeg",
            ),
            encode_browser_push_binary_frame(
                camera_external_id="cam-push-1",
                lease_id=lease,
                sequence=4,
                captured_at=_utc_iso(now),
                width=80,  # declared mismatch vs 64x48
                height=48,
                jpeg_bytes=jpeg1,
            ),
            b"\x00\x00\x00\x02{}" + b"\xff" * (BROWSER_PUSH_MAX_ENVELOPE_BYTES + 1),
            encode_browser_push_binary_frame(
                camera_external_id="cam-push-1",
                lease_id=lease,
                sequence=4,
                captured_at=_utc_iso(now),
                width=64,
                height=48,
                jpeg_bytes=b"\xff\xd8\xff" + b"\x00" * BROWSER_PUSH_MAX_JPEG_BYTES,
            ),
            "\ufeff"
            + _json_media_frame_text(
                camera_external_id="cam-push-1",
                lease_id=lease,
                sequence=4,
                captured_at=now,
                jpeg=jpeg1,
            ),
            '{"type":"media-frame","type":"media-frame"}',
        ]
        for bad in bad_payloads:
            with pytest.raises(SourceReadError):
                await source.push_payload(bad)

        # Push seq 4, then immediately clear/revoke -> buffered pixels wiped, further push rejected
        await source.push_payload(
            encode_browser_push_binary_frame(
                camera_external_id="cam-push-1",
                lease_id=lease,
                sequence=4,
                captured_at=_utc_iso(now),
                width=64,
                height=48,
                jpeg_bytes=jpeg1,
            )
        )
        source.revoke()
        assert await source.read_frame() is None
        with pytest.raises(SourceReadError):
            await source.push_payload(
                encode_browser_push_binary_frame(
                    camera_external_id="cam-push-1",
                    lease_id=lease,
                    sequence=5,
                    captured_at=_utc_iso(now),
                    width=64,
                    height=48,
                    jpeg_bytes=jpeg1,
                )
            )
    finally:
        await source.close()


@pytest.mark.anyio
async def test_browser_push_ingest_router_auth_scope_isolation_and_midstream_revocation() -> None:
    token = PREVIEW_TOKEN
    cam_a, cam_b = str(uuid4()), str(uuid4())
    gen_a, gen_b = str(uuid4()), str(uuid4())
    lease_a, lease_b = uuid4(), uuid4()
    active_flag = {"a": True, "b": True}

    src_a = BrowserPushFrameSource(
        stream_id="s-a", camera_external_id="cam-a", session_id=lease_a, read_timeout_seconds=0.2
    )
    src_b = BrowserPushFrameSource(
        stream_id="s-b", camera_external_id="cam-b", session_id=lease_b, read_timeout_seconds=0.2
    )
    await src_a.connect()
    await src_b.connect()

    bindings = {
        "cam-a": BrowserPushIngestBinding(
            camera_id=cam_a,
            camera_external_id="cam-a",
            generation_id=gen_a,
            lease_id=str(lease_a),
            source=src_a,
            is_current=lambda: active_flag["a"],
        ),
        "cam-b": BrowserPushIngestBinding(
            camera_id=cam_b,
            camera_external_id="cam-b",
            generation_id=gen_b,
            lease_id=str(lease_b),
            source=src_b,
            is_current=lambda: active_flag["b"],
        ),
    }

    app = FastAPI()
    app.include_router(
        browser_push_ingest_router(bindings, SecretStr(token), idle_timeout_seconds=5.0)
    )
    jpeg = _make_jpeg(64, 48)

    try:
        async with _serve_asgi(app) as port:
            base = f"ws://127.0.0.1:{port}/v1/realtime/browser-ingest"
            good_headers_a = {
                "Authorization": f"Bearer {token}",
                "X-SmartSite-Camera-Id": cam_a,
                "X-SmartSite-Worker-Generation": gen_a,
            }

            # 1. Pre-accept rejections: missing auth, wrong auth, wrong camera, wrong generation,
            # wrong lease, unknown camera, extra query param
            rejected_cases = [
                (f"{base}?cameraExternalId=cam-a&leaseId={lease_a}", {}),
                (
                    f"{base}?cameraExternalId=cam-a&leaseId={lease_a}",
                    {**good_headers_a, "Authorization": "Bearer wrong-" + "x" * 32},
                ),
                (
                    f"{base}?cameraExternalId=cam-a&leaseId={lease_a}",
                    {**good_headers_a, "X-SmartSite-Camera-Id": cam_b},
                ),
                (
                    f"{base}?cameraExternalId=cam-a&leaseId={lease_a}",
                    {**good_headers_a, "X-SmartSite-Worker-Generation": gen_b},
                ),
                (f"{base}?cameraExternalId=cam-a&leaseId={lease_b}", good_headers_a),
                (f"{base}?cameraExternalId=unknown-cam&leaseId={lease_a}", good_headers_a),
                (f"{base}?cameraExternalId=cam-a&leaseId={lease_a}&extra=1", good_headers_a),
            ]
            for uri, headers in rejected_cases:
                with pytest.raises((InvalidStatus, ConnectionClosed)):
                    async with websockets.connect(
                        uri, additional_headers=headers, proxy=None, compression=None
                    ):
                        pass

            # 2. Single active ingest slot + cross-camera isolation + invalid mid-stream closes WS
            uri_a = f"{base}?cameraExternalId=cam-a&leaseId={lease_a}"
            uri_b = f"{base}?cameraExternalId=cam-b&leaseId={lease_b}"
            good_headers_b = {
                "Authorization": f"Bearer {token}",
                "X-SmartSite-Camera-Id": cam_b,
                "X-SmartSite-Worker-Generation": gen_b,
            }
            async with (
                websockets.connect(
                    uri_a, additional_headers=good_headers_a, proxy=None, compression=None
                ) as ws_a,
                websockets.connect(
                    uri_b, additional_headers=good_headers_b, proxy=None, compression=None
                ) as ws_b,
            ):
                assert ws_a.response.headers.get("x-smartsite-worker-generation") == gen_a
                assert ws_b.response.headers.get("x-smartsite-worker-generation") == gen_b

                # Concurrent second publisher on same camera/generation rejected fail-closed
                with pytest.raises((InvalidStatus, ConnectionClosed)):
                    async with websockets.connect(
                        uri_a, additional_headers=good_headers_a, proxy=None, compression=None
                    ):
                        pass

                # Valid frame on A goes only to src_a; valid frame on B goes only to src_b
                await ws_a.send(
                    encode_browser_push_binary_frame(
                        camera_external_id="cam-a",
                        lease_id=lease_a,
                        sequence=1,
                        captured_at=_utc_iso(),
                        width=64,
                        height=48,
                        jpeg_bytes=jpeg,
                    )
                )
                await ws_b.send(
                    encode_browser_push_binary_frame(
                        camera_external_id="cam-b",
                        lease_id=lease_b,
                        sequence=10,
                        captured_at=_utc_iso(),
                        width=64,
                        height=48,
                        jpeg_bytes=jpeg,
                    )
                )
                fa = await src_a.read_frame()
                fb = await src_b.read_frame()
                assert (
                    fa is not None and fa.camera_external_id == "cam-a" and fa.sequence_number == 1
                )
                assert (
                    fb is not None and fb.camera_external_id == "cam-b" and fb.sequence_number == 10
                )

                # Cross-lease frame sent over ws_a fails closed immediately and closes ws_a
                await ws_a.send(
                    encode_browser_push_binary_frame(
                        camera_external_id="cam-a",
                        lease_id=lease_b,
                        sequence=2,
                        captured_at=_utc_iso(),
                        width=64,
                        height=48,
                        jpeg_bytes=jpeg,
                    )
                )
                await asyncio.wait_for(ws_a.wait_closed(), timeout=2)
                assert ws_a.close_code == 1008

                # Cam B remains isolated & unaffected; mid-stream revocation closes ws_b immediately
                active_flag["b"] = False
                await ws_b.send(
                    encode_browser_push_binary_frame(
                        camera_external_id="cam-b",
                        lease_id=lease_b,
                        sequence=11,
                        captured_at=_utc_iso(),
                        width=64,
                        height=48,
                        jpeg_bytes=jpeg,
                    )
                )
                await asyncio.wait_for(ws_b.wait_closed(), timeout=2)
                assert ws_b.close_code == 1008
                with pytest.raises(SourceTimeoutError):
                    await src_b.read_frame()

            # 3. Oversize binary payload > 160_000 bytes fails closed immediately
            async with websockets.connect(
                uri_a, additional_headers=good_headers_a, proxy=None, compression=None
            ) as ws_over:
                hdr = json.dumps({"type": "browser-push-frame"}).encode("utf-8")
                await ws_over.send(
                    struct.pack(">I", len(hdr))
                    + hdr
                    + b"\xff" * (BROWSER_PUSH_MAX_ENVELOPE_BYTES + 10)
                )
                await asyncio.wait_for(ws_over.wait_closed(), timeout=2)
                assert ws_over.close_code in {1008, 1009}
    finally:
        await src_a.close()
        await src_b.close()


@pytest.mark.anyio
async def test_host_ws_relay_revocation_on_stop_and_15fps_loopback_to_observer(
    tmp_path: Path,
) -> None:
    op = _op()
    ports = _free_ports(2)
    profile_path, doc, env = _configure(
        tmp_path / "ws-relay-loopback", scopes=[["*", "*"]], browser_ports=ports
    )
    site_id = doc["siteId"]
    profile = op.load_operator_profile(profile_path)
    host_manifest = HostManifest.model_validate_json(
        profile.host_manifest.read_text(encoding="utf-8")
    )
    cam_id = str(uuid4())
    gen_id = str(uuid4())
    lease_uuid = uuid4()
    lease_id = str(lease_uuid)
    external = "browser-wss-15fps"

    clock_now = [datetime.now(UTC)]

    async def launcher(*_args: object, **_kwargs: object) -> _StubProcess:
        return _StubProcess()

    manager = BrowserWorkerHostManager(
        profile=profile,
        host=host_manifest,
        environ=env,
        launcher=launcher,
        clock=lambda: clock_now[0],
        stop_timeout_seconds=0.1,
        kill_timeout_seconds=0.1,
    )
    host_app = FastAPI()
    host_app.include_router(
        browser_worker_router(
            manager,
            SecretStr(CONTROL_TOKEN),
            preview_token=SecretStr(PREVIEW_TOKEN),
            include_media_route=True,
        )
    )

    push_source = BrowserPushFrameSource(
        stream_id=f"browser-{cam_id}",
        camera_external_id=external,
        session_id=lease_uuid,
        read_timeout_seconds=2.0,
    )
    await push_source.connect()

    child_bindings = {
        external: BrowserPushIngestBinding(
            camera_id=cam_id,
            camera_external_id=external,
            generation_id=gen_id,
            lease_id=lease_id,
            source=push_source,
        )
    }
    child_app = FastAPI()
    child_app.include_router(browser_push_ingest_router(child_bindings, SecretStr(PREVIEW_TOKEN)))

    preview_queue = PreviewFrameQueue()
    streaming = [True]
    observer_kwargs: dict[str, Any] = {
        "source_kind": "LIVE",
        "is_streaming": lambda: streaming[0],
    }
    supports_fast_interval = (
        "min_encode_interval_seconds"
        in inspect.signature(CameraPreviewObserver.__init__).parameters
    )
    if supports_fast_interval:
        observer_kwargs["min_encode_interval_seconds"] = 0.05
    observer = CameraPreviewObserver(external, preview_queue, **observer_kwargs)
    await observer.start()

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=host_app), base_url="http://host"
        ) as ctrl:
            started = await ctrl.post(
                f"/v1/browser-workers/{site_id}/{cam_id}/{gen_id}/start",
                headers=_auth_headers(cam_id),
                json=_payload(
                    site_id=site_id,
                    camera_id=cam_id,
                    generation_id=gen_id,
                    lease_id=lease_id,
                    camera_external_id=external,
                    expires_at=clock_now[0] + timedelta(seconds=120),
                ),
            )
            assert started.status_code == 200

            active = manager.active_preview_slot(external)
            assert active is not None
            _, _, child_port = active

            async with _serve_asgi(child_app, port=child_port), _serve_asgi(host_app) as host_port:
                host_ws_uri = (
                    f"ws://127.0.0.1:{host_port}/v1/realtime/browser-ingest"
                    f"?cameraExternalId={external}&leaseId={lease_id}"
                )
                ws_headers = {
                    "Authorization": f"Bearer {PREVIEW_TOKEN}",
                    "X-SmartSite-Camera-Id": cam_id,
                    "X-SmartSite-Worker-Generation": gen_id,
                }

                # Reject wrong generation on host relay before touching child
                with pytest.raises((InvalidStatus, ConnectionClosed)):
                    async with websockets.connect(
                        host_ws_uri,
                        additional_headers={
                            **ws_headers,
                            "X-SmartSite-Worker-Generation": str(uuid4()),
                        },
                        proxy=None,
                        compression=None,
                    ):
                        pass

                # Feed 20 synthetic 320x240 JPEG frames at 15 FPS through Host WS Relay -> Child ->
                # BrowserPushFrameSource -> PreviewFrameQueue -> CameraPreviewObserver (0 DB calls)
                total_frames = 20
                jpegs = [
                    _make_jpeg(320, 240, ((i * 17) % 255, (i * 31) % 255, (i * 47) % 255))
                    for i in range(total_frames)
                ]
                ingested_sequences: list[int] = []
                observed_sequences: set[str] = set()

                async def pump_source_to_observer() -> None:
                    while len(ingested_sequences) < total_frames:
                        frame = await push_source.read_frame()
                        if frame is None:
                            return
                        assert frame.camera_external_id == external
                        assert frame.session_id == lease_uuid
                        ingested_sequences.append(frame.sequence_number)
                        preview_queue.put(frame)

                async def sample_observer() -> None:
                    while len(ingested_sequences) < total_frames:
                        latest = observer.latest()
                        if latest is not None:
                            assert latest["cameraExternalId"] == external
                            assert latest["sessionId"] == lease_id
                            observed_sequences.add(latest["sequenceNumber"])
                        await asyncio.sleep(0.015)
                    latest = observer.latest()
                    if latest is not None:
                        observed_sequences.add(latest["sequenceNumber"])

                pump_task = asyncio.create_task(pump_source_to_observer())
                sample_task = asyncio.create_task(sample_observer())
                try:
                    async with websockets.connect(
                        host_ws_uri, additional_headers=ws_headers, proxy=None, compression=None
                    ) as ws:
                        assert ws.response.headers.get("x-smartsite-worker-generation") == gen_id
                        t0 = time.perf_counter()
                        for idx, raw_jpeg in enumerate(jpegs, start=1):
                            target = t0 + (idx - 1) / 15.0
                            delay = target - time.perf_counter()
                            if delay > 0:
                                await asyncio.sleep(delay)
                            await ws.send(
                                encode_browser_push_binary_frame(
                                    camera_external_id=external,
                                    lease_id=lease_uuid,
                                    sequence=idx,
                                    captured_at=_utc_iso(),
                                    width=320,
                                    height=240,
                                    jpeg_bytes=raw_jpeg,
                                )
                            )
                        await asyncio.wait_for(pump_task, timeout=3.0)
                        elapsed = time.perf_counter() - t0
                        await asyncio.wait_for(sample_task, timeout=1.0)

                        unique_ingest_fps = len(set(ingested_sequences)) / elapsed
                        assert len(set(ingested_sequences)) == total_frames
                        assert ingested_sequences == list(range(1, total_frames + 1))
                        assert unique_ingest_fps >= 12.0, (
                            f"Expected >=12 unique ingest FPS, got {unique_ingest_fps:.2f}"
                        )
                        if supports_fast_interval:
                            assert len(observed_sequences) / elapsed >= 12.0
                        else:
                            assert len(observed_sequences) >= 5
                            assert observer.encodes_completed >= 5

                        # Immediate stop revokes & closes active WS relay with zero timer cache
                        stop_t0 = time.perf_counter()
                        stop_resp = await ctrl.post(
                            f"/v1/browser-workers/{site_id}/{cam_id}/{gen_id}/stop",
                            headers=_auth_headers(cam_id),
                            json={},
                        )
                        assert stop_resp.status_code == 200
                        await asyncio.wait_for(ws.wait_closed(), timeout=1.0)
                        assert time.perf_counter() - stop_t0 < 0.5
                finally:
                    for task in (pump_task, sample_task):
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(pump_task, sample_task, return_exceptions=True)
    finally:
        streaming[0] = False
        await observer.stop()
        await observer.wait_for_release()
        await push_source.close()
        await manager.close()


@pytest.mark.anyio
async def test_host_ws_relay_fails_closed_on_expiry_and_wrong_child_generation(
    tmp_path: Path,
) -> None:
    op = _op()
    ports = _free_ports(2)
    profile_path, doc, env = _configure(
        tmp_path / "ws-relay-expiry", scopes=[["*", "*"]], browser_ports=ports
    )
    site_id = doc["siteId"]
    profile = op.load_operator_profile(profile_path)
    host_manifest = HostManifest.model_validate_json(
        profile.host_manifest.read_text(encoding="utf-8")
    )
    cam_id = str(uuid4())
    gen_id = str(uuid4())
    wrong_child_gen = str(uuid4())
    lease_uuid = uuid4()
    lease_id = str(lease_uuid)
    external = "browser-wss-expiry"
    clock_now = [datetime.now(UTC)]

    async def launcher(*_args: object, **_kwargs: object) -> _StubProcess:
        return _StubProcess()

    manager = BrowserWorkerHostManager(
        profile=profile,
        host=host_manifest,
        environ=env,
        launcher=launcher,
        clock=lambda: clock_now[0],
        stop_timeout_seconds=0.1,
        kill_timeout_seconds=0.1,
    )
    host_app = FastAPI()
    host_app.include_router(
        browser_worker_router(
            manager,
            SecretStr(CONTROL_TOKEN),
            preview_token=SecretStr(PREVIEW_TOKEN),
            include_media_route=True,
        )
    )

    push_source = BrowserPushFrameSource(
        stream_id=f"browser-{cam_id}",
        camera_external_id=external,
        session_id=lease_uuid,
        read_timeout_seconds=0.2,
    )
    await push_source.connect()

    # Case 1: Child serves mismatched worker generation -> host relay rejects before accept
    spoof_child_app = FastAPI()

    @spoof_child_app.websocket("/v1/realtime/browser-ingest")
    async def _spoof_child(ws: Any) -> None:
        await ws.accept(
            headers=[(b"x-smartsite-worker-generation", wrong_child_gen.encode("ascii"))]
        )
        with suppress(Exception):
            await ws.receive()

    good_child_app = FastAPI()
    good_child_app.include_router(
        browser_push_ingest_router(
            {
                external: BrowserPushIngestBinding(
                    camera_id=cam_id,
                    camera_external_id=external,
                    generation_id=gen_id,
                    lease_id=lease_id,
                    source=push_source,
                )
            },
            SecretStr(PREVIEW_TOKEN),
        )
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=host_app), base_url="http://host"
        ) as ctrl:
            started = await ctrl.post(
                f"/v1/browser-workers/{site_id}/{cam_id}/{gen_id}/start",
                headers=_auth_headers(cam_id),
                json=_payload(
                    site_id=site_id,
                    camera_id=cam_id,
                    generation_id=gen_id,
                    lease_id=lease_id,
                    camera_external_id=external,
                    expires_at=clock_now[0] + timedelta(seconds=60),
                ),
            )
            assert started.status_code == 200
            active = manager.active_preview_slot(external)
            assert active is not None
            _, _, child_port = active

            ws_headers = {
                "Authorization": f"Bearer {PREVIEW_TOKEN}",
                "X-SmartSite-Camera-Id": cam_id,
                "X-SmartSite-Worker-Generation": gen_id,
            }

            async with (
                _serve_asgi(spoof_child_app, port=child_port),
                _serve_asgi(host_app) as host_port,
            ):
                uri = (
                    f"ws://127.0.0.1:{host_port}/v1/realtime/browser-ingest"
                    f"?cameraExternalId={external}&leaseId={lease_id}"
                )
                with pytest.raises((InvalidStatus, ConnectionClosed)):
                    async with websockets.connect(
                        uri, additional_headers=ws_headers, proxy=None, compression=None
                    ):
                        pass

            # Case 2: Mid-stream expiry closes immediately on next frame (zero timer cache)
            jpeg = _make_jpeg(64, 48)
            async with (
                _serve_asgi(good_child_app, port=child_port),
                _serve_asgi(host_app) as host_port,
            ):
                uri = (
                    f"ws://127.0.0.1:{host_port}/v1/realtime/browser-ingest"
                    f"?cameraExternalId={external}&leaseId={lease_id}"
                )
                async with websockets.connect(
                    uri, additional_headers=ws_headers, proxy=None, compression=None
                ) as ws:
                    await ws.send(
                        encode_browser_push_binary_frame(
                            camera_external_id=external,
                            lease_id=lease_uuid,
                            sequence=1,
                            captured_at=_utc_iso(),
                            width=64,
                            height=48,
                            jpeg_bytes=jpeg,
                        )
                    )
                    first = await push_source.read_frame()
                    assert first is not None and first.sequence_number == 1

                    # Expire generation via clock jump -> immediate rejection on next frame
                    clock_now[0] = clock_now[0] + timedelta(seconds=61)
                    await ws.send(
                        encode_browser_push_binary_frame(
                            camera_external_id=external,
                            lease_id=lease_uuid,
                            sequence=2,
                            captured_at=_utc_iso(),
                            width=64,
                            height=48,
                            jpeg_bytes=jpeg,
                        )
                    )
                    await asyncio.wait_for(ws.wait_closed(), timeout=1.0)
                    assert ws.close_code == 1008
                    with pytest.raises(SourceTimeoutError):
                        await push_source.read_frame()
    finally:
        await push_source.close()
        await manager.close()
