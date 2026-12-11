"""Integrated Task 4 tests: >2s hybrid WS<->HTTP heartbeat transitions & multi-viewer streaming."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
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
from test_optin_overlay_metadata_stream import (
    _FORBIDDEN_IMAGE_KEYS,
    _sample_event,
    _sample_raw_batch,
)
from test_processing_worker import _configuration
from test_source_operator import _op, _operator_bundle
from websockets.exceptions import ConnectionClosed, InvalidStatus

from smartsite_ai.browser_push_ingest_api import (
    BROWSER_PUSH_RECOMMENDED_INTERVAL_MS,
    BrowserPushIngestBinding,
    browser_push_ingest_router,
)
from smartsite_ai.inference.protocol import DetectorProtocol
from smartsite_ai.ingestion.browser_uplink import (
    BrowserPushFrameError,
    BrowserPushFrameSource,
    BrowserUplinkFrameSource,
    HybridBrowserFrameSource,
    encode_browser_push_binary_frame,
)
from smartsite_ai.ingestion.config import StreamConfig
from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.ingestion.queue import PreviewFrameQueue
from smartsite_ai.ingestion.status import StreamState
from smartsite_ai.ingestion.worker import StreamWorker
from smartsite_ai.integrations.worker_generation import (
    GenerationBoundSource,
    WorkerGenerationCredential,
)
from smartsite_ai.pipelines.analysis_frame import AnalysisFrame
from smartsite_ai.runtime.analysis_preview import (
    MAX_OVERLAY_METADATA_BYTES,
    AnalysisPreviewObserver,
)
from smartsite_ai.runtime.media_host import run_with_camera_preview
from smartsite_ai.runtime.media_preview import CameraPreviewObserver, encode_media_frame
from smartsite_ai.runtime.supervisor import CameraSession, RuntimePlan


def _http_packet(
    *,
    camera_external_id: str,
    lease_id: UUID,
    sequence: int,
    width: int = 64,
    height: int = 48,
    color: tuple[int, int, int] = (20, 180, 40),
    captured_at: datetime | None = None,
) -> dict[str, object]:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="JPEG", quality=85)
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


def _generation_credential(
    *,
    camera_id: str,
    generation_id: str,
    lease_id: UUID,
    ttl_seconds: int = 300,
) -> WorkerGenerationCredential:
    return WorkerGenerationCredential.model_validate(
        {
            "schemaVersion": "1.0.0",
            "cameraId": camera_id,
            "workerGenerationId": generation_id,
            "streamSessionId": str(lease_id),
            "secret": "g" * 43,
            "expiresAt": _utc_iso(datetime.now(UTC) + timedelta(seconds=ttl_seconds)),
        }
    )


def _decode_rgb_center(data_url: str) -> tuple[int, int, int]:
    raw = base64.b64decode(data_url.split(",", 1)[1], validate=True)
    with Image.open(io.BytesIO(raw)) as img:
        rgb = img.convert("RGB")
        px = rgb.getpixel((rgb.width // 2, rgb.height // 2))
        assert isinstance(px, tuple) and len(px) == 3
        return int(px[0]), int(px[1]), int(px[2])


def _build_site_operator(
    tmp_path: Path,
    *,
    browser_ports: list[int],
) -> tuple[FastAPI, object, dict[str, object]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path, doc, env = _operator_bundle(tmp_path)
    host = Path(str(doc["hostManifest"]))
    host_doc = json.loads(host.read_text())
    host_doc["scopes"] = [[doc["siteId"], "*"]]
    host.write_text(json.dumps(host_doc))
    doc["enrollmentPreviewPorts"] = _free_ports(2)
    doc["browserWorkerPreviewPorts"] = browser_ports
    path.write_text(json.dumps(doc))
    env["SMARTSITE_AI_PREVIEW_SERVICE_TOKEN"] = PREVIEW_TOKEN
    app, owners = _op().build_operator_app(path, env)
    return app, owners, doc


@pytest.mark.anyio
async def test_hybrid_ws_http_fallback_across_gt_2s_heartbeat_windows_and_stale_rejection() -> None:
    """Verify >2.5s WSS (0 HTTP) -> >2s HTTP fallback -> WS reconnect -> stale fail-closed."""
    camera_id = str(uuid4())
    generation_id = str(uuid4())
    lease = uuid4()
    external = "cam-hybrid-heartbeat"
    generation = _generation_credential(
        camera_id=camera_id, generation_id=generation_id, lease_id=lease
    )

    http_cursors: list[int] = []
    http_queue: dict[int, dict[str, object]] = {}
    http_delivery_delays: dict[int, float] = {}

    async def read_packet(after_sequence: int) -> dict[str, object] | None:
        http_cursors.append(after_sequence)
        for seq in sorted(http_queue):
            if seq > after_sequence:
                packet = http_queue[seq]
                if delay := http_delivery_delays.get(seq, 0.0):
                    await asyncio.sleep(delay)
                # A cancelled transport read must not consume the fixture's queued response.
                http_queue.pop(seq)
                http_delivery_delays.pop(seq, None)
                return packet
        return None

    push = BrowserPushFrameSource(
        stream_id="stream-hb",
        camera_external_id=external,
        session_id=lease,
        read_timeout_seconds=1.8,
    )
    fallback = BrowserUplinkFrameSource.from_frame_reader(
        read_packet,
        stream_id="stream-hb",
        camera_external_id=external,
        session_id=lease,
    )
    hybrid = HybridBrowserFrameSource(push_source=push, fallback_source=fallback)
    bound_source = GenerationBoundSource(hybrid, generation, browser_uplink_session_id=lease)
    binding = BrowserPushIngestBinding(
        camera_id=camera_id,
        camera_external_id=external,
        generation_id=generation_id,
        lease_id=str(lease),
        source=push,
    )

    queue = PreviewFrameQueue()
    stream = StreamWorker(
        StreamConfig(
            stream_id="stream-hb",
            camera_external_id=external,
            source_url=f"browser://{external}",
            is_live=True,
        ),
        source=bound_source,
        preview_frames=queue,
        browser_uplink_session_id=lease,
    )
    encoded_sequences: list[int] = []

    def encode_preview(frame: FrameEnvelope):
        encoded_sequences.append(frame.sequence_number)
        return encode_media_frame(frame)

    observer = CameraPreviewObserver(
        external,
        queue,
        source_kind="LIVE",
        is_streaming=lambda: stream.state == StreamState.STREAMING,
        encoder=encode_preview,
        min_encode_interval_seconds=0.05,
    )
    observers: dict[str, CameraPreviewObserver] = {}
    stop, bound = asyncio.Event(), asyncio.Event()
    ports: list[int] = []
    seen_seqs: list[int] = []
    received: dict[int, asyncio.Event] = {}
    preview_changed = asyncio.Event()
    observer.subscribe(preview_changed)

    async def wait_received(sequence: int) -> None:
        await asyncio.wait_for(received.setdefault(sequence, asyncio.Event()).wait(), timeout=2.0)

    async def wait_preview(sequence: int) -> None:
        async with asyncio.timeout(2.0):
            while True:
                preview_changed.clear()
                latest = observer.latest()
                if latest is not None and int(latest["sequenceNumber"]) >= sequence:
                    return
                await preview_changed.wait()

    class Worker:
        async def run(self):
            await stream.start()
            pending_frame = asyncio.create_task(stream.get_frame())
            try:
                while not stop.is_set():
                    # Poll shutdown without cancelling a queue read at the delivery boundary.
                    done, _ = await asyncio.wait((pending_frame,), timeout=0.05)
                    if not done:
                        continue
                    frame = pending_frame.result()
                    seen_seqs.append(frame.sequence_number)
                    received.setdefault(frame.sequence_number, asyncio.Event()).set()
                    pending_frame = asyncio.create_task(stream.get_frame())
                return replace(_clean_result(), frames_processed=len(seen_seqs))
            finally:
                pending_frame.cancel()
                await asyncio.gather(pending_frame, return_exceptions=True)
                await stream.stop()

    async def preflight():
        return None

    async def open_model():
        return cast(DetectorProtocol, object())

    async def close_model():
        return None

    def sessions(_detector):
        observers[external] = observer
        return (CameraSession("stream-hb", external, Worker(), _StopPoller(), preview=observer),)

    def on_bound(port: int) -> None:
        ports.append(port)
        bound.set()

    # Pre-mark WS ready before stream start so Phase 1 proves strictly 0 HTTP polls from frame 1.
    host_task = asyncio.create_task(
        run_with_camera_preview(
            RuntimePlan(preflight, open_model, close_model, sessions),
            observers,
            SecretStr(PREVIEW_TOKEN),
            host="127.0.0.1",
            port=0,
            on_bound=on_bound,
            worker_generation_ids={external: generation_id},
            browser_push_bindings={external: binding},
        )
    )
    try:
        await asyncio.wait_for(bound.wait(), timeout=2.0)
        await until(lambda: push.is_connected)
        ws_url = f"ws://127.0.0.1:{ports[0]}/v1/realtime/browser-ingest"
        ws_headers = _ingest_headers(
            camera_id=camera_id,
            generation_id=generation_id,
            lease_id=lease,
            camera_external_id=external,
        )

        # Distinct colors prove zero stale WS pixel bleed during HTTP fallback and vice-versa.
        ws_red_jpeg = _make_jpeg(64, 48, (220, 20, 20))
        ws_blue_jpeg = _make_jpeg(64, 48, (20, 40, 220))

        # Phase 1: Active WSS past >2.5s (beyond 2s HTTP freshness window) with 0 HTTP calls.
        async with websockets.connect(ws_url, additional_headers=ws_headers, proxy=None) as ws:
            assert push.has_active_ws_client is True
            http_calls_at_ws_open = len(http_cursors)
            phase1_start = time.perf_counter()
            seq = 0
            while time.perf_counter() - phase1_start < 2.6 or seq < 32:
                seq += 1
                await ws.send(
                    encode_browser_push_binary_frame(
                        lease_id=lease,
                        sequence=seq,
                        captured_at=_utc_iso(),
                        width=64,
                        height=48,
                        jpeg_bytes=ws_red_jpeg,
                    )
                )
                ack = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.0))
                assert ack["type"] == "ack"
                assert ack["v"] == 1
                assert ack["sequence"] == seq
                assert ack["recommendedIntervalMs"] == BROWSER_PUSH_RECOMMENDED_INTERVAL_MS
                await asyncio.sleep(0.065)

            phase1_elapsed = time.perf_counter() - phase1_start
            assert phase1_elapsed >= 2.5
            # Zero HTTP read_packet calls throughout the entire >2.5s active WSS window.
            assert len(http_cursors) == http_calls_at_ws_open
            await until(lambda: seq in seen_seqs)
            latest_ws = observer.latest()
            assert latest_ws is not None
            r, g, b = _decode_rgb_center(latest_ws["imageDataUrl"])
            assert r > 150 and g < 80 and b < 80

        last_ws_phase1_seq = seq
        await until(lambda: not push.has_active_ws_client)

        # Phase 2: WS disconnect -> seamless HTTP pull fallback across >2s window,
        # strictly monotonic afterSequence, zero stale WS pixel bleed, stale HTTP frame dropped.
        phase2_start = time.perf_counter()
        fallback_start_seq = last_ws_phase1_seq + 1
        http_cursor_index_at_fallback = len(http_cursors)

        for step in range(5):
            http_seq = fallback_start_seq + step
            http_queue[http_seq] = _http_packet(
                camera_external_id=external,
                lease_id=lease,
                sequence=http_seq,
                width=64,
                height=48,
                color=(20, 210, 30),
            )
            await wait_received(http_seq)
            await wait_preview(http_seq)
            latest_http = observer.latest()
            assert latest_http is not None
            r, g, b = _decode_rgb_center(latest_http["imageDataUrl"])
            # Green HTTP pixels prove zero stale red WS pixel bleed.
            assert g > 140 and r < 80
            if step < 4:
                await asyncio.sleep(0.52)

        phase2_elapsed = time.perf_counter() - phase2_start
        assert phase2_elapsed >= 2.0
        fallback_cursors = http_cursors[http_cursor_index_at_fallback:]
        assert fallback_cursors
        # First HTTP poll cursor after WS disconnect must start at last_ws_phase1_seq (monotonic).
        assert fallback_cursors[0] == last_ws_phase1_seq
        assert fallback_cursors == sorted(fallback_cursors)

        # Stale (>=2s old) HTTP frame must be rejected fail-closed by observer freshness gate.
        stale_http_seq = fallback_start_seq + 5
        # This transport delay exceeds the old 200ms test poll, within the production 2s read.
        http_delivery_delays[stale_http_seq] = 0.25
        http_queue[stale_http_seq] = _http_packet(
            camera_external_id=external,
            lease_id=lease,
            sequence=stale_http_seq,
            width=64,
            height=48,
            color=(220, 220, 20),
            captured_at=datetime.now(UTC) - timedelta(seconds=2.5),
        )
        # Inference uses a latest-frame queue and may drop a frame; verify ingestion instead.
        async with asyncio.timeout(2.0):
            while (stream.latest_ingested_sequence(lease) or 0) < stale_http_seq:
                await asyncio.sleep(0.01)
        latest_after_stale_http = observer.latest()
        if latest_after_stale_http is not None:
            assert int(latest_after_stale_http["sequenceNumber"]) < stale_http_seq

        # Fresh HTTP frame after stale frame resumes normally.
        fresh_http_seq = stale_http_seq + 1
        http_queue[fresh_http_seq] = _http_packet(
            camera_external_id=external,
            lease_id=lease,
            sequence=fresh_http_seq,
            width=64,
            height=48,
            color=(20, 210, 30),
        )
        await wait_received(fresh_http_seq)
        await wait_preview(fresh_http_seq)
        assert stale_http_seq not in encoded_sequences

        # Phase 3: WS reconnect after >2s -> HTTP polling ceases immediately, monotonic sequence.
        async with websockets.connect(ws_url, additional_headers=ws_headers, proxy=None) as ws2:
            assert push.has_active_ws_client is True
            # Allow any single pre-existing in-flight fallback poll to cancel cleanly.
            await asyncio.sleep(0.04)
            http_calls_after_reconnect = len(http_cursors)

            # Reconnect for >0.5s (>3x the 150ms HTTP poll cadence): 0 additional HTTP polls.
            reconnect_seq = fresh_http_seq
            for _ in range(8):
                reconnect_seq += 1
                await ws2.send(
                    encode_browser_push_binary_frame(
                        lease_id=lease,
                        sequence=reconnect_seq,
                        captured_at=_utc_iso(),
                        width=64,
                        height=48,
                        jpeg_bytes=ws_blue_jpeg,
                    )
                )
                ack = json.loads(await asyncio.wait_for(ws2.recv(), timeout=1.0))
                assert ack["type"] == "ack" and ack["sequence"] == reconnect_seq
                await asyncio.sleep(0.065)

            assert len(http_cursors) == http_calls_after_reconnect
            await until(
                lambda: (
                    observer.latest() is not None
                    and int(observer.latest()["sequenceNumber"]) == reconnect_seq
                )
            )
            latest_ws2 = observer.latest()
            assert latest_ws2 is not None
            r, g, b = _decode_rgb_center(latest_ws2["imageDataUrl"])
            assert b > 150 and r < 80

            # Phase 4: Stale (>=2s old) WS push frame rejected fail-closed with FRAME_STALE + 1008.
            stale_ws_seq = reconnect_seq + 1
            await ws2.send(
                encode_browser_push_binary_frame(
                    lease_id=lease,
                    sequence=stale_ws_seq,
                    captured_at=_utc_iso(datetime.now(UTC) - timedelta(seconds=2.5)),
                    width=64,
                    height=48,
                    jpeg_bytes=ws_blue_jpeg,
                )
            )
            err = json.loads(await asyncio.wait_for(ws2.recv(), timeout=1.0))
            assert err == {"type": "error", "v": 1, "code": "FRAME_STALE"}
            with pytest.raises(ConnectionClosed) as closed_exc:
                await asyncio.wait_for(ws2.recv(), timeout=1.0)
            assert closed_exc.value.rcvd is not None and closed_exc.value.rcvd.code == 1008
            assert stale_ws_seq not in seen_seqs

        # Strictly monotonic sequence numbers across the entire WS -> HTTP -> WS lifecycle.
        assert seen_seqs == sorted(seen_seqs)
        assert len(seen_seqs) == len(set(seen_seqs))
        assert seen_seqs[0] == 1 and seen_seqs[-1] == reconnect_seq

        stop.set()
        report = await asyncio.wait_for(host_task, timeout=3.0)
        assert report.cameras[0].frames_processed == len(seen_seqs)
    finally:
        stop.set()
        if not host_task.done():
            host_task.cancel()
            await asyncio.gather(host_task, return_exceptions=True)


@pytest.mark.anyio
async def test_stale_frames_rejected_fail_closed_on_both_ws_and_http_paths_deterministic() -> None:
    """Deterministic virtual-clock check of >=2s stale & >1s future rejection on both paths."""
    clock_now = [datetime(2026, 12, 1, 12, 0, 10, tzinfo=UTC)]
    lease = uuid4()
    external = "cam-stale-both"
    camera_id = str(uuid4())
    generation_id = str(uuid4())

    http_packets: list[dict[str, object]] = [
        _http_packet(
            camera_external_id=external,
            lease_id=lease,
            sequence=1,
            captured_at=clock_now[0] - timedelta(seconds=2.0),
        ),
        _http_packet(
            camera_external_id=external,
            lease_id=lease,
            sequence=2,
            captured_at=clock_now[0],
        ),
    ]

    async def read_packet(_after_sequence: int) -> dict[str, object] | None:
        return http_packets.pop(0) if http_packets else None

    push = BrowserPushFrameSource(
        stream_id="stream-stale-both",
        camera_external_id=external,
        session_id=lease,
        clock=lambda: clock_now[0],
        read_timeout_seconds=0.5,
    )
    fallback = BrowserUplinkFrameSource.from_frame_reader(
        read_packet,
        stream_id="stream-stale-both",
        camera_external_id=external,
        session_id=lease,
    )
    hybrid = HybridBrowserFrameSource(push_source=push, fallback_source=fallback)

    queue = PreviewFrameQueue()

    async def always_current(_item: AnalysisFrame) -> bool:
        return True

    analysis = AnalysisPreviewObserver(external, current=always_current, clock=lambda: clock_now[0])
    observer = CameraPreviewObserver(
        external,
        queue,
        source_kind="LIVE",
        is_streaming=lambda: True,
        clock=lambda: clock_now[0],
        analysis=analysis,
        min_encode_interval_seconds=0.05,
    )
    await hybrid.connect()
    await observer.start()
    try:
        # 1. HTTP path: seq=1 is 2.0s stale -> rejected by observer & analysis freshness gates.
        stale_http = await hybrid.read_frame()
        assert stale_http is not None and stale_http.sequence_number == 1
        queue.put(stale_http)
        analysis.offer(
            AnalysisFrame(
                stale_http, _sample_event(stale_http), _configuration(), "ppe", frozenset()
            )
        )
        await asyncio.sleep(0.08)
        assert observer.latest() is None
        assert await analysis.latest_metadata() is None

        # Fresh HTTP frame seq=2 publishes cleanly.
        fresh_http = await hybrid.read_frame()
        assert fresh_http is not None and fresh_http.sequence_number == 2
        queue.put(fresh_http)
        analysis.offer(
            AnalysisFrame(
                fresh_http, _sample_event(fresh_http), _configuration(), "ppe", frozenset()
            )
        )
        await until(lambda: observer.latest() is not None)
        assert observer.latest()["sequenceNumber"] == "2"
        assert (await analysis.latest_metadata())["sequenceNumber"] == "2"

        # 2. WS path: >=2s old and >1s future frames fail closed at push_payload with FRAME_STALE.
        push.mark_ws_connected()
        jpeg = _make_jpeg(64, 48)
        for bad_ts in (
            clock_now[0] - timedelta(seconds=2.0),
            clock_now[0] + timedelta(seconds=1.05),
        ):
            with pytest.raises(BrowserPushFrameError) as exc_info:
                await push.push_payload(
                    encode_browser_push_binary_frame(
                        lease_id=lease,
                        sequence=3,
                        captured_at=_utc_iso(bad_ts),
                        width=64,
                        height=48,
                        jpeg_bytes=jpeg,
                    )
                )
            assert exc_info.value.code == "FRAME_STALE"

        # 3. Advancing clock >=2s immediately hides previously published pixels & overlay metadata.
        clock_now[0] += timedelta(seconds=2.0)
        assert observer.latest() is None
        assert await analysis.latest_metadata() is None

        # Router-level check confirms WS error FRAME_STALE + close 1008 on stale wire payload.
        push.mark_ws_disconnected()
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
                clock=lambda: clock_now[0],
            )
        )
        async with (
            _serve_asgi(app) as port,
            websockets.connect(
                f"ws://127.0.0.1:{port}/v1/realtime/browser-ingest",
                additional_headers=_ingest_headers(
                    camera_id=camera_id,
                    generation_id=generation_id,
                    lease_id=lease,
                    camera_external_id=external,
                ),
                proxy=None,
            ) as ws,
        ):
            await ws.send(
                encode_browser_push_binary_frame(
                    lease_id=lease,
                    sequence=3,
                    captured_at=_utc_iso(clock_now[0] - timedelta(seconds=2.0)),
                    width=64,
                    height=48,
                    jpeg_bytes=jpeg,
                )
            )
            err = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.0))
            assert err == {"type": "error", "v": 1, "code": "FRAME_STALE"}
            with pytest.raises(ConnectionClosed) as closed:
                await asyncio.wait_for(ws.recv(), timeout=1.0)
            assert closed.value.rcvd is not None and closed.value.rcvd.code == 1008
    finally:
        await observer.stop()
        await hybrid.close()


@pytest.mark.anyio
async def test_multiviewer_integrated_wss_overlay_headers_429_cap_and_fail_closed_revoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Integrated stack: WS -> site_source_operator -> Hybrid -> 2 viewers + 429 cap -> revoke."""
    child_ports = _free_ports(2)
    operator_app, owners, doc = _build_site_operator(tmp_path / "mv-op", browser_ports=child_ports)
    assert owners.browser_workers is not None

    async def spawn_stub(*args, **kwargs):
        return _StubProcess()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_stub)

    site_id = str(doc["siteId"])
    camera_id = str(uuid4())
    generation_id = str(uuid4())
    lease = uuid4()
    external = "cam-multiviewer-live"
    generation = _generation_credential(
        camera_id=camera_id, generation_id=generation_id, lease_id=lease
    )

    http_calls: list[int] = []

    async def forbidden_http(after_sequence: int) -> dict[str, object] | None:
        http_calls.append(after_sequence)
        return None

    push = BrowserPushFrameSource(
        stream_id="stream-mv",
        camera_external_id=external,
        session_id=lease,
        read_timeout_seconds=2.0,
    )
    fallback = BrowserUplinkFrameSource.from_frame_reader(
        forbidden_http,
        stream_id="stream-mv",
        camera_external_id=external,
        session_id=lease,
    )
    hybrid = HybridBrowserFrameSource(push_source=push, fallback_source=fallback)
    bound_source = GenerationBoundSource(hybrid, generation, browser_uplink_session_id=lease)
    binding = BrowserPushIngestBinding(
        camera_id=camera_id,
        camera_external_id=external,
        generation_id=generation_id,
        lease_id=str(lease),
        source=push,
    )

    queue = PreviewFrameQueue()
    stream = StreamWorker(
        StreamConfig(
            stream_id="stream-mv",
            camera_external_id=external,
            source_url=f"browser://{external}",
            is_live=True,
        ),
        source=bound_source,
        preview_frames=queue,
        browser_uplink_session_id=lease,
    )
    config = _configuration()

    async def analysis_current(item: AnalysisFrame) -> bool:
        return stream.owns_current_frame(item.frame)

    analysis = AnalysisPreviewObserver(external, current=analysis_current)
    observer = CameraPreviewObserver(
        external,
        queue,
        source_kind="LIVE",
        is_streaming=lambda: stream.state == StreamState.STREAMING,
        analysis=analysis,
        min_encode_interval_seconds=0.05,
    )
    observers: dict[str, CameraPreviewObserver] = {}
    stop_worker, child_bound = asyncio.Event(), asyncio.Event()
    processed_count = [0]

    class Worker:
        async def run(self):
            await stream.start()
            try:
                while not stop_worker.is_set():
                    try:
                        frame = await asyncio.wait_for(stream.get_frame(), timeout=0.05)
                    except TimeoutError:
                        continue
                    processed_count[0] += 1
                    # Offer aligned AI overlay metadata every 2nd frame (independent of raw FPS),
                    # including PRESENT_ONLY harness/hook objects and MASK to verify P1 fix live.
                    if frame.sequence_number == 1 or frame.sequence_number % 2 == 0:
                        event = _sample_event(
                            frame,
                            ppe_items=(
                                ("HARD_HAT", "PRESENT"),
                                ("SAFETY_VEST", "PRESENT"),
                            ),
                        )
                        raw = _sample_raw_batch(frame)
                        analysis.offer(
                            AnalysisFrame(
                                frame=frame,
                                observation=event,
                                configuration=config,
                                ppe_region_id="ppe",
                                confirmed_ppe_items=frozenset({(7, "MASK")}),
                                raw_detections=raw,
                                zone_anchor="BOX_CENTER",
                            )
                        )
                return replace(_clean_result(), frames_processed=processed_count[0])
            finally:
                await stream.stop()

    async def preflight():
        return None

    async def open_model():
        return cast(DetectorProtocol, object())

    async def close_model():
        return None

    def sessions(_detector):
        observers[external] = observer
        return (CameraSession("stream-mv", external, Worker(), _StopPoller(), preview=observer),)

    # 1. Start browser worker slot on site_source_operator to obtain allocated child port.
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=operator_app), base_url="http://operator"
    ) as ctrl:
        started = await ctrl.post(
            f"/v1/browser-workers/{site_id}/{camera_id}/{generation_id}/start",
            headers=_auth_headers(camera_id),
            json=_payload(
                site_id=site_id,
                camera_id=camera_id,
                generation_id=generation_id,
                lease_id=str(lease),
                camera_external_id=external,
                expires_at=datetime.now(UTC) + timedelta(seconds=120),
            ),
        )
        assert started.status_code == 200, started.text

    active_slot = owners.browser_workers.active_preview_slot(external)
    assert active_slot is not None
    _, _, allocated_child_port = active_slot

    # 2. Launch integrated child media_host (camera_media_router + browser_push_ingest_router).
    host_task = asyncio.create_task(
        run_with_camera_preview(
            RuntimePlan(preflight, open_model, close_model, sessions),
            observers,
            SecretStr(PREVIEW_TOKEN),
            host="127.0.0.1",
            port=allocated_child_port,
            on_bound=lambda _p: child_bound.set(),
            worker_generation_ids={external: generation_id},
            browser_push_bindings={external: binding},
        )
    )
    try:
        await asyncio.wait_for(child_bound.wait(), timeout=2.0)
        await until(lambda: push.is_connected)

        async with _serve_asgi(operator_app) as operator_port:
            ws_url = f"ws://127.0.0.1:{operator_port}/v1/realtime/browser-ingest"
            ws_headers = _ingest_headers(
                camera_id=camera_id,
                generation_id=generation_id,
                lease_id=lease,
                camera_external_id=external,
            )
            media_path = f"/v1/realtime/video-stream?cameraExternalId={external}&metadataVersion=1"
            viewer_headers = {
                "Authorization": f"Bearer {PREVIEW_TOKEN}",
                "X-SmartSite-Camera-Id": camera_id,
            }

            async with websockets.connect(ws_url, additional_headers=ws_headers, proxy=None) as ws:
                assert ws.response.headers.get("x-smartsite-worker-generation") == generation_id
                assert push.has_active_ws_client is True
                http_calls_at_ws_open = len(http_calls)

                # Prime frame 1 so CameraPreviewObserver.latest() is immediately ready.
                await ws.send(
                    encode_browser_push_binary_frame(
                        lease_id=lease,
                        sequence=1,
                        captured_at=_utc_iso(),
                        width=320,
                        height=240,
                        jpeg_bytes=_make_jpeg(320, 240, (30, 90, 150)),
                    )
                )
                ack1 = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.0))
                assert ack1["type"] == "ack" and ack1["sequence"] == 1
                await until(lambda: observer.latest() is not None)

                viewer_results: list[dict[str, object]] = [{}, {}]
                viewers_connected = [asyncio.Event(), asyncio.Event()]
                capture_active = asyncio.Event()
                capture_active.set()

                async def run_viewer(idx: int) -> None:
                    media_seqs: list[int] = []
                    overlay_seqs: list[int] = []
                    overlay_packets: list[dict[str, object]] = []
                    last_media_seq = -1
                    last_overlay_seq = -1
                    async with (
                        httpx.AsyncClient(
                            base_url=f"http://127.0.0.1:{operator_port}",
                            trust_env=False,
                            timeout=httpx.Timeout(10.0),
                        ) as client,
                        client.stream("GET", media_path, headers=viewer_headers) as resp,
                    ):
                        assert resp.status_code == 200
                        assert resp.headers.get("x-accel-buffering") == "no"
                        assert resp.headers.get("x-smartsite-worker-generation") == generation_id
                        assert resp.headers.get("content-type", "").startswith(
                            "application/x-ndjson"
                        )
                        viewers_connected[idx].set()
                        async for raw_line in resp.aiter_lines():
                            if not raw_line:
                                continue
                            pkt = json.loads(raw_line)
                            if pkt["type"] == "media-frame":
                                seq_num = int(pkt["sequenceNumber"])
                                assert pkt["sessionId"] == str(lease)
                                assert pkt["cameraExternalId"] == external
                                assert seq_num > last_media_seq
                                last_media_seq = seq_num
                                media_seqs.append(seq_num)
                            elif pkt["type"] == "overlay-metadata":
                                line_bytes = raw_line.encode("utf-8")
                                assert len(line_bytes) <= MAX_OVERLAY_METADATA_BYTES
                                assert _FORBIDDEN_IMAGE_KEYS.isdisjoint(pkt.keys())
                                assert pkt["overlayVersion"] == 1
                                assert pkt["sourceKind"] == "LIVE"
                                assert pkt["sessionId"] == str(lease)
                                assert pkt["cameraExternalId"] == external
                                meta_seq = int(pkt["sequenceNumber"])
                                assert last_overlay_seq < meta_seq <= last_media_seq
                                last_overlay_seq = meta_seq
                                overlay_seqs.append(meta_seq)
                                overlay_packets.append(pkt)
                            else:
                                pytest.fail(f"Unexpected packet type: {pkt['type']}")
                    viewer_results[idx] = {
                        "media_seqs": media_seqs,
                        "overlay_seqs": overlay_seqs,
                        "overlay_packets": overlay_packets,
                    }

                viewer_tasks = [
                    asyncio.create_task(run_viewer(0)),
                    asyncio.create_task(run_viewer(1)),
                ]
                await asyncio.wait_for(
                    asyncio.gather(viewers_connected[0].wait(), viewers_connected[1].wait()),
                    timeout=3.0,
                )

                # 3rd concurrent viewer must be rejected with HTTP 429 PREVIEW_VIEWER_LIMIT.
                async with httpx.AsyncClient(
                    base_url=f"http://127.0.0.1:{operator_port}", trust_env=False, timeout=3.0
                ) as third_client:
                    third_resp = await third_client.get(media_path, headers=viewer_headers)
                    assert third_resp.status_code == 429

                # Push 30 continuous frames at ~15.5 FPS (1-in-flight wait-for-ack per frame).
                stream_start = time.perf_counter()
                total_frames = 30
                for seq in range(2, 2 + total_frames):
                    frame_start = time.perf_counter()
                    jpeg = _make_jpeg(320, 240, ((seq * 17) % 255, (seq * 31) % 255, 120))
                    await ws.send(
                        encode_browser_push_binary_frame(
                            lease_id=lease,
                            sequence=seq,
                            captured_at=_utc_iso(),
                            width=320,
                            height=240,
                            jpeg_bytes=jpeg,
                        )
                    )
                    ack = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.0))
                    assert ack["type"] == "ack" and ack["sequence"] == seq
                    sleep_for = 0.064 - (time.perf_counter() - frame_start)
                    if sleep_for > 0:
                        await asyncio.sleep(sleep_for)
                stream_elapsed = time.perf_counter() - stream_start

                # Allow final frame/overlay to flush to both remote viewers.
                await asyncio.sleep(0.1)

                # Verify ZERO HTTP pull calls during the entire active WSS multi-viewer session.
                assert len(http_calls) == http_calls_at_ws_open

                # Immediate fail-closed cutoff across WS ingest AND both active remote viewers!
                cutoff_start = time.perf_counter()
                stop_worker.set()
                await owners.close()
                with pytest.raises(ConnectionClosed):
                    while True:
                        await asyncio.wait_for(ws.recv(), timeout=1.0)
                await asyncio.wait_for(asyncio.gather(*viewer_tasks), timeout=2.0)
                cutoff_ms = (time.perf_counter() - cutoff_start) * 1000.0
                assert cutoff_ms < 1000.0

            # Verify BOTH remote viewers achieved >=12 unique FPS + aligned pixel-free overlays.
            for idx, res in enumerate(viewer_results):
                media_seqs = cast(list[int], res["media_seqs"])
                overlay_seqs = cast(list[int], res["overlay_seqs"])
                overlay_packets = cast(list[dict[str, object]], res["overlay_packets"])
                # Exclude primed seq=1 when measuring the paced burst FPS.
                burst_media = [s for s in media_seqs if s >= 2]
                unique_fps = len(set(burst_media)) / stream_elapsed
                assert unique_fps >= 12.0, (
                    f"viewer {idx} unique_fps={unique_fps:.2f} "
                    f"(frames={len(set(burst_media))}, elapsed={stream_elapsed:.3f}s)"
                )
                assert len(overlay_seqs) >= 5, f"viewer {idx} received too few overlays"
                for pkt in overlay_packets:
                    dets = cast(list[dict[str, object]], pkt["detections"])
                    assert len(dets) == 1
                    person = dets[0]
                    ppe_status = cast(dict[str, str], person["ppeStatus"])
                    assert "HARD_HAT" in ppe_status and "SAFETY_VEST" in ppe_status
                    assert "MASK" not in ppe_status
                    assert person["confirmedMissingItems"] == []
                    # Confirms P1 fix from 060c6526 live through integrated stream!
                    assert person["active"] is False
                    assert "MASK" not in str(person["label"])
                    objects = cast(dict[str, object], pkt["modelObjects"])
                    assert objects["scope"] == "OBJECT_DETECTION_ONLY"
                    obj_pairs = {
                        (int(d["classId"]), str(d["className"]))
                        for d in cast(list[dict[str, object]], objects["detections"])
                    }
                    assert (13, "fullbody-Harness") in obj_pairs
                    assert (14, "Lanyard-Hook") in obj_pairs

            # Post-revoke: new viewer and new WS connect must fail closed immediately.
            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{operator_port}", trust_env=False, timeout=2.0
            ) as post_client:
                post_resp = await post_client.get(media_path, headers=viewer_headers)
                assert post_resp.status_code in {404, 503}
            with pytest.raises((InvalidStatus, ConnectionClosed)):
                async with websockets.connect(ws_url, additional_headers=ws_headers, proxy=None):
                    pass

        await asyncio.wait_for(host_task, timeout=3.0)
        assert len(observer._subscribers) == 0
        assert len(analysis._subscribers) == 0
        assert not push.is_connected
    finally:
        stop_worker.set()
        if not owners.closed:
            await owners.close()
        if not host_task.done():
            host_task.cancel()
            await asyncio.gather(host_task, return_exceptions=True)
