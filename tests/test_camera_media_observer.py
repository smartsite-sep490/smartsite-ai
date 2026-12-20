import asyncio
import base64
import hashlib
import json
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from pydantic import SecretStr

from smartsite_ai.camera_media_api import camera_media_router
from smartsite_ai.configuration_image import (
    ConfigurationJpeg,
    configuration_payload,
    encode_configuration_image,
)
from smartsite_ai.domain.regions import CameraRegionConfiguration
from smartsite_ai.ingestion.config import StreamConfig
from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.ingestion.queue import PreviewFrameQueue
from smartsite_ai.ingestion.status import StreamState
from smartsite_ai.ingestion.testing import make_test_frame
from smartsite_ai.ingestion.worker import StreamWorker
from smartsite_ai.pipelines.analysis_frame import AnalysisFrame
from smartsite_ai.runtime import media_preview
from smartsite_ai.runtime.analysis_preview import AnalysisPreviewObserver
from smartsite_ai.runtime.media_preview import (
    CameraMediaFrame,
    CameraPreviewObserver,
    encode_media_frame,
)


async def until(predicate: Callable[[], bool]) -> None:
    for _ in range(200):
        if predicate():
            return
        await asyncio.sleep(0.001)
    raise AssertionError("Preview did not reach expected state")


def encoded(frame: FrameEnvelope) -> CameraMediaFrame:
    return {
        "type": "media-frame",
        "mediaVersion": 1,
        "cameraExternalId": frame.camera_external_id,
        "sessionId": str(frame.session_id),
        "sequenceNumber": str(frame.sequence_number),
        "capturedAt": frame.captured_at_iso,
        "width": 2,
        "height": 2,
        "imageDataUrl": "data:image/jpeg;base64,/9j/2Q==",
    }


@pytest.mark.anyio
async def test_default_preview_pacing_does_not_throttle_30fps_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = PreviewFrameQueue()
    waits: list[float] = []
    done = asyncio.Event()
    frame = make_test_frame("media", 0)
    observer = CameraPreviewObserver(
        "ext-media", queue, source_kind="LIVE", is_streaming=lambda: True, encoder=encoded
    )

    run_in_executor = asyncio.get_running_loop().run_in_executor

    async def record_pacing(awaitable, *, timeout):
        # Observe the real encoder loop's requested cadence without a wall-clock
        # throughput assertion or depending on a GPU, camera or scheduler load.
        awaitable.close()
        waits.append(timeout)
        if len(waits) < 3:
            queue.put(frame.model_copy(update={"sequence_number": len(waits)}))
        else:
            done.set()
        raise TimeoutError

    with monkeypatch.context() as patch:
        patch.setattr(
            media_preview,
            "asyncio",
            SimpleNamespace(
                **{
                    **vars(asyncio),
                    "wait_for": record_pacing,
                    "get_running_loop": lambda: SimpleNamespace(
                        time=lambda: 0.0, run_in_executor=run_in_executor
                    ),
                }
            ),
        )
        await observer.start()
        queue.put(frame)
        await done.wait()
    try:
        assert observer.encodes_completed == 3
        assert len(waits) == 3
        assert all(0 < delay <= 1 / 30 for delay in waits)
        assert observer.latest()["sequenceNumber"] == "2"
    finally:
        assert await observer.stop()


@pytest.mark.anyio
@pytest.mark.parametrize("block_configuration", [False, True])
async def test_session_switch_fences_encoding_and_refreshes_configuration(
    monkeypatch: pytest.MonkeyPatch, block_configuration: bool
) -> None:
    queue = PreviewFrameQueue()
    now = datetime.now(UTC)
    first = make_test_frame("media", 1, captured_at=now).model_copy(
        update={"width": 64, "height": 64, "payload": bytes(64 * 64 * 3)}
    )
    second = first.model_copy(update={"session_id": make_test_frame("next", 1).session_id})
    entered, release = threading.Event(), threading.Event()

    def pause(frame: FrameEnvelope) -> None:
        if frame.session_id == first.session_id and frame.sequence_number == 2:
            entered.set()
            assert release.wait(3)

    def encode(frame: FrameEnvelope) -> CameraMediaFrame:
        if not block_configuration:
            pause(frame)
        return encoded(frame)

    def config(frame: FrameEnvelope) -> ConfigurationJpeg:
        if block_configuration:
            pause(frame)
        return encode_configuration_image(frame)

    monkeypatch.setattr(media_preview, "encode_configuration_image", config)
    observer = CameraPreviewObserver(
        "ext-media",
        queue,
        source_kind="LIVE",
        is_streaming=lambda: True,
        encoder=encode,
        clock=lambda: now,
    )
    await observer.start()
    try:
        # Exercise both a recent snapshot and a pending native encoder.
        queue.put(make_test_frame("media", 1, captured_at=now) if block_configuration else first)
        await until(lambda: observer.latest() is not None)
        queue.put(first.model_copy(update={"sequence_number": 2}))
        await until(entered.is_set)
        queue.put(second)
        assert observer.latest() is None
        release.set()
        await until(lambda: (observer.latest() or {}).get("sessionId") == str(second.session_id))
        snapshot = observer.configuration_image()
        assert snapshot is not None
        assert snapshot["frame"]["sessionId"] == str(second.session_id)
    finally:
        release.set()
        assert await observer.stop()


@pytest.mark.anyio
async def test_bad_jpegs_drop_single_frames_but_stop_after_persistent_failure() -> None:
    queue = PreviewFrameQueue()
    now = datetime.now(UTC)
    attempts: list[int] = []

    def encode(frame: FrameEnvelope) -> CameraMediaFrame:
        attempts.append(frame.sequence_number)
        if frame.sequence_number != 2:
            raise ValueError("invalid JPEG")
        return encoded(frame)

    observer = CameraPreviewObserver(
        "ext-media",
        queue,
        source_kind="LIVE",
        is_streaming=lambda: True,
        clock=lambda: now,
        encoder=encode,
    )
    await observer.start()
    try:
        for seq in range(6):
            queue.put(make_test_frame("media", seq, captured_at=now))
            await until(
                lambda expected=seq + 1: len(attempts) == expected or observer.state == "FAILED"
            )
            assert attempts[-1] == seq
            if seq == 2:
                await until(lambda: observer.latest() is not None)
                assert observer.latest()["sequenceNumber"] == "2"
        await until(lambda: observer.state == "FAILED")
        assert observer.reason == "preview_encoding_failed"
        assert observer.latest() is None
        assert observer.encodes_completed == 1
    finally:
        assert await observer.stop()


@pytest.mark.anyio
async def test_transient_encoder_memory_failure_recovers_without_interrupting_second_camera():
    now = datetime.now(UTC)
    left, right = PreviewFrameQueue(), PreviewFrameQueue()
    attempted = asyncio.Event()
    loop = asyncio.get_running_loop()

    def encode_left(frame: FrameEnvelope) -> CameraMediaFrame:
        if frame.sequence_number == 1:
            loop.call_soon_threadsafe(attempted.set)
            raise MemoryError("temporary allocation failure")
        return encoded(frame)

    a = CameraPreviewObserver(
        "ext-a",
        left,
        source_kind="LIVE",
        is_streaming=lambda: True,
        clock=lambda: now,
        encoder=encode_left,
    )
    b = CameraPreviewObserver(
        "ext-b",
        right,
        source_kind="LIVE",
        is_streaming=lambda: True,
        clock=lambda: now,
        encoder=encoded,
    )
    await a.start()
    await b.start()
    try:
        for seq in range(3):
            left.put(make_test_frame("a", seq, captured_at=now))
            right.put(make_test_frame("b", seq, captured_at=now))
            await until(lambda n=str(seq): (b.latest() or {}).get("sequenceNumber") == n)
            if seq == 1:
                await asyncio.wait_for(attempted.wait(), 1)
                assert (a.latest() or {}).get("sequenceNumber") != "1"
            else:
                await until(lambda n=str(seq): (a.latest() or {}).get("sequenceNumber") == n)
        assert a.encodes_completed == 2
        assert b.encodes_completed == 3
    finally:
        await asyncio.gather(a.stop(), b.stop())


@pytest.mark.anyio
async def test_observer_fences_encoding_from_old_source_and_hides_stale_pixels() -> None:
    queue = PreviewFrameQueue()
    now = datetime.now(UTC)
    entered, release = threading.Event(), threading.Event()

    def blocked(frame: FrameEnvelope) -> CameraMediaFrame:
        entered.set()
        assert release.wait(2)
        return encoded(frame)

    observer = CameraPreviewObserver(
        "ext-media",
        queue,
        source_kind="LIVE",
        is_streaming=lambda: True,
        clock=lambda: now,
        encoder=blocked,
    )
    await observer.start()
    queue.put(make_test_frame("media", 0, captured_at=now))
    try:
        await until(entered.is_set)
        queue.clear()
        release.set()
        await until(lambda: observer.encodes_completed == 1)
        assert observer.latest() is None
        queue.put(make_test_frame("media", 1, captured_at=now))
        await until(lambda: observer.latest() is not None)
        assert observer.latest()["sequenceNumber"] == "1"
        now += timedelta(seconds=2)
        assert observer.latest() is None
    finally:
        release.set()
        assert await observer.stop()


@pytest.mark.anyio
async def test_observer_stop_drains_native_encoder_without_publishing_or_cancelling_it() -> None:
    queue = PreviewFrameQueue()
    entered, release = threading.Event(), threading.Event()

    def blocked(frame: FrameEnvelope) -> CameraMediaFrame:
        entered.set()
        assert release.wait(2)
        return encoded(frame)

    observer = CameraPreviewObserver(
        "ext-media",
        queue,
        source_kind="LIVE",
        is_streaming=lambda: True,
        encoder=blocked,
        stop_timeout=0.01,
    )
    await observer.start()
    queue.put(make_test_frame("media", 0))
    try:
        await until(entered.is_set)
        assert await observer.stop() is False
        assert observer.latest() is None
    finally:
        release.set()
        await observer.wait_for_release()
    assert observer.state == "STOPPED"
    assert observer.latest() is None


@pytest.mark.anyio
async def test_media_route_auth_scope_and_original_frame_lineage() -> None:
    queue = PreviewFrameQueue()
    observer = CameraPreviewObserver(
        "ext-media", queue, source_kind="LIVE", is_streaming=lambda: True, encoder=encoded
    )
    app = FastAPI()
    app.include_router(
        camera_media_router({"ext-media": observer}, SecretStr("x" * 32), max_stream_seconds=0.02)
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        endpoint = "/v1/realtime/video-stream?cameraExternalId=ext-media"
        assert (await client.get(endpoint)).status_code == 401
        headers = {"Authorization": "Bearer " + "x" * 32}
        assert (await client.get(endpoint, headers=headers)).status_code == 503
        assert (
            await client.get(endpoint + "&cameraExternalId=ext-media", headers=headers)
        ).status_code == 400
        assert (
            await client.get(endpoint.replace("ext-media", "another"), headers=headers)
        ).status_code == 404
        assert observer.state == "IDLE"
        await observer.start()
        frame = make_test_frame("media", 7)
        queue.put(frame)
        try:
            await until(lambda: observer.latest() is not None)
            response = await client.get(endpoint, headers=headers)
            assert response.status_code == 200
            assert response.headers["cache-control"] == "no-store"
            assert response.headers["content-type"].startswith("application/x-ndjson")
            assert len(response.text.splitlines()) == 1
            assert response.json() == encoded(frame)
            payload = observer.latest()
            payload["sequenceNumber"] = "999"
            assert observer.latest()["sequenceNumber"] == "7"
            queue.clear()
            assert (await client.get(endpoint, headers=headers)).status_code == 503
        finally:
            await observer.stop()


@pytest.mark.anyio
async def test_configuration_image_uses_the_existing_capture_observer_without_another_reader() -> (
    None
):
    queue = PreviewFrameQueue()
    observer = CameraPreviewObserver(
        "ext-media", queue, source_kind="LIVE", is_streaming=lambda: True
    )
    app = FastAPI()
    app.include_router(camera_media_router({"ext-media": observer}, SecretStr("x" * 32)))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        path = "/v1/realtime/configuration-image?cameraExternalId=ext-media"
        headers = {"Authorization": "Bearer " + "x" * 32}
        assert (await client.get(path)).status_code == 401
        assert (await client.get(path, headers=headers)).status_code == 503
        assert observer.state == "IDLE"
        frame = make_test_frame("media", 0).model_copy(
            update={"width": 64, "height": 64, "payload": bytes(64 * 64 * 3)}
        )
        await observer.start()
        queue.put(frame)
        try:
            await until(lambda: observer.latest() is not None)
            response = await client.get(path, headers=headers)
            assert response.status_code == 200
            payload = response.json()
            assert payload["schemaVersion"] == 1
            assert payload["purpose"] == "REGION_CONFIGURATION"
            assert payload["sourceKind"] == "LIVE"
            image = payload["frame"]
            assert image["sessionId"] == str(frame.session_id)
            assert image["capturedAt"] == frame.captured_at_iso
            jpeg = base64.b64decode(image["imageDataUrl"].split(",")[1], validate=True)
            assert image["imageSha256"] == hashlib.sha256(jpeg).hexdigest()
            assert "detections" not in image
            queue.clear()
            assert (await client.get(path, headers=headers)).status_code == 503
        finally:
            await observer.stop()


@pytest.mark.anyio
async def test_authoring_image_matches_capture_native_geometry_without_changing_640_video() -> None:
    queue = PreviewFrameQueue()
    now = datetime.now(UTC)
    frame = make_test_frame("media", 0, captured_at=now).model_copy(
        update={"width": 1920, "height": 1080, "payload": bytes(1920 * 1080 * 3)}
    )
    expected = configuration_payload(frame, "LIVE", encode_configuration_image(frame))
    observer = CameraPreviewObserver(
        "ext-media", queue, source_kind="LIVE", is_streaming=lambda: True, clock=lambda: now
    )
    await observer.start()
    queue.put(frame)
    try:
        await until(lambda: observer.latest() is not None)
        assert (observer.latest()["width"], observer.latest()["height"]) == (640, 360)
        assert observer.configuration_image() == expected
        now += timedelta(seconds=2)
        assert observer.configuration_image() is None
    finally:
        assert await observer.stop()
    assert observer.configuration_image() is None


@pytest.mark.anyio
async def test_authoring_encoder_is_paced_and_cannot_publish_after_queue_invalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = PreviewFrameQueue()
    now = datetime.now(UTC)
    ticks = [0.0]
    calls = []

    def encode_configuration(frame):
        calls.append(frame.sequence_number)
        return encode_configuration_image(frame)

    patch_asyncio = SimpleNamespace(
        **{
            **vars(asyncio),
            "get_running_loop": lambda: SimpleNamespace(
                time=lambda: ticks[0], run_in_executor=asyncio.get_running_loop().run_in_executor
            ),
        }
    )
    monkeypatch.setattr(media_preview, "asyncio", patch_asyncio)
    monkeypatch.setattr(media_preview, "encode_configuration_image", encode_configuration)
    observer = CameraPreviewObserver(
        "ext-media", queue, source_kind="LIVE", is_streaming=lambda: True, clock=lambda: now
    )
    await observer.start()
    frame = make_test_frame("media", 0, captured_at=now).model_copy(
        update={"width": 64, "height": 64, "payload": bytes(64 * 64 * 3)}
    )
    try:
        for sequence, tick in enumerate([0.0, 0.1, 0.5]):
            ticks[0] = tick
            queue.put(frame.model_copy(update={"sequence_number": sequence}))
            await until(
                lambda sequence=sequence: (
                    observer.latest()["sequenceNumber"] == str(sequence)
                    if observer.latest() is not None
                    else False
                )
            )
        assert calls == [0, 2]
        image = observer.configuration_image()
        image["frame"]["sequenceNumber"] = "999"
        assert observer.configuration_image()["frame"]["sequenceNumber"] == "2"
        queue.clear()
        assert observer.configuration_image() is None
        ticks[0] = 0.6
        queue.put(frame.model_copy(update={"sequence_number": 3}))
        await until(
            lambda: (
                observer.latest()["sequenceNumber"] == "3"
                if observer.latest() is not None
                else False
            )
        )
        assert observer.configuration_image() is None
        assert calls == [0, 2]
    finally:
        assert await observer.stop()


@pytest.mark.anyio
async def test_stalled_media_send_cannot_hold_the_viewer_slot_past_deadline() -> None:
    queue = PreviewFrameQueue()
    observer = CameraPreviewObserver(
        "ext-media", queue, source_kind="LIVE", is_streaming=lambda: True, encoder=encoded
    )
    app = FastAPI()
    app.include_router(
        camera_media_router({"ext-media": observer}, SecretStr("x" * 32), max_stream_seconds=0.02)
    )
    await observer.start()
    queue.put(make_test_frame("media", 0))
    blocked = asyncio.Event()

    async def receive():
        await blocked.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body":
            await blocked.wait()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/v1/realtime/video-stream",
        "query_string": b"cameraExternalId=ext-media",
        "headers": [(b"authorization", b"Bearer " + b"x" * 32)],
        "server": ("test", 80),
        "client": ("client", 123),
    }
    try:
        await until(lambda: observer.latest() is not None)
        await asyncio.wait_for(
            asyncio.gather(app(scope.copy(), receive, send), app(scope.copy(), receive, send)), 0.3
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            responses = await asyncio.gather(
                *[
                    client.get(
                        "/v1/realtime/video-stream?cameraExternalId=ext-media",
                        headers={"Authorization": "Bearer " + "x" * 32},
                    )
                    for _ in range(2)
                ]
            )
            assert [response.status_code for response in responses] == [200, 200]
    finally:
        blocked.set()
        await observer.stop()


@pytest.mark.anyio
async def test_media_viewer_limits_release_after_streams_finish() -> None:
    queue = PreviewFrameQueue()
    observer = CameraPreviewObserver(
        "ext-media", queue, source_kind="LIVE", is_streaming=lambda: True, encoder=encoded
    )
    app = FastAPI()
    app.include_router(
        camera_media_router({"ext-media": observer}, SecretStr("x" * 32), max_stream_seconds=0.03)
    )
    await observer.start()
    queue.put(make_test_frame("media", 0))
    try:
        await until(lambda: observer.latest() is not None)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:

            async def read() -> httpx.Response:
                return await client.get(
                    "/v1/realtime/video-stream?cameraExternalId=ext-media",
                    headers={"Authorization": "Bearer " + "x" * 32},
                )

            responses = await asyncio.gather(read(), read(), read())
            assert sorted(response.status_code for response in responses) == [200, 200, 429]
            assert (await read()).status_code == 200
            assert observer.state == "RUNNING"
    finally:
        await observer.stop()


def test_media_encoder_bounds_dimensions_and_keeps_exact_capture_metadata() -> None:
    pytest.importorskip("PIL")
    frame = make_test_frame("media", 9223372036854775807).model_copy(
        update={"width": 1280, "height": 720, "payload": bytes(1280 * 720 * 3)},
    )
    result = encode_media_frame(frame)
    assert (result["width"], result["height"]) == (640, 360)
    assert result["sequenceNumber"] == "9223372036854775807"
    assert result["capturedAt"] == frame.captured_at_iso
    assert len(result["imageDataUrl"]) <= 180000
    assert set(result) == set(encoded(frame))


@pytest.mark.anyio
async def test_raw_survives_blocked_inference() -> None:
    pytest.importorskip("PIL")
    base_time = datetime(2026, 12, 15, 12, 0, 0, tzinfo=UTC)
    now = [base_time]

    def clock() -> datetime:
        return now[0]

    class _SyntheticTenFpsSource:
        source_id = "media"

        def __init__(self) -> None:
            self.is_connected = False
            self.is_closed = False
            self.session_id = make_test_frame("media", 0).session_id
            self.first_frame: FrameEnvelope | None = None
            self.start_window = asyncio.Event()
            self.window_complete = asyncio.Event()
            self._closed = asyncio.Event()
            self._seq = 0

        async def connect(self) -> None:
            self.is_connected = True
            self.is_closed = False

        async def read_frame(self) -> FrameEnvelope | None:
            if self._closed.is_set():
                return None
            if self._seq > 50:
                self.window_complete.set()
                await self._closed.wait()
                return None
            if self._seq == 1:
                await self.start_window.wait()
            if self._seq >= 1:
                await asyncio.sleep(0.1)
                if self._closed.is_set():
                    return None
            captured = base_time + timedelta(milliseconds=100 * self._seq)
            now[0] = captured
            frame = make_test_frame(
                "media",
                self._seq,
                session_id=self.session_id,
                camera_external_id="ext-media",
                captured_at=captured,
            ).model_copy(
                update={
                    "width": 64,
                    "height": 64,
                    "payload": bytes([self._seq % 256]) * (64 * 64 * 3),
                }
            )
            if self.first_frame is None:
                self.first_frame = frame
            self._seq += 1
            return frame

        async def close(self) -> None:
            self.is_connected = False
            self.is_closed = True
            self.start_window.set()
            self._closed.set()

    source = _SyntheticTenFpsSource()
    preview_queue = PreviewFrameQueue()
    stream = StreamWorker(
        StreamConfig(
            stream_id="media",
            camera_external_id="ext-media",
            source_url="rtsp://synthetic/media",
            is_live=True,
            target_fps=10.0,
            max_queue_size=2,
        ),
        source=source,
        clock=clock,
        preview_frames=preview_queue,
    )
    inference_entered = asyncio.Event()
    release_inference = asyncio.Event()

    async def blocked_inference() -> None:
        first = await stream.get_frame()
        assert first.sequence_number == 0
        inference_entered.set()
        await release_inference.wait()

    async def blocked_overlay_current(_item: AnalysisFrame) -> bool:
        await release_inference.wait()
        return False

    analysis = AnalysisPreviewObserver(
        "ext-media",
        current=blocked_overlay_current,
        owns_frame=stream.owns_current_frame,
        clock=clock,
    )
    observer = CameraPreviewObserver(
        "ext-media",
        preview_queue,
        source_kind="LIVE",
        is_streaming=lambda: stream.state == StreamState.STREAMING,
        clock=clock,
        analysis=analysis,
    )
    app = FastAPI()
    app.include_router(
        camera_media_router(
            {"ext-media": observer},
            SecretStr("x" * 32),
            max_stream_seconds=10.0,
            allow_overlay_v2=True,
        )
    )
    headers = {"Authorization": "Bearer " + "x" * 32}

    await stream.start()
    await observer.start()
    inference_task = asyncio.create_task(blocked_inference())
    try:
        await until(lambda: observer.latest() is not None and inference_entered.is_set())
        assert source.first_frame is not None
        analysis.offer(
            AnalysisFrame(
                source.first_frame,
                None,
                CameraRegionConfiguration(
                    schemaVersion="1.0.0",
                    configurationVersion=1,
                    cameraExternalId="ext-media",
                    regions=(),
                ),
                "11111111-1111-4111-8111-111111111111",
                frozenset(),
            )
        )

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test", timeout=15.0
        ) as client:

            async def read_viewer() -> httpx.Response:
                return await client.get(
                    "/v1/realtime/video-stream?cameraExternalId=ext-media&metadataVersion=2",
                    headers=headers,
                )

            viewer_1 = asyncio.create_task(read_viewer())
            viewer_2 = asyncio.create_task(read_viewer())
            await until(lambda: len(observer._subscribers) == 2)

            source.start_window.set()
            await asyncio.wait_for(source.window_complete.wait(), timeout=15.0)
            await until(lambda: (observer.latest() or {}).get("sequenceNumber") == "50")
            await asyncio.sleep(0.06)

            assert not release_inference.is_set()
            snapshot_response = await client.get(
                "/v1/realtime/configuration-image?cameraExternalId=ext-media",
                headers=headers,
            )
            assert snapshot_response.status_code == 200
            snapshot_payload = snapshot_response.json()
            assert snapshot_payload["purpose"] == "REGION_CONFIGURATION"
            assert snapshot_payload["frame"]["sessionId"] == str(source.session_id)
            assert "detections" not in snapshot_payload["frame"]
            snapshot_seq = int(snapshot_payload["frame"]["sequenceNumber"])
            assert snapshot_seq >= 30
            assert stream.queue.dropped_count >= 40

            await stream.stop()
            viewer_responses = await asyncio.wait_for(
                asyncio.gather(viewer_1, viewer_2), timeout=5.0
            )
            assert [response.status_code for response in viewer_responses] == [200, 200]

        raw_sequences: list[int] = []
        stale_overlay_sequences: list[int] = []
        for response in viewer_responses:
            packets = [json.loads(line) for line in response.text.splitlines()]
            viewer_raw_seqs = [
                int(packet["sequenceNumber"])
                for packet in packets
                if packet["type"] == "media-frame"
            ]
            assert len(set(viewer_raw_seqs)) >= 3
            assert viewer_raw_seqs[-1] >= 45
            assert snapshot_seq in viewer_raw_seqs
            assert viewer_raw_seqs == sorted(viewer_raw_seqs)
            raw_sequences.extend(viewer_raw_seqs)
            stale_overlay_sequences.extend(
                int(packet["sequenceNumber"])
                for packet in packets
                if packet["type"] != "media-frame"
            )

        assert len(set(raw_sequences)) >= 3 and snapshot_seq in raw_sequences
        assert not stale_overlay_sequences
    finally:
        release_inference.set()
        inference_task.cancel()
        await asyncio.gather(inference_task, return_exceptions=True)
        await observer.stop()
        await stream.stop()


@pytest.mark.anyio
async def test_raw_and_snapshot_progress_with_no_free_default_executor_threads() -> None:
    loop = asyncio.get_running_loop()
    # This test runs on its own AnyIO loop. Simulate stalled analysis encoders.
    pool = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(pool)
    release = threading.Event()
    entered = asyncio.Event()

    def stall() -> None:
        loop.call_soon_threadsafe(entered.set)
        release.wait(10)

    busy = loop.run_in_executor(None, stall)
    queue = PreviewFrameQueue()
    observer = CameraPreviewObserver(
        "ext-media", queue, source_kind="LIVE", is_streaming=lambda: True
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        await observer.start()
        frame = make_test_frame("media", 1).model_copy(
            update={"width": 64, "height": 64, "payload": bytes(64 * 64 * 3)}
        )
        queue.put(frame)
        await until(lambda: observer.configuration_image() is not None)
        assert observer.latest()["sequenceNumber"] == "1"
        queue.put(frame.model_copy(update={"sequence_number": 2}))
        await until(lambda: (observer.latest() or {}).get("sequenceNumber") == "2")
        assert not busy.done()
    finally:
        release.set()
        await busy
        assert await observer.stop()
