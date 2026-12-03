import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from test_mf05_mf06_bundle_policy import detection, scene_batch
from test_tracked_policy_pipeline import pipeline, policy_bundle
from test_tracked_transport import packet

from smartsite_ai.core.canonical_hash import compute_canonical_payload_hash
from smartsite_ai.core.region_configuration_store import RegionConfigurationStore
from smartsite_ai.evidence.local_publisher import LocalEvidencePublisher
from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.ingestion.queue import QueueClosedError
from smartsite_ai.ingestion.status import StreamState
from smartsite_ai.integrations.backend_client import BackendClient
from smartsite_ai.integrations.outbox import OutboxDispatcher, SqliteEventOutbox
from smartsite_ai.processing_worker import HeadlessCameraProcessingWorker, TrackedCapturePolicy

SITE = "00000000-0000-4000-8000-000000000077"


def _admitted_raw_response(request: httpx.Request, context) -> httpx.Response:
    event = json.loads(request.content)["event"]
    digest = compute_canonical_payload_hash(event)
    return httpx.Response(
        200,
        json={
            "kind": "RAW_STORED",
            "eventId": event["eventId"],
            "payloadHash": digest,
            "bindingHash": context.binding_hash(digest),
        },
    )


async def _live_worker_fixture(tmp_path: Path):
    bundle = policy_bundle(outside=True)
    store = RegionConfigurationStore(allow_policy_v2=True)
    await store.apply_bundle(bundle)
    template = scene_batch()
    _, old_context, old_credential, *_ = packet()
    context = old_context.model_copy(
        update={
            "camera_id": bundle.camera_id,
            "stream_session_id": str(template.session_id),
            "configuration_version": bundle.configuration_version,
            "view_revision": bundle.view_revision,
            "bundle_sha256": bundle.bundle_sha256,
            "source_kind": "LIVE",
        }
    )
    credential = old_credential.model_copy(
        update={
            "camera_id": bundle.camera_id,
            "stream_session_id": str(template.session_id),
        }
    )
    scope = compute_canonical_payload_hash(
        {
            **context.model_dump(by_alias=True, exclude={"schema_version", "receipt_command_id"}),
            "siteId": SITE,
            "profileSha256": "b" * 64,
        }
    )
    outbox = SqliteEventOutbox(
        tmp_path / "outbox.sqlite",
        tracked_initial_result_delay=timedelta(0),
    )
    publisher = LocalEvidencePublisher(root_dir=tmp_path, bind_content_hash=True)

    class Detector:
        async def detect(self, source: FrameEnvelope):
            return template.model_copy(
                update={
                    "camera_external_id": source.camera_external_id,
                    "sequence_number": source.sequence_number,
                    "captured_at": source.captured_at,
                    "detections": (
                        template.detections[0],
                        detection("no-hardhat", (0.40, 0.22, 0.48, 0.30)),
                    ),
                }
            )

    async def issue_context(_bundle, _frame, kind):
        assert kind == "LIVE"
        return context

    def make_frame(sequence: int, *, step_ms: int = 250) -> FrameEnvelope:
        return FrameEnvelope(
            stream_id=template.stream_id,
            session_id=template.session_id,
            camera_external_id=bundle.camera_external_id,
            captured_at=datetime(2026, 10, 27, 12, 0, 0, tzinfo=UTC)
            + timedelta(milliseconds=step_ms * sequence),
            sequence_number=sequence,
            width=template.frame_width,
            height=template.frame_height,
            payload=bytes(template.frame_width * template.frame_height * 3),
        )

    def record_seal(seals: dict[str, dict], original: dict) -> None:
        partition = original["framePartition"]
        frame_id = partition["frameId"]
        subjects = [
            {
                "segmentId": item["segmentId"],
                "eventId": original["eventId"],
                "personObservationIndex": item["personObservationIndex"],
            }
            for item in original["continuity"]["subjects"]
        ]
        retired_ids = [
            item["segmentId"] for item in original["continuity"].get("retiredSegments", [])
        ]
        existing = seals.get(frame_id)
        if existing is None:
            seals[frame_id] = {
                "kind": "ADMITTED_TRACKED_FRAME",
                "scopeSha256": scope,
                "sequenceNumber": partition["sequenceNumber"],
                "subjects": subjects,
                "retiredSegmentIds": retired_ids,
            }
        else:
            existing["subjects"].extend(subjects)
            existing["retiredSegmentIds"].extend(retired_ids)

    return SimpleNamespace(
        bundle=bundle,
        store=store,
        template=template,
        context=context,
        credential=credential,
        scope=scope,
        outbox=outbox,
        publisher=publisher,
        detector=Detector(),
        issue_context=issue_context,
        make_frame=make_frame,
        record_seal=record_seal,
    )


@pytest.mark.anyio
async def test_opt_in_confirm_before_capture_disables_staging_and_awaits_seal(
    tmp_path,
):
    fix = await _live_worker_fixture(tmp_path)
    seals: dict[str, dict] = {}

    class DelayedTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(0.02)
            if request.url.path == "/api/v1/integrations/ai/tracked-parts":
                original = json.loads(request.content)["event"]
                fix.record_seal(seals, original)
                return _admitted_raw_response(request, fix.context)
            if request.url.path.endswith("/process"):
                return httpx.Response(200, json={"kind": "SEALED"})
            if request.url.path.endswith("/result"):
                frame_id = request.url.path.rsplit("/", 2)[-2]
                return httpx.Response(200, json=seals[frame_id])
            pytest.fail(f"Unexpected request path: {request.url.path}")

    worker: HeadlessCameraProcessingWorker | None = None
    next_seq = 0

    async def get_frame() -> FrameEnvelope:
        nonlocal next_seq
        assert worker is not None
        assert worker._live_staging_queue is None
        next_seq += 1
        if next_seq > 1:
            assert (
                await fix.outbox.read_tracked_predecessor(fix.scope, str(next_seq - 1)) is not None
            )
            assert not await fix.outbox.has_pending_tracked_frame(fix.credential)
        if next_seq > 4:
            raise QueueClosedError("finite synthetic live stream complete")
        return fix.make_frame(next_seq)

    stream = SimpleNamespace(
        config=SimpleNamespace(
            is_live=True,
            camera_external_id=fix.bundle.camera_external_id,
            stream_id=fix.template.stream_id,
        ),
        start=AsyncMock(),
        stop=AsyncMock(),
        get_frame=get_frame,
        snapshot=lambda: SimpleNamespace(state=StreamState.STOPPED),
    )

    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=DelayedTransport(),
    ) as client:
        dispatcher = OutboxDispatcher(
            fix.outbox,
            client,
            generation_credential=fix.credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=fix.detector,
            pipeline=pipeline(),
            ppe_region_id=fix.bundle.regions[0].region_id,
            configurations=fix.store,
            outbox=fix.outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=0.01,
            evidence_publisher=fix.publisher,
            delivery_context_provider=fix.issue_context,
            tracked_capture=TrackedCapturePolicy(fix.credential, SITE, "b" * 64, 5, 2, 2, 100_000),
            confirm_tracked_before_capture=True,
        )
        result = await asyncio.wait_for(worker.run(), timeout=5.0)

    assert result.frames_processed == 4
    assert not await fix.outbox.has_pending_tracked_frame(fix.credential)
    head = await fix.outbox.read_tracked_predecessor(fix.scope, "4")
    assert head is not None
    assert head.sequence_number == "4"
    stream.stop.assert_awaited()


@pytest.mark.anyio
async def test_confirm_tracked_before_capture_default_false_preserves_deferred_live_staging_queue(
    tmp_path,
):
    fix = await _live_worker_fixture(tmp_path)
    seals: dict[str, dict] = {}
    frame2_captured = asyncio.Event()

    class HoldResultUntilFrame2Transport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/v1/integrations/ai/tracked-parts":
                original = json.loads(request.content)["event"]
                fix.record_seal(seals, original)
                return _admitted_raw_response(request, fix.context)
            if request.url.path.endswith("/result"):
                if not frame2_captured.is_set():
                    return httpx.Response(404)
                frame_id = request.url.path.rsplit("/", 2)[-2]
                return httpx.Response(200, json=seals[frame_id])
            pytest.fail(f"Unexpected request path: {request.url.path}")

    worker: HeadlessCameraProcessingWorker | None = None
    next_seq = 0

    async def get_frame() -> FrameEnvelope:
        nonlocal next_seq
        assert worker is not None
        assert worker._live_staging_queue is not None
        next_seq += 1
        if next_seq == 2:
            assert await fix.outbox.read_tracked_predecessor(fix.scope, "1") is None
            frame2_captured.set()
        if next_seq > 2:
            raise QueueClosedError("finite synthetic live stream complete")
        return fix.make_frame(next_seq)

    stream = SimpleNamespace(
        config=SimpleNamespace(
            is_live=True,
            camera_external_id=fix.bundle.camera_external_id,
            stream_id=fix.template.stream_id,
        ),
        start=AsyncMock(),
        stop=AsyncMock(),
        get_frame=get_frame,
        snapshot=lambda: SimpleNamespace(state=StreamState.STOPPED),
    )

    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=HoldResultUntilFrame2Transport(),
    ) as client:
        dispatcher = OutboxDispatcher(
            fix.outbox,
            client,
            generation_credential=fix.credential,
            tracked_batch_limit=2,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=fix.detector,
            pipeline=pipeline(),
            ppe_region_id=fix.bundle.regions[0].region_id,
            configurations=fix.store,
            outbox=fix.outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=0.01,
            evidence_publisher=fix.publisher,
            delivery_context_provider=fix.issue_context,
            tracked_capture=TrackedCapturePolicy(fix.credential, SITE, "b" * 64, 5, 2, 2, 100_000),
        )
        result = await asyncio.wait_for(worker.run(), timeout=5.0)

    assert result.frames_processed == 2
    assert not await fix.outbox.has_pending_tracked_frame(fix.credential)


@pytest.mark.anyio
async def test_confirm_tracked_before_capture_never_fakes_advance_on_unsealed_404_or_expired_lease(
    tmp_path,
):
    fix = await _live_worker_fixture(tmp_path)

    class Always404ResultTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/v1/integrations/ai/tracked-parts":
                return _admitted_raw_response(request, fix.context)
            if request.url.path.endswith("/process"):
                # Even if /process returns SEALED shape, GET /result 404 must never advance head.
                return httpx.Response(200, json={"kind": "SEALED"})
            if request.url.path.endswith("/result"):
                return httpx.Response(404)
            pytest.fail(f"Unexpected request path: {request.url.path}")

    capture_calls = 0

    async def get_frame() -> FrameEnvelope:
        nonlocal capture_calls
        capture_calls += 1
        if capture_calls <= 2:
            return fix.make_frame(capture_calls)
        raise QueueClosedError("finite synthetic live stream complete")

    stream = SimpleNamespace(
        config=SimpleNamespace(
            is_live=True,
            camera_external_id=fix.bundle.camera_external_id,
            stream_id=fix.template.stream_id,
        ),
        start=AsyncMock(),
        stop=AsyncMock(),
        get_frame=get_frame,
        snapshot=lambda: SimpleNamespace(state=StreamState.STOPPED),
    )

    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=Always404ResultTransport(),
    ) as client:
        dispatcher = OutboxDispatcher(
            fix.outbox,
            client,
            generation_credential=fix.credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=fix.detector,
            pipeline=pipeline(),
            ppe_region_id=fix.bundle.regions[0].region_id,
            configurations=fix.store,
            outbox=fix.outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=0.01,
            evidence_publisher=fix.publisher,
            delivery_context_provider=fix.issue_context,
            tracked_capture=TrackedCapturePolicy(
                fix.credential, SITE, "b" * 64, 0.35, 0.15, 2, 100_000
            ),
            confirm_tracked_before_capture=True,
        )
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(worker.run(), timeout=3.0)

    assert capture_calls == 1
    assert await fix.outbox.read_tracked_predecessor(fix.scope, "1") is None
    assert await fix.outbox.has_pending_tracked_frame(fix.credential)


@pytest.mark.anyio
async def test_confirm_tracked_before_capture_shutdown_cleanup_cancels_wait_and_stops_stream(
    tmp_path,
):
    fix = await _live_worker_fixture(tmp_path)
    first_get_attempted = asyncio.Event()

    class PendingResultTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/v1/integrations/ai/tracked-parts":
                return _admitted_raw_response(request, fix.context)
            if request.url.path.endswith("/process"):
                return httpx.Response(200, json={"kind": "PENDING_PREDECESSOR"})
            if request.url.path.endswith("/result"):
                first_get_attempted.set()
                return httpx.Response(404)
            pytest.fail(f"Unexpected request path: {request.url.path}")

    capture_calls = 0

    async def get_frame() -> FrameEnvelope:
        nonlocal capture_calls
        capture_calls += 1
        if capture_calls <= 2:
            return fix.make_frame(capture_calls)
        raise QueueClosedError("finite synthetic live stream complete")

    stream = SimpleNamespace(
        config=SimpleNamespace(
            is_live=True,
            camera_external_id=fix.bundle.camera_external_id,
            stream_id=fix.template.stream_id,
        ),
        start=AsyncMock(),
        stop=AsyncMock(),
        get_frame=get_frame,
        snapshot=lambda: SimpleNamespace(state=StreamState.STOPPED),
    )

    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=PendingResultTransport(),
    ) as client:
        dispatcher = OutboxDispatcher(
            fix.outbox,
            client,
            generation_credential=fix.credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=fix.detector,
            pipeline=pipeline(),
            ppe_region_id=fix.bundle.regions[0].region_id,
            configurations=fix.store,
            outbox=fix.outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=0.01,
            evidence_publisher=fix.publisher,
            delivery_context_provider=fix.issue_context,
            tracked_capture=TrackedCapturePolicy(fix.credential, SITE, "b" * 64, 10, 5, 2, 100_000),
            confirm_tracked_before_capture=True,
        )
        task = asyncio.create_task(worker.run())
        await asyncio.wait_for(first_get_attempted.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2.0)

    stream.stop.assert_awaited()
    assert capture_calls == 1
    assert await fix.outbox.read_tracked_predecessor(fix.scope, "1") is None


def test_confirm_tracked_before_capture_rejects_non_bool_and_non_tracked_worker():
    _, _, credential, *_ = packet()
    tracked_policy = TrackedCapturePolicy(credential, SITE, "b" * 64, 30, 1, 2, 100_000)

    for invalid_value in (1, "true"):
        with pytest.raises(ValueError, match="boolean"):
            HeadlessCameraProcessingWorker(
                stream=SimpleNamespace(config=SimpleNamespace(is_live=True)),
                detector=SimpleNamespace(),
                pipeline=SimpleNamespace(),
                ppe_region_id="region",
                configurations=SimpleNamespace(),
                outbox=SimpleNamespace(),
                dispatcher=SimpleNamespace(),
                delivery_context_provider=AsyncMock(),
                tracked_capture=tracked_policy,
                confirm_tracked_before_capture=invalid_value,  # type: ignore[arg-type]
            )

    with pytest.raises(ValueError, match="LIVE tracked source"):
        HeadlessCameraProcessingWorker(
            stream=SimpleNamespace(config=SimpleNamespace(is_live=True)),
            detector=SimpleNamespace(),
            pipeline=SimpleNamespace(),
            ppe_region_id="region",
            configurations=SimpleNamespace(),
            outbox=SimpleNamespace(),
            dispatcher=SimpleNamespace(),
            tracked_capture=None,
            confirm_tracked_before_capture=True,
        )


@pytest.mark.anyio
async def test_confirm_before_capture_delayed_rtt_latest_frame_skips_stale_without_capacity_error(
    tmp_path,
):
    fix = await _live_worker_fixture(tmp_path)
    seals: dict[str, dict] = {}
    frame1_in_flight = asyncio.Event()

    class DelayedTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(0.03)
            if request.url.path == "/api/v1/integrations/ai/tracked-parts":
                original = json.loads(request.content)["event"]
                fix.record_seal(seals, original)
                if original["framePartition"]["sequenceNumber"] == "1":
                    frame1_in_flight.set()
                return _admitted_raw_response(request, fix.context)
            if request.url.path.endswith("/process"):
                return httpx.Response(200, json={"kind": "SEALED"})
            if request.url.path.endswith("/result"):
                frame_id = request.url.path.rsplit("/", 2)[-2]
                return httpx.Response(200, json=seals[frame_id])
            pytest.fail(f"Unexpected request path: {request.url.path}")

    latest_frame: FrameEnvelope | None = fix.make_frame(1, step_ms=100)
    producer_eof = False
    frame_available = asyncio.Event()
    frame_available.set()
    captured_sequences: list[int] = []
    produced_sequences: list[int] = [1]
    worker: HeadlessCameraProcessingWorker | None = None

    async def produce_latest_live_frames() -> None:
        nonlocal latest_frame, producer_eof
        await asyncio.wait_for(frame1_in_flight.wait(), timeout=2.0)
        # Emit seq 2..4 immediately while frame 1 is still finishing /process+/result
        # so the 1-slot latest mailbox deterministically overwrites stale intermediate frames.
        for seq in (2, 3):
            latest_frame = fix.make_frame(seq, step_ms=100)
            produced_sequences.append(seq)
            frame_available.set()
        for seq in range(4, 11):
            await asyncio.sleep(0.015)
            latest_frame = fix.make_frame(seq, step_ms=100)
            produced_sequences.append(seq)
            frame_available.set()
        producer_eof = True
        frame_available.set()

    async def get_frame() -> FrameEnvelope:
        nonlocal latest_frame
        while latest_frame is None:
            if producer_eof:
                raise QueueClosedError("finite synthetic live stream complete")
            frame_available.clear()
            if latest_frame is not None or producer_eof:
                continue
            await frame_available.wait()
        assert worker is not None
        assert worker._live_staging_queue is None
        if captured_sequences:
            prev_seq = str(captured_sequences[-1])
            assert await fix.outbox.read_tracked_predecessor(fix.scope, prev_seq) is not None
            assert not await fix.outbox.has_pending_tracked_frame(fix.credential)
        frame = latest_frame
        latest_frame = None
        captured_sequences.append(frame.sequence_number)
        return frame

    stream = SimpleNamespace(
        config=SimpleNamespace(
            is_live=True,
            camera_external_id=fix.bundle.camera_external_id,
            stream_id=fix.template.stream_id,
        ),
        start=AsyncMock(),
        stop=AsyncMock(),
        get_frame=get_frame,
        snapshot=lambda: SimpleNamespace(state=StreamState.STOPPED),
    )

    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=DelayedTransport(),
    ) as client:
        dispatcher = OutboxDispatcher(
            fix.outbox,
            client,
            generation_credential=fix.credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=fix.detector,
            pipeline=pipeline(),
            ppe_region_id=fix.bundle.regions[0].region_id,
            configurations=fix.store,
            outbox=fix.outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=0.01,
            evidence_publisher=fix.publisher,
            delivery_context_provider=fix.issue_context,
            tracked_capture=TrackedCapturePolicy(fix.credential, SITE, "b" * 64, 5, 2, 2, 100_000),
            confirm_tracked_before_capture=True,
        )
        _, result = await asyncio.wait_for(
            asyncio.gather(produce_latest_live_frames(), worker.run()),
            timeout=5.0,
        )

    assert produced_sequences == list(range(1, 11))
    assert captured_sequences[0] == 1
    assert captured_sequences[-1] == 10
    assert len(captured_sequences) < 10
    assert result.frames_processed == len(captured_sequences)
    assert not await fix.outbox.has_pending_tracked_frame(fix.credential)
    head = await fix.outbox.read_tracked_predecessor(fix.scope, "10")
    assert head is not None
    assert head.sequence_number == "10"
