import asyncio
import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from test_mf05_mf06_bundle_policy import detection, scene_batch
from test_policy_configuration_bundle import packet as bundle_packet
from test_tracked_policy_pipeline import pipeline, policy_bundle
from test_tracked_transport import packet

import smartsite_ai.processing_worker as processing_worker_module
from smartsite_ai.config import Settings
from smartsite_ai.core.canonical_hash import compute_canonical_payload_hash
from smartsite_ai.core.region_configuration_store import RegionConfigurationStore
from smartsite_ai.domain.policy_configuration_bundle import CameraPolicyConfigurationBundle
from smartsite_ai.domain.tracked_observations import TrackedScopeTransitionRequired
from smartsite_ai.evidence.local_publisher import LocalEvidencePublisher
from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.ingestion.queue import QueueClosedError
from smartsite_ai.ingestion.status import StreamState
from smartsite_ai.integrations.backend_client import BackendClient
from smartsite_ai.integrations.outbox import (
    OutboxDeliveryBlocked,
    OutboxDispatcher,
    SqliteEventOutbox,
)
from smartsite_ai.processing_worker import HeadlessCameraProcessingWorker, TrackedCapturePolicy
from smartsite_ai.runtime.assembly import assemble_sessions
from smartsite_ai.runtime.manifest import CameraRuntimeError
from smartsite_ai.tracking.continuity import FrameContinuityPolicy

SITE = "00000000-0000-4000-8000-000000000077"


def _combined_response(
    request: httpx.Request,
    context,
    scope: str,
    parts_by_frame: dict[str, list[dict]],
    *,
    force_status: str | None = None,
    reason: str = "SOURCE_REVIEW_ONLY",
) -> httpx.Response:
    original = json.loads(request.content)["event"]
    digest = compute_canonical_payload_hash(original)
    partition = original["framePartition"]
    frame_id = partition["frameId"]
    part_count = partition["partCount"]
    seen = parts_by_frame.setdefault(frame_id, [])
    if not any(item["eventId"] == original["eventId"] for item in seen):
        seen.append(original)

    receipt = {
        "kind": "RAW_STORED",
        "eventId": original["eventId"],
        "payloadHash": digest,
        "bindingHash": context.binding_hash(digest),
    }

    if force_status == "REVIEW_ONLY":
        frame_outcome: dict[str, object] = {"status": "REVIEW_ONLY", "reason": reason}
    elif force_status == "PENDING" or len(seen) < part_count:
        frame_outcome = {"status": "PENDING", "reason": "PENDING_PARTS"}
    else:
        subjects_by_seg: dict[str, dict[str, object]] = {}
        retired_ids: list[str] = []
        for part in sorted(seen, key=lambda p: p["framePartition"]["partIndex"]):
            for item in part["continuity"]["subjects"]:
                subjects_by_seg.setdefault(
                    item["segmentId"],
                    {
                        "segmentId": item["segmentId"],
                        "eventId": part["eventId"],
                        "personObservationIndex": item["personObservationIndex"],
                    },
                )
            for item in part["continuity"].get("retiredSegments", []):
                if item["segmentId"] not in retired_ids:
                    retired_ids.append(item["segmentId"])
        frame_outcome = {
            "status": "SEALED",
            "result": {
                "kind": "ADMITTED_TRACKED_FRAME",
                "scopeSha256": scope,
                "sequenceNumber": partition["sequenceNumber"],
                "subjects": list(subjects_by_seg.values()),
                "retiredSegmentIds": retired_ids,
            },
        }

    return httpx.Response(
        200,
        json={
            "schemaVersion": "1.0.0",
            "kind": "TRACKED_PART_DELIVERED",
            "receipt": receipt,
            "frame": frame_outcome,
        },
    )


async def _make_fixture(tmp_path: Path, *, clock=None, expires_at: str | None = None):
    tmp_path.mkdir(parents=True, exist_ok=True)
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
    now_clock = clock or (lambda: datetime.now(UTC))
    cred_update: dict[str, object] = {
        "camera_id": bundle.camera_id,
        "stream_session_id": str(template.session_id),
        "expires_at": (
            expires_at
            if expires_at is not None
            else (now_clock() + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        ),
    }
    credential = old_credential.model_copy(update=cred_update)
    scope = compute_canonical_payload_hash(
        {
            **context.model_dump(by_alias=True, exclude={"schema_version", "receipt_command_id"}),
            "siteId": SITE,
            "profileSha256": "b" * 64,
        }
    )
    outbox = SqliteEventOutbox(
        tmp_path / "outbox.sqlite",
        clock=now_clock,
        tracked_initial_result_delay=timedelta(0),
    )
    publisher = LocalEvidencePublisher(root_dir=tmp_path, bind_content_hash=True)

    async def issue_context(_bundle, _frame, kind):
        assert kind == "LIVE"
        return context

    last_ts: list[datetime | None] = [None]

    def make_frame(sequence: int, *, captured_at: datetime | None = None) -> FrameEnvelope:
        ts = captured_at if captured_at is not None else now_clock()
        # Keep monotonic capture timestamps even when fast tests generate two frames inside 1 tick.
        if captured_at is None and last_ts[0] is not None and ts <= last_ts[0]:
            ts = last_ts[0] + timedelta(milliseconds=1)
        if captured_at is None:
            last_ts[0] = ts
        return FrameEnvelope(
            stream_id=template.stream_id,
            session_id=template.session_id,
            camera_external_id=bundle.camera_external_id,
            captured_at=ts,
            sequence_number=sequence,
            width=template.frame_width,
            height=template.frame_height,
            payload=bytes([10 + (sequence % 200)])
            * (template.frame_width * template.frame_height * 3),
        )

    return SimpleNamespace(
        bundle=bundle,
        store=store,
        template=template,
        context=context,
        credential=credential,
        scope=scope,
        outbox=outbox,
        publisher=publisher,
        issue_context=issue_context,
        make_frame=make_frame,
        clock=now_clock,
    )


def test_detect_ahead_parameter_validation():
    _, _, credential, *_ = packet()
    tracked = TrackedCapturePolicy(credential, SITE, "b" * 64, 30, 1, 2, 100_000)

    for invalid in (1, "true"):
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
                tracked_capture=tracked,
                confirm_tracked_before_capture=True,
                tracked_detect_ahead=invalid,  # type: ignore[arg-type]
            )

    with pytest.raises(ValueError, match="confirm_tracked_before_capture"):
        HeadlessCameraProcessingWorker(
            stream=SimpleNamespace(config=SimpleNamespace(is_live=True)),
            detector=SimpleNamespace(),
            pipeline=SimpleNamespace(),
            ppe_region_id="region",
            configurations=SimpleNamespace(),
            outbox=SimpleNamespace(),
            dispatcher=SimpleNamespace(),
            delivery_context_provider=AsyncMock(),
            tracked_capture=tracked,
            confirm_tracked_before_capture=False,
            tracked_detect_ahead=True,
        )

    for invalid_age in (0, -0.1, 1.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="max age"):
            HeadlessCameraProcessingWorker(
                stream=SimpleNamespace(config=SimpleNamespace(is_live=True)),
                detector=SimpleNamespace(),
                pipeline=SimpleNamespace(),
                ppe_region_id="region",
                configurations=SimpleNamespace(),
                outbox=SimpleNamespace(),
                dispatcher=SimpleNamespace(),
                delivery_context_provider=AsyncMock(),
                tracked_capture=tracked,
                confirm_tracked_before_capture=True,
                tracked_detect_ahead=True,
                tracked_detect_ahead_max_age_seconds=invalid_age,  # type: ignore[arg-type]
            )


@pytest.mark.anyio
async def test_delayed_delivery_harness_proves_causal_overlap_and_strict_bounds_vs_serialized(
    tmp_path: Path,
):
    total_frames = 6

    async def run_mode(*, detect_ahead: bool, subdir: str):
        fix = await _make_fixture(tmp_path / subdir)
        parts_by_frame: dict[str, list[dict]] = {}
        delivered_events: list[dict] = []
        preview_frames: list[tuple[int, frozenset]] = []
        active_detect_seqs: set[int] = set()
        max_concurrent_detect = 0
        active_deliver_seqs: set[int] = set()
        max_concurrent_deliver = 0
        overlap_count = 0
        overlapped_pairs: list[tuple[int, int]] = []
        max_unsealed_count = 0
        timeline: list[tuple[str, int]] = []
        preview_count_at_overlap: dict[int, int] = {}
        deliver_started = {seq: asyncio.Event() for seq in range(1, total_frames + 1)}
        detect_entered = {seq: asyncio.Event() for seq in range(1, total_frames + 1)}
        overlap_verified = {seq: asyncio.Event() for seq in range(1, total_frames)}

        class DelayedDetector:
            async def detect(self, source: FrameEnvelope):
                nonlocal max_concurrent_detect, overlap_count
                seq = source.sequence_number
                active_detect_seqs.add(seq)
                max_concurrent_detect = max(max_concurrent_detect, len(active_detect_seqs))
                timeline.append(("detect_start", seq))
                detect_entered[seq].set()
                try:
                    if detect_ahead and seq > 1:
                        await asyncio.wait_for(deliver_started[seq - 1].wait(), timeout=2.0)
                        await asyncio.wait_for(overlap_verified[seq - 1].wait(), timeout=2.0)
                    else:
                        if active_deliver_seqs:
                            for deliver_seq in sorted(active_deliver_seqs):
                                overlap_count += 1
                                overlapped_pairs.append((deliver_seq, seq))
                        await asyncio.sleep(0.005)
                        if active_deliver_seqs:
                            for deliver_seq in sorted(active_deliver_seqs):
                                overlap_count += 1
                                overlapped_pairs.append((deliver_seq, seq))
                    return fix.template.model_copy(
                        update={
                            "camera_external_id": source.camera_external_id,
                            "sequence_number": source.sequence_number,
                            "captured_at": source.captured_at,
                            "detections": (
                                fix.template.detections[0],
                                detection("no-hardhat", (0.40, 0.22, 0.48, 0.30)),
                            ),
                        }
                    )
                finally:
                    timeline.append(("detect_end", seq))
                    active_detect_seqs.discard(seq)

        class DelayedCombinedTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                nonlocal max_concurrent_deliver, max_unsealed_count, overlap_count
                assert request.url.path == "/api/v1/integrations/ai/tracked-parts/deliver"
                original = json.loads(request.content)["event"]
                seq_int = int(original["framePartition"]["sequenceNumber"])
                active_deliver_seqs.add(seq_int)
                max_concurrent_deliver = max(max_concurrent_deliver, len(active_deliver_seqs))
                timeline.append(("deliver_start", seq_int))
                deliver_started[seq_int].set()
                try:
                    ready_items = await fix.outbox.ready_tracked_delivery_items(
                        fix.credential, limit=10
                    )
                    max_unsealed_count = max(max_unsealed_count, len(ready_items))
                    if detect_ahead and seq_int < total_frames:
                        await asyncio.wait_for(detect_entered[seq_int + 1].wait(), timeout=2.0)
                        ready_during_overlap = await fix.outbox.ready_tracked_delivery_items(
                            fix.credential, limit=10
                        )
                        max_unsealed_count = max(max_unsealed_count, len(ready_during_overlap))
                        preview_count_at_overlap[seq_int] = len(preview_frames)
                        if active_detect_seqs == {seq_int + 1}:
                            overlap_count += 1
                            overlapped_pairs.append((seq_int, seq_int + 1))
                        overlap_verified[seq_int].set()
                    else:
                        await asyncio.sleep(0.01)
                        if active_detect_seqs:
                            for detect_seq in sorted(active_detect_seqs):
                                overlap_count += 1
                                overlapped_pairs.append((seq_int, detect_seq))
                    delivered_events.append(original)
                    return _combined_response(request, fix.context, fix.scope, parts_by_frame)
                finally:
                    timeline.append(("deliver_end", seq_int))
                    active_deliver_seqs.discard(seq_int)

        next_seq = 0

        async def get_frame() -> FrameEnvelope:
            nonlocal next_seq
            next_seq += 1
            if next_seq > total_frames:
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

        def on_preview(analysis_frame):
            preview_frames.append(
                (analysis_frame.frame.sequence_number, analysis_frame.confirmed_ppe_items)
            )

        async with BackendClient(
            "https://backend.example",
            "synthetic-service",
            transport=DelayedCombinedTransport(),
        ) as client:
            dispatcher = OutboxDispatcher(
                fix.outbox,
                client,
                generation_credential=fix.credential,
                tracked_batch_limit=2,
                request_tracked_frame_progress=True,
                combined_tracked_delivery=True,
            )
            worker = HeadlessCameraProcessingWorker(
                stream=stream,
                detector=DelayedDetector(),
                pipeline=pipeline(),
                ppe_region_id=fix.bundle.regions[0].region_id,
                configurations=fix.store,
                outbox=fix.outbox,
                dispatcher=dispatcher,
                delivery_interval_seconds=0.01,
                evidence_publisher=fix.publisher,
                delivery_context_provider=fix.issue_context,
                tracked_capture=TrackedCapturePolicy(
                    fix.credential, SITE, "b" * 64, 5, 2, 2, 100_000
                ),
                confirm_tracked_before_capture=True,
                tracked_detect_ahead=detect_ahead,
                tracked_detect_ahead_max_age_seconds=1.0,
                analysis_observer=on_preview,
            )
            t0 = time.monotonic()
            result = await asyncio.wait_for(worker.run(), timeout=8.0)
            elapsed = time.monotonic() - t0
            assert worker._live_staging_queue is None

        head = await fix.outbox.read_tracked_predecessor(fix.scope, "6")
        assert head is not None and head.sequence_number == "6"
        assert not await fix.outbox.has_pending_tracked_frame(fix.credential)
        return SimpleNamespace(
            elapsed=elapsed,
            result=result,
            overlap_count=overlap_count,
            overlapped_pairs=overlapped_pairs,
            max_concurrent_detect=max_concurrent_detect,
            max_concurrent_deliver=max_concurrent_deliver,
            max_unsealed_count=max_unsealed_count,
            timeline=timeline,
            preview_count_at_overlap=preview_count_at_overlap,
            delivered_sequences=[e["framePartition"]["sequenceNumber"] for e in delivered_events],
            delivered_subject_counts=[len(e["continuity"]["subjects"]) for e in delivered_events],
            evidence_hashes=[
                e["evidence"][0]["sha256"] for e in delivered_events if e.get("evidence")
            ],
            preview_frames=preview_frames,
        )

    serial = await run_mode(detect_ahead=False, subdir="serial")
    overlapped = await run_mode(detect_ahead=True, subdir="overlap")

    assert serial.result.frames_processed == 6
    assert serial.overlap_count == 0
    assert serial.overlapped_pairs == []
    assert serial.max_concurrent_detect == 1
    assert serial.max_concurrent_deliver == 1
    assert serial.max_unsealed_count == 1
    for seq in range(1, total_frames + 1):
        assert (
            serial.timeline.index(("detect_start", seq))
            < serial.timeline.index(("detect_end", seq))
            < serial.timeline.index(("deliver_start", seq))
            < serial.timeline.index(("deliver_end", seq))
        )
    for seq in range(1, total_frames):
        assert serial.timeline.index(("deliver_end", seq)) < serial.timeline.index(
            ("detect_start", seq + 1)
        )

    assert overlapped.result.frames_processed == 6
    assert overlapped.overlap_count == 5
    assert overlapped.overlapped_pairs == [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6)]
    assert overlapped.max_concurrent_detect == 1
    assert overlapped.max_concurrent_deliver == 1
    assert overlapped.max_unsealed_count == 1
    assert overlapped.preview_count_at_overlap == {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}
    for seq in range(1, total_frames + 1):
        assert (
            overlapped.timeline.index(("detect_start", seq))
            < overlapped.timeline.index(("detect_end", seq))
            < overlapped.timeline.index(("deliver_start", seq))
            < overlapped.timeline.index(("deliver_end", seq))
        )
    for seq in range(1, total_frames):
        assert overlapped.timeline.index(("detect_start", seq + 1)) < overlapped.timeline.index(
            ("deliver_end", seq)
        )
        assert overlapped.timeline.index(("deliver_start", seq)) < overlapped.timeline.index(
            ("detect_end", seq + 1)
        )
        assert overlapped.timeline.index(("deliver_end", seq)) < overlapped.timeline.index(
            ("deliver_start", seq + 1)
        )

    assert (
        overlapped.delivered_sequences
        == serial.delivered_sequences
        == [
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
        ]
    )
    assert overlapped.delivered_subject_counts == serial.delivered_subject_counts
    assert overlapped.result.events_enqueued == serial.result.events_enqueued
    assert overlapped.preview_frames == serial.preview_frames
    assert len(overlapped.evidence_hashes) == len(serial.evidence_hashes) >= 1
    # Diagnostic timings only; no wall-clock ratio or throughput claim.
    assert serial.elapsed >= 0.0 and overlapped.elapsed >= 0.0


@pytest.mark.anyio
async def test_review_only_failure_on_n_while_n1_detected_emits_zero_speculative_overlay(
    tmp_path: Path,
):
    fix = await _make_fixture(tmp_path)
    parts_by_frame: dict[str, list[dict]] = {}
    frame3_detected = asyncio.Event()
    release_frame2_review_only = asyncio.Event()
    preview_sequences: list[tuple[int, frozenset]] = []
    detected_sequences: list[int] = []

    class CoordinatingDetector:
        async def detect(self, source: FrameEnvelope):
            detected_sequences.append(source.sequence_number)
            batch = fix.template.model_copy(
                update={
                    "camera_external_id": source.camera_external_id,
                    "sequence_number": source.sequence_number,
                    "captured_at": source.captured_at,
                    "detections": (
                        fix.template.detections[0],
                        detection("no-hardhat", (0.40, 0.22, 0.48, 0.30)),
                    ),
                }
            )
            if source.sequence_number == 3:
                frame3_detected.set()
                release_frame2_review_only.set()
            return batch

    class ReviewOnlyFrame2Transport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            original = json.loads(request.content)["event"]
            seq = original["framePartition"]["sequenceNumber"]
            if seq == "2":
                await asyncio.wait_for(release_frame2_review_only.wait(), timeout=2.0)
                return _combined_response(
                    request,
                    fix.context,
                    fix.scope,
                    parts_by_frame,
                    force_status="REVIEW_ONLY",
                    reason="SOURCE_REVIEW_ONLY",
                )
            return _combined_response(request, fix.context, fix.scope, parts_by_frame)

    next_seq = 0

    async def get_frame() -> FrameEnvelope:
        nonlocal next_seq
        next_seq += 1
        if next_seq > 5:
            raise QueueClosedError("done")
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

    pipe = pipeline()
    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=ReviewOnlyFrame2Transport(),
    ) as client:
        dispatcher = OutboxDispatcher(
            fix.outbox,
            client,
            generation_credential=fix.credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=CoordinatingDetector(),
            pipeline=pipe,
            ppe_region_id=fix.bundle.regions[0].region_id,
            configurations=fix.store,
            outbox=fix.outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=0.01,
            evidence_publisher=fix.publisher,
            delivery_context_provider=fix.issue_context,
            tracked_capture=TrackedCapturePolicy(fix.credential, SITE, "b" * 64, 5, 2, 2, 100_000),
            confirm_tracked_before_capture=True,
            tracked_detect_ahead=True,
            analysis_observer=lambda af: preview_sequences.append(
                (af.frame.sequence_number, af.confirmed_ppe_items)
            ),
        )
        with pytest.raises(OutboxDeliveryBlocked, match="source recovery"):
            await asyncio.wait_for(worker.run(), timeout=5.0)

    assert frame3_detected.is_set()
    assert detected_sequences == [1, 2, 3]
    assert next_seq == 3
    assert [seq for seq, _ in preview_sequences] == [1, 2]
    assert all(len(items) == 0 for _, items in preview_sequences)
    assert worker._last_tracked_sequence == 2
    assert pipe._tracker._last_sequence == 2
    assert await fix.outbox.read_tracked_predecessor(fix.scope, "1") is not None
    assert await fix.outbox.read_tracked_predecessor(fix.scope, "2") is None
    assert await fix.outbox.has_pending_tracked_frame(fix.credential)
    stream.stop.assert_awaited()


@pytest.mark.anyio
async def test_unsealed_timeout_on_n_while_n1_detected_caps_inflight_and_never_advances(
    tmp_path: Path,
):
    fix = await _make_fixture(tmp_path)
    parts_by_frame: dict[str, list[dict]] = {}
    frame3_detected = asyncio.Event()
    preview_sequences: list[int] = []

    class Detector:
        async def detect(self, source: FrameEnvelope):
            if source.sequence_number == 3:
                frame3_detected.set()
            return fix.template.model_copy(
                update={
                    "camera_external_id": source.camera_external_id,
                    "sequence_number": source.sequence_number,
                    "captured_at": source.captured_at,
                    "detections": (
                        fix.template.detections[0],
                        detection("no-hardhat", (0.40, 0.22, 0.48, 0.30)),
                    ),
                }
            )

    class AlwaysPendingFrame2Transport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/v1/integrations/ai/tracked-parts/deliver":
                original = json.loads(request.content)["event"]
                if original["framePartition"]["sequenceNumber"] == "2":
                    return _combined_response(
                        request, fix.context, fix.scope, parts_by_frame, force_status="PENDING"
                    )
                return _combined_response(request, fix.context, fix.scope, parts_by_frame)
            if request.url.path.endswith("/process"):
                return httpx.Response(200, json={"kind": "PENDING_PREDECESSOR"})
            if request.url.path.endswith("/result"):
                return httpx.Response(404)
            pytest.fail(f"Unexpected request path: {request.url.path}")

    next_seq = 0

    async def get_frame() -> FrameEnvelope:
        nonlocal next_seq
        next_seq += 1
        if next_seq > 5:
            raise QueueClosedError("done")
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

    pipe = pipeline()
    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=AlwaysPendingFrame2Transport(),
    ) as client:
        dispatcher = OutboxDispatcher(
            fix.outbox,
            client,
            generation_credential=fix.credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=Detector(),
            pipeline=pipe,
            ppe_region_id=fix.bundle.regions[0].region_id,
            configurations=fix.store,
            outbox=fix.outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=0.01,
            evidence_publisher=fix.publisher,
            delivery_context_provider=fix.issue_context,
            tracked_capture=TrackedCapturePolicy(
                fix.credential, SITE, "b" * 64, 0.25, 0.1, 2, 100_000
            ),
            confirm_tracked_before_capture=True,
            tracked_detect_ahead=True,
            analysis_observer=lambda af: preview_sequences.append(af.frame.sequence_number),
        )
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(worker.run(), timeout=3.0)

    assert frame3_detected.is_set()
    assert next_seq == 3
    assert preview_sequences == [1, 2]
    assert pipe._tracker._last_sequence == 2
    assert await fix.outbox.read_tracked_predecessor(fix.scope, "1") is not None
    assert await fix.outbox.read_tracked_predecessor(fix.scope, "2") is None
    assert await fix.outbox.has_pending_tracked_frame(fix.credential)
    stream.stop.assert_awaited()


@pytest.mark.anyio
async def test_generation_expiry_before_n1_commit_fails_closed_without_preview_or_mutation(
    tmp_path: Path,
):
    now = datetime(2026, 10, 27, 12, 0, 0, tzinfo=UTC)
    current_time = [now]

    def clock() -> datetime:
        return current_time[0]

    expires_at = (now + timedelta(seconds=2)).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    fix = await _make_fixture(tmp_path, clock=clock, expires_at=expires_at)
    parts_by_frame: dict[str, list[dict]] = {}
    frame2_detected = asyncio.Event()
    preview_sequences: list[int] = []

    class Detector:
        async def detect(self, source: FrameEnvelope):
            if source.sequence_number == 2:
                frame2_detected.set()
            return fix.template.model_copy(
                update={
                    "camera_external_id": source.camera_external_id,
                    "sequence_number": source.sequence_number,
                    "captured_at": source.captured_at,
                    "detections": (fix.template.detections[0],),
                }
            )

    class ExpireAfterFrame1Transport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            await asyncio.wait_for(frame2_detected.wait(), timeout=2.0)
            response = _combined_response(request, fix.context, fix.scope, parts_by_frame)
            # Advance clock past credential expiry right after Frame 1 seals!
            current_time[0] = now + timedelta(seconds=5)
            return response

    next_seq = 0

    async def get_frame() -> FrameEnvelope:
        nonlocal next_seq
        next_seq += 1
        if next_seq > 2:
            raise QueueClosedError("done")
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

    pipe = pipeline()
    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=ExpireAfterFrame1Transport(),
    ) as client:
        dispatcher = OutboxDispatcher(
            fix.outbox,
            client,
            generation_credential=fix.credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=Detector(),
            pipeline=pipe,
            ppe_region_id=fix.bundle.regions[0].region_id,
            configurations=fix.store,
            outbox=fix.outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=0.01,
            evidence_publisher=fix.publisher,
            delivery_context_provider=fix.issue_context,
            tracked_capture=TrackedCapturePolicy(fix.credential, SITE, "b" * 64, 5, 2, 2, 100_000),
            confirm_tracked_before_capture=True,
            tracked_detect_ahead=True,
            analysis_observer=lambda af: preview_sequences.append(af.frame.sequence_number),
        )
        with pytest.raises((RuntimeError, TimeoutError)):
            await asyncio.wait_for(worker.run(), timeout=3.0)

    assert frame2_detected.is_set()
    assert preview_sequences == [1]
    assert pipe._tracker._last_sequence == 1
    assert await fix.outbox.read_tracked_predecessor(fix.scope, "2") is None


@pytest.mark.anyio
async def test_policy_scope_change_during_deliver_stops_detect_ahead_before_ack_or_detect(
    tmp_path: Path,
):
    fix = await _make_fixture(tmp_path)
    parts_by_frame: dict[str, list[dict]] = {}
    config_bumped = asyncio.Event()
    detected_sequences: list[int] = []
    context_calls: list[tuple[int, int]] = []

    async def tracked_issue_context(bundle, frame, kind):
        context_calls.append((bundle.configuration_version, frame.sequence_number))
        return await fix.issue_context(bundle, frame, kind)

    class Detector:
        async def detect(self, source: FrameEnvelope):
            detected_sequences.append(source.sequence_number)
            return fix.template.model_copy(
                update={
                    "camera_external_id": source.camera_external_id,
                    "sequence_number": source.sequence_number,
                    "captured_at": source.captured_at,
                    "detections": (fix.template.detections[0],),
                }
            )

    class BumpPolicyDuringDeliverTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(0.03)
            return _combined_response(request, fix.context, fix.scope, parts_by_frame)

    next_seq = 0

    async def get_frame() -> FrameEnvelope:
        nonlocal next_seq
        next_seq += 1
        if next_seq == 2:
            raw = fix.bundle.model_dump(mode="json", by_alias=True)
            raw.pop("bundleSha256")
            raw["configurationVersion"] += 1
            newer = CameraPolicyConfigurationBundle.from_wire_bytes(bundle_packet(raw))
            await fix.store.apply_bundle(newer)
            config_bumped.set()
        if next_seq > 2:
            raise QueueClosedError("done")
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
        transport=BumpPolicyDuringDeliverTransport(),
    ) as client:
        dispatcher = OutboxDispatcher(
            fix.outbox,
            client,
            generation_credential=fix.credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=Detector(),
            pipeline=pipeline(),
            ppe_region_id=fix.bundle.regions[0].region_id,
            configurations=fix.store,
            outbox=fix.outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=0.01,
            evidence_publisher=fix.publisher,
            delivery_context_provider=tracked_issue_context,
            tracked_capture=TrackedCapturePolicy(fix.credential, SITE, "b" * 64, 5, 2, 2, 100_000),
            confirm_tracked_before_capture=True,
            tracked_detect_ahead=True,
        )
        with pytest.raises(TrackedScopeTransitionRequired):
            await asyncio.wait_for(worker.run(), timeout=3.0)

    assert config_bumped.is_set()
    assert detected_sequences == [1]
    assert context_calls == [(fix.bundle.configuration_version, 1)]
    assert await fix.outbox.read_tracked_predecessor(fix.scope, "1") is not None


@pytest.mark.anyio
async def test_true_multipart_frame_and_transient_503_retry_preserve_predecessor_and_idempotency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    # Model delivery latency independently of CI disk and scheduler pauses while
    # keeping real asyncio scheduling/timeouts and the strict 0.25s max-age budget.
    modeled_seconds = 0.0
    wall_origin = datetime.now(UTC)

    def clock() -> datetime:
        return wall_origin + timedelta(seconds=modeled_seconds)

    async def modeled_sleep(seconds: float) -> None:
        nonlocal modeled_seconds
        deadline = modeled_seconds + seconds
        await asyncio.sleep(seconds)
        modeled_seconds = max(modeled_seconds, deadline)

    monkeypatch.setattr(
        processing_worker_module,
        "asyncio",
        SimpleNamespace(
            **(
                vars(asyncio)
                | {"get_running_loop": lambda: SimpleNamespace(time=lambda: modeled_seconds)}
            )
        ),
    )
    fix = await _make_fixture(tmp_path, clock=clock)
    parts_by_frame: dict[str, list[dict]] = {}
    retry_503_done = False
    frame2_wire_bodies: list[bytes] = []
    max_part_count = 0
    frame1_parts_seen: list[int] = []

    # Generate 257 distinct non-overlapping people on a 17x16 grid
    # (>256 max observations/event -> partCount == 2!).
    grid_people = tuple(
        detection(
            "person",
            (
                0.005 + (idx % 17) * 0.058,
                0.005 + (idx // 17) * 0.062,
                0.045 + (idx % 17) * 0.058,
                0.055 + (idx // 17) * 0.062,
            ),
        )
        for idx in range(257)
    )

    class MultipartDetector:
        async def detect(self, source: FrameEnvelope):
            dets = (
                grid_people
                if source.sequence_number == 1
                else (
                    grid_people[0],
                    detection("no-hardhat", (0.015, 0.025, 0.055, 0.07)),
                )
            )
            return fix.template.model_copy(
                update={
                    "camera_external_id": source.camera_external_id,
                    "sequence_number": source.sequence_number,
                    "captured_at": source.captured_at,
                    "detections": dets,
                }
            )

    class MultipartAndRetryTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            nonlocal retry_503_done, max_part_count
            await modeled_sleep(0.015)
            original = json.loads(request.content)["event"]
            partition = original["framePartition"]
            seq = partition["sequenceNumber"]
            max_part_count = max(max_part_count, partition["partCount"])
            if seq == "1":
                frame1_parts_seen.append(partition["partIndex"])
            if seq == "2":
                frame2_wire_bodies.append(request.content)
                if not retry_503_done:
                    retry_503_done = True
                    return httpx.Response(503, json={"message": "transient"})
            return _combined_response(request, fix.context, fix.scope, parts_by_frame)

    next_seq = 0

    async def get_frame() -> FrameEnvelope:
        nonlocal next_seq
        next_seq += 1
        if next_seq > 4:
            raise QueueClosedError("done")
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
        transport=MultipartAndRetryTransport(),
    ) as client:
        dispatcher = OutboxDispatcher(
            fix.outbox,
            client,
            generation_credential=fix.credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=MultipartDetector(),
            pipeline=pipeline(),
            ppe_region_id=fix.bundle.regions[0].region_id,
            configurations=fix.store,
            outbox=fix.outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=0.01,
            evidence_publisher=fix.publisher,
            delivery_context_provider=fix.issue_context,
            tracked_capture=TrackedCapturePolicy(
                fix.credential,
                SITE,
                "b" * 64,
                5,
                2,
                2,
                2_000_000,
                continuity_policy=FrameContinuityPolicy(
                    max_source_sequence_gap=64, max_capture_gap=timedelta(seconds=2)
                ),
            ),
            confirm_tracked_before_capture=True,
            tracked_detect_ahead=True,
            tracked_detect_ahead_max_age_seconds=0.25,
        )
        result = await asyncio.wait_for(worker.run(), timeout=5.0)

    assert result.frames_processed == 4
    assert max_part_count >= 2
    assert frame1_parts_seen == [0, 1]
    assert retry_503_done is True
    assert len(frame2_wire_bodies) == 2
    assert frame2_wire_bodies[0] == frame2_wire_bodies[1]
    head = await fix.outbox.read_tracked_predecessor(fix.scope, "4")
    assert head is not None and head.sequence_number == "4"
    assert not await fix.outbox.has_pending_tracked_frame(fix.credential)


@pytest.mark.anyio
async def test_fast_ack_slow_detector_enforces_total_prefetch_age_budget(tmp_path: Path):
    """Regression for ROOT-DETECT-AHEAD-AGE-REPRO-20261204: fast ACK (0ms) + slow detect (65ms)
    with max_age=25ms must still discard stale prefetched seq 2 before tracker/preview/outbox."""
    fix = await _make_fixture(tmp_path)
    parts_by_frame: dict[str, list[dict]] = {}
    delivered_sequences: list[str] = []
    preview_sequences: list[int] = []
    detected_sequences: list[int] = []

    class SlowSecondFrameDetector:
        async def detect(self, source: FrameEnvelope):
            detected_sequences.append(source.sequence_number)
            if source.sequence_number == 2:
                # 0ms ACK, 65ms slow detector > 25ms advertised max_age budget!
                await asyncio.sleep(0.065)
            return fix.template.model_copy(
                update={
                    "camera_external_id": source.camera_external_id,
                    "sequence_number": source.sequence_number,
                    "captured_at": source.captured_at,
                    "detections": (fix.template.detections[0],),
                }
            )

    class InstantAckTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            original = json.loads(request.content)["event"]
            delivered_sequences.append(original["framePartition"]["sequenceNumber"])
            return _combined_response(request, fix.context, fix.scope, parts_by_frame)

    next_seq = 0

    async def get_frame() -> FrameEnvelope:
        nonlocal next_seq
        next_seq += 1
        if next_seq > 3:
            raise QueueClosedError("done")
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

    pipe = pipeline()
    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=InstantAckTransport(),
    ) as client:
        dispatcher = OutboxDispatcher(
            fix.outbox,
            client,
            generation_credential=fix.credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=SlowSecondFrameDetector(),
            pipeline=pipe,
            ppe_region_id=fix.bundle.regions[0].region_id,
            configurations=fix.store,
            outbox=fix.outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=0.01,
            evidence_publisher=fix.publisher,
            delivery_context_provider=fix.issue_context,
            tracked_capture=TrackedCapturePolicy(
                fix.credential,
                SITE,
                "b" * 64,
                5,
                2,
                2,
                100_000,
                continuity_policy=FrameContinuityPolicy(
                    max_source_sequence_gap=64, max_capture_gap=timedelta(seconds=2)
                ),
            ),
            confirm_tracked_before_capture=True,
            tracked_detect_ahead=True,
            tracked_detect_ahead_max_age_seconds=0.025,
            analysis_observer=lambda af: preview_sequences.append(af.frame.sequence_number),
        )
        result = await asyncio.wait_for(worker.run(), timeout=5.0)

    assert detected_sequences == [1, 2, 3]
    # seq 2 aged 65ms > 25ms despite instant ACK -> discarded cleanly before tracker/preview/outbox!
    assert delivered_sequences == ["1", "3"]
    assert preview_sequences == [1, 3]
    assert result.frames_processed == 2
    assert pipe._tracker._last_sequence == 3


@pytest.mark.anyio
async def test_stale_queued_frame_exceeding_max_age_is_discarded_before_tracker_mutation(
    tmp_path: Path,
):
    """A prefetched frame whose captured_at already aged past max_age in the queue
    must be discarded even if both detect() and ACK are near-instant."""
    fix = await _make_fixture(tmp_path)
    parts_by_frame: dict[str, list[dict]] = {}
    delivered_sequences: list[str] = []
    preview_sequences: list[int] = []

    class FastDetector:
        async def detect(self, source: FrameEnvelope):
            return fix.template.model_copy(
                update={
                    "camera_external_id": source.camera_external_id,
                    "sequence_number": source.sequence_number,
                    "captured_at": source.captured_at,
                    "detections": (fix.template.detections[0],),
                }
            )

    class FastTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            original = json.loads(request.content)["event"]
            delivered_sequences.append(original["framePartition"]["sequenceNumber"])
            return _combined_response(request, fix.context, fix.scope, parts_by_frame)

    next_seq = 0

    async def get_frame() -> FrameEnvelope:
        nonlocal next_seq
        next_seq += 1
        if next_seq > 3:
            raise QueueClosedError("done")
        if next_seq == 2:
            # Frame 2 already sat in queue for 350ms (> max_age=250ms, < 2s freshness).
            return fix.make_frame(2, captured_at=fix.clock() - timedelta(milliseconds=350))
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
        transport=FastTransport(),
    ) as client:
        dispatcher = OutboxDispatcher(
            fix.outbox,
            client,
            generation_credential=fix.credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=FastDetector(),
            pipeline=pipeline(),
            ppe_region_id=fix.bundle.regions[0].region_id,
            configurations=fix.store,
            outbox=fix.outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=0.01,
            evidence_publisher=fix.publisher,
            delivery_context_provider=fix.issue_context,
            tracked_capture=TrackedCapturePolicy(
                fix.credential,
                SITE,
                "b" * 64,
                5,
                2,
                2,
                100_000,
                continuity_policy=FrameContinuityPolicy(
                    max_source_sequence_gap=64, max_capture_gap=timedelta(seconds=2)
                ),
            ),
            confirm_tracked_before_capture=True,
            tracked_detect_ahead=True,
            tracked_detect_ahead_max_age_seconds=0.25,
            analysis_observer=lambda af: preview_sequences.append(af.frame.sequence_number),
        )
        result = await asyncio.wait_for(worker.run(), timeout=5.0)

    assert delivered_sequences == ["1", "3"]
    assert preview_sequences == [1, 3]
    assert result.frames_processed == 2


@pytest.mark.anyio
async def test_delayed_seal_over_500ms_custom_route_discards_and_preserves_ring_freshness(
    tmp_path: Path,
):
    """Focused UI raw exact-match retention is 500ms. Under a warm custom route >500ms (e.g. 550ms),
    prefetched seq 2 MUST be discarded before tracker/preview/outbox, and subsequent slow frames
    must stay serialized so every emitted overlay-metadata remains fresh (<150ms << 500ms ring)."""
    fix = await _make_fixture(tmp_path)
    parts_by_frame: dict[str, list[dict]] = {}
    delivered_sequences: list[str] = []
    detected_sequences: list[int] = []
    overlay_ages_ms: list[tuple[int, float]] = []

    class RealisticDetector:
        async def detect(self, source: FrameEnvelope):
            detected_sequences.append(source.sequence_number)
            await asyncio.sleep(0.03)
            return fix.template.model_copy(
                update={
                    "camera_external_id": source.camera_external_id,
                    "sequence_number": source.sequence_number,
                    "captured_at": source.captured_at,
                    "detections": (fix.template.detections[0],),
                }
            )

    class SlowCustomRouteTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(0.55)
            original = json.loads(request.content)["event"]
            delivered_sequences.append(original["framePartition"]["sequenceNumber"])
            return _combined_response(request, fix.context, fix.scope, parts_by_frame)

    next_seq = 0

    async def get_frame() -> FrameEnvelope:
        nonlocal next_seq
        next_seq += 1
        if next_seq > 4:
            raise QueueClosedError("done")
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

    def on_preview(af):
        age_ms = (fix.clock() - af.frame.captured_at).total_seconds() * 1000.0
        overlay_ages_ms.append((af.frame.sequence_number, age_ms))

    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=SlowCustomRouteTransport(),
    ) as client:
        dispatcher = OutboxDispatcher(
            fix.outbox,
            client,
            generation_credential=fix.credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=RealisticDetector(),
            pipeline=pipeline(),
            ppe_region_id=fix.bundle.regions[0].region_id,
            configurations=fix.store,
            outbox=fix.outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=0.02,
            evidence_publisher=fix.publisher,
            delivery_context_provider=fix.issue_context,
            tracked_capture=TrackedCapturePolicy(
                fix.credential,
                SITE,
                "b" * 64,
                5,
                2,
                2,
                100_000,
                continuity_policy=FrameContinuityPolicy(
                    max_source_sequence_gap=64, max_capture_gap=timedelta(seconds=2)
                ),
            ),
            confirm_tracked_before_capture=True,
            tracked_detect_ahead=True,
            # Production default 0.25s (< 500ms browser raw ring)
            analysis_observer=on_preview,
        )
        result = await asyncio.wait_for(worker.run(), timeout=8.0)

    # seq 2 was prefetched during slow 550ms deliver(1), exceeded 250ms budget, and was discarded.
    # seq 3 and seq 4 ran adaptively serialized (no wasted prefetch during slow deliver 3).
    assert detected_sequences == [1, 2, 3, 4]
    assert delivered_sequences == ["1", "3", "4"]
    assert result.frames_processed == 3
    # Every emitted overlay stayed well below the browser's 500ms retained raw-frame ring!
    assert [seq for seq, _ in overlay_ages_ms] == [1, 3, 4]
    assert all(age_ms < 250.0 for _, age_ms in overlay_ages_ms)


@pytest.mark.anyio
async def test_slow_delivery_discards_stale_prefetched_frame_and_adaptively_resumes(
    tmp_path: Path,
):
    fix = await _make_fixture(tmp_path)
    parts_by_frame: dict[str, list[dict]] = {}
    delivered_sequences: list[str] = []
    preview_sequences: list[int] = []
    detected_sequences: list[int] = []
    deliver_active = 0
    overlap_sequences: list[int] = []
    detect2_entered = asyncio.Event()
    deliver4_started = asyncio.Event()
    detect5_entered = asyncio.Event()
    overlap5_verified = asyncio.Event()

    class Detector:
        async def detect(self, source: FrameEnvelope):
            seq = source.sequence_number
            detected_sequences.append(seq)
            if seq == 2:
                detect2_entered.set()
            if seq == 5:
                await asyncio.wait_for(deliver4_started.wait(), timeout=2.0)
            if deliver_active > 0:
                overlap_sequences.append(seq)
            if seq == 5:
                detect5_entered.set()
                await asyncio.wait_for(overlap5_verified.wait(), timeout=2.0)
            else:
                await asyncio.sleep(0.025)
                if deliver_active > 0 and seq not in overlap_sequences:
                    overlap_sequences.append(seq)
            return fix.template.model_copy(
                update={
                    "camera_external_id": source.camera_external_id,
                    "sequence_number": source.sequence_number,
                    "captured_at": source.captured_at,
                    "detections": (fix.template.detections[0],),
                }
            )

    class SpikeThenFastTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            nonlocal deliver_active
            deliver_active += 1
            try:
                original = json.loads(request.content)["event"]
                seq = original["framePartition"]["sequenceNumber"]
                if seq == "1":
                    await asyncio.wait_for(detect2_entered.wait(), timeout=2.0)
                    await asyncio.sleep(0.30)
                elif seq == "4":
                    deliver4_started.set()
                    await asyncio.wait_for(detect5_entered.wait(), timeout=2.0)
                    overlap5_verified.set()
                delivered_sequences.append(seq)
                return _combined_response(request, fix.context, fix.scope, parts_by_frame)
            finally:
                deliver_active -= 1

    next_seq = 0

    async def get_frame() -> FrameEnvelope:
        nonlocal next_seq
        next_seq += 1
        if next_seq > 5:
            raise QueueClosedError("done")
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
        transport=SpikeThenFastTransport(),
    ) as client:
        dispatcher = OutboxDispatcher(
            fix.outbox,
            client,
            generation_credential=fix.credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=Detector(),
            pipeline=pipeline(),
            ppe_region_id=fix.bundle.regions[0].region_id,
            configurations=fix.store,
            outbox=fix.outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=0.01,
            evidence_publisher=fix.publisher,
            delivery_context_provider=fix.issue_context,
            tracked_capture=TrackedCapturePolicy(
                fix.credential,
                SITE,
                "b" * 64,
                5,
                2,
                2,
                100_000,
                continuity_policy=FrameContinuityPolicy(
                    max_source_sequence_gap=64, max_capture_gap=timedelta(seconds=2)
                ),
            ),
            confirm_tracked_before_capture=True,
            tracked_detect_ahead=True,
            tracked_detect_ahead_max_age_seconds=0.25,
            analysis_observer=lambda af: preview_sequences.append(af.frame.sequence_number),
        )
        result = await asyncio.wait_for(worker.run(), timeout=5.0)

    assert 2 in detected_sequences
    assert "2" not in delivered_sequences
    assert 2 not in preview_sequences
    assert delivered_sequences == ["1", "3", "4", "5"]
    assert preview_sequences == [1, 3, 4, 5]
    assert result.frames_processed == 4
    # After Frame 3 seals fast, Frame 4 deterministically overlaps Frame 5 via barriers.
    assert 5 in overlap_sequences
    head = await fix.outbox.read_tracked_predecessor(fix.scope, "5")
    assert head is not None and head.sequence_number == "5"


@pytest.mark.anyio
async def test_external_cancellation_mid_overlap_cancels_detect_ahead_and_stops_stream(
    tmp_path: Path,
):
    fix = await _make_fixture(tmp_path)
    deliver_started = asyncio.Event()
    detect2_started = asyncio.Event()
    detect2_cancelled = asyncio.Event()

    class BlockingFrame2Detector:
        async def detect(self, source: FrameEnvelope):
            if source.sequence_number == 2:
                detect2_started.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    detect2_cancelled.set()
                    raise
            return fix.template.model_copy(
                update={
                    "camera_external_id": source.camera_external_id,
                    "sequence_number": source.sequence_number,
                    "captured_at": source.captured_at,
                    "detections": (fix.template.detections[0],),
                }
            )

    class BlockingDeliverTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            deliver_started.set()
            await asyncio.Future()

    next_seq = 0

    async def get_frame() -> FrameEnvelope:
        nonlocal next_seq
        next_seq += 1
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
        transport=BlockingDeliverTransport(),
    ) as client:
        dispatcher = OutboxDispatcher(
            fix.outbox,
            client,
            generation_credential=fix.credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=BlockingFrame2Detector(),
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
            tracked_detect_ahead=True,
        )
        task = asyncio.create_task(worker.run())
        await asyncio.wait_for(deliver_started.wait(), timeout=2.0)
        await asyncio.wait_for(detect2_started.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2.0)

    assert detect2_cancelled.is_set()
    stream.stop.assert_awaited()


def test_runtime_settings_and_assembly_require_request_progress_for_detect_ahead(monkeypatch):
    monkeypatch.delenv("SMARTSITE_AI_TRACKED_FRAME_DETECT_AHEAD", raising=False)
    assert Settings(_env_file=None).tracked_frame_detect_ahead is False
    monkeypatch.setenv("SMARTSITE_AI_TRACKED_FRAME_DETECT_AHEAD", "true")
    assert Settings(_env_file=None).tracked_frame_detect_ahead is True

    with pytest.raises(CameraRuntimeError, match="request-driven progress"):
        assemble_sessions(
            (SimpleNamespace(),),  # type: ignore[arg-type]
            SimpleNamespace(),  # type: ignore[arg-type]
            backend_client_factory=lambda: SimpleNamespace(),  # type: ignore[arg-type]
            source_factory=lambda _cfg: SimpleNamespace(),  # type: ignore[arg-type]
            evidence_max_bytes=1024,
            delivery_interval_seconds=0.1,
            request_tracked_frame_progress=False,
            tracked_frame_detect_ahead=True,
        )


def test_operator_and_browser_child_env_allowlists_forward_detect_ahead(tmp_path: Path):
    from test_browser_worker_control import _configure as browser_configure
    from test_source_operator import _op, _operator_bundle

    from smartsite_ai.browser_worker_control import BrowserWorkerHostManager
    from smartsite_ai.tools.run_source_control import HostManifest

    op = _op()
    op_dir = tmp_path / "op"
    op_dir.mkdir()
    profile_path, _doc, op_env = _operator_bundle(op_dir)
    _app, driver = op.build_operator_app(
        profile_path,
        {
            **op_env,
            "SMARTSITE_AI_TRACKED_FRAME_REQUEST_PROGRESS": "true",
            "SMARTSITE_AI_TRACKED_FRAME_COMBINED_DELIVERY": "true",
            "SMARTSITE_AI_TRACKED_FRAME_DETECT_AHEAD": "true",
        },
    )
    assert driver.environment["SMARTSITE_AI_TRACKED_FRAME_DETECT_AHEAD"] == "true"

    browser_dir = tmp_path / "browser"
    profile_path_b, _doc_b, b_env = browser_configure(
        browser_dir,
        browser_ports=[62041],
        extra_env={
            "SMARTSITE_AI_TRACKED_FRAME_REQUEST_PROGRESS": "true",
            "SMARTSITE_AI_TRACKED_FRAME_COMBINED_DELIVERY": "true",
            "SMARTSITE_AI_TRACKED_FRAME_DETECT_AHEAD": "true",
        },
    )
    b_profile = op.load_operator_profile(profile_path_b)
    b_host = HostManifest.model_validate_json(b_profile.host_manifest.read_text(encoding="utf-8"))
    manager = BrowserWorkerHostManager(profile=b_profile, host=b_host, environ=b_env)
    assert manager._child_env["SMARTSITE_AI_TRACKED_FRAME_DETECT_AHEAD"] == "true"


@pytest.mark.anyio
async def test_paced_detect_ahead_overlaps_slow_deliveries_while_keeping_250ms_freshness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    # Model camera/delivery latency independently of CI disk and scheduler pauses.
    # Only the worker's clock reads change; asyncio scheduling/timeouts remain real.
    modeled_seconds = 0.0
    wall_origin = datetime.now(UTC)

    def clock() -> datetime:
        return wall_origin + timedelta(seconds=modeled_seconds)

    async def modeled_sleep(seconds: float) -> None:
        nonlocal modeled_seconds
        deadline = modeled_seconds + seconds
        await asyncio.sleep(seconds)
        modeled_seconds = max(modeled_seconds, deadline)

    monkeypatch.setattr(
        processing_worker_module,
        "asyncio",
        SimpleNamespace(
            **(
                vars(asyncio)
                | {"get_running_loop": lambda: SimpleNamespace(time=lambda: modeled_seconds)}
            )
        ),
    )
    fix = await _make_fixture(tmp_path, clock=clock)
    parts_by_frame: dict[str, list[dict]] = {}
    delivered_sequences: list[str] = []
    preview_sequences: list[int] = []
    preview_ages_seconds: list[tuple[int, float]] = []
    detected_sequences: list[int] = []
    active_detect_seqs: set[int] = set()
    active_deliver_seqs: set[int] = set()
    max_concurrent_detect = 0
    max_concurrent_deliver = 0
    max_unsealed_count = 0
    overlapped_pairs: list[tuple[int, int]] = []
    captured_monotonic: dict[int, float] = {}
    observed_start_delays: list[float] = []
    deliver_started = {seq: asyncio.Event() for seq in (3, 4, 5)}
    detect_entered = {seq: asyncio.Event() for seq in (2, 4, 5, 6)}
    overlap_verified = {seq: asyncio.Event() for seq in (3, 4, 5)}

    class RealisticDetector:
        async def detect(self, source: FrameEnvelope):
            nonlocal max_concurrent_detect
            seq = source.sequence_number
            detected_sequences.append(seq)
            if seq in (4, 5, 6):
                await asyncio.wait_for(deliver_started[seq - 1].wait(), timeout=2.0)
            active_detect_seqs.add(seq)
            max_concurrent_detect = max(max_concurrent_detect, len(active_detect_seqs))
            for deliver_seq in sorted(active_deliver_seqs):
                if (deliver_seq, seq) not in overlapped_pairs:
                    overlapped_pairs.append((deliver_seq, seq))
            if seq in detect_entered:
                detect_entered[seq].set()
            if seq in (4, 5, 6):
                await asyncio.wait_for(overlap_verified[seq - 1].wait(), timeout=2.0)
            try:
                await modeled_sleep(0.050)
                return fix.template.model_copy(
                    update={
                        "camera_external_id": source.camera_external_id,
                        "sequence_number": source.sequence_number,
                        "captured_at": source.captured_at,
                        "detections": (
                            fix.template.detections[0],
                            detection("no-hardhat", (0.40, 0.22, 0.48, 0.30)),
                        ),
                    }
                )
            finally:
                active_detect_seqs.discard(seq)

    class LiveLatencyCombinedTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            nonlocal max_concurrent_deliver, max_unsealed_count
            assert request.url.path == "/api/v1/integrations/ai/tracked-parts/deliver"
            original = json.loads(request.content)["event"]
            seq_str = original["framePartition"]["sequenceNumber"]
            seq_int = int(seq_str)
            active_deliver_seqs.add(seq_int)
            max_concurrent_deliver = max(max_concurrent_deliver, len(active_deliver_seqs))
            try:
                ready_items = await fix.outbox.ready_tracked_delivery_items(
                    fix.credential, limit=10
                )
                max_unsealed_count = max(max_unsealed_count, len(ready_items))
                if seq_int == 1:
                    await asyncio.wait_for(detect_entered[2].wait(), timeout=2.0)
                    await modeled_sleep(0.28)
                elif seq_int in (3, 4, 5):
                    deliver_started[seq_int].set()
                    await asyncio.wait_for(detect_entered[seq_int + 1].wait(), timeout=2.0)
                    ready_during = await fix.outbox.ready_tracked_delivery_items(
                        fix.credential, limit=10
                    )
                    max_unsealed_count = max(max_unsealed_count, len(ready_during))
                    overlap_verified[seq_int].set()
                    await modeled_sleep(0.075)
                delivered_sequences.append(seq_str)
                return _combined_response(request, fix.context, fix.scope, parts_by_frame)
            finally:
                active_deliver_seqs.discard(seq_int)

    next_seq = 0

    async def get_frame() -> FrameEnvelope:
        nonlocal next_seq
        next_seq += 1
        if next_seq > 6:
            raise QueueClosedError("done")
        captured_monotonic[next_seq] = modeled_seconds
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

    def on_preview(af):
        seq = af.frame.sequence_number
        preview_sequences.append(seq)
        preview_ages_seconds.append((seq, modeled_seconds - captured_monotonic[seq]))

    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=LiveLatencyCombinedTransport(),
    ) as client:
        dispatcher = OutboxDispatcher(
            fix.outbox,
            client,
            generation_credential=fix.credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=RealisticDetector(),
            pipeline=pipeline(),
            ppe_region_id=fix.bundle.regions[0].region_id,
            configurations=fix.store,
            outbox=fix.outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=0.05,
            evidence_publisher=fix.publisher,
            delivery_context_provider=fix.issue_context,
            tracked_capture=TrackedCapturePolicy(
                fix.credential,
                SITE,
                "b" * 64,
                5,
                2,
                2,
                100_000,
                continuity_policy=FrameContinuityPolicy(
                    max_source_sequence_gap=64, max_capture_gap=timedelta(seconds=2)
                ),
            ),
            confirm_tracked_before_capture=True,
            tracked_detect_ahead=True,
            analysis_observer=on_preview,
        )
        orig_detect_ahead_one = worker._detect_ahead_one

        async def traced_detect_ahead_one(
            *,
            start_delay_seconds: float = 0.0,
            wake_event: asyncio.Event | None = None,
        ):
            nonlocal modeled_seconds
            observed_start_delays.append(start_delay_seconds)
            modeled_seconds += start_delay_seconds
            return await orig_detect_ahead_one(
                start_delay_seconds=start_delay_seconds,
                wake_event=wake_event,
            )

        worker._detect_ahead_one = traced_detect_ahead_one
        result = await asyncio.wait_for(worker.run(), timeout=8.0)

    assert 2 in detected_sequences
    assert "2" not in delivered_sequences
    assert 2 not in preview_sequences
    assert delivered_sequences == ["1", "3", "4", "5", "6"]
    assert preview_sequences == [1, 3, 4, 5, 6]
    assert result.frames_processed == 5
    assert observed_start_delays[0] == 0.0
    assert len(observed_start_delays) >= 4
    assert all(delay > 0.15 for delay in observed_start_delays[1:4])
    assert (3, 4) in overlapped_pairs
    assert (4, 5) in overlapped_pairs
    assert (5, 6) in overlapped_pairs
    assert max_concurrent_detect == 1
    assert max_concurrent_deliver == 1
    assert max_unsealed_count == 1
    assert all(age < 0.25 for _, age in preview_ages_seconds)
    head = await fix.outbox.read_tracked_predecessor(fix.scope, "6")
    assert head is not None and head.sequence_number == "6"


@pytest.mark.anyio
async def test_paced_detect_ahead_wakes_immediately_when_delivery_speeds_up_without_wasted_sleep(
    tmp_path: Path,
):
    fix = await _make_fixture(tmp_path)
    parts_by_frame: dict[str, list[dict]] = {}
    delivered_sequences: list[str] = []
    preview_sequences: list[int] = []
    active_deliver_seqs: set[int] = set()
    overlapped_pairs: list[tuple[int, int]] = []
    detect_start_ts: dict[int, float] = {}
    deliver_end_ts: dict[int, float] = {}
    observed_start_delays: list[float] = []
    deliver_started = {3: asyncio.Event(), 5: asyncio.Event()}
    detect_entered = {k: asyncio.Event() for k in (2, 4, 6)}
    overlap_verified = {3: asyncio.Event(), 5: asyncio.Event()}

    class FastDetector:
        async def detect(self, source: FrameEnvelope):
            seq = source.sequence_number
            if seq in (4, 6):
                await asyncio.wait_for(deliver_started[seq - 1].wait(), timeout=2.0)
            detect_start_ts[seq] = asyncio.get_running_loop().time()
            for deliver_seq in sorted(active_deliver_seqs):
                if (deliver_seq, seq) not in overlapped_pairs:
                    overlapped_pairs.append((deliver_seq, seq))
            if seq in detect_entered:
                detect_entered[seq].set()
            if seq in (4, 6):
                await asyncio.wait_for(overlap_verified[seq - 1].wait(), timeout=2.0)
            await asyncio.sleep(0.025)
            return fix.template.model_copy(
                update={
                    "camera_external_id": source.camera_external_id,
                    "sequence_number": source.sequence_number,
                    "captured_at": source.captured_at,
                    "detections": (
                        fix.template.detections[0],
                        detection("no-hardhat", (0.40, 0.22, 0.48, 0.30)),
                    ),
                }
            )

    class SpeedupTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            original = json.loads(request.content)["event"]
            seq_str = original["framePartition"]["sequenceNumber"]
            seq_int = int(seq_str)
            active_deliver_seqs.add(seq_int)
            try:
                if seq_int == 1:
                    await asyncio.wait_for(detect_entered[2].wait(), timeout=2.0)
                    await asyncio.sleep(0.45)
                elif seq_int == 3:
                    deliver_started[3].set()
                    await asyncio.wait_for(detect_entered[4].wait(), timeout=2.0)
                    overlap_verified[3].set()
                    await asyncio.sleep(0.05)
                elif seq_int == 4:
                    await asyncio.sleep(0.01)
                elif seq_int == 5:
                    deliver_started[5].set()
                    await asyncio.wait_for(detect_entered[6].wait(), timeout=2.0)
                    overlap_verified[5].set()
                delivered_sequences.append(seq_str)
                return _combined_response(request, fix.context, fix.scope, parts_by_frame)
            finally:
                deliver_end_ts[seq_int] = asyncio.get_running_loop().time()
                active_deliver_seqs.discard(seq_int)

    next_seq = 0

    async def get_frame() -> FrameEnvelope:
        nonlocal next_seq
        next_seq += 1
        if next_seq > 6:
            raise QueueClosedError("done")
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
        transport=SpeedupTransport(),
    ) as client:
        dispatcher = OutboxDispatcher(
            fix.outbox,
            client,
            generation_credential=fix.credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=FastDetector(),
            pipeline=pipeline(),
            ppe_region_id=fix.bundle.regions[0].region_id,
            configurations=fix.store,
            outbox=fix.outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=0.05,
            evidence_publisher=fix.publisher,
            delivery_context_provider=fix.issue_context,
            tracked_capture=TrackedCapturePolicy(
                fix.credential,
                SITE,
                "b" * 64,
                5,
                2,
                2,
                100_000,
                continuity_policy=FrameContinuityPolicy(
                    max_source_sequence_gap=64, max_capture_gap=timedelta(seconds=2)
                ),
            ),
            confirm_tracked_before_capture=True,
            tracked_detect_ahead=True,
            analysis_observer=lambda af: preview_sequences.append(af.frame.sequence_number),
        )
        orig_detect_ahead_one = worker._detect_ahead_one

        async def traced_detect_ahead_one(
            *,
            start_delay_seconds: float = 0.0,
            wake_event: asyncio.Event | None = None,
        ):
            observed_start_delays.append(start_delay_seconds)
            return await orig_detect_ahead_one(
                start_delay_seconds=start_delay_seconds,
                wake_event=wake_event,
            )

        worker._detect_ahead_one = traced_detect_ahead_one
        result = await asyncio.wait_for(worker.run(), timeout=8.0)

    assert delivered_sequences == ["1", "3", "4", "5", "6"]
    assert preview_sequences == [1, 3, 4, 5, 6]
    assert result.frames_processed == 5
    # Frame 4 paced behind 450ms delivery and deterministically overlapped Frame 3.
    assert observed_start_delays[0] == 0.0
    assert observed_start_delays[1] > 0.30
    assert observed_start_delays[2] > 0.30
    assert (3, 4) in overlapped_pairs
    # Frame 5 was launched with >300ms delay, yet woke immediately after deliver(4).
    assert detect_start_ts[5] >= deliver_end_ts[4]
    assert (detect_start_ts[5] - deliver_end_ts[4]) < 0.15
    # After confirm_estimate drops to ~10ms, Frame 6 immediately overlaps Frame 5 with zero delay.
    assert observed_start_delays[3] == 0.0
    assert (5, 6) in overlapped_pairs


@pytest.mark.anyio
async def test_paced_detect_ahead_still_discards_unexpected_spike_past_max_age_without_mutation(
    tmp_path: Path,
):
    fix = await _make_fixture(tmp_path)
    parts_by_frame: dict[str, list[dict]] = {}
    delivered_sequences: list[str] = []
    preview_sequences: list[int] = []
    detected_sequences: list[int] = []
    active_deliver_seqs: set[int] = set()
    overlapped_pairs: list[tuple[int, int]] = []
    deliver_started = {3: asyncio.Event(), 4: asyncio.Event()}
    detect_entered = {k: asyncio.Event() for k in (2, 4, 5)}
    overlap_verified = {3: asyncio.Event(), 4: asyncio.Event()}

    class SpikeDetector:
        async def detect(self, source: FrameEnvelope):
            seq = source.sequence_number
            detected_sequences.append(seq)
            if seq in (4, 5):
                await asyncio.wait_for(deliver_started[seq - 1].wait(), timeout=2.0)
            for deliver_seq in sorted(active_deliver_seqs):
                if (deliver_seq, seq) not in overlapped_pairs:
                    overlapped_pairs.append((deliver_seq, seq))
            if seq in detect_entered:
                detect_entered[seq].set()
            if seq in (4, 5):
                await asyncio.wait_for(overlap_verified[seq - 1].wait(), timeout=2.0)
            await asyncio.sleep(0.050)
            return fix.template.model_copy(
                update={
                    "camera_external_id": source.camera_external_id,
                    "sequence_number": source.sequence_number,
                    "captured_at": source.captured_at,
                    "detections": (
                        fix.template.detections[0],
                        detection("no-hardhat", (0.40, 0.22, 0.48, 0.30)),
                    ),
                }
            )

    class MidstreamSpikeTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            original = json.loads(request.content)["event"]
            seq_str = original["framePartition"]["sequenceNumber"]
            seq_int = int(seq_str)
            active_deliver_seqs.add(seq_int)
            try:
                if seq_int == 1:
                    await asyncio.wait_for(detect_entered[2].wait(), timeout=2.0)
                    await asyncio.sleep(0.28)
                elif seq_int == 3:
                    deliver_started[3].set()
                    await asyncio.wait_for(detect_entered[4].wait(), timeout=2.0)
                    overlap_verified[3].set()
                    await asyncio.sleep(0.06)
                elif seq_int == 4:
                    deliver_started[4].set()
                    await asyncio.wait_for(detect_entered[5].wait(), timeout=2.0)
                    overlap_verified[4].set()
                    await asyncio.sleep(0.28)
                delivered_sequences.append(seq_str)
                return _combined_response(request, fix.context, fix.scope, parts_by_frame)
            finally:
                active_deliver_seqs.discard(seq_int)

    next_seq = 0

    async def get_frame() -> FrameEnvelope:
        nonlocal next_seq
        next_seq += 1
        if next_seq > 6:
            raise QueueClosedError("done")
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

    pipe = pipeline()
    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=MidstreamSpikeTransport(),
    ) as client:
        dispatcher = OutboxDispatcher(
            fix.outbox,
            client,
            generation_credential=fix.credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=SpikeDetector(),
            pipeline=pipe,
            ppe_region_id=fix.bundle.regions[0].region_id,
            configurations=fix.store,
            outbox=fix.outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=0.05,
            evidence_publisher=fix.publisher,
            delivery_context_provider=fix.issue_context,
            tracked_capture=TrackedCapturePolicy(
                fix.credential,
                SITE,
                "b" * 64,
                5,
                2,
                2,
                100_000,
                continuity_policy=FrameContinuityPolicy(
                    max_source_sequence_gap=64, max_capture_gap=timedelta(seconds=2)
                ),
            ),
            confirm_tracked_before_capture=True,
            tracked_detect_ahead=True,
            analysis_observer=lambda af: preview_sequences.append(af.frame.sequence_number),
        )
        result = await asyncio.wait_for(worker.run(), timeout=8.0)

    assert (3, 4) in overlapped_pairs
    assert 5 in detected_sequences
    assert "5" not in delivered_sequences
    assert 5 not in preview_sequences
    assert delivered_sequences == ["1", "3", "4", "6"]
    assert preview_sequences == [1, 3, 4, 6]
    assert result.frames_processed == 4
    assert pipe._tracker._last_sequence == 6
    head = await fix.outbox.read_tracked_predecessor(fix.scope, "6")
    assert head is not None and head.sequence_number == "6"


@pytest.mark.anyio
async def test_wait_tracked_confirmation_avoids_sleep_when_empty_delivery_cycle_raced_staging(
    tmp_path: Path,
):
    fix = await _make_fixture(tmp_path)
    parts_by_frame: dict[str, list[dict]] = {}
    delivered_sequences: list[str] = []
    empty_cycle_scanned = asyncio.Event()
    staged_and_confirm_waiting = asyncio.Event()
    confirm_waiting = asyncio.Event()
    orig_ready = fix.outbox.ready_tracked_delivery_items
    ready_calls = 0

    async def gated_ready_tracked_delivery_items(credential, *, limit=32):
        nonlocal ready_calls
        ready_calls += 1
        items = await orig_ready(credential, limit=limit)
        if ready_calls == 1:
            assert items == ()
            empty_cycle_scanned.set()
            await staged_and_confirm_waiting.wait()
        return items

    fix.outbox.ready_tracked_delivery_items = gated_ready_tracked_delivery_items

    class FastDetector:
        async def detect(self, source: FrameEnvelope):
            return fix.template.model_copy(
                update={
                    "camera_external_id": source.camera_external_id,
                    "sequence_number": source.sequence_number,
                    "captured_at": source.captured_at,
                    "detections": (
                        fix.template.detections[0],
                        detection("no-hardhat", (0.40, 0.22, 0.48, 0.30)),
                    ),
                }
            )

    class ImmediateTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            original = json.loads(request.content)["event"]
            delivered_sequences.append(original["framePartition"]["sequenceNumber"])
            return _combined_response(request, fix.context, fix.scope, parts_by_frame)

    stream = SimpleNamespace(
        config=SimpleNamespace(
            is_live=True,
            camera_external_id=fix.bundle.camera_external_id,
            stream_id=fix.template.stream_id,
        ),
        start=AsyncMock(),
        stop=AsyncMock(),
        get_frame=AsyncMock(side_effect=QueueClosedError("unused")),
        snapshot=lambda: SimpleNamespace(state=StreamState.STOPPED),
    )

    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=ImmediateTransport(),
    ) as client:
        dispatcher = OutboxDispatcher(
            fix.outbox,
            client,
            generation_credential=fix.credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        orig_wait = dispatcher._tracked_cycle_done.wait

        async def wrapped_cycle_wait():
            confirm_waiting.set()
            return await orig_wait()

        dispatcher._tracked_cycle_done.wait = wrapped_cycle_wait
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=FastDetector(),
            pipeline=pipeline(),
            ppe_region_id=fix.bundle.regions[0].region_id,
            configurations=fix.store,
            outbox=fix.outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=2.0,
            evidence_publisher=fix.publisher,
            delivery_context_provider=fix.issue_context,
            tracked_capture=TrackedCapturePolicy(fix.credential, SITE, "b" * 64, 5, 2, 2, 100_000),
            confirm_tracked_before_capture=True,
            tracked_detect_ahead=True,
        )

        empty_cycle_task = asyncio.create_task(dispatcher.drain_once())
        await asyncio.wait_for(empty_cycle_scanned.wait(), timeout=1.0)
        await worker._process_frame(fix.make_frame(1))
        assert await fix.outbox.has_pending_tracked_frame(fix.credential)

        confirm_task = asyncio.create_task(worker._wait_tracked_confirmation(fix.credential))
        await asyncio.wait_for(confirm_waiting.wait(), timeout=1.0)
        staged_and_confirm_waiting.set()

        await asyncio.wait_for(empty_cycle_task, timeout=1.0)
        await asyncio.wait_for(confirm_task, timeout=0.5)

    assert delivered_sequences == ["1"]
    assert not await fix.outbox.has_pending_tracked_frame(fix.credential)


@pytest.mark.anyio
async def test_failure_and_cancellation_during_paced_delay_never_fetch_or_detect(tmp_path: Path):
    async def run_case(*, mode: str, subdir: str):
        fix = await _make_fixture(tmp_path / subdir)
        parts_by_frame: dict[str, list[dict]] = {}
        fetched_sequences: list[int] = []
        detected_sequences: list[int] = []
        observed_wake_events: list[asyncio.Event] = []
        detect2_entered = asyncio.Event()
        delay_suspended = asyncio.Event()
        ready_to_cancel = asyncio.Event()
        never_finish = asyncio.Event()

        class Detector:
            async def detect(self, source: FrameEnvelope):
                detected_sequences.append(source.sequence_number)
                if source.sequence_number == 2:
                    detect2_entered.set()
                await asyncio.sleep(0.025)
                return fix.template.model_copy(
                    update={
                        "camera_external_id": source.camera_external_id,
                        "sequence_number": source.sequence_number,
                        "captured_at": source.captured_at,
                        "detections": (
                            fix.template.detections[0],
                            detection("no-hardhat", (0.40, 0.22, 0.48, 0.30)),
                        ),
                    }
                )

        class FailureOrHangTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                original = json.loads(request.content)["event"]
                seq_int = int(original["framePartition"]["sequenceNumber"])
                if seq_int == 1:
                    await asyncio.wait_for(detect2_entered.wait(), timeout=2.0)
                    await asyncio.sleep(0.30)
                    return _combined_response(request, fix.context, fix.scope, parts_by_frame)
                await asyncio.wait_for(delay_suspended.wait(), timeout=2.0)
                if mode == "review_only":
                    return _combined_response(
                        request, fix.context, fix.scope, parts_by_frame, force_status="REVIEW_ONLY"
                    )
                ready_to_cancel.set()
                await never_finish.wait()
                raise AssertionError("unreachable")

        next_seq = 0

        async def get_frame() -> FrameEnvelope:
            nonlocal next_seq
            next_seq += 1
            if next_seq > 5:
                raise QueueClosedError("done")
            fetched_sequences.append(next_seq)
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
            transport=FailureOrHangTransport(),
        ) as client:
            dispatcher = OutboxDispatcher(
                fix.outbox,
                client,
                generation_credential=fix.credential,
                tracked_batch_limit=2,
                request_tracked_frame_progress=True,
                combined_tracked_delivery=True,
            )
            worker = HeadlessCameraProcessingWorker(
                stream=stream,
                detector=Detector(),
                pipeline=pipeline(),
                ppe_region_id=fix.bundle.regions[0].region_id,
                configurations=fix.store,
                outbox=fix.outbox,
                dispatcher=dispatcher,
                delivery_interval_seconds=0.05,
                evidence_publisher=fix.publisher,
                delivery_context_provider=fix.issue_context,
                tracked_capture=TrackedCapturePolicy(
                    fix.credential,
                    SITE,
                    "b" * 64,
                    5,
                    2,
                    2,
                    100_000,
                    continuity_policy=FrameContinuityPolicy(
                        max_source_sequence_gap=64, max_capture_gap=timedelta(seconds=2)
                    ),
                ),
                confirm_tracked_before_capture=True,
                tracked_detect_ahead=True,
            )
            orig_detect_ahead_one = worker._detect_ahead_one

            async def monitored_detect_ahead_one(
                *,
                start_delay_seconds: float = 0.0,
                wake_event: asyncio.Event | None = None,
            ):
                if wake_event is not None and start_delay_seconds > 0.15:
                    observed_wake_events.append(wake_event)
                    orig_wait = wake_event.wait

                    async def signal_wait():
                        delay_suspended.set()
                        return await orig_wait()

                    wake_event.wait = signal_wait  # type: ignore[method-assign]
                return await orig_detect_ahead_one(
                    start_delay_seconds=start_delay_seconds,
                    wake_event=wake_event,
                )

            worker._detect_ahead_one = monitored_detect_ahead_one

            if mode == "review_only":
                with pytest.raises(OutboxDeliveryBlocked):
                    await asyncio.wait_for(worker.run(), timeout=5.0)
            else:
                worker_task = asyncio.create_task(worker.run())
                await asyncio.wait_for(ready_to_cancel.wait(), timeout=5.0)
                worker_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await worker_task

        assert delay_suspended.is_set()
        assert len(observed_wake_events) == 1
        assert not observed_wake_events[0].is_set()
        assert fetched_sequences == [1, 2, 3]
        assert detected_sequences == [1, 2, 3]

    await run_case(mode="review_only", subdir="review-only")
    await run_case(mode="cancel", subdir="cancel")


@pytest.mark.anyio
async def test_non_enqueued_frame_preserves_confirm_estimate_for_subsequent_pacing(
    tmp_path: Path,
):
    fix = await _make_fixture(tmp_path)
    parts_by_frame: dict[str, list[dict]] = {}
    delivered_sequences: list[str] = []
    observed_start_delays: list[float] = []
    detect2_entered = asyncio.Event()
    deliver4_started = asyncio.Event()
    detect5_entered = asyncio.Event()
    overlap5_verified = asyncio.Event()

    async def conditional_issue_context(bundle, frame, kind):
        if frame.sequence_number == 3:
            return None
        return await fix.issue_context(bundle, frame, kind)

    class Detector:
        async def detect(self, source: FrameEnvelope):
            seq = source.sequence_number
            if seq == 2:
                detect2_entered.set()
            elif seq == 5:
                await asyncio.wait_for(deliver4_started.wait(), timeout=2.0)
                detect5_entered.set()
                await asyncio.wait_for(overlap5_verified.wait(), timeout=2.0)
            await asyncio.sleep(0.025)
            return fix.template.model_copy(
                update={
                    "camera_external_id": source.camera_external_id,
                    "sequence_number": source.sequence_number,
                    "captured_at": source.captured_at,
                    "detections": (
                        fix.template.detections[0],
                        detection("no-hardhat", (0.40, 0.22, 0.48, 0.30)),
                    ),
                }
            )

    class PacingTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            original = json.loads(request.content)["event"]
            seq_str = original["framePartition"]["sequenceNumber"]
            seq_int = int(seq_str)
            if seq_int == 1:
                await asyncio.wait_for(detect2_entered.wait(), timeout=2.0)
                await asyncio.sleep(0.30)
            elif seq_int == 4:
                deliver4_started.set()
                await asyncio.wait_for(detect5_entered.wait(), timeout=2.0)
                overlap5_verified.set()
                await asyncio.sleep(0.05)
            delivered_sequences.append(seq_str)
            return _combined_response(request, fix.context, fix.scope, parts_by_frame)

    next_seq = 0

    async def get_frame() -> FrameEnvelope:
        nonlocal next_seq
        next_seq += 1
        if next_seq > 5:
            raise QueueClosedError("done")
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
        transport=PacingTransport(),
    ) as client:
        dispatcher = OutboxDispatcher(
            fix.outbox,
            client,
            generation_credential=fix.credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=Detector(),
            pipeline=pipeline(),
            ppe_region_id=fix.bundle.regions[0].region_id,
            configurations=fix.store,
            outbox=fix.outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=0.05,
            evidence_publisher=fix.publisher,
            delivery_context_provider=conditional_issue_context,
            tracked_capture=TrackedCapturePolicy(
                fix.credential,
                SITE,
                "b" * 64,
                5,
                2,
                2,
                100_000,
                continuity_policy=FrameContinuityPolicy(
                    max_source_sequence_gap=64, max_capture_gap=timedelta(seconds=2)
                ),
            ),
            confirm_tracked_before_capture=True,
            tracked_detect_ahead=True,
        )
        orig_detect_ahead_one = worker._detect_ahead_one

        async def traced_detect_ahead_one(
            *,
            start_delay_seconds: float = 0.0,
            wake_event: asyncio.Event | None = None,
        ):
            observed_start_delays.append(start_delay_seconds)
            return await orig_detect_ahead_one(
                start_delay_seconds=start_delay_seconds,
                wake_event=wake_event,
            )

        worker._detect_ahead_one = traced_detect_ahead_one
        result = await asyncio.wait_for(worker.run(), timeout=8.0)

    assert delivered_sequences == ["1", "4", "5"]
    assert result.frames_processed == 4
    # Frame 3 was discarded (context=None), so Frame 5 kept Frame 1's >300ms estimate.
    assert observed_start_delays[0] == 0.0
    assert observed_start_delays[1] > 0.15


@pytest.mark.anyio
async def test_outbox_tracked_cycle_handoff_respects_429_backoff_and_503_or_stored_only(
    tmp_path: Path,
):
    async def setup_one(subdir: str, transport: httpx.AsyncBaseTransport):
        fix = await _make_fixture(tmp_path / subdir)
        client = BackendClient(
            "https://backend.example",
            "synthetic-service",
            transport=transport,
        )
        dispatcher = OutboxDispatcher(
            fix.outbox,
            client,
            generation_credential=fix.credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )

        class StaticDetector:
            async def detect(self, source: FrameEnvelope):
                return fix.template.model_copy(
                    update={
                        "camera_external_id": source.camera_external_id,
                        "sequence_number": source.sequence_number,
                        "captured_at": source.captured_at,
                        "detections": (
                            fix.template.detections[0],
                            detection("no-hardhat", (0.40, 0.22, 0.48, 0.30)),
                        ),
                    }
                )

        stream = SimpleNamespace(
            config=SimpleNamespace(
                is_live=True,
                camera_external_id=fix.bundle.camera_external_id,
                stream_id=fix.template.stream_id,
            ),
            start=AsyncMock(),
            stop=AsyncMock(),
            get_frame=AsyncMock(side_effect=QueueClosedError("unused")),
            snapshot=lambda: SimpleNamespace(state=StreamState.STOPPED),
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=StaticDetector(),
            pipeline=pipeline(),
            ppe_region_id=fix.bundle.regions[0].region_id,
            configurations=fix.store,
            outbox=fix.outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=2.0,
            evidence_publisher=fix.publisher,
            delivery_context_provider=fix.issue_context,
            tracked_capture=TrackedCapturePolicy(fix.credential, SITE, "b" * 64, 5, 2, 2, 100_000),
            confirm_tracked_before_capture=True,
            tracked_detect_ahead=True,
        )
        await worker._process_frame(fix.make_frame(1))
        assert await fix.outbox.has_pending_tracked_frame(fix.credential)
        return fix, client, dispatcher

    # Sub-case A: 429 Retry-After backoff prevents waiter re-entry and subsequent bypass.
    req_429_entered = asyncio.Event()
    allow_429 = asyncio.Event()
    waiter_429_blocked = asyncio.Event()
    requests_429 = 0

    class RateLimitedTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            nonlocal requests_429
            requests_429 += 1
            req_429_entered.set()
            await asyncio.wait_for(allow_429.wait(), timeout=2.0)
            return httpx.Response(429, headers={"Retry-After": "30"})

    _fix_429, client_429, disp_429 = await setup_one("rate-429", RateLimitedTransport())
    async with client_429:
        orig_wait_429 = disp_429._tracked_cycle_done.wait

        async def wrapped_wait_429():
            waiter_429_blocked.set()
            return await orig_wait_429()

        disp_429._tracked_cycle_done.wait = wrapped_wait_429  # type: ignore[method-assign]
        t_a = asyncio.create_task(disp_429.drain_once())
        await asyncio.wait_for(req_429_entered.wait(), timeout=2.0)
        t_b = asyncio.create_task(disp_429.drain_once())
        await asyncio.wait_for(waiter_429_blocked.wait(), timeout=2.0)
        allow_429.set()
        await asyncio.wait_for(asyncio.gather(t_a, t_b), timeout=2.0)
        await asyncio.wait_for(disp_429.drain_once(), timeout=2.0)
    assert requests_429 == 1
    assert disp_429._last_tracked_cycle_worked is True

    # Sub-case B: HTTP 503 marks cycle worked=True so concurrent waiter does not re-enter.
    req_503_entered = asyncio.Event()
    allow_503 = asyncio.Event()
    waiter_503_blocked = asyncio.Event()
    requests_503 = 0

    class Transient503Transport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            nonlocal requests_503
            requests_503 += 1
            req_503_entered.set()
            await asyncio.wait_for(allow_503.wait(), timeout=2.0)
            return httpx.Response(503)

    _fix_503, client_503, disp_503 = await setup_one("err-503", Transient503Transport())
    async with client_503:
        orig_wait_503 = disp_503._tracked_cycle_done.wait

        async def wrapped_wait_503():
            waiter_503_blocked.set()
            return await orig_wait_503()

        disp_503._tracked_cycle_done.wait = wrapped_wait_503  # type: ignore[method-assign]
        t_a = asyncio.create_task(disp_503.drain_once())
        await asyncio.wait_for(req_503_entered.wait(), timeout=2.0)
        t_b = asyncio.create_task(disp_503.drain_once())
        await asyncio.wait_for(waiter_503_blocked.wait(), timeout=2.0)
        allow_503.set()
        await asyncio.wait_for(asyncio.gather(t_a, t_b), timeout=2.0)
    assert requests_503 == 1
    assert disp_503._last_tracked_cycle_worked is True

    # Sub-case C: stored_only pending during deliver/poll marks worked=True (no re-entry).
    deliver_entered = asyncio.Event()
    allow_deliver = asyncio.Event()
    waiter_stored_blocked = asyncio.Event()
    stored_probe_entered = asyncio.Event()
    allow_stored_probe = asyncio.Event()
    waiter_probe_blocked = asyncio.Event()
    parts_stored: dict[str, list[dict]] = {}
    counts_stored = {"deliver": 0, "process": 0, "result": 0}

    class StoredOnlyPendingTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/api/v1/integrations/ai/tracked-parts/deliver":
                counts_stored["deliver"] += 1
                deliver_entered.set()
                await asyncio.wait_for(allow_deliver.wait(), timeout=2.0)
                return _combined_response(
                    request,
                    fix_stored.context,
                    fix_stored.scope,
                    parts_stored,
                    force_status="PENDING",
                )
            if path.endswith("/process"):
                counts_stored["process"] += 1
                return httpx.Response(204)
            if path.endswith("/result"):
                counts_stored["result"] += 1
                return httpx.Response(404)
            raise AssertionError(f"unexpected route {path}")

    fix_stored, client_stored, disp_stored = await setup_one(
        "stored-only", StoredOnlyPendingTransport()
    )
    async with client_stored:
        orig_wait_stored = disp_stored._tracked_cycle_done.wait

        async def wrapped_wait_stored():
            waiter_stored_blocked.set()
            return await orig_wait_stored()

        disp_stored._tracked_cycle_done.wait = wrapped_wait_stored  # type: ignore[method-assign]
        t_a = asyncio.create_task(disp_stored.drain_once())
        await asyncio.wait_for(deliver_entered.wait(), timeout=2.0)
        t_b = asyncio.create_task(disp_stored.drain_once())
        await asyncio.wait_for(waiter_stored_blocked.wait(), timeout=2.0)
        allow_deliver.set()
        await asyncio.wait_for(asyncio.gather(t_a, t_b), timeout=2.0)
        assert counts_stored == {"deliver": 1, "process": 0, "result": 0}
        assert disp_stored._last_tracked_cycle_worked is True

        # Second cycle hits early `stored_only=True` return; concurrent waiter must not re-enter.
        orig_has_pending = fix_stored.outbox.has_pending_tracked_frame
        probe_calls = 0

        async def paused_has_pending(credential, *, stored_only: bool = False):
            nonlocal probe_calls
            res = await orig_has_pending(credential, stored_only=stored_only)
            if stored_only:
                probe_calls += 1
                if probe_calls == 1:
                    stored_probe_entered.set()
                    await asyncio.wait_for(allow_stored_probe.wait(), timeout=2.0)
            return res

        async def wrapped_wait_probe():
            waiter_probe_blocked.set()
            return await orig_wait_stored()

        fix_stored.outbox.has_pending_tracked_frame = paused_has_pending  # type: ignore[method-assign]
        disp_stored._tracked_cycle_done.wait = wrapped_wait_probe  # type: ignore[method-assign]
        t_c = asyncio.create_task(disp_stored.drain_once())
        await asyncio.wait_for(stored_probe_entered.wait(), timeout=2.0)
        t_d = asyncio.create_task(disp_stored.drain_once())
        await asyncio.wait_for(waiter_probe_blocked.wait(), timeout=2.0)
        allow_stored_probe.set()
        await asyncio.wait_for(asyncio.gather(t_c, t_d), timeout=2.0)
        fix_stored.outbox.has_pending_tracked_frame = orig_has_pending  # type: ignore[method-assign]

    assert probe_calls == 1
    assert counts_stored == {"deliver": 1, "process": 0, "result": 0}
    assert disp_stored._last_tracked_cycle_worked is True
    assert await fix_stored.outbox.has_pending_tracked_frame(
        fix_stored.credential, stored_only=True
    )
