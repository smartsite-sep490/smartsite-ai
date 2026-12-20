from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import FastAPI
from pydantic import SecretStr
from test_camera_media_observer import encoded, until
from test_policy_configuration_bundle import content as policy_content
from test_policy_configuration_bundle import packet as policy_packet

from smartsite_ai.camera_media_api import camera_media_router
from smartsite_ai.core.region_configuration_store import RegionConfigurationStore
from smartsite_ai.domain.policy_configuration_bundle import CameraPolicyConfigurationBundle
from smartsite_ai.evidence.local_publisher import LocalEvidencePublisher
from smartsite_ai.inference.models import (
    DetectionBatch,
    NormalizedBoundingBox,
    NormalizedDetection,
)
from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.ingestion.queue import PreviewFrameQueue
from smartsite_ai.ingestion.status import StreamState
from smartsite_ai.integrations.backend_client import BackendClient
from smartsite_ai.integrations.outbox import OutboxDispatcher, SqliteEventOutbox
from smartsite_ai.pipelines import Mf05Mf06Pipeline, PpePipeline, RestrictedZonePipeline
from smartsite_ai.pipelines.analysis_frame import AnalysisFrame
from smartsite_ai.pipelines.observation_frame import ObservationFrame
from smartsite_ai.pipelines.ppe_temporal import TemporalPpeCandidateGate
from smartsite_ai.processing_worker import HeadlessCameraProcessingWorker, TrackedCapturePolicy
from smartsite_ai.runtime.analysis_preview import (
    AnalysisPreviewObserver,
    encode_analysis_frame,
    encode_overlay_metadata,
)
from smartsite_ai.runtime.media_preview import CameraPreviewObserver
from smartsite_ai.runtime.supervisor import (
    CameraSession,
    RuntimePlan,
    execute_runtime,
    exit_code,
    report_payload,
)
from smartsite_ai.tools.source_operator import _sanitize_runtime_outcome
from smartsite_ai.tracking import IoUPersonTracker
from smartsite_ai.tracking.continuity import FrameContinuityPolicy

PPE_REGION_ID = "00000000-0000-4000-8000-000000000002"
ZONE_REGION_ID = "22222222-2222-4222-8222-222222222222"
SITE_ID = "00000000-0000-4000-8000-000000000077"
SESSION_ID = UUID("00000000-0000-4000-8000-000000000042")
BASE_TIME = datetime(2026, 12, 4, 14, 13, 24, tzinfo=UTC)


def _outside_polygon_bundle() -> CameraPolicyConfigurationBundle:
    value = policy_content()
    value["cameraPpePolicy"] = {
        "mode": "DISABLED",
        "reason": "Camera default PPE disabled outside explicit restricted zones",
    }
    value["regions"] = [
        {
            **value["regions"][0],
            "regionId": ZONE_REGION_ID,
            "geometryVersion": 1,
            "polygon": {"coordinates": [[0.65, 0.2], [0.95, 0.2], [0.95, 0.85], [0.65, 0.85]]},
            "ppePolicy": {"mode": "EXPLICIT", "requiredPpe": ["HARD_HAT"]},
        }
    ]
    return CameraPolicyConfigurationBundle.from_wire_bytes(policy_packet(value))


def _person_detection(
    bounds: tuple[float, float, float, float], confidence: float
) -> NormalizedDetection:
    return NormalizedDetection(
        class_id=0,
        class_name="Person",
        confidence=confidence,
        bounding_box=NormalizedBoundingBox(
            x1=bounds[0],
            y1=bounds[1],
            x2=bounds[2],
            y2=bounds[3],
            coordinate_space="NORMALIZED_0_1",
        ),
    )


def _no_hardhat_detection(bounds: tuple[float, float, float, float]) -> NormalizedDetection:
    return NormalizedDetection(
        class_id=2,
        class_name="NO-Hardhat",
        confidence=0.88,
        bounding_box=NormalizedBoundingBox(
            x1=bounds[0],
            y1=bounds[1],
            x2=bounds[2],
            y2=bounds[3],
            coordinate_space="NORMALIZED_0_1",
        ),
    )


def _frame_and_batch(
    sequence_number: int,
    captured_at: datetime,
    *detections: NormalizedDetection,
    camera_external_id: str = "camera-01",
    stream_id: str = "stream-01",
    session_id: UUID = SESSION_ID,
) -> tuple[FrameEnvelope, DetectionBatch]:
    frame = FrameEnvelope(
        stream_id=stream_id,
        session_id=session_id,
        camera_external_id=camera_external_id,
        captured_at=captured_at,
        width=640,
        height=480,
        sequence_number=sequence_number,
        payload=bytes(640 * 480 * 3),
        pixel_format="BGR24",
    )
    batch = DetectionBatch.from_frame(
        frame,
        model_artifact_id="yolo11s-ppe-8fam-candidate-v1",
        model_version="test-v1",
        model_sha256="e" * 64,
        detections=detections,
    )
    return frame, batch


def _pipeline(
    *,
    confirmation_frames: int = 2,
    new_track_confidence: float | None = 0.6,
    continuity: FrameContinuityPolicy | None = None,
) -> tuple[Mf05Mf06Pipeline, TemporalPpeCandidateGate]:
    policy = continuity or FrameContinuityPolicy(
        max_source_sequence_gap=64, max_capture_gap=timedelta(seconds=2)
    )
    pipe = Mf05Mf06Pipeline(
        tracker=IoUPersonTracker(
            new_track_confidence=new_track_confidence,
            new_track_confirmation_frames=confirmation_frames,
            association_iou_margin=0.1,
            continuity_policy=policy,
        ),
        ppe=PpePipeline(),
        zones=RestrictedZonePipeline(entry_confirmation_frames=1, continuity_policy=policy),
        ppe_region_id=PPE_REGION_ID,
        tracked_v17=True,
    )
    gate = TemporalPpeCandidateGate(track_expiry=timedelta(seconds=2))
    return pipe, gate


def _evaluate_overlay(
    pipe: Mf05Mf06Pipeline,
    gate: TemporalPpeCandidateGate,
    bundle: CameraPolicyConfigurationBundle,
    frame: FrameEnvelope,
    batch: DetectionBatch,
) -> tuple[ObservationFrame, dict[str, object], dict[str, object]]:
    obs = pipe.observe_frame(batch, region_configuration=bundle, event_id=str(uuid4()))
    active_ids = tuple(item.track_id for item in obs.observations if item.type == "PERSON")
    ppe_obs = tuple(item for item in obs.observations if item.type == "PPE")
    gate.update(
        stream_id=batch.stream_id,
        session_id=batch.session_id,
        observed_at=batch.captured_at,
        active_track_ids=active_ids,
        observations=ppe_obs,
        camera_configuration_version=bundle.configuration_version,
    )
    confirmed_ppe = gate.confirmed_track_items(
        stream_id=batch.stream_id,
        session_id=batch.session_id,
        active_track_ids=active_ids,
    )
    occupied_zones = pipe.occupied_zone_track_regions(
        stream_id=batch.stream_id,
        session_id=batch.session_id,
        active_track_ids=active_ids,
    )
    analysis_frame = AnalysisFrame(
        frame=frame,
        observation=obs,
        configuration=bundle,
        ppe_region_id=PPE_REGION_ID,
        confirmed_ppe_items=confirmed_ppe,
        occupied_zone_regions=occupied_zones,
        raw_detections=batch,
    )
    return obs, encode_overlay_metadata(analysis_frame), encode_analysis_frame(analysis_frame)


def test_two_frame_person_outside_all_polygons_retains_preview_and_overlay_metadata() -> None:
    bundle = _outside_polygon_bundle()
    pipe, gate = _pipeline()
    outside_person = _person_detection((0.10, 0.15, 0.35, 0.85), confidence=0.82)
    outside_no_hat = _no_hardhat_detection((0.16, 0.17, 0.29, 0.28))

    frame1, batch1 = _frame_and_batch(
        1, BASE_TIME + timedelta(milliseconds=100), outside_person, outside_no_hat
    )
    obs1, meta1, full1 = _evaluate_overlay(pipe, gate, bundle, frame1, batch1)
    assert obs1.observations == ()
    assert meta1["detections"] == []
    assert meta1["zoneDetections"] == []
    assert full1["detections"] == []
    assert meta1["modelObjects"]["scope"] == "OBJECT_DETECTION_ONLY"
    assert sorted(d["className"] for d in meta1["modelObjects"]["detections"]) == [
        "NO-Hardhat",
        "Person",
    ]

    frame2, batch2 = _frame_and_batch(
        2, BASE_TIME + timedelta(milliseconds=200), outside_person, outside_no_hat
    )
    obs2, meta2, full2 = _evaluate_overlay(pipe, gate, bundle, frame2, batch2)

    assert [item.type for item in obs2.observations] == ["PERSON"]
    assert obs2.observations[0].track_id == 1

    for payload in (meta2, full2):
        assert len(payload["detections"]) == 1
        det = payload["detections"][0]
        assert det["trackId"] == 1
        assert det["active"] is False
        assert det["alertState"] == "UNKNOWN"
        assert det["label"] == "PPE CHECK DISABLED"
        assert det["confirmedMissingItems"] == []
        assert "actorId" not in det and "workerId" not in det and "workerName" not in det
        assert len(payload["zoneDetections"]) == 1
        zone_det = payload["zoneDetections"][0]
        assert zone_det["trackId"] == 1
        assert zone_det["active"] is False
        assert zone_det["label"] == "OUTSIDE ZONE"
        assert zone_det["regionId"] is None

    assert meta2["detections"][0]["ppeStatus"] == {"HARD_HAT": "UNKNOWN", "SAFETY_VEST": "UNKNOWN"}
    assert full2["detections"][0]["ppeStatus"] == meta2["detections"][0]["ppeStatus"]
    assert full2["imageDataUrl"].startswith("data:image/jpeg;base64,")


def test_live_confidence_jitter_and_stall_discontinuity_recovery_without_stuck_preview() -> None:
    bundle = _outside_polygon_bundle()
    pipe, gate = _pipeline()
    person_box = (0.12, 0.20, 0.36, 0.85)

    # Replay the full 28-sample Root live confidence trace (ROOT-LIVE-OVERLAY-COUNTS-20261204.json)
    # where isolated >=0.6 detections (seq 349, 507) are followed by <0.6 frames, then consecutive
    # >=0.6 frames (538 -> 543 -> 552) admit and immediately emit detections=1, zoneDetections=1.
    sample_sequence = (
        (336, "2026-12-04T14:13:24.682885+00:00", 0.414164),
        (349, "2026-12-04T14:13:25.584186+00:00", 0.624603),
        (358, "2026-12-04T14:13:26.186016+00:00", 0.555637),
        (367, "2026-12-04T14:13:26.781320+00:00", 0.574134),
        (376, "2026-12-04T14:13:27.382931+00:00", 0.528262),
        (385, "2026-12-04T14:13:27.985285+00:00", 0.592704),
        (394, "2026-12-04T14:13:28.577323+00:00", 0.519776),
        (399, "2026-12-04T14:13:28.882053+00:00", 0.553995),
        (408, "2026-12-04T14:13:29.476433+00:00", 0.599354),
        (412, "2026-12-04T14:13:29.778174+00:00", 0.568124),
        (421, "2026-12-04T14:13:30.378807+00:00", 0.566848),
        (430, "2026-12-04T14:13:30.977134+00:00", 0.560309),
        (434, "2026-12-04T14:13:31.243178+00:00", 0.536214),
        (444, "2026-12-04T14:13:31.886996+00:00", 0.499456),
        (453, "2026-12-04T14:13:32.480628+00:00", 0.554011),
        (462, "2026-12-04T14:13:33.086909+00:00", 0.509040),
        (471, "2026-12-04T14:13:33.683073+00:00", 0.557216),
        (480, "2026-12-04T14:13:34.287309+00:00", 0.528112),
        (484, "2026-12-04T14:13:34.581084+00:00", 0.547696),
        (498, "2026-12-04T14:13:35.475414+00:00", 0.555125),
        (502, "2026-12-04T14:13:35.777646+00:00", 0.561763),
        (507, "2026-12-04T14:13:36.082580+00:00", 0.614421),
        (516, "2026-12-04T14:13:36.676564+00:00", 0.588900),
        (524, "2026-12-04T14:13:37.245111+00:00", 0.549828),
        (529, "2026-12-04T14:13:37.588793+00:00", 0.568536),
        (538, "2026-12-04T14:13:38.175517+00:00", 0.628513),
        (543, "2026-12-04T14:13:38.475173+00:00", 0.635084),
        (552, "2026-12-04T14:13:39.078691+00:00", 0.648508),
    )
    current_time = BASE_TIME
    seen_counts: list[tuple[int, int, int]] = []
    confirmed_track_ids: list[int] = []
    prev_seq = sample_sequence[0][0]
    for seq, captured_iso, conf in sample_sequence:
        current_time = datetime.fromisoformat(captured_iso)
        assert seq == sample_sequence[0][0] or (seq - prev_seq) <= 64
        prev_seq = seq
        frame, batch = _frame_and_batch(seq, current_time, _person_detection(person_box, conf))
        _, meta, _ = _evaluate_overlay(pipe, gate, bundle, frame, batch)
        seen_counts.append((seq, len(meta["detections"]), len(meta["zoneDetections"])))
        if meta["detections"]:
            confirmed_track_ids.append(meta["detections"][0]["trackId"])

    assert seen_counts == [
        *((seq, 0, 0) for seq, _, _ in sample_sequence[:-2]),
        (543, 1, 1),
        (552, 1, 1),
    ]
    prior_track_id = confirmed_track_ids[-1]

    # A >2000ms capture stall triggers FRAME_DISCONTINUITY: clears old track (1 provisional frame)
    # and the second consecutive >=0.6 frame restores preview overlays with a fresh trackId.
    after_stall_time = current_time + timedelta(milliseconds=2050)
    f_stall_1, b_stall_1 = _frame_and_batch(
        560, after_stall_time, _person_detection(person_box, 0.72)
    )
    _, meta_stall_1, _ = _evaluate_overlay(pipe, gate, bundle, f_stall_1, b_stall_1)
    assert meta_stall_1["detections"] == []
    assert meta_stall_1["zoneDetections"] == []

    f_stall_2, b_stall_2 = _frame_and_batch(
        561, after_stall_time + timedelta(milliseconds=150), _person_detection(person_box, 0.73)
    )
    _, meta_stall_2, _ = _evaluate_overlay(pipe, gate, bundle, f_stall_2, b_stall_2)
    assert len(meta_stall_2["detections"]) == 1
    assert len(meta_stall_2["zoneDetections"]) == 1
    recovered_track_id = meta_stall_2["detections"][0]["trackId"]
    assert recovered_track_id > prior_track_id

    # Same recovery when source sequence jumps beyond max_source_sequence_gap=64.
    f_gap_1, b_gap_1 = _frame_and_batch(
        626, after_stall_time + timedelta(milliseconds=350), _person_detection(person_box, 0.75)
    )
    _, meta_gap_1, _ = _evaluate_overlay(pipe, gate, bundle, f_gap_1, b_gap_1)
    assert meta_gap_1["detections"] == []

    f_gap_2, b_gap_2 = _frame_and_batch(
        627, after_stall_time + timedelta(milliseconds=500), _person_detection(person_box, 0.76)
    )
    _, meta_gap_2, _ = _evaluate_overlay(pipe, gate, bundle, f_gap_2, b_gap_2)
    assert len(meta_gap_2["detections"]) == 1
    assert meta_gap_2["detections"][0]["trackId"] > recovered_track_id


@pytest.mark.anyio
async def test_config_change_and_stall_withhold_overlay_while_raw_continues() -> None:
    bundle = _outside_polygon_bundle()
    pipe, gate = _pipeline()
    now = BASE_TIME
    config_current = True
    raw_queue = PreviewFrameQueue()

    async def current_check(_item: AnalysisFrame) -> bool:
        return config_current

    analysis = AnalysisPreviewObserver("camera-01", current=current_check, clock=lambda: now)
    raw = CameraPreviewObserver(
        "camera-01",
        raw_queue,
        source_kind="LIVE",
        is_streaming=lambda: True,
        clock=lambda: now,
        encoder=encoded,
        analysis=analysis,
        min_encode_interval_seconds=0.033,
    )
    app = FastAPI()
    app.include_router(
        camera_media_router({"camera-01": raw}, SecretStr("x" * 32), max_stream_seconds=0.06)
    )
    headers = {"Authorization": "Bearer " + "x" * 32}

    person = _person_detection((0.10, 0.15, 0.35, 0.85), confidence=0.82)
    f1, b1 = _frame_and_batch(1, now, person)
    f2, b2 = _frame_and_batch(2, now + timedelta(milliseconds=100), person)
    _evaluate_overlay(pipe, gate, bundle, f1, b1)
    obs2, _, _ = _evaluate_overlay(pipe, gate, bundle, f2, b2)

    await raw.start()
    try:
        raw_queue.put(f2)
        await until(lambda: raw.latest() is not None)
        analysis.offer(
            AnalysisFrame(
                frame=f2,
                observation=obs2,
                configuration=bundle,
                ppe_region_id=PPE_REGION_ID,
                confirmed_ppe_items=frozenset(),
                occupied_zone_regions=frozenset(),
            )
        )
        await until(lambda: analysis._latest is not None)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            assert (
                await client.get(
                    "/v1/realtime/preview/latest?cameraExternalId=camera-01", headers=headers
                )
            ).status_code == 200

            # Config change immediately withholds analysis overlay while raw continues.
            config_current = False
            assert (
                await client.get(
                    "/v1/realtime/preview/latest?cameraExternalId=camera-01", headers=headers
                )
            ).status_code == 503
            res_cfg = await client.get(
                "/v1/realtime/video-stream?cameraExternalId=camera-01&metadataVersion=1",
                headers=headers,
            )
            packets_cfg = [json.loads(line) for line in res_cfg.text.splitlines()]
            assert [p["type"] for p in packets_cfg] == ["media-frame"]

            # Tracked stall >2s expires stale overlay metadata while fresh raw frames continue.
            config_current = True
            now = now + timedelta(seconds=2, milliseconds=100)
            f3, _ = _frame_and_batch(3, now, person)
            raw_queue.put(f3)
            await until(lambda: (raw.latest() or {}).get("sequenceNumber") == "3")
            assert (
                await client.get(
                    "/v1/realtime/preview/latest?cameraExternalId=camera-01", headers=headers
                )
            ).status_code == 503
            res_stall = await client.get(
                "/v1/realtime/video-stream?cameraExternalId=camera-01&metadataVersion=1",
                headers=headers,
            )
            packets_stall = [json.loads(line) for line in res_stall.text.splitlines()]
            assert [p["type"] for p in packets_stall] == ["media-frame"]
            assert packets_stall[0]["sequenceNumber"] == "3"
    finally:
        if not await raw.stop():
            await raw.wait_for_release()


@pytest.mark.anyio
async def test_confirmation_timeout_cancels_detect_ahead_and_closes_model(
    tmp_path: Path,
) -> None:
    from test_tracked_transport import packet

    bundle = _outside_polygon_bundle()
    store = RegionConfigurationStore(allow_policy_v2=True)
    await store.apply_bundle(bundle)
    _, old_context, old_credential, *_ = packet()
    context = old_context.model_copy(
        update={
            "camera_id": bundle.camera_id,
            "stream_session_id": str(SESSION_ID),
            "configuration_version": bundle.configuration_version,
            "view_revision": bundle.view_revision,
            "bundle_sha256": bundle.bundle_sha256,
            "source_kind": "LIVE",
        }
    )
    credential = old_credential.model_copy(
        update={
            "camera_id": bundle.camera_id,
            "stream_session_id": str(SESSION_ID),
            "expires_at": (datetime.now(UTC) + timedelta(minutes=10)).strftime(
                "%Y-%m-%dT%H:%M:%S.%f"
            )[:-3]
            + "Z",
        }
    )
    outbox = SqliteEventOutbox(
        tmp_path / "timeout_outbox.sqlite",
        tracked_initial_result_delay=timedelta(0),
    )
    publisher = LocalEvidencePublisher(root_dir=tmp_path, bind_content_hash=True)
    frame2_detect_started = asyncio.Event()
    detect_cancelled = asyncio.Event()
    closed_called = False

    class StallDetectAheadDetector:
        async def detect(self, source: FrameEnvelope) -> DetectionBatch:
            if source.sequence_number == 2:
                frame2_detect_started.set()
                try:
                    await asyncio.sleep(5.0)
                except asyncio.CancelledError:
                    detect_cancelled.set()
                    raise
            return DetectionBatch.from_frame(
                source,
                model_artifact_id="yolo11s-ppe-8fam-candidate-v1",
                model_version="test-v1",
                model_sha256="e" * 64,
                detections=(_person_detection((0.1, 0.15, 0.35, 0.85), 0.85),),
            )

    class Backend503Transport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, _request: httpx.Request) -> httpx.Response:
            return httpx.Response(503)

    next_seq = 0

    async def get_frame() -> FrameEnvelope:
        nonlocal next_seq
        next_seq += 1
        if next_seq > 5:
            await asyncio.sleep(5.0)
        return _frame_and_batch(next_seq, datetime.now(UTC))[0]

    stream = SimpleNamespace(
        config=SimpleNamespace(
            is_live=True, camera_external_id=bundle.camera_external_id, stream_id="stream-01"
        ),
        start=AsyncMock(),
        stop=AsyncMock(),
        get_frame=get_frame,
        snapshot=lambda: SimpleNamespace(state=StreamState.STOPPED),
    )

    async def issue_context(_bundle, _frame, kind):
        assert kind == "LIVE"
        return context

    async def open_model():
        return StallDetectAheadDetector()

    async def close_model() -> None:
        nonlocal closed_called
        closed_called = True

    class StopPoller:
        async def run(self, stop_event: asyncio.Event) -> None:
            await stop_event.wait()

    async with BackendClient(
        "https://backend.example",
        "synthetic-service-secret-do-not-leak",
        transport=Backend503Transport(),
    ) as client:
        dispatcher = OutboxDispatcher(
            outbox,
            client,
            generation_credential=credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
        )
        pipe, _ = _pipeline()
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=StallDetectAheadDetector(),
            pipeline=pipe,
            ppe_region_id=PPE_REGION_ID,
            configurations=store,
            outbox=outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=0.02,
            evidence_publisher=publisher,
            delivery_context_provider=issue_context,
            tracked_capture=TrackedCapturePolicy(
                credential, SITE_ID, "b" * 64, 0.25, 0.1, 2, 100_000
            ),
            confirm_tracked_before_capture=True,
            tracked_detect_ahead=True,
            analysis_observer=lambda _af: None,
        )

        def build_sessions(_detector):
            return (
                CameraSession(
                    stream_id="stream-01",
                    camera_external_id=bundle.camera_external_id,
                    worker=worker,
                    poller=StopPoller(),
                ),
            )

        async def preflight():
            return None

        report = await asyncio.wait_for(
            execute_runtime(
                RuntimePlan(
                    preflight=preflight,
                    open_model=open_model,
                    close_model=close_model,
                    build_sessions=build_sessions,
                )
            ),
            timeout=5.0,
        )

    assert report.model_loaded is True
    assert report.model_closed is True
    assert closed_called is True
    assert frame2_detect_started.is_set()
    assert detect_cancelled.is_set()
    assert exit_code(report) == 1
    assert len(report.cameras) == 1
    camera = report.cameras[0]
    assert camera.status == "failed"
    assert camera.error_class == "TimeoutError"
    assert camera.frames_processed == 0
    assert camera.events_enqueued == 0

    payload = report_payload(report)
    sanitized = _sanitize_runtime_outcome(
        payload, expected_camera_external_id=bundle.camera_external_id
    )
    assert sanitized == {
        "modelLoaded": True,
        "modelClosed": True,
        "cameras": [
            {
                "streamId": "stream-01",
                "cameraExternalId": bundle.camera_external_id,
                "status": "failed",
                "framesProcessed": 0,
                "eventsEnqueued": 0,
                "errorClass": "TimeoutError",
            }
        ],
    }
    assert "synthetic-service-secret-do-not-leak" not in json.dumps(sanitized)
    stream.stop.assert_awaited()


@pytest.mark.anyio
async def test_missing_predecessor_timeout_rolls_back_derived_state(tmp_path: Path) -> None:
    from test_tracked_transport import packet

    bundle = _outside_polygon_bundle()
    store = RegionConfigurationStore(allow_policy_v2=True)
    await store.apply_bundle(bundle)
    _, old_context, old_credential, *_ = packet()
    context = old_context.model_copy(
        update={
            "camera_id": bundle.camera_id,
            "stream_session_id": str(SESSION_ID),
            "configuration_version": bundle.configuration_version,
            "view_revision": bundle.view_revision,
            "bundle_sha256": bundle.bundle_sha256,
            "source_kind": "LIVE",
        }
    )
    clock_now = BASE_TIME
    credential = old_credential.model_copy(
        update={
            "camera_id": bundle.camera_id,
            "stream_session_id": str(SESSION_ID),
            "expires_at": (clock_now + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
            + "Z",
        }
    )
    outbox = SqliteEventOutbox(
        tmp_path / "missing_pred.sqlite",
        clock=lambda: clock_now,
        tracked_initial_result_delay=timedelta(0),
    )
    publisher = LocalEvidencePublisher(root_dir=tmp_path, bind_content_hash=True)
    person = _person_detection((0.10, 0.15, 0.35, 0.85), confidence=0.85)
    pipe, _ = _pipeline(confirmation_frames=1)

    class SimpleDetector:
        async def detect(self, source: FrameEnvelope) -> DetectionBatch:
            return DetectionBatch.from_frame(
                source,
                model_artifact_id="yolo11s-ppe-8fam-candidate-v1",
                model_version="test-v1",
                model_sha256="e" * 64,
                detections=(person,),
            )

    class Always404Transport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, _request: httpx.Request) -> httpx.Response:
            return httpx.Response(503)

    next_seq = 0

    async def get_frame() -> FrameEnvelope:
        nonlocal next_seq
        next_seq += 1
        if next_seq <= 2:
            return _frame_and_batch(next_seq, clock_now + timedelta(milliseconds=next_seq))[0]
        await asyncio.sleep(5.0)
        raise AssertionError("unreachable")

    stream = SimpleNamespace(
        config=SimpleNamespace(
            is_live=True, camera_external_id=bundle.camera_external_id, stream_id="stream-01"
        ),
        start=AsyncMock(),
        stop=AsyncMock(),
        get_frame=get_frame,
        snapshot=lambda: SimpleNamespace(state=StreamState.STOPPED),
    )

    async def issue_context(_bundle, _frame, kind):
        assert kind == "LIVE"
        return context

    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=Always404Transport(),
    ) as client:
        dispatcher = OutboxDispatcher(
            outbox,
            client,
            generation_credential=credential,
            tracked_batch_limit=4,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=SimpleDetector(),
            pipeline=pipe,
            ppe_region_id=PPE_REGION_ID,
            configurations=store,
            outbox=outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=0.02,
            evidence_publisher=publisher,
            delivery_context_provider=issue_context,
            tracked_capture=TrackedCapturePolicy(
                credential, SITE_ID, "b" * 64, 0.5, 0.05, 4, 100_000
            ),
            confirm_tracked_before_capture=False,
        )
        with pytest.raises(TimeoutError, match="tracked predecessor"):
            await asyncio.wait_for(worker.run(), timeout=5.0)

    # Frame 2 failed in stage_tracked_capture waiting on Frame 1 predecessor;
    # _restore_first_uncommitted_live_state rolled derived state cleanly back to Frame 1.
    assert worker._last_tracked_sequence == 1
    assert pipe._tracker._last_sequence == 1
    assert pipe._zones._last_sequence == 1
    assert pipe._zones.checkpoint_temporal_state().inside == {(1, ZONE_REGION_ID): False}
    stream.stop.assert_awaited()
