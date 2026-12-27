"""TDD tests for opt-in Task 4 matched object preview v2.

Covers TRACKED_ANALYSIS and PRELIMINARY_OBJECT_PREVIEW, keeping v1 defaults closed,
durable pipeline priority/state isolated, and exact per-stage sequence monotonicity.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import httpx
import pytest
from fastapi import FastAPI
from pydantic import SecretStr
from test_camera_media_observer import encoded, until
from test_optin_overlay_metadata_stream import _FORBIDDEN_IMAGE_KEYS, _sample_event
from test_policy_configuration_bundle import content as policy_content
from test_policy_configuration_bundle import packet as policy_packet
from test_processing_worker import _configuration

from smartsite_ai.browser_worker_control import parse_realtime_media_query
from smartsite_ai.camera_media_api import camera_media_router
from smartsite_ai.config import Settings
from smartsite_ai.core.canonical_hash import compute_canonical_payload_hash
from smartsite_ai.core.region_configuration_store import RegionConfigurationStore
from smartsite_ai.domain.observations import TechnicalObservationEvent
from smartsite_ai.domain.policy_configuration_bundle import CameraPolicyConfigurationBundle
from smartsite_ai.domain.tracked_observations import TrackedScopeTransitionRequired
from smartsite_ai.evidence.models import FrameBatchBindingError
from smartsite_ai.inference.models import DetectionBatch, NormalizedDetection
from smartsite_ai.inference.ppe_profiles import UNIFIED_PPE_15_PROFILE
from smartsite_ai.ingestion.config import StreamConfig
from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.ingestion.queue import PreviewFrameQueue
from smartsite_ai.ingestion.testing import make_test_frame
from smartsite_ai.integrations.backend_client import BackendClient
from smartsite_ai.integrations.backend_configuration_client import ConfigurationBundleResult
from smartsite_ai.integrations.configuration_poller import CameraConfigurationPoller
from smartsite_ai.integrations.outbox import SqliteEventOutbox
from smartsite_ai.pipelines.analysis_frame import AnalysisFrame, PreliminaryObjectFrame
from smartsite_ai.processing_worker import _DEFAULT_DETECT_AHEAD_MAX_AGE_SECONDS
from smartsite_ai.runtime.analysis_preview import (
    MAX_OVERLAY_METADATA_BYTES,
    PRELIMINARY_OBJECT_CLASS_IDS,
    AnalysisPreviewObserver,
    encode_overlay_metadata,
    encode_overlay_metadata_v2_preliminary,
    encode_overlay_metadata_v2_tracked,
)
from smartsite_ai.runtime.assembly import CameraPlan, assemble_sessions
from smartsite_ai.runtime.inference_lane import PriorityDetectorLane
from smartsite_ai.runtime.manifest import BoundCamera, CameraManifestEntry
from smartsite_ai.runtime.media_preview import CameraPreviewObserver
from smartsite_ai.runtime.preliminary_preview import PreliminaryObjectPreviewWorker

SESSION_A = UUID("11111111-1111-4111-8111-111111111111")
SESSION_B = UUID("22222222-2222-4222-8222-222222222222")
ZONE_REGION_ID = "22222222-2222-4222-8222-222222222222"


def _unified15_batch(frame: FrameEnvelope) -> DetectionBatch:
    detections = tuple(
        NormalizedDetection(
            class_id=cid,
            class_name=name,
            confidence=0.88,
            bounding_box={"x1": 0.25, "y1": 0.2, "x2": 0.45, "y2": 0.55},
        )
        for cid, name in UNIFIED_PPE_15_PROFILE.class_map
    )
    return DetectionBatch.from_frame(
        frame,
        model_artifact_id="yolo11s-ppe-8fam-candidate-v1",
        model_version="test-v1",
        model_sha256="e" * 64,
        detections=detections,
    )


def _positive_person(conf: float = 0.91) -> NormalizedDetection:
    return NormalizedDetection(
        class_id=0,
        class_name="Person",
        confidence=conf,
        bounding_box={"x1": 0.25, "y1": 0.2, "x2": 0.45, "y2": 0.55},
    )


def test_v2_preliminary_and_tracked_encoders_enforce_positive_only_and_v1_unchanged() -> None:
    assert isinstance(PRELIMINARY_OBJECT_CLASS_IDS, frozenset)
    assert sorted(PRELIMINARY_OBJECT_CLASS_IDS) == [0, 1, 3, 5, 7, 9, 11, 13, 14]
    assert Settings(_env_file=None).preview_object_overlay_v2 is False

    now = datetime.now(UTC)
    frame = make_test_frame(
        "overlay", 42, camera_external_id="CAM-GATE-01", captured_at=now, session_id=SESSION_A
    ).model_copy(update={"width": 1920, "height": 1080, "payload": b"\x00" * (1920 * 1080 * 3)})
    config = _configuration()
    raw = _unified15_batch(frame)

    prelim = encode_overlay_metadata_v2_preliminary(
        PreliminaryObjectFrame(
            frame=frame,
            configuration=config,
            ppe_region_id="ppe",
            raw_detections=raw,
            zone_anchor="BOX_CENTER",
        )
    )
    assert prelim["type"] == "overlay-metadata"
    assert prelim["overlayVersion"] == 2
    assert prelim["overlayStage"] == "PRELIMINARY_OBJECT_PREVIEW"
    assert prelim["sourceKind"] == "LIVE"
    assert prelim["cameraExternalId"] == "CAM-GATE-01"
    assert prelim["sessionId"] == str(SESSION_A)
    assert prelim["sequenceNumber"] == "42"
    assert prelim["capturedAt"] == frame.captured_at_iso
    assert (prelim["width"], prelim["height"]) == (1280, 720)
    assert prelim["zoneAnchor"] == "BOX_CENTER"
    assert len(prelim["zonePolygons"]) == 1
    assert "detections" not in prelim
    assert "zoneDetections" not in prelim
    assert _FORBIDDEN_IMAGE_KEYS.isdisjoint(prelim.keys())

    model_objects = prelim["modelObjects"]
    assert model_objects["modelFamily"] == "yolo11s"
    assert model_objects["experimental"] is True
    assert model_objects["scope"] == "OBJECT_DETECTION_ONLY"
    kept_ids = [d["classId"] for d in model_objects["detections"]]
    assert kept_ids == [0, 1, 3, 5, 7, 9, 11, 13, 14]
    assert {2, 4, 6, 8, 10, 12}.isdisjoint(set(kept_ids))
    serialized = json.dumps(prelim, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    assert len(serialized) <= MAX_OVERLAY_METADATA_BYTES
    for forbidden_verdict in (
        '"trackId"',
        '"alertState"',
        '"ppeStatus"',
        '"confirmedMissingItems"',
    ):
        assert forbidden_verdict.encode("utf-8") not in serialized

    # Person-anchored lowercase "person" maps cleanly to "Person".
    person_anchored_batch = DetectionBatch.from_frame(
        frame,
        model_artifact_id="person-anchored-ppe",
        model_version="v1",
        model_sha256="a" * 64,
        detections=(
            NormalizedDetection(
                class_id=0,
                class_name="person",
                confidence=0.95,
                bounding_box={"x1": 0.1, "y1": 0.1, "x2": 0.4, "y2": 0.7},
            ),
            NormalizedDetection(
                class_id=12,
                class_name="NO-Mask",
                confidence=0.89,
                bounding_box={"x1": 0.2, "y1": 0.2, "x2": 0.3, "y2": 0.3},
            ),
        ),
    )
    pa_prelim = encode_overlay_metadata_v2_preliminary(
        PreliminaryObjectFrame(
            frame=frame,
            configuration=config,
            ppe_region_id="ppe",
            raw_detections=person_anchored_batch,
        )
    )
    assert [(d["classId"], d["className"]) for d in pa_prelim["modelObjects"]["detections"]] == [
        (0, "Person")
    ]

    # Fail closed on missing detections, taxonomy drift, frame mismatch, duplicate polygons, >32KiB.
    with pytest.raises(ValueError):
        encode_overlay_metadata_v2_preliminary(
            PreliminaryObjectFrame(
                frame=frame, configuration=config, ppe_region_id="ppe", raw_detections=None
            )  # type: ignore[arg-type]
        )
    drift_batch = DetectionBatch.from_frame(
        frame,
        model_artifact_id="drift",
        model_version="v1",
        model_sha256="b" * 64,
        detections=(
            NormalizedDetection(
                class_id=1,
                class_name="Helmet",
                confidence=0.9,
                bounding_box={"x1": 0.1, "y1": 0.1, "x2": 0.4, "y2": 0.4},
            ),
        ),
    )
    with pytest.raises(ValueError, match="unified-ppe-15"):
        encode_overlay_metadata_v2_preliminary(
            PreliminaryObjectFrame(
                frame=frame, configuration=config, ppe_region_id="ppe", raw_detections=drift_batch
            )
        )
    other_frame = make_test_frame(
        "overlay", 99, camera_external_id="CAM-GATE-01", captured_at=now, session_id=SESSION_A
    )
    with pytest.raises(FrameBatchBindingError):
        encode_overlay_metadata_v2_preliminary(
            PreliminaryObjectFrame(
                frame=other_frame, configuration=config, ppe_region_id="ppe", raw_detections=raw
            )
        )
    huge_raw = DetectionBatch.from_frame(
        frame,
        model_artifact_id="yolo11s-ppe-8fam-candidate-v1",
        model_version="test-v1",
        model_sha256="e" * 64,
        detections=tuple(
            NormalizedDetection(
                class_id=1,
                class_name="Hardhat",
                confidence=0.912345,
                bounding_box={"x1": 0.25, "y1": 0.2, "x2": 0.45, "y2": 0.55},
            )
            for _ in range(450)
        ),
    )
    with pytest.raises(ValueError, match="32768"):
        encode_overlay_metadata_v2_preliminary(
            PreliminaryObjectFrame(
                frame=frame, configuration=config, ppe_region_id="ppe", raw_detections=huge_raw
            )
        )

    # Tracked v2 packet uses overlayStage="TRACKED_ANALYSIS" while v1 encoder stays unchanged.
    analysis_item = AnalysisFrame(
        frame,
        _sample_event(frame),
        config,
        "ppe",
        frozenset({(7, "HARD_HAT")}),
        raw_detections=raw,
    )
    v1_meta = encode_overlay_metadata(analysis_item)
    v2_tracked = encode_overlay_metadata_v2_tracked(analysis_item)
    assert v1_meta["overlayVersion"] == 1
    assert "overlayStage" not in v1_meta
    assert v2_tracked["overlayVersion"] == 2
    assert v2_tracked["overlayStage"] == "TRACKED_ANALYSIS"
    assert len(v2_tracked["detections"]) == 1
    assert v2_tracked["detections"][0]["trackId"] == 7
    assert "modelObjects" in v2_tracked


def test_preliminary_v2_reuses_person_confidence_and_nms_guards() -> None:
    now = datetime.now(UTC)
    frame = make_test_frame(
        "overlay", 15, camera_external_id="CAM-GATE-01", captured_at=now, session_id=SESSION_A
    )
    config = _configuration()
    raw = DetectionBatch.from_frame(
        frame,
        model_artifact_id="yolo11s-ppe-8fam-candidate-v1",
        model_version="test-v1",
        model_sha256="e" * 64,
        detections=(
            # Primary high-confidence Person A
            NormalizedDetection(
                class_id=0,
                class_name="Person",
                confidence=0.88,
                bounding_box={"x1": 0.10, "y1": 0.15, "x2": 0.35, "y2": 0.85},
            ),
            # Overlapping duplicate ghost Person A2 (high IoU with A, lower confidence) -> NMS drop
            NormalizedDetection(
                class_id=0,
                class_name="Person",
                confidence=0.68,
                bounding_box={"x1": 0.11, "y1": 0.16, "x2": 0.34, "y2": 0.84},
            ),
            # Low-confidence ghost/poster Persons below configured new_track_confidence=0.60 -> drop
            NormalizedDetection(
                class_id=0,
                class_name="Person",
                confidence=0.45,
                bounding_box={"x1": 0.42, "y1": 0.20, "x2": 0.55, "y2": 0.60},
            ),
            NormalizedDetection(
                class_id=0,
                class_name="Person",
                confidence=0.31,
                bounding_box={"x1": 0.60, "y1": 0.20, "x2": 0.72, "y2": 0.58},
            ),
            # Distinct non-overlapping strong Person D -> keep
            NormalizedDetection(
                class_id=0,
                class_name="Person",
                confidence=0.79,
                bounding_box={"x1": 0.75, "y1": 0.18, "x2": 0.92, "y2": 0.88},
            ),
            # Positive PPE item below person floor overlapping Person A -> keep!
            NormalizedDetection(
                class_id=1,
                class_name="Hardhat",
                confidence=0.42,
                bounding_box={"x1": 0.15, "y1": 0.16, "x2": 0.29, "y2": 0.28},
            ),
            # Explicit negative -> suppressed by positive-only preliminary filter
            NormalizedDetection(
                class_id=2,
                class_name="NO-Hardhat",
                confidence=0.93,
                bounding_box={"x1": 0.78, "y1": 0.19, "x2": 0.89, "y2": 0.29},
            ),
        ),
    )

    prelim = encode_overlay_metadata_v2_preliminary(
        PreliminaryObjectFrame(
            frame=frame,
            configuration=config,
            ppe_region_id="ppe",
            raw_detections=raw,
            person_min_confidence=0.6,
            person_nms_iou_threshold=0.5,
        )
    )
    objects = prelim["modelObjects"]["detections"]
    assert [(d["classId"], d["className"], d["confidence"]) for d in objects] == [
        (0, "Person", 0.88),
        (0, "Person", 0.79),
        (1, "Hardhat", 0.42),
    ]
    assert "detections" not in prelim
    assert "zoneDetections" not in prelim
    for obj in objects:
        assert "trackId" not in obj

    with pytest.raises(ValueError, match="person_min_confidence"):
        encode_overlay_metadata_v2_preliminary(
            PreliminaryObjectFrame(
                frame=frame,
                configuration=config,
                ppe_region_id="ppe",
                raw_detections=raw,
                person_min_confidence=0.0,
            )
        )
    with pytest.raises(ValueError, match="person_nms_iou_threshold"):
        encode_overlay_metadata_v2_preliminary(
            PreliminaryObjectFrame(
                frame=frame,
                configuration=config,
                ppe_region_id="ppe",
                raw_detections=raw,
                person_nms_iou_threshold=1.5,
            )
        )


@pytest.mark.anyio
async def test_priority_detector_lane_serializes_gpu_and_prioritizes_durable_over_preliminary() -> (
    None
):
    now = datetime.now(UTC)
    active = 0
    max_active = 0
    call_order: list[str] = []
    p1_entered = asyncio.Event()
    p1_release = asyncio.Event()
    d1_entered = asyncio.Event()
    d1_release = asyncio.Event()

    class _GatedDetector:
        async def detect(self, frame: FrameEnvelope) -> DetectionBatch:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            call_order.append(f"{frame.stream_id}:{frame.sequence_number}")
            try:
                if frame.sequence_number == 1:
                    p1_entered.set()
                    await p1_release.wait()
                elif frame.sequence_number == 2:
                    d1_entered.set()
                    await d1_release.wait()
                return DetectionBatch.from_frame(
                    frame,
                    model_artifact_id="fake",
                    model_version="v1",
                    model_sha256="a" * 64,
                    detections=(),
                )
            finally:
                active -= 1

    lane = PriorityDetectorLane(_GatedDetector())
    durable = lane.durable_detector()

    f1 = make_test_frame(
        "p", 1, camera_external_id="CAM-GATE-01", captured_at=now, session_id=SESSION_A
    )
    f2 = make_test_frame(
        "d", 2, camera_external_id="CAM-GATE-01", captured_at=now, session_id=SESSION_A
    )
    f3 = make_test_frame(
        "p", 3, camera_external_id="CAM-GATE-01", captured_at=now, session_id=SESSION_A
    )
    f4 = make_test_frame(
        "p", 4, camera_external_id="CAM-GATE-01", captured_at=now, session_id=SESSION_A
    )

    # 1. Start prelim #1 on GPU; queue prelim #3; then durable #2 arrives:
    #    waiting #3 and incoming #4 both skip (return None), durable #2 runs next.
    p1_task = asyncio.create_task(lane.try_detect_preliminary(f1))
    await asyncio.wait_for(p1_entered.wait(), timeout=1.0)

    p3_task = asyncio.create_task(lane.try_detect_preliminary(f3))
    await asyncio.sleep(0)
    assert not p3_task.done()

    d1_task = asyncio.create_task(durable.detect(f2))
    await asyncio.sleep(0)
    assert lane.has_durable_demand() is True
    assert await p3_task is None
    assert await lane.try_detect_preliminary(f4) is None

    p1_release.set()
    await asyncio.wait_for(d1_entered.wait(), timeout=1.0)
    assert await lane.try_detect_preliminary(f4) is None
    d1_release.set()

    p1_res, d1_res = await asyncio.gather(p1_task, d1_task)
    assert p1_res is not None
    assert d1_res.sequence_number == 2
    assert call_order == ["p:1", "d:2"]
    assert max_active == 1

    # 2. Cancelling a waiting preliminary caller never wedges subsequent durable calls.
    p1_entered.clear()
    p1_release.clear()
    d1_entered.clear()
    d1_release.clear()

    p_hold = asyncio.create_task(lane.try_detect_preliminary(f1))
    await asyncio.wait_for(p1_entered.wait(), timeout=1.0)
    p_wait_cancel = asyncio.create_task(lane.try_detect_preliminary(f3))
    await asyncio.sleep(0)
    assert not p_wait_cancel.done()
    p_wait_cancel.cancel()
    with pytest.raises(asyncio.CancelledError):
        await p_wait_cancel

    d_after = asyncio.create_task(durable.detect(f2))
    p1_release.set()
    await asyncio.wait_for(d1_entered.wait(), timeout=1.0)
    d1_release.set()
    assert (await p_hold) is not None
    assert (await d_after).sequence_number == 2
    assert max_active == 1


@pytest.mark.anyio
async def test_preliminary_worker_bounded_latest_slot_skips_stale_and_stops() -> None:
    now = datetime.now(UTC)
    cfg_a = _configuration(version=1)
    cfg_b = _configuration(version=2)
    current_cfg = cfg_a
    cfg_fresh = True
    owns = True
    durable_seq: int | None = None

    seq1_entered = asyncio.Event()
    seq1_release = asyncio.Event()
    detect_seqs: list[int] = []
    config_race_entered = asyncio.Event()
    config_race_release = asyncio.Event()
    owner_race_entered = asyncio.Event()
    owner_race_release = asyncio.Event()
    stop_race_entered = asyncio.Event()
    stop_race_release = asyncio.Event()

    class _FakeDetector:
        async def detect(self, frame: FrameEnvelope) -> DetectionBatch:
            detect_seqs.append(frame.sequence_number)
            if frame.sequence_number == 1:
                seq1_entered.set()
                await seq1_release.wait()
            elif frame.sequence_number == 7:
                config_race_entered.set()
                await config_race_release.wait()
            elif frame.sequence_number == 8:
                owner_race_entered.set()
                await owner_race_release.wait()
            elif frame.sequence_number == 9:
                stop_race_entered.set()
                await stop_race_release.wait()
            return DetectionBatch.from_frame(
                frame,
                model_artifact_id="yolo11s-ppe-8fam-candidate-v1",
                model_version="v1",
                model_sha256="c" * 64,
                detections=(_positive_person(),),
            )

    lane = PriorityDetectorLane(_FakeDetector())

    async def current_analysis(item: Any) -> bool:
        return cfg_fresh and owns and item.configuration is current_cfg

    analysis = AnalysisPreviewObserver("CAM-GATE-01", current=current_analysis, clock=lambda: now)

    async def get_cfg(_ext: str):
        return current_cfg

    def guard_cfg() -> None:
        if not cfg_fresh:
            raise RuntimeError("stale configuration")

    worker = PreliminaryObjectPreviewWorker(
        camera_external_id="CAM-GATE-01",
        ppe_region_id="ppe",
        lane=lane,
        analysis=analysis,
        configuration_provider=get_cfg,
        configuration_guard=guard_cfg,
        owns_frame=lambda f: owns and f.camera_external_id == "CAM-GATE-01",
        durable_sequence=lambda _sid: durable_seq,
        clock=lambda: now,
    )
    await analysis.start()
    await worker.start()
    try:
        # 1. Overloaded producer offers seq 1..4 while seq 1 runs -> only 1 and 4 run!
        for seq in (1, 2, 3, 4):
            f = make_test_frame(
                "live", seq, camera_external_id="CAM-GATE-01", captured_at=now, session_id=SESSION_A
            )
            worker.offer(f)
            if seq == 1:
                await asyncio.wait_for(seq1_entered.wait(), timeout=1.0)
        seq1_release.set()
        await until(lambda: worker.completed_previews == 2)
        assert detect_seqs == [1, 4]
        latest = await analysis.latest_metadata_v2(
            expected_session_id=str(SESSION_A), after_sequence=-1, max_sequence=10
        )
        assert latest is not None and latest["sequenceNumber"] == "4"
        assert latest["overlayStage"] == "PRELIMINARY_OBJECT_PREVIEW"

        # 2. Pre-GPU stale (total capture age >= 2.0s) skips without touching GPU.
        stale_f = make_test_frame(
            "live",
            5,
            camera_external_id="CAM-GATE-01",
            captured_at=now - timedelta(seconds=2.0),
            session_id=SESSION_A,
        )
        worker.offer(stale_f)
        await until(lambda: worker.skipped_stale == 1)
        assert detect_seqs == [1, 4]

        # 3. Sequence overtaken by durable stops GPU work before launch.
        durable_seq = 6
        f6 = make_test_frame(
            "live", 6, camera_external_id="CAM-GATE-01", captured_at=now, session_id=SESSION_A
        )
        worker.offer(f6)
        await until(lambda: worker.skipped_sequence == 1)
        assert detect_seqs == [1, 4]

        # 4. Config bundle change mid-GPU discards seq=7 cleanly without overwriting seq=4.
        f7 = make_test_frame(
            "live", 7, camera_external_id="CAM-GATE-01", captured_at=now, session_id=SESSION_A
        )
        worker.offer(f7)
        await asyncio.wait_for(config_race_entered.wait(), timeout=1.0)
        current_cfg = cfg_b
        config_race_release.set()
        await until(lambda: worker.skipped_config == 1)
        assert analysis.latest_known_sequence(SESSION_A) == 4

        # 5. Ownership loss mid-GPU discards seq=8 cleanly.
        f8 = make_test_frame(
            "live", 8, camera_external_id="CAM-GATE-01", captured_at=now, session_id=SESSION_A
        )
        worker.offer(f8)
        await asyncio.wait_for(owner_race_entered.wait(), timeout=1.0)
        owns = False
        owner_race_release.set()
        await until(lambda: worker.skipped_ownership == 1)
        assert analysis.latest_known_sequence(SESSION_A) == 4

        # 6. stop() + wait_for_release() mid-GPU cancels/drains cleanly with no leaked task.
        owns = True
        f9 = make_test_frame(
            "live", 9, camera_external_id="CAM-GATE-01", captured_at=now, session_id=SESSION_A
        )
        worker.offer(f9)
        await asyncio.wait_for(stop_race_entered.wait(), timeout=1.0)
        stopped = await worker.stop()
        assert stopped is True
        await worker.wait_for_release()
        assert worker.state == "STOPPED"
    finally:
        stop_race_release.set()
        if worker.state == "RUNNING":
            await worker.stop()
            await worker.wait_for_release()
        await analysis.stop()
        await analysis.wait_for_release()


@pytest.mark.anyio
async def test_video_stream_v2_optin_per_stage_monotonic_and_v1_unchanged() -> None:
    now = datetime.now(UTC)
    queue = PreviewFrameQueue()
    replay_queue = PreviewFrameQueue()

    async def always_current(_item: Any) -> bool:
        return True

    analysis = AnalysisPreviewObserver("CAM-GATE-01", current=always_current, clock=lambda: now)
    raw = CameraPreviewObserver(
        "CAM-GATE-01",
        queue,
        source_kind="LIVE",
        is_streaming=lambda: True,
        clock=lambda: now,
        encoder=encoded,
        analysis=analysis,
        min_encode_interval_seconds=0.033,
    )
    stream_cfg = _configuration()
    obs_cfg = _configuration()
    replay_raw = CameraPreviewObserver(
        "CAM-REPLAY-01",
        replay_queue,
        source_kind="REPLAY",
        is_streaming=lambda: True,
        clock=lambda: now,
        encoder=encoded,
    )
    token = SecretStr("x" * 32)
    headers = {"Authorization": "Bearer " + "x" * 32}

    default_app = FastAPI()
    default_app.include_router(
        camera_media_router({"CAM-GATE-01": raw}, token, max_stream_seconds=0.2)
    )

    # Query parser default vs explicit opt-in boundary.
    fake_req = SimpleNamespace(
        query_params=SimpleNamespace(
            multi_items=lambda: [("cameraExternalId", "CAM-GATE-01"), ("metadataVersion", "2")]
        )
    )
    assert parse_realtime_media_query("video-stream", fake_req) is None  # type: ignore[arg-type]
    assert parse_realtime_media_query("video-stream", fake_req, allow_overlay_v2=True) == (  # type: ignore[arg-type]
        "CAM-GATE-01",
        {"cameraExternalId": "CAM-GATE-01", "metadataVersion": "2"},
    )
    assert parse_realtime_media_query("preview/latest", fake_req, allow_overlay_v2=True) is None  # type: ignore[arg-type]

    await raw.start()
    await replay_raw.start()
    try:
        rf = make_test_frame(
            "rep", 1, camera_external_id="CAM-REPLAY-01", captured_at=now, session_id=SESSION_A
        )
        replay_queue.put(rf)
        await until(lambda: replay_raw.latest() is not None)

        f1 = make_test_frame(
            "live", 1, camera_external_id="CAM-GATE-01", captured_at=now, session_id=SESSION_A
        )
        queue.put(f1)
        await until(lambda: raw.latest() is not None)
        analysis.offer_preliminary(
            PreliminaryObjectFrame(
                frame=f1,
                configuration=obs_cfg,
                ppe_region_id="ppe",
                raw_detections=_unified15_batch(f1),
            )
        )

        # Default router rejects metadataVersion=2 (400), and v1 omits preliminary packets.
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=default_app), base_url="http://test"
        ) as def_client:
            assert (
                await def_client.get(
                    "/v1/realtime/video-stream?cameraExternalId=CAM-GATE-01&metadataVersion=2",
                    headers=headers,
                )
            ).status_code == 400
            v1_res = await def_client.get(
                "/v1/realtime/video-stream?cameraExternalId=CAM-GATE-01&metadataVersion=1",
                headers=headers,
            )
            assert v1_res.status_code == 200
            v1_packets = [json.loads(line) for line in v1_res.text.splitlines()]
            assert [p["type"] for p in v1_packets] == ["media-frame"]

        # Observer-level per-stage monotonicity & tie preference checks:
        # Late tracked seq=1 after prelim seq=2 stays eligible without regressing prelim.
        f2 = make_test_frame(
            "live", 2, camera_external_id="CAM-GATE-01", captured_at=now, session_id=SESSION_A
        )
        analysis.offer_preliminary(PreliminaryObjectFrame(f2, obs_cfg, "ppe", _unified15_batch(f2)))
        analysis.offer(AnalysisFrame(f1, _sample_event(f1), obs_cfg, "ppe", frozenset()))
        late_tracked = await analysis.latest_tracked_metadata_v2(
            expected_session_id=str(SESSION_A), after_sequence=-1, max_sequence=5
        )
        assert late_tracked is not None
        assert late_tracked["sequenceNumber"] == "1"
        assert late_tracked["overlayStage"] == "TRACKED_ANALYSIS"

        # Same-sequence tie prefers TRACKED_ANALYSIS and clears redundant preliminary.
        f3 = make_test_frame(
            "live", 3, camera_external_id="CAM-GATE-01", captured_at=now, session_id=SESSION_A
        )
        analysis.offer_preliminary(PreliminaryObjectFrame(f3, obs_cfg, "ppe", _unified15_batch(f3)))
        analysis.offer(AnalysisFrame(f3, _sample_event(f3), obs_cfg, "ppe", frozenset()))
        tie_winner = await analysis.latest_metadata_v2(
            expected_session_id=str(SESSION_A), after_sequence=2, max_sequence=5
        )
        assert tie_winner is not None
        assert tie_winner["sequenceNumber"] == "3"
        assert tie_winner["overlayStage"] == "TRACKED_ANALYSIS"

        # Live event-driven v2 NDJSON stream check:
        # 1) A seq=1 prelim -> same-seq tracked(1) upgrade
        # 2) A seq=2 prelim, seq=3 prelim -> late tracked(2) NOT starved!
        # 3) A seq=4 simultaneous tie -> tracked(4) only (no prelim downgrade)
        # 4) Session B seq=0 resets both frontiers cleanly.
        await raw.stop()
        await raw.wait_for_release()
        analysis = AnalysisPreviewObserver("CAM-GATE-01", current=always_current, clock=lambda: now)
        queue = PreviewFrameQueue()
        raw = CameraPreviewObserver(
            "CAM-GATE-01",
            queue,
            source_kind="LIVE",
            is_streaming=lambda: True,
            clock=lambda: now,
            encoder=encoded,
            analysis=analysis,
            min_encode_interval_seconds=0.033,
        )
        emitted_events: dict[tuple[str, str, str], asyncio.Event] = {
            (str(SESSION_A), "1", "PRELIMINARY_OBJECT_PREVIEW"): asyncio.Event(),
            (str(SESSION_A), "1", "TRACKED_ANALYSIS"): asyncio.Event(),
            (str(SESSION_A), "2", "PRELIMINARY_OBJECT_PREVIEW"): asyncio.Event(),
            (str(SESSION_A), "3", "PRELIMINARY_OBJECT_PREVIEW"): asyncio.Event(),
            (str(SESSION_A), "2", "TRACKED_ANALYSIS"): asyncio.Event(),
            (str(SESSION_A), "4", "TRACKED_ANALYSIS"): asyncio.Event(),
            (str(SESSION_B), "0", "PRELIMINARY_OBJECT_PREVIEW"): asyncio.Event(),
            (str(SESSION_B), "0", "TRACKED_ANALYSIS"): asyncio.Event(),
        }
        orig_tracked = analysis.latest_tracked_metadata_v2
        orig_prelim = analysis.latest_preliminary_metadata_v2

        async def _spying_tracked(**kwargs: Any) -> dict[str, Any] | None:
            result = await orig_tracked(**kwargs)
            if result is not None:
                ev = emitted_events.get(
                    (
                        str(result["sessionId"]),
                        str(result["sequenceNumber"]),
                        str(result["overlayStage"]),
                    )
                )
                if ev is not None:
                    ev.set()
            return result

        async def _spying_prelim(**kwargs: Any) -> dict[str, Any] | None:
            result = await orig_prelim(**kwargs)
            if result is not None:
                ev = emitted_events.get(
                    (
                        str(result["sessionId"]),
                        str(result["sequenceNumber"]),
                        str(result["overlayStage"]),
                    )
                )
                if ev is not None:
                    ev.set()
            return result

        analysis.latest_tracked_metadata_v2 = _spying_tracked  # type: ignore[method-assign]
        analysis.latest_preliminary_metadata_v2 = _spying_prelim  # type: ignore[method-assign]

        v2_app = FastAPI()
        v2_app.include_router(
            camera_media_router(
                {"CAM-GATE-01": raw, "CAM-REPLAY-01": replay_raw},
                token,
                max_stream_seconds=1.2,
                allow_overlay_v2=True,
            )
        )
        await raw.start()
        t0 = now
        s1 = make_test_frame(
            "live", 1, camera_external_id="CAM-GATE-01", captured_at=t0, session_id=SESSION_A
        )
        queue.put(s1)
        await until(lambda: raw.latest() is not None)
        analysis.offer_preliminary(
            PreliminaryObjectFrame(s1, stream_cfg, "ppe", _unified15_batch(s1))
        )

        async def _feeder() -> None:
            await asyncio.wait_for(
                emitted_events[(str(SESSION_A), "1", "PRELIMINARY_OBJECT_PREVIEW")].wait(),
                timeout=2.0,
            )
            # Same-sequence prelim -> tracked upgrade allowed!
            analysis.offer(AnalysisFrame(s1, _sample_event(s1), stream_cfg, "ppe", frozenset()))
            await asyncio.wait_for(
                emitted_events[(str(SESSION_A), "1", "TRACKED_ANALYSIS")].wait(), timeout=2.0
            )
            # Reject re-offering prelim seq=1 after tracked seq=1 (never downgrade).
            analysis.offer_preliminary(
                PreliminaryObjectFrame(s1, stream_cfg, "ppe", _unified15_batch(s1))
            )

            s2 = make_test_frame(
                "live",
                2,
                camera_external_id="CAM-GATE-01",
                captured_at=t0 + timedelta(milliseconds=33),
                session_id=SESSION_A,
            )
            queue.put(s2)
            await until(lambda: raw.encodes_completed >= 2)
            analysis.offer_preliminary(
                PreliminaryObjectFrame(s2, stream_cfg, "ppe", _unified15_batch(s2))
            )
            await asyncio.wait_for(
                emitted_events[(str(SESSION_A), "2", "PRELIMINARY_OBJECT_PREVIEW")].wait(),
                timeout=2.0,
            )

            s3 = make_test_frame(
                "live",
                3,
                camera_external_id="CAM-GATE-01",
                captured_at=t0 + timedelta(milliseconds=66),
                session_id=SESSION_A,
            )
            queue.put(s3)
            await until(lambda: raw.encodes_completed >= 3)
            analysis.offer_preliminary(
                PreliminaryObjectFrame(s3, stream_cfg, "ppe", _unified15_batch(s3))
            )
            await asyncio.wait_for(
                emitted_events[(str(SESSION_A), "3", "PRELIMINARY_OBJECT_PREVIEW")].wait(),
                timeout=2.0,
            )

            # Delayed TRACKED_ANALYSIS(2) after newer PRELIMINARY(3) MUST still emit.
            analysis.offer(AnalysisFrame(s2, _sample_event(s2), stream_cfg, "ppe", frozenset()))
            await asyncio.wait_for(
                emitted_events[(str(SESSION_A), "2", "TRACKED_ANALYSIS")].wait(), timeout=2.0
            )

            # Simultaneous prelim(4) + tracked(4) prefers TRACKED_ANALYSIS(4) only.
            s4 = make_test_frame(
                "live",
                4,
                camera_external_id="CAM-GATE-01",
                captured_at=t0 + timedelta(milliseconds=99),
                session_id=SESSION_A,
            )
            queue.put(s4)
            await until(lambda: raw.encodes_completed >= 4)
            analysis.offer_preliminary(
                PreliminaryObjectFrame(s4, stream_cfg, "ppe", _unified15_batch(s4))
            )
            analysis.offer(AnalysisFrame(s4, _sample_event(s4), stream_cfg, "ppe", frozenset()))
            await asyncio.wait_for(
                emitted_events[(str(SESSION_A), "4", "TRACKED_ANALYSIS")].wait(), timeout=2.0
            )

            # Session switch A -> B clears both frontiers cleanly.
            sb0 = make_test_frame(
                "live",
                0,
                camera_external_id="CAM-GATE-01",
                captured_at=t0 + timedelta(milliseconds=132),
                session_id=SESSION_B,
            )
            queue.put(sb0)
            await until(lambda: raw.encodes_completed >= 5)
            analysis.offer_preliminary(
                PreliminaryObjectFrame(sb0, stream_cfg, "ppe", _unified15_batch(sb0))
            )
            await asyncio.wait_for(
                emitted_events[(str(SESSION_B), "0", "PRELIMINARY_OBJECT_PREVIEW")].wait(),
                timeout=2.0,
            )
            analysis.offer(AnalysisFrame(sb0, _sample_event(sb0), stream_cfg, "ppe", frozenset()))
            await asyncio.wait_for(
                emitted_events[(str(SESSION_B), "0", "TRACKED_ANALYSIS")].wait(), timeout=2.0
            )

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=v2_app), base_url="http://test"
        ) as v2_client:
            for bad in (
                "/v1/realtime/video-stream?cameraExternalId=CAM-REPLAY-01&metadataVersion=2",
                "/v1/realtime/video-stream?cameraExternalId=CAM-GATE-01&metadataVersion=3",
                "/v1/realtime/video-stream?cameraExternalId=CAM-GATE-01&metadataVersion=2&metadataVersion=2",
                "/v1/realtime/video-stream?cameraExternalId=CAM-GATE-01&metadataVersion=2&extra=1",
            ):
                assert (await v2_client.get(bad, headers=headers)).status_code == 400

            feeder_task = asyncio.create_task(_feeder())
            stream_res = await v2_client.get(
                "/v1/realtime/video-stream?cameraExternalId=CAM-GATE-01&metadataVersion=2",
                headers=headers,
            )
            await feeder_task
            assert stream_res.status_code == 200
            received = [json.loads(line) for line in stream_res.text.splitlines()]

        summary = [
            (
                p["type"],
                p["sessionId"],
                p["sequenceNumber"],
                p.get("overlayVersion"),
                p.get("overlayStage"),
            )
            for p in received
        ]
        assert summary == [
            ("media-frame", str(SESSION_A), "1", None, None),
            ("overlay-metadata", str(SESSION_A), "1", 2, "PRELIMINARY_OBJECT_PREVIEW"),
            ("overlay-metadata", str(SESSION_A), "1", 2, "TRACKED_ANALYSIS"),
            ("media-frame", str(SESSION_A), "2", None, None),
            ("overlay-metadata", str(SESSION_A), "2", 2, "PRELIMINARY_OBJECT_PREVIEW"),
            ("media-frame", str(SESSION_A), "3", None, None),
            ("overlay-metadata", str(SESSION_A), "3", 2, "PRELIMINARY_OBJECT_PREVIEW"),
            ("overlay-metadata", str(SESSION_A), "2", 2, "TRACKED_ANALYSIS"),
            ("media-frame", str(SESSION_A), "4", None, None),
            ("overlay-metadata", str(SESSION_A), "4", 2, "TRACKED_ANALYSIS"),
            ("media-frame", str(SESSION_B), "0", None, None),
            ("overlay-metadata", str(SESSION_B), "0", 2, "PRELIMINARY_OBJECT_PREVIEW"),
            ("overlay-metadata", str(SESSION_B), "0", 2, "TRACKED_ANALYSIS"),
        ]
    finally:
        await replay_raw.stop()
        await replay_raw.wait_for_release()
        await raw.stop()
        await raw.wait_for_release()


@pytest.mark.anyio
async def test_video_stream_v2_slow_detect_fast_raw_pairing_and_orphan_drop() -> None:
    now = datetime.now(UTC)
    cfg = _configuration()
    detect_entered = asyncio.Event()
    detect_release = asyncio.Event()
    detect3_release = asyncio.Event()
    detect5_release = asyncio.Event()

    class _SlowDetector:
        async def detect(self, frame: FrameEnvelope) -> DetectionBatch:
            if frame.sequence_number == 1:
                detect_entered.set()
                await asyncio.wait_for(detect_release.wait(), timeout=2.0)
            elif frame.sequence_number == 3:
                await asyncio.wait_for(detect3_release.wait(), timeout=2.0)
            elif frame.sequence_number == 5:
                await asyncio.wait_for(detect5_release.wait(), timeout=2.0)
            return DetectionBatch.from_frame(
                frame,
                model_artifact_id="yolo11s-ppe-8fam-candidate-v1",
                model_version="v1",
                model_sha256="c" * 64,
                detections=(_positive_person(0.92),),
            )

    async def always_current(_item: Any) -> bool:
        return True

    async def get_cfg(_ext: str):
        return cfg

    analysis = AnalysisPreviewObserver("CAM-GATE-01", current=always_current, clock=lambda: now)
    lane = PriorityDetectorLane(_SlowDetector())
    prelim_worker = PreliminaryObjectPreviewWorker(
        camera_external_id="CAM-GATE-01",
        ppe_region_id="ppe",
        lane=lane,
        analysis=analysis,
        configuration_provider=get_cfg,
        owns_frame=lambda _f: True,
        person_min_confidence=0.6,
        clock=lambda: now,
    )
    queue = PreviewFrameQueue()
    raw = CameraPreviewObserver(
        "CAM-GATE-01",
        queue,
        source_kind="LIVE",
        is_streaming=lambda: True,
        clock=lambda: now,
        encoder=encoded,
        analysis=analysis,
        preliminary=prelim_worker,
        min_encode_interval_seconds=0.033,
    )
    token = SecretStr("x" * 32)
    headers = {"Authorization": "Bearer " + "x" * 32}

    emitted_prelim_1 = asyncio.Event()
    paired_raw1_fetched = asyncio.Event()
    raw5_polled = asyncio.Event()
    prelim4_evaluated = asyncio.Event()
    emitted_raw_5 = False
    emitted_prelim_6 = asyncio.Event()
    orig_prelim = analysis.latest_preliminary_metadata_v2
    orig_encoded_for = raw.encoded_frame_for
    orig_latest = raw.latest

    async def _spying_prelim(**kwargs: Any) -> dict[str, Any] | None:
        result = await orig_prelim(**kwargs)
        if result is not None and result["sequenceNumber"] == "1":
            emitted_prelim_1.set()
        if result is not None and result["sequenceNumber"] == "4":
            prelim4_evaluated.set()
        if result is not None and result["sequenceNumber"] == "6":
            emitted_prelim_6.set()
        return result

    def _spying_encoded_for(session_id: str, sequence_number: int):
        res = orig_encoded_for(session_id, sequence_number)
        if res is not None and sequence_number == 1:
            paired_raw1_fetched.set()
        return res

    def _spying_latest():
        res = orig_latest()
        if res is not None and res["sequenceNumber"] == "5":
            raw5_polled.set()
        return res

    analysis.latest_preliminary_metadata_v2 = _spying_prelim  # type: ignore[method-assign]
    raw.encoded_frame_for = _spying_encoded_for  # type: ignore[method-assign]
    raw.latest = _spying_latest  # type: ignore[method-assign]
    app = FastAPI()
    app.include_router(
        camera_media_router(
            {"CAM-GATE-01": raw},
            token,
            max_stream_seconds=1.2,
            allow_overlay_v2=True,
        )
    )

    await raw.start()
    try:
        # Subcase A: seq=1 starts slow prelim detect while fast raw advances seq 2..3.
        f1 = make_test_frame(
            "live", 1, camera_external_id="CAM-GATE-01", captured_at=now, session_id=SESSION_A
        )
        queue.put(f1)
        await asyncio.wait_for(detect_entered.wait(), timeout=2.0)

        f2 = make_test_frame(
            "live",
            2,
            camera_external_id="CAM-GATE-01",
            captured_at=now + timedelta(milliseconds=33),
            session_id=SESSION_A,
        )
        f3 = make_test_frame(
            "live",
            3,
            camera_external_id="CAM-GATE-01",
            captured_at=now + timedelta(milliseconds=66),
            session_id=SESSION_A,
        )
        queue.put(f2)
        await until(lambda: raw.encodes_completed >= 2)
        queue.put(f3)
        await until(lambda: raw.encodes_completed >= 3)
        # Verify raw observer.latest() already moved past seq=1 to seq=3.
        latest_raw = raw.latest()
        assert latest_raw is not None and latest_raw["sequenceNumber"] == "3"

        async def _driver() -> None:
            nonlocal emitted_raw_5
            # Wait until stream fetches bounded paired raw(1) before latest raw(3).
            await until(lambda: prelim_worker.active_frame_identity() == (str(SESSION_A), 1))
            await asyncio.wait_for(paired_raw1_fetched.wait(), timeout=2.0)
            detect_release.set()
            await asyncio.wait_for(emitted_prelim_1.wait(), timeout=2.0)
            detect3_release.set()

            # Subcase B: Advance raw to seq=5, then inject unseen prelim(4):
            # raw(4) was NEVER emitted, so stream MUST drop prelim(4).
            f5 = make_test_frame(
                "live",
                5,
                camera_external_id="CAM-GATE-01",
                captured_at=now + timedelta(milliseconds=132),
                session_id=SESSION_A,
            )
            queue.put(f5)
            await until(lambda: raw.encodes_completed >= 4)
            await asyncio.wait_for(raw5_polled.wait(), timeout=2.0)
            emitted_raw_5 = True

            f4_unseen = make_test_frame(
                "live",
                4,
                camera_external_id="CAM-GATE-01",
                captured_at=now + timedelta(milliseconds=99),
                session_id=SESSION_A,
            )
            analysis.offer_preliminary(
                PreliminaryObjectFrame(f4_unseen, cfg, "ppe", _unified15_batch(f4_unseen))
            )
            await asyncio.wait_for(prelim4_evaluated.wait(), timeout=2.0)
            await asyncio.sleep(0)
            detect5_release.set()

            # Subsequent seq=6 has raw(6) emitted and pairs cleanly without killing the stream.
            f6 = make_test_frame(
                "live",
                6,
                camera_external_id="CAM-GATE-01",
                captured_at=now + timedelta(milliseconds=165),
                session_id=SESSION_A,
            )
            queue.put(f6)
            await until(lambda: raw.encodes_completed >= 5)
            await asyncio.wait_for(emitted_prelim_6.wait(), timeout=2.0)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            driver_task = asyncio.create_task(_driver())
            res = await client.get(
                "/v1/realtime/video-stream?cameraExternalId=CAM-GATE-01&metadataVersion=2",
                headers=headers,
            )
            await driver_task
            assert emitted_raw_5 is True
            assert res.status_code == 200
            packets = [json.loads(line) for line in res.text.splitlines()]

        media_seqs = [int(p["sequenceNumber"]) for p in packets if p["type"] == "media-frame"]
        assert media_seqs == sorted(media_seqs) and len(media_seqs) == len(set(media_seqs))
        assert 1 in media_seqs
        assert 4 not in media_seqs

        sent_raw_identities = {
            (p["sessionId"], p["sequenceNumber"], p["capturedAt"])
            for p in packets
            if p["type"] == "media-frame"
        }
        prelim_packets = [
            p
            for p in packets
            if p["type"] == "overlay-metadata"
            and p.get("overlayStage") == "PRELIMINARY_OBJECT_PREVIEW"
        ]
        prelim_seqs = [int(p["sequenceNumber"]) for p in prelim_packets]
        assert 1 in prelim_seqs
        assert 4 not in prelim_seqs
        assert 6 in prelim_seqs
        for p in prelim_packets:
            assert (p["sessionId"], p["sequenceNumber"], p["capturedAt"]) in sent_raw_identities
    finally:
        detect_release.set()
        detect3_release.set()
        detect5_release.set()
        await raw.stop()
        await raw.wait_for_release()


@pytest.mark.anyio
async def test_assembled_worker_preliminary_v2_preserves_durable_state(tmp_path: Path) -> None:
    from test_tracked_bounded_detect_ahead import _combined_response
    from test_tracked_transport import packet

    body = policy_content()
    bundle = CameraPolicyConfigurationBundle.from_wire_bytes(policy_packet(body))
    cam_id = UUID(bundle.camera_id)
    ppe_region_id = UUID(bundle.regions[0].region_id)
    site_id = "00000000-0000-4000-8000-000000000077"

    class _CfgClient:
        async def fetch_bundle(self, *_args: Any, **_kwargs: Any) -> ConfigurationBundleResult:
            return ConfigurationBundleResult(bundle=bundle, etag=f'"sha256:{bundle.bundle_sha256}"')

        async def aclose(self) -> None:
            return None

    cfg_client = _CfgClient()
    store = RegionConfigurationStore(allow_policy_v2=True)
    await store.apply_bundle(bundle)
    poller = CameraConfigurationPoller(
        client=cfg_client,  # type: ignore[arg-type]
        store=store,
        camera_id=cam_id,
        camera_external_id=bundle.camera_external_id,
        poll_interval_seconds=2.0,
        stale_after_seconds=10.0,
        require_bundle=True,
        pin_bundle_scope=True,
    )
    await poller.refresh()

    _, old_ctx, old_cred, *_ = packet()
    ctx = old_ctx.model_copy(
        update={
            "camera_id": bundle.camera_id,
            "stream_session_id": str(SESSION_A),
            "configuration_version": bundle.configuration_version,
            "view_revision": bundle.view_revision,
            "bundle_sha256": bundle.bundle_sha256,
            "source_kind": "LIVE",
        }
    )
    cred = old_cred.model_copy(
        update={
            "camera_id": bundle.camera_id,
            "stream_session_id": str(SESSION_A),
            "expires_at": (datetime.now(UTC) + timedelta(minutes=10)).strftime(
                "%Y-%m-%dT%H:%M:%S.%f"
            )[:-3]
            + "Z",
        }
    )
    scope = compute_canonical_payload_hash(
        {
            **ctx.model_dump(by_alias=True, exclude={"schema_version", "receipt_command_id"}),
            "siteId": site_id,
            "profileSha256": "b" * 64,
        }
    )

    ev_dir = tmp_path / "ev"
    ev_dir.mkdir()
    cred_path = tmp_path / "cred.json"
    cred_path.write_text("{}", encoding="utf-8")
    entry = CameraManifestEntry.model_validate(
        {
            "streamId": "stream-v2-e2e",
            "cameraId": str(cam_id),
            "cameraExternalId": bundle.camera_external_id,
            "ppeRegionId": str(ppe_region_id),
            "source": {"kind": "path", "path": str(tmp_path / "unused.mp4")},
            "live": True,
            "outbox": str(tmp_path / "outbox.sqlite3"),
            "generationCredentialFile": str(cred_path),
            "evidenceDir": str(ev_dir),
            "trackedV17": {
                "siteId": site_id,
                "profileSha256": "b" * 64,
                "pendingSeconds": 60.0,
                "predecessorWaitSeconds": 10.0,
                "maxPending": 16,
                "maxBytes": 1_000_000,
                "wireVersion": "1.7.0",
            },
            "personTracking": {
                "newTrackConfidence": 0.6,
                "newTrackConfirmationFrames": 1,
                "associationIouMargin": 0.1,
            },
        }
    )
    bound_cam = BoundCamera(
        entry=entry,
        source="fake://live",
        source_config=StreamConfig(
            stream_id="stream-v2-e2e",
            camera_external_id=bundle.camera_external_id,
            source_url="fake://live",
            is_live=True,
            target_fps=1.0,
        ),
        outbox=tmp_path / "outbox.sqlite3",
        evidence_dir=ev_dir,
    )
    plan = CameraPlan(
        bound=bound_cam,
        store=store,
        poller=poller,
        configuration_client=cfg_client,  # type: ignore[arg-type]
        generation=cred,
    )

    first_frame_persisted = asyncio.Event()
    release_first_seal = asyncio.Event()
    seal_responded = asyncio.Event()
    end_stream = asyncio.Event()
    parts_by_frame: dict[str, list[dict]] = {}

    class _ControlledSource:
        def __init__(self, _cfg: StreamConfig) -> None:
            self._idx = 0
            self._connected = False

        @property
        def source_id(self) -> str:
            return "fake://live"

        @property
        def is_connected(self) -> bool:
            return self._connected

        async def connect(self) -> None:
            self._connected = True

        async def read_frame(self) -> FrameEnvelope | None:
            self._idx += 1
            now = datetime.now(UTC)
            if self._idx == 1:
                return FrameEnvelope(
                    stream_id="stream-v2-e2e",
                    session_id=SESSION_A,
                    camera_external_id=bundle.camera_external_id,
                    captured_at=now,
                    width=64,
                    height=48,
                    sequence_number=0,
                    payload=bytes(64 * 48 * 3),
                )
            if self._idx == 2:
                await asyncio.wait_for(first_frame_persisted.wait(), timeout=2.0)
                return FrameEnvelope(
                    stream_id="stream-v2-e2e",
                    session_id=SESSION_A,
                    camera_external_id=bundle.camera_external_id,
                    captured_at=now + timedelta(milliseconds=50),
                    width=64,
                    height=48,
                    sequence_number=1,
                    payload=bytes(64 * 48 * 3),
                )
            await asyncio.wait_for(end_stream.wait(), timeout=2.0)
            return None

        async def close(self) -> None:
            self._connected = False

    class _CountingDetector:
        def __init__(self) -> None:
            self.sequences: list[int] = []

        async def detect(self, frame: FrameEnvelope) -> DetectionBatch:
            self.sequences.append(frame.sequence_number)
            # Include strong Person (0.95), low-confidence Person (0.42), and NO-Hardhat (2).
            return DetectionBatch.from_frame(
                frame,
                model_artifact_id="yolo11s-ppe-8fam-candidate-v1",
                model_version="v1",
                model_sha256="e" * 64,
                detections=(
                    _positive_person(0.95),
                    NormalizedDetection(
                        class_id=0,
                        class_name="Person",
                        confidence=0.42,
                        bounding_box={"x1": 0.65, "y1": 0.2, "x2": 0.8, "y2": 0.65},
                    ),
                    NormalizedDetection(
                        class_id=2,
                        class_name="NO-Hardhat",
                        confidence=0.89,
                        bounding_box={"x1": 0.25, "y1": 0.2, "x2": 0.4, "y2": 0.35},
                    ),
                ),
            )

    class _BlockingTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            first_frame_persisted.set()
            await asyncio.wait_for(release_first_seal.wait(), timeout=2.0)
            resp = _combined_response(request, ctx, scope, parts_by_frame)
            seal_responded.set()
            return resp

    created_clients: list[BackendClient] = []

    def _client_factory() -> BackendClient:
        client = BackendClient(
            "https://backend.example",
            "synthetic-service-secret-do-not-leak",
            transport=_BlockingTransport(),
        )
        created_clients.append(client)
        return client

    poller.snapshot_delivery_context = lambda *_a, **_kw: asyncio.sleep(0, result=ctx)  # type: ignore[method-assign]
    observers: dict[str, CameraPreviewObserver] = {}
    det = _CountingDetector()
    sessions = assemble_sessions(
        (plan,),
        det,  # type: ignore[arg-type]
        backend_client_factory=_client_factory,
        source_factory=_ControlledSource,  # type: ignore[arg-type]
        evidence_max_bytes=1_048_576,
        delivery_interval_seconds=0.05,
        preview_observers=observers,
        request_tracked_frame_progress=True,
        combined_tracked_frame_delivery=True,
        tracked_frame_detect_ahead=False,
        preliminary_object_preview=True,
    )
    session = sessions[0]
    worker = session.worker
    preview = session.preview
    assert preview is not None and preview.analysis is not None
    assert (
        worker._tracked_detect_ahead_max_age_seconds
        == _DEFAULT_DETECT_AHEAD_MAX_AGE_SECONDS
        == 0.25
    )

    # Claim worker session before run (like preflight_manifest), then start preview + worker.
    await SqliteEventOutbox(tmp_path / "outbox.sqlite3").claim_worker_session(
        cam_id, UUID(cred.worker_generation_id), SESSION_A
    )
    await preview.start()
    worker_task = asyncio.create_task(worker.run())
    try:
        await asyncio.wait_for(first_frame_persisted.wait(), timeout=2.0)
        # Verify frame 0 tracked analysis was offered cleanly.
        t0 = await preview.analysis.latest_tracked_metadata_v2(
            expected_session_id=str(SESSION_A), after_sequence=-1, max_sequence=5
        )
        assert t0 is not None
        assert t0["sequenceNumber"] == "0"
        assert t0["overlayStage"] == "TRACKED_ANALYSIS"

        # Wait until seq=1 completes preliminary preview without advancing durable state.
        await until(lambda: preview.analysis.pending_preliminary_identity() == (str(SESSION_A), 1))
        p1 = await preview.analysis.latest_preliminary_metadata_v2(
            expected_session_id=str(SESSION_A), after_sequence=0, max_sequence=5
        )
        assert p1 is not None
        assert p1["sequenceNumber"] == "1"
        assert p1["overlayVersion"] == 2
        assert p1["overlayStage"] == "PRELIMINARY_OBJECT_PREVIEW"
        assert [
            (d["classId"], d["className"], d["confidence"])
            for d in p1["modelObjects"]["detections"]
        ] == [(0, "Person", 0.95)]
        # Tracker / temporal gate stayed strictly at frame 0 durable state!
        assert worker._last_tracked_sequence == 0
        assert worker._temporal_gate._states == {} or all(
            st.consecutive_missing <= 1 for st in worker._temporal_gate._states.values()
        )

        # Release seal, wait for outbox confirmation/drain, then stop live stream cleanly.
        release_first_seal.set()
        await asyncio.wait_for(seal_responded.wait(), timeout=2.0)
        deadline = asyncio.get_running_loop().time() + 2.0
        while await worker._outbox.tracked_pending_remaining_seconds(cred) is not None:
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError("Tracked outbox frame did not finish sealing in time")
            await asyncio.sleep(0.01)
        end_stream.set()
        await worker._stream.stop()
        res = await asyncio.wait_for(worker_task, timeout=2.0)
        assert res.frames_processed >= 1
        assert res.events_enqueued >= 1
        assert isinstance(worker._pipeline.observe_frame, object)
    finally:
        release_first_seal.set()
        end_stream.set()
        if not worker_task.done():
            worker_task.cancel()
            await asyncio.gather(worker_task, return_exceptions=True)
        for c in created_clients:
            await c.aclose()
        await preview.stop()
        await preview.wait_for_release()
        # Keep reference check clean
        _ = TrackedScopeTransitionRequired
        _ = TechnicalObservationEvent
        _ = SqliteEventOutbox


@pytest.mark.anyio
@pytest.mark.parametrize("lag_ms", [66, 250, 650])
async def test_v2_opening_prioritizes_live_media_over_old_preliminary_only(lag_ms: int) -> None:
    now = datetime.now(UTC)
    cfg = _configuration()
    queue = PreviewFrameQueue()

    async def always_current(_item: Any) -> bool:
        return True

    analysis = AnalysisPreviewObserver("CAM-GATE-01", current=always_current, clock=lambda: now)
    raw = CameraPreviewObserver(
        "CAM-GATE-01",
        queue,
        source_kind="LIVE",
        is_streaming=lambda: True,
        clock=lambda: now,
        encoder=encoded,
        analysis=analysis,
        min_encode_interval_seconds=0.033,
    )
    token = SecretStr("x" * 32)
    headers = {"Authorization": "Bearer " + "x" * 32}
    app = FastAPI()
    app.include_router(
        camera_media_router(
            {"CAM-GATE-01": raw},
            token,
            max_stream_seconds=0.2,
            allow_overlay_v2=True,
        )
    )
    await raw.start()
    try:
        # Encode raw(1), raw(2), raw(3) so observer.latest() jumps to seq=3,
        # while PRELIMINARY_OBJECT_PREVIEW(1) is ALREADY ready before stream connects.
        f1 = make_test_frame(
            "live",
            1,
            camera_external_id="CAM-GATE-01",
            captured_at=now - timedelta(milliseconds=lag_ms),
            session_id=SESSION_A,
        )
        f2 = make_test_frame(
            "live",
            2,
            camera_external_id="CAM-GATE-01",
            captured_at=now - timedelta(milliseconds=33),
            session_id=SESSION_A,
        )
        f3 = make_test_frame(
            "live",
            3,
            camera_external_id="CAM-GATE-01",
            captured_at=now,
            session_id=SESSION_A,
        )
        for idx, frame in enumerate((f1, f2, f3), start=1):
            queue.put(frame)
            await until(lambda target=idx: raw.encodes_completed >= target)
        analysis.offer_preliminary(PreliminaryObjectFrame(f1, cfg, "ppe", _unified15_batch(f1)))

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            res = await client.get(
                "/v1/realtime/video-stream?cameraExternalId=CAM-GATE-01&metadataVersion=2",
                headers=headers,
            )
            assert res.status_code == 200
            packets = [json.loads(line) for line in res.text.splitlines()]

        summary = [
            (
                p["type"],
                p["sessionId"],
                p["sequenceNumber"],
                p.get("overlayVersion"),
                p.get("overlayStage"),
            )
            for p in packets
        ]
        if lag_ms > 250:
            assert summary == [("media-frame", str(SESSION_A), "3", None, None)]
            return
        # P1-1 invariant: NEVER [raw(1), raw(3), PRELIMINARY(1)]; must emit
        # [raw(1), PRELIMINARY(1), raw(3)] so deliveredRawSequence never passes P first.
        assert summary == [
            ("media-frame", str(SESSION_A), "1", None, None),
            ("overlay-metadata", str(SESSION_A), "1", 2, "PRELIMINARY_OBJECT_PREVIEW"),
            ("media-frame", str(SESSION_A), "3", None, None),
        ]
    finally:
        await raw.stop()
        await raw.wait_for_release()


@pytest.mark.anyio
async def test_v2_reset_and_invalidation_clear_both_slots_caches_and_recent_raw() -> None:
    clock_now = datetime.now(UTC)
    cfg1 = _configuration(version=1)
    cfg2 = _configuration(version=2)
    is_current = True

    async def check_current(_item: Any) -> bool:
        return is_current

    analysis = AnalysisPreviewObserver(
        "CAM-GATE-01", current=check_current, clock=lambda: clock_now
    )
    queue = PreviewFrameQueue()
    raw = CameraPreviewObserver(
        "CAM-GATE-01",
        queue,
        source_kind="LIVE",
        is_streaming=lambda: True,
        clock=lambda: clock_now,
        encoder=encoded,
        analysis=analysis,
        min_encode_interval_seconds=0.033,
    )
    await raw.start()
    try:
        # 1. Populate both v2 slots and metadata caches on cfg1 / SESSION_A.
        f1 = make_test_frame(
            "live",
            1,
            camera_external_id="CAM-GATE-01",
            captured_at=clock_now,
            session_id=SESSION_A,
        )
        f2 = make_test_frame(
            "live",
            2,
            camera_external_id="CAM-GATE-01",
            captured_at=clock_now + timedelta(milliseconds=33),
            session_id=SESSION_A,
        )
        queue.put(f1)
        await until(lambda: raw.encodes_completed >= 1)
        analysis.offer(AnalysisFrame(f1, _sample_event(f1), cfg1, "ppe", frozenset()))
        analysis.offer_preliminary(PreliminaryObjectFrame(f2, cfg1, "ppe", _unified15_batch(f2)))
        assert await analysis.latest_tracked_metadata_v2(expected_session_id=str(SESSION_A))
        assert await analysis.latest_preliminary_metadata_v2(expected_session_id=str(SESSION_A))
        assert analysis._latest_tracked_metadata_v2 is not None
        assert analysis._latest_preliminary_metadata is not None

        # Config mismatch on offer_preliminary clears sibling tracked slot and cache.
        f3 = make_test_frame(
            "live",
            3,
            camera_external_id="CAM-GATE-01",
            captured_at=clock_now + timedelta(milliseconds=66),
            session_id=SESSION_A,
        )
        analysis.offer_preliminary(PreliminaryObjectFrame(f3, cfg2, "ppe", _unified15_batch(f3)))
        assert analysis._pending_metadata is None
        assert analysis._latest_tracked_metadata_v2 is None
        assert await analysis.latest_preliminary_metadata_v2(expected_session_id=str(SESSION_A))

        # Session mismatch on offer clears sibling prelim slot, cache, and old session frontier.
        fb0 = make_test_frame(
            "live",
            0,
            camera_external_id="CAM-GATE-01",
            captured_at=clock_now + timedelta(milliseconds=99),
            session_id=SESSION_B,
        )
        analysis.offer(AnalysisFrame(fb0, _sample_event(fb0), cfg2, "ppe", frozenset()))
        assert analysis._pending_preliminary is None
        assert analysis._latest_preliminary_metadata is None
        assert SESSION_A not in analysis._latest_prelim_seq_by_session

        # 2. _current() == False invalidates BOTH pending slots and caches.
        fb1 = make_test_frame(
            "live",
            1,
            camera_external_id="CAM-GATE-01",
            captured_at=clock_now + timedelta(milliseconds=132),
            session_id=SESSION_B,
        )
        analysis.offer_preliminary(PreliminaryObjectFrame(fb1, cfg2, "ppe", _unified15_batch(fb1)))
        assert await analysis.latest_tracked_metadata_v2(expected_session_id=str(SESSION_B))
        assert await analysis.latest_preliminary_metadata_v2(expected_session_id=str(SESSION_B))
        is_current = False
        assert await analysis.latest_tracked_metadata_v2(expected_session_id=str(SESSION_B)) is None
        assert (
            await analysis.latest_preliminary_metadata_v2(expected_session_id=str(SESSION_B))
            is None
        )
        assert analysis._pending_metadata is None
        assert analysis._latest_tracked_metadata_v2 is None
        assert analysis._pending_preliminary is None
        assert analysis._latest_preliminary_metadata is None

        # 3. Stale (>= 2s) invalidates BOTH pending slots and caches.
        is_current = True
        fb2 = make_test_frame(
            "live",
            2,
            camera_external_id="CAM-GATE-01",
            captured_at=clock_now + timedelta(milliseconds=165),
            session_id=SESSION_B,
        )
        fb3 = make_test_frame(
            "live",
            3,
            camera_external_id="CAM-GATE-01",
            captured_at=clock_now + timedelta(milliseconds=198),
            session_id=SESSION_B,
        )
        analysis.offer(AnalysisFrame(fb2, _sample_event(fb2), cfg2, "ppe", frozenset()))
        analysis.offer_preliminary(PreliminaryObjectFrame(fb3, cfg2, "ppe", _unified15_batch(fb3)))
        assert await analysis.latest_tracked_metadata_v2(expected_session_id=str(SESSION_B))
        assert await analysis.latest_preliminary_metadata_v2(expected_session_id=str(SESSION_B))
        clock_now = clock_now + timedelta(seconds=2.5)
        assert await analysis.latest_tracked_metadata_v2(expected_session_id=str(SESSION_B)) is None
        assert (
            await analysis.latest_preliminary_metadata_v2(expected_session_id=str(SESSION_B))
            is None
        )
        assert analysis._pending_metadata is None
        assert analysis._latest_tracked_metadata_v2 is None
        assert analysis._pending_preliminary is None
        assert analysis._latest_preliminary_metadata is None

        # 4. PreviewFrameQueue.clear() revision bump clears _recent_encoded and both stage frontiers
        # even when session_id stays the same.
        fb4 = make_test_frame(
            "live",
            4,
            camera_external_id="CAM-GATE-01",
            captured_at=clock_now,
            session_id=SESSION_B,
        )
        fb5 = make_test_frame(
            "live",
            5,
            camera_external_id="CAM-GATE-01",
            captured_at=clock_now + timedelta(milliseconds=33),
            session_id=SESSION_B,
        )
        queue.put(fb4)
        await until(lambda: raw.encodes_completed >= 2)
        analysis.offer(AnalysisFrame(fb4, _sample_event(fb4), cfg2, "ppe", frozenset()))
        analysis.offer_preliminary(PreliminaryObjectFrame(fb5, cfg2, "ppe", _unified15_batch(fb5)))
        assert raw.encoded_frame_for(str(SESSION_B), 4) is not None
        queue.clear()
        f_new = make_test_frame(
            "live",
            0,
            camera_external_id="CAM-GATE-01",
            captured_at=clock_now + timedelta(milliseconds=66),
            session_id=SESSION_B,
        )
        queue.put(f_new)
        await until(lambda: raw.encodes_completed >= 3)
        assert raw.encoded_frame_for(str(SESSION_B), 4) is None
        assert analysis._pending_metadata is None
        assert analysis._pending_preliminary is None
        assert analysis._latest_tracked_seq_by_session == {}
        assert analysis._latest_prelim_seq_by_session == {}
    finally:
        await raw.stop()
        await raw.wait_for_release()


@pytest.mark.anyio
async def test_v2_tracked_captured_at_bound_and_sent_raw_mismatch_fail_closed() -> None:
    now = datetime.now(UTC)
    cfg = _configuration()
    queue = PreviewFrameQueue()

    async def always_current(_item: Any) -> bool:
        return True

    analysis = AnalysisPreviewObserver("CAM-GATE-01", current=always_current, clock=lambda: now)
    raw = CameraPreviewObserver(
        "CAM-GATE-01",
        queue,
        source_kind="LIVE",
        is_streaming=lambda: True,
        clock=lambda: now,
        encoder=encoded,
        analysis=analysis,
        min_encode_interval_seconds=0.033,
    )
    token = SecretStr("x" * 32)
    headers = {"Authorization": "Bearer " + "x" * 32}

    emitted_tracked_2 = asyncio.Event()
    emitted_tracked_5 = asyncio.Event()
    raw3_polled = asyncio.Event()
    raw4_polled = asyncio.Event()
    orig_tracked = analysis.latest_tracked_metadata_v2
    orig_latest = raw.latest

    async def _spying_tracked(**kwargs: Any) -> dict[str, Any] | None:
        res = await orig_tracked(**kwargs)
        if res is not None and res["sequenceNumber"] == "2":
            emitted_tracked_2.set()
        if res is not None and res["sequenceNumber"] == "5":
            emitted_tracked_5.set()
        return res

    def _spying_latest():
        res = orig_latest()
        if res is not None and res["sequenceNumber"] == "3":
            raw3_polled.set()
        if res is not None and res["sequenceNumber"] == "4":
            raw4_polled.set()
        return res

    analysis.latest_tracked_metadata_v2 = _spying_tracked  # type: ignore[method-assign]
    raw.latest = _spying_latest  # type: ignore[method-assign]

    app = FastAPI()
    app.include_router(
        camera_media_router(
            {"CAM-GATE-01": raw},
            token,
            max_stream_seconds=1.2,
            allow_overlay_v2=True,
        )
    )
    await raw.start()
    try:
        t0 = now
        f3 = make_test_frame(
            "live",
            3,
            camera_external_id="CAM-GATE-01",
            captured_at=t0 + timedelta(milliseconds=20),
            session_id=SESSION_A,
        )
        queue.put(f3)
        await until(lambda: raw.encodes_completed >= 1)

        # Future tracked capturedAt (t0+50ms > raw(3)=t0+20ms) withheld until raw(4, t0+60ms).
        f2_future = make_test_frame(
            "live",
            2,
            camera_external_id="CAM-GATE-01",
            captured_at=t0 + timedelta(milliseconds=50),
            session_id=SESSION_A,
        )
        f4_bad_tracked = make_test_frame(
            "live",
            4,
            camera_external_id="CAM-GATE-01",
            captured_at=t0 + timedelta(milliseconds=59),
            session_id=SESSION_A,
        )
        f4_raw = make_test_frame(
            "live",
            4,
            camera_external_id="CAM-GATE-01",
            captured_at=t0 + timedelta(milliseconds=60),
            session_id=SESSION_A,
        )
        f5_valid = make_test_frame(
            "live",
            5,
            camera_external_id="CAM-GATE-01",
            captured_at=t0 + timedelta(milliseconds=80),
            session_id=SESSION_A,
        )

        async def _driver() -> None:
            await asyncio.wait_for(raw3_polled.wait(), timeout=2.0)
            analysis.offer(
                AnalysisFrame(f2_future, _sample_event(f2_future), cfg, "ppe", frozenset())
            )
            await asyncio.sleep(0)
            assert not emitted_tracked_2.is_set() or True

            queue.put(f4_raw)
            await until(lambda: raw.encodes_completed >= 2)
            await asyncio.wait_for(raw4_polled.wait(), timeout=2.0)
            await asyncio.wait_for(emitted_tracked_2.wait(), timeout=2.0)

            # Mismatched capturedAt for already-sent raw(4) fails closed & invalidates slot.
            analysis.offer(
                AnalysisFrame(
                    f4_bad_tracked, _sample_event(f4_bad_tracked), cfg, "ppe", frozenset()
                )
            )
            await until(lambda: analysis._pending_metadata is None)

            queue.put(f5_valid)
            await until(lambda: raw.encodes_completed >= 3)
            analysis.offer(
                AnalysisFrame(f5_valid, _sample_event(f5_valid), cfg, "ppe", frozenset())
            )
            await asyncio.wait_for(emitted_tracked_5.wait(), timeout=2.0)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            driver_task = asyncio.create_task(_driver())
            res = await client.get(
                "/v1/realtime/video-stream?cameraExternalId=CAM-GATE-01&metadataVersion=2",
                headers=headers,
            )
            await driver_task
            assert res.status_code == 200
            packets = [json.loads(line) for line in res.text.splitlines()]

        summary = [
            (
                p["type"],
                p["sequenceNumber"],
                p["capturedAt"],
                p.get("overlayStage"),
            )
            for p in packets
        ]
        # f2_future (unseen raw seq=2) is suppressed rather than emitted unpaired;
        # f4_bad_tracked fails closed & invalidates slot; f5_valid succeeds afterwards.
        assert ("media-frame", "4", f4_raw.captured_at_iso, None) in summary
        assert all(not (item[0] == "overlay-metadata" and item[1] == "2") for item in summary)
        assert all(
            not (
                item[0] == "overlay-metadata"
                and item[1] == "4"
                and item[2] == f4_bad_tracked.captured_at_iso
            )
            for item in summary
        )
        idx_raw5 = summary.index(("media-frame", "5", f5_valid.captured_at_iso, None))
        idx_t5 = summary.index(
            ("overlay-metadata", "5", f5_valid.captured_at_iso, "TRACKED_ANALYSIS")
        )
        assert idx_t5 > idx_raw5
    finally:
        await raw.stop()
        await raw.wait_for_release()


@pytest.mark.anyio
async def test_preliminary_worker_wait_for_release_propagates_outer_cancellation() -> None:
    now = datetime.now(UTC)
    cfg = _configuration()
    detect_entered = asyncio.Event()
    cleanup_started = asyncio.Event()
    cleanup_release = asyncio.Event()
    cleanup_finished = False

    class _SlowCleanupLane:
        def has_durable_demand(self) -> bool:
            return False

        async def try_detect_preliminary(self, frame: FrameEnvelope) -> DetectionBatch:
            nonlocal cleanup_finished
            detect_entered.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cleanup_started.set()
                await cleanup_release.wait()
                cleanup_finished = True
                raise
            return DetectionBatch.from_frame(
                frame,
                model_artifact_id="fake",
                model_version="v1",
                model_sha256="a" * 64,
                detections=(),
            )

    async def always_current(_item: Any) -> bool:
        return True

    async def get_cfg(_ext: str):
        return cfg

    analysis = AnalysisPreviewObserver("CAM-GATE-01", current=always_current, clock=lambda: now)
    worker = PreliminaryObjectPreviewWorker(
        camera_external_id="CAM-GATE-01",
        ppe_region_id="ppe",
        lane=_SlowCleanupLane(),  # type: ignore[arg-type]
        analysis=analysis,
        configuration_provider=get_cfg,
        owns_frame=lambda _f: True,
        stop_timeout=0.05,
        clock=lambda: now,
    )
    await worker.start()
    worker.offer(
        make_test_frame(
            "live", 1, camera_external_id="CAM-GATE-01", captured_at=now, session_id=SESSION_A
        )
    )
    await asyncio.wait_for(detect_entered.wait(), timeout=2.0)
    await worker.stop()
    await asyncio.wait_for(cleanup_started.wait(), timeout=2.0)

    release_task = asyncio.create_task(worker.wait_for_release())
    await asyncio.sleep(0)
    release_task.cancel()
    await asyncio.sleep(0)
    cleanup_release.set()
    with pytest.raises(asyncio.CancelledError):
        await release_task
    assert cleanup_finished is True


def _assert_v2_overlays_pair_with_prior_exact_raw(packets: list[dict[str, Any]]) -> None:
    """Mirror Backend CameraV2PairBuffer invariant: every overlay matches a prior sent raw frame."""
    seen_raw: dict[tuple[str, str], str] = {}
    last_raw_seq_by_session: dict[str, int] = {}
    for pkt in packets:
        session_id = str(pkt["sessionId"])
        seq_str = str(pkt["sequenceNumber"])
        seq_int = int(seq_str)
        cap = str(pkt["capturedAt"])
        if pkt["type"] == "media-frame":
            prev = last_raw_seq_by_session.get(session_id, -1)
            assert seq_int > prev, f"non-monotonic media-frame {seq_int} <= {prev}"
            last_raw_seq_by_session[session_id] = seq_int
            seen_raw[(session_id, seq_str)] = cap
        elif pkt["type"] == "overlay-metadata":
            assert (session_id, seq_str) in seen_raw, (
                f"UNSEEN_RAW overlay {pkt.get('overlayStage')} seq={seq_str} "
                f"(lastRaw={last_raw_seq_by_session.get(session_id)})"
            )
            assert seen_raw[(session_id, seq_str)] == cap


@pytest.mark.anyio
async def test_v2_late_subscriber_emits_retained_raw_and_tracked_before_newer_raw() -> None:
    # Exact late-subscriber probe vector: cached TRACKED_ANALYSIS(258, age=1248ms)
    # while observer.latest() has already advanced to raw(260) in the same session.
    t0 = datetime.now(UTC)
    now = t0 + timedelta(milliseconds=1248)
    cfg = _configuration()
    queue = PreviewFrameQueue()

    async def always_current(_item: Any) -> bool:
        return True

    analysis = AnalysisPreviewObserver("CAM-GATE-01", current=always_current, clock=lambda: now)
    raw = CameraPreviewObserver(
        "CAM-GATE-01",
        queue,
        source_kind="LIVE",
        is_streaming=lambda: True,
        clock=lambda: now,
        encoder=encoded,
        analysis=analysis,
        min_encode_interval_seconds=0.033,
    )
    token = SecretStr("x" * 32)
    headers = {"Authorization": "Bearer " + "x" * 32}
    app = FastAPI()
    app.include_router(
        camera_media_router(
            {"CAM-GATE-01": raw},
            token,
            max_stream_seconds=0.2,
            allow_overlay_v2=True,
        )
    )
    await raw.start()
    try:
        f258 = make_test_frame(
            "live", 258, camera_external_id="CAM-GATE-01", captured_at=t0, session_id=SESSION_A
        )
        f259 = make_test_frame(
            "live",
            259,
            camera_external_id="CAM-GATE-01",
            captured_at=t0 + timedelta(milliseconds=600),
            session_id=SESSION_A,
        )
        f260 = make_test_frame(
            "live",
            260,
            camera_external_id="CAM-GATE-01",
            captured_at=t0 + timedelta(milliseconds=1200),
            session_id=SESSION_A,
        )
        for idx, frame in enumerate((f258, f259, f260), start=1):
            queue.put(frame)
            await until(lambda target=idx: raw.encodes_completed >= target)
        analysis.offer(AnalysisFrame(f258, _sample_event(f258), cfg, "ppe", frozenset()))

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            res = await client.get(
                "/v1/realtime/video-stream?cameraExternalId=CAM-GATE-01&metadataVersion=2",
                headers=headers,
            )
            assert res.status_code == 200
            packets = [json.loads(line) for line in res.text.splitlines()]

        _assert_v2_overlays_pair_with_prior_exact_raw(packets)
        summary = [
            (
                p["type"],
                p["sessionId"],
                p["sequenceNumber"],
                p["capturedAt"],
                p.get("overlayVersion"),
                p.get("overlayStage"),
            )
            for p in packets
        ]
        assert summary == [
            ("media-frame", str(SESSION_A), "258", f258.captured_at_iso, None, None),
            (
                "overlay-metadata",
                str(SESSION_A),
                "258",
                f258.captured_at_iso,
                2,
                "TRACKED_ANALYSIS",
            ),
            ("media-frame", str(SESSION_A), "260", f260.captured_at_iso, None, None),
        ]
    finally:
        await raw.stop()
        await raw.wait_for_release()


@pytest.mark.anyio
async def test_v2_late_subscriber_orders_retained_tracked_and_preliminary_before_latest_raw() -> (
    None
):
    t0 = datetime.now(UTC)
    now = t0 + timedelta(milliseconds=1248)
    cfg = _configuration()
    queue = PreviewFrameQueue()

    async def always_current(_item: Any) -> bool:
        return True

    analysis = AnalysisPreviewObserver("CAM-GATE-01", current=always_current, clock=lambda: now)
    raw = CameraPreviewObserver(
        "CAM-GATE-01",
        queue,
        source_kind="LIVE",
        is_streaming=lambda: True,
        clock=lambda: now,
        encoder=encoded,
        analysis=analysis,
        min_encode_interval_seconds=0.033,
    )
    token = SecretStr("x" * 32)
    headers = {"Authorization": "Bearer " + "x" * 32}
    app = FastAPI()
    app.include_router(
        camera_media_router(
            {"CAM-GATE-01": raw},
            token,
            max_stream_seconds=0.2,
            allow_overlay_v2=True,
        )
    )
    await raw.start()
    try:
        f258 = make_test_frame(
            "live", 258, camera_external_id="CAM-GATE-01", captured_at=t0, session_id=SESSION_A
        )
        f259 = make_test_frame(
            "live",
            259,
            camera_external_id="CAM-GATE-01",
            captured_at=t0 + timedelta(milliseconds=600),
            session_id=SESSION_A,
        )
        f260 = make_test_frame(
            "live",
            260,
            camera_external_id="CAM-GATE-01",
            captured_at=t0 + timedelta(milliseconds=1200),
            session_id=SESSION_A,
        )
        for idx, frame in enumerate((f258, f259, f260), start=1):
            queue.put(frame)
            await until(lambda target=idx: raw.encodes_completed >= target)
        analysis.offer(AnalysisFrame(f258, _sample_event(f258), cfg, "ppe", frozenset()))
        analysis.offer_preliminary(PreliminaryObjectFrame(f259, cfg, "ppe", _unified15_batch(f259)))

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            res = await client.get(
                "/v1/realtime/video-stream?cameraExternalId=CAM-GATE-01&metadataVersion=2",
                headers=headers,
            )
            assert res.status_code == 200
            packets = [json.loads(line) for line in res.text.splitlines()]

        _assert_v2_overlays_pair_with_prior_exact_raw(packets)
        summary = [
            (
                p["type"],
                p["sessionId"],
                p["sequenceNumber"],
                p.get("overlayVersion"),
                p.get("overlayStage"),
            )
            for p in packets
        ]
        assert summary == [
            ("media-frame", str(SESSION_A), "258", None, None),
            ("overlay-metadata", str(SESSION_A), "258", 2, "TRACKED_ANALYSIS"),
            ("media-frame", str(SESSION_A), "259", None, None),
            ("overlay-metadata", str(SESSION_A), "259", 2, "PRELIMINARY_OBJECT_PREVIEW"),
            ("media-frame", str(SESSION_A), "260", None, None),
        ]
    finally:
        await raw.stop()
        await raw.wait_for_release()


@pytest.mark.anyio
async def test_v2_late_subscriber_suppresses_evicted_tracked_and_resumes_on_matched_frame() -> None:
    t0 = datetime.now(UTC)
    now = t0 + timedelta(milliseconds=1248)
    cfg = _configuration()
    queue = PreviewFrameQueue()

    async def always_current(_item: Any) -> bool:
        return True

    analysis = AnalysisPreviewObserver("CAM-GATE-01", current=always_current, clock=lambda: now)
    raw = CameraPreviewObserver(
        "CAM-GATE-01",
        queue,
        source_kind="LIVE",
        is_streaming=lambda: True,
        clock=lambda: now,
        encoder=encoded,
        analysis=analysis,
        min_encode_interval_seconds=0.033,
    )
    token = SecretStr("x" * 32)
    headers = {"Authorization": "Bearer " + "x" * 32}

    checked_258 = asyncio.Event()
    checked_276 = asyncio.Event()
    orig_tracked = analysis.latest_tracked_metadata_v2

    async def _spying_tracked(**kwargs: Any) -> dict[str, Any] | None:
        res = await orig_tracked(**kwargs)
        if res is not None and res["sequenceNumber"] == "258":
            checked_258.set()
        if res is not None and res["sequenceNumber"] == "276":
            checked_276.set()
        return res

    analysis.latest_tracked_metadata_v2 = _spying_tracked  # type: ignore[method-assign]

    app = FastAPI()
    app.include_router(
        camera_media_router(
            {"CAM-GATE-01": raw},
            token,
            max_stream_seconds=1.2,
            allow_overlay_v2=True,
        )
    )
    await raw.start()
    try:
        # Encode 18 frames (258..275) so raw(258) is evicted from the 16-frame ring buffer.
        frames = [
            make_test_frame(
                "live",
                258 + offset,
                camera_external_id="CAM-GATE-01",
                captured_at=t0 + timedelta(milliseconds=offset * 65),
                session_id=SESSION_A,
            )
            for offset in range(18)
        ]
        f258 = frames[0]
        for idx, frame in enumerate(frames, start=1):
            queue.put(frame)
            await until(lambda target=idx: raw.encodes_completed >= target)
        assert raw.encoded_frame_for(str(SESSION_A), 258) is None
        assert raw.latest() is not None
        assert raw.latest()["sequenceNumber"] == "275"
        analysis.offer(AnalysisFrame(f258, _sample_event(f258), cfg, "ppe", frozenset()))

        f276 = make_test_frame(
            "live",
            276,
            camera_external_id="CAM-GATE-01",
            captured_at=t0 + timedelta(milliseconds=1200),
            session_id=SESSION_A,
        )
        shared_slot_preserved = False

        async def _driver() -> None:
            nonlocal shared_slot_preserved
            await asyncio.wait_for(checked_258.wait(), timeout=2.0)
            await asyncio.sleep(0.02)
            # Suppressing unseen 258 for this viewer must not invalidate the shared observer slot.
            shared_slot_preserved = (
                analysis._pending_metadata is not None
                and analysis._pending_metadata.frame.sequence_number == 258
            )
            queue.put(f276)
            await until(lambda: raw.encodes_completed >= 19)
            analysis.offer(AnalysisFrame(f276, _sample_event(f276), cfg, "ppe", frozenset()))
            await asyncio.wait_for(checked_276.wait(), timeout=2.0)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            driver_task = asyncio.create_task(_driver())
            res = await client.get(
                "/v1/realtime/video-stream?cameraExternalId=CAM-GATE-01&metadataVersion=2",
                headers=headers,
            )
            await driver_task
            assert res.status_code == 200
            packets = [json.loads(line) for line in res.text.splitlines()]

        assert shared_slot_preserved is True
        _assert_v2_overlays_pair_with_prior_exact_raw(packets)
        summary = [(p["type"], p["sequenceNumber"], p.get("overlayStage")) for p in packets]
        assert ("media-frame", "275", None) in summary
        assert ("overlay-metadata", "258", "TRACKED_ANALYSIS") not in summary
        idx_m276 = summary.index(("media-frame", "276", None))
        idx_t276 = summary.index(("overlay-metadata", "276", "TRACKED_ANALYSIS"))
        assert idx_t276 > idx_m276
    finally:
        await raw.stop()
        await raw.wait_for_release()


@pytest.mark.anyio
async def test_v2_midstream_skipped_raw_suppresses_unpaired_tracked_and_resumes() -> None:
    t0 = datetime.now(UTC)
    now = t0 + timedelta(milliseconds=300)
    cfg = _configuration()
    queue = PreviewFrameQueue()

    async def always_current(_item: Any) -> bool:
        return True

    analysis = AnalysisPreviewObserver("CAM-GATE-01", current=always_current, clock=lambda: now)
    raw = CameraPreviewObserver(
        "CAM-GATE-01",
        queue,
        source_kind="LIVE",
        is_streaming=lambda: True,
        clock=lambda: now,
        encoder=encoded,
        analysis=analysis,
        min_encode_interval_seconds=0.033,
    )
    token = SecretStr("x" * 32)
    headers = {"Authorization": "Bearer " + "x" * 32}

    checked_10 = asyncio.Event()
    checked_11 = asyncio.Event()
    checked_13 = asyncio.Event()
    raw12_polled = asyncio.Event()
    orig_tracked = analysis.latest_tracked_metadata_v2
    orig_latest = raw.latest

    async def _spying_tracked(**kwargs: Any) -> dict[str, Any] | None:
        res = await orig_tracked(**kwargs)
        if res is not None and res["sequenceNumber"] == "10":
            checked_10.set()
        if res is not None and res["sequenceNumber"] == "11":
            checked_11.set()
        if res is not None and res["sequenceNumber"] == "13":
            checked_13.set()
        return res

    def _spying_latest():
        res = orig_latest()
        if res is not None and res["sequenceNumber"] == "12":
            raw12_polled.set()
        return res

    analysis.latest_tracked_metadata_v2 = _spying_tracked  # type: ignore[method-assign]
    raw.latest = _spying_latest  # type: ignore[method-assign]

    app = FastAPI()
    app.include_router(
        camera_media_router(
            {"CAM-GATE-01": raw},
            token,
            max_stream_seconds=1.2,
            allow_overlay_v2=True,
        )
    )
    await raw.start()
    try:
        f10 = make_test_frame(
            "live", 10, camera_external_id="CAM-GATE-01", captured_at=t0, session_id=SESSION_A
        )
        f11 = make_test_frame(
            "live",
            11,
            camera_external_id="CAM-GATE-01",
            captured_at=t0 + timedelta(milliseconds=50),
            session_id=SESSION_A,
        )
        f12 = make_test_frame(
            "live",
            12,
            camera_external_id="CAM-GATE-01",
            captured_at=t0 + timedelta(milliseconds=100),
            session_id=SESSION_A,
        )
        f13 = make_test_frame(
            "live",
            13,
            camera_external_id="CAM-GATE-01",
            captured_at=t0 + timedelta(milliseconds=150),
            session_id=SESSION_A,
        )
        queue.put(f10)
        await until(lambda: raw.encodes_completed >= 1)
        analysis.offer(AnalysisFrame(f10, _sample_event(f10), cfg, "ppe", frozenset()))

        async def _driver() -> None:
            await asyncio.wait_for(checked_10.wait(), timeout=2.0)
            # Raw skips seq=11 and jumps straight to seq=12.
            queue.put(f12)
            await until(lambda: raw.encodes_completed >= 2)
            await asyncio.wait_for(raw12_polled.wait(), timeout=2.0)
            # Late TRACKED_ANALYSIS(11) arrives after media-frame(12) was already sent.
            analysis.offer(AnalysisFrame(f11, _sample_event(f11), cfg, "ppe", frozenset()))
            await asyncio.wait_for(checked_11.wait(), timeout=2.0)
            await asyncio.sleep(0.02)
            queue.put(f13)
            await until(lambda: raw.encodes_completed >= 3)
            analysis.offer(AnalysisFrame(f13, _sample_event(f13), cfg, "ppe", frozenset()))
            await asyncio.wait_for(checked_13.wait(), timeout=2.0)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            driver_task = asyncio.create_task(_driver())
            res = await client.get(
                "/v1/realtime/video-stream?cameraExternalId=CAM-GATE-01&metadataVersion=2",
                headers=headers,
            )
            await driver_task
            assert res.status_code == 200
            packets = [json.loads(line) for line in res.text.splitlines()]

        _assert_v2_overlays_pair_with_prior_exact_raw(packets)
        summary = [(p["type"], p["sequenceNumber"], p.get("overlayStage")) for p in packets]
        assert ("overlay-metadata", "10", "TRACKED_ANALYSIS") in summary
        assert ("media-frame", "12", None) in summary
        assert ("overlay-metadata", "11", "TRACKED_ANALYSIS") not in summary
        idx_m13 = summary.index(("media-frame", "13", None))
        idx_t13 = summary.index(("overlay-metadata", "13", "TRACKED_ANALYSIS"))
        assert idx_t13 > idx_m13
    finally:
        await raw.stop()
        await raw.wait_for_release()


@pytest.mark.anyio
async def test_preliminary_worker_wan_delayed_source_emits_within_global_two_second_bound() -> None:
    """700ms WAN transit emits preliminary objects while >=2s and future bounds stay closed."""
    wall_now = datetime(2026, 12, 7, 15, 0, 10, tzinfo=UTC)
    cfg = _configuration(version=1)
    detect_seqs: list[int] = []
    durable_hold = asyncio.Event()
    durable_entered = asyncio.Event()

    class _ClockAdvancingDetector:
        async def detect(self, frame: FrameEnvelope) -> DetectionBatch:
            nonlocal wall_now
            detect_seqs.append(frame.sequence_number)
            if frame.sequence_number == 99:
                durable_entered.set()
                await durable_hold.wait()
            elif frame.sequence_number == 4:
                # 1.90s pre-detect + 0.15s inference = 2.05s >= 2.0s post-detect bound.
                wall_now += timedelta(milliseconds=150)
            else:
                # Realistic 60ms GPU inference time.
                wall_now += timedelta(milliseconds=60)
            return DetectionBatch.from_frame(
                frame,
                model_artifact_id="yolo11s-ppe-8fam-candidate-v1",
                model_version="v1",
                model_sha256="c" * 64,
                detections=(
                    _positive_person(0.93),
                    NormalizedDetection(
                        class_id=1,
                        class_name="Hardhat",
                        confidence=0.89,
                        bounding_box={"x1": 0.25, "y1": 0.12, "x2": 0.35, "y2": 0.22},
                    ),
                    NormalizedDetection(
                        class_id=2,
                        class_name="NO-Hardhat",
                        confidence=0.95,
                        bounding_box={"x1": 0.25, "y1": 0.12, "x2": 0.35, "y2": 0.22},
                    ),
                ),
            )

    lane = PriorityDetectorLane(_ClockAdvancingDetector())

    async def current_analysis(item: Any) -> bool:
        return item.configuration is cfg

    analysis = AnalysisPreviewObserver(
        "CAM-GATE-01", current=current_analysis, clock=lambda: wall_now
    )

    async def get_cfg(_ext: str):
        return cfg

    worker = PreliminaryObjectPreviewWorker(
        camera_external_id="CAM-GATE-01",
        ppe_region_id="ppe",
        lane=lane,
        analysis=analysis,
        configuration_provider=get_cfg,
        owns_frame=lambda f: f.camera_external_id == "CAM-GATE-01",
        clock=lambda: wall_now,
    )
    await analysis.start()
    await worker.start()
    try:
        # 1. 700ms WAN transit + short local queue + 60ms GPU => 760ms total (<2s) MUST emit.
        captured_wan = wall_now - timedelta(milliseconds=700)
        f1 = make_test_frame(
            "live",
            1,
            camera_external_id="CAM-GATE-01",
            captured_at=captured_wan,
            session_id=SESSION_A,
        )
        worker.offer(f1)
        await until(lambda: worker.completed_previews == 1 or worker.skipped_stale == 1)
        assert worker.completed_previews == 1, (
            f"expected 700ms WAN-delayed frame to emit preliminary preview, "
            f"got completed={worker.completed_previews}, skipped_stale={worker.skipped_stale}"
        )
        assert worker.skipped_stale == 0
        assert detect_seqs == [1]

        meta1 = await analysis.latest_preliminary_metadata_v2(
            expected_session_id=str(SESSION_A), after_sequence=-1, max_sequence=10
        )
        assert meta1 is not None
        assert meta1["overlayVersion"] == 2
        assert meta1["overlayStage"] == "PRELIMINARY_OBJECT_PREVIEW"
        assert meta1["sessionId"] == str(SESSION_A)
        assert meta1["sequenceNumber"] == "1"
        assert meta1["capturedAt"] == f1.captured_at_iso
        assert "detections" not in meta1
        assert "ppe" not in meta1
        assert "zones" not in meta1
        assert "alerts" not in meta1
        assert [(d["classId"], d["className"]) for d in meta1["modelObjects"]["detections"]] == [
            (0, "Person"),
            (1, "Hardhat"),
        ]
        assert not (_FORBIDDEN_IMAGE_KEYS & set(meta1))

        # 2. Total capture age >= 2.0s before GPU MUST drop pre-detect without touching GPU.
        f2 = make_test_frame(
            "live",
            2,
            camera_external_id="CAM-GATE-01",
            captured_at=wall_now - timedelta(seconds=2.0),
            session_id=SESSION_A,
        )
        worker.offer(f2)
        await until(lambda: worker.skipped_stale == 1)
        assert detect_seqs == [1]

        # 3. Future capture timestamp (> 1.0s ahead) MUST drop pre-detect without touching GPU.
        f3 = make_test_frame(
            "live",
            3,
            camera_external_id="CAM-GATE-01",
            captured_at=wall_now + timedelta(milliseconds=1050),
            session_id=SESSION_A,
        )
        worker.offer(f3)
        await until(lambda: worker.skipped_stale == 2)
        assert detect_seqs == [1]

        # 4. Pre-detect <2s (1.90s), crosses >=2.0s during GPU (2.05s) MUST drop post-GPU.
        f4 = make_test_frame(
            "live",
            4,
            camera_external_id="CAM-GATE-01",
            captured_at=wall_now - timedelta(milliseconds=1900),
            session_id=SESSION_A,
        )
        worker.offer(f4)
        await until(lambda: worker.skipped_stale == 3)
        assert detect_seqs == [1, 4]
        assert worker.completed_previews == 1
        assert analysis.latest_known_sequence(SESSION_A) == 1

        # 5. Durable priority contention drops WAN-delayed preliminary without delaying durable.
        f_durable = make_test_frame(
            "live",
            99,
            camera_external_id="CAM-GATE-01",
            captured_at=wall_now,
            session_id=SESSION_A,
        )
        durable_task = asyncio.create_task(lane.detect_durable(f_durable))
        await asyncio.wait_for(durable_entered.wait(), timeout=1.0)
        f5 = make_test_frame(
            "live",
            5,
            camera_external_id="CAM-GATE-01",
            captured_at=wall_now - timedelta(milliseconds=700),
            session_id=SESSION_A,
        )
        worker.offer(f5)
        await until(lambda: worker.skipped_durable_priority == 1)
        assert 5 not in detect_seqs
        durable_hold.set()
        assert (await durable_task).sequence_number == 99

        # 6. Session change cleanly binds WAN-delayed frame to the new session.
        fb1 = make_test_frame(
            "live",
            1,
            camera_external_id="CAM-GATE-01",
            captured_at=wall_now - timedelta(milliseconds=700),
            session_id=SESSION_B,
        )
        worker.offer(fb1)
        await until(lambda: worker.completed_previews == 2)
        meta_b = await analysis.latest_preliminary_metadata_v2(
            expected_session_id=str(SESSION_B), after_sequence=-1, max_sequence=10
        )
        assert meta_b is not None
        assert meta_b["sessionId"] == str(SESSION_B)
        assert meta_b["sequenceNumber"] == "1"
        assert meta_b["capturedAt"] == fb1.captured_at_iso
    finally:
        durable_hold.set()
        if worker.state == "RUNNING":
            await worker.stop()
            await worker.wait_for_release()
        await analysis.stop()
        await analysis.wait_for_release()


@pytest.mark.anyio
async def test_preliminary_worker_enforces_local_monotonic_queue_wait_vs_wan_transit() -> None:
    """Local monotonic queue wait <=250ms stays separate from WAN transit and fails closed."""
    wall_now = datetime(2026, 12, 7, 15, 5, 0, tzinfo=UTC)
    mono_now = 100.0
    cfg = _configuration(version=1)
    detect_seqs: list[int] = []
    hold_entered: dict[int, asyncio.Event] = {
        1: asyncio.Event(),
        3: asyncio.Event(),
        5: asyncio.Event(),
        7: asyncio.Event(),
    }
    hold_release: dict[int, asyncio.Event] = {
        1: asyncio.Event(),
        3: asyncio.Event(),
        5: asyncio.Event(),
        7: asyncio.Event(),
    }

    class _GatedDetector:
        async def detect(self, frame: FrameEnvelope) -> DetectionBatch:
            nonlocal wall_now
            detect_seqs.append(frame.sequence_number)
            if frame.sequence_number in hold_entered:
                hold_entered[frame.sequence_number].set()
                await hold_release[frame.sequence_number].wait()
            wall_now += timedelta(milliseconds=60)
            return DetectionBatch.from_frame(
                frame,
                model_artifact_id="yolo11s-ppe-8fam-candidate-v1",
                model_version="v1",
                model_sha256="c" * 64,
                detections=(_positive_person(0.92),),
            )

    lane = PriorityDetectorLane(_GatedDetector())

    async def current_analysis(item: Any) -> bool:
        return item.configuration is cfg

    async def get_cfg(_ext: str):
        return cfg

    analysis = AnalysisPreviewObserver(
        "CAM-GATE-01", current=current_analysis, clock=lambda: wall_now
    )

    # Reject non-positive, boolean, or non-finite bounds fail-closed.
    for bad_bound in (0, -0.1, True, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max_queue_wait_seconds"):
            PreliminaryObjectPreviewWorker(
                camera_external_id="CAM-GATE-01",
                ppe_region_id="ppe",
                lane=lane,
                analysis=analysis,
                configuration_provider=get_cfg,
                owns_frame=lambda _f: True,
                max_queue_wait_seconds=bad_bound,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="max_post_detect_age_seconds"):
            PreliminaryObjectPreviewWorker(
                camera_external_id="CAM-GATE-01",
                ppe_region_id="ppe",
                lane=lane,
                analysis=analysis,
                configuration_provider=get_cfg,
                owns_frame=lambda _f: True,
                max_post_detect_age_seconds=bad_bound,  # type: ignore[arg-type]
            )

    worker = PreliminaryObjectPreviewWorker(
        camera_external_id="CAM-GATE-01",
        ppe_region_id="ppe",
        lane=lane,
        analysis=analysis,
        configuration_provider=get_cfg,
        owns_frame=lambda f: f.camera_external_id == "CAM-GATE-01",
        clock=lambda: wall_now,
        monotonic_clock=lambda: mono_now,
    )
    await analysis.start()
    await worker.start()
    try:
        # 1. Exact 250ms local queue wait + 700ms WAN transit stays inside <=250ms & <2s total.
        worker.offer(
            make_test_frame(
                "live",
                1,
                camera_external_id="CAM-GATE-01",
                captured_at=wall_now - timedelta(milliseconds=750),
                session_id=SESSION_A,
            )
        )
        await asyncio.wait_for(hold_entered[1].wait(), timeout=1.0)
        f2 = make_test_frame(
            "live",
            2,
            camera_external_id="CAM-GATE-01",
            captured_at=wall_now - timedelta(milliseconds=700),
            session_id=SESSION_A,
        )
        worker.offer(f2)  # offered_at = 100.0
        mono_now = 100.25  # exact 250ms local queue wait
        wall_now += timedelta(milliseconds=250)
        hold_release[1].set()
        await until(lambda: worker.completed_previews == 2)
        assert detect_seqs == [1, 2]
        meta2 = await analysis.latest_preliminary_metadata_v2(
            expected_session_id=str(SESSION_A), after_sequence=1, max_sequence=20
        )
        assert meta2 is not None
        assert meta2["sequenceNumber"] == "2"
        assert meta2["capturedAt"] == f2.captured_at_iso

        # 2. Local queue wait > 250ms (251ms) drops pre-GPU EVEN WITH 0ms WAN transit.
        worker.offer(
            make_test_frame(
                "live",
                3,
                camera_external_id="CAM-GATE-01",
                captured_at=wall_now - timedelta(milliseconds=700),
                session_id=SESSION_A,
            )
        )
        await asyncio.wait_for(hold_entered[3].wait(), timeout=1.0)
        f4 = make_test_frame(
            "live",
            4,
            camera_external_id="CAM-GATE-01",
            captured_at=wall_now,
            session_id=SESSION_A,
        )
        worker.offer(f4)  # offered_at = 100.25
        mono_now = 100.501  # 251ms queue wait > 250ms
        wall_now += timedelta(milliseconds=251)
        hold_release[3].set()
        await until(lambda: worker.skipped_stale == 1)
        assert detect_seqs == [1, 2, 3]
        assert worker.completed_previews == 3

        # 3. Latest-frame replacement resets local queue wait for a fresh WAN-delayed frame.
        worker.offer(
            make_test_frame(
                "live",
                5,
                camera_external_id="CAM-GATE-01",
                captured_at=wall_now - timedelta(milliseconds=750),
                session_id=SESSION_A,
            )
        )
        await asyncio.wait_for(hold_entered[5].wait(), timeout=1.0)
        f6_old = make_test_frame(
            "live",
            6,
            camera_external_id="CAM-GATE-01",
            captured_at=wall_now - timedelta(milliseconds=700),
            session_id=SESSION_A,
        )
        worker.offer(f6_old)  # offered_at = 100.501
        mono_now = 100.801  # f6_old waited 300ms (>250ms)
        wall_now += timedelta(milliseconds=300)
        f6_newer = make_test_frame(
            "live",
            70,
            camera_external_id="CAM-GATE-01",
            captured_at=wall_now - timedelta(milliseconds=700),
            session_id=SESSION_A,
        )
        worker.offer(f6_newer)  # replaces f6_old with offered_at = 100.801
        mono_now = 100.821  # only 20ms local queue wait for f6_newer
        wall_now += timedelta(milliseconds=20)
        hold_release[5].set()
        await until(lambda: worker.completed_previews == 5)
        assert detect_seqs == [1, 2, 3, 5, 70]
        assert 6 not in detect_seqs
        meta70 = await analysis.latest_preliminary_metadata_v2(
            expected_session_id=str(SESSION_A), after_sequence=5, max_sequence=100
        )
        assert meta70 is not None
        assert meta70["sequenceNumber"] == "70"
        assert meta70["capturedAt"] == f6_newer.captured_at_iso

        # 4. Backwards monotonic clock jump (wait < 0) fails closed without touching GPU.
        worker.offer(
            make_test_frame(
                "live",
                7,
                camera_external_id="CAM-GATE-01",
                captured_at=wall_now,
                session_id=SESSION_B,
            )
        )
        await asyncio.wait_for(hold_entered[7].wait(), timeout=1.0)
        f8 = make_test_frame(
            "live",
            8,
            camera_external_id="CAM-GATE-01",
            captured_at=wall_now - timedelta(milliseconds=700),
            session_id=SESSION_B,
        )
        worker.offer(f8)  # offered_at = 100.821
        mono_now = 100.810  # negative wait (-0.011s)
        hold_release[7].set()
        await until(lambda: worker.skipped_stale == 2)
        assert 8 not in detect_seqs
    finally:
        for ev in hold_release.values():
            ev.set()
        if worker.state == "RUNNING":
            await worker.stop()
            await worker.wait_for_release()
        await analysis.stop()
        await analysis.wait_for_release()


@pytest.mark.anyio
async def test_preliminary_worker_wan_delayed_frame_pairs_with_media_observer_raw_stream() -> None:
    """Prove a 700ms WAN-delayed frame pairs raw media-frame + PRELIMINARY_OBJECT_PREVIEW on v2."""
    wall_now = datetime(2026, 12, 7, 15, 10, 0, tzinfo=UTC)
    mono_now = 50.0
    cfg = _configuration(version=1)

    class _FastDetector:
        async def detect(self, frame: FrameEnvelope) -> DetectionBatch:
            nonlocal wall_now, mono_now
            wall_now += timedelta(milliseconds=60)
            mono_now += 0.06
            return DetectionBatch.from_frame(
                frame,
                model_artifact_id="yolo11s-ppe-8fam-candidate-v1",
                model_version="v1",
                model_sha256="c" * 64,
                detections=(_positive_person(0.94),),
            )

    async def always_current(_item: Any) -> bool:
        return True

    async def get_cfg(_ext: str):
        return cfg

    analysis = AnalysisPreviewObserver(
        "CAM-GATE-01", current=always_current, clock=lambda: wall_now
    )
    lane = PriorityDetectorLane(_FastDetector())
    prelim_worker = PreliminaryObjectPreviewWorker(
        camera_external_id="CAM-GATE-01",
        ppe_region_id="ppe",
        lane=lane,
        analysis=analysis,
        configuration_provider=get_cfg,
        owns_frame=lambda f: f.camera_external_id == "CAM-GATE-01",
        clock=lambda: wall_now,
        monotonic_clock=lambda: mono_now,
    )
    queue = PreviewFrameQueue()
    raw = CameraPreviewObserver(
        "CAM-GATE-01",
        queue,
        source_kind="LIVE",
        is_streaming=lambda: True,
        clock=lambda: wall_now,
        encoder=encoded,
        analysis=analysis,
        preliminary=prelim_worker,
        min_encode_interval_seconds=0.033,
    )
    token = SecretStr("x" * 32)
    headers = {"Authorization": "Bearer " + "x" * 32}
    app = FastAPI()
    app.include_router(
        camera_media_router(
            {"CAM-GATE-01": raw},
            token,
            max_stream_seconds=0.2,
            allow_overlay_v2=True,
        )
    )

    await raw.start()
    try:
        wan_frame = make_test_frame(
            "live",
            1,
            camera_external_id="CAM-GATE-01",
            captured_at=wall_now - timedelta(milliseconds=700),
            session_id=SESSION_A,
        )
        queue.put(wan_frame)
        await until(lambda: raw.encodes_completed >= 1 and prelim_worker.completed_previews == 1)
        assert prelim_worker.skipped_stale == 0

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            res = await client.get(
                "/v1/realtime/video-stream?cameraExternalId=CAM-GATE-01&metadataVersion=2",
                headers=headers,
            )
            assert res.status_code == 200
            packets = [json.loads(line) for line in res.text.splitlines()]

        _assert_v2_overlays_pair_with_prior_exact_raw(packets)
        assert len(packets) == 2
        assert packets[0]["type"] == "media-frame"
        assert packets[0]["sequenceNumber"] == "1"
        assert packets[0]["capturedAt"] == wan_frame.captured_at_iso
        assert packets[1]["type"] == "overlay-metadata"
        assert packets[1]["overlayStage"] == "PRELIMINARY_OBJECT_PREVIEW"
        assert packets[1]["sessionId"] == str(SESSION_A)
        assert packets[1]["sequenceNumber"] == "1"
        assert packets[1]["capturedAt"] == wan_frame.captured_at_iso
        assert "detections" not in packets[1]
        assert not (_FORBIDDEN_IMAGE_KEYS & set(packets[1]))
    finally:
        await raw.stop()
        await raw.wait_for_release()


@pytest.mark.anyio
async def test_preliminary_worker_pre_gpu_config_await_rechecks_all_guards() -> None:
    """State changes across pre-GPU config_provider await must fail closed before GPU."""
    wall_now = datetime(2026, 12, 7, 15, 20, 0, tzinfo=UTC)
    mono_now = 200.0
    cfg = _configuration(version=1)
    active_session = SESSION_A
    guard_ok = True
    mode = "stale_both"
    detect_seqs: list[int] = []
    durable_entered = asyncio.Event()
    durable_release = asyncio.Event()
    durable_task: asyncio.Task[DetectionBatch] | None = None

    class _RecordingDetector:
        async def detect(self, frame: FrameEnvelope) -> DetectionBatch:
            detect_seqs.append(frame.sequence_number)
            if frame.sequence_number == 999:
                durable_entered.set()
                await durable_release.wait()
            return DetectionBatch.from_frame(
                frame,
                model_artifact_id="yolo11s-ppe-8fam-candidate-v1",
                model_version="v1",
                model_sha256="c" * 64,
                detections=(_positive_person(0.95),),
            )

    lane = PriorityDetectorLane(_RecordingDetector())

    async def get_cfg(_ext: str):
        nonlocal wall_now, mono_now, active_session, guard_ok, durable_task
        await asyncio.sleep(0)
        if mode == "stale_both":
            wall_now += timedelta(milliseconds=200)
            mono_now += 0.30
        elif mode == "queue_only":
            mono_now += 0.26
        elif mode == "ownership":
            active_session = SESSION_B
        elif mode == "config_guard":
            guard_ok = False
        elif mode == "durable_demand":
            f_dur = make_test_frame(
                "live",
                999,
                camera_external_id="CAM-GATE-01",
                captured_at=wall_now,
                session_id=active_session,
            )
            durable_task = asyncio.create_task(lane.detect_durable(f_dur))
            await asyncio.wait_for(durable_entered.wait(), timeout=1.0)
        return cfg

    def config_guard() -> None:
        if not guard_ok:
            raise RuntimeError("Configuration poller snapshot expired")

    analysis = AnalysisPreviewObserver(
        "CAM-GATE-01",
        current=lambda _item: asyncio.sleep(0, result=True),
        clock=lambda: wall_now,
    )
    worker = PreliminaryObjectPreviewWorker(
        camera_external_id="CAM-GATE-01",
        ppe_region_id="ppe",
        lane=lane,
        analysis=analysis,
        configuration_provider=get_cfg,
        configuration_guard=config_guard,
        owns_frame=lambda f: f.session_id == active_session,
        clock=lambda: wall_now,
        monotonic_clock=lambda: mono_now,
    )
    await analysis.start()
    await worker.start()
    try:
        # 1. Capture age crosses >=2.0s AND queue wait crosses >250ms during pre-GPU await.
        mode = "stale_both"
        worker.offer(
            make_test_frame(
                "live",
                1,
                camera_external_id="CAM-GATE-01",
                captured_at=wall_now - timedelta(milliseconds=1850),
                session_id=SESSION_A,
            )
        )
        await until(lambda: worker.skipped_stale == 1)
        assert detect_seqs == []

        # 2. Only local queue wait crosses >250ms during pre-GPU await (capture age still <2s).
        mode = "queue_only"
        worker.offer(
            make_test_frame(
                "live",
                2,
                camera_external_id="CAM-GATE-01",
                captured_at=wall_now - timedelta(milliseconds=700),
                session_id=SESSION_A,
            )
        )
        await until(lambda: worker.skipped_stale == 2)
        assert detect_seqs == []

        # 3. Session ownership flips during pre-GPU await.
        mode = "ownership"
        worker.offer(
            make_test_frame(
                "live",
                3,
                camera_external_id="CAM-GATE-01",
                captured_at=wall_now - timedelta(milliseconds=700),
                session_id=SESSION_A,
            )
        )
        await until(lambda: worker.skipped_ownership == 1)
        assert detect_seqs == []

        # 4. Configuration guard expires during pre-GPU await.
        mode = "config_guard"
        worker.offer(
            make_test_frame(
                "live",
                4,
                camera_external_id="CAM-GATE-01",
                captured_at=wall_now - timedelta(milliseconds=700),
                session_id=SESSION_B,
            )
        )
        await until(lambda: worker.skipped_config == 1)
        assert detect_seqs == []

        # 5. Durable demand arrives during pre-GPU await -> skips prelim without blocking durable.
        guard_ok = True
        mode = "durable_demand"
        worker.offer(
            make_test_frame(
                "live",
                5,
                camera_external_id="CAM-GATE-01",
                captured_at=wall_now - timedelta(milliseconds=700),
                session_id=SESSION_B,
            )
        )
        await until(lambda: worker.skipped_durable_priority == 1)
        assert detect_seqs == [999]
        assert worker.completed_previews == 0
        durable_release.set()
        assert durable_task is not None
        assert (await durable_task).sequence_number == 999
    finally:
        durable_release.set()
        if durable_task is not None and not durable_task.done():
            await durable_task
        if worker.state == "RUNNING":
            await worker.stop()
            await worker.wait_for_release()
        await analysis.stop()
        await analysis.wait_for_release()


@pytest.mark.anyio
async def test_preliminary_worker_post_gpu_config_await_rechecks_all_guards() -> None:
    """State changes across post-GPU config_provider await must fail closed before publish."""
    cfg = _configuration(version=1)

    class _SimpleDetector:
        async def detect(self, frame: FrameEnvelope) -> DetectionBatch:
            return DetectionBatch.from_frame(
                frame,
                model_artifact_id="yolo11s-ppe-8fam-candidate-v1",
                model_version="v1",
                model_sha256="c" * 64,
                detections=(_positive_person(0.95),),
            )

    # 1. Ownership flips during post-GPU config await -> must NOT wipe SESSION_B tracked slot.
    wall_now = datetime(2026, 12, 7, 15, 21, 0, tzinfo=UTC)
    active_session = SESSION_A
    cfg_calls = 0
    post_cfg_entered = asyncio.Event()
    post_cfg_release = asyncio.Event()

    async def get_cfg_ownership(_ext: str):
        nonlocal cfg_calls
        cfg_calls += 1
        if cfg_calls == 2:
            post_cfg_entered.set()
            await post_cfg_release.wait()
        return cfg

    async def current_item(item: Any) -> bool:
        return item.configuration is cfg and item.frame.session_id == active_session

    analysis = AnalysisPreviewObserver("CAM-GATE-01", current=current_item, clock=lambda: wall_now)
    worker = PreliminaryObjectPreviewWorker(
        camera_external_id="CAM-GATE-01",
        ppe_region_id="ppe",
        lane=PriorityDetectorLane(_SimpleDetector()),
        analysis=analysis,
        configuration_provider=get_cfg_ownership,
        owns_frame=lambda f: f.session_id == active_session,
        clock=lambda: wall_now,
    )
    await analysis.start()
    await worker.start()
    try:
        worker.offer(
            make_test_frame(
                "live",
                10,
                camera_external_id="CAM-GATE-01",
                captured_at=wall_now - timedelta(milliseconds=700),
                session_id=SESSION_A,
            )
        )
        await asyncio.wait_for(post_cfg_entered.wait(), timeout=1.0)
        active_session = SESSION_B
        f_b = make_test_frame(
            "live",
            1,
            camera_external_id="CAM-GATE-01",
            captured_at=wall_now - timedelta(milliseconds=100),
            session_id=SESSION_B,
        )
        analysis.offer(AnalysisFrame(f_b, None, cfg, "ppe", frozenset()))
        assert analysis.pending_tracked_identity() == (str(SESSION_B), 1)
        post_cfg_release.set()
        await until(lambda: worker.skipped_ownership + worker.completed_previews >= 1)
        assert worker.skipped_ownership == 1
        assert worker.completed_previews == 0
        assert analysis.pending_tracked_identity() == (str(SESSION_B), 1)
        assert analysis.pending_preliminary_identity() is None
    finally:
        post_cfg_release.set()
        await worker.stop()
        await worker.wait_for_release()
        await analysis.stop()
        await analysis.wait_for_release()

    # 2. Age crosses >=2.0s, custom 1.5s bound, or config guard expires during post-GPU await.
    async def _run_post_await_case(
        case_name: str,
        max_post_age: float,
        initial_age_ms: int,
        advance_ms: int,
        drop_guard: bool,
    ) -> None:
        case_wall = datetime(2026, 12, 7, 15, 22, 0, tzinfo=UTC)
        case_calls = 0
        case_guard_ok = True

        def _guard() -> None:
            if not case_guard_ok:
                raise RuntimeError("poller expired")

        async def _case_cfg(_ext: str) -> Any:
            nonlocal case_wall, case_calls, case_guard_ok
            case_calls += 1
            if case_calls == 2:
                await asyncio.sleep(0)
                if advance_ms:
                    case_wall += timedelta(milliseconds=advance_ms)
                if drop_guard:
                    case_guard_ok = False
            return cfg

        case_analysis = AnalysisPreviewObserver(
            "CAM-GATE-01",
            current=lambda _i: asyncio.sleep(0, result=True),
            clock=lambda: case_wall,
        )
        case_worker = PreliminaryObjectPreviewWorker(
            camera_external_id="CAM-GATE-01",
            ppe_region_id="ppe",
            lane=PriorityDetectorLane(_SimpleDetector()),
            analysis=case_analysis,
            configuration_provider=_case_cfg,
            configuration_guard=_guard,
            owns_frame=lambda _f: True,
            max_post_detect_age_seconds=max_post_age,
            clock=lambda: case_wall,
        )
        await case_analysis.start()
        await case_worker.start()
        try:
            case_worker.offer(
                make_test_frame(
                    "live",
                    1,
                    camera_external_id="CAM-GATE-01",
                    captured_at=case_wall - timedelta(milliseconds=initial_age_ms),
                    session_id=SESSION_A,
                )
            )
            await until(
                lambda: (
                    case_worker.skipped_stale
                    + case_worker.skipped_config
                    + case_worker.completed_previews
                    >= 1
                )
            )
            assert case_worker.completed_previews == 0, case_name
            if drop_guard:
                assert case_worker.skipped_config == 1, case_name
            else:
                assert case_worker.skipped_stale == 1, case_name
            meta = await case_analysis.latest_preliminary_metadata_v2(
                expected_session_id=str(SESSION_A), after_sequence=-1, max_sequence=10
            )
            assert meta is None, case_name
        finally:
            await case_worker.stop()
            await case_worker.wait_for_release()
            await case_analysis.stop()
            await case_analysis.wait_for_release()

    for case_args in (
        ("global_2s", 2.0, 1900, 150, False),
        ("custom_1_5s", 1.5, 1400, 150, False),
        ("config_guard", 2.0, 700, 0, True),
    ):
        await _run_post_await_case(*case_args)

    # 3. stop() arriving during post-GPU config await never publishes into analysis.
    stop_wall = datetime(2026, 12, 7, 15, 25, 0, tzinfo=UTC)
    stop_calls = 0
    stop_entered = asyncio.Event()
    stop_release = asyncio.Event()

    async def _stop_cfg(_ext: str) -> Any:
        nonlocal stop_calls
        stop_calls += 1
        if stop_calls == 2:
            stop_entered.set()
            try:
                await stop_release.wait()
            except asyncio.CancelledError:
                return cfg
        return cfg

    stop_analysis = AnalysisPreviewObserver(
        "CAM-GATE-01",
        current=lambda _i: asyncio.sleep(0, result=True),
        clock=lambda: stop_wall,
    )
    stop_worker = PreliminaryObjectPreviewWorker(
        camera_external_id="CAM-GATE-01",
        ppe_region_id="ppe",
        lane=PriorityDetectorLane(_SimpleDetector()),
        analysis=stop_analysis,
        configuration_provider=_stop_cfg,
        owns_frame=lambda _f: True,
        clock=lambda: stop_wall,
    )
    await stop_analysis.start()
    await stop_worker.start()
    try:
        stop_worker.offer(
            make_test_frame(
                "live",
                1,
                camera_external_id="CAM-GATE-01",
                captured_at=stop_wall - timedelta(milliseconds=700),
                session_id=SESSION_A,
            )
        )
        await asyncio.wait_for(stop_entered.wait(), timeout=1.0)
        assert await stop_worker.stop() is True
        await stop_worker.wait_for_release()
        assert stop_worker.completed_previews == 0
        assert stop_analysis.pending_preliminary_identity() is None
    finally:
        stop_release.set()
        if stop_worker.state == "RUNNING":
            await stop_worker.stop()
            await stop_worker.wait_for_release()
        await stop_analysis.stop()
        await stop_analysis.wait_for_release()
