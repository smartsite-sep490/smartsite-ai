"""Regression tests for track-grounded near-camera duplicate Person suppression."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest

from smartsite_ai.domain.regions import CameraRegionConfiguration
from smartsite_ai.inference.models import (
    DetectionBatch,
    NormalizedBoundingBox,
    NormalizedDetection,
)
from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.pipelines import Mf05Mf06Pipeline, PpePipeline, RestrictedZonePipeline
from smartsite_ai.pipelines.analysis_frame import AnalysisFrame
from smartsite_ai.runtime.analysis_preview import encode_analysis_frame, encode_overlay_metadata
from smartsite_ai.tracking import IoUPersonTracker

SESSION = UUID("00000000-0000-4000-8000-000000000042")
REGION_ID = "00000000-0000-4000-8000-000000000002"
BASE_TIME = datetime(2026, 12, 25, 15, 30, 0, tzinfo=UTC)

REPORTED_BOX_A = (0.061, 0.195, 0.789, 0.985)
REPORTED_BOX_B = (0.186, 0.207, 0.969, 0.989)
_IDENTITY_KEYS = frozenset({"liveFace", "workerName", "actorId", "workerId"})


def _det(
    class_id: int,
    class_name: str,
    bounds: tuple[float, float, float, float],
    confidence: float = 0.85,
) -> NormalizedDetection:
    return NormalizedDetection(
        class_id=class_id,
        class_name=class_name,
        confidence=confidence,
        bounding_box=NormalizedBoundingBox(
            x1=bounds[0],
            y1=bounds[1],
            x2=bounds[2],
            y2=bounds[3],
            coordinate_space="NORMALIZED_0_1",
        ),
    )


def _person(
    bounds: tuple[float, float, float, float], confidence: float = 0.85
) -> NormalizedDetection:
    return _det(0, "Person", bounds, confidence=confidence)


def _frame_and_batch(
    sequence_number: int, *detections: NormalizedDetection
) -> tuple[FrameEnvelope, DetectionBatch]:
    frame = FrameEnvelope(
        stream_id="webcam-01",
        session_id=SESSION,
        camera_external_id="cam-webcam-01",
        captured_at=BASE_TIME + timedelta(milliseconds=sequence_number * 200),
        width=640,
        height=480,
        sequence_number=sequence_number,
        payload=bytes(640 * 480 * 3),
        pixel_format="BGR24",
    )
    batch = DetectionBatch.from_frame(
        frame,
        model_artifact_id="yolo11s-ppe",
        model_version="test-v1",
        model_sha256="a" * 64,
        detections=detections,
    )
    return frame, batch


def _batch(sequence_number: int, *detections: NormalizedDetection) -> DetectionBatch:
    return _frame_and_batch(sequence_number, *detections)[1]


def _full_frame_region() -> CameraRegionConfiguration:
    return CameraRegionConfiguration.model_validate(
        {
            "schemaVersion": "1.0.0",
            "configurationVersion": 1,
            "cameraExternalId": "cam-webcam-01",
            "regions": (
                {
                    "regionId": REGION_ID,
                    "geometryVersion": 1,
                    "coordinateSpace": "NORMALIZED_0_1",
                    "polygon": {"coordinates": ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))},
                },
            ),
        }
    )


def _box_tuple(det: NormalizedDetection) -> tuple[float, float, float, float]:
    box = det.bounding_box
    return (box.x1, box.y1, box.x2, box.y2)


def _assert_no_identity_keys(payload: dict[str, object]) -> None:
    for key in ("detections", "zoneDetections"):
        rows = payload.get(key, ())
        for row in rows:  # type: ignore[union-attr]
            assert _IDENTITY_KEYS.isdisjoint(row.keys())


def test_first_seen_near_camera_pair_is_not_suppressed_by_geometry_alone() -> None:
    raw = _batch(1, _person(REPORTED_BOX_A, 0.88), _person(REPORTED_BOX_B, 0.79))
    default_tracked = IoUPersonTracker().update(raw)
    assert default_tracked.batch is raw
    assert len(default_tracked.persons) == 2

    confirming = IoUPersonTracker(
        new_track_confidence=0.6,
        new_track_confirmation_frames=2,
        association_iou_margin=0.1,
    )
    first = confirming.update(raw)
    assert not first.persons
    assert len(first.provisional_persons) == 2

    # A 1-frame provisional track is NOT yet stable, so frame 2 must not suppress either.
    single_provisional = IoUPersonTracker(
        new_track_confidence=0.6,
        new_track_confirmation_frames=2,
        association_iou_margin=0.1,
    )
    prov1 = single_provisional.update(_batch(1, _person(REPORTED_BOX_A, 0.87)))
    assert not prov1.persons and len(prov1.provisional_persons) == 1
    prov2 = single_provisional.update(
        _batch(2, _person(REPORTED_BOX_A, 0.84), _person(REPORTED_BOX_B, 0.82))
    )
    assert not prov2.persons
    assert len(prov2.provisional_persons) == 2


def test_single_stable_track_deduplicates_split_and_prefers_continuity_over_confidence() -> None:
    tracker = IoUPersonTracker(
        new_track_confidence=0.6,
        new_track_confirmation_frames=2,
        association_iou_margin=0.1,
    )
    assert not tracker.update(_batch(1, _person(REPORTED_BOX_A, 0.87))).persons
    confirmed = tracker.update(_batch(2, _person(REPORTED_BOX_A, 0.89)))
    assert len(confirmed.persons) == 1
    original_track_id = confirmed.persons[0].track_id
    original_segment_id = confirmed.subject_segments[0].segment_id

    # Confidence swaps onto the shifted duplicate box, but continuity keeps REPORTED_BOX_A.
    raw_split = _batch(3, _person(REPORTED_BOX_A, 0.76), _person(REPORTED_BOX_B, 0.91))
    split = tracker.update(raw_split)

    assert split.batch is raw_split
    assert len(raw_split.detections) == 2
    assert [person.track_id for person in split.persons] == [original_track_id]
    assert [seg.segment_id for seg in split.subject_segments] == [original_segment_id]
    assert _box_tuple(split.persons[0].detection) == REPORTED_BOX_A
    assert not split.retired_segments


@pytest.mark.parametrize(
    ("hat_det", "vest_det", "expected_status"),
    [
        (
            _det(1, "Hardhat", (0.34, 0.21, 0.54, 0.38), 0.90),
            _det(3, "Safety Vest", (0.28, 0.44, 0.64, 0.85), 0.87),
            "PRESENT",
        ),
        (
            _det(2, "NO-Hardhat", (0.34, 0.21, 0.54, 0.38), 0.88),
            _det(4, "NO-Safety Vest", (0.28, 0.44, 0.64, 0.85), 0.84),
            "MISSING",
        ),
    ],
)
def test_split_preserves_helmet_vest_and_raw_model_objects_without_live_name(
    hat_det: NormalizedDetection,
    vest_det: NormalizedDetection,
    expected_status: str,
) -> None:
    config = _full_frame_region()
    pipeline = Mf05Mf06Pipeline(
        tracker=IoUPersonTracker(),
        ppe=PpePipeline(),
        zones=RestrictedZonePipeline(),
        ppe_region_id=REGION_ID,
    )
    frame1, batch1 = _frame_and_batch(1, _person(REPORTED_BOX_A, 0.88))
    assert (
        pipeline.process(
            batch1,
            region_configuration=config,
            event_id="00000000-0000-4000-8000-000000000100",
        )
        is not None
    )

    frame2, batch2 = _frame_and_batch(
        2, _person(REPORTED_BOX_A, 0.76), _person(REPORTED_BOX_B, 0.91), hat_det, vest_det
    )
    obs2 = pipeline.observe_frame(
        batch2,
        region_configuration=config,
        event_id="00000000-0000-4000-8000-000000000101",
    )
    persons = [o for o in obs2.observations if o.type == "PERSON"]
    assert [p.track_id for p in persons] == [1]
    assert (
        persons[0].bounding_box.x1,
        persons[0].bounding_box.y1,
        persons[0].bounding_box.x2,
        persons[0].bounding_box.y2,
    ) == REPORTED_BOX_A
    ppe = {o.ppe_item: o.status for o in obs2.observations if o.type == "PPE"}
    assert ppe == {"HARD_HAT": expected_status, "SAFETY_VEST": expected_status}

    analysis = AnalysisFrame(
        frame=frame2,
        observation=obs2,
        configuration=config,
        ppe_region_id=REGION_ID,
        confirmed_ppe_items=frozenset(),
        raw_detections=batch2,
    )
    for payload in (encode_overlay_metadata(analysis), encode_analysis_frame(analysis)):
        raw_person_boxes = [
            (
                d["boundingBox"]["x1"],
                d["boundingBox"]["y1"],
                d["boundingBox"]["x2"],
                d["boundingBox"]["y2"],
            )
            for d in payload["modelObjects"]["detections"]
            if d["className"] == "Person"
        ]
        assert sorted(raw_person_boxes) == sorted([REPORTED_BOX_A, REPORTED_BOX_B])
        _assert_no_identity_keys(payload)


def test_negative_multiple_prior_tracks_reject_suppression_and_omit_live_name() -> None:
    config = _full_frame_region()
    # Case 1: two confirmed prior tracks overlapping reported boxes
    pipeline = Mf05Mf06Pipeline(
        tracker=IoUPersonTracker(),
        ppe=PpePipeline(),
        zones=RestrictedZonePipeline(),
        ppe_region_id=REGION_ID,
    )
    first_obs = pipeline.observe_frame(
        _batch(1, _person((0.02, 0.20, 0.62, 0.98), 0.90), _person((0.38, 0.20, 0.98, 0.99), 0.88)),
        region_configuration=config,
        event_id="00000000-0000-4000-8000-000000000201",
    )
    assert len([o for o in first_obs.observations if o.type == "PERSON"]) == 2

    frame2, batch2 = _frame_and_batch(
        2, _person(REPORTED_BOX_A, 0.89), _person(REPORTED_BOX_B, 0.85)
    )
    second_obs = pipeline.observe_frame(
        batch2,
        region_configuration=config,
        event_id="00000000-0000-4000-8000-000000000202",
    )
    assert len([o for o in second_obs.observations if o.type == "PERSON"]) == 2
    assert len(second_obs.retired_segments) == 2

    analysis = AnalysisFrame(
        frame=frame2,
        observation=second_obs,
        configuration=config,
        ppe_region_id=REGION_ID,
        confirmed_ppe_items=frozenset(),
        raw_detections=batch2,
    )
    meta = encode_overlay_metadata(analysis)
    assert len([d for d in meta["modelObjects"]["detections"] if d["className"] == "Person"]) == 2
    _assert_no_identity_keys(meta)

    # Case 2: one confirmed track plus one overlapping provisional track
    confirming = IoUPersonTracker(
        new_track_confidence=0.6,
        new_track_confirmation_frames=2,
        association_iou_margin=0.1,
    )
    confirming.update(_batch(1, _person(REPORTED_BOX_A, 0.88)))
    confirming.update(_batch(2, _person(REPORTED_BOX_A, 0.88)))
    mixed = confirming.update(
        _batch(3, _person(REPORTED_BOX_A, 0.88), _person((0.79, 0.20, 0.99, 0.99), 0.82))
    )
    assert len(mixed.persons) == 1 and len(mixed.provisional_persons) == 1
    fourth = confirming.update(
        _batch(4, _person(REPORTED_BOX_A, 0.86), _person(REPORTED_BOX_B, 0.84))
    )
    assert len(fourth.persons) + len(fourth.provisional_persons) == 2
    assert len(fourth.retired_segments) == 1


@pytest.mark.parametrize(
    ("anchor_a", "anchor_b"),
    [
        # Both Hardhat centers lie inside shared overlap [0.186..0.789, 0.207..0.985]
        (
            _det(1, "Hardhat", (0.24, 0.22, 0.40, 0.36), 0.88),
            _det(1, "Hardhat", (0.56, 0.22, 0.72, 0.36), 0.86),
        ),
        # Mixed Hardhat + NO-Hardhat disjoint inside shared overlap
        (
            _det(1, "Hardhat", (0.24, 0.22, 0.40, 0.36), 0.88),
            _det(2, "NO-Hardhat", (0.56, 0.22, 0.72, 0.36), 0.84),
        ),
        # Two disjoint Mask anchors inside shared overlap
        (
            _det(11, "Mask", (0.28, 0.30, 0.38, 0.38), 0.85),
            _det(11, "Mask", (0.58, 0.30, 0.68, 0.38), 0.83),
        ),
        # Two disjoint Goggles anchors inside shared overlap
        (
            _det(9, "Goggles", (0.28, 0.26, 0.38, 0.31), 0.85),
            _det(9, "Goggles", (0.58, 0.26, 0.68, 0.31), 0.83),
        ),
        # Two disjoint Safety Vest anchors inside shared overlap
        (
            _det(3, "Safety Vest", (0.22, 0.48, 0.44, 0.80), 0.87),
            _det(3, "Safety Vest", (0.52, 0.48, 0.74, 0.80), 0.85),
        ),
        # Exclusive side-only Hardhat anchors
        (
            _det(1, "Hardhat", (0.08, 0.22, 0.17, 0.34), 0.88),
            _det(1, "Hardhat", (0.80, 0.22, 0.91, 0.34), 0.86),
        ),
    ],
)
def test_negative_distinct_head_or_vest_anchors_in_overlap_prevent_suppression(
    anchor_a: NormalizedDetection,
    anchor_b: NormalizedDetection,
) -> None:
    tracker = IoUPersonTracker()
    assert [
        p.track_id for p in tracker.update(_batch(1, _person(REPORTED_BOX_A, 0.88))).persons
    ] == [1]
    raw_split = _batch(
        2, _person(REPORTED_BOX_A, 0.88), _person(REPORTED_BOX_B, 0.79), anchor_a, anchor_b
    )
    split = tracker.update(raw_split)

    assert split.batch is raw_split
    assert len(split.persons) == 2
    assert len(split.retired_segments) == 1


def test_single_subject_overlapping_helmet_or_multi_family_ppe_still_deduplicates() -> None:
    # Overlapping duplicate/contradictory helmet boxes on the same head (IoU >= 0.15)
    dup_tracker = IoUPersonTracker()
    dup_tracker.update(_batch(1, _person(REPORTED_BOX_A, 0.88)))
    dup_split = dup_tracker.update(
        _batch(
            2,
            _person(REPORTED_BOX_A, 0.76),
            _person(REPORTED_BOX_B, 0.91),
            _det(1, "Hardhat", (0.34, 0.21, 0.54, 0.38), 0.88),
            _det(2, "NO-Hardhat", (0.36, 0.22, 0.56, 0.39), 0.72),
        )
    )
    assert [p.track_id for p in dup_split.persons] == [1]
    assert _box_tuple(dup_split.persons[0].detection) == REPORTED_BOX_A

    # Single subject wearing Hardhat + Goggles + Mask + Safety Vest (different families)
    multi_tracker = IoUPersonTracker()
    multi_tracker.update(_batch(1, _person(REPORTED_BOX_A, 0.88)))
    multi_split = multi_tracker.update(
        _batch(
            2,
            _person(REPORTED_BOX_A, 0.76),
            _person(REPORTED_BOX_B, 0.91),
            _det(1, "Hardhat", (0.34, 0.21, 0.54, 0.38), 0.90),
            _det(9, "Goggles", (0.38, 0.28, 0.50, 0.33), 0.85),
            _det(11, "Mask", (0.38, 0.33, 0.50, 0.39), 0.84),
            _det(3, "Safety Vest", (0.28, 0.44, 0.64, 0.85), 0.87),
        )
    )
    assert [p.track_id for p in multi_split.persons] == [1]
    assert _box_tuple(multi_split.persons[0].detection) == REPORTED_BOX_A


@pytest.mark.parametrize(
    ("first_bounds", "second_bounds"),
    [
        ((0.15, 0.15, 0.50, 0.85), (0.22, 0.16, 0.57, 0.85)),  # high IoU, non-near-camera
        ((0.02, 0.18, 0.54, 0.98), (0.46, 0.19, 0.98, 0.99)),  # side-by-side near camera
        ((0.02, 0.18, 0.64, 0.98), (0.36, 0.19, 0.98, 0.99)),  # tight shoulder-to-shoulder
        ((0.06, 0.18, 0.78, 0.99), (0.18, 0.12, 0.68, 0.82)),  # front + smaller person behind
    ],
)
def test_negative_non_duplicate_geometry_never_merges_even_with_prior_track(
    first_bounds: tuple[float, float, float, float],
    second_bounds: tuple[float, float, float, float],
) -> None:
    tracker = IoUPersonTracker()
    tracker.update(_batch(1, _person(first_bounds, 0.90)))
    second = tracker.update(_batch(2, _person(first_bounds, 0.90), _person(second_bounds, 0.86)))
    assert len(second.persons) == 2


def test_negative_missed_frame_stale_prior_track_does_not_suppress() -> None:
    tracker = IoUPersonTracker(max_missed_frames=1)
    tracker.update(_batch(1, _person(REPORTED_BOX_A, 0.88)))
    assert tracker.update(_batch(2)).persons == ()

    third = tracker.update(_batch(3, _person(REPORTED_BOX_A, 0.88), _person(REPORTED_BOX_B, 0.79)))
    assert len(third.persons) == 2
