"""Regression tests for unobservable/edge-clipped person guard on MISSING PPE."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from test_ppe_pipeline import batch, detection, region

from smartsite_ai.inference.models import DetectionBatch, NormalizedDetection
from smartsite_ai.inference.ppe_profiles import UNIFIED_PPE_15_PROFILE
from smartsite_ai.pipelines.ppe import PpePipeline
from smartsite_ai.pipelines.ppe_temporal import TemporalPpeCandidateGate
from smartsite_ai.tracking import IoUPersonTracker
from smartsite_ai.tracking.models import TrackedFrame, TrackedPerson

SESSION = UUID("00000000-0000-4000-8000-000000000110")


def _seq_batch(
    sequence_number: int, captured_at: datetime, *detections: NormalizedDetection
) -> DetectionBatch:
    return DetectionBatch(
        stream_id="edge-fragment-guard-test",
        session_id=SESSION,
        camera_external_id="camera-01",
        captured_at=captured_at,
        frame_width=640,
        frame_height=480,
        sequence_number=sequence_number,
        model_artifact_id="fake-detector",
        model_version="test",
        model_sha256="a" * 64,
        detections=detections,
    )


def _inside_box(
    person_bounds: tuple[float, float, float, float],
    rx1: float,
    ry1: float,
    rx2: float,
    ry2: float,
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = person_bounds
    w = x2 - x1
    h = y2 - y1
    return (x1 + w * rx1, y1 + h * ry1, x1 + w * rx2, y1 + h * ry2)


@pytest.mark.parametrize(
    ("case_label", "person_bounds"),
    [
        # Real-deploy 1105fc6a BOTTOM_LEFT_TINY_EDGE spam (#2,#3,#6,#7,#9,#11-#15,#19,#20)
        ("ep2_trk7", (0.0000, 0.8105, 0.1099, 0.9989)),
        ("ep3_trk9", (0.0001, 0.8378, 0.1024, 0.9994)),
        ("ep6_trk24", (0.0002, 0.8107, 0.1218, 0.9983)),
        ("ep7_trk25", (0.0000, 0.8097, 0.1179, 0.9979)),
        ("ep9_trk33", (0.0002, 0.8047, 0.1056, 0.9990)),
        ("ep11_trk38", (0.0158, 0.8698, 0.1407, 0.9991)),
        ("ep12_trk40_sub_min_height", (0.0708, 0.9323, 0.1270, 0.9997)),
        ("ep13_trk51", (0.0000, 0.8721, 0.0814, 0.9988)),
        ("ep14_trk54", (0.0002, 0.8705, 0.0783, 0.9987)),
        ("ep15_trk55", (0.0001, 0.8721, 0.0814, 0.9991)),
        ("ep19_trk63", (0.0000, 0.8680, 0.0877, 0.9990)),
        ("ep20_trk67", (0.0003, 0.8642, 0.0695, 0.9989)),
        # Top/right clipped shallow head/shoulder sliver (h=0.14)
        ("top_edge_shallow_sliver", (0.30, 0.00, 0.65, 0.14)),
        ("right_corner_tiny_fragment", (0.89, 0.82, 0.999, 0.999)),
        # Interior box below minimum_observable_person_height (h=0.07 < 0.10)
        ("interior_sub_min_height", (0.45, 0.45, 0.50, 0.52)),
    ],
)
def test_unobservable_or_tiny_edge_clipped_person_abstains_from_missing_ppe(
    case_label: str, person_bounds: tuple[float, float, float, float]
) -> None:
    """Explicit NO-* boxes on tiny/edge-clipped unobservable fragments must stay UNKNOWN."""
    pipeline = PpePipeline.for_supplemental_profile(
        "nov26-12", emit_negatives=True, allow_mask=True
    )
    tracked = IoUPersonTracker().update(
        batch(
            detection("Person", person_bounds, 0.85),
            detection("NO-Hardhat", _inside_box(person_bounds, 0.15, 0.05, 0.85, 0.35), 0.78),
            detection("NO-Safety Vest", _inside_box(person_bounds, 0.15, 0.35, 0.85, 0.85), 0.76),
            detection("NO-Mask", _inside_box(person_bounds, 0.20, 0.15, 0.80, 0.45), 0.74),
        )
    )
    assert len(tracked.persons) == 1, case_label
    assert pipeline.process(tracked, region()) == (), case_label
    assert pipeline.process_camera(tracked, (), ("HARD_HAT", "SAFETY_VEST", "MASK")) == (), (
        case_label
    )


def test_flickering_bottom_left_edge_fragment_produces_zero_confirmed_candidates() -> None:
    """Reproduce repeated LOST_TRACK corner flicker -> zero confirmed alerts."""
    pipeline = PpePipeline.for_supplemental_profile(
        "nov26-12", emit_negatives=True, allow_mask=True
    )
    tracker = IoUPersonTracker(new_track_confirmation_frames=2, new_track_confidence=0.6)
    gate = TemporalPpeCandidateGate(confirmation_frames=2, allow_mask=True)
    obs_region = region()
    t0 = datetime(2026, 12, 9, 9, 50, 25, tzinfo=UTC)

    fragment = (0.0001, 0.8378, 0.1024, 0.9994)
    confirmed_all = []
    # Two flicker cycles separated by an empty frame (3 frames present, 1 missing, 3 frames present)
    for seq, present in (
        (1, True),
        (2, True),
        (3, True),
        (4, False),
        (5, True),
        (6, True),
        (7, True),
    ):
        captured_at = t0 + timedelta(milliseconds=seq * 500)
        dets = (
            (
                detection("Person", fragment, 0.86),
                detection("NO-Hardhat", _inside_box(fragment, 0.15, 0.05, 0.85, 0.35), 0.72),
                detection("NO-Safety Vest", _inside_box(fragment, 0.15, 0.35, 0.85, 0.85), 0.70),
            )
            if present
            else ()
        )
        tracked = tracker.update(_seq_batch(seq, captured_at, *dets))
        observations = pipeline.process(tracked, obs_region)
        assert observations == ()
        confirmed_all.extend(
            gate.update(
                stream_id="edge-fragment-guard-test",
                session_id=SESSION,
                observed_at=captured_at,
                active_track_ids=tuple(p.track_id for p in tracked.persons),
                observations=observations,
            )
        )
    assert confirmed_all == []


@pytest.mark.parametrize(
    ("case_label", "person_bounds"),
    [
        # Real foreground & edge-touching people from 1105fc6a (must keep all 3 good classes!)
        ("fg_main_ep1", (0.4183, 0.3439, 0.8408, 0.9898)),
        ("fg_main_ep16_top_bottom_edge", (0.1816, 0.0000, 0.9593, 0.9891)),
        ("right_person_ep8", (0.6178, 0.3811, 0.9995, 0.9898)),
        ("left_person_ep10", (0.0023, 0.0089, 0.3958, 0.9915)),
        # V03 native portrait 270x480 valid worker touching left & bottom edges
        ("v03_native_portrait", (0.001, 0.335, 0.420, 0.998)),
        # Distant full-body unclipped worker fully inside frame (h=0.17 >= 0.10, not edge-clipped)
        ("distant_unclipped_worker", (0.40, 0.35, 0.50, 0.52)),
        # Tall worker near left edge (h=0.55, area=0.055)
        ("tall_edge_worker", (0.00, 0.25, 0.10, 0.80)),
    ],
)
def test_valid_observable_people_preserve_hardhat_vest_mask_missing_observations(
    case_label: str, person_bounds: tuple[float, float, float, float]
) -> None:
    """Preserve Hardhat/Safety Vest/Mask for real foreground, edge-touching, and distant people."""
    pipeline = PpePipeline.for_supplemental_profile(
        "nov26-12", emit_negatives=True, allow_mask=True
    )
    tracked = IoUPersonTracker().update(
        batch(
            detection("Person", person_bounds, 0.90),
            detection("NO-Hardhat", _inside_box(person_bounds, 0.25, 0.05, 0.75, 0.25), 0.85),
            detection("NO-Safety Vest", _inside_box(person_bounds, 0.20, 0.35, 0.80, 0.75), 0.85),
            detection("NO-Mask", _inside_box(person_bounds, 0.30, 0.15, 0.70, 0.35), 0.85),
        )
    )
    observations = pipeline.process(tracked, region())
    assert {(o.ppe_item, o.status) for o in observations} == {
        ("HARD_HAT", "MISSING"),
        ("SAFETY_VEST", "MISSING"),
        ("MASK", "MISSING"),
    }, case_label


def test_two_real_people_stay_distinct_while_corner_fragment_abstains() -> None:
    """Two real people keep independent observations while corner fragment stays UNKNOWN."""
    pipeline = PpePipeline.for_model_profile(UNIFIED_PPE_15_PROFILE, allow_mask=True)
    fg = detection("Person", (0.18, 0.25, 0.60, 0.99), 0.90)
    bg = detection("Person", (0.65, 0.35, 0.99, 0.99), 0.88)
    corner = detection("Person", (0.00, 0.81, 0.11, 0.999), 0.80)
    frame = TrackedFrame(
        batch=batch(
            fg,
            bg,
            corner,
            detection("NO-Hardhat", (0.30, 0.28, 0.48, 0.42), 0.85),
            detection("Mask", (0.32, 0.38, 0.46, 0.50), 0.88),
            detection("NO-Safety Vest", (0.72, 0.55, 0.92, 0.85), 0.82),
            detection("NO-Hardhat", (0.02, 0.83, 0.09, 0.91), 0.75),
            detection("NO-Safety Vest", (0.02, 0.90, 0.09, 0.98), 0.74),
        ),
        persons=(TrackedPerson(1, fg), TrackedPerson(2, bg), TrackedPerson(3, corner)),
    )
    observations = pipeline.process(frame, region())
    assert {(o.track_id, o.ppe_item, o.status) for o in observations} == {
        (1, "HARD_HAT", "MISSING"),
        (1, "MASK", "PRESENT"),
        (2, "SAFETY_VEST", "MISSING"),
    }


def test_edge_fragment_preserves_present_and_fail_closed_contradiction_and_ambiguity() -> None:
    """Keep PRESENT, fail-closed Hardhat+NO-Hardhat conflict, and multi-person ambiguity."""
    pipeline = PpePipeline.for_model_profile(UNIFIED_PPE_15_PROFILE, allow_mask=True)
    corner_bounds = (0.00, 0.82, 0.11, 0.999)

    # 1. Contradictory Hardhat + NO-Hardhat on corner fragment -> MUST stay UNKNOWN
    contradictory = IoUPersonTracker().update(
        batch(
            detection("Person", corner_bounds, 0.85),
            detection("Hardhat", _inside_box(corner_bounds, 0.15, 0.05, 0.85, 0.40), 0.80),
            detection("NO-Hardhat", _inside_box(corner_bounds, 0.15, 0.05, 0.85, 0.40), 0.78),
        )
    )
    assert pipeline.process(contradictory, region()) == ()

    # 2. Uncontradicted positive PRESENT on corner fragment stays preserved
    present_only = IoUPersonTracker().update(
        batch(
            detection("Person", corner_bounds, 0.85),
            detection("Hardhat", _inside_box(corner_bounds, 0.15, 0.05, 0.85, 0.40), 0.85),
        )
    )
    assert [(o.ppe_item, o.status) for o in pipeline.process(present_only, region())] == [
        ("HARD_HAT", "PRESENT")
    ]

    # 3. Tiny edge competitor overlapping a PPE box with a valid neighbor blocks ambiguity
    valid_neighbor = detection("Person", (0.05, 0.20, 0.55, 0.99), 0.92)
    corner_competitor = detection("Person", (0.00, 0.82, 0.14, 0.999), 0.80)
    shared_no_vest = detection("NO-Safety Vest", (0.06, 0.85, 0.13, 0.96), 0.75)
    ambiguous = TrackedFrame(
        batch=batch(valid_neighbor, corner_competitor, shared_no_vest),
        persons=(TrackedPerson(1, valid_neighbor), TrackedPerson(2, corner_competitor)),
    )
    assert pipeline.process(ambiguous, region()) == ()


@pytest.mark.parametrize(
    ("case_label", "person_bounds"),
    [
        # Near-edge clipped slivers where x1 > 0 and y2 < 1 bypass legacy strict 0/1 check!
        ("ep3_trk9_near_edge", (0.0001, 0.8378, 0.1024, 0.9994)),
        ("ep6_trk24_near_edge", (0.0002, 0.8107, 0.1218, 0.9983)),
        ("ep9_trk33_near_edge", (0.0002, 0.8047, 0.1056, 0.9990)),
        ("ep11_trk38_near_edge", (0.0158, 0.8698, 0.1407, 0.9991)),
        ("ep12_trk40_sub_min_height", (0.0708, 0.9323, 0.1270, 0.9997)),
        ("ep14_trk54_near_edge", (0.0002, 0.8705, 0.0783, 0.9987)),
        ("ep15_trk55_near_edge", (0.0001, 0.8721, 0.0814, 0.9991)),
        ("ep20_trk67_near_edge", (0.0003, 0.8642, 0.0695, 0.9989)),
        ("top_edge_shallow_sliver_near_edge", (0.30, 0.005, 0.65, 0.145)),
        ("right_corner_tiny_fragment_near_edge", (0.89, 0.82, 0.999, 0.999)),
        ("interior_sub_min_height", (0.45, 0.45, 0.50, 0.52)),
        # Legacy strict 0.0 boundary still abstains for absence-based emit_missing=True
        ("legacy_zero_edge_tall_box", (0.00, 0.10, 0.20, 0.80)),
    ],
)
def test_emit_missing_fallback_without_explicit_negatives_abstains_on_clipped_slivers(
    case_label: str, person_bounds: tuple[float, float, float, float]
) -> None:
    """Legacy emit_missing=True applies the same unobservable/edge-sliver guard."""
    pipeline = PpePipeline(emit_missing=True)
    tracked = IoUPersonTracker().update(batch(detection("Person", person_bounds, 0.85)))
    assert len(tracked.persons) == 1, case_label
    assert pipeline.process(tracked, region()) == (), case_label
    assert pipeline.process_camera(tracked, (), ("HARD_HAT", "SAFETY_VEST")) == (), case_label


@pytest.mark.parametrize(
    ("case_label", "person_bounds"),
    [
        ("normal_interior_worker", (0.20, 0.10, 0.50, 0.85)),
        ("distant_unclipped_worker", (0.40, 0.35, 0.50, 0.52)),
    ],
)
def test_emit_missing_fallback_preserves_observable_interior_and_distant_workers(
    case_label: str, person_bounds: tuple[float, float, float, float]
) -> None:
    """Legacy emit_missing=True still reports MISSING for observable interior/distant people."""
    pipeline = PpePipeline(emit_missing=True)
    tracked = IoUPersonTracker().update(batch(detection("Person", person_bounds, 0.90)))
    observations = pipeline.process(tracked, region())
    assert {(o.ppe_item, o.status) for o in observations} == {
        ("HARD_HAT", "MISSING"),
        ("SAFETY_VEST", "MISSING"),
    }, case_label
