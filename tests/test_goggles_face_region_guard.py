"""Regression tests for upper-half person guard on NO-Goggles (MISSING) observations."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from test_ppe_pipeline import batch, detection, region

from smartsite_ai.inference.models import DetectionBatch, NormalizedDetection
from smartsite_ai.inference.ppe_profiles import NATIVE_PPE_10_PROFILE, UNIFIED_PPE_15_PROFILE
from smartsite_ai.pipelines.ppe import PpePipeline
from smartsite_ai.pipelines.ppe_temporal import TemporalPpeCandidateGate
from smartsite_ai.tracking import IoUPersonTracker
from smartsite_ai.tracking.models import TrackedFrame, TrackedPerson

SESSION = UUID("00000000-0000-4000-8000-000000000042")


def _seq_batch(
    sequence_number: int, captured_at: datetime, *detections: NormalizedDetection
) -> DetectionBatch:
    return DetectionBatch(
        stream_id="goggles-guard-test",
        session_id=SESSION,
        camera_external_id="camera-01",
        captured_at=captured_at,
        frame_width=1280,
        frame_height=720,
        sequence_number=sequence_number,
        model_artifact_id="fake-detector",
        model_version="test",
        model_sha256="a" * 64,
        detections=detections,
    )


def test_mouth_beard_no_goggles_v02_f1835_sequence_stays_unknown_and_never_confirms() -> None:
    """Reproduce V02 scan_hit_60s (f1820, f1828, f1835 @ 60.727-61.228s) mouth/beard NO-Goggles."""
    pipeline = PpePipeline.for_supplemental_profile(
        "nov26-12", emit_negatives=True, allow_mask=True
    )
    tracker = IoUPersonTracker(new_track_confirmation_frames=1)
    gate = TemporalPpeCandidateGate(confirmation_frames=3, allow_mask=True)
    obs_region = region()
    t0 = datetime(2026, 12, 7, 5, 53, 0, tzinfo=UTC)

    # Exact normalized (person, NO-Goggles) geometry from V02 f1820, f1828, f1835:
    v02_frames = (
        (1, 727, (0.254, 0.002, 0.978, 0.982), (0.441, 0.628, 0.634, 0.731), 0.2791),
        (2, 994, (0.255, 0.004, 0.992, 0.981), (0.431, 0.472, 0.650, 0.627), 0.3915),
        (3, 1228, (0.235, 0.000, 0.995, 0.983), (0.473, 0.608, 0.689, 0.693), 0.3394),
    )

    for seq, ms, person_bounds, ng_bounds, conf in v02_frames:
        captured_at = t0 + timedelta(milliseconds=ms)
        tracked = tracker.update(
            _seq_batch(
                seq,
                captured_at,
                detection("Person", person_bounds, 0.92),
                detection("NO-Goggles", ng_bounds, conf),
            )
        )
        assert len(tracked.persons) == 1
        region_obs = pipeline.process(tracked, obs_region)
        camera_obs = pipeline.process_camera(tracked, (), ("GOGGLES",))
        assert region_obs == ()
        assert camera_obs == ()

        confirmed = gate.update(
            stream_id="goggles-guard-test",
            session_id=SESSION,
            observed_at=captured_at,
            active_track_ids=tuple(p.track_id for p in tracked.persons),
            observations=region_obs,
        )
        assert confirmed == ()


def test_eye_region_no_goggles_v03_f97_sequence_still_confirms_with_mask() -> None:
    """Preserve V03 window_3_to_9s (f97, f105, f112 @ 3.237-3.737s) true positive."""
    pipeline = PpePipeline.for_supplemental_profile(
        "nov26-12", emit_negatives=True, allow_mask=True
    )
    tracker = IoUPersonTracker(new_track_confirmation_frames=1)
    gate = TemporalPpeCandidateGate(confirmation_frames=3, allow_mask=True)
    obs_region = region()
    t0 = datetime(2026, 12, 7, 5, 52, 3, tzinfo=UTC)

    # Exact normalized (person, NO-Goggles, NO-Mask) geometry from V03 f97, f105, f112:
    v03_frames = (
        (
            1,
            237,
            (0.001, 0.335, 0.420, 0.998),
            (0.145, 0.429, 0.246, 0.454),
            0.5526,
            (0.040, 0.328, 0.262, 0.519),
            0.8709,
        ),
        (
            2,
            504,
            (0.000, 0.343, 0.554, 0.998),
            (0.245, 0.438, 0.349, 0.467),
            0.4326,
            (0.126, 0.334, 0.363, 0.531),
            0.7479,
        ),
        (
            3,
            737,
            (0.021, 0.305, 0.665, 0.998),
            (0.323, 0.409, 0.429, 0.434),
            0.3502,
            (0.190, 0.293, 0.450, 0.502),
            0.7051,
        ),
    )

    confirmed_all = []
    for seq, ms, p_bounds, ng_bounds, ng_conf, nm_bounds, nm_conf in v03_frames:
        captured_at = t0 + timedelta(milliseconds=ms)
        tracked = tracker.update(
            _seq_batch(
                seq,
                captured_at,
                detection("Person", p_bounds, 0.89),
                detection("NO-Goggles", ng_bounds, ng_conf),
                detection("NO-Mask", nm_bounds, nm_conf),
            )
        )
        observations = pipeline.process(tracked, obs_region)
        assert {(o.ppe_item, o.status) for o in observations} == {
            ("GOGGLES", "MISSING"),
            ("MASK", "MISSING"),
        }
        confirmed_all.extend(
            gate.update(
                stream_id="goggles-guard-test",
                session_id=SESSION,
                observed_at=captured_at,
                active_track_ids=tuple(p.track_id for p in tracked.persons),
                observations=observations,
            )
        )

    assert {(c.track_id, c.ppe_item) for c in confirmed_all} == {(1, "GOGGLES"), (1, "MASK")}


@pytest.mark.parametrize(
    ("label", "person_bounds", "goggles_bounds", "expected"),
    [
        # Full-body standing Goggles (rel_cy=0.085) -> preserved
        ("Goggles", (0.200, 0.013, 0.488, 0.974), (0.316, 0.072, 0.390, 0.118), "PRESENT"),
        # Chest-up portrait G01 Goggles (rel_cy=0.317) -> preserved
        ("Goggles", (0.241, 0.122, 0.887, 0.989), (0.417, 0.327, 0.655, 0.468), "PRESENT"),
        # Head-only close-up eye NO-Goggles V02 f1259 (rel_cy=0.317) -> preserved
        ("NO-Goggles", (0.354, 0.004, 0.996, 0.982), (0.639, 0.279, 0.795, 0.349), "MISSING"),
        # Head-only close-up / bent-head eye at rel_cy=0.45 (still in upper half) -> preserved
        ("NO-Goggles", (0.20, 0.00, 0.80, 1.00), (0.40, 0.42, 0.60, 0.48), "MISSING"),
        # Positive Goggles is not dropped by the NO-Goggles guard even in tight head crops
        ("Goggles", (0.20, 0.00, 0.80, 1.00), (0.40, 0.42, 0.60, 0.50), "PRESENT"),
        # Lower-half boundary just below vertical midpoint (rel_cy=0.51) -> UNKNOWN
        ("NO-Goggles", (0.20, 0.00, 0.80, 1.00), (0.40, 0.48, 0.60, 0.54), None),
        # Lower-half mouth/beard NO-Goggles (rel_cy=0.66) -> UNKNOWN
        ("NO-Goggles", (0.235, 0.000, 0.995, 0.983), (0.473, 0.608, 0.689, 0.693), None),
    ],
)
def test_no_goggles_upper_half_boundary_and_positive_goggles_preservation(
    label: str,
    person_bounds: tuple[float, float, float, float],
    goggles_bounds: tuple[float, float, float, float],
    expected: str | None,
) -> None:
    pipeline = PpePipeline.for_model_profile(NATIVE_PPE_10_PROFILE)
    tracked = IoUPersonTracker().update(
        batch(detection("Person", person_bounds, 0.9), detection(label, goggles_bounds, 0.6))
    )
    observations = pipeline.process(tracked, region())
    if expected is None:
        assert observations == ()
    else:
        assert [(o.ppe_item, o.status) for o in observations] == [("GOGGLES", expected)]


def test_lower_half_no_goggles_neither_shadows_eye_no_goggles_nor_conflicts_with_eye_goggles() -> (
    None
):
    """A mouth/lower-half NO-Goggles FP must not shadow eye NO-Goggles or poison eye Goggles."""
    pipeline = PpePipeline.for_model_profile(NATIVE_PPE_10_PROFILE)
    person = detection("Person", (0.20, 0.10, 0.80, 0.90), 0.95)
    eye_no_goggles = detection("NO-Goggles", (0.38, 0.20, 0.58, 0.26), 0.40)  # rel_cy=0.1625
    mouth_no_goggles = detection("NO-Goggles", (0.38, 0.60, 0.58, 0.68), 0.85)  # rel_cy=0.675
    eye_goggles = detection("Goggles", (0.38, 0.20, 0.58, 0.26), 0.60)

    # Eye NO-Goggles wins even when lower-half NO-Goggles has higher confidence.
    tracked_both_ng = IoUPersonTracker().update(batch(person, eye_no_goggles, mouth_no_goggles))
    obs_ng = pipeline.process(tracked_both_ng, region())
    assert [(o.ppe_item, o.status, o.confidence) for o in obs_ng] == [("GOGGLES", "MISSING", 0.40)]

    # Mouth NO-Goggles does not falsely cancel genuine eye Goggles.
    tracked_eye_g = IoUPersonTracker().update(batch(person, eye_goggles, mouth_no_goggles))
    obs_g = pipeline.process(tracked_eye_g, region())
    assert [(o.ppe_item, o.status) for o in obs_g] == [("GOGGLES", "PRESENT")]

    # Genuine upper-half conflict still abstains as UNKNOWN.
    conflicted = IoUPersonTracker().update(batch(person, eye_no_goggles, eye_goggles))
    assert pipeline.process(conflicted, region()) == ()


def test_upper_half_guard_preserves_fail_closed_multi_person_ambiguity_and_other_ppe() -> None:
    """Multi-person overlap stays UNKNOWN; non-GOGGLES items remain unaffected in lower body."""
    pipeline = PpePipeline.for_model_profile(UNIFIED_PPE_15_PROFILE, allow_mask=True)

    # Tall person A in back (y=0.05..0.95) + shorter person B in front (y=0.35..0.95).
    # NO-Goggles at y=0.52..0.56 sits in A's lower torso AND B's eyes -> must remain UNKNOWN.
    person_a = detection("Person", (0.20, 0.05, 0.70, 0.95), 0.95)
    person_b = detection("Person", (0.25, 0.35, 0.65, 0.95), 0.92)
    overlap_ng = detection("NO-Goggles", (0.38, 0.52, 0.52, 0.56), 0.65)
    frame = TrackedFrame(
        batch=batch(person_a, person_b, overlap_ng),
        persons=(TrackedPerson(1, person_a), TrackedPerson(2, person_b)),
    )
    assert pipeline.process(frame, region()) == ()

    # Other PPE items on lower body / torso / lower face are unaffected on a single person.
    single = IoUPersonTracker().update(
        batch(
            detection("Person", (0.20, 0.10, 0.60, 0.90), 0.95),
            detection("NO-Safety Vest", (0.26, 0.42, 0.54, 0.68), 0.90),  # rel_cy=0.56
            detection("NO-Gloves", (0.22, 0.52, 0.30, 0.62), 0.88),  # rel_cy=0.59
            detection("NO-Boots", (0.26, 0.78, 0.52, 0.89), 0.87),  # rel_cy=0.92
            detection("Mask", (0.30, 0.40, 0.50, 0.52), 0.85),  # rel_cy=0.45
            detection("NO-Goggles", (0.32, 0.60, 0.48, 0.66), 0.50),  # rel_cy=0.66 -> UNKNOWN
        )
    )
    observations = pipeline.process(single, region())
    assert {(o.ppe_item, o.status) for o in observations} == {
        ("SAFETY_VEST", "MISSING"),
        ("GLOVES", "MISSING"),
        ("BOOTS", "MISSING"),
        ("MASK", "PRESENT"),
    }
