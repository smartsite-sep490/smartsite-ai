"""RED/GREEN regressions for bounded BOOTS/NO-Boots upper-body spatial guard."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

import pytest
from test_ppe_pipeline import batch, detection, region

from smartsite_ai.domain.regions import CameraRegionConfiguration
from smartsite_ai.inference.models import DetectionBatch, NormalizedBoundingBox, NormalizedDetection
from smartsite_ai.inference.ppe_profiles import UNIFIED_PPE_15_PROFILE
from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.pipelines._geometry import fits_boots_foot_region, lower_half_box
from smartsite_ai.pipelines.analysis_frame import AnalysisFrame, PreliminaryObjectFrame
from smartsite_ai.pipelines.mf05_mf06 import Mf05Mf06Pipeline
from smartsite_ai.pipelines.ppe import PpePipeline
from smartsite_ai.pipelines.zones import RestrictedZonePipeline
from smartsite_ai.runtime.analysis_preview import (
    encode_analysis_frame,
    encode_overlay_metadata,
    encode_overlay_metadata_v2_preliminary,
    encode_overlay_metadata_v2_tracked,
)
from smartsite_ai.tracking import IoUPersonTracker
from smartsite_ai.tracking.models import TrackedFrame, TrackedPerson

SESSION_ID = UUID("00000000-0000-4000-8000-000000000514")
REGION_ID = "33333333-3333-4333-8333-333333333333"
CLASS_ID_BY_NAME = {name: class_id for class_id, name in UNIFIED_PPE_15_PROFILE.class_map}


def _det(
    name: str, bounds: tuple[float, float, float, float], conf: float = 0.78
) -> NormalizedDetection:
    x1, y1, x2, y2 = bounds
    return NormalizedDetection(
        class_id=CLASS_ID_BY_NAME[name],
        class_name=name,
        confidence=conf,
        bounding_box={"x1": x1, "y1": y1, "x2": x2, "y2": y2},
    )


def _full_frame_configuration(version: int = 1) -> CameraRegionConfiguration:
    return CameraRegionConfiguration.model_validate(
        {
            "schemaVersion": "1.0.0",
            "configurationVersion": version,
            "cameraExternalId": "CAM-GATE-01",
            "regions": (
                {
                    "regionId": REGION_ID,
                    "geometryVersion": version,
                    "coordinateSpace": "NORMALIZED_0_1",
                    "polygon": {"coordinates": ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))},
                },
            ),
        }
    )


def _frame(width: int, height: int, *, seq: int = 1) -> FrameEnvelope:
    return FrameEnvelope(
        stream_id="boots-localization-guard",
        session_id=SESSION_ID,
        camera_external_id="CAM-GATE-01",
        captured_at=datetime(2026, 12, 10, 4, 30, tzinfo=UTC),
        width=width,
        height=height,
        sequence_number=seq,
        payload=bytes(width * height * 3),
    )


def _frame_and_batch(
    detections: tuple[NormalizedDetection, ...],
    *,
    width: int = 640,
    height: int = 480,
    seq: int = 10,
) -> tuple[FrameEnvelope, CameraRegionConfiguration, DetectionBatch]:
    configuration = _full_frame_configuration()
    frame = _frame(width, height, seq=seq)
    det_batch = DetectionBatch.from_frame(
        frame,
        model_artifact_id="nov26-balance-only-12class-20ep",
        model_version="v1",
        model_sha256="c" * 64,
        detections=detections,
    )
    return frame, configuration, det_batch


@pytest.mark.parametrize("label", ["Boots", "NO-Boots"])
@pytest.mark.parametrize(
    ("case_label", "person_bounds", "boots_bounds"),
    [
        # Webcam bottom-edge clipped upper-body person with NO-Boots/Boots hallucinated on chest
        ("webcam-chest-box", (0.20, 0.12, 0.80, 0.995), (0.40, 0.25, 0.55, 0.35)),
        # Head / shoulder mislocalization
        ("head-shoulder-box", (0.20, 0.10, 0.70, 0.95), (0.35, 0.12, 0.55, 0.24)),
        # Mid-chest mislocalization
        ("mid-chest-box", (0.20, 0.10, 0.70, 0.95), (0.32, 0.32, 0.58, 0.48)),
        # Straddling midpoint with < 0.75 lower-half coverage (cy above midpoint = 0.52)
        ("straddling-midpoint-low-cov", (0.20, 0.10, 0.70, 0.90), (0.35, 0.46, 0.55, 0.58)),
        # Straddling midpoint centered slightly above midpoint
        ("straddling-midpoint-upper", (0.20, 0.10, 0.70, 0.90), (0.35, 0.40, 0.55, 0.58)),
        # Oversized full lower-half spanning box (rel_h = 0.4875 > 0.45)
        ("oversized-lower-half", (0.20, 0.10, 0.70, 0.90), (0.25, 0.505, 0.65, 0.895)),
    ],
)
def test_upper_body_and_oversized_boots_abstain_unknown_without_fabricating_missing(
    label: str,
    case_label: str,
    person_bounds: tuple[float, float, float, float],
    boots_bounds: tuple[float, float, float, float],
) -> None:
    del case_label
    tracked = IoUPersonTracker().update(
        batch(
            detection("Person", person_bounds, 0.93),
            detection(label, boots_bounds, 0.76),
        )
    )
    standard = PpePipeline.for_supplemental_profile(
        "nov26-12", emit_negatives=True, allow_mask=True
    )
    assert standard.process(tracked, region()) == ()
    assert standard.process_camera(tracked, (), ("BOOTS",)) == ()

    emit_missing_pipeline = PpePipeline(
        class_names_by_item={"BOOTS": ("Boots",)},
        missing_class_names_by_item={"BOOTS": ("NO-Boots",)},
        emit_missing=True,
    )
    assert emit_missing_pipeline.process(tracked, region()) == ()

    frame, cfg, det_batch = _frame_and_batch(
        (_det("Person", person_bounds, 0.93), _det(label, boots_bounds, 0.76))
    )
    tracked_pkt = encode_overlay_metadata_v2_tracked(
        AnalysisFrame(
            frame=frame,
            observation=None,
            configuration=cfg,
            ppe_region_id=REGION_ID,
            confirmed_ppe_items=frozenset(),
            raw_detections=det_batch,
            enforce_ppe_spatial_guards=True,
        )
    )
    assert [d["className"] for d in tracked_pkt["modelObjects"]["detections"]] == ["Person"]


@pytest.mark.parametrize(
    ("label", "expected_status"),
    [("Boots", "PRESENT"), ("NO-Boots", "MISSING")],
)
@pytest.mark.parametrize(
    ("case_label", "person_bounds", "boots_bounds"),
    [
        # Full-body standing feet
        ("full-body-standing", (0.20, 0.10, 0.70, 0.90), (0.28, 0.78, 0.60, 0.90)),
        # Calf-high safety boots
        ("calf-high-boots", (0.20, 0.10, 0.70, 0.90), (0.28, 0.68, 0.60, 0.90)),
        # Crouched / seated lower-body boots (rel_h = 0.40 <= 0.45)
        ("crouched-lower-body", (0.20, 0.10, 0.70, 0.90), (0.28, 0.56, 0.60, 0.88)),
        # Full-body touching bottom edge y2=1.00 (proves no blanket person-edge ban)
        ("bottom-edge-touching-feet", (0.20, 0.10, 0.70, 1.00), (0.28, 0.84, 0.60, 1.00)),
        # Slight overlap above midpoint with >= 0.75 lower-half coverage (0.90)
        ("high-overlap-lower-half", (0.20, 0.10, 0.70, 0.90), (0.30, 0.48, 0.56, 0.68)),
    ],
)
def test_valid_lower_body_boots_preserved_including_bottom_edge_and_no_hardhat_clipping(
    label: str,
    expected_status: str,
    case_label: str,
    person_bounds: tuple[float, float, float, float],
    boots_bounds: tuple[float, float, float, float],
) -> None:
    del case_label
    pipeline = PpePipeline.for_supplemental_profile(
        "nov26-12", emit_negatives=True, allow_mask=True
    )
    tracked = IoUPersonTracker().update(
        batch(detection("Person", person_bounds, 0.94), detection(label, boots_bounds, 0.84))
    )
    assert [(o.ppe_item, o.status) for o in pipeline.process(tracked, region())] == [
        ("BOOTS", expected_status)
    ]

    frame, cfg, det_batch = _frame_and_batch(
        (_det("Person", person_bounds, 0.94), _det(label, boots_bounds, 0.84))
    )
    tracked_pkt = encode_overlay_metadata_v2_tracked(
        AnalysisFrame(
            frame=frame,
            observation=None,
            configuration=cfg,
            ppe_region_id=REGION_ID,
            confirmed_ppe_items=frozenset(),
            raw_detections=det_batch,
            enforce_ppe_spatial_guards=True,
        )
    )
    assert [d["className"] for d in tracked_pkt["modelObjects"]["detections"]] == ["Person", label]


def test_top_edge_clipped_hardhat_is_unchanged() -> None:
    """Explicit boundary: this change does NOT add any hardhat clipping rule."""
    pipeline = PpePipeline.for_supplemental_profile(
        "nov26-12", emit_negatives=True, allow_mask=True
    )
    tracked = IoUPersonTracker().update(
        batch(
            detection("Person", (0.20, 0.00, 0.80, 0.88), 0.90),
            detection("NO-Hardhat", (0.40, 0.01, 0.60, 0.12), 0.75),
        )
    )
    assert [(o.ppe_item, o.status) for o in pipeline.process(tracked, region())] == [
        ("HARD_HAT", "MISSING")
    ]


def test_spurious_chest_boots_does_not_poison_valid_feet_or_other_ppe() -> None:
    """Contradictory chest Boots FP abstains before conflict check, preserving feet NO-Boots."""
    pipeline = PpePipeline.for_supplemental_profile(
        "nov26-12", emit_negatives=True, allow_mask=True
    )
    tracked = IoUPersonTracker().update(
        batch(
            detection("Person", (0.20, 0.08, 0.70, 0.92), 0.94),
            detection("Hardhat", (0.34, 0.09, 0.56, 0.21), 0.91),
            detection("Safety Vest", (0.28, 0.34, 0.62, 0.64), 0.90),
            detection("Gloves", (0.21, 0.48, 0.30, 0.58), 0.86),
            detection("Goggles", (0.37, 0.18, 0.53, 0.23), 0.85),
            detection("Mask", (0.36, 0.22, 0.54, 0.29), 0.87),
            detection("NO-Boots", (0.30, 0.78, 0.58, 0.91), 0.88),
            # Spurious chest Boots box on same person must not poison NO-Boots at feet
            detection("Boots", (0.36, 0.28, 0.52, 0.39), 0.92),
        )
    )
    assert {(o.ppe_item, o.status) for o in pipeline.process(tracked, region())} == {
        ("HARD_HAT", "PRESENT"),
        ("SAFETY_VEST", "PRESENT"),
        ("GLOVES", "PRESENT"),
        ("GOGGLES", "PRESENT"),
        ("MASK", "PRESENT"),
        ("BOOTS", "MISSING"),
    }


def test_all_four_guarded_preview_encoders_drop_chest_boots_and_keep_feet_and_detached() -> None:
    """All 4 guarded preview encoders drop chest Boots/NO-Boots while keeping feet & detached."""
    p1 = _det("Person", (0.05, 0.10, 0.45, 0.95), 0.95)
    p1_hat = _det("Hardhat", (0.16, 0.11, 0.34, 0.24), 0.91)
    p1_vest = _det("Safety Vest", (0.12, 0.42, 0.38, 0.74), 0.89)
    p1_mask = _det("Mask", (0.18, 0.28, 0.32, 0.40), 0.87)
    p1_valid_boots = _det("Boots", (0.12, 0.80, 0.38, 0.94), 0.83)
    p1_valid_no_boots = _det("NO-Boots", (0.13, 0.81, 0.37, 0.93), 0.81)
    p1_chest_boots = _det("Boots", (0.16, 0.26, 0.34, 0.38), 0.84)
    p1_chest_no_boots = _det("NO-Boots", (0.17, 0.27, 0.33, 0.37), 0.80)
    detached_boots = _det("Boots", (0.72, 0.20, 0.84, 0.32), 0.72)

    frame, cfg, det_batch = _frame_and_batch(
        (
            p1,
            p1_hat,
            p1_vest,
            p1_mask,
            p1_valid_boots,
            p1_valid_no_boots,
            p1_chest_boots,
            p1_chest_no_boots,
            detached_boots,
        )
    )

    for payload in (
        encode_analysis_frame(
            AnalysisFrame(
                frame=frame,
                observation=None,
                configuration=cfg,
                ppe_region_id=REGION_ID,
                confirmed_ppe_items=frozenset(),
                raw_detections=det_batch,
                enforce_ppe_spatial_guards=True,
            )
        ),
        encode_overlay_metadata(
            AnalysisFrame(
                frame=frame,
                observation=None,
                configuration=cfg,
                ppe_region_id=REGION_ID,
                confirmed_ppe_items=frozenset(),
                raw_detections=det_batch,
                enforce_ppe_spatial_guards=True,
            )
        ),
        encode_overlay_metadata_v2_tracked(
            AnalysisFrame(
                frame=frame,
                observation=None,
                configuration=cfg,
                ppe_region_id=REGION_ID,
                confirmed_ppe_items=frozenset(),
                raw_detections=det_batch,
                enforce_ppe_spatial_guards=True,
            )
        ),
    ):
        emitted = payload["modelObjects"]["detections"]
        summary = sorted((d["className"], round(d["confidence"], 2)) for d in emitted)
        assert summary == sorted(
            [
                ("Person", 0.95),
                ("Hardhat", 0.91),
                ("Safety Vest", 0.89),
                ("Mask", 0.87),
                ("Boots", 0.83),
                ("NO-Boots", 0.81),
                ("Boots", 0.72),
            ]
        )

    prelim_payload = encode_overlay_metadata_v2_preliminary(
        PreliminaryObjectFrame(
            frame=frame,
            configuration=cfg,
            ppe_region_id=REGION_ID,
            raw_detections=det_batch,
            enforce_ppe_spatial_guards=True,
        )
    )
    prelim_summary = sorted(
        (d["className"], round(d["confidence"], 2))
        for d in prelim_payload["modelObjects"]["detections"]
    )
    assert prelim_summary == sorted(
        [
            ("Person", 0.95),
            ("Hardhat", 0.91),
            ("Safety Vest", 0.89),
            ("Mask", 0.87),
            ("Boots", 0.83),
            ("Boots", 0.72),
        ]
    )


@pytest.mark.parametrize(
    ("dimensions", "expected_preview_dims"),
    [
        ((270, 480), (270, 480)),
        ((1080, 1920), (720, 1280)),
        ((640, 480), (640, 480)),
        ((1280, 720), (1280, 720)),
        ((1920, 1080), (1280, 720)),
    ],
)
@pytest.mark.parametrize(
    ("label", "expected_status"), [("Boots", "PRESENT"), ("NO-Boots", "MISSING")]
)
def test_boots_guard_parity_across_portrait_and_landscape_resolutions(
    dimensions: tuple[int, int],
    expected_preview_dims: tuple[int, int],
    label: str,
    expected_status: str,
) -> None:
    width, height = dimensions
    person = _det("Person", (0.20, 0.12, 0.75, 0.96), 0.93)
    chest_box = _det(label, (0.36, 0.28, 0.56, 0.40), 0.84)
    feet_box = _det(label, (0.30, 0.82, 0.62, 0.95), 0.81)

    pipeline = PpePipeline.for_supplemental_profile(
        "nov26-12", emit_negatives=True, allow_mask=True
    )

    # Chest-only -> UNKNOWN in pipeline, dropped in both tracked and preliminary preview
    frame_chest, cfg, batch_chest = _frame_and_batch(
        (person, chest_box), width=width, height=height
    )
    tracked_chest = IoUPersonTracker().update(batch_chest)
    assert pipeline.process(tracked_chest, region()) == ()
    pkt_chest = encode_overlay_metadata_v2_tracked(
        AnalysisFrame(
            frame=frame_chest,
            observation=None,
            configuration=cfg,
            ppe_region_id=REGION_ID,
            confirmed_ppe_items=frozenset(),
            raw_detections=batch_chest,
            enforce_ppe_spatial_guards=True,
        )
    )
    assert (pkt_chest["width"], pkt_chest["height"]) == expected_preview_dims
    assert [d["className"] for d in pkt_chest["modelObjects"]["detections"]] == ["Person"]

    # Valid feet preserved cleanly alongside chest rejection
    frame_feet, _, batch_feet = _frame_and_batch(
        (person, chest_box, feet_box), width=width, height=height, seq=11
    )
    tracked_feet = IoUPersonTracker().update(batch_feet)
    assert [(o.ppe_item, o.status) for o in pipeline.process(tracked_feet, region())] == [
        ("BOOTS", expected_status)
    ]
    pkt_feet = encode_overlay_metadata_v2_tracked(
        AnalysisFrame(
            frame=frame_feet,
            observation=None,
            configuration=cfg,
            ppe_region_id=REGION_ID,
            confirmed_ppe_items=frozenset(),
            raw_detections=batch_feet,
            enforce_ppe_spatial_guards=True,
        )
    )
    assert [
        (d["className"], round(d["confidence"], 2)) for d in pkt_feet["modelObjects"]["detections"]
    ] == [("Person", 0.93), (label, 0.81)]

    prelim_feet = encode_overlay_metadata_v2_preliminary(
        PreliminaryObjectFrame(
            frame=frame_feet,
            configuration=cfg,
            ppe_region_id=REGION_ID,
            raw_detections=batch_feet,
            enforce_ppe_spatial_guards=True,
        )
    )
    assert (prelim_feet["width"], prelim_feet["height"]) == expected_preview_dims
    expected_prelim = (
        [("Person", 0.93), ("Boots", 0.81)] if label == "Boots" else [("Person", 0.93)]
    )
    assert [
        (d["className"], round(d["confidence"], 2))
        for d in prelim_feet["modelObjects"]["detections"]
    ] == expected_prelim


def test_nested_and_ambiguous_owner_boots_parity() -> None:
    """Nested/overlapping owners abstain in pipeline and respect all-owner parity in preview."""
    pipeline = PpePipeline.for_supplemental_profile(
        "nov26-12", emit_negatives=True, allow_mask=True
    )

    # Case A: Tall P_A (lower_half y in [0.475, 0.90]) + nested shorter P_B (y in [0.45, 0.95],
    # upper_half [0.45, 0.70]). Box (0.30, 0.52, 0.50, 0.64) is valid for P_A AND invalid for P_B.
    # Pipeline abstains on ambiguity; preview retains because at least one owner (P_A) matches.
    p_a = _det("Person", (0.15, 0.05, 0.65, 0.90), 0.94)
    p_b = _det("Person", (0.20, 0.45, 0.60, 0.95), 0.91)
    mid_boots = _det("Boots", (0.30, 0.52, 0.50, 0.64), 0.85)
    frame_a, cfg, batch_a = _frame_and_batch((p_a, p_b, mid_boots), seq=20)
    tracked_a = TrackedFrame(batch=batch_a, persons=(TrackedPerson(1, p_a), TrackedPerson(2, p_b)))
    assert pipeline.process(tracked_a, region()) == ()
    pkt_a = encode_overlay_metadata_v2_tracked(
        AnalysisFrame(
            frame=frame_a,
            observation=None,
            configuration=cfg,
            ppe_region_id=REGION_ID,
            confirmed_ppe_items=frozenset(),
            raw_detections=batch_a,
            enforce_ppe_spatial_guards=True,
        )
    )
    assert [d["className"] for d in pkt_a["modelObjects"]["detections"]] == [
        "Person",
        "Person",
        "Boots",
    ]

    # Case B: Side-by-side overlapping owners (IoU < 0.50 so preliminary NMS keeps both) AND nested
    # owners where box is upper-body for BOTH -> abstain in pipeline & dropped in all 4 preview
    # encoders.
    p_b2 = _det("Person", (0.32, 0.15, 0.72, 0.95), 0.91)
    upper_both_boots = _det("Boots", (0.40, 0.22, 0.56, 0.34), 0.85)
    frame_b, _, batch_b = _frame_and_batch((p_a, p_b2, upper_both_boots), seq=21)
    tracked_b = TrackedFrame(batch=batch_b, persons=(TrackedPerson(1, p_a), TrackedPerson(2, p_b2)))
    assert pipeline.process(tracked_b, region()) == ()
    for payload in (
        encode_analysis_frame(
            AnalysisFrame(
                frame=frame_b,
                observation=None,
                configuration=cfg,
                ppe_region_id=REGION_ID,
                confirmed_ppe_items=frozenset(),
                raw_detections=batch_b,
                enforce_ppe_spatial_guards=True,
            )
        ),
        encode_overlay_metadata(
            AnalysisFrame(
                frame=frame_b,
                observation=None,
                configuration=cfg,
                ppe_region_id=REGION_ID,
                confirmed_ppe_items=frozenset(),
                raw_detections=batch_b,
                enforce_ppe_spatial_guards=True,
            )
        ),
        encode_overlay_metadata_v2_tracked(
            AnalysisFrame(
                frame=frame_b,
                observation=None,
                configuration=cfg,
                ppe_region_id=REGION_ID,
                confirmed_ppe_items=frozenset(),
                raw_detections=batch_b,
                enforce_ppe_spatial_guards=True,
            )
        ),
        encode_overlay_metadata_v2_preliminary(
            PreliminaryObjectFrame(
                frame=frame_b,
                configuration=cfg,
                ppe_region_id=REGION_ID,
                raw_detections=batch_b,
                enforce_ppe_spatial_guards=True,
            )
        ),
    ):
        assert [d["className"] for d in payload["modelObjects"]["detections"]] == [
            "Person",
            "Person",
        ]

    # True nested owners (IoU >= 0.50) also abstain in pipeline and drop upper-body Boots in preview
    p_nested = _det("Person", (0.20, 0.15, 0.60, 0.95), 0.91)
    nested_upper_boots = _det("Boots", (0.30, 0.22, 0.50, 0.34), 0.85)
    frame_n, _, batch_n = _frame_and_batch((p_a, p_nested, nested_upper_boots), seq=22)
    tracked_n = TrackedFrame(
        batch=batch_n, persons=(TrackedPerson(1, p_a), TrackedPerson(2, p_nested))
    )
    assert pipeline.process(tracked_n, region()) == ()
    pkt_n = encode_overlay_metadata_v2_tracked(
        AnalysisFrame(
            frame=frame_n,
            observation=None,
            configuration=cfg,
            ppe_region_id=REGION_ID,
            confirmed_ppe_items=frozenset(),
            raw_detections=batch_n,
            enforce_ppe_spatial_guards=True,
        )
    )
    assert [d["className"] for d in pkt_n["modelObjects"]["detections"]] == ["Person", "Person"]

    # Case C: Low-confidence junk upper-torso Person (< 0.6) cannot shield chest Boots on real owner
    p_real = _det("Person", (0.20, 0.10, 0.75, 0.95), 0.94)
    p_junk = _det("Person", (0.25, 0.10, 0.70, 0.45), 0.42)
    chest_boots = _det("Boots", (0.38, 0.28, 0.56, 0.40), 0.82)
    frame_c, _, batch_c = _frame_and_batch((p_real, p_junk, chest_boots), seq=22)
    mf = Mf05Mf06Pipeline(
        tracker=IoUPersonTracker(new_track_confidence=0.6),
        ppe=PpePipeline.for_supplemental_profile("nov26-12", emit_negatives=True),
        zones=RestrictedZonePipeline(),
        ppe_region_id=REGION_ID,
        schema_version="1.1.0",
    )
    obs_c = mf.observe_frame(batch_c, region_configuration=cfg, event_id="evt-boots-c")
    pkt_c = encode_overlay_metadata_v2_tracked(
        AnalysisFrame(
            frame=frame_c,
            observation=obs_c,
            configuration=cfg,
            ppe_region_id=REGION_ID,
            confirmed_ppe_items=frozenset(),
            raw_detections=batch_c,
            enforce_ppe_spatial_guards=True,
            person_min_confidence=0.6,
        )
    )
    assert "Boots" not in [d["className"] for d in pkt_c["modelObjects"]["detections"]]


def test_fits_boots_foot_region_and_lower_half_box_boundaries() -> None:
    """Direct geometry helper checks for lower_half_box, 0.75 coverage, and 0.45 height."""
    person = NormalizedBoundingBox(x1=0.20, y1=0.0, x2=0.70, y2=1.0)
    lower = lower_half_box(person)
    assert (lower.x1, lower.y1, lower.x2, lower.y2) == (0.20, 0.50, 0.70, 1.0)

    # Exact 0.75 lower-half coverage -> True; 0.70 < 0.75 -> False
    assert fits_boots_foot_region(person, NormalizedBoundingBox(x1=0.30, y1=0.45, x2=0.50, y2=0.65))
    assert not fits_boots_foot_region(
        person, NormalizedBoundingBox(x1=0.30, y1=0.44, x2=0.50, y2=0.64)
    )

    # rel_h within 0.45 -> True; rel_h > 0.45 -> False
    assert fits_boots_foot_region(person, NormalizedBoundingBox(x1=0.30, y1=0.50, x2=0.50, y2=0.95))
    assert not fits_boots_foot_region(
        person, NormalizedBoundingBox(x1=0.30, y1=0.50, x2=0.50, y2=0.96)
    )

    # Center outside person horizontal bounds -> False
    assert not fits_boots_foot_region(
        person, NormalizedBoundingBox(x1=0.65, y1=0.75, x2=0.80, y2=0.90)
    )
