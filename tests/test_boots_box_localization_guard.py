"""RED/GREEN regressions for minimal upper-body BOOTS/NO-Boots spatial guard."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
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


def _full_frame_cfg() -> CameraRegionConfiguration:
    return CameraRegionConfiguration.model_validate(
        {
            "schemaVersion": "1.0.0",
            "configurationVersion": 1,
            "cameraExternalId": "CAM-GATE-01",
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


def _frame_and_batch(
    detections: tuple[NormalizedDetection, ...],
    *,
    width: int = 640,
    height: int = 480,
    seq: int = 10,
) -> tuple[FrameEnvelope, CameraRegionConfiguration, DetectionBatch]:
    frame = FrameEnvelope(
        stream_id="boots-localization-guard",
        session_id=SESSION_ID,
        camera_external_id="CAM-GATE-01",
        captured_at=datetime(2026, 12, 10, 4, 30, tzinfo=UTC),
        width=width,
        height=height,
        sequence_number=seq,
        payload=bytes(width * height * 3),
    )
    det_batch = DetectionBatch.from_frame(
        frame,
        model_artifact_id="nov26-balance-only-12class-20ep",
        model_version="v1",
        model_sha256="c" * 64,
        detections=detections,
    )
    return frame, _full_frame_cfg(), det_batch


def _guarded_tracked_previews(
    frame: FrameEnvelope,
    cfg: CameraRegionConfiguration,
    det_batch: DetectionBatch,
    *,
    observation: Any = None,
    person_min_confidence: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    af = AnalysisFrame(
        frame=frame,
        observation=observation,
        configuration=cfg,
        ppe_region_id=REGION_ID,
        confirmed_ppe_items=frozenset(),
        raw_detections=det_batch,
        enforce_ppe_spatial_guards=True,
        person_min_confidence=person_min_confidence,
    )
    return (
        encode_analysis_frame(af),
        encode_overlay_metadata(af),
        encode_overlay_metadata_v2_tracked(af),
    )


@pytest.mark.parametrize("label", ["Boots", "NO-Boots"])
@pytest.mark.parametrize(
    ("case_label", "person_bounds", "boots_bounds"),
    [
        ("webcam-chest-box", (0.20, 0.12, 0.80, 0.995), (0.40, 0.25, 0.55, 0.35)),
        ("head-shoulder-box", (0.20, 0.10, 0.70, 0.95), (0.35, 0.12, 0.55, 0.24)),
        ("mid-chest-box", (0.20, 0.10, 0.70, 0.95), (0.32, 0.32, 0.58, 0.48)),
        ("straddling-midpoint-upper-center", (0.20, 0.10, 0.70, 0.90), (0.35, 0.40, 0.55, 0.58)),
    ],
)
def test_upper_body_boots_abstain_unknown_without_fabricating_missing(
    label: str,
    case_label: str,
    person_bounds: tuple[float, float, float, float],
    boots_bounds: tuple[float, float, float, float],
) -> None:
    del case_label
    tracked = IoUPersonTracker().update(
        batch(detection("Person", person_bounds, 0.93), detection(label, boots_bounds, 0.76))
    )
    standard = PpePipeline.for_supplemental_profile(
        "nov26-12", emit_negatives=True, allow_mask=True
    )
    assert standard.process(tracked, region()) == ()
    assert standard.process_camera(tracked, (), ("BOOTS",)) == ()

    emit_missing = PpePipeline(
        class_names_by_item={"BOOTS": ("Boots",)},
        missing_class_names_by_item={"BOOTS": ("NO-Boots",)},
        emit_missing=True,
    )
    assert emit_missing.process(tracked, region()) == ()

    frame, cfg, det_batch = _frame_and_batch(
        (_det("Person", person_bounds, 0.93), _det(label, boots_bounds, 0.76))
    )
    pkt = encode_overlay_metadata_v2_tracked(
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
    assert [d["className"] for d in pkt["modelObjects"]["detections"]] == ["Person"]


@pytest.mark.parametrize(
    ("label", "expected_status"), [("Boots", "PRESENT"), ("NO-Boots", "MISSING")]
)
@pytest.mark.parametrize(
    ("case_label", "person_bounds", "boots_bounds"),
    [
        ("full-body-standing", (0.20, 0.10, 0.70, 0.90), (0.28, 0.78, 0.60, 0.90)),
        ("seated-tall-boot-relh-over-45", (0.20, 0.20, 0.70, 0.90), (0.25, 0.52, 0.58, 0.88)),
        ("knee-raised-ladder-cov-below-75", (0.20, 0.20, 0.70, 0.90), (0.30, 0.49, 0.52, 0.65)),
        ("bottom-edge-touching-feet", (0.20, 0.10, 0.70, 1.00), (0.28, 0.84, 0.60, 1.00)),
    ],
)
def test_valid_lower_half_boots_preserved_including_seated_knee_raised_and_edge(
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
    pkt = encode_overlay_metadata_v2_tracked(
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
    assert [d["className"] for d in pkt["modelObjects"]["detections"]] == ["Person", label]


def test_top_edge_hardhat_and_non_boots_ppe_with_spurious_chest_boots_unchanged() -> None:
    """No hardhat clipping rule added, and spurious chest Boots never poisons valid feet or PPE."""
    pipeline = PpePipeline.for_supplemental_profile(
        "nov26-12", emit_negatives=True, allow_mask=True
    )
    top_clipped = IoUPersonTracker().update(
        batch(
            detection("Person", (0.20, 0.00, 0.80, 0.88), 0.90),
            detection("NO-Hardhat", (0.40, 0.01, 0.60, 0.12), 0.75),
        )
    )
    assert [(o.ppe_item, o.status) for o in pipeline.process(top_clipped, region())] == [
        ("HARD_HAT", "MISSING")
    ]

    tracked = IoUPersonTracker().update(
        batch(
            detection("Person", (0.20, 0.08, 0.70, 0.92), 0.94),
            detection("Hardhat", (0.34, 0.09, 0.56, 0.21), 0.91),
            detection("Safety Vest", (0.28, 0.34, 0.62, 0.64), 0.90),
            detection("Gloves", (0.21, 0.48, 0.30, 0.58), 0.86),
            detection("Goggles", (0.37, 0.18, 0.53, 0.23), 0.85),
            detection("Mask", (0.36, 0.22, 0.54, 0.29), 0.87),
            detection("NO-Boots", (0.30, 0.78, 0.58, 0.91), 0.88),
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
    frame, cfg, det_batch = _frame_and_batch(
        (
            _det("Person", (0.05, 0.10, 0.45, 0.95), 0.95),
            _det("Hardhat", (0.16, 0.11, 0.34, 0.24), 0.91),
            _det("Safety Vest", (0.12, 0.42, 0.38, 0.74), 0.89),
            _det("Mask", (0.18, 0.28, 0.32, 0.40), 0.87),
            _det("Boots", (0.12, 0.80, 0.38, 0.94), 0.83),
            _det("NO-Boots", (0.13, 0.81, 0.37, 0.93), 0.81),
            _det("Boots", (0.16, 0.26, 0.34, 0.38), 0.84),
            _det("NO-Boots", (0.17, 0.27, 0.33, 0.37), 0.80),
            _det("Boots", (0.72, 0.20, 0.84, 0.32), 0.72),
        )
    )
    expected_tracked = sorted(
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
    for pkt in _guarded_tracked_previews(frame, cfg, det_batch):
        actual = sorted(
            (d["className"], round(d["confidence"], 2)) for d in pkt["modelObjects"]["detections"]
        )
        assert actual == expected_tracked

    prelim = encode_overlay_metadata_v2_preliminary(
        PreliminaryObjectFrame(
            frame=frame,
            configuration=cfg,
            ppe_region_id=REGION_ID,
            raw_detections=det_batch,
            enforce_ppe_spatial_guards=True,
        )
    )
    assert sorted(
        (d["className"], round(d["confidence"], 2)) for d in prelim["modelObjects"]["detections"]
    ) == sorted(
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

    frame_chest, cfg, batch_chest = _frame_and_batch(
        (person, chest_box), width=width, height=height
    )
    assert pipeline.process(IoUPersonTracker().update(batch_chest), region()) == ()
    _, _, pkt_chest = _guarded_tracked_previews(frame_chest, cfg, batch_chest)
    assert (pkt_chest["width"], pkt_chest["height"]) == expected_preview_dims
    assert [d["className"] for d in pkt_chest["modelObjects"]["detections"]] == ["Person"]

    frame_feet, _, batch_feet = _frame_and_batch(
        (person, chest_box, feet_box), width=width, height=height, seq=11
    )
    assert [
        (o.ppe_item, o.status)
        for o in pipeline.process(IoUPersonTracker().update(batch_feet), region())
    ] == [("BOOTS", expected_status)]
    _, _, pkt_feet = _guarded_tracked_previews(frame_feet, cfg, batch_feet)
    assert [
        (d["className"], round(d["confidence"], 2)) for d in pkt_feet["modelObjects"]["detections"]
    ] == [("Person", 0.93), (label, 0.81)]

    prelim = encode_overlay_metadata_v2_preliminary(
        PreliminaryObjectFrame(
            frame=frame_feet,
            configuration=cfg,
            ppe_region_id=REGION_ID,
            raw_detections=batch_feet,
            enforce_ppe_spatial_guards=True,
        )
    )
    assert (prelim["width"], prelim["height"]) == expected_preview_dims
    expected_prelim = (
        [("Person", 0.93), ("Boots", 0.81)] if label == "Boots" else [("Person", 0.93)]
    )
    assert [
        (d["className"], round(d["confidence"], 2)) for d in prelim["modelObjects"]["detections"]
    ] == expected_prelim


def test_nested_ambiguous_owners_and_helper_boundaries() -> None:
    """Ambiguous/nested owners, junk-person non-shielding, and midpoint boundary checks."""
    pipeline = PpePipeline.for_supplemental_profile(
        "nov26-12", emit_negatives=True, allow_mask=True
    )
    p_a = _det("Person", (0.15, 0.05, 0.65, 0.90), 0.94)

    # Ambiguous vertical split (valid for P_A lower half, invalid for nested P_B upper half)
    p_b = _det("Person", (0.20, 0.45, 0.60, 0.95), 0.91)
    mid_boots = _det("Boots", (0.30, 0.52, 0.50, 0.64), 0.85)
    frame_a, cfg, batch_a = _frame_and_batch((p_a, p_b, mid_boots), seq=20)
    assert (
        pipeline.process(
            TrackedFrame(batch=batch_a, persons=(TrackedPerson(1, p_a), TrackedPerson(2, p_b))),
            region(),
        )
        == ()
    )
    _, _, pkt_a = _guarded_tracked_previews(frame_a, cfg, batch_a)
    assert [d["className"] for d in pkt_a["modelObjects"]["detections"]] == [
        "Person",
        "Person",
        "Boots",
    ]

    # Upper-body for both overlapping (side-by-side IoU < 0.50 + nested) -> UNKNOWN & dropped
    for seq_num, p_other, boots in (
        (
            21,
            _det("Person", (0.32, 0.15, 0.72, 0.95), 0.91),
            _det("Boots", (0.40, 0.22, 0.56, 0.34)),
        ),
        (
            22,
            _det("Person", (0.20, 0.15, 0.60, 0.95), 0.91),
            _det("Boots", (0.30, 0.22, 0.50, 0.34)),
        ),
    ):
        frm, _, bat = _frame_and_batch((p_a, p_other, boots), seq=seq_num)
        assert (
            pipeline.process(
                TrackedFrame(batch=bat, persons=(TrackedPerson(1, p_a), TrackedPerson(2, p_other))),
                region(),
            )
            == ()
        )
        for pkt in _guarded_tracked_previews(frm, cfg, bat):
            assert [d["className"] for d in pkt["modelObjects"]["detections"]] == [
                "Person",
                "Person",
            ]
        prelim = encode_overlay_metadata_v2_preliminary(
            PreliminaryObjectFrame(
                frame=frm,
                configuration=cfg,
                ppe_region_id=REGION_ID,
                raw_detections=bat,
                enforce_ppe_spatial_guards=True,
            )
        )
        assert "Boots" not in [d["className"] for d in prelim["modelObjects"]["detections"]]

    # Low-confidence junk upper-torso Person (< 0.6) cannot shield chest Boots on real owner
    p_real = _det("Person", (0.20, 0.10, 0.75, 0.95), 0.94)
    p_junk = _det("Person", (0.25, 0.10, 0.70, 0.45), 0.42)
    chest_boots = _det("Boots", (0.38, 0.28, 0.56, 0.40), 0.82)
    frame_c, _, batch_c = _frame_and_batch((p_real, p_junk, chest_boots), seq=23)
    obs_c = Mf05Mf06Pipeline(
        tracker=IoUPersonTracker(new_track_confidence=0.6),
        ppe=PpePipeline.for_supplemental_profile("nov26-12", emit_negatives=True),
        zones=RestrictedZonePipeline(),
        ppe_region_id=REGION_ID,
        schema_version="1.1.0",
    ).observe_frame(batch_c, region_configuration=cfg, event_id="evt-boots-c")
    _, _, pkt_c = _guarded_tracked_previews(
        frame_c, cfg, batch_c, observation=obs_c, person_min_confidence=0.6
    )
    assert "Boots" not in [d["className"] for d in pkt_c["modelObjects"]["detections"]]

    # Exact midpoint boundary & outside-horizontal center
    person = NormalizedBoundingBox(x1=0.20, y1=0.0, x2=0.70, y2=1.0)
    lower = lower_half_box(person)
    assert (lower.x1, lower.y1, lower.x2, lower.y2) == (0.20, 0.50, 0.70, 1.0)
    assert fits_boots_foot_region(person, NormalizedBoundingBox(x1=0.30, y1=0.42, x2=0.50, y2=0.58))
    assert not fits_boots_foot_region(
        person, NormalizedBoundingBox(x1=0.30, y1=0.41, x2=0.50, y2=0.57)
    )
    assert not fits_boots_foot_region(
        person, NormalizedBoundingBox(x1=0.65, y1=0.75, x2=0.80, y2=0.90)
    )
