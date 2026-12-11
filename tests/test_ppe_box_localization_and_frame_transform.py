"""RED/GREEN regressions for Gloves localization, NB1 preview guard, and frame transforms."""

from __future__ import annotations

import asyncio
import hashlib
import struct
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import httpx
import pytest
from test_ppe_pipeline import batch, detection, region
from test_processing_worker import FakeStream, _configuration
from test_ultralytics_runner import (
    FakeBoxes,
    FakeImage,
    FakeModel,
    FakeResult,
    fake_bgr_image,
    make_artifact,
)

from smartsite_ai.core.region_configuration_store import RegionConfigurationStore
from smartsite_ai.inference.models import (
    DetectionBatch,
    NormalizedBoundingBox,
    NormalizedDetection,
)
from smartsite_ai.inference.ppe_profiles import UNIFIED_PPE_15_PROFILE
from smartsite_ai.inference.ultralytics_runner import (
    UltralyticsYoloePresentOnlyRunner,
    UltralyticsYoloRunner,
)
from smartsite_ai.inference.yolo import InferenceResultError, Yolo11Detector
from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.ingestion.testing import make_test_frame
from smartsite_ai.integrations.backend_client import BackendClient
from smartsite_ai.integrations.outbox import OutboxDispatcher, SqliteEventOutbox
from smartsite_ai.pipelines._geometry import fits_gloves_hand_region, fits_goggles_eye_region
from smartsite_ai.pipelines.analysis_frame import AnalysisFrame, PreliminaryObjectFrame
from smartsite_ai.pipelines.mf05_mf06 import Mf05Mf06Pipeline
from smartsite_ai.pipelines.ppe import PpePipeline
from smartsite_ai.pipelines.zones import RestrictedZonePipeline
from smartsite_ai.processing_worker import HeadlessCameraProcessingWorker
from smartsite_ai.runtime.analysis_preview import (
    encode_analysis_frame,
    encode_overlay_metadata,
    encode_overlay_metadata_v2_preliminary,
    encode_overlay_metadata_v2_tracked,
)
from smartsite_ai.tracking import IoUPersonTracker
from smartsite_ai.tracking.models import TrackedFrame, TrackedPerson

SESSION_ID = UUID("00000000-0000-4000-8000-000000000512")
CLASS_ID_BY_NAME = {name: class_id for class_id, name in UNIFIED_PPE_15_PROFILE.class_map}


@pytest.mark.parametrize("name", ["Mask", "NO-Mask"])
def test_whole_body_mask_box_abstains_in_pipeline_and_guarded_preview(name: str) -> None:
    person = _det("Person", (0.10, 0.04, 0.95, 0.99), 0.95)
    invalid = _det(name, (0.2776, 0.1212, 0.7429, 0.9615), 0.4091)
    frame, cfg, det_batch = _frame_and_batch((person, invalid))
    tracked = IoUPersonTracker().update(det_batch)
    pipeline = PpePipeline.for_model_profile(UNIFIED_PPE_15_PROFILE, allow_mask=True)
    assert not any(o.ppe_item == "MASK" for o in pipeline.process(tracked, region()))
    payload = encode_overlay_metadata_v2_tracked(
        AnalysisFrame(
            frame=frame,
            observation=None,
            configuration=cfg,
            ppe_region_id="ppe",  # type: ignore[arg-type]
            confirmed_ppe_items=frozenset(),
            raw_detections=det_batch,
            enforce_ppe_spatial_guards=True,
        )
    )
    assert [obj["className"] for obj in payload["modelObjects"]["detections"]] == ["Person"]


@pytest.mark.parametrize("name,status", [("Mask", "PRESENT"), ("NO-Mask", "MISSING")])
def test_mouth_sized_mask_evidence_remains_explicit(name: str, status: str) -> None:
    person = _det("Person", (0.10, 0.04, 0.95, 0.99), 0.95)
    mouth = _det(name, (0.40, 0.27, 0.60, 0.38), 0.90)
    _frame, _cfg, det_batch = _frame_and_batch((person, mouth))
    tracked = IoUPersonTracker().update(det_batch)
    pipeline = PpePipeline.for_model_profile(UNIFIED_PPE_15_PROFILE, allow_mask=True)
    assert [
        (o.ppe_item, o.status) for o in pipeline.process(tracked, region()) if o.ppe_item == "MASK"
    ] == [("MASK", status)]


@pytest.mark.parametrize("name", ["Mask", "NO-Mask"])
@pytest.mark.parametrize("height,visible", [(0.84, False), (0.12, True)])
def test_guarded_preview_bounds_mask_size_even_without_a_person(
    name: str, height: float, visible: bool
) -> None:
    raw = _det(name, (0.27, 0.12, 0.74, 0.12 + height))
    frame, cfg, det_batch = _frame_and_batch((raw,))
    payload = encode_overlay_metadata_v2_tracked(
        AnalysisFrame(
            frame=frame,
            observation=None,
            configuration=cfg,
            ppe_region_id="ppe",  # type: ignore[arg-type]
            confirmed_ppe_items=frozenset(),
            raw_detections=det_batch,
            enforce_ppe_spatial_guards=True,
        )
    )
    assert [obj["className"] for obj in payload["modelObjects"]["detections"]] == (
        [name] if visible else []
    )


def _det(
    name: str, bounds: tuple[float, float, float, float], conf: float = 0.75
) -> NormalizedDetection:
    x1, y1, x2, y2 = bounds
    return NormalizedDetection(
        class_id=CLASS_ID_BY_NAME[name],
        class_name=name,
        confidence=conf,
        bounding_box={"x1": x1, "y1": y1, "x2": x2, "y2": y2},
    )


def _portrait_or_landscape_frame(width: int, height: int, *, seq: int = 1) -> FrameEnvelope:
    return FrameEnvelope(
        stream_id="frame-transform-guard",
        session_id=SESSION_ID,
        camera_external_id=_configuration().camera_external_id,
        captured_at=datetime(2026, 12, 10, 4, 0, tzinfo=UTC),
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
) -> tuple[FrameEnvelope, object, DetectionBatch]:
    configuration = _configuration()
    frame = _portrait_or_landscape_frame(width, height, seq=seq)
    det_batch = DetectionBatch.from_frame(
        frame,
        model_artifact_id="nov26-balance-only-12class-20ep",
        model_version="v1",
        model_sha256="c" * 64,
        detections=detections,
    )
    return frame, configuration, det_batch


class _ShapeResult(FakeResult):
    def __init__(
        self,
        boxes: FakeBoxes | None,
        names: dict[int, str],
        *,
        orig_shape: object,
    ) -> None:
        super().__init__(boxes, names)
        self.orig_shape = orig_shape


# 1. Impossible Gloves / NO-Gloves spatial localizations (oversized torso/whole-body boxes or
# central head-crown/helmet boxes) MUST abstain UNKNOWN in both PpePipeline and emit_missing=True.
@pytest.mark.parametrize(
    ("case_label", "label", "person_bounds", "gloves_bounds", "conf"),
    [
        # Oversized height (relH = 0.60 > 0.45) covering torso/body
        (
            "oversized-height-present",
            "Gloves",
            (0.20, 0.10, 0.70, 0.95),
            (0.30, 0.32, 0.55, 0.83),
            0.78,
        ),
        (
            "oversized-height-missing",
            "NO-Gloves",
            (0.20, 0.10, 0.70, 0.95),
            (0.30, 0.32, 0.55, 0.83),
            0.74,
        ),
        # Oversized width (relW = 0.70 > 0.60) spanning across torso
        (
            "oversized-width-present",
            "Gloves",
            (0.20, 0.10, 0.70, 0.95),
            (0.25, 0.50, 0.60, 0.68),
            0.72,
        ),
        (
            "oversized-width-missing",
            "NO-Gloves",
            (0.20, 0.10, 0.70, 0.95),
            (0.25, 0.50, 0.60, 0.68),
            0.70,
        ),
        # Exceeds relative area ratio (relW=0.58 <= 0.60, relH=0.44 <= 0.45, area=0.255 > 0.22)
        (
            "oversized-area-present",
            "Gloves",
            (0.20, 0.10, 0.70, 0.95),
            (0.25, 0.40, 0.54, 0.774),
            0.71,
        ),
        (
            "oversized-area-missing",
            "NO-Gloves",
            (0.20, 0.10, 0.70, 0.95),
            (0.25, 0.40, 0.54, 0.774),
            0.69,
        ),
        # Central head-crown/helmet mislocalization (relY2 <= 0.18, relCx in [0.20, 0.80])
        ("head-crown-present", "Gloves", (0.20, 0.10, 0.70, 0.95), (0.38, 0.12, 0.52, 0.219), 0.68),
        (
            "head-crown-missing",
            "NO-Gloves",
            (0.20, 0.10, 0.70, 0.95),
            (0.38, 0.12, 0.52, 0.219),
            0.66,
        ),
    ],
)
def test_impossible_gloves_and_no_gloves_abstain_unknown_without_fabricating_missing(
    case_label: str,
    label: str,
    person_bounds: tuple[float, float, float, float],
    gloves_bounds: tuple[float, float, float, float],
    conf: float,
) -> None:
    del case_label
    tracked = IoUPersonTracker().update(
        batch(
            detection("Person", person_bounds, 0.93),
            detection(label, gloves_bounds, conf),
        )
    )
    standard = PpePipeline.for_supplemental_profile(
        "nov26-12", emit_negatives=True, allow_mask=True
    )
    assert standard.process(tracked, region()) == ()
    assert standard.process_camera(tracked, (), ("GLOVES",)) == ()

    emit_missing_pipeline = PpePipeline(
        class_names_by_item={"GLOVES": ("Gloves",)},
        missing_class_names_by_item={"GLOVES": ("NO-Gloves",)},
        emit_missing=True,
    )
    assert emit_missing_pipeline.process(tracked, region()) == ()


# 2. Permitted hand-region detections from V03 frame 3.5 (270x480 native portrait) and D7935153
# plus valid lower-body/side-raised hand boxes MUST be preserved without breaking Hardhat/Vest/Mask.
@pytest.mark.parametrize(
    ("case_label", "label", "expected_status", "person_bounds", "gloves_bounds", "conf"),
    [
        # V03 frame 3.5 native portrait (relCy=0.192, relY2=0.287, relCx=0.909)
        (
            "v03-f35-raised-hand",
            "NO-Gloves",
            "MISSING",
            (0.00004, 0.34370, 0.55570, 0.99882),
            (0.45897, 0.40697, 0.55201, 0.53161),
            0.8602,
        ),
        # V03 frame 3.5 wrist bare hand (relCy=0.407, relY2=0.479, relCx=0.904)
        (
            "v03-f35-wrist-hand",
            "NO-Gloves",
            "MISSING",
            (0.00004, 0.34370, 0.55570, 0.99882),
            (0.45570, 0.56369, 0.54947, 0.65756),
            0.6189,
        ),
        # D7935153 portrait hand box (relCy=0.431, relW=0.152, relH=0.156, area=0.024)
        (
            "d793-portrait-hand",
            "NO-Gloves",
            "MISSING",
            (0.01753, 0.01821, 0.97366, 0.87090),
            (0.82876, 0.31981, 0.97387, 0.45243),
            0.7509,
        ),
        # Valid side-waist gloved hand
        (
            "valid-gloves-waist",
            "Gloves",
            "PRESENT",
            (0.20, 0.10, 0.70, 0.95),
            (0.23, 0.52, 0.34, 0.64),
            0.84,
        ),
    ],
)
def test_valid_hand_region_gloves_preserved_in_pipeline_and_preview(
    case_label: str,
    label: str,
    expected_status: str,
    person_bounds: tuple[float, float, float, float],
    gloves_bounds: tuple[float, float, float, float],
    conf: float,
) -> None:
    del case_label
    pipeline = PpePipeline.for_supplemental_profile(
        "nov26-12", emit_negatives=True, allow_mask=True
    )
    tracked = IoUPersonTracker().update(
        batch(detection("Person", person_bounds, 0.94), detection(label, gloves_bounds, conf))
    )
    assert [(o.ppe_item, o.status) for o in pipeline.process(tracked, region())] == [
        ("GLOVES", expected_status)
    ]

    frame, cfg, det_batch = _frame_and_batch(
        (_det("Person", person_bounds, 0.94), _det(label, gloves_bounds, conf))
    )
    tracked_pkt = encode_overlay_metadata_v2_tracked(
        AnalysisFrame(
            frame=frame,
            observation=None,
            configuration=cfg,  # type: ignore[arg-type]
            ppe_region_id="ppe",
            confirmed_ppe_items=frozenset(),
            raw_detections=det_batch,
            enforce_ppe_spatial_guards=True,
        )
    )
    assert [d["className"] for d in tracked_pkt["modelObjects"]["detections"]] == ["Person", label]


def test_v03_frame35_native_portrait_all_five_items_preserved_together() -> None:
    """Permitted V03 f3.5 (270x480) preserves all valid PPE while bad head Gloves doesn't poison."""
    pipeline = PpePipeline.for_supplemental_profile(
        "nov26-12", emit_negatives=True, allow_mask=True
    )
    person = detection("Person", (0.00004, 0.34370, 0.55570, 0.99882), 0.9440)
    hardhat = detection("Hardhat", (0.09341, 0.33620, 0.39064, 0.43424), 0.8926)
    no_vest = detection("NO-Safety Vest", (0.00010, 0.49050, 0.37379, 0.80056), 0.7600)
    no_mask = detection("NO-Mask", (0.12603, 0.33016, 0.36915, 0.53197), 0.8948)
    no_goggles = detection("NO-Goggles", (0.24126, 0.43693, 0.35058, 0.46727), 0.4432)
    valid_no_gloves = detection("NO-Gloves", (0.45897, 0.40697, 0.55201, 0.53161), 0.8602)
    # Hypothetical contradictory head-crown Gloves FP on same person MUST NOT poison NO-Gloves
    bad_head_gloves = detection("Gloves", (0.180, 0.350, 0.300, 0.430), 0.91)

    tracked = IoUPersonTracker().update(
        batch(person, hardhat, no_vest, no_mask, no_goggles, valid_no_gloves, bad_head_gloves)
    )
    assert {(o.ppe_item, o.status) for o in pipeline.process(tracked, region())} == {
        ("HARD_HAT", "PRESENT"),
        ("SAFETY_VEST", "MISSING"),
        ("MASK", "MISSING"),
        ("GOGGLES", "MISSING"),
        ("GLOVES", "MISSING"),
    }


def test_gloves_multi_person_ambiguity_abstains_unknown_for_both() -> None:
    """Shared Gloves/NO-Gloves overlapping two nearby people never assigns to either person."""
    pipeline = PpePipeline.for_model_profile(UNIFIED_PPE_15_PROFILE, allow_mask=True)
    p1 = detection("Person", (0.10, 0.15, 0.55, 0.95), 0.92)
    p2 = detection("Person", (0.35, 0.15, 0.80, 0.95), 0.90)
    shared_gloves = detection("Gloves", (0.40, 0.52, 0.50, 0.62), 0.88)
    shared_goggles = detection("Goggles", (0.40, 0.25, 0.50, 0.31), 0.85)
    frame = TrackedFrame(
        batch=batch(p1, p2, shared_gloves, shared_goggles),
        persons=(TrackedPerson(1, p1), TrackedPerson(2, p2)),
    )
    assert pipeline.process(frame, region()) == ()


def test_guarded_preview_drops_impossible_gloves_and_preserves_detached_objects() -> None:
    """All 4 guarded preview encoders drop impossible Gloves while keeping valid & detached."""
    p1 = _det("Person", (0.05, 0.10, 0.45, 0.95), 0.95)
    p1_hat = _det("Hardhat", (0.16, 0.11, 0.34, 0.24), 0.91)
    p1_vest = _det("Safety Vest", (0.12, 0.42, 0.38, 0.74), 0.89)
    p1_mask = _det("Mask", (0.18, 0.28, 0.32, 0.40), 0.87)
    p1_valid_gloves = _det("Gloves", (0.08, 0.54, 0.17, 0.66), 0.82)
    p1_torso_gloves = _det("Gloves", (0.10, 0.35, 0.40, 0.80), 0.84)
    p1_head_gloves = _det("Gloves", (0.18, 0.12, 0.32, 0.22), 0.78)
    detached_gloves = _det("Gloves", (0.72, 0.45, 0.82, 0.56), 0.71)

    frame, cfg, det_batch = _frame_and_batch(
        (
            p1,
            p1_hat,
            p1_vest,
            p1_mask,
            p1_valid_gloves,
            p1_torso_gloves,
            p1_head_gloves,
            detached_gloves,
        )
    )

    for payload in (
        encode_analysis_frame(
            AnalysisFrame(
                frame=frame,
                observation=None,
                configuration=cfg,  # type: ignore[arg-type]
                ppe_region_id="ppe",
                confirmed_ppe_items=frozenset(),
                raw_detections=det_batch,
                enforce_ppe_spatial_guards=True,
            )
        ),
        encode_overlay_metadata(
            AnalysisFrame(
                frame=frame,
                observation=None,
                configuration=cfg,  # type: ignore[arg-type]
                ppe_region_id="ppe",
                confirmed_ppe_items=frozenset(),
                raw_detections=det_batch,
                enforce_ppe_spatial_guards=True,
            )
        ),
        encode_overlay_metadata_v2_tracked(
            AnalysisFrame(
                frame=frame,
                observation=None,
                configuration=cfg,  # type: ignore[arg-type]
                ppe_region_id="ppe",
                confirmed_ppe_items=frozenset(),
                raw_detections=det_batch,
                enforce_ppe_spatial_guards=True,
            )
        ),
        encode_overlay_metadata_v2_preliminary(
            PreliminaryObjectFrame(
                frame=frame,
                configuration=cfg,  # type: ignore[arg-type]
                ppe_region_id="ppe",
                raw_detections=det_batch,
                enforce_ppe_spatial_guards=True,
            )
        ),
    ):
        emitted = payload["modelObjects"]["detections"]
        emitted_summary = sorted((d["className"], round(d["confidence"], 2)) for d in emitted)
        assert emitted_summary == sorted(
            [
                ("Person", 0.95),
                ("Hardhat", 0.91),
                ("Safety Vest", 0.89),
                ("Mask", 0.87),
                ("Gloves", 0.82),
                ("Gloves", 0.71),
            ]
        )


def test_tracked_preview_nb1_ignores_low_conf_junk_person_owners() -> None:
    """NB1 fix: low-conf junk Person boxes in raw_detections cannot shield mouth Goggles."""
    real_person = _det("Person", (0.20, 0.10, 0.75, 0.95), 0.94)
    # Lower-torso junk Person below tracker confidence (0.42 < 0.60) whose upper half
    # happens to cover the real person's mouth/chest area!
    junk_lower_person = _det("Person", (0.25, 0.45, 0.70, 0.95), 0.42)
    mouth_goggles = _det("Goggles", (0.38, 0.58, 0.56, 0.70), 0.55)
    # Mouth Goggles box (relCy=0.635 on real_person -> impossible mouth region), while on
    # junk_lower_person (y=0.45..0.95) relCy=0.38 and relH=0.24 would falsely pass upper-half.
    valid_mask = _det("Mask", (0.38, 0.46, 0.56, 0.60), 0.88)

    frame, cfg, det_batch = _frame_and_batch(
        (real_person, junk_lower_person, mouth_goggles, valid_mask)
    )

    # Case A: ObservationFrame from tracked pipeline only contains confirmed track for real_person.
    pipeline = Mf05Mf06Pipeline(
        tracker=IoUPersonTracker(new_track_confidence=0.6),
        ppe=PpePipeline.for_model_profile(UNIFIED_PPE_15_PROFILE, allow_mask=True),
        zones=RestrictedZonePipeline(),
        ppe_region_id=cfg.regions[0].region_id,  # type: ignore[attr-defined]
        schema_version="1.1.0",
    )
    tracked_obs_frame = pipeline.observe(
        det_batch,
        region_configuration=cfg,  # type: ignore[arg-type]
        event_id="00000000-0000-4000-8000-000000000901",
    )
    tracked_pkt = encode_overlay_metadata_v2_tracked(
        AnalysisFrame(
            frame=frame,
            observation=tracked_obs_frame,
            configuration=cfg,  # type: ignore[arg-type]
            ppe_region_id=cfg.regions[0].region_id,  # type: ignore[attr-defined]
            confirmed_ppe_items=frozenset(),
            raw_detections=det_batch,
            enforce_ppe_spatial_guards=True,
            person_min_confidence=0.6,
        )
    )
    assert [
        (d["className"], round(d["confidence"], 2))
        for d in tracked_pkt["modelObjects"]["detections"]
    ] == [
        ("Person", 0.94),
        ("Mask", 0.88),
        ("Person", 0.42),
    ]

    # Case B: Even with observation=None, person_min_confidence=0.6 excludes junk_lower_person
    # from acting as a valid spatial owner in AnalysisFrame.
    untracked_pkt = encode_overlay_metadata_v2_tracked(
        AnalysisFrame(
            frame=frame,
            observation=None,
            configuration=cfg,  # type: ignore[arg-type]
            ppe_region_id=cfg.regions[0].region_id,  # type: ignore[attr-defined]
            confirmed_ppe_items=frozenset(),
            raw_detections=det_batch,
            enforce_ppe_spatial_guards=True,
            person_min_confidence=0.6,
        )
    )
    assert [
        (d["className"], round(d["confidence"], 2))
        for d in untracked_pkt["modelObjects"]["detections"]
    ] == [
        ("Person", 0.94),
        ("Mask", 0.88),
        ("Person", 0.42),
    ]


@pytest.mark.anyio
async def test_processing_worker_forwards_tracker_min_conf_to_analysis_frame(
    tmp_path: Path,
) -> None:
    """HeadlessCameraProcessingWorker forwards new_track_confidence to AnalysisFrame for NB1."""
    cfg = _configuration()
    region_id = cfg.regions[0].region_id
    frame = make_test_frame(
        "nb1-worker-test",
        1,
        camera_external_id=cfg.camera_external_id,
        session_id=SESSION_ID,
        captured_at=datetime.now(UTC),
    )

    class _Detector:
        async def detect(self, src_frame: FrameEnvelope) -> DetectionBatch:
            return DetectionBatch.from_frame(
                src_frame,
                model_artifact_id="nov26-balance-only-12class-20ep",
                model_version="v1",
                model_sha256="c" * 64,
                detections=(
                    _det("Person", (0.20, 0.10, 0.75, 0.95), 0.94),
                    _det("Person", (0.25, 0.45, 0.70, 0.95), 0.42),
                    _det("Goggles", (0.38, 0.58, 0.56, 0.70), 0.55),
                    _det("Mask", (0.38, 0.46, 0.56, 0.60), 0.88),
                ),
            )

    store = RegionConfigurationStore()
    await store.apply(cfg)
    analyzed: list[AnalysisFrame] = []
    outbox = SqliteEventOutbox((tmp_path / "nb1-worker.sqlite3").resolve())

    def handle(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(202, json={"eventId": "e1", "status": "PROCESSED", "alertIds": []})

    async with BackendClient(
        "http://backend:3000", "token", transport=httpx.MockTransport(handle)
    ) as client:
        worker = HeadlessCameraProcessingWorker(
            stream=FakeStream([frame]),  # type: ignore[arg-type]
            detector=_Detector(),
            pipeline=Mf05Mf06Pipeline(
                tracker=IoUPersonTracker(new_track_confidence=0.6),
                ppe=PpePipeline.for_model_profile(UNIFIED_PPE_15_PROFILE, allow_mask=True),
                zones=RestrictedZonePipeline(),
                ppe_region_id=region_id,
                schema_version="1.1.0",
            ),
            ppe_region_id=region_id,
            configurations=store,
            outbox=outbox,
            dispatcher=OutboxDispatcher(outbox, client),
            delivery_interval_seconds=0.05,
            analysis_observer=analyzed.append,
            experimental_object_preview=True,
        )
        await worker.run()

    assert len(analyzed) == 1
    assert analyzed[0].enforce_ppe_spatial_guards is True
    assert analyzed[0].person_min_confidence == 0.6
    pkt = encode_overlay_metadata_v2_tracked(analyzed[0])
    assert "Goggles" not in [d["className"] for d in pkt["modelObjects"]["detections"]]


# 3. Frame dimension & coordinate transform integrity on YOLO/YOLOE runner output + normalization.
@pytest.mark.parametrize(
    ("frame_w", "frame_h", "bad_orig_shape"),
    [
        (270, 480, (270, 480)),  # Swapped (W, H) instead of (H, W)
        (270, 480, (640, 640)),  # Un-inverted letterbox shape instead of source frame shape
        (640, 480, (480, 480)),  # Mismatched width
    ],
)
def test_ultralytics_runner_rejects_mismatched_orig_shape_to_prevent_box_stretch(
    frame_w: int,
    frame_h: int,
    bad_orig_shape: tuple[int, int],
) -> None:
    frame = _portrait_or_landscape_frame(frame_w, frame_h, seq=2)
    result = _ShapeResult(
        FakeBoxes(
            xyxy=[[20.0, 40.0, 120.0, 200.0]],
            confidence=[0.9],
            class_ids=[0.0],
        ),
        {0: "person", 1: "hard_hat"},
        orig_shape=bad_orig_shape,
    )
    runner = UltralyticsYoloRunner(
        model_factory=lambda _: FakeModel([result]),
        image_factory=fake_bgr_image,
    )
    runner.load(make_artifact())

    with pytest.raises(InferenceResultError, match="shape"):
        runner.predict(frame)


def test_ultralytics_runner_accepts_empty_result_only_when_orig_shape_matches_or_omitted() -> None:
    frame = _portrait_or_landscape_frame(270, 480, seq=3)
    bad_empty = _ShapeResult(None, {0: "person", 1: "hard_hat"}, orig_shape=(640, 640))
    runner_bad = UltralyticsYoloRunner(
        model_factory=lambda _: FakeModel([bad_empty]),
        image_factory=fake_bgr_image,
    )
    runner_bad.load(make_artifact())
    with pytest.raises(InferenceResultError, match="shape"):
        runner_bad.predict(frame)

    good_empty = _ShapeResult(None, {0: "person", 1: "hard_hat"}, orig_shape=(480, 270))
    runner_good = UltralyticsYoloRunner(
        model_factory=lambda _: FakeModel([good_empty]),
        image_factory=fake_bgr_image,
    )
    runner_good.load(make_artifact())
    assert runner_good.predict(frame) == ()


def test_yoloe_runner_rejects_mismatched_orig_shape(tmp_path: Path) -> None:
    pe_path = tmp_path / "prompts.npy"
    header = (
        repr({"descr": "<f4", "fortran_order": False, "shape": (1, 3, 512)}).encode("latin1")
        + b"\n"
    )
    raw = (
        b"\x93NUMPY\x01\x00"
        + struct.pack("<H", len(header))
        + header
        + (struct.pack("<f", 0.0) * (3 * 512))
    )
    pe_path.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()

    frame = _portrait_or_landscape_frame(270, 480, seq=4)
    bad_result = _ShapeResult(
        FakeBoxes(xyxy=[[10.0, 20.0, 80.0, 120.0]], confidence=[0.8], class_ids=[0.0]),
        {0: "face mask", 1: "safety harness", 2: "carabiner"},
        orig_shape=(270, 480),
    )
    artifact = make_artifact(
        class_map=((0, "face mask"), (1, "safety harness"), (2, "carabiner")),
    )
    runner = UltralyticsYoloePresentOnlyRunner(
        prompt_embedding_path=pe_path,
        prompt_embedding_sha256=sha,
        prompt_names=("face mask", "safety harness", "carabiner"),
        model_factory=lambda _p, _n, _v, _s: FakeModel([bad_result]),
        image_factory=fake_bgr_image,
    )
    runner.load(artifact)
    with pytest.raises(InferenceResultError, match="shape"):
        runner.predict(frame)


def test_portrait_270x480_and_landscape_640x480_end_to_end_pixel_normalization_and_preview() -> (
    None
):
    """Pixel boxes normalize cleanly via actual (frame.width, frame.height) without stretch."""
    v03_artifact = make_artifact(
        class_map=tuple(UNIFIED_PPE_15_PROFILE.class_map),
        image_size=(640, 640),
    )
    portrait_frame = _portrait_or_landscape_frame(270, 480, seq=5)
    # V03 270x480 pixel coords: person [0.0, 165.0, 150.0, 479.4], NO-Gloves [123.9..149.0]
    portrait_res = _ShapeResult(
        FakeBoxes(
            xyxy=[
                [0.0, 165.0, 150.0, 479.4],
                [123.9, 195.3, 149.0, 255.2],
                [65.1, 209.7, 94.7, 224.3],
                [25.2, 161.4, 105.5, 208.4],
                [0.0, 235.4, 100.9, 384.3],
                [34.0, 158.5, 99.7, 255.3],
            ],
            confidence=[0.94, 0.86, 0.44, 0.89, 0.76, 0.89],
            class_ids=[0.0, 6.0, 10.0, 1.0, 4.0, 12.0],
        ),
        dict(UNIFIED_PPE_15_PROFILE.class_map),
        orig_shape=(480, 270),
    )
    runner = UltralyticsYoloRunner(
        model_factory=lambda _: FakeModel([portrait_res]),
        image_factory=lambda f: FakeImage(f),
    )
    runner.load(v03_artifact)
    detector = Yolo11Detector(v03_artifact, runner)
    det_batch = asyncio.run(detector.detect(portrait_frame))

    assert (det_batch.frame_width, det_batch.frame_height) == (270, 480)
    ng = next(d for d in det_batch.detections if d.class_name == "NO-Gloves")
    assert ng.bounding_box.x1 == pytest.approx(123.9 / 270.0, abs=1e-6)
    assert ng.bounding_box.y1 == pytest.approx(195.3 / 480.0, abs=1e-6)
    assert ng.bounding_box.x2 == pytest.approx(149.0 / 270.0, abs=1e-6)
    assert ng.bounding_box.y2 == pytest.approx(255.2 / 480.0, abs=1e-6)

    cfg = _configuration()
    pkt = encode_overlay_metadata_v2_tracked(
        AnalysisFrame(
            frame=portrait_frame,
            observation=None,
            configuration=cfg,  # type: ignore[arg-type]
            ppe_region_id="ppe",
            confirmed_ppe_items=frozenset(),
            raw_detections=det_batch,
            enforce_ppe_spatial_guards=True,
        )
    )
    assert (pkt["width"], pkt["height"]) == (270, 480)
    assert any(d["className"] == "NO-Gloves" for d in pkt["modelObjects"]["detections"])
    assert any(d["className"] == "NO-Goggles" for d in pkt["modelObjects"]["detections"])

    landscape_frame = _portrait_or_landscape_frame(640, 480, seq=6)
    landscape_res = _ShapeResult(
        FakeBoxes(
            xyxy=[
                [128.0, 48.0, 448.0, 456.0],
                [147.2, 249.6, 217.6, 307.2],
                [236.8, 105.6, 339.2, 134.4],
            ],
            confidence=[0.95, 0.85, 0.72],
            class_ids=[0.0, 5.0, 9.0],
        ),
        dict(UNIFIED_PPE_15_PROFILE.class_map),
        orig_shape=(480, 640),
    )
    l_runner = UltralyticsYoloRunner(
        model_factory=lambda _: FakeModel([landscape_res]),
        image_factory=lambda f: FakeImage(f),
    )
    l_runner.load(v03_artifact)
    l_batch = asyncio.run(Yolo11Detector(v03_artifact, l_runner).detect(landscape_frame))
    assert (l_batch.frame_width, l_batch.frame_height) == (640, 480)
    gloves_det = next(d for d in l_batch.detections if d.class_name == "Gloves")
    assert gloves_det.bounding_box.x1 == pytest.approx(147.2 / 640.0, abs=1e-6)
    assert gloves_det.bounding_box.y1 == pytest.approx(249.6 / 480.0, abs=1e-6)
    assert gloves_det.bounding_box.x2 == pytest.approx(217.6 / 640.0, abs=1e-6)
    assert gloves_det.bounding_box.y2 == pytest.approx(307.2 / 480.0, abs=1e-6)

    l_pkt = encode_overlay_metadata_v2_tracked(
        AnalysisFrame(
            frame=landscape_frame,
            observation=None,
            configuration=cfg,  # type: ignore[arg-type]
            ppe_region_id="ppe",
            confirmed_ppe_items=frozenset(),
            raw_detections=l_batch,
            enforce_ppe_spatial_guards=True,
        )
    )
    assert (l_pkt["width"], l_pkt["height"]) == (640, 480)
    assert {d["className"] for d in l_pkt["modelObjects"]["detections"]} == {
        "Person",
        "Gloves",
        "Goggles",
    }


def test_full_body_mouth_goggles_passes_coarse_upper_half_heuristic_known_limitation() -> None:
    """Known limitation: full-body boxes place mouth/chin inside upper 50%, so coarse heuristic
    passes unless actual face landmarks or improved model localization are added."""
    person_box = NormalizedBoundingBox(x1=0.30, y1=0.05, x2=0.65, y2=0.95)
    # Realistic full-body mouth/chin FP: y=0.176..0.221 -> relCy=0.165 <= 0.50, relH=0.05 <= 0.35
    full_body_mouth_box = NormalizedBoundingBox(x1=0.43, y1=0.176, x2=0.52, y2=0.221)
    assert fits_goggles_eye_region(person_box, full_body_mouth_box) is True

    pipeline = PpePipeline.for_supplemental_profile(
        "nov26-12", emit_negatives=True, allow_mask=True
    )
    tracked = IoUPersonTracker().update(
        batch(
            detection("Person", (0.30, 0.05, 0.65, 0.95), 0.93),
            detection("Goggles", (0.43, 0.176, 0.52, 0.221), 0.48),
        )
    )
    assert [(o.ppe_item, o.status) for o in pipeline.process(tracked, region())] == [
        ("GOGGLES", "PRESENT")
    ]


def test_overhead_central_hand_gloves_abstains_under_coarse_crown_heuristic_known_limitation() -> (
    None
):
    """Known limitation: Gloves guard is not hand-pose estimation; central overhead raised-hand or
    cropped-head hand boxes falling inside the top-crown band abstain cleanly as UNKNOWN."""
    person_box = NormalizedBoundingBox(x1=0.20, y1=0.10, x2=0.70, y2=0.95)
    # Central overhead hand: y2 rel = (0.22 - 0.10) / 0.85 = 0.141 <= 0.18, relCx = 0.56
    overhead_hand_box = NormalizedBoundingBox(x1=0.42, y1=0.11, x2=0.54, y2=0.22)
    assert fits_gloves_hand_region(person_box, overhead_hand_box) is False

    pipeline = PpePipeline.for_supplemental_profile(
        "nov26-12", emit_negatives=True, allow_mask=True
    )
    tracked = IoUPersonTracker().update(
        batch(
            detection("Person", (0.20, 0.10, 0.70, 0.95), 0.92),
            detection("Gloves", (0.42, 0.11, 0.54, 0.22), 0.82),
        )
    )
    assert pipeline.process(tracked, region()) == ()

    emit_missing = PpePipeline(
        class_names_by_item={"GLOVES": ("Gloves",)},
        missing_class_names_by_item={"GLOVES": ("NO-Gloves",)},
        emit_missing=True,
    )
    assert emit_missing.process(tracked, region()) == ()
