"""RED/GREEN regressions for Goggles eye-region localization and preview spatial guards."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import httpx
import pytest
from test_ppe_pipeline import batch, detection, region
from test_processing_worker import FakeStream, _configuration

from smartsite_ai.core.region_configuration_store import RegionConfigurationStore
from smartsite_ai.evidence.models import FrameBatchBindingError
from smartsite_ai.inference.models import DetectionBatch, NormalizedDetection
from smartsite_ai.inference.ppe_profiles import UNIFIED_PPE_15_PROFILE
from smartsite_ai.ingestion.testing import make_test_frame
from smartsite_ai.integrations.backend_client import BackendClient
from smartsite_ai.integrations.outbox import OutboxDispatcher, SqliteEventOutbox
from smartsite_ai.pipelines.analysis_frame import AnalysisFrame, PreliminaryObjectFrame
from smartsite_ai.pipelines.mf05_mf06 import Mf05Mf06Pipeline
from smartsite_ai.pipelines.ppe import PpePipeline
from smartsite_ai.pipelines.zones import RestrictedZonePipeline
from smartsite_ai.processing_worker import HeadlessCameraProcessingWorker
from smartsite_ai.runtime.analysis_preview import (
    AnalysisPreviewObserver,
    encode_analysis_frame,
    encode_overlay_metadata,
    encode_overlay_metadata_v2_preliminary,
    encode_overlay_metadata_v2_tracked,
)
from smartsite_ai.runtime.inference_lane import PriorityDetectorLane
from smartsite_ai.runtime.preliminary_preview import PreliminaryObjectPreviewWorker
from smartsite_ai.tracking import IoUPersonTracker

SESSION_ID = UUID("00000000-0000-4000-8000-000000000484")
CLASS_ID_BY_NAME = {name: class_id for class_id, name in UNIFIED_PPE_15_PROFILE.class_map}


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


def _frame_and_batch(
    detections: tuple[NormalizedDetection, ...], *, seq: int = 138
) -> tuple[object, object, DetectionBatch]:
    configuration = _configuration()
    frame = make_test_frame(
        "goggles-preview-guard",
        seq,
        camera_external_id=configuration.camera_external_id,
        session_id=SESSION_ID,
    )
    det_batch = DetectionBatch.from_frame(
        frame,
        model_artifact_id="nov26-balance-only-12class-20ep",
        model_version="v1",
        model_sha256="b" * 64,
        detections=detections,
    )
    return frame, configuration, det_batch


# 1. Owner-authorized live camera 1105fc6a mouth/chin/mask-enclosing Goggles PRESENT boxes
# and saved permitted V02/G02 bare-face/hand-belt false positives MUST abstain UNKNOWN
# (NEVER PRESENT and NEVER fabricated MISSING even when emit_missing=True).
@pytest.mark.parametrize(
    ("fixture_id", "person_bounds", "goggles_bounds", "conf"),
    [
        # Live camera 1105fc6a seq=138: relCy=0.625, relY1=0.456..0.794 (encloses mouth/mask)
        (
            "cam1105-seq138-mouth",
            (0.422, 0.341, 0.814, 0.989),
            (0.440, 0.637, 0.804, 0.856),
            0.4953,
        ),
        # Live camera 1105fc6a seq=149: relCy=0.590, relY1=0.417..0.762 (encloses mouth/mask)
        (
            "cam1105-seq149-mouth",
            (0.423, 0.343, 0.839, 0.990),
            (0.454, 0.613, 0.816, 0.836),
            0.5126,
        ),
        # Live camera 1105fc6a seq=163: relCy=0.447 but dips over mouth (upper_cov=0.678 < 0.75)
        (
            "cam1105-seq163-dips-mouth",
            (0.205, 0.004, 0.989, 0.981),
            (0.358, 0.297, 0.676, 0.585),
            0.4250,
        ),
        # Live camera 1105fc6a seq=164: relCy=0.547, relH=0.408 (lower-face/chest)
        (
            "cam1105-seq164-lower-face",
            (0.218, 0.144, 0.971, 0.987),
            (0.336, 0.433, 0.642, 0.777),
            0.2950,
        ),
        # Permitted PD V02 bare-face f787: whole-face Goggles FP (upper_cov=0.555, relH=0.510)
        (
            "v02-f787-bareface",
            (0.3079, 0.0547, 0.9744, 0.9857),
            (0.5355, 0.2565, 0.7995, 0.7314),
            0.3000,
        ),
        # Permitted PD V02 bare-face f839: whole-face Goggles FP (upper_cov=0.582, relH=0.528)
        (
            "v02-f839-bareface",
            (0.3089, 0.0556, 0.9768, 0.9857),
            (0.5375, 0.2352, 0.7947, 0.7260),
            0.3071,
        ),
        # Permitted PD V02 bare-face f1761: whole-face Goggles FP (upper_cov=0.521, relH=0.529)
        (
            "v02-f1761-bareface",
            (0.2880, 0.0683, 0.9440, 0.9855),
            (0.4359, 0.2744, 0.7100, 0.7592),
            0.2908,
        ),
        # Permitted PD V02 bare-face f1154: lower-face/neck Goggles FP (relCy=0.625, relH=0.575)
        (
            "v02-f1154-bareface",
            (0.4946, 0.0056, 0.9990, 0.9860),
            (0.5037, 0.3367, 0.8908, 0.9009),
            0.2511,
        ),
        # Permitted PD V02 bare-face f1251: oversized face Goggles FP (relH=0.398 > 0.35)
        (
            "v02-f1251-bareface-oversized",
            (0.5040, 0.0000, 0.9990, 0.9862),
            (0.5251, 0.1670, 0.9252, 0.5591),
            0.3114,
        ),
        # Permitted PD G02 hand/belt Goggles FP (relCy=0.740)
        (
            "g02-hand-belt",
            (0.3685, 0.0412, 0.9755, 0.9924),
            (0.4105, 0.7170, 0.4745, 0.7728),
            0.2616,
        ),
    ],
)
def test_non_eye_region_positive_goggles_abstains_unknown_without_fabricating_missing(
    fixture_id: str,
    person_bounds: tuple[float, float, float, float],
    goggles_bounds: tuple[float, float, float, float],
    conf: float,
) -> None:
    del fixture_id
    tracked = IoUPersonTracker().update(
        batch(
            detection("Person", person_bounds, 0.92),
            detection("Goggles", goggles_bounds, conf),
        )
    )
    # 1. Standard nov26-12 / native-ppe-10 (emit_missing=False) -> UNKNOWN (empty)
    standard = PpePipeline.for_supplemental_profile(
        "nov26-12", emit_negatives=True, allow_mask=True
    )
    assert standard.process(tracked, region()) == ()
    assert standard.process_camera(tracked, (), ("GOGGLES",)) == ()

    # 2. Legacy emit_missing=True fallback -> MUST ALSO abstain UNKNOWN, NEVER fabricate MISSING!
    emit_missing_pipeline = PpePipeline(
        class_names_by_item={"GOGGLES": ("Goggles",)},
        missing_class_names_by_item={},
        emit_missing=True,
    )
    assert emit_missing_pipeline.process(tracked, region()) == ()


# 2. Saved permitted true-positive Goggles contrasts + eye-region NO-Goggles MUST be 100% preserved
# in BOTH PpePipeline AND guarded modelObjects preview!
@pytest.mark.parametrize(
    ("fixture_id", "label", "expected_status", "person_bounds", "goggles_bounds", "conf"),
    [
        # US Navy PD DVIDS-7517812 (standing eyewear: relCy=0.085, upper_cov=1.00, relH=0.048)
        (
            "dvids-7517812",
            "Goggles",
            "PRESENT",
            (0.1995, 0.0130, 0.4880, 0.9738),
            (0.3156, 0.0712, 0.3896, 0.1173),
            0.2680,
        ),
        # US Navy PD D7935153 (goggles, bare mouth: relCy=0.231, upper_cov=1.00, relH=0.086)
        (
            "d7935153",
            "Goggles",
            "PRESENT",
            (0.0175, 0.0182, 0.9737, 0.8709),
            (0.2911, 0.1782, 0.5405, 0.2517),
            0.8119,
        ),
        # Permitted CC BY-SA M01 (mask + goggles, relCy=0.288, upper_cov=1.00, relH=0.119)
        (
            "m01-mask-goggles",
            "Goggles",
            "PRESENT",
            (0.2095, 0.1853, 0.4404, 0.6828),
            (0.2705, 0.2989, 0.3234, 0.3582),
            0.3923,
        ),
        # Permitted CC BY-SA G01 (chest-up goggles, relCy=0.317, upper_cov=1.00, relH=0.163)
        (
            "g01-chest-up",
            "Goggles",
            "PRESENT",
            (0.2410, 0.1220, 0.8874, 0.9885),
            (0.4173, 0.3265, 0.6550, 0.4674),
            0.7301,
        ),
        # CC BY-SA M02 (tight portrait mask+goggles: relCy=0.422, upper_cov=0.932, relH=0.180)
        (
            "m02-tight-portrait",
            "Goggles",
            "PRESENT",
            (0.0000, 0.0726, 1.0000, 1.0000),
            (0.3079, 0.3809, 0.7098, 0.5476),
            0.4549,
        ),
        # US Army PD V03 f97 eye-region NO-Goggles (relCy=0.161, upper_cov=1.00, relH=0.038)
        (
            "v03-f97-no-goggles",
            "NO-Goggles",
            "MISSING",
            (0.0010, 0.3350, 0.4200, 0.9980),
            (0.1450, 0.4290, 0.2460, 0.4540),
            0.5526,
        ),
        # CDC/NIOSH PD V02 f1259 eye NO-Goggles (relCy=0.317, upper_cov=1.00, relH=0.072)
        (
            "v02-f1259-no-goggles",
            "NO-Goggles",
            "MISSING",
            (0.3538, 0.0042, 0.9964, 0.9821),
            (0.6386, 0.2791, 0.7947, 0.3493),
            0.2646,
        ),
    ],
)
def test_true_eye_region_goggles_and_no_goggles_preserved_in_pipeline_and_guarded_preview(
    fixture_id: str,
    label: str,
    expected_status: str,
    person_bounds: tuple[float, float, float, float],
    goggles_bounds: tuple[float, float, float, float],
    conf: float,
) -> None:
    del fixture_id
    pipeline = PpePipeline.for_supplemental_profile(
        "nov26-12", emit_negatives=True, allow_mask=True
    )
    tracked = IoUPersonTracker().update(
        batch(detection("Person", person_bounds, 0.90), detection(label, goggles_bounds, conf))
    )
    assert [(o.ppe_item, o.status) for o in pipeline.process(tracked, region())] == [
        ("GOGGLES", expected_status)
    ]

    frame, cfg, det_batch = _frame_and_batch(
        (_det("Person", person_bounds, 0.90), _det(label, goggles_bounds, conf))
    )
    tracked_payload = encode_overlay_metadata_v2_tracked(
        AnalysisFrame(
            frame=frame,  # type: ignore[arg-type]
            observation=None,
            configuration=cfg,  # type: ignore[arg-type]
            ppe_region_id="ppe",
            confirmed_ppe_items=frozenset(),
            raw_detections=det_batch,
            enforce_ppe_spatial_guards=True,
        )
    )
    tracked_names = [d["className"] for d in tracked_payload["modelObjects"]["detections"]]
    assert tracked_names == ["Person", label]

    if label == "Goggles":
        prelim_payload = encode_overlay_metadata_v2_preliminary(
            PreliminaryObjectFrame(
                frame=frame,  # type: ignore[arg-type]
                configuration=cfg,  # type: ignore[arg-type]
                ppe_region_id="ppe",
                raw_detections=det_batch,
                enforce_ppe_spatial_guards=True,
            )
        )
        prelim_names = [d["className"] for d in prelim_payload["modelObjects"]["detections"]]
        assert prelim_names == ["Person", "Goggles"]


def test_mouth_goggles_does_not_poison_eye_no_goggles_and_preserves_good_mask_helmet_vest() -> None:
    """Mouth Goggles FP never cancels eye NO-Goggles and never harms Hardhat/Vest/Mask."""
    pipeline = PpePipeline.for_model_profile(UNIFIED_PPE_15_PROFILE, allow_mask=True)
    person = detection("Person", (0.20, 0.10, 0.70, 0.95), 0.94)
    hardhat = detection("Hardhat", (0.33, 0.11, 0.57, 0.24), 0.91)
    vest = detection("Safety Vest", (0.26, 0.44, 0.64, 0.76), 0.89)
    mask = detection("Mask", (0.36, 0.30, 0.54, 0.42), 0.86)
    eye_no_goggles = detection("NO-Goggles", (0.37, 0.22, 0.53, 0.28), 0.42)
    mouth_goggles_fp = detection("Goggles", (0.32, 0.54, 0.58, 0.74), 0.82)

    tracked = IoUPersonTracker().update(
        batch(person, hardhat, vest, mask, eye_no_goggles, mouth_goggles_fp)
    )
    assert {(o.ppe_item, o.status) for o in pipeline.process(tracked, region())} == {
        ("HARD_HAT", "PRESENT"),
        ("SAFETY_VEST", "PRESENT"),
        ("MASK", "PRESENT"),
        ("GOGGLES", "MISSING"),
    }


def test_guarded_preview_blocks_impossible_goggles_and_preserves_detached_and_valid_objects() -> (
    None
):
    """Preview blocks impossible person-owned Goggles while preserving detached & valid objects."""
    # Person 1 (isolated left): valid Hardhat, Vest, Mask, eye Goggles + impossible mouth Goggles.
    p1 = _det("Person", (0.05, 0.10, 0.40, 0.95), 0.94)
    p1_hat = _det("Hardhat", (0.14, 0.11, 0.31, 0.23), 0.91)
    p1_vest = _det("Safety Vest", (0.10, 0.42, 0.35, 0.74), 0.88)
    p1_mask = _det("Mask", (0.16, 0.29, 0.29, 0.40), 0.85)
    p1_eye_goggles = _det("Goggles", (0.16, 0.22, 0.29, 0.28), 0.64)
    p1_mouth_goggles = _det("Goggles", (0.12, 0.56, 0.34, 0.78), 0.81)

    # Person 2 (tall, y=0.05..0.95) & Person 3 (shorter, y=0.35..0.95) overlapping right
    # (IoU=0.364 < 0.50 so both survive preliminary class-0 NMS):
    # - lower-torso Goggles (y=0.72..0.80): impossible for BOTH P2 and P3 -> DROPPED!
    # - eye-level Goggles for P3 (y=0.45..0.52): fits P3's eye region -> PRESERVED in raw preview!
    p2 = _det("Person", (0.55, 0.05, 0.85, 0.95), 0.92)
    p3 = _det("Person", (0.65, 0.35, 0.95, 0.95), 0.91)
    both_impossible_goggles = _det("Goggles", (0.70, 0.72, 0.80, 0.80), 0.79)
    p3_eye_goggles = _det("Goggles", (0.70, 0.45, 0.80, 0.52), 0.77)

    # Detached objects (0 owning Person near x=0.44..0.52) -> PRESERVED (OBJECT_DETECTION_ONLY)!
    detached_hat = _det("Hardhat", (0.44, 0.12, 0.52, 0.20), 0.74)
    detached_goggles = _det("Goggles", (0.44, 0.24, 0.52, 0.30), 0.72)

    frame, cfg, det_batch = _frame_and_batch(
        (
            p1,
            p1_hat,
            p1_vest,
            p1_mask,
            p1_eye_goggles,
            p1_mouth_goggles,
            p2,
            p3,
            both_impossible_goggles,
            p3_eye_goggles,
            detached_hat,
            detached_goggles,
        )
    )

    for payload in (
        encode_analysis_frame(
            AnalysisFrame(
                frame=frame,  # type: ignore[arg-type]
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
                frame=frame,  # type: ignore[arg-type]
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
                frame=frame,  # type: ignore[arg-type]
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
                frame=frame,  # type: ignore[arg-type]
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
                ("Person", 0.94),
                ("Hardhat", 0.91),
                ("Safety Vest", 0.88),
                ("Mask", 0.85),
                ("Goggles", 0.64),
                ("Person", 0.92),
                ("Person", 0.91),
                ("Goggles", 0.77),
                ("Hardhat", 0.74),
                ("Goggles", 0.72),
            ]
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sequence_number", 999),
        ("camera_external_id", "wrong-camera"),
        ("session_id", UUID("99999999-9999-4999-8999-999999999999")),
        ("frame_width", 320),
        ("frame_height", 240),
    ],
)
def test_guarded_preview_fails_closed_on_wrong_frame_binding(field: str, value: object) -> None:
    frame, cfg, det_batch = _frame_and_batch(
        (_det("Person", (0.2, 0.1, 0.6, 0.9), 0.9), _det("Goggles", (0.3, 0.2, 0.5, 0.26), 0.7))
    )
    wrong = det_batch.model_copy(update={field: value})
    with pytest.raises(FrameBatchBindingError):
        encode_overlay_metadata_v2_tracked(
            AnalysisFrame(
                frame=frame,  # type: ignore[arg-type]
                observation=None,
                configuration=cfg,  # type: ignore[arg-type]
                ppe_region_id="ppe",
                confirmed_ppe_items=frozenset(),
                raw_detections=wrong,
                enforce_ppe_spatial_guards=True,
            )
        )
    with pytest.raises(FrameBatchBindingError):
        encode_overlay_metadata_v2_preliminary(
            PreliminaryObjectFrame(
                frame=frame,  # type: ignore[arg-type]
                configuration=cfg,  # type: ignore[arg-type]
                ppe_region_id="ppe",
                raw_detections=wrong,
                enforce_ppe_spatial_guards=True,
            )
        )


@pytest.mark.anyio
async def test_live_workers_enable_ppe_spatial_guards_on_emitted_preview_packets(
    tmp_path: Path,
) -> None:
    """Both live preview workers drop impossible mouth Goggles while keeping valid objects."""
    cfg = _configuration()
    region_id = cfg.regions[0].region_id
    now = datetime.now(UTC)
    frame = make_test_frame(
        "live-worker-guard",
        1,
        camera_external_id=cfg.camera_external_id,
        session_id=SESSION_ID,
        captured_at=now,
    )
    tracked_dets = (
        _det("Person", (0.422, 0.341, 0.814, 0.989), 0.93),
        _det("Hardhat", (0.490, 0.350, 0.740, 0.480), 0.91),
        _det("Safety Vest", (0.460, 0.680, 0.780, 0.950), 0.89),
        _det("Mask", (0.490, 0.520, 0.740, 0.740), 0.88),
        # Live 1105fc6a seq=138 mouth-enclosing Goggles FP -> MUST NOT leak to preview!
        _det("Goggles", (0.440, 0.637, 0.804, 0.856), 0.4953),
        # Detached background Hardhat -> PRESERVED (detached-object semantics)!
        _det("Hardhat", (0.050, 0.100, 0.150, 0.200), 0.65),
    )
    prelim_dets = (
        # Real Person + NMS duplicate Person (deduplicated in preliminary before guard check)
        _det("Person", (0.422, 0.341, 0.814, 0.989), 0.93),
        _det("Person", (0.425, 0.344, 0.810, 0.985), 0.70),
        _det("Mask", (0.490, 0.520, 0.740, 0.740), 0.88),
        _det("Goggles", (0.440, 0.637, 0.804, 0.856), 0.4953),
    )

    class _Detector:
        def __init__(self, payload_dets: tuple[NormalizedDetection, ...]) -> None:
            self._payload_dets = payload_dets

        async def detect(self, src_frame):
            return DetectionBatch.from_frame(
                src_frame,
                model_artifact_id="nov26-balance-only-12class-20ep",
                model_version="v1",
                model_sha256="b" * 64,
                detections=self._payload_dets,
            )

    # 1. HeadlessCameraProcessingWorker -> AnalysisFrame.enforce_ppe_spatial_guards=True
    store = RegionConfigurationStore()
    await store.apply(cfg)
    analyzed: list[AnalysisFrame] = []
    outbox = SqliteEventOutbox((tmp_path / "guard-worker.sqlite3").resolve())

    def handle(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(202, json={"eventId": "e1", "status": "PROCESSED", "alertIds": []})

    async with BackendClient(
        "http://backend:3000", "token", transport=httpx.MockTransport(handle)
    ) as client:
        worker = HeadlessCameraProcessingWorker(
            stream=FakeStream([frame]),  # type: ignore[arg-type]
            detector=_Detector(tracked_dets),
            pipeline=Mf05Mf06Pipeline(
                tracker=IoUPersonTracker(),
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
    tracked_pkt = encode_overlay_metadata_v2_tracked(analyzed[0])
    assert [d["className"] for d in tracked_pkt["modelObjects"]["detections"]] == [
        "Person",
        "Hardhat",
        "Safety Vest",
        "Mask",
        "Hardhat",
    ]

    # 2. PreliminaryObjectPreviewWorker -> PreliminaryObjectFrame.enforce_ppe_spatial_guards=True
    # With person_nms_iou_threshold=0.5, the duplicate Person is deduplicated first, so Mask stays
    # uniquely owned by the surviving Person while mouth Goggles and orphan Goggles are dropped!
    async def always_current(_item: object) -> bool:
        return True

    async def get_cfg(_ext: str):
        return cfg

    analysis = AnalysisPreviewObserver(
        cfg.camera_external_id, current=always_current, clock=lambda: now
    )
    lane = PriorityDetectorLane(_Detector(prelim_dets))
    prelim_worker = PreliminaryObjectPreviewWorker(
        camera_external_id=cfg.camera_external_id,
        ppe_region_id=region_id,
        lane=lane,
        analysis=analysis,
        configuration_provider=get_cfg,
        owns_frame=lambda _f: True,
        person_min_confidence=0.6,
        person_nms_iou_threshold=0.5,
        clock=lambda: now,
    )
    await analysis.start()
    await prelim_worker.start()
    try:
        prelim_worker.offer(frame)
        deadline = asyncio.get_running_loop().time() + 2.0
        while prelim_worker.completed_previews < 1:
            assert asyncio.get_running_loop().time() < deadline
            await asyncio.sleep(0.01)
        latest = await analysis.latest_preliminary_metadata_v2(
            expected_session_id=str(SESSION_ID), after_sequence=-1, max_sequence=10
        )
        assert latest is not None
        assert [d["className"] for d in latest["modelObjects"]["detections"]] == ["Person", "Mask"]
    finally:
        await prelim_worker.stop()
        await prelim_worker.wait_for_release()
        await analysis.stop()
        await analysis.wait_for_release()


@pytest.mark.parametrize(
    "encode", [encode_overlay_metadata, encode_overlay_metadata_v2_tracked, encode_analysis_frame]
)
def test_second_person_before_track_admission_still_has_spatial_guards(monkeypatch, encode):
    from smartsite_ai.pipelines._geometry import FaceEyeMouthLandmarks, owner_box_key
    from smartsite_ai.runtime import analysis_preview

    first = _det("Person", (0.05, 0.1, 0.35, 0.9), 0.95)
    second = _det("Person", (0.55, 0.15, 0.85, 0.85), 0.9)
    face = FaceEyeMouthLandmarks(
        _det("Person", (0.63, 0.19, 0.77, 0.34)).bounding_box,
        (0.7, 0.25),
        (0.7, 0.28),
        (0.7, 0.31),
        0.06,
        0.99,
    )
    frame, cfg, raw = _frame_and_batch(
        (
            first,
            second,
            _det("Goggles", (0.64, 0.62, 0.75, 0.67)),
            _det("Goggles", (0.66, 0.30, 0.74, 0.32)),
            _det("Goggles", (0.60, 0.22, 0.80, 0.27)),
            _det("Gloves", (0.57, 0.25, 0.83, 0.75)),
            _det("fullbody-Harness", (0.67, 0.23, 0.73, 0.27)),
            _det("Lanyard-Hook", (0.67, 0.23, 0.73, 0.27)),
            _det("Hardhat", (0.61, 0.15, 0.79, 0.21)),
            _det("Safety Vest", (0.58, 0.35, 0.81, 0.56)),
            _det("Goggles", (0.42, 0.4, 0.48, 0.45)),
        )
    )
    monkeypatch.setattr(
        analysis_preview, "_extract_tracked_person_boxes", lambda _: [first.bounding_box]
    )
    item = AnalysisFrame(
        frame=frame,
        observation=None,
        configuration=cfg,
        ppe_region_id="ppe",
        confirmed_ppe_items=frozenset(),
        raw_detections=raw,
        enforce_ppe_spatial_guards=True,
        face_landmarks_by_owner=((owner_box_key(second.bounding_box), face),),
    )
    assert sorted(d["className"] for d in encode(item)["modelObjects"]["detections"]) == [
        "Goggles",
        "Goggles",
        "Hardhat",
        "Person",
        "Person",
        "Safety Vest",
    ]
