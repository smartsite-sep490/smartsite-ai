"""TDD regressions for the optional YuNet eye-localization guard candidate."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

import httpx
import pytest
from test_ppe_pipeline import batch, detection, region
from test_processing_worker import FakeStream, _configuration

from smartsite_ai.core.region_configuration_store import RegionConfigurationStore
from smartsite_ai.inference.artifacts import (
    ArtifactChecksumMismatchError,
    ArtifactNotFoundError,
    ArtifactValidationError,
)
from smartsite_ai.inference.loading import (
    load_eye_localization_artifact_spec,
    load_yunet_eye_landmark_extractor,
)
from smartsite_ai.inference.models import (
    DetectionBatch,
    NormalizedBoundingBox,
    NormalizedDetection,
)
from smartsite_ai.inference.ppe_profiles import UNIFIED_PPE_15_PROFILE
from smartsite_ai.inference.yunet_eye_landmarks import (
    MAX_EYE_LANDMARK_OWNERS_PER_FRAME,
    MAX_HEAD_ROI_DIMENSION,
    YunetEyeLandmarkExtractor,
    collect_goggles_owner_boxes,
    collect_valid_person_boxes,
    extract_goggles_eye_landmarks_async,
    extract_goggles_eye_landmarks_safe,
)
from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.ingestion.testing import make_test_frame
from smartsite_ai.integrations.backend_client import BackendClient
from smartsite_ai.integrations.outbox import OutboxDispatcher, SqliteEventOutbox
from smartsite_ai.pipelines._geometry import (
    FaceEyeMouthLandmarks,
    fits_goggles_eye_region,
    fits_goggles_face_landmarks,
    owner_box_key,
)
from smartsite_ai.pipelines.analysis_frame import AnalysisFrame, PreliminaryObjectFrame
from smartsite_ai.pipelines.mf05_mf06 import Mf05Mf06Pipeline
from smartsite_ai.pipelines.ppe import PpePipeline
from smartsite_ai.pipelines.zones import RestrictedZonePipeline
from smartsite_ai.processing_worker import HeadlessCameraProcessingWorker
from smartsite_ai.runtime.analysis_preview import (
    AnalysisPreviewObserver,
    encode_overlay_metadata_v2_preliminary,
    encode_overlay_metadata_v2_tracked,
)
from smartsite_ai.runtime.inference_lane import PriorityDetectorLane
from smartsite_ai.runtime.manifest import bind_manifest, parse_manifest
from smartsite_ai.runtime.preliminary_preview import PreliminaryObjectPreviewWorker
from smartsite_ai.tracking import IoUPersonTracker

SESSION_ID = UUID("00000000-0000-4000-8000-000000000495")
CLASS_ID_BY_NAME = {name: class_id for class_id, name in UNIFIED_PPE_15_PROFILE.class_map}
STAGED_YUNET_PATH = Path(
    "D:/Ky9-FPT/SmartSiteData/models/staged-rd-localization-20261210/face_detection_yunet_2023mar.onnx"
)
STAGED_YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def _det(
    name: str, bounds: tuple[float, float, float, float], conf: float = 0.80
) -> NormalizedDetection:
    x1, y1, x2, y2 = bounds
    return NormalizedDetection(
        class_id=CLASS_ID_BY_NAME[name],
        class_name=name,
        confidence=conf,
        bounding_box={"x1": x1, "y1": y1, "x2": x2, "y2": y2},
    )


def _landmarks_for_full_body(
    *,
    face_box: tuple[float, float, float, float] = (0.43, 0.14, 0.57, 0.28),
    eye_mid: tuple[float, float] = (0.50, 0.19),
    nose: tuple[float, float] = (0.50, 0.22),
    mouth_mid: tuple[float, float] = (0.50, 0.25),
    eye_span: float = 0.06,
    score: float = 0.92,
) -> FaceEyeMouthLandmarks:
    return FaceEyeMouthLandmarks(
        face_box=NormalizedBoundingBox(
            x1=face_box[0], y1=face_box[1], x2=face_box[2], y2=face_box[3]
        ),
        eye_mid=eye_mid,
        nose=nose,
        mouth_mid=mouth_mid,
        eye_span=eye_span,
        score=score,
    )


def _bgr_frame(
    stream_id: str,
    seq: int,
    *,
    width: int,
    height: int,
    camera_external_id: str,
    payload: bytes | None = None,
    captured_at: datetime | None = None,
) -> FrameEnvelope:
    return FrameEnvelope(
        stream_id=stream_id,
        session_id=SESSION_ID,
        camera_external_id=camera_external_id,
        captured_at=captured_at if captured_at is not None else datetime.now(UTC),
        width=width,
        height=height,
        sequence_number=seq,
        payload=payload if payload is not None else bytes(width * height * 3),
    )


def _fake_batch(frame: object, detections: tuple[NormalizedDetection, ...]) -> DetectionBatch:
    return DetectionBatch.from_frame(
        frame,  # type: ignore[arg-type]
        model_artifact_id="nov26-balance-only-12class-20ep",
        model_version="v1",
        model_sha256="b" * 64,
        detections=detections,
    )


# ---------------------------------------------------------------------------
# 1. Pure eye/nose/mouth geometry & input invariant rejections
# ---------------------------------------------------------------------------
def test_face_landmarks_rejects_nan_and_out_of_image_coordinates() -> None:
    box = NormalizedBoundingBox(x1=0.4, y1=0.1, x2=0.6, y2=0.3)
    with pytest.raises(ValueError):
        FaceEyeMouthLandmarks(
            face_box=box,
            eye_mid=(math.nan, 0.15),
            nose=(0.5, 0.2),
            mouth_mid=(0.5, 0.25),
            eye_span=0.05,
            score=0.9,
        )
    with pytest.raises(ValueError):
        FaceEyeMouthLandmarks(
            face_box=box,
            eye_mid=(0.5, 1.05),
            nose=(0.5, 0.2),
            mouth_mid=(0.5, 0.25),
            eye_span=0.05,
            score=0.9,
        )
    with pytest.raises(ValueError):
        FaceEyeMouthLandmarks(
            face_box=box,
            eye_mid=(0.5, 0.15),
            nose=(0.5, 0.2),
            mouth_mid=(0.5, 0.25),
            eye_span=-0.01,
            score=0.9,
        )
    with pytest.raises(ValueError):
        FaceEyeMouthLandmarks(
            face_box=box,
            eye_mid=(0.5, 0.15),
            nose=(0.5, 0.2),
            mouth_mid=(0.5, 0.25),
            eye_span=0.05,
            score=0.0,
        )


def test_landmark_guard_rejects_full_body_mouth_chin_chest_where_b0_passes() -> None:
    person = NormalizedBoundingBox(x1=0.35, y1=0.10, x2=0.65, y2=0.90)
    face = _landmarks_for_full_body(
        face_box=(0.43, 0.12, 0.57, 0.26),
        eye_mid=(0.50, 0.16),
        nose=(0.50, 0.20),
        mouth_mid=(0.50, 0.23),
        eye_span=0.06,
    )
    # Full-body upper_half ends at y=0.50 -> B0 passes mouth, chin, and upper chest!
    mouth_box = NormalizedBoundingBox(x1=0.45, y1=0.22, x2=0.55, y2=0.25)
    chin_box = NormalizedBoundingBox(x1=0.45, y1=0.26, x2=0.55, y2=0.30)
    chest_box = NormalizedBoundingBox(x1=0.44, y1=0.34, x2=0.56, y2=0.40)
    for bad in (mouth_box, chin_box, chest_box):
        assert fits_goggles_eye_region(person, bad) is True
        assert fits_goggles_face_landmarks(face, bad) is False


def test_landmark_guard_accepts_frontal_side_face_and_tight_cropped_eye_tps() -> None:
    # Frontal eye TP
    frontal_face = _landmarks_for_full_body()
    assert fits_goggles_face_landmarks(
        frontal_face, NormalizedBoundingBox(x1=0.45, y1=0.175, x2=0.55, y2=0.205)
    )
    # Side / angled face TP with shifted horizontal eye_mid and narrower eye_span
    side_face = _landmarks_for_full_body(
        face_box=(0.38, 0.15, 0.54, 0.31),
        eye_mid=(0.43, 0.21),
        nose=(0.41, 0.24),
        mouth_mid=(0.43, 0.27),
        eye_span=0.03,
    )
    assert fits_goggles_face_landmarks(
        side_face, NormalizedBoundingBox(x1=0.39, y1=0.19, x2=0.48, y2=0.235)
    )
    # Tight cropped portrait where eyes sit in the lower half of the owner box (B0 alone abstains)
    tight_person = NormalizedBoundingBox(x1=0.25, y1=0.10, x2=0.75, y2=0.70)
    tight_eye = NormalizedBoundingBox(x1=0.42, y1=0.43, x2=0.58, y2=0.49)
    assert fits_goggles_eye_region(tight_person, tight_eye) is False
    tight_face = _landmarks_for_full_body(
        face_box=(0.34, 0.36, 0.66, 0.64),
        eye_mid=(0.50, 0.46),
        nose=(0.50, 0.52),
        mouth_mid=(0.50, 0.58),
        eye_span=0.12,
    )
    assert fits_goggles_face_landmarks(tight_face, tight_eye) is True


# ---------------------------------------------------------------------------
# 2. Symmetric UNKNOWN abstain (no fabricated MISSING) + fallback + non-target invariance
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("det_name", ["Goggles", "NO-Goggles"])
@pytest.mark.parametrize("emit_missing", [False, True])
@pytest.mark.parametrize("bounds", [(0.45, 0.22, 0.55, 0.25), (0.35, 0.075, 0.65, 0.245)])
def test_ppe_pipeline_mouth_goggles_and_no_goggles_abstain_unknown_without_missing_fabrication(
    det_name: str, emit_missing: bool, bounds: tuple[float, float, float, float]
) -> None:
    person_det = detection("Person", (0.35, 0.10, 0.65, 0.90), 0.90)
    # Misplaced on mouth (y=0.22..0.25) -> coarse upper-half passes, YuNet rejects
    mouth_det = _det(det_name, bounds, conf=0.82)
    # Valid gloves / vest / hardhat / mask alongside to verify zero side effects
    hardhat_det = _det("Hardhat", (0.42, 0.10, 0.58, 0.17), conf=0.90)
    vest_det = _det("Safety Vest", (0.38, 0.35, 0.62, 0.65), conf=0.90)
    gloves_det = _det("Gloves", (0.37, 0.55, 0.44, 0.65), conf=0.85)
    mask_det = _det("Mask", (0.44, 0.21, 0.56, 0.26), conf=0.85)

    tracked = IoUPersonTracker().update(
        batch(person_det, mouth_det, hardhat_det, vest_det, gloves_det, mask_det)
    )
    pipeline = PpePipeline.for_supplemental_profile(
        "nov26-12", emit_negatives=True, allow_mask=True
    )
    # Force emit_missing=True branch to confirm UNKNOWN abstention never turns into MISSING
    pipeline_eval = PpePipeline(
        class_names_by_item=pipeline._class_to_observation_map_for_test()
        if hasattr(pipeline, "_class_to_observation_map_for_test")
        else {
            "HARD_HAT": ("hardhat",),
            "SAFETY_VEST": ("safety vest",),
            "GLOVES": ("gloves",),
            "GOGGLES": ("goggles",),
            "MASK": ("mask",),
        },
        missing_class_names_by_item={
            "HARD_HAT": ("no-hardhat",),
            "SAFETY_VEST": ("no-safety vest",),
            "GLOVES": ("no-gloves",),
            "GOGGLES": ("no-goggles",),
            "MASK": ("no-mask",),
        },
        emit_missing=emit_missing,
        allow_mask=True,
    )
    landmarks = {
        owner_box_key(person_det.bounding_box): _landmarks_for_full_body(
            face_box=(0.43, 0.12, 0.57, 0.26),
            eye_mid=(0.50, 0.16),
            nose=(0.50, 0.20),
            mouth_mid=(0.50, 0.23),
            eye_span=0.06,
        )
    }

    obs_with_yunet = pipeline_eval.process(tracked, region(), face_landmarks_by_owner=landmarks)
    items_with = {o.ppe_item: o.status for o in obs_with_yunet}
    assert "GOGGLES" not in items_with
    assert items_with["HARD_HAT"] == "PRESENT"
    assert items_with["SAFETY_VEST"] == "PRESENT"
    assert items_with["GLOVES"] == "PRESENT"
    assert items_with["MASK"] == "PRESENT"

    # When landmarks absent (no face / fallback), coarse guard restores previous behavior
    obs_fallback = pipeline_eval.process(tracked, region(), face_landmarks_by_owner={})
    items_fb = {o.ppe_item: o.status for o in obs_fallback}
    expected_status = "PRESENT" if det_name == "Goggles" else "MISSING"
    assert items_fb["GOGGLES"] == expected_status
    for k in ("HARD_HAT", "SAFETY_VEST", "GLOVES", "MASK"):
        assert items_with[k] == items_fb[k]


@pytest.mark.parametrize("bounds", [(0.45, 0.22, 0.55, 0.25), (0.35, 0.075, 0.65, 0.245)])
def test_preview_and_event_parity_detached_preserved_and_no_low_conf_owner_leak(
    bounds: tuple[float, float, float, float],
) -> None:
    # Person A (0.85, confirmed, inside cfg triangle bottom_center=(0.50,0.90)) has mouth goggles
    # Person B (0.30, below 0.6 min conf junk) sits apart; detached_gog sits outside both
    p_good = _det("Person", (0.35, 0.10, 0.65, 0.90), conf=0.85)
    p_junk = _det("Person", (0.70, 0.10, 0.95, 0.90), conf=0.30)
    mouth_gog = _det("Goggles", bounds, conf=0.78)
    valid_eye_no_gog = _det("NO-Goggles", (0.45, 0.15, 0.55, 0.175), conf=0.74)
    detached_gog = _det("Goggles", (0.05, 0.70, 0.12, 0.74), conf=0.66)

    cfg = _configuration()
    region_id = cfg.regions[0].region_id
    frame = make_test_frame(
        "yunet-preview-parity", 5, camera_external_id=cfg.camera_external_id, session_id=SESSION_ID
    )
    det_batch = _fake_batch(frame, (p_good, p_junk, mouth_gog, valid_eye_no_gog, detached_gog))

    owners = collect_goggles_owner_boxes(
        det_batch, person_min_confidence=0.6, person_nms_iou_threshold=0.5
    )
    assert owners == (p_good.bounding_box,)

    landmarks = {
        owner_box_key(p_good.bounding_box): _landmarks_for_full_body(
            face_box=(0.43, 0.12, 0.57, 0.26),
            eye_mid=(0.50, 0.16),
            nose=(0.50, 0.20),
            mouth_mid=(0.50, 0.23),
            eye_span=0.06,
        )
    }

    tracker = IoUPersonTracker(new_track_confidence=0.6, new_track_confirmation_frames=1)
    mf = Mf05Mf06Pipeline(
        tracker=tracker,
        ppe=PpePipeline.for_supplemental_profile("nov26-12", emit_negatives=True, allow_mask=True),
        zones=RestrictedZonePipeline(),
        ppe_region_id=region_id,
        schema_version="1.1.0",
    )
    obs = mf.observe_frame(
        det_batch,
        region_configuration=cfg,
        event_id="evt-5",
        face_landmarks_by_owner=landmarks,
    )
    # Valid eye NO-Goggles wins cleanly without being poisoned by the rejected mouth Goggles box
    assert [
        (o.ppe_item, o.status)
        for o in obs.observations
        if getattr(o, "ppe_item", None) == "GOGGLES"
    ] == [("GOGGLES", "MISSING")]

    # Isolated mouth_gog without competing eye box abstains to UNKNOWN in event,
    # drops mouth_gog in both previews, and preserves detached_gog.
    frame_next = make_test_frame(
        "yunet-preview-parity", 6, camera_external_id=cfg.camera_external_id, session_id=SESSION_ID
    )
    mouth_only_batch = _fake_batch(frame_next, (p_good, p_junk, mouth_gog, detached_gog))
    obs_mouth_only = mf.observe_frame(
        mouth_only_batch,
        region_configuration=cfg,
        event_id="evt-6",
        face_landmarks_by_owner=landmarks,
    )
    assert not any(getattr(o, "ppe_item", None) == "GOGGLES" for o in obs_mouth_only.observations)
    af = AnalysisFrame(
        frame=frame_next,
        observation=obs_mouth_only,
        configuration=cfg,
        ppe_region_id=region_id,
        confirmed_ppe_items=frozenset(),
        raw_detections=mouth_only_batch,
        enforce_ppe_spatial_guards=True,
        person_min_confidence=0.6,
        face_landmarks_by_owner=tuple(landmarks.items()),
    )
    payload_tracked = encode_overlay_metadata_v2_tracked(af)
    kept_names_and_confs = [
        (d["className"], round(float(d["confidence"]), 2))
        for d in payload_tracked["modelObjects"]["detections"]
        if d["className"] in ("Goggles", "NO-Goggles")
    ]
    assert kept_names_and_confs == [("Goggles", 0.66)]

    pf = PreliminaryObjectFrame(
        frame=frame_next,
        configuration=cfg,
        ppe_region_id=region_id,
        raw_detections=mouth_only_batch,
        person_min_confidence=0.6,
        person_nms_iou_threshold=0.5,
        enforce_ppe_spatial_guards=True,
        face_landmarks_by_owner=tuple(landmarks.items()),
    )
    payload_prelim = encode_overlay_metadata_v2_preliminary(pf)
    kept_prelim = [
        (d["className"], round(float(d["confidence"]), 2))
        for d in payload_prelim["modelObjects"]["detections"]
        if d["className"] in ("Goggles", "NO-Goggles")
    ]
    assert kept_prelim == [("Goggles", 0.66)]


# ---------------------------------------------------------------------------
# 3. Adapter lock concurrency, idempotent close, caps, budget, NaN & ambiguity
# ---------------------------------------------------------------------------
class _InstrumentedFakeYuNet:
    """Tracks mutable input size + enforces strict single-thread mutual exclusion."""

    def __init__(self, row_fn=None) -> None:
        self._lock = threading.Lock()
        self.input_size: tuple[int, int] = (0, 0)
        self.observed_sizes: list[tuple[int, int]] = []
        self._row_fn = row_fn

    def setInputSize(self, size: tuple[int, int]) -> None:
        if not self._lock.acquire(blocking=False):
            raise AssertionError("Concurrent unsynchronized setInputSize call!")
        try:
            self.input_size = (int(size[0]), int(size[1]))
            self.observed_sizes.append(self.input_size)
        finally:
            self._lock.release()

    def detect(self, image: object) -> tuple[int, list[list[float]]]:
        if not self._lock.acquire(blocking=False):
            raise AssertionError("Concurrent unsynchronized detect call!")
        try:
            w, h = self.input_size
            assert w <= MAX_HEAD_ROI_DIMENSION and h <= MAX_HEAD_ROI_DIMENSION
            time.sleep(0.002)
            if self._row_fn is not None:
                return 1, self._row_fn(w, h)
            # Single clean face centered in ROI
            row = [
                0.25 * w,
                0.20 * h,
                0.50 * w,
                0.60 * h,
                0.40 * w,
                0.40 * h,
                0.60 * w,
                0.40 * h,
                0.50 * w,
                0.52 * h,
                0.42 * w,
                0.64 * h,
                0.58 * w,
                0.64 * h,
                0.91,
            ]
            return 1, [row]
        finally:
            self._lock.release()


def test_yunet_extractor_lock_concurrency_idempotent_close_and_head_roi_320(
    tmp_path: Path,
) -> None:
    model_file = tmp_path / "face_detection_yunet_2023mar.onnx"
    model_file.write_bytes(b"fake-onnx-model")
    fake_det = _InstrumentedFakeYuNet()
    extractor = YunetEyeLandmarkExtractor(
        model_file,
        detector_factory=lambda *_: fake_det,
        max_frame_cpu_budget_ms=500.0,
    )

    frame_hd = _bgr_frame(
        "yunet-concurrent",
        1,
        width=1920,
        height=1080,
        camera_external_id="CAM-1",
    )
    owner = NormalizedBoundingBox(x1=0.20, y1=0.10, x2=0.60, y2=0.90)

    def _call(_: int) -> bool:
        res = extractor.extract_eye_landmarks(frame_hd, (owner,))
        return owner_box_key(owner) in res

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_call, range(24)))

    # Concurrent calls either return exact valid landmark or empty after close; zero race errors!
    assert all(results)
    assert fake_det.observed_sizes
    assert all(w <= 320 and h <= 320 for w, h in fake_det.observed_sizes)

    # Idempotent close + post-close safe empty dict
    extractor.close()
    extractor.close()
    assert extractor.extract_eye_landmarks(frame_hd, (owner,)) == {}


def test_yunet_extractor_enforces_owner_cap_budget_no_spam_and_rejects_nan_or_ambiguous(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    model_file = tmp_path / "yunet.onnx"
    model_file.write_bytes(b"onnx")

    # Case A: Owner cap 8 + throttled warning (no per-frame spam!)
    caplog.set_level(logging.WARNING)
    fake_a = _InstrumentedFakeYuNet()
    ext_a = YunetEyeLandmarkExtractor(
        model_file,
        detector_factory=lambda *_: fake_a,
        max_owners_per_frame=8,
        max_frame_cpu_budget_ms=500.0,
    )
    frame = _bgr_frame("cap", 1, width=640, height=480, camera_external_id="C")
    twelve_owners = tuple(
        NormalizedBoundingBox(
            x1=round(0.01 + i * 0.075, 4),
            y1=0.10,
            x2=round(0.07 + i * 0.075, 4),
            y2=0.90,
        )
        for i in range(12)
    )
    for _ in range(3):
        out = ext_a.extract_eye_landmarks(frame, twelve_owners)
        assert len(out) <= MAX_EYE_LANDMARK_OWNERS_PER_FRAME
    assert ext_a.owner_cap_truncated_calls == 3
    cap_warnings = [r for r in caplog.records if "owner_cap_truncated" in r.message]
    assert len(cap_warnings) == 1
    ext_a.close()

    # Case B: Measured CPU budget stops mid-frame cleanly without spamming
    ticks = iter([0.0, 0.005, 0.030, 0.035, 0.040, 0.045, 0.050])  # hits 25ms after 1st ROI!
    fake_b = _InstrumentedFakeYuNet()
    ext_b = YunetEyeLandmarkExtractor(
        model_file,
        detector_factory=lambda *_: fake_b,
        max_frame_cpu_budget_ms=20.0,
        monotonic_clock=lambda: next(ticks, 1.0),
    )
    res_b = ext_b.extract_eye_landmarks(frame, twelve_owners[:4])
    assert len(res_b) == 1
    assert ext_b.budget_exhausted_calls == 1
    assert ext_b.last_degraded_reason == "cpu_budget_exhausted"
    ext_b.close()

    # Case C: NaN / out-of-image landmark rejection
    fake_nan = _InstrumentedFakeYuNet(
        row_fn=lambda w, h: [
            [
                0.2 * w,
                0.2 * h,
                0.5 * w,
                0.5 * h,
                math.nan,
                0.3 * h,
                0.6 * w,
                0.3 * h,
                0.5 * w,
                0.4 * h,
                0.4 * w,
                0.5 * h,
                0.6 * w,
                0.5 * h,
                0.9,
            ]
        ]
    )
    ext_nan = YunetEyeLandmarkExtractor(model_file, detector_factory=lambda *_: fake_nan)
    assert ext_nan.extract_eye_landmarks(frame, twelve_owners[:1]) == {}
    assert ext_nan.invalid_landmark_rejections == 1
    ext_nan.close()

    # Case D: Ambiguous 2 faces inside same owner box -> abstained cleanly (not picked blindly)
    fake_two = _InstrumentedFakeYuNet(
        row_fn=lambda w, h: [
            [
                0.1 * w,
                0.1 * h,
                0.3 * w,
                0.4 * h,
                0.2 * w,
                0.2 * h,
                0.3 * w,
                0.2 * h,
                0.25 * w,
                0.3 * h,
                0.2 * w,
                0.4 * h,
                0.3 * w,
                0.4 * h,
                0.95,
            ],
            [
                0.5 * w,
                0.1 * h,
                0.3 * w,
                0.4 * h,
                0.6 * w,
                0.2 * h,
                0.7 * w,
                0.2 * h,
                0.65 * w,
                0.3 * h,
                0.6 * w,
                0.4 * h,
                0.7 * w,
                0.4 * h,
                0.90,
            ],
        ]
    )
    ext_ambig = YunetEyeLandmarkExtractor(model_file, detector_factory=lambda *_: fake_two)
    assert ext_ambig.extract_eye_landmarks(frame, twelve_owners[:1]) == {}
    assert ext_ambig.ambiguous_face_abstains == 1
    ext_ambig.close()


def test_yunet_extractor_reports_non_preemptive_single_owner_budget_overrun_honestly(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    model_file = tmp_path / "yunet.onnx"
    model_file.write_bytes(b"onnx")
    caplog.set_level(logging.WARNING)
    # Two frames, 1 owner each: pre-call check (0.001 < 0.020) passes, post-detect elapsed is 45ms.
    ticks = iter([0.0, 0.001, 0.045, 1.0, 1.001, 1.045])
    fake = _InstrumentedFakeYuNet()
    ext = YunetEyeLandmarkExtractor(
        model_file,
        detector_factory=lambda *_: fake,
        max_frame_cpu_budget_ms=20.0,
        monotonic_clock=lambda: next(ticks, 2.0),
    )
    frame = _bgr_frame("overrun", 1, width=640, height=480, camera_external_id="C")
    owner = NormalizedBoundingBox(x1=0.20, y1=0.10, x2=0.60, y2=0.90)
    try:
        res1 = ext.extract_eye_landmarks(frame, (owner,))
        assert owner_box_key(owner) in res1
        assert ext.budget_exhausted_calls == 0
        assert ext.budget_overrun_calls == 1
        assert ext.degraded_calls == 1
        assert ext.last_degraded_reason == "cpu_budget_overrun"
        assert ext.last_frame_elapsed_ms == pytest.approx(45.0)
        assert ext.max_frame_elapsed_ms == pytest.approx(45.0)

        res2 = ext.extract_eye_landmarks(frame, (owner,))
        assert owner_box_key(owner) in res2
        assert ext.budget_overrun_calls == 2
        assert ext.degraded_calls == 2
        overrun_warnings = [r for r in caplog.records if "cpu_budget_overrun" in r.message]
        assert len(overrun_warnings) == 1
    finally:
        ext.close()


def test_yunet_extractor_splits_lock_wait_and_compute_latency_honestly(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    model_file = tmp_path / "yunet.onnx"
    model_file.write_bytes(b"onnx")
    caplog.set_level(logging.WARNING)
    # Scenario A: 15ms lock wait + 10ms compute = 25ms total (>20ms budget)
    # Scenario B: 22ms lock wait alone exhausts 20ms budget -> 0 ROIs evaluated
    ticks = iter([0.0, 0.015, 0.025, 1.0, 1.022, 1.022])
    fake = _InstrumentedFakeYuNet()
    ext = YunetEyeLandmarkExtractor(
        model_file,
        detector_factory=lambda *_: fake,
        max_frame_cpu_budget_ms=20.0,
        monotonic_clock=lambda: next(ticks, 2.0),
    )
    frame = _bgr_frame("split-timing", 1, width=640, height=480, camera_external_id="C")
    owner = NormalizedBoundingBox(x1=0.20, y1=0.10, x2=0.60, y2=0.90)
    try:
        res_a = ext.extract_eye_landmarks(frame, (owner,))
        assert owner_box_key(owner) in res_a
        assert ext.rois_evaluated == 1
        assert ext.budget_exhausted_calls == 0
        assert ext.budget_overrun_calls == 1
        assert ext.last_lock_wait_ms == pytest.approx(15.0)
        assert ext.last_compute_elapsed_ms == pytest.approx(10.0)
        assert ext.last_frame_elapsed_ms == pytest.approx(25.0)
        assert any(
            "cpu_budget_overrun" in r.message
            and "wait=15.0ms" in r.message
            and "compute=10.0ms" in r.message
            for r in caplog.records
        )

        res_b = ext.extract_eye_landmarks(frame, (owner,))
        assert res_b == {}
        assert ext.rois_evaluated == 1
        assert ext.budget_exhausted_calls == 1
        assert ext.budget_overrun_calls == 2
        assert ext.last_lock_wait_ms == pytest.approx(22.0)
        assert ext.last_compute_elapsed_ms == pytest.approx(0.0)
        assert ext.max_lock_wait_ms == pytest.approx(22.0)
        assert ext.max_compute_elapsed_ms == pytest.approx(10.0)
        assert ext.max_frame_elapsed_ms == pytest.approx(25.0)
    finally:
        ext.close()


def test_async_offload_does_not_block_event_loop_and_drains_on_cancellation() -> None:
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    class _BlockingExtractor:
        def extract_eye_landmarks(self, frm: object, owners: object) -> dict:
            started.set()
            release.wait(timeout=5.0)
            finished.set()
            return {}

        def close(self) -> None:
            pass

    async def _run() -> None:
        frame = make_test_frame(
            "async-shield", 1, camera_external_id="CAM-1", session_id=SESSION_ID
        )
        person = _det("Person", (0.25, 0.10, 0.65, 0.90), conf=0.90)
        gog = _det("Goggles", (0.40, 0.15, 0.50, 0.18), conf=0.80)
        det_batch = _fake_batch(frame, (person, gog))

        task = asyncio.create_task(
            extract_goggles_eye_landmarks_async(_BlockingExtractor(), frame, det_batch)
        )
        await asyncio.to_thread(started.wait, 2.0)

        # Sibling coroutine makes immediate progress while thread extractor blocks
        sibling_ticks = 0
        for _ in range(5):
            await asyncio.sleep(0)
            sibling_ticks += 1
        assert sibling_ticks == 5
        assert not task.done()

        # First & repeated cancellations must shield and wait until worker thread finishes
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        assert not finished.is_set()
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()

        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert finished.is_set()

    asyncio.run(_run())


def test_ambiguity_considers_non_goggles_and_beyond_cap_same_frame_persons(tmp_path: Path) -> None:
    model_file = tmp_path / "yunet.onnx"
    model_file.write_bytes(b"onnx")
    fake = _InstrumentedFakeYuNet()
    ext = YunetEyeLandmarkExtractor(
        model_file, detector_factory=lambda *_: fake, max_frame_cpu_budget_ms=500.0
    )
    frame = _bgr_frame("ambig-all", 1, width=640, height=480, camera_external_id="C")
    try:
        # Case 1: Person A has Goggles; overlapping Person B has NO Goggles.
        # Centered ROI face center sits inside A intersect B -> must abstain via all_person_boxes.
        person_a = _det("Person", (0.20, 0.10, 0.55, 0.90), conf=0.90)
        person_b_no_goggles = _det("Person", (0.30, 0.10, 0.75, 0.90), conf=0.88)
        gog_a = _det("Goggles", (0.24, 0.18, 0.34, 0.22), conf=0.85)
        batch_non_gog = _fake_batch(frame, (person_a, person_b_no_goggles, gog_a))

        res_single = ext.extract_eye_landmarks(frame, (person_a.bounding_box,))
        assert owner_box_key(person_a.bounding_box) in res_single

        res_with_neighbor = extract_goggles_eye_landmarks_safe(
            ext, frame, batch_non_gog, person_min_confidence=0.6
        )
        assert res_with_neighbor == {}
        assert ext.ambiguous_face_abstains == 1

        # Case 2: 9th owner truncated past 8-owner inference cap still blocks overlapping owner #1
        owners = [
            NormalizedBoundingBox(
                x1=round(0.02 + i * 0.11, 4),
                y1=0.10,
                x2=round(0.09 + i * 0.11, 4),
                y2=0.90,
            )
            for i in range(8)
        ]
        ninth_overlapping_owner0 = NormalizedBoundingBox(x1=0.01, y1=0.10, x2=0.11, y2=0.90)
        res_capped = ext.extract_eye_landmarks(frame, (*owners, ninth_overlapping_owner0))
        assert ext.owner_cap_truncated_calls == 1
        assert ext.rois_evaluated <= 9 + 1  # only 1 ROI earlier + <=8 ROIs now
        assert owner_box_key(owners[0]) not in res_capped
        assert ext.ambiguous_face_abstains >= 2
    finally:
        ext.close()


def test_confirmed_low_conf_track_runs_yunet_without_enabling_junk_new_tracks(
    tmp_path: Path,
) -> None:
    onnx = tmp_path / "yunet.onnx"
    onnx.write_bytes(b"onnx")

    def _upper_face_row(w: int, h: int) -> list[list[float]]:
        # Inside owner head ROI (~y=0.02..0.58), place eye_mid ~0.16, nose ~0.20, mouth_mid ~0.24
        return [
            [
                0.35 * w,
                0.15 * h,
                0.30 * w,
                0.28 * h,
                0.45 * w,
                0.22 * h,
                0.55 * w,
                0.22 * h,
                0.50 * w,
                0.30 * h,
                0.45 * w,
                0.38 * h,
                0.55 * w,
                0.38 * h,
                0.94,
            ]
        ]

    seen_owner_calls: list[int] = []
    inner_fake = _InstrumentedFakeYuNet(row_fn=_upper_face_row)
    ext = YunetEyeLandmarkExtractor(
        onnx,
        detector_factory=lambda *_: inner_fake,
        max_frame_cpu_budget_ms=500.0,
    )
    orig_extract = ext.extract_eye_landmarks

    def _spied_extract(frm: FrameEnvelope, owners: object, **kwargs: object) -> object:
        seen_owner_calls.append(len(list(owners)))
        return orig_extract(frm, owners, **kwargs)

    ext.extract_eye_landmarks = _spied_extract  # type: ignore[method-assign]

    async def _run() -> None:
        cfg = _configuration()
        region_id = cfg.regions[0].region_id
        t0 = datetime.now(UTC)
        frame1 = _bgr_frame(
            "conf-track",
            1,
            width=640,
            height=480,
            camera_external_id=cfg.camera_external_id,
            captured_at=t0,
        )
        frame2 = _bgr_frame(
            "conf-track",
            2,
            width=640,
            height=480,
            camera_external_id=cfg.camera_external_id,
            captured_at=t0 + timedelta(seconds=1),
        )
        p_f1 = _det("Person", (0.35, 0.10, 0.65, 0.90), conf=0.85)
        p_f2_confirmed_dip = _det("Person", (0.35, 0.10, 0.65, 0.90), conf=0.45)
        mouth_gog_f2 = _det("Goggles", (0.45, 0.22, 0.55, 0.25), conf=0.82)
        p_f2_junk_new = _det("Person", (0.04, 0.10, 0.22, 0.85), conf=0.30)
        junk_person_gog = _det("Goggles", (0.09, 0.16, 0.17, 0.20), conf=0.79)

        # Verify junk low-conf detection does not leak without a matching confirmed track
        batch2_check = _fake_batch(
            frame2, (p_f2_confirmed_dip, mouth_gog_f2, p_f2_junk_new, junk_person_gog)
        )
        assert collect_valid_person_boxes(
            batch2_check,
            person_min_confidence=0.6,
            confirmed_track_boxes=(p_f1.bounding_box,),
        ) == (p_f2_confirmed_dip.bounding_box,)

        class _SeqDetector:
            def __init__(self) -> None:
                self._n = 0

            async def detect(self, frm: object) -> DetectionBatch:
                self._n += 1
                if self._n == 1:
                    return _fake_batch(frm, (p_f1,))
                return _fake_batch(
                    frm, (p_f2_confirmed_dip, mouth_gog_f2, p_f2_junk_new, junk_person_gog)
                )

        store = RegionConfigurationStore()
        await store.apply(cfg)
        outbox = SqliteEventOutbox((tmp_path / "confirmed-dip.sqlite").resolve())
        captured_frames: list[AnalysisFrame] = []
        async with BackendClient(
            "http://backend:3000",
            "token",
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"accepted": True})),
        ) as client:
            worker = HeadlessCameraProcessingWorker(
                stream=FakeStream([frame1, frame2]),  # type: ignore[arg-type]
                detector=_SeqDetector(),
                pipeline=Mf05Mf06Pipeline(
                    tracker=IoUPersonTracker(
                        new_track_confidence=0.6, new_track_confirmation_frames=1
                    ),
                    ppe=PpePipeline.for_supplemental_profile("nov26-12", emit_negatives=True),
                    zones=RestrictedZonePipeline(),
                    ppe_region_id=region_id,
                    schema_version="1.1.0",
                ),
                ppe_region_id=region_id,
                configurations=store,
                outbox=outbox,
                dispatcher=OutboxDispatcher(outbox, client),
                delivery_interval_seconds=0.05,
                analysis_observer=captured_frames.append,
                experimental_object_preview=True,
                eye_landmark_extractor=ext,
            )
            await worker.run()

        # YuNet ran ONLY on frame 2 for the 1 confirmed-track dip, NOT the junk 0.30 detection
        assert seen_owner_calls == [1]
        assert len(captured_frames) == 2
        af2 = captured_frames[1]
        assert len(af2.face_landmarks_by_owner) == 1
        assert af2.observation is not None
        # Mouth goggles on confirmed low-conf track abstained to UNKNOWN (not PRESENT or MISSING)
        assert not any(
            getattr(o, "ppe_item", None) == "GOGGLES" for o in af2.observation.observations
        )
        # Tracked preview drops mouth_gog_f2 while preserving detached junk_person_gog
        payload = encode_overlay_metadata_v2_tracked(af2)
        goggles_confs = [
            round(float(d["confidence"]), 2)
            for d in payload["modelObjects"]["detections"]
            if d["className"] in ("Goggles", "NO-Goggles")
        ]
        assert goggles_confs == [0.79]

    try:
        asyncio.run(_run())
    finally:
        ext.close()


# ---------------------------------------------------------------------------
# 4. Strict artifact loader, license/dataset provenance separation, manifest default None
# ---------------------------------------------------------------------------
def test_eye_localization_spec_loader_and_manifest_opt_in(tmp_path: Path) -> None:
    onnx = tmp_path / "face_detection_yunet_2023mar.onnx"
    onnx.write_bytes(b"yunet-weights-bytes")
    digest = hashlib.sha256(onnx.read_bytes()).hexdigest()

    spec_path = tmp_path / "eye_localization.json"
    base_doc = {
        "artifactId": "yunet-eye-localization-mit",
        "version": "2023mar",
        "modelFamily": "yunet",
        "artifactPath": str(onnx),
        "sha256": digest,
        "sourceUrl": "https://github.com/opencv/opencv_zoo",
        "license": "MIT",
        "datasetProvenance": (
            "WIDER FACE training corpus (weights MIT; dataset academic provenance)"
        ),
        "device": "cpu",
        "scoreThreshold": 0.5,
        "nmsThreshold": 0.3,
        "maxRoiDimension": 320,
        "maxOwnersPerFrame": 8,
        "maxFrameCpuBudgetMs": 25.0,
    }
    spec_path.write_text(json.dumps(base_doc), encoding="utf-8")

    spec = load_eye_localization_artifact_spec(spec_path)
    assert spec.model_family == "yunet"
    assert spec.license == "MIT"
    assert spec.max_roi_dimension == 320
    assert spec.max_owners_per_frame == 8

    extractor, loaded_spec = load_yunet_eye_landmark_extractor(
        spec_path, detector_factory=lambda *_: _InstrumentedFakeYuNet()
    )
    assert loaded_spec == spec
    extractor.close()

    # Reject non-MIT, missing dataset provenance, ROI > 320, wrong sha256
    for field, bad_val, err_cls in (
        ("license", "Apache-2.0", ArtifactValidationError),
        ("datasetProvenance", "", ArtifactValidationError),
        ("maxRoiDimension", 512, ArtifactValidationError),
        ("maxOwnersPerFrame", 12, ArtifactValidationError),
        ("device", "cuda:0", ArtifactValidationError),
        ("sha256", "0" * 64, ArtifactChecksumMismatchError),
    ):
        bad_doc = {**base_doc, field: bad_val}
        spec_path.write_text(json.dumps(bad_doc), encoding="utf-8")
        with pytest.raises(err_cls):
            load_yunet_eye_landmark_extractor(
                spec_path, detector_factory=lambda *_: _InstrumentedFakeYuNet()
            )

    missing_onnx = tmp_path / "missing.onnx"
    spec_path.write_text(
        json.dumps({**base_doc, "artifactPath": str(missing_onnx)}), encoding="utf-8"
    )
    with pytest.raises(ArtifactNotFoundError):
        load_yunet_eye_landmark_extractor(
            spec_path, detector_factory=lambda *_: _InstrumentedFakeYuNet()
        )

    # Default manifest preserves opt-in None
    minimal_manifest = parse_manifest(
        {
            "schemaVersion": "1",
            "modelSpec": str(spec_path),
            "cameras": [
                {
                    "streamId": "cam-1",
                    "cameraId": "22222222-2222-4222-8222-222222222222",
                    "cameraExternalId": "CAM-1",
                    "ppeRegionId": "11111111-1111-4111-8111-111111111111",
                    "source": {"kind": "env", "name": "SMARTSITE_AI_CAM_SOURCE"},
                    "outbox": str(tmp_path / "outbox.sqlite"),
                }
            ],
        }
    )
    assert minimal_manifest.eye_localization_model_spec is None

    # Optional field binds strictly when supplied
    manifest_with_opt_in = parse_manifest(
        {
            "schemaVersion": "1",
            "modelSpec": str(spec_path),
            "eyeLocalizationModelSpec": str(spec_path),
            "cameras": [
                {
                    "streamId": "cam-1",
                    "cameraId": "22222222-2222-4222-8222-222222222222",
                    "cameraExternalId": "CAM-1",
                    "ppeRegionId": "11111111-1111-4111-8111-111111111111",
                    "source": {"kind": "env", "name": "SMARTSITE_AI_CAM_SOURCE"},
                    "outbox": str(tmp_path / "outbox.sqlite"),
                }
            ],
        }
    )
    assert manifest_with_opt_in.eye_localization_model_spec == str(spec_path)
    bound = bind_manifest(
        manifest_with_opt_in, {"SMARTSITE_AI_CAM_SOURCE": "rtsp://camera.invalid/stream"}
    )
    assert bound.eye_localization_model_spec == spec_path


# ---------------------------------------------------------------------------
# 5. Worker integration: no cross-frame reuse & graceful fallback on error
# ---------------------------------------------------------------------------
def test_processing_worker_runs_extractor_per_frame_and_survives_exception(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        cfg = _configuration()
        region_id = cfg.regions[0].region_id
        frame = make_test_frame(
            "worker-yunet", 1, camera_external_id=cfg.camera_external_id, session_id=SESSION_ID
        )
        person = _det("Person", (0.35, 0.10, 0.65, 0.90), conf=0.85)
        mouth_gog = _det("Goggles", (0.45, 0.22, 0.55, 0.25), conf=0.80)

        class _StaticDetector:
            async def detect(self, frm: object) -> DetectionBatch:
                return _fake_batch(frm, (person, mouth_gog))

        class _ExplodingExtractor:
            def __init__(self) -> None:
                self.calls = 0

            def extract_eye_landmarks(self, frm: object, owners: object) -> dict:
                self.calls += 1
                raise RuntimeError("boom")

            def close(self) -> None:
                pass

        store = RegionConfigurationStore()
        await store.apply(cfg)
        outbox = SqliteEventOutbox((tmp_path / "worker.sqlite").resolve())
        captured_frames: list[AnalysisFrame] = []
        extractor = _ExplodingExtractor()
        async with BackendClient(
            "http://backend:3000",
            "token",
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"accepted": True})),
        ) as client:
            worker = HeadlessCameraProcessingWorker(
                stream=FakeStream([frame]),  # type: ignore[arg-type]
                detector=_StaticDetector(),
                pipeline=Mf05Mf06Pipeline(
                    tracker=IoUPersonTracker(new_track_confidence=0.6),
                    ppe=PpePipeline.for_supplemental_profile("nov26-12", emit_negatives=True),
                    zones=RestrictedZonePipeline(),
                    ppe_region_id=region_id,
                    schema_version="1.1.0",
                ),
                ppe_region_id=region_id,
                configurations=store,
                outbox=outbox,
                dispatcher=OutboxDispatcher(outbox, client),
                delivery_interval_seconds=0.05,
                analysis_observer=captured_frames.append,
                experimental_object_preview=True,
                eye_landmark_extractor=extractor,
            )
            await worker.run()
        assert extractor.calls == 1
        assert len(captured_frames) == 1
        # Fallback to PR #167 coarse guard keeps preview working instead of crashing
        assert captured_frames[0].face_landmarks_by_owner == ()

    asyncio.run(_run())


def test_preliminary_worker_skips_extractor_when_only_low_conf_person_owns_goggles() -> None:
    async def _run() -> None:
        cfg = _configuration()
        region_id = cfg.regions[0].region_id
        now = datetime.now(UTC)
        frame = make_test_frame(
            "prelim-yunet",
            1,
            camera_external_id=cfg.camera_external_id,
            session_id=SESSION_ID,
            captured_at=now,
        )
        low_person = _det("Person", (0.35, 0.10, 0.65, 0.90), conf=0.35)
        gog = _det("Goggles", (0.45, 0.15, 0.55, 0.18), conf=0.80)

        class _StaticDetector:
            async def detect(self, frm: object) -> DetectionBatch:
                return _fake_batch(frm, (low_person, gog))

        class _SpyExtractor:
            def __init__(self) -> None:
                self.calls = 0

            def extract_eye_landmarks(self, frm: object, owners: object) -> dict:
                self.calls += 1
                return {}

            def close(self) -> None:
                pass

        async def always_current(_item: object) -> bool:
            return True

        async def get_cfg(_ext: str) -> object:
            return cfg

        analysis = AnalysisPreviewObserver(
            cfg.camera_external_id, current=always_current, clock=lambda: now
        )
        spy = _SpyExtractor()
        worker = PreliminaryObjectPreviewWorker(
            camera_external_id=cfg.camera_external_id,
            ppe_region_id=region_id,
            lane=PriorityDetectorLane(_StaticDetector()),
            analysis=analysis,
            configuration_provider=get_cfg,
            owns_frame=lambda _frm: True,
            person_min_confidence=0.6,
            clock=lambda: now,
            eye_landmark_extractor=spy,
        )
        await analysis.start()
        await worker.start()
        try:
            worker.offer(frame)
            deadline = asyncio.get_running_loop().time() + 2.0
            while worker.completed_previews < 1:
                assert asyncio.get_running_loop().time() < deadline
                await asyncio.sleep(0.01)
            assert spy.calls == 0
            latest = await analysis.latest_preliminary_metadata_v2(
                expected_session_id=str(SESSION_ID), after_sequence=-1, max_sequence=10
            )
            assert latest is not None
            assert len(latest["modelObjects"]["detections"]) == 1
        finally:
            await worker.stop()
            await worker.wait_for_release()
            await analysis.stop()
            await analysis.wait_for_release()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 6. Deterministic cv2+numpy ROI resize test & explicitly opt-in real_model validation
# ---------------------------------------------------------------------------
def test_yunet_extractor_resizes_bgr_roi_with_cv2_and_numpy_under_injected_detector(
    tmp_path: Path,
) -> None:
    pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    model_file = tmp_path / "synthetic_yunet.onnx"
    model_file.write_bytes(b"synthetic-onnx-bytes")

    captured_arrays: list[tuple[tuple[int, ...], str]] = []

    class _ArrayCapturingFakeYuNet(_InstrumentedFakeYuNet):
        def detect(self, image: object) -> tuple[int, list[list[float]]]:
            assert isinstance(image, np.ndarray)
            captured_arrays.append((tuple(int(dim) for dim in image.shape), str(image.dtype)))
            count, rows = super().detect(image)
            # The rightmost landmark is higher in the source image.
            rows[0][7] = 0.30 * self.input_size[1]
            return count, rows

    fake_det = _ArrayCapturingFakeYuNet()
    extractor = YunetEyeLandmarkExtractor(
        model_file,
        detector_factory=lambda *_: fake_det,
        max_frame_cpu_budget_ms=25.0,
    )
    try:
        bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)
        bgr[:, :, 1] = 128
        frame_hd = _bgr_frame(
            "cv2-resize-unit",
            1,
            width=1920,
            height=1080,
            payload=bgr.tobytes(),
            camera_external_id="CAM-UNIT",
        )
        owner = NormalizedBoundingBox(x1=0.20, y1=0.05, x2=0.70, y2=0.95)
        result = extractor.extract_eye_landmarks(frame_hd, (owner,))
        assert owner_box_key(owner) in result
        face = result[owner_box_key(owner)]
        assert face.eye_rise == pytest.approx(-(face.face_box.y2 - face.face_box.y1) / 6)
        assert len(captured_arrays) == 1
        roi_shape, roi_dtype = captured_arrays[0]
        assert roi_dtype == "uint8"
        assert len(roi_shape) == 3 and roi_shape[2] == 3
        assert roi_shape[0] <= MAX_HEAD_ROI_DIMENSION
        assert roi_shape[1] <= MAX_HEAD_ROI_DIMENSION
    finally:
        extractor.close()


@pytest.mark.real_model
@pytest.mark.skipif(
    os.environ.get("SMARTSITE_AI_RUN_REAL_MODEL_TESTS") != "1",
    reason="Real-model validation excluded from default CI; opt in with env var",
)
def test_real_staged_yunet_head_roi_320_cpu_and_real_wrong_mouth_fixtures(
    tmp_path: Path,
) -> None:
    import cv2  # noqa: PLC0415

    yunet_path = Path(os.environ.get("SMARTSITE_AI_YUNET_ONNX_PATH", str(STAGED_YUNET_PATH)))
    yunet_sha256 = os.environ.get("SMARTSITE_AI_YUNET_ONNX_SHA256", STAGED_YUNET_SHA256)
    default_g02 = (
        "D:/Ky9-FPT/SmartSiteData/datasets/incoming/"
        "commons-ppe-worn-20261009-v3/images/G02-01-79ee64c685b5.jpg"
    )
    sample_g02 = Path(os.environ.get("SMARTSITE_AI_G02_IMAGE_PATH", default_g02))
    assert yunet_path.is_file(), f"Opted-in staged YuNet ONNX missing: {yunet_path}"
    assert sample_g02.is_file(), f"Opted-in real G02 fixture missing: {sample_g02}"

    spec_path = tmp_path / "yunet.json"
    spec_path.write_text(
        json.dumps(
            {
                "artifactId": "yunet-2023mar-mit",
                "version": "2023mar",
                "modelFamily": "yunet",
                "artifactPath": str(yunet_path),
                "sha256": yunet_sha256,
                "sourceUrl": "https://github.com/opencv/opencv_zoo",
                "license": "MIT",
                "datasetProvenance": (
                    "WIDER FACE training corpus (MIT weights; opt-in local validation)"
                ),
                "device": "cpu",
                "scoreThreshold": 0.5,
                "nmsThreshold": 0.3,
                "maxRoiDimension": 320,
                "maxOwnersPerFrame": 8,
                "maxFrameCpuBudgetMs": 25.0,
            }
        ),
        encoding="utf-8",
    )
    extractor, _ = load_yunet_eye_landmark_extractor(spec_path)
    try:
        # G02 real fixture: known misplaced nov26 Goggles(0.2616) on bare mouth/chin vs real eye box
        bgr_g02 = cv2.imread(str(sample_g02))
        assert bgr_g02 is not None
        h, w = bgr_g02.shape[:2]
        frame_g02 = _bgr_frame(
            "g02-real",
            1,
            width=w,
            height=h,
            payload=bgr_g02.tobytes(),
            camera_external_id="CAM-G02",
        )
        owner_g02 = NormalizedBoundingBox(x1=0.05, y1=0.35, x2=0.95, y2=0.99)
        lm_g02 = extractor.extract_eye_landmarks(frame_g02, (owner_g02,))
        face_g02 = lm_g02[owner_box_key(owner_g02)]
        assert extractor.rois_evaluated == 1
        assert extractor.landmarks_returned == 1
        # Real misplaced box [0.4105, 0.717, 0.4745, 0.7728] sits over mouth/chin -> rejected!
        assert not fits_goggles_face_landmarks(
            face_g02, NormalizedBoundingBox(x1=0.4105, y1=0.717, x2=0.4745, y2=0.7728)
        )
        # Positive eye box centered on detected eye_mid -> accepted!
        ex, ey = face_g02.eye_mid
        assert fits_goggles_face_landmarks(
            face_g02,
            NormalizedBoundingBox(x1=ex - 0.08, y1=ey - 0.03, x2=ex + 0.08, y2=ey + 0.03),
        )
    finally:
        extractor.close()


@pytest.mark.parametrize("name", ["Mask", "NO-Mask"])
@pytest.mark.parametrize(
    "bounds,valid",
    [
        ((0.43, 0.14, 0.57, 0.28), False),
        ((0.46, 0.16, 0.54, 0.20), False),
        ((0.44, 0.21, 0.56, 0.28), True),
        ((0.495, 0.21, 0.655, 0.28), False),
        ((0.44, 0.32, 0.56, 0.39), False),
    ],
)
def test_mask_must_cover_mouth_without_eyes(name, bounds, valid):
    from smartsite_ai.runtime.analysis_preview import _filter_preview_ppe_objects

    person = detection("Person", (0.35, 0.1, 0.65, 0.90), 0.9)
    mask = _det(name, bounds)
    sample = batch(person, mask)
    face = {owner_box_key(person.bounding_box): _landmarks_for_full_body()}
    pipe = PpePipeline.for_supplemental_profile("nov26-12", emit_negatives=True, allow_mask=True)
    obs = pipe.process(IoUPersonTracker().update(sample), region(), face_landmarks_by_owner=face)
    assert any(o.ppe_item == "MASK" for o in obs) == valid
    preview = _filter_preview_ppe_objects(
        [(mask, name, {})], owner_person_boxes=[person.bounding_box], face_landmarks_by_owner=face
    )
    assert bool(preview) == valid
    assert collect_goggles_owner_boxes(sample) == (person.bounding_box,)
