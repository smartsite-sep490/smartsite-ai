"""Optional CPU YuNet eye/nose/mouth localization adapter outside pure PPE pipelines."""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from smartsite_ai.inference.models import (
    DetectionBatch,
    NormalizedBoundingBox,
    NormalizedDetection,
)
from smartsite_ai.inference.protocol import EyeLandmarkExtractorProtocol
from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.pipelines._geometry import (
    PPE_OWNER_MIN_COVERAGE,
    FaceEyeMouthLandmarks,
    OwnerBoxKey,
    box_center,
    box_contains_point,
    intersection_over_second,
    owner_box_key,
)
from smartsite_ai.tracking.iou_tracker import bounding_box_iou

_LOGGER = logging.getLogger(__name__)

MAX_EYE_LANDMARK_OWNERS_PER_FRAME = 8
MAX_HEAD_ROI_DIMENSION = 320
DEFAULT_MAX_FRAME_CPU_BUDGET_MS = 25.0
_FACE_PPE_CLASS_NAMES = frozenset({"goggles", "no-goggles", "mask", "no-mask"})
_GEAR_CLASS_NAMES = frozenset({"gloves", "no-gloves", "fullbody-harness", "lanyard-hook"})
_MIN_ROI_PIXELS = 16
_MIN_HEAD_FRACTION = 0.55


@dataclass(frozen=True, slots=True)
class _SyntheticRoiImage:
    """Minimal BGR shape carrier used when an injected test detector runs without cv2/numpy."""

    width: int
    height: int

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.height, self.width, 3)


def _collect_goggles_owners_and_valid_persons(
    batch: DetectionBatch,
    *,
    person_min_confidence: float | None = None,
    person_nms_iou_threshold: float | None = None,
    confirmed_track_boxes: Sequence[NormalizedBoundingBox] = (),
    confirmed_track_iou_threshold: float = 0.3,
) -> tuple[tuple[NormalizedBoundingBox, ...], tuple[NormalizedBoundingBox, ...]]:
    valid_persons = collect_valid_person_boxes(
        batch,
        person_min_confidence=person_min_confidence,
        person_nms_iou_threshold=person_nms_iou_threshold,
        confirmed_track_boxes=confirmed_track_boxes,
        confirmed_track_iou_threshold=confirmed_track_iou_threshold,
    )
    if not valid_persons:
        return (), ()
    # A false hook over glasses may be the only prediction. Give direct eye/mouth
    # detections priority within the existing ROI budget, then check upper-body gear.
    priorities: dict[OwnerBoxKey, tuple[bool, float]] = {}
    owners: dict[OwnerBoxKey, NormalizedBoundingBox] = {}
    for gdet in batch.detections:
        name = gdet.class_name.casefold()
        direct = name in _FACE_PPE_CLASS_NAMES
        if not direct and name not in _GEAR_CLASS_NAMES:
            continue
        center = box_center(gdet.bounding_box)
        for pbox in valid_persons:
            if not direct and center[1] > pbox.y1 + _MIN_HEAD_FRACTION * (pbox.y2 - pbox.y1):
                continue
            if intersection_over_second(
                pbox, gdet.bounding_box
            ) >= PPE_OWNER_MIN_COVERAGE and box_contains_point(pbox, center):
                key = owner_box_key(pbox)
                rank = (not direct, -float(gdet.confidence))
                if key not in priorities or rank < priorities[key]:
                    priorities[key] = rank
                    owners[key] = pbox

    ordered = sorted(owners, key=lambda key: (priorities[key], key))
    return tuple(owners[key] for key in ordered), valid_persons


def collect_valid_person_boxes(
    batch: DetectionBatch,
    *,
    person_min_confidence: float | None = None,
    person_nms_iou_threshold: float | None = None,
    confirmed_track_boxes: Sequence[NormalizedBoundingBox] = (),
    confirmed_track_iou_threshold: float = 0.3,
) -> tuple[NormalizedBoundingBox, ...]:
    """Return valid same-frame Person boxes (confident plus confirmed-track continuations)."""

    all_persons = [
        (idx, det)
        for idx, det in enumerate(batch.detections)
        if det.class_name.casefold() == "person"
    ]
    if not all_persons:
        return ()

    if person_min_confidence is None:
        filtered_candidates = all_persons
    else:
        high_candidates = [
            (idx, det) for idx, det in all_persons if float(det.confidence) >= person_min_confidence
        ]
        high_boxes = tuple(det.bounding_box for _idx, det in high_candidates)
        if confirmed_track_boxes:
            low_confirmed_candidates = [
                (idx, det)
                for idx, det in all_persons
                if float(det.confidence) < person_min_confidence
                and any(
                    bounding_box_iou(det.bounding_box, track_box) >= confirmed_track_iou_threshold
                    for track_box in confirmed_track_boxes
                )
                and not any(
                    bounding_box_iou(det.bounding_box, high_box) >= confirmed_track_iou_threshold
                    for high_box in high_boxes
                )
            ]
            filtered_candidates = sorted(
                high_candidates + low_confirmed_candidates, key=lambda item: item[0]
            )
        else:
            filtered_candidates = high_candidates

    if not filtered_candidates:
        return ()

    if person_nms_iou_threshold is not None:
        nms_ordered = sorted(
            filtered_candidates, key=lambda item: (-float(item[1].confidence), item[0])
        )
        kept: list[NormalizedDetection] = []
        for _idx, det in nms_ordered:
            if any(
                bounding_box_iou(det.bounding_box, prev.bounding_box) >= person_nms_iou_threshold
                for prev in kept
            ):
                continue
            kept.append(det)
        persons = kept
    else:
        persons = [det for _idx, det in filtered_candidates]
    return tuple(det.bounding_box for det in persons)


def collect_goggles_owner_boxes(
    batch: DetectionBatch,
    *,
    person_min_confidence: float | None = None,
    person_nms_iou_threshold: float | None = None,
    confirmed_track_boxes: Sequence[NormalizedBoundingBox] = (),
    confirmed_track_iou_threshold: float = 0.3,
) -> tuple[NormalizedBoundingBox, ...]:
    """Prioritize direct face PPE, then possible upper-body gear misclassifications."""

    owners, _valid_persons = _collect_goggles_owners_and_valid_persons(
        batch,
        person_min_confidence=person_min_confidence,
        person_nms_iou_threshold=person_nms_iou_threshold,
        confirmed_track_boxes=confirmed_track_boxes,
        confirmed_track_iou_threshold=confirmed_track_iou_threshold,
    )
    return owners


def compute_head_roi_pixels(
    frame_width: int,
    frame_height: int,
    owner_box: NormalizedBoundingBox,
    *,
    max_roi_dimension: int,
) -> tuple[int, int, int, int, int, int] | None:
    """Compute bounded pixel crop ``(rx1, ry1, rx2, ry2)`` and resized ``(eff_w, eff_h)``."""

    pw = owner_box.x2 - owner_box.x1
    ph = owner_box.y2 - owner_box.y1
    if pw <= 0.0 or ph <= 0.0:
        return None
    crop_h = min(ph, max(1.5 * pw, _MIN_HEAD_FRACTION * ph))
    rx1 = max(0, int(math.floor((owner_box.x1 - 0.10 * pw) * frame_width)))
    ry1 = max(0, int(math.floor((owner_box.y1 - 0.10 * ph) * frame_height)))
    rx2 = min(frame_width, int(math.ceil((owner_box.x2 + 0.10 * pw) * frame_width)))
    ry2 = min(frame_height, int(math.ceil((owner_box.y1 + crop_h + 0.05 * ph) * frame_height)))
    roi_w = rx2 - rx1
    roi_h = ry2 - ry1
    if roi_w < _MIN_ROI_PIXELS or roi_h < _MIN_ROI_PIXELS:
        return None
    longest = max(roi_w, roi_h)
    if longest > max_roi_dimension:
        scale = max_roi_dimension / float(longest)
        eff_w = max(_MIN_ROI_PIXELS, int(round(roi_w * scale)))
        eff_h = max(_MIN_ROI_PIXELS, int(round(roi_h * scale)))
    else:
        eff_w = roi_w
        eff_h = roi_h
    return (rx1, ry1, rx2, ry2, eff_w, eff_h)


def _create_default_yunet(model_path: Path, score_threshold: float, nms_threshold: float) -> Any:
    import cv2  # noqa: PLC0415

    return cv2.FaceDetectorYN.create(
        str(model_path),
        "",
        (MAX_HEAD_ROI_DIMENSION, MAX_HEAD_ROI_DIMENSION),
        float(score_threshold),
        float(nms_threshold),
        5000,
    )


class YunetEyeLandmarkExtractor:
    """Thread-safe, CPU-only, same-frame YuNet 5-landmark extractor with strict resource caps.

    ``max_frame_cpu_budget_ms`` is enforced cooperatively before each owner ROI so an in-flight
    ``cv2.FaceDetectorYN.detect`` call is never preempted; elapsed time over budget is reported
    honestly afterward via ``budget_overrun_calls`` and frame elapsed latency counters.
    """

    def __init__(
        self,
        model_path: Path,
        *,
        score_threshold: float = 0.5,
        nms_threshold: float = 0.3,
        max_roi_dimension: int = MAX_HEAD_ROI_DIMENSION,
        max_owners_per_frame: int = MAX_EYE_LANDMARK_OWNERS_PER_FRAME,
        max_frame_cpu_budget_ms: float = DEFAULT_MAX_FRAME_CPU_BUDGET_MS,
        detector_factory: Callable[[Path, float, float], Any] | None = None,
        monotonic_clock: Callable[[], float] | None = None,
    ) -> None:
        if not (math.isfinite(score_threshold) and 0.0 < score_threshold <= 1.0):
            raise ValueError("score_threshold must be in (0, 1]")
        if not (math.isfinite(nms_threshold) and 0.0 < nms_threshold <= 1.0):
            raise ValueError("nms_threshold must be in (0, 1]")
        if type(max_roi_dimension) is not int or not (
            64 <= max_roi_dimension <= MAX_HEAD_ROI_DIMENSION
        ):
            raise ValueError(f"max_roi_dimension must be an int in [64, {MAX_HEAD_ROI_DIMENSION}]")
        if type(max_owners_per_frame) is not int or not (
            1 <= max_owners_per_frame <= MAX_EYE_LANDMARK_OWNERS_PER_FRAME
        ):
            raise ValueError(
                f"max_owners_per_frame must be an int in [1, {MAX_EYE_LANDMARK_OWNERS_PER_FRAME}]"
            )
        if not (math.isfinite(max_frame_cpu_budget_ms) and 0.0 < max_frame_cpu_budget_ms <= 1000.0):
            raise ValueError("max_frame_cpu_budget_ms must be finite and in (0, 1000]")

        factory = detector_factory if detector_factory is not None else _create_default_yunet
        self._detector: Any | None = factory(
            model_path, float(score_threshold), float(nms_threshold)
        )
        self._lock = threading.Lock()
        self._closed = False
        self._custom_factory = detector_factory is not None
        self._max_roi_dimension = max_roi_dimension
        self._max_owners_per_frame = max_owners_per_frame
        self._max_frame_cpu_budget_s = float(max_frame_cpu_budget_ms) / 1000.0
        self._clock = monotonic_clock if monotonic_clock is not None else time.monotonic
        self._warned_reasons: set[str] = set()

        # Observable diagnostics (honest reporting without log spam)
        self.calls_total = 0
        self.rois_evaluated = 0
        self.landmarks_returned = 0
        self.no_face_count = 0
        self.degraded_calls = 0
        self.budget_exhausted_calls = 0
        self.budget_overrun_calls = 0
        self.owner_cap_truncated_calls = 0
        self.ambiguous_face_abstains = 0
        self.invalid_landmark_rejections = 0
        self.last_lock_wait_ms = 0.0
        self.max_lock_wait_ms = 0.0
        self.last_compute_elapsed_ms = 0.0
        self.max_compute_elapsed_ms = 0.0
        self.last_frame_elapsed_ms = 0.0
        self.max_frame_elapsed_ms = 0.0
        self.last_degraded_reason: str | None = None

    def _warn_once(self, reason: str, message: str) -> None:
        self.last_degraded_reason = reason
        if reason not in self._warned_reasons:
            self._warned_reasons.add(reason)
            _LOGGER.warning("YuNet eye localization %s: %s", reason, message)

    def close(self) -> None:
        """Idempotently release the underlying detector under the instance lock."""

        with self._lock:
            if self._closed:
                return
            self._closed = True
            det = self._detector
            self._detector = None
            close_fn = getattr(det, "close", None)
            if callable(close_fn):
                close_fn()

    def _prepare_roi_image(
        self,
        frame_bgr: Any,
        coords: tuple[int, int, int, int, int, int],
    ) -> Any:
        rx1, ry1, rx2, ry2, eff_w, eff_h = coords
        if frame_bgr is None:
            return _SyntheticRoiImage(width=eff_w, height=eff_h)
        import cv2  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415

        roi = np.ascontiguousarray(frame_bgr[ry1:ry2, rx1:rx2])
        if (rx2 - rx1) != eff_w or (ry2 - ry1) != eff_h:
            roi = cv2.resize(roi, (eff_w, eff_h), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(roi)

    def _decode_frame_bgr(self, frame: FrameEnvelope) -> Any:
        try:
            import cv2  # noqa: F401, PLC0415
            import numpy as np  # noqa: PLC0415
        except ModuleNotFoundError:
            if self._custom_factory:
                return None
            raise
        return np.frombuffer(frame.payload, dtype=np.uint8).reshape((frame.height, frame.width, 3))

    def _parse_face_rows(
        self,
        rows: Any,
        *,
        owner_box: NormalizedBoundingBox,
        coords: tuple[int, int, int, int, int, int],
        frame_width: int,
        frame_height: int,
    ) -> FaceEyeMouthLandmarks | None:
        if rows is None or len(rows) == 0:
            self.no_face_count += 1
            return None

        rx1, ry1, rx2, ry2, eff_w, eff_h = coords
        scale_x = (rx2 - rx1) / float(eff_w)
        scale_y = (ry2 - ry1) / float(eff_h)
        inside_faces: list[FaceEyeMouthLandmarks] = []

        for row in rows:
            try:
                vals = [float(row[i]) for i in range(15)]
            except (IndexError, TypeError, ValueError):
                self.invalid_landmark_rejections += 1
                continue
            if not all(math.isfinite(v) for v in vals):
                self.invalid_landmark_rejections += 1
                continue

            fx, fy, fbw, fbh = vals[0], vals[1], vals[2], vals[3]
            if fbw <= 1.0 or fbh <= 1.0:
                self.invalid_landmark_rejections += 1
                continue

            # Reject clearly out-of-ROI coordinates beyond minor boundary margin
            if (
                fx < -0.5 * eff_w
                or fy < -0.5 * eff_h
                or (fx + fbw) > 1.5 * eff_w
                or (fy + fbh) > 1.5 * eff_h
            ):
                self.invalid_landmark_rejections += 1
                continue

            def _to_norm(px: float, py: float) -> tuple[float, float]:
                nx = (rx1 + px * scale_x) / float(frame_width)
                ny = (ry1 + py * scale_y) / float(frame_height)
                return (nx, ny)

            fx1, fy1 = _to_norm(fx, fy)
            fx2, fy2 = _to_norm(fx + fbw, fy + fbh)
            re_x, re_y = _to_norm(vals[4], vals[5])
            le_x, le_y = _to_norm(vals[6], vals[7])
            nose_x, nose_y = _to_norm(vals[8], vals[9])
            rm_x, rm_y = _to_norm(vals[10], vals[11])
            lm_x, lm_y = _to_norm(vals[12], vals[13])
            score = vals[14]

            all_pts = (
                fx1,
                fy1,
                fx2,
                fy2,
                re_x,
                re_y,
                le_x,
                le_y,
                nose_x,
                nose_y,
                rm_x,
                rm_y,
                lm_x,
                lm_y,
            )
            if not all(0.0 <= v <= 1.0 for v in all_pts) or fx1 >= fx2 or fy1 >= fy2:
                self.invalid_landmark_rejections += 1
                continue

            face_box = NormalizedBoundingBox(x1=fx1, y1=fy1, x2=fx2, y2=fy2)
            face_center = box_center(face_box)
            if not box_contains_point(owner_box, face_center):
                continue

            try:
                landmark = FaceEyeMouthLandmarks(
                    face_box=face_box,
                    eye_mid=((re_x + le_x) / 2.0, (re_y + le_y) / 2.0),
                    nose=(nose_x, nose_y),
                    mouth_mid=((rm_x + lm_x) / 2.0, (rm_y + lm_y) / 2.0),
                    eye_span=abs(le_x - re_x),
                    eye_rise=le_y - re_y if le_x >= re_x else re_y - le_y,
                    score=score,
                )
            except ValueError:
                self.invalid_landmark_rejections += 1
                continue
            inside_faces.append(landmark)

        if not inside_faces:
            self.no_face_count += 1
            return None
        if len(inside_faces) > 1:
            self.ambiguous_face_abstains += 1
            return None
        return inside_faces[0]

    def extract_eye_landmarks(
        self,
        frame: FrameEnvelope,
        owner_boxes: Sequence[NormalizedBoundingBox],
        *,
        all_person_boxes: Sequence[NormalizedBoundingBox] | None = None,
    ) -> Mapping[OwnerBoxKey, FaceEyeMouthLandmarks]:
        """Extract same-frame landmarks under lock, owner cap, and cooperative CPU budget.

        Note: the pre-call budget check stops additional owner ROIs once elapsed time reaches
        ``max_frame_cpu_budget_ms``; it cannot preempt a running ``detect()`` call, so single-ROI
        or final-ROI overruns are recorded with split lock-wait vs compute elapsed counters.
        """

        if not owner_boxes:
            return {}

        call_started_at = self._clock()
        capped_owners = tuple(owner_boxes[: self._max_owners_per_frame])
        cap_truncated = len(owner_boxes) > self._max_owners_per_frame
        ambiguity_by_key: dict[OwnerBoxKey, NormalizedBoundingBox] = {
            owner_box_key(box): box for box in owner_boxes
        }
        if all_person_boxes:
            for box in all_person_boxes:
                ambiguity_by_key.setdefault(owner_box_key(box), box)
        ambiguity_pool = tuple(ambiguity_by_key.values())

        try:
            frame_bgr = self._decode_frame_bgr(frame)
        except Exception as exc:
            with self._lock:
                self.calls_total += 1
                if cap_truncated:
                    self.owner_cap_truncated_calls += 1
                self.degraded_calls += 1
                self._warn_once("frame_decode_failed", type(exc).__name__)
            return {}

        candidate_results: dict[
            OwnerBoxKey, tuple[NormalizedBoundingBox, FaceEyeMouthLandmarks]
        ] = {}
        budget_exhausted_early = False
        with self._lock:
            detector = self._detector
            if self._closed or detector is None:
                return {}

            lock_acquired_at = self._clock()
            lock_wait_ms = max(0.0, (lock_acquired_at - call_started_at) * 1000.0)
            self.last_lock_wait_ms = lock_wait_ms
            self.max_lock_wait_ms = max(self.max_lock_wait_ms, lock_wait_ms)

            self.calls_total += 1
            if cap_truncated:
                self.owner_cap_truncated_calls += 1
                self.degraded_calls += 1
                self._warn_once(
                    "owner_cap_truncated",
                    f"truncated {len(owner_boxes)} owners to max {self._max_owners_per_frame}",
                )

            for owner_idx, owner_box in enumerate(capped_owners):
                check_now = lock_acquired_at if owner_idx == 0 else self._clock()
                if (check_now - call_started_at) >= self._max_frame_cpu_budget_s:
                    budget_exhausted_early = True
                    self.budget_exhausted_calls += 1
                    if not cap_truncated:
                        self.degraded_calls += 1
                    self._warn_once(
                        "cpu_budget_exhausted",
                        f"stopped after {self._max_frame_cpu_budget_s * 1000.0:.1f}ms budget",
                    )
                    break

                coords = compute_head_roi_pixels(
                    frame.width,
                    frame.height,
                    owner_box,
                    max_roi_dimension=self._max_roi_dimension,
                )
                if coords is None:
                    continue

                roi_img = self._prepare_roi_image(frame_bgr, coords)
                eff_w, eff_h = coords[4], coords[5]
                try:
                    detector.setInputSize((eff_w, eff_h))
                    _ret, raw_faces = detector.detect(roi_img)
                except Exception as exc:
                    finished_at = self._clock()
                    compute_ms = max(0.0, (finished_at - lock_acquired_at) * 1000.0)
                    total_ms = max(0.0, (finished_at - call_started_at) * 1000.0)
                    self.last_compute_elapsed_ms = compute_ms
                    self.max_compute_elapsed_ms = max(self.max_compute_elapsed_ms, compute_ms)
                    self.last_frame_elapsed_ms = total_ms
                    self.max_frame_elapsed_ms = max(self.max_frame_elapsed_ms, total_ms)
                    self.degraded_calls += 1
                    self._warn_once("detector_error", type(exc).__name__)
                    return {}

                self.rois_evaluated += 1
                landmark = self._parse_face_rows(
                    raw_faces,
                    owner_box=owner_box,
                    coords=coords,
                    frame_width=frame.width,
                    frame_height=frame.height,
                )
                if landmark is not None:
                    candidate_results[owner_box_key(owner_box)] = (owner_box, landmark)

            # Reject cross-owner face ambiguity against ALL valid same-frame Person boxes
            # (including non-goggles neighbors and owners truncated past the 8-ROI inference cap).
            resolved: dict[OwnerBoxKey, FaceEyeMouthLandmarks] = {}
            for key, (_owner_box, landmark) in candidate_results.items():
                fc = box_center(landmark.face_box)
                matching_owners = sum(1 for cand in ambiguity_pool if box_contains_point(cand, fc))
                if matching_owners > 1:
                    self.ambiguous_face_abstains += 1
                    continue
                resolved[key] = landmark

            finished_at = self._clock()
            compute_ms = max(0.0, (finished_at - lock_acquired_at) * 1000.0)
            elapsed_s = max(0.0, finished_at - call_started_at)
            elapsed_ms = elapsed_s * 1000.0
            self.last_compute_elapsed_ms = compute_ms
            self.max_compute_elapsed_ms = max(self.max_compute_elapsed_ms, compute_ms)
            self.last_frame_elapsed_ms = elapsed_ms
            self.max_frame_elapsed_ms = max(self.max_frame_elapsed_ms, elapsed_ms)
            if elapsed_s > self._max_frame_cpu_budget_s:
                self.budget_overrun_calls += 1
                if not budget_exhausted_early:
                    if not cap_truncated:
                        self.degraded_calls += 1
                    self._warn_once(
                        "cpu_budget_overrun",
                        f"total={elapsed_ms:.1f}ms (wait={lock_wait_ms:.1f}ms, "
                        f"compute={compute_ms:.1f}ms) > "
                        f"{self._max_frame_cpu_budget_s * 1000.0:.1f}ms",
                    )

            self.landmarks_returned += len(resolved)
            return resolved


def _invoke_extractor_sync(
    extractor: EyeLandmarkExtractorProtocol,
    frame: FrameEnvelope,
    owners: Sequence[NormalizedBoundingBox],
    valid_persons: Sequence[NormalizedBoundingBox],
) -> dict[OwnerBoxKey, FaceEyeMouthLandmarks]:
    if isinstance(extractor, YunetEyeLandmarkExtractor):
        return dict(extractor.extract_eye_landmarks(frame, owners, all_person_boxes=valid_persons))
    return dict(extractor.extract_eye_landmarks(frame, owners))


def _warn_extractor_fallback_once(warned_error_ref: set[str] | None, exc: BaseException) -> None:
    err_key = type(exc).__name__
    if warned_error_ref is None or err_key not in warned_error_ref:
        if warned_error_ref is not None:
            warned_error_ref.add(err_key)
        _LOGGER.warning("Optional eye localization fell back due to %s", err_key)


def extract_goggles_eye_landmarks_safe(
    extractor: EyeLandmarkExtractorProtocol | None,
    frame: FrameEnvelope,
    batch: DetectionBatch,
    *,
    person_min_confidence: float | None = None,
    person_nms_iou_threshold: float | None = None,
    confirmed_track_boxes: Sequence[NormalizedBoundingBox] = (),
    confirmed_track_iou_threshold: float = 0.3,
    warned_error_ref: set[str] | None = None,
) -> dict[OwnerBoxKey, FaceEyeMouthLandmarks]:
    """Run optional eye-landmark extraction synchronously without crashing callers."""

    if extractor is None:
        return {}
    owners, valid_persons = _collect_goggles_owners_and_valid_persons(
        batch,
        person_min_confidence=person_min_confidence,
        person_nms_iou_threshold=person_nms_iou_threshold,
        confirmed_track_boxes=confirmed_track_boxes,
        confirmed_track_iou_threshold=confirmed_track_iou_threshold,
    )
    if not owners:
        return {}
    try:
        return _invoke_extractor_sync(extractor, frame, owners, valid_persons)
    except Exception as exc:
        _warn_extractor_fallback_once(warned_error_ref, exc)
        return {}


async def extract_goggles_eye_landmarks_async(
    extractor: EyeLandmarkExtractorProtocol | None,
    frame: FrameEnvelope,
    batch: DetectionBatch,
    *,
    person_min_confidence: float | None = None,
    person_nms_iou_threshold: float | None = None,
    confirmed_track_boxes: Sequence[NormalizedBoundingBox] = (),
    confirmed_track_iou_threshold: float = 0.3,
    warned_error_ref: set[str] | None = None,
) -> dict[OwnerBoxKey, FaceEyeMouthLandmarks]:
    """Run optional eye-landmark extraction off the event loop with cancellation drain."""

    if extractor is None:
        return {}
    owners, valid_persons = _collect_goggles_owners_and_valid_persons(
        batch,
        person_min_confidence=person_min_confidence,
        person_nms_iou_threshold=person_nms_iou_threshold,
        confirmed_track_boxes=confirmed_track_boxes,
        confirmed_track_iou_threshold=confirmed_track_iou_threshold,
    )
    if not owners:
        return {}

    task = asyncio.create_task(
        asyncio.to_thread(_invoke_extractor_sync, extractor, frame, owners, valid_persons)
    )
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        # Drain in-flight worker thread execution before propagating cancellation so
        # close()/shutdown never races with native cv2.FaceDetectorYN calls.
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not task.cancelled():
            task.exception()
        raise
    except Exception as exc:
        _warn_extractor_fallback_once(warned_error_ref, exc)
        return {}


__all__ = [
    "DEFAULT_MAX_FRAME_CPU_BUDGET_MS",
    "MAX_EYE_LANDMARK_OWNERS_PER_FRAME",
    "MAX_HEAD_ROI_DIMENSION",
    "YunetEyeLandmarkExtractor",
    "collect_goggles_owner_boxes",
    "collect_valid_person_boxes",
    "compute_head_roi_pixels",
    "extract_goggles_eye_landmarks_async",
    "extract_goggles_eye_landmarks_safe",
]
