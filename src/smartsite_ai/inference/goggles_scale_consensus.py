"""Opt-in close-up eyewear recovery using one existing detector and two fixed scales."""

from __future__ import annotations

import asyncio
import hashlib
import json

from smartsite_ai.inference.models import DetectionBatch, NormalizedBoundingBox, NormalizedDetection
from smartsite_ai.inference.person_anchored import PersonAnchoredPpeDetector
from smartsite_ai.inference.ppe_profiles import NOV26_12_CLASS_MAP
from smartsite_ai.inference.protocol import DetectorProtocol
from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.tracking.iou_tracker import bounding_box_iou

_CANVAS_SIZE = 640
_FACTORS = (4, 6)


def _eye_owners(box: NormalizedBoundingBox, people: tuple[NormalizedBoundingBox, ...]) -> set[int]:
    x = (box.x1 + box.x2) / 2
    y = (box.y1 + box.y2) / 2
    return {
        i
        for i, p in enumerate(people)
        if p.x1 <= x <= p.x2 and p.y1 <= y <= p.y1 + 0.4 * (p.y2 - p.y1)
    }


class GogglesScaleConsensusDetector:
    """Preserve direct evidence; recover only positive boxes agreed at both scales.

    This adapter does not establish wearing or identity. The existing unique-person
    association and eye-region guards still decide whether the box is usable evidence.
    """

    def __init__(self, detector: DetectorProtocol) -> None:
        self._detector = detector

    async def detect(self, frame: FrameEnvelope) -> DetectionBatch:
        original = await self._detector.detect(frame)
        _require_batch(original, frame)
        direct = tuple(d.bounding_box for d in original.detections if d.class_id in (4, 7))
        people = tuple(d.bounding_box for d in original.detections if d.class_id == 5)
        covered = {i for box in direct for i in _eye_owners(box, people)}
        if direct and (len(people) < 2 or len(covered) == len(people)):
            return self._result(frame, original, original.detections)

        scales: list[tuple[NormalizedDetection, ...]] = []
        for factor in _FACTORS:
            padded, content = await asyncio.to_thread(_pad_frame, frame, factor)
            raw = await self._detector.detect(padded)
            _require_batch(raw, padded)
            if (raw.model_artifact_id, raw.model_version, raw.model_sha256) != (
                original.model_artifact_id,
                original.model_version,
                original.model_sha256,
            ):
                raise ValueError("Goggles recovery detector artifact changed between scales")
            scales.append(_project_positives(raw, content))

        recovered: list[NormalizedDetection] = []
        for first in scales[0]:
            matches = [
                second
                for second in scales[1]
                if bounding_box_iou(first.bounding_box, second.bounding_box) >= 0.5
            ]
            if len(matches) != 1:
                continue
            second = matches[0]
            if (
                sum(
                    bounding_box_iou(other.bounding_box, second.bounding_box) >= 0.5
                    for other in scales[0]
                )
                != 1
            ):
                continue
            if direct:
                owners = _eye_owners(first.bounding_box, people)
                if (
                    len(owners) != 1
                    or owners & covered
                    or owners != _eye_owners(second.bounding_box, people)
                    or any(
                        bounding_box_iou(candidate.bounding_box, existing) > 0
                        for candidate in (first, second)
                        for existing in direct
                    )
                ):
                    continue
            recovered.append(
                first.model_copy(update={"confidence": min(first.confidence, second.confidence)})
            )
        return self._result(frame, original, (*original.detections, *recovered))

    @staticmethod
    def _result(
        frame: FrameEnvelope,
        original: DetectionBatch,
        detections: tuple[NormalizedDetection, ...],
    ) -> DetectionBatch:
        provenance = {
            "adapter": "nov26-goggles-scale-consensus-v2",
            "factors": _FACTORS,
            "agreementIou": 0.5,
            "sourceCoverage": 0.9,
            "canvas": _CANVAS_SIZE,
            "source": [original.model_artifact_id, original.model_version, original.model_sha256],
        }
        return DetectionBatch.from_frame(
            frame,
            model_artifact_id="goggles-scale-consensus",
            model_version="v1",
            model_sha256=hashlib.sha256(
                json.dumps(provenance, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            detections=detections,
        )


def _require_batch(batch: DetectionBatch, frame: FrameEnvelope) -> None:
    PersonAnchoredPpeDetector._require_frame(batch, frame)
    expected = dict(NOV26_12_CLASS_MAP)
    if any(expected.get(d.class_id) != d.class_name for d in batch.detections):
        raise ValueError("Goggles recovery class mapping must match nov26-12")


def _pad_frame(
    frame: FrameEnvelope,
    factor: int,
) -> tuple[FrameEnvelope, tuple[int, int, int, int]]:
    import cv2
    import numpy as np

    scale = _CANVAS_SIZE / (max(frame.width, frame.height) * factor)
    width, height = max(1, round(frame.width * scale)), max(1, round(frame.height * scale))
    left, top = (_CANVAS_SIZE - width) // 2, (_CANVAS_SIZE - height) // 2
    image = np.frombuffer(frame.payload, dtype=np.uint8).reshape(frame.height, frame.width, 3)
    canvas = np.full((_CANVAS_SIZE, _CANVAS_SIZE, 3), 114, dtype=np.uint8)
    canvas[top : top + height, left : left + width] = cv2.resize(image, (width, height))
    return FrameEnvelope(
        **{
            **frame.model_dump(),
            "width": _CANVAS_SIZE,
            "height": _CANVAS_SIZE,
            "payload": canvas.tobytes(),
        }
    ), (left, top, width, height)


def _project_positives(
    batch: DetectionBatch,
    content: tuple[int, int, int, int],
) -> tuple[NormalizedDetection, ...]:
    left, top, width, height = content
    result: list[NormalizedDetection] = []
    for detection in batch.detections:
        if detection.class_id != 4:
            continue
        box = detection.bounding_box
        projected = (
            (box.x1 * _CANVAS_SIZE - left) / width,
            (box.y1 * _CANVAS_SIZE - top) / height,
            (box.x2 * _CANVAS_SIZE - left) / width,
            (box.y2 * _CANVAS_SIZE - top) / height,
        )
        clipped = tuple(min(1.0, max(0.0, value)) for value in projected)
        area = (projected[2] - projected[0]) * (projected[3] - projected[1])
        inside = (clipped[2] - clipped[0]) * (clipped[3] - clipped[1])
        if inside <= 0.0 or inside / area < 0.9:
            continue
        result.append(
            detection.model_copy(
                update={
                    "bounding_box": NormalizedBoundingBox(
                        x1=clipped[0],
                        y1=clipped[1],
                        x2=clipped[2],
                        y2=clipped[3],
                    )
                }
            )
        )
    return tuple(result)
