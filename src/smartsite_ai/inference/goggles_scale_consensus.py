"""Opt-in close-up eyewear recovery using one existing detector and two fixed scales."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections import OrderedDict
from uuid import UUID

from smartsite_ai.inference.models import DetectionBatch, NormalizedBoundingBox, NormalizedDetection
from smartsite_ai.inference.person_anchored import PersonAnchoredPpeDetector
from smartsite_ai.inference.ppe_profiles import NOV26_12_CLASS_MAP
from smartsite_ai.inference.protocol import DetectorProtocol, preliminary_inference
from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.tracking.iou_tracker import bounding_box_iou

_CANVAS_SIZE = 640
_FACTORS = (4, 6)


class DistanceDetailDetector:
    """Opt-in Nov26 detail pass for distant gloves and goggles only."""

    _positions = ((1, 1), (0, 0), (2, 2), (0, 2), (2, 0), (1, 0), (1, 2), (0, 1), (2, 1))

    def __init__(self, detector: DetectorProtocol, *, include_goggles: bool = True) -> None:
        self._detector = detector
        self._negative = {1: 8, 4: 7} if include_goggles else {1: 8}
        self._turns: tuple[OrderedDict[tuple[str, UUID], tuple[int, int]], ...] = (
            OrderedDict(),
            OrderedDict(),
        )

    async def detect(self, frame: FrameEnvelope) -> DetectionBatch:
        raw = await self._detector.detect(frame)
        _require_batch(raw, frame)
        digest = hashlib.sha256(
            json.dumps(
                [
                    "nov26-distance-v14",
                    sorted(self._negative),
                    raw.model_artifact_id,
                    raw.model_version,
                    raw.model_sha256,
                ],
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        rows = list(raw.detections)
        if min(frame.width, frame.height) >= 64 and len(rows) < 1024:
            key = (frame.stream_id, frame.session_id)
            schedule = self._turns[int(preliminary_inference.get())]
            seq, index = schedule.pop(key, (-1, -1))
            if seq != frame.sequence_number:
                index = (index + 1) % len(self._positions)
            schedule[key] = (frame.sequence_number, index)
            if len(schedule) > 64:
                schedule.popitem(last=False)
            people = tuple(d.bounding_box for d in raw.detections if d.class_id == 5)
            first_tile = self._tile(frame, raw, index, 0.5)
            first = await self._zoom(frame, raw, first_tile)
            recovered_view = False
            second: list[NormalizedDetection] = []
            # An overlapping first-tile negative already vetoes recovery, even
            # if the second scale would agree. Keep both rows for conflict checks.
            if any(
                d.class_id in self._negative
                and not any(
                    other.class_id in (d.class_id, self._negative[d.class_id])
                    and _blocks_recovery(d, other)
                    for other in raw.detections
                )
                and not any(
                    other.class_id == self._negative[d.class_id]
                    and bounding_box_iou(d.bounding_box, other.bounding_box) > 0
                    for other in first
                )
                for d in first
            ):
                recovered_view = True
                second = await self._zoom(frame, raw, self._tile(frame, raw, index, 0.625))
                # Localization-only hints never participate in recovery pairing.
                recovery_first = [d for d in first if d.confidence >= 0.30]
                recovery_second = [d for d in second if d.confidence >= 0.30]
                for d in recovery_first:
                    if d.class_id not in self._negative:
                        continue
                    paired = _matching(d, recovery_second)
                    if len(paired) != 1 or len(_matching(paired[0], recovery_first)) != 1:
                        continue
                    if d.class_id == 1 and len(people) > 1:
                        owners = _body_candidates(d.bounding_box, people)
                        if len(owners) != 1 or owners != _body_candidates(
                            paired[0].bounding_box, people
                        ):
                            continue
                    # No direct observation or opposing proposal can be replaced.
                    opposite = self._negative[d.class_id]
                    if any(
                        other.class_id in (opposite, d.class_id)
                        and any(_blocks_recovery(b, other) for b in (d, paired[0]))
                        for other in (
                            *raw.detections,
                            *(r for r in first + second if r.class_id == opposite),
                        )
                    ):
                        continue
                    # A second, independently matched object can overlap the
                    # first. Reject only duplicate recoveries, not all contact.
                    if any(
                        other.class_id == d.class_id
                        and any(
                            bounding_box_iou(other.bounding_box, b.bounding_box) >= 0.5
                            for b in (d, paired[0])
                        )
                        for other in rows[len(raw.detections) :]
                    ):
                        continue
                    a, b = d.bounding_box, paired[0].bounding_box
                    fused = (
                        a
                        if d.class_id == 4
                        else NormalizedBoundingBox(
                            x1=(a.x1 + b.x1) / 2,
                            y1=(a.y1 + b.y1) / 2,
                            x2=(a.x2 + b.x2) / 2,
                            y2=(a.y2 + b.y2) / 2,
                        )
                    )
                    rows.append(
                        d.model_copy(
                            update={
                                "confidence": min(d.confidence, paired[0].confidence),
                                "bounding_box": fused,
                            }
                        )
                    )
                    if len(rows) == 1024:
                        break
            # Never use a refined box to suppress or create another detection.
            original = tuple(rows)
            for i, direct in enumerate(raw.detections):
                if direct.class_id == 4 and not _contains(first_tile, frame, direct.bounding_box):
                    continue
                if direct.class_id in self._negative:
                    rows[i] = _refine_direct(
                        i, original, first, second, self._negative[direct.class_id]
                    )
            # Reserve the last pass for localization only if recovery did not
            # spend it. Never change a class, confidence or number of detections.
            if not recovered_view and min(frame.width, frame.height) >= 320:
                tight_tile = self._tile(frame, raw, index, 0.375)
                tight = None
                for i, direct in enumerate(raw.detections):
                    box = direct.bounding_box
                    if rows[i] == direct or max(box.x2 - box.x1, box.y2 - box.y1) >= 0.16:
                        continue
                    if tight is None:
                        tight = await self._zoom(frame, raw, tight_tile)
                    opposite = self._negative[direct.class_id]
                    rows[i] = _refine_direct(i, original, first, tight, opposite)
                    if rows[i] == direct:
                        continue
                    if direct.class_id == 4 and not _contains(tight_tile, frame, box):
                        continue
                    refined = _refine_direct(
                        i, original, tight, first, self._negative[direct.class_id], tight_view=True
                    )
                    if (
                        refined != direct
                        and not any(
                            other.class_id == direct.class_id
                            and bounding_box_iou(other.bounding_box, box) == 0
                            and bounding_box_iou(other.bounding_box, refined.bounding_box) > 0
                            for other in first
                        )
                        and bounding_box_iou(refined.bounding_box, rows[i].bounding_box) >= 0.60
                    ):
                        # Both refinements have unique same-frame matches. A
                        # weaker tight view must not displace the stronger
                        # first estimate outright on tiny objects.
                        if (
                            _matching(direct, tight)[0].confidence
                            < _matching(direct, first)[0].confidence
                        ):
                            a, b = rows[i].bounding_box, refined.bounding_box
                            blended = NormalizedBoundingBox(
                                x1=(a.x1 + b.x1) / 2,
                                y1=(a.y1 + b.y1) / 2,
                                x2=(a.x2 + b.x2) / 2,
                                y2=(a.y2 + b.y2) / 2,
                            )
                            refined = direct.model_copy(update={"bounding_box": blended})
                        rows[i] = refined
        return DetectionBatch.from_frame(
            frame,
            model_artifact_id="nov26-distance",
            model_version="v14",
            model_sha256=digest,
            detections=tuple(rows),
        )

    def _tile(
        self, frame: FrameEnvelope, raw: DetectionBatch, index: int, ratio: float
    ) -> tuple[int, int, int, int]:
        w, h = frame.width, frame.height
        tw, th = round(w * ratio), round(h * ratio)
        ax, ay = self._positions[index]
        x, y = (w - tw) * ax // 2, (h - th) * ay // 2
        if ratio == 0.5 and min(w, h) >= 320:
            hands = [
                d.bounding_box
                for d in raw.detections
                if d.class_id == 1
                and d.confidence >= 0.5
                and x < (d.bounding_box.x1 + d.bounding_box.x2) * w / 2 < x + tw
                and y < (d.bounding_box.y1 + d.bounding_box.y2) * h / 2 < y + th
            ]
            if hands:
                x = _fit_axis(x, tw, w, min(b.x1 for b in hands), max(b.x2 for b in hands))
                y = _fit_axis(y, th, h, min(b.y1 for b in hands), max(b.y2 for b in hands))
        return x, y, tw, th

    async def _zoom(
        self, frame: FrameEnvelope, raw: DetectionBatch, tile_bounds: tuple[int, int, int, int]
    ) -> list[NormalizedDetection]:
        w, h = frame.width, frame.height
        x, y, tw, th = tile_bounds
        payload = b"".join(
            frame.payload[i : i + 3 * tw]
            for i in range(3 * (y * w + x), 3 * ((y + th) * w + x), 3 * w)
        )
        tile = frame.model_copy(update={"width": tw, "height": th, "payload": payload})
        batch = await self._detector.detect(tile)
        _require_batch(batch, tile)
        if (batch.model_sha256, batch.model_version, batch.model_artifact_id) != (
            raw.model_sha256,
            raw.model_version,
            raw.model_artifact_id,
        ):
            raise ValueError("Distance detail detector changed between scales")
        rows = []
        for d in batch.detections:
            if d.class_id not in (1, 4, 7, 8):
                continue
            b = d.bounding_box
            if d.class_id in self._negative and (
                d.confidence < 0.25
                or min(b.x1 * tw, b.y1 * th, (1 - b.x2) * tw, (1 - b.y2) * th) <= 1
            ):
                continue
            if d.class_id in self._negative.values() and d.confidence < 0.30:
                clipped = (
                    (x > 0 and b.x1 * tw <= 1)
                    or (y > 0 and b.y1 * th <= 1)
                    or (x + tw < w and (1 - b.x2) * tw <= 1)
                    or (y + th < h and (1 - b.y2) * th <= 1)
                )
                if clipped and _only_pixel_contact(d, batch, self._negative, tw, th):
                    continue
            box = NormalizedBoundingBox(
                x1=(x + b.x1 * tw) / w,
                y1=(y + b.y1 * th) / h,
                x2=(x + b.x2 * tw) / w,
                y2=(y + b.y2 * th) / h,
            )
            # Weak detail can only refine an existing strong direct box.
            # Keep recovery and ambiguous matches on the original floor.
            if (
                d.class_id in self._negative
                and d.confidence < 0.30
                and (
                    min(w, h) < 320
                    or not any(
                        direct.class_id == d.class_id
                        and direct.confidence >= 0.50
                        and bounding_box_iou(direct.bounding_box, box) >= 0.50
                        for direct in raw.detections
                    )
                )
            ):
                continue
            rows.append(d.model_copy(update={"bounding_box": box}))
        return rows


def _fit_axis(start: int, span: int, total: int, lo: float, hi: float) -> int:
    """Make the smallest shift that fits all selected hands with rounding margin."""
    lower = max(0, round(hi * total) - span + 3)
    upper = min(total - span, round(lo * total) - 3)
    return min(max(start, lower), upper) if lower <= upper else start


def _contains(
    tile: tuple[int, int, int, int], frame: FrameEnvelope, box: NormalizedBoundingBox
) -> bool:
    x, y, w, h = tile
    return (
        x <= box.x1 * frame.width
        and box.x2 * frame.width <= x + w
        and y <= box.y1 * frame.height
        and box.y2 * frame.height <= y + h
    )


def _only_pixel_contact(
    fragment: NormalizedDetection,
    batch: DetectionBatch,
    opposites: dict[int, int],
    width: int,
    height: int,
) -> bool:
    """Only disregard a weak cut-edge veto touching a local positive by <=1 pixel."""
    a = fragment.bounding_box
    touched = False
    for row in batch.detections:
        if opposites.get(row.class_id) != fragment.class_id or row.confidence < 0.30:
            continue
        b = row.bounding_box
        dx = (min(a.x2, b.x2) - max(a.x1, b.x1)) * width
        dy = (min(a.y2, b.y2) - max(a.y1, b.y1)) * height
        if dx > 1 and dy > 1:
            return False
        if dx > 0 and dy > 0:
            # One pixel may be the whole object at long range.
            area = (b.x2 - b.x1) * width * (b.y2 - b.y1) * height
            if dx * dy > 0.1 * area:
                return False
            touched = True
    return touched


def _blocks_recovery(candidate: NormalizedDetection, other: NormalizedDetection) -> bool:
    a, b = candidate.bounding_box, other.bounding_box
    overlap = bounding_box_iou(a, b)
    if overlap == 0:
        return False
    # Two gloves may touch. Keep the veto for nested duplicates, contrary
    # evidence and eyewear, even for a sliver of overlap.
    if candidate.class_id == other.class_id == 1 and overlap <= 0.10:
        intersection = (min(a.x2, b.x2) - max(a.x1, b.x1)) * (min(a.y2, b.y2) - max(a.y1, b.y1))
        return intersection > 0.25 * min(
            (a.x2 - a.x1) * (a.y2 - a.y1), (b.x2 - b.x1) * (b.y2 - b.y1)
        )
    return True


def _refine_direct(
    index: int,
    rows: tuple[NormalizedDetection, ...],
    first: list[NormalizedDetection],
    second: list[NormalizedDetection],
    opposite: int,
    *,
    tight_view: bool = False,
) -> NormalizedDetection:
    direct = rows[index]
    matches = _matching(direct, first)
    if len(matches) != 1:
        return direct
    detail = matches[0]
    a, b = direct.bounding_box, detail.bounding_box
    for group in (rows, first, second):
        for j, other in enumerate(group):
            if (group is rows and j == index) or other is detail:
                continue
            if other.class_id != opposite and (
                group is second or other.class_id != direct.class_id
            ):
                continue
            if any(bounding_box_iou(other.bounding_box, box) > 0 for box in (a, b)):
                return direct
    # Twice the linear resolution gives four times the sampled area. Use
    # the area gain only for stronger unique matches, never for the score.
    gain = 4 if detail.confidence > direct.confidence else 2
    if tight_view and direct.class_id == 4:
        # A 3/8 crop samples about seven times the area for tiny eyewear.
        gain = 7 if detail.confidence > direct.confidence else 3
    detail_weight = gain * detail.confidence
    weight = detail_weight / (detail_weight + direct.confidence)
    fused = NormalizedBoundingBox(
        x1=a.x1 + weight * (b.x1 - a.x1),
        y1=a.y1 + weight * (b.y1 - a.y1),
        x2=a.x2 + weight * (b.x2 - a.x2),
        y2=a.y2 + weight * (b.y2 - a.y2),
    )
    return direct.model_copy(update={"bounding_box": fused})


def _matching(
    target: NormalizedDetection, rows: list[NormalizedDetection]
) -> list[NormalizedDetection]:
    return [
        r
        for r in rows
        if r.class_id == target.class_id
        and bounding_box_iou(r.bounding_box, target.bounding_box) >= 0.5
    ]


def _body_candidates(
    box: NormalizedBoundingBox, people: tuple[NormalizedBoundingBox, ...]
) -> set[int]:
    x, y = (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2
    return {
        index
        for index, person in enumerate(people)
        if person.x1 <= x <= person.x2 and person.y1 <= y <= person.y2
    }


def _head_candidates(
    box: NormalizedBoundingBox, people: tuple[NormalizedBoundingBox, ...]
) -> set[int]:
    x, y = (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2
    return {
        index
        for index, person in enumerate(people)
        if person.x1 <= x <= person.x2 and person.y1 <= y <= (person.y1 + person.y2) / 2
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
        covered = {i for box in direct for i in _head_candidates(box, people)}
        if direct and len(covered) == len(people):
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
            if direct or len(people) > 1:
                # Only recover a uniquely located, previously uncovered head.
                # Never let a shifted positive cancel a direct negative.
                owners = _head_candidates(first.bounding_box, people)
                if (
                    len(owners) != 1
                    or owners & covered
                    or owners != _head_candidates(second.bounding_box, people)
                    or any(
                        bounding_box_iou(candidate.bounding_box, box) > 0
                        for box in direct
                        for candidate in (first, second)
                    )
                ):
                    continue
            if (
                sum(
                    bounding_box_iou(other.bounding_box, second.bounding_box) >= 0.5
                    for other in scales[0]
                )
                != 1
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
            "adapter": "nov26-goggles-scale-consensus-v4",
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
        if detection.class_id != 4 or detection.confidence < 0.30:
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
