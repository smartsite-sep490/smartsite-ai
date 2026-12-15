"""Explicit two-artifact composition: person localization separate from PPE objects."""

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass
from typing import ClassVar
from uuid import UUID

from smartsite_ai.inference.models import DetectionBatch, NormalizedBoundingBox, NormalizedDetection
from smartsite_ai.inference.ppe_profiles import (
    GLOVES_BOOTS_FOUR_CLASS_MAP,
    LEGACY_PPE_5_PROFILE,
    MASK_ONLY_SUPPLEMENT_CLASSES,
    MASK_SUPPLEMENT_PROFILES,
    MASK_TWO_CLASS_MAP,
    NOV26_12_CLASS_MAP,
    UNIFIED_PPE_15_PROFILE,
    YOLOE_PRESENT_MHH_3_CANONICAL_MAP,
    MaskSupplementProfile,
)
from smartsite_ai.inference.protocol import DetectorProtocol, preliminary_inference
from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.tracking.iou_tracker import bounding_box_iou


def _same_small_object(a: NormalizedBoundingBox, b: NormalizedBoundingBox) -> bool:
    # Distinct hands can overlap strongly. Require centers within one eighth
    # of the smaller dimension on each axis before applying class-wise NMS.
    return (
        abs((a.x1 + a.x2) - (b.x1 + b.x2)) <= 0.25 * min(a.x2 - a.x1, b.x2 - b.x1)
        and abs((a.y1 + a.y2) - (b.y1 + b.y2)) <= 0.25 * min(a.y2 - a.y1, b.y2 - b.y1)
        and bounding_box_iou(a, b) >= 0.5
    )


def _deduplicate_small_ppe(
    rows: tuple[NormalizedDetection, ...],
) -> tuple[NormalizedDetection, ...]:
    # Compare against fixed anchors to avoid chaining across adjacent hands.
    kept: dict[int, list[int]] = {}
    groups: dict[int, list[NormalizedDetection]] = {}
    result = list(rows)
    remove: set[int] = set()
    for index in sorted(range(len(rows)), key=lambda i: -rows[i].confidence):
        d = rows[index]
        if d.class_id not in (5, 6, 9, 10):
            continue
        anchors = kept.setdefault(d.class_id, [])
        for anchor in anchors:
            if _same_small_object(d.bounding_box, rows[anchor].bounding_box):
                groups.setdefault(anchor, [rows[anchor]]).append(d)
                remove.add(index)
                break
        else:
            anchors.append(index)
    for anchor, members in groups.items():
        weight = sum(m.confidence for m in members)
        if weight:
            coords = {
                axis: min(
                    1.0, sum(getattr(m.bounding_box, axis) * m.confidence for m in members) / weight
                )
                for axis in ("x1", "y1", "x2", "y2")
            }
            result[anchor] = rows[anchor].model_copy(
                update={"bounding_box": NormalizedBoundingBox(**coords)}
            )
    return tuple(d for i, d in enumerate(result) if i not in remove)


class PersonAnchoredPpeDetector:
    """Use reference Person detections and retain every non-Person PPE detection.

    Does not load models, own their resources, identify Workers or merge people.
    The runtime must explicitly load/close and evaluate both configured artifacts.
    """

    def __init__(self, *, ppe: DetectorProtocol, persons: DetectorProtocol) -> None:
        self._ppe, self._persons = ppe, persons

    async def detect(self, frame: FrameEnvelope) -> DetectionBatch:
        ppe = await self._ppe.detect(frame)
        self._require_frame(ppe, frame)
        persons = await self._persons.detect(frame)
        self._require_frame(persons, frame)
        provenance = {
            "composition": "person-anchored-ppe-v1",
            "ppe": [ppe.model_artifact_id, ppe.model_version, ppe.model_sha256],
            "persons": [persons.model_artifact_id, persons.model_version, persons.model_sha256],
        }
        digest = hashlib.sha256(
            json.dumps(provenance, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        return DetectionBatch.from_frame(
            frame,
            model_artifact_id="person-anchored-ppe",
            model_version="v1",
            model_sha256=digest,
            detections=(
                *(d for d in persons.detections if d.class_name.casefold() == "person"),
                *(d for d in ppe.detections if d.class_name.casefold() != "person"),
            ),
        )

    @staticmethod
    def _require_frame(batch: DetectionBatch, frame: FrameEnvelope) -> None:
        if not isinstance(batch, DetectionBatch) or (
            batch.stream_id,
            batch.session_id,
            batch.camera_external_id,
            batch.captured_at,
            batch.sequence_number,
            batch.frame_width,
            batch.frame_height,
        ) != (
            frame.stream_id,
            frame.session_id,
            frame.camera_external_id,
            frame.captured_at,
            frame.sequence_number,
            frame.width,
            frame.height,
        ):
            raise ValueError("Person/PPE detector returned a different source frame")


class SupplementalPpeDetector:
    """Keep core Person/hat/vest evidence and add only non-core unified-15 classes.

    Explicit evaluation composition only: callers own artifact admission, resource
    lifecycle and latency qualification. No runtime loads or selects this implicitly.
    """

    def __init__(self, *, core: DetectorProtocol, supplement: DetectorProtocol) -> None:
        self._core, self._supplement = core, supplement

    async def detect(self, frame: FrameEnvelope) -> DetectionBatch:
        core = await self._core.detect(frame)
        PersonAnchoredPpeDetector._require_frame(core, frame)
        core_classes = dict(LEGACY_PPE_5_PROFILE.class_map)
        if any(core_classes.get(d.class_id) != d.class_name for d in core.detections):
            raise ValueError("Core class mapping must match legacy-ppe-5")
        supplement = await self._supplement.detect(frame)
        PersonAnchoredPpeDetector._require_frame(supplement, frame)
        extra_classes = dict(UNIFIED_PPE_15_PROFILE.class_map)
        if any(extra_classes.get(d.class_id) != d.class_name for d in supplement.detections):
            raise ValueError("Supplemental class mapping must match unified-ppe-15")
        noncore = tuple(d for d in supplement.detections if d.class_id >= 5)
        if len(core.detections) + len(noncore) > 1024:
            raise ValueError("Too many merged detections before duplicate suppression")
        provenance = {
            "composition": "legacy5-with-unified15-noncore-v2",
            "confidenceWeightedFusion": {
                "classes": [5, 6, 9, 10],
                "iou": 0.5,
                "centerFraction": 0.125,
            },
            "core": [core.model_artifact_id, core.model_version, core.model_sha256],
            "supplement": [
                supplement.model_artifact_id,
                supplement.model_version,
                supplement.model_sha256,
            ],
        }
        digest = hashlib.sha256(
            json.dumps(provenance, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        return DetectionBatch.from_frame(
            frame,
            model_artifact_id="supplemental-ppe",
            model_version="v1",
            model_sha256=digest,
            detections=(*core.detections, *_deduplicate_small_ppe(noncore)),
        )


class Nov26SupplementDetector:
    """Adapt validated nov26 12-class output to canonical non-core Gloves/Boots/Goggles.

    Core Person/hat/vest classes and forklift are validated against ``NOV26_12_CLASS_MAP``
    and dropped so core evidence is never overridden. Explicit negative classes
    (``no_gloves``, ``no_boots``, ``no_goggle``) are emitted only when ``emit_negatives``
    is explicitly opted in; ``Mask``, ``fullbody-Harness``, and ``Lanyard-Hook`` are never
    claimed or emitted by this 12-class taxonomy.
    """

    _POSITIVE_TO_CANONICAL: ClassVar[dict[tuple[int, str], tuple[int, str]]] = {
        (1, "gloves"): (5, "Gloves"),
        (3, "boots"): (7, "Boots"),
        (4, "goggles"): (9, "Goggles"),
    }
    _NEGATIVE_TO_CANONICAL: ClassVar[dict[tuple[int, str], tuple[int, str]]] = {
        (7, "no_goggle"): (10, "NO-Goggles"),
        (8, "no_gloves"): (6, "NO-Gloves"),
        (9, "no_boots"): (8, "NO-Boots"),
    }
    _GOGGLES_CANONICAL_IDS: ClassVar[frozenset[int]] = frozenset({9, 10})

    def __init__(
        self,
        detector: DetectorProtocol,
        *,
        emit_negatives: bool = False,
        include_goggles: bool = True,
    ) -> None:
        if type(emit_negatives) is not bool:
            raise ValueError("emit_negatives must be an explicit boolean")
        if type(include_goggles) is not bool:
            raise ValueError("include_goggles must be an explicit boolean")
        self._detector = detector
        self._emit_negatives = emit_negatives
        self._include_goggles = include_goggles

    @property
    def emits_negatives(self) -> bool:
        return self._emit_negatives

    @property
    def includes_goggles(self) -> bool:
        return self._include_goggles

    async def detect(self, frame: FrameEnvelope) -> DetectionBatch:
        raw = await self._detector.detect(frame)
        PersonAnchoredPpeDetector._require_frame(raw, frame)
        expected = dict(NOV26_12_CLASS_MAP)
        mapped_detections: list[NormalizedDetection] = []
        for detection in raw.detections:
            if expected.get(detection.class_id) != detection.class_name:
                raise ValueError("Supplemental class mapping must match nov26-12")
            key = (detection.class_id, detection.class_name)
            mapped = self._POSITIVE_TO_CANONICAL.get(key)
            if mapped is None and self._emit_negatives:
                mapped = self._NEGATIVE_TO_CANONICAL.get(key)
            if mapped is None:
                continue
            canonical_id, canonical_name = mapped
            if not self._include_goggles and canonical_id in self._GOGGLES_CANONICAL_IDS:
                continue
            mapped_detections.append(
                NormalizedDetection(
                    class_id=canonical_id,
                    class_name=canonical_name,
                    confidence=detection.confidence,
                    bounding_box=detection.bounding_box,
                )
            )
        provenance: dict[str, object] = {
            "adapter": "nov26-supplement-gbg-v1",
            "emitNegatives": self._emit_negatives,
            "source": [raw.model_artifact_id, raw.model_version, raw.model_sha256],
        }
        if not self._include_goggles:
            provenance["includeGoggles"] = False
        digest = hashlib.sha256(
            json.dumps(provenance, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        return DetectionBatch.from_frame(
            frame,
            model_artifact_id="nov26-supplement",
            model_version="v1",
            model_sha256=digest,
            detections=tuple(mapped_detections),
        )


class GlovesBootsSupplementDetector:
    """Map the strict four-class replacement slot; no core, Goggles or Mask output."""

    def __init__(self, detector: DetectorProtocol, *, emit_negatives: bool = False) -> None:
        if type(emit_negatives) is not bool:
            raise ValueError("emit_negatives must be an explicit boolean")
        self._detector = detector
        self._emit_negatives = emit_negatives

    @property
    def emits_negatives(self) -> bool:
        return self._emit_negatives

    async def detect(self, frame: FrameEnvelope) -> DetectionBatch:
        raw = await self._detector.detect(frame)
        PersonAnchoredPpeDetector._require_frame(raw, frame)
        expected = dict(GLOVES_BOOTS_FOUR_CLASS_MAP)
        mapped: list[NormalizedDetection] = []
        for detection in raw.detections:
            if expected.get(detection.class_id) != detection.class_name:
                raise ValueError("Supplemental class mapping must match gloves-boots-four-class")
            if detection.class_id in (1, 3) and not self._emit_negatives:
                continue
            mapped.append(
                NormalizedDetection(
                    class_id=detection.class_id + 5,
                    class_name=detection.class_name,
                    confidence=detection.confidence,
                    bounding_box=detection.bounding_box,
                )
            )
        provenance = {
            "adapter": "gloves-boots-four-class-v1",
            "emitNegatives": self._emit_negatives,
            "source": [raw.model_artifact_id, raw.model_version, raw.model_sha256],
        }
        digest = hashlib.sha256(
            json.dumps(provenance, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        return DetectionBatch.from_frame(
            frame,
            model_artifact_id="gloves-boots-four-class-supplement",
            model_version="v1",
            model_sha256=digest,
            detections=tuple(mapped),
        )


class Nov26GogglesOnlySupplementDetector:
    """Adapt validated nov26 12-class specialist output strictly to Goggles/NO-Goggles.

    Validates every raw detection against ``NOV26_12_CLASS_MAP`` and forwards only
    ``4: goggles -> 9: Goggles`` and (when ``emit_negatives=True``)
    ``7: no_goggle -> 10: NO-Goggles``. Drops Gloves, Boots, forklift and core classes
    so baseline ownership is preserved verbatim; absence never emits ``NO-Goggles``.
    """

    _POSITIVE_TO_CANONICAL: ClassVar[dict[tuple[int, str], tuple[int, str]]] = {
        (4, "goggles"): (9, "Goggles"),
    }
    _NEGATIVE_TO_CANONICAL: ClassVar[dict[tuple[int, str], tuple[int, str]]] = {
        (7, "no_goggle"): (10, "NO-Goggles"),
    }

    def __init__(self, detector: DetectorProtocol, *, emit_negatives: bool = False) -> None:
        if type(emit_negatives) is not bool:
            raise ValueError("emit_negatives must be an explicit boolean")
        self._detector = detector
        self._emit_negatives = emit_negatives

    @property
    def emits_negatives(self) -> bool:
        return self._emit_negatives

    async def detect(self, frame: FrameEnvelope) -> DetectionBatch:
        batch, _ = await self.detect_with_hand_hints(frame)
        return batch

    async def detect_with_hand_hints(
        self, frame: FrameEnvelope
    ) -> tuple[DetectionBatch, tuple[NormalizedDetection, ...]]:
        raw = await self._detector.detect(frame)
        PersonAnchoredPpeDetector._require_frame(raw, frame)
        expected = dict(NOV26_12_CLASS_MAP)
        mapped_detections: list[NormalizedDetection] = []
        for detection in raw.detections:
            if expected.get(detection.class_id) != detection.class_name:
                raise ValueError("Supplemental class mapping must match nov26-12")
            key = (detection.class_id, detection.class_name)
            mapped = self._POSITIVE_TO_CANONICAL.get(key)
            if mapped is None and self._emit_negatives:
                mapped = self._NEGATIVE_TO_CANONICAL.get(key)
            if mapped is None:
                continue
            canonical_id, canonical_name = mapped
            mapped_detections.append(
                NormalizedDetection(
                    class_id=canonical_id,
                    class_name=canonical_name,
                    confidence=detection.confidence,
                    bounding_box=detection.bounding_box,
                )
            )
        provenance = {
            "adapter": "nov26-goggles-only-v1",
            "emitNegatives": self._emit_negatives,
            "source": [raw.model_artifact_id, raw.model_version, raw.model_sha256],
        }
        digest = hashlib.sha256(
            json.dumps(provenance, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        batch = DetectionBatch.from_frame(
            frame,
            model_artifact_id="nov26-goggles-only-supplement",
            model_version="v1",
            model_sha256=digest,
            detections=tuple(mapped_detections),
        )
        return batch, tuple(d for d in raw.detections if d.class_id in (1, 8))


@dataclass(slots=True)
class _DetailSweep:
    sequence: int = -1
    step: int = -1
    index: int = 0
    side_hint: NormalizedBoundingBox | None = None
    seam_turn: bool = False
    revisits_left: int = 0

    def advance(self, sequence: int, *, paired: bool, unmatched_belt: bool) -> int:
        if self.sequence != sequence:
            self.sequence = sequence
            # One initial revisit and one retry through a transient miss.
            # This schedules crops only. Each hit still needs both scales.
            if not unmatched_belt:
                self.revisits_left = 0
            self.seam_turn = (
                paired
                and unmatched_belt
                and not self.seam_turn
                and (self.step == 9 or self.revisits_left > 0)
            )
            if self.seam_turn:
                self.revisits_left = max(0, self.revisits_left - 1)
            else:
                if self.step == 9:
                    self.index += 1
                self.step = (self.step + 1) % (10 if paired else 4)
        return 10 if self.seam_turn else self.step


class PresentOnlyObjectSupplementDetector:
    """Adapt pinned 3-prompt YOLOE output strictly to positive Mask/Harness/Hook objects.

    Emits ONLY canonical positive object classes ``11: Mask``, ``13: fullbody-Harness``,
    and ``14: Lanyard-Hook`` for preview ``modelObjects`` (``OBJECT_DETECTION_ONLY``).
    Never emits core ``0..4``, ``NO-Mask (12)``, ``MISSING``, wearing compliance, or
    fall-arrest anchorage conclusions.
    """

    _CANONICAL_BY_INDEX: ClassVar[dict[int, tuple[int, str]]] = dict(
        YOLOE_PRESENT_MHH_3_CANONICAL_MAP
    )

    def __init__(
        self,
        detector: DetectorProtocol,
        *,
        prompt_class_map: tuple[tuple[int, str], ...],
        prompt_embedding_sha256: str,
        include_mask: bool = True,
        fall_gear_detail: bool = False,
        paired_hook_detail: bool = False,
        early_hook_detail: bool = False,
    ) -> None:
        if type(include_mask) is not bool:
            raise ValueError("include_mask must be an explicit boolean")
        expected_ids = tuple(sorted(self._CANONICAL_BY_INDEX))
        actual_ids = tuple(sorted(cid for cid, _ in prompt_class_map))
        if actual_ids != expected_ids or any(not name.strip() for _, name in prompt_class_map):
            raise ValueError("present-only prompt_class_map must match exact indices 0, 1, 2")
        if len(prompt_embedding_sha256) != 64 or any(
            ch not in "0123456789abcdef" for ch in prompt_embedding_sha256
        ):
            raise ValueError("prompt_embedding_sha256 must be a 64-character lowercase hex SHA-256")
        self._detector = detector
        self._prompt_class_map = dict(prompt_class_map)
        self._prompt_embedding_sha256 = prompt_embedding_sha256
        self._include_mask = include_mask
        if type(fall_gear_detail) is not bool:
            raise ValueError("fall_gear_detail must be an explicit boolean")
        self._fall_gear_detail = fall_gear_detail
        if type(paired_hook_detail) is not bool or (paired_hook_detail and not fall_gear_detail):
            raise ValueError("paired_hook_detail must be boolean and requires fall_gear_detail")
        if type(early_hook_detail) is not bool or (early_hook_detail and not paired_hook_detail):
            raise ValueError("early_hook_detail requires paired_hook_detail")
        self._early_hook_detail = early_hook_detail
        self._paired_hook_detail = paired_hook_detail
        self._corners: tuple[OrderedDict[tuple[str, UUID], _DetailSweep], ...] = (
            OrderedDict(),
            OrderedDict(),
        )

    async def _detail(self, frame: FrameEnvelope, raw: DetectionBatch) -> list[NormalizedDetection]:
        missing = {1, 2}.difference(d.class_id for d in raw.detections if _eligible_proposal(d))
        w, h = frame.width, frame.height
        if min(w, h) < 4:
            return []
        candidates = []
        paired_belts: list[NormalizedDetection] = []
        hanging_hint: tuple[NormalizedBoundingBox, NormalizedBoundingBox, DetectionBatch] | None = (
            None
        )
        # Rotate on analyzed frames: source sequence numbers can advance by multiples of four.
        key = (frame.stream_id, frame.session_id)
        # DetectionBatch orders by confidence. A score reversal must not
        # repeatedly send both edge passes to the same stationary harness.
        anchors = sorted(
            # A weak belt can guide a side crop. That path independently
            # requires a complete connector straddling the current belt edge.
            (d.bounding_box for d in raw.detections if d.class_id == 1),
            key=lambda b: (b.x1 + b.x2, b.y1 + b.y2, b.x1, b.y1),
        )
        schedule = self._corners[int(preliminary_inference.get())]
        sweep = schedule.pop(key, None) or _DetailSweep()
        # Only the first analyzed frame may prioritize a seam recheck. The
        # normal sweep remains independent for each stream and preview lane.
        if self._early_hook_detail and sweep.sequence < 0:
            sweep.revisits_left = 2
        step = sweep.advance(
            frame.sequence_number,
            paired=self._paired_hook_detail,
            unmatched_belt=len(anchors) == 1 and 2 in missing,
        )
        side_hint = sweep.side_hint
        # A visible harness must not permanently disable the center pass for
        # another worker. Reserve one turn after a sweep of the visible anchors.
        slot = sweep.index % (len(anchors) + 1)
        # One-turn crop hint only. If a different harness disappears between
        # sides, the old ordinal may now refer to the center or another belt.
        # Always crop and verify against current evidence, never a saved box.
        if step == 8:
            side_hint = anchors[slot] if slot < len(anchors) else None
        elif step == 9:
            matches = [
                i
                for i, belt in enumerate(anchors)
                if side_hint is not None and bounding_box_iou(side_hint, belt) >= 0.5
            ]
            slot = matches[0] if len(matches) == 1 else len(anchors)
        elif step != 10:
            # A seam revisit interrupts but does not consume the two edge turns.
            side_hint = None
        center = step in (8, 9) and slot == len(anchors)
        sweep.side_hint = side_hint
        schedule[key] = sweep
        corner = step % 4
        scale = 0.625 if step < 4 else 0.5
        tw, th = round(w * scale), round(h * scale)
        if len(schedule) > 64:
            schedule.popitem(last=False)
        x = w - tw if corner >= 2 else 0
        y = h - th if corner % 2 else 0
        # A small connector can hang outside the belt, crossing the box edge.
        # Keep a single crop per frame, anchored only by this frame's harness.
        if step == 10:
            if len(anchors) != 1 or 2 not in missing:
                return []
            right = anchors[0].x1 + anchors[0].x2 < 1
            x, y = (w - tw if right else 0), (h - th) // 2
        elif center:
            # A small worker on the seam can be split across all four half-tiles.
            scale = 0.625 if step == 8 else 0.375
            tw, th = round(w * scale), round(h * scale)
            x, y = (w - tw) // 2, (h - th) // 2
        elif step >= 8:
            anchor = anchors[slot]
            edge = anchor.x1 if step == 8 else anchor.x2
            level = anchor.y1 + 0.6 * (anchor.y2 - anchor.y1)
            tw, th = round(w * 0.33), round(h * 0.33)
            x = max(0, min(w - tw, round(w * edge - tw / 2)))
            y = max(0, min(h - th, round(h * level - th / 2)))
        # A complete pair elsewhere must not suppress detail on another worker.
        present = [d for d in raw.detections if d.class_id in (1, 2) and _eligible_proposal(d)]
        verified_hooks: list[NormalizedDetection] = []

        async def inspect_tile(x: int, y: int, tw: int, th: int) -> DetectionBatch:
            payload = b"".join(
                frame.payload[start : start + 3 * tw]
                for start in range(3 * (y * w + x), 3 * ((y + th) * w + x), 3 * w)
            )
            tile = frame.model_copy(update={"width": tw, "height": th, "payload": payload})
            batch = await self._detector.detect(tile)
            PersonAnchoredPpeDetector._require_frame(batch, tile)
            if (batch.model_artifact_id, batch.model_version, batch.model_sha256) != (
                raw.model_artifact_id,
                raw.model_version,
                raw.model_sha256,
            ):
                raise ValueError("Detail model changed within a frame")
            return batch

        batch = await inspect_tile(x, y, tw, th)

        def project(b: NormalizedBoundingBox) -> NormalizedBoundingBox:
            return NormalizedBoundingBox(
                x1=(x + tw * b.x1) / w,
                x2=(x + tw * b.x2) / w,
                y1=(y + th * b.y1) / h,
                y2=(y + th * b.y2) / h,
            )

        # A harness elsewhere in the image cannot corroborate a truncated hook.
        # Compare the two passes in source coordinates regardless of detection order.
        def center_evidence(row: NormalizedDetection) -> bool:
            b = row.bounding_box
            return (
                row.confidence >= 0.5
                and min(b.x1 * tw, b.y1 * th, (1 - b.x2) * tw, (1 - b.y2) * th) > 1
            )

        if step == 10:

            def seam_hooks(
                view: DetectionBatch, *, proposal: bool = False
            ) -> list[NormalizedDetection]:
                matches = []
                for row in view.detections:
                    if row.class_id != 2:
                        continue
                    if row.class_name != self._prompt_class_map[2]:
                        raise ValueError("Invalid detail prompt")
                    b = row.bounding_box
                    # A weak small proposal can request a closer look but
                    # cannot itself become a hook observation.
                    tentative = (
                        proposal
                        and self._early_hook_detail
                        and 0.30 <= row.confidence < 0.50
                        and (b.x2 - b.x1) * (b.y2 - b.y1) < 0.125
                        and min(b.x1 * tw, b.y1 * th, (1 - b.x2) * tw, (1 - b.y2) * th) > 1
                    )
                    if not tentative and (not _eligible_proposal(row) or not center_evidence(row)):
                        continue
                    box = project(row.bounding_box)
                    if not _within_harness_reach(box, anchors[0]):
                        continue
                    if not (box.x1 >= anchors[0].x2 or box.x2 <= anchors[0].x1):
                        continue
                    # The two regular half-tiles can both miss a moving
                    # connector just outside the split. Limit added margin
                    # to half its height and at most 5% of source height.
                    margin = max(1 / h, min(0.05, (box.y2 - box.y1) / 2))
                    if box.y1 <= 0.5 + margin and box.y2 >= 0.5 - margin:
                        matches.append(row.model_copy(update={"bounding_box": box}))
                return matches

            primary = seam_hooks(batch)
            if not primary and self._early_hook_detail:
                primary = seam_hooks(batch, proposal=True)
            if len(primary) != 1:
                return []
            tw, th = round(w * 0.33), round(h * 0.33)
            x, y = (w - tw if right else 0), (h - th) // 2
            # Preserve the edge view if it contains the complete connector.
            # The inner third of the half-tile otherwise falls outside the recheck.
            target = primary[0].bounding_box
            if target.x1 * w <= x + 1 or target.x2 * w >= x + tw - 1:
                x = _recheck_origin(w, tw, target.x1, target.x2)
            check = seam_hooks(await inspect_tile(x, y, tw, th))
            if (
                len(check) != 1
                or bounding_box_iou(primary[0].bounding_box, check[0].bounding_box) < 0.75
            ):
                return []
            if sweep.sequence == frame.sequence_number:
                sweep.revisits_left = 2
            return primary if primary[0].confidence >= 0.50 else check

        def cut_at_tile(b: NormalizedBoundingBox) -> bool:
            return (
                (x > 0 and b.x1 * tw <= 1)
                or (y > 0 and b.y1 * th <= 1)
                or (x + tw < w and b.x2 * tw >= tw - 1)
                or (y + th < h and b.y2 * th >= th - 1)
            )

        # A distant connector may straddle the harness edge yet score too
        # low in the side tile. Recenter once, never emit the weak hint.
        if self._early_hook_detail and step in (8, 9) and not center and len(anchors) == 1:
            hints = [row for row in batch.detections if row.class_id == 2]
            if len(hints) == 1 and 0.40 <= hints[0].confidence < 0.50:
                hint = hints[0]
                if hint.class_name != self._prompt_class_map[2]:
                    raise ValueError("Invalid detail prompt")
                target = project(hint.bounding_box)
                margin = 0.2 * (target.x2 - target.x1)
                if (
                    not cut_at_tile(hint.bounding_box)
                    and anchor.y1 <= target.y1 < target.y2 <= anchor.y2
                    and target.x1 + margin <= edge <= target.x2 - margin
                    and max(target.x2 - target.x1, target.y2 - target.y1) <= 0.12
                ):
                    tw, th = round(w * 0.225), round(h * 0.225)
                    x = max(0, min(w - tw, round(((target.x1 + target.x2) * w - tw) / 2)))
                    y = max(0, min(h - th, round(((target.y1 + target.y2) * h - th) / 2)))
                    batch = await inspect_tile(x, y, tw, th)
                    checks = [row for row in batch.detections if row.class_id == 2]
                    if len(checks) != 1:
                        return []
                    confirmed_hook = project(checks[0].bounding_box)
                    if (
                        max(
                            confirmed_hook.x2 - confirmed_hook.x1,
                            confirmed_hook.y2 - confirmed_hook.y1,
                        )
                        > 0.12
                        or bounding_box_iou(target, confirmed_hook) < 0.75
                    ):
                        return []
                    # The normal side pass below independently requires a
                    # complete, strong match crossing this same harness edge.

        # A discarded strap fragment cannot corroborate a nearby hook,
        # including in the weaker single-belt fallback below.
        def usable_tile_belt(row: NormalizedDetection) -> bool:
            return (
                row.class_id == 1
                and row.class_name == self._prompt_class_map[1]
                and (not center or center_evidence(row))
                # Do not let a near-zero corner proposal supply both items.
                and (not self._paired_hook_detail or row.confidence >= 0.25)
                and not (
                    self._paired_hook_detail
                    and row.confidence < 0.5
                    and cut_at_tile(row.bounding_box)
                )
            )

        harnesses = [
            d.bounding_box
            for d in raw.detections
            if d.class_id == 1 and (not self._paired_hook_detail or _supports_hook(d))
        ]
        harnesses.extend(
            project(d.bounding_box)
            for d in batch.detections
            if usable_tile_belt(d) and (not self._paired_hook_detail or _supports_hook(d))
        )
        for d in batch.detections:
            if d.class_id not in (1, 2):
                continue
            if self._prompt_class_map[d.class_id] != d.class_name:
                raise ValueError("Invalid detail prompt")
            if not _eligible_proposal(d):
                continue
            b = d.bounding_box
            box = project(b)
            if center and not center_evidence(d):
                continue
            if step >= 8 and not center:
                if d.class_id != 2 or not center_evidence(d):
                    continue
                if not (anchor.y1 <= box.y1 < box.y2 <= anchor.y2):
                    continue
                margin = 0.2 * (box.x2 - box.x1)
                if not box.x1 + margin <= edge <= box.x2 - margin:
                    continue
                if any(
                    a.class_id == 2 and _overlapping_detail(box, a.bounding_box) for a in present
                ):
                    continue
                verified_hooks.append(d.model_copy(update={"bounding_box": box}))
                continue
            if (
                self._paired_hook_detail
                and d.class_id == 2
                and not any(_overlapping_detail(box, harness) for harness in harnesses)
            ):
                # A distant pair can be visible only in this crop. Require
                # unique local geometry before accepting weaker belt support.
                if center or not center_evidence(d):
                    continue
                local = [
                    belt.bounding_box
                    for belt in batch.detections
                    if usable_tile_belt(belt) and _overlapping_detail(b, belt.bounding_box)
                ]
                if len(local) != 1 or not _within_harness_reach(b, local[0]):
                    continue
            if any(
                other.class_id == d.class_id
                and _overlapping_detail(box, other.bounding_box)
                and not (d.class_id == 2 and _encloses_hook(other.bounding_box, box))
                for other in present
            ):
                continue
            # A crop can cut a strap into a weak harness or a wheel into
            # a hook. Preserve real image edges and complete source boxes.
            if d.class_id == 1 and not usable_tile_belt(d):
                continue
            if (
                d.class_id == 2
                and cut_at_tile(b)
                and not any(
                    hbox.x1 < box.x2 and box.x1 < hbox.x2 and hbox.y1 < box.y2 and box.y1 < hbox.y2
                    for hbox in harnesses
                )
            ):
                continue
            candidates.append(d.model_copy(update={"bounding_box": box}))
        # A hand-held connector can sit outside the harness, on a crop seam.
        # Never emit the fragment. Recheck once on this exact source frame.
        recheck = (center and step == 9) or (
            self._paired_hook_detail and 4 <= step < 8 and bool(anchors)
        )
        if recheck:
            seen = [d.bounding_box for d in (*present, *candidates) if d.class_id == 2]
            fragments = []
            for d in batch.detections:
                if d.class_id != 2 or not _eligible_proposal(d) or center_evidence(d):
                    continue
                fragment = project(d.bounding_box)
                if not any(_overlapping_detail(fragment, b) for b in seen):
                    fragments.append(fragment)
            if fragments:
                tw, th = round(w * 2 / 3), round(h * 2 / 3)
                # Keep one recheck per frame. A fixed center crop loses seam
                # fragments in the outer sixth of the image.
                crop_boxes = fragments + [
                    belt
                    for belt in anchors
                    if any(_within_harness_reach(f, belt) for f in fragments)
                ]
                # Retain the fragment if a large harness cannot fit the crop.
                # Only the current frame supplies corroboration.
                x_boxes = (
                    crop_boxes
                    if (max(b.x2 for b in crop_boxes) - min(b.x1 for b in crop_boxes)) * w <= tw - 2
                    else fragments
                )
                y_boxes = (
                    crop_boxes
                    if (max(b.y2 for b in crop_boxes) - min(b.y1 for b in crop_boxes)) * h <= th - 2
                    else fragments
                )
                x = _recheck_origin(w, tw, min(f.x1 for f in x_boxes), max(f.x2 for f in x_boxes))
                y = _recheck_origin(h, th, min(f.y1 for f in y_boxes), max(f.y2 for f in y_boxes))
                wide = await inspect_tile(x, y, tw, th)
                belts = [
                    d
                    for d in wide.detections
                    if _supports_hook(d) and d.class_name == self._prompt_class_map[1]
                ]
                for d in wide.detections:
                    if (
                        d.class_id != 2
                        or d.class_name != self._prompt_class_map[2]
                        or not _eligible_proposal(d)
                        or not center_evidence(d)
                    ):
                        continue
                    b = d.bounding_box
                    box = project(b)
                    if any(_overlapping_detail(box, existing) for existing in seen):
                        continue
                    if sum(bounding_box_iou(box, f) >= 0.5 for f in fragments) != 1:
                        continue
                    supporting = [
                        belt for belt in belts if _within_harness_reach(b, belt.bounding_box)
                    ]
                    if len(supporting) != 1:
                        continue
                    # Count every plausible belt before rejecting a clipped
                    # one. Removing it earlier could hide an ambiguous pair.
                    support = supporting[0]
                    if support.confidence < 0.5 and cut_at_tile(support.bounding_box):
                        continue
                    if anchors:
                        nearby = [a for a in anchors if _within_harness_reach(box, a)]
                        if (
                            len(nearby) != 1
                            or bounding_box_iou(nearby[0], project(support.bounding_box)) < 0.5
                        ):
                            continue
                    verified_hooks.append(d.model_copy(update={"bounding_box": box}))
            elif self._early_hook_detail and center and not anchors:
                # A clipped center belt is a crop hint only. Recheck the cut
                # axis on the same frame and emit only a complete observation.
                def single_belt(view: DetectionBatch) -> NormalizedDetection | None:
                    belts = [d for d in view.detections if d.class_id == 1]
                    if len(belts) != 1:
                        return None
                    belt = belts[0]
                    if belt.class_name != self._prompt_class_map[1] or not _supports_hook(belt):
                        return None
                    return belt

                proposal = single_belt(batch)
                if proposal is not None and not center_evidence(proposal):
                    b = proposal.bounding_box
                    clipped_x = min(b.x1, 1 - b.x2) * tw <= 1
                    clipped_y = min(b.y1, 1 - b.y2) * th <= 1
                    target = project(b)
                    tw, th = round(w * 0.5), round(h * 0.5)
                    x, y = (w - tw) // 2, (h - th) // 2
                    if clipped_x:
                        x = max(0, min(w - tw, round((target.x1 + target.x2) * w / 2 - tw / 2)))
                    if clipped_y:
                        y = max(0, min(h - th, round((target.y1 + target.y2) * h / 2 - th / 2)))
                    support = single_belt(await inspect_tile(x, y, tw, th))
                    if support is not None:
                        b = support.bounding_box
                        complete = min(b.x1 * tw, b.y1 * th, (1 - b.x2) * tw, (1 - b.y2) * th) > 1
                        confirmed = project(b)
                        clipped = clipped_x or clipped_y
                        if complete and bounding_box_iou(target, confirmed) >= (
                            0.85 if clipped else 0.75
                        ):
                            paired_belts.append(
                                proposal.model_copy(
                                    update={
                                        "bounding_box": confirmed if clipped else target,
                                        "confidence": min(proposal.confidence, support.confidence),
                                    }
                                )
                            )
        # A single weak harness split at a quadrant seam can guide a closer
        # view. Never use this fragment to corroborate a hook.
        elif self._early_hook_detail and 4 <= step < 8 and not anchors and not candidates:
            belts = [row for row in batch.detections if row.class_id == 1]
            if (
                len(belts) == 1
                and 0.30 <= belts[0].confidence < 0.50
                and cut_at_tile(belts[0].bounding_box)
            ):
                fragment_box = belts[0].bounding_box
                hint = project(fragment_box)
                # A partial box can end just inside the seam due to detector
                # rounding. Snap only the matching bounds, never the output.
                seam = NormalizedBoundingBox(
                    x1=x / w if fragment_box.x1 * tw <= 1.5 else hint.x1,
                    y1=y / h if fragment_box.y1 * th <= 1.5 else hint.y1,
                    x2=(x + tw) / w if (1 - fragment_box.x2) * tw <= 1.5 else hint.x2,
                    y2=(y + th) / h if (1 - fragment_box.y2) * th <= 1.5 else hint.y2,
                )
                tw, th = round(w * 0.33), round(h * 0.33)
                x = max(0, min(w - tw, round(w * (hint.x1 + hint.x2) / 2 - tw / 2)))
                level = hint.y1 + 0.6 * (hint.y2 - hint.y1)
                y = max(0, min(h - th, round(h * level - th / 2)))
                check = await inspect_tile(x, y, tw, th)
                matches = [row for row in check.detections if row.class_id == 1]
                if len(matches) == 1 and center_evidence(matches[0]):
                    confirmed = project(matches[0].bounding_box)
                    if _overlapping_detail(seam, confirmed):
                        paired_belts.append(
                            matches[0].model_copy(update={"bounding_box": confirmed})
                        )
                        hanging_hint = (confirmed, hint, check)
        if hanging_hint is not None:
            belt, hint, check = hanging_hint
            # A connector hanging just below a small harness may
            # be outside its crop. Only the complete harness can
            # initiate one final close-up on this source frame.
            bw = belt.x2 - belt.x1
            bh = belt.y2 - belt.y1
            if (
                2 in missing
                and not any(d.class_id == 2 for d in (*batch.detections, *check.detections))
                and min(bw, bh) >= 0.04
                and max(bw, bh) <= 0.16
                and min(w, h) >= 320
            ):
                left = belt.x1 + belt.x2 > hint.x1 + hint.x2
                edge = belt.x1 if left else belt.x2
                cx = edge + (-0.25 if left else 0.25) * bw
                cy = belt.y2 + 0.5 * bh
                tw, th = round(w * 0.275), round(h * 0.275)
                x = max(0, min(w - tw, round(w * cx - tw / 2)))
                y = max(0, min(h - th, round(h * cy - th / 2)))
                close = await inspect_tile(x, y, tw, th)
                items = [d for d in close.detections if d.class_id == 2]
                if len(items) == 1 and center_evidence(items[0]):
                    hook = project(items[0].bounding_box)
                    if (
                        hook.x1 < edge < hook.x2
                        and hook.x2 - hook.x1 <= bw
                        and hook.y2 - hook.y1 <= 0.75 * bh
                        and belt.y2 <= (hook.y1 + hook.y2) / 2 <= cy
                        and hook.y1 <= belt.y2 + 0.1 * bh
                    ):
                        verified_hooks.append(items[0].model_copy(update={"bounding_box": hook}))
        # A second instance of an already seen class needs a local pair.
        # Do not promote an isolated wheel or a loose strap in another crop.
        context = [*present, *candidates]
        candidates = [
            d
            for d in candidates
            if d.class_id in missing
            or any(
                other.class_id != d.class_id
                and _overlapping_detail(d.bounding_box, other.bounding_box)
                for other in context
            )
        ]
        # Side and seam passes already established local support. A connector
        # held beside the belt need not physically overlap its bounding box.
        candidates.extend(verified_hooks)
        candidates.extend(paired_belts)
        # Suppress enclosing tether boxes before confidence ordering can
        # discard the smaller hook. Only eligible, projected hooks count.
        hooks = [row.bounding_box for row in candidates if row.class_id == 2]
        kept: list[NormalizedDetection] = []
        for d in sorted(candidates, key=lambda row: -row.confidence):
            if d.class_id == 2 and any(_encloses_hook(d.bounding_box, inner) for inner in hooks):
                continue
            if not any(
                k.class_id == d.class_id and _overlapping_detail(d.bounding_box, k.bounding_box)
                for k in kept
            ):
                kept.append(d)
            if len(kept) + len(raw.detections) >= 1024:
                break
        return kept

    @property
    def includes_mask(self) -> bool:
        return self._include_mask

    async def detect(self, frame: FrameEnvelope) -> DetectionBatch:
        raw = await self._detector.detect(frame)
        PersonAnchoredPpeDetector._require_frame(raw, frame)
        mapped_detections: list[NormalizedDetection] = []
        deferred: list[NormalizedDetection] = []
        if self._early_hook_detail:
            # A loose eyewear-shaped proposal must not suppress the seam pass.
            belts = [d.bounding_box for d in raw.detections if _supports_hook(d)]
            retained = []
            for d in raw.detections:
                if (
                    d.class_id == 2
                    and d.class_name == self._prompt_class_map[2]
                    and not any(
                        _overlapping_detail(d.bounding_box, belt)
                        or _within_harness_reach(d.bounding_box, belt)
                        for belt in belts
                    )
                ):
                    deferred.append(d)
                else:
                    retained.append(d)
            raw = raw.model_copy(update={"detections": tuple(retained)})
        detail = (
            await self._detail(frame, raw)
            if self._fall_gear_detail and len(raw.detections) < 1024
            else []
        )
        if deferred:
            strong = [d.bounding_box for d in detail if d.class_id == 1 and d.confidence >= 0.5]
            for d in deferred:
                if len(raw.detections) + len(detail) >= 1024:
                    break
                if any(
                    _overlapping_detail(d.bounding_box, b)
                    or _within_harness_reach(d.bounding_box, b)
                    for b in strong
                ) and not any(
                    r.class_id == 2 and _overlapping_detail(d.bounding_box, r.bounding_box)
                    for r in detail
                ):
                    detail.append(d)
        proposals = (*raw.detections, *detail)
        harnesses = [d.bounding_box for d in proposals if _supports_hook(d)]
        for detection in proposals:
            expected_prompt = self._prompt_class_map.get(detection.class_id)
            canonical = self._CANONICAL_BY_INDEX.get(detection.class_id)
            if (
                expected_prompt is None
                or canonical is None
                or detection.class_name != expected_prompt
            ):
                raise ValueError(
                    "Supplemental class mapping must match pinned present-only taxonomy"
                )
            canonical_id, canonical_name = canonical
            if self._fall_gear_detail and not _eligible_proposal(detection):
                continue
            if self._paired_hook_detail and canonical_id == 14:
                b = detection.bounding_box
                margin = min(
                    b.x1 * frame.width,
                    b.y1 * frame.height,
                    (1 - b.x2) * frame.width,
                    (1 - b.y2) * frame.height,
                )
                if margin <= 1 and not any(_overlapping_detail(b, h) for h in harnesses):
                    continue
            if canonical_id == 11 and not self._include_mask:
                continue
            mapped_detections.append(
                NormalizedDetection(
                    class_id=canonical_id,
                    class_name=canonical_name,
                    confidence=detection.confidence,
                    bounding_box=detection.bounding_box,
                )
            )
        provenance: dict[str, object] = {
            "adapter": "yoloe-present-mhh-3-v1",
            "promptClassMap": [
                [cid, self._prompt_class_map[cid]] for cid in sorted(self._prompt_class_map)
            ],
            "promptEmbeddingSha256": self._prompt_embedding_sha256,
            "source": [raw.model_artifact_id, raw.model_version, raw.model_sha256],
        }
        if self._fall_gear_detail:
            if self._early_hook_detail:
                provenance["earlyHookDetail"] = "corner-hanging-275-v23"
            provenance["fallGearDetail"] = (
                "paired-corners-625-500-sides-330-center-625-375-seam-v19"
                if self._paired_hook_detail
                else "rotating-corner-625-v8"
            )
            # A hook plus its tether may enclose a second, tighter box on the hook.
            hooks = [row.bounding_box for row in mapped_detections if row.class_id == 14]
            mapped_detections = [
                row
                for row in mapped_detections
                if row.class_id != 14
                or not any(_encloses_hook(row.bounding_box, inner) for inner in hooks)
            ]
        if not self._include_mask:
            provenance["includeMask"] = False
        digest = hashlib.sha256(
            json.dumps(provenance, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        return DetectionBatch.from_frame(
            frame,
            model_artifact_id="present-only-object-supplement",
            model_version="v1",
            model_sha256=digest,
            detections=tuple(mapped_detections),
        )


class Unified15MaskOnlySupplementDetector:
    """Map an explicitly selected source taxonomy to Mask (11) and NO-Mask (12).

    Defaults to validated unified-15, dropping all non-Mask classes. The explicit
    ``mask-two-class`` profile maps source 0/1 to canonical 11/12 and rejects other
    labels. Neither profile changes the core detector or qualifies a checkpoint.
    """

    _MASK_CLASS_IDS: ClassVar[frozenset[int]] = frozenset(
        class_id for class_id, _name in MASK_ONLY_SUPPLEMENT_CLASSES
    )

    def __init__(
        self, detector: DetectorProtocol, *, profile: MaskSupplementProfile = "unified15-mask-only"
    ) -> None:
        if profile not in MASK_SUPPLEMENT_PROFILES:
            raise ValueError("unsupported mask supplement PPE profile")
        self._detector = detector
        self._profile = profile

    async def detect(self, frame: FrameEnvelope) -> DetectionBatch:
        raw = await self._detector.detect(frame)
        PersonAnchoredPpeDetector._require_frame(raw, frame)
        two_class = self._profile == "mask-two-class"
        expected = dict(MASK_TWO_CLASS_MAP if two_class else UNIFIED_PPE_15_PROFILE.class_map)
        filtered: list[NormalizedDetection] = []
        for detection in raw.detections:
            if expected.get(detection.class_id) != detection.class_name:
                raise ValueError(
                    "Mask supplement class mapping must match "
                    + ("mask-two-class" if two_class else "unified-ppe-15")
                )
            if two_class:
                filtered.append(
                    NormalizedDetection(
                        class_id=11 + detection.class_id,
                        class_name=detection.class_name,
                        confidence=detection.confidence,
                        bounding_box=detection.bounding_box,
                    )
                )
            elif detection.class_id in self._MASK_CLASS_IDS:
                filtered.append(detection)
        provenance = {
            "adapter": self._profile + "-v1",
            "source": [raw.model_artifact_id, raw.model_version, raw.model_sha256],
        }
        digest = hashlib.sha256(
            json.dumps(provenance, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        return DetectionBatch.from_frame(
            frame,
            model_artifact_id=self._profile + "-supplement",
            model_version="v1",
            model_sha256=digest,
            detections=tuple(filtered),
        )


def _refine_hands(rows: list[NormalizedDetection], hints: tuple[NormalizedDetection, ...]) -> None:
    """Use same-frame Nov26 geometry only. The primary model owns presence and score."""
    hands = [(i, d) for i, d in enumerate(rows) if d.class_id in (5, 6)]
    for i, hand in hands:
        matches = [h for h in hints if bounding_box_iou(hand.bounding_box, h.bounding_box) >= 0.55]
        if len(matches) != 1:
            continue
        hint = matches[0]
        if hint.class_id != (1 if hand.class_id == 5 else 8):
            continue
        if any(
            j != i
            and (
                bounding_box_iou(other.bounding_box, hint.bounding_box) >= 0.55
                or _same_small_object(other.bounding_box, hand.bounding_box)
            )
            for j, other in hands
        ):
            continue
        weight = hand.confidence + hint.confidence
        if weight:
            coords = {
                axis: min(
                    1.0,
                    (
                        getattr(hand.bounding_box, axis) * hand.confidence
                        + getattr(hint.bounding_box, axis) * hint.confidence
                    )
                    / weight,
                )
                for axis in ("x1", "y1", "x2", "y2")
            }
            rows[i] = hand.model_copy(update={"bounding_box": NormalizedBoundingBox(**coords)})


class CompositeSupplementalDetector:
    """Combine multiple disjoint non-core supplemental detectors for SupplementalPpeDetector.

    Preserves core ``0..4`` isolation by rejecting any core class ``< 5`` or overlapping
    canonical class IDs across child supplements.
    """

    def __init__(
        self, supplements: tuple[DetectorProtocol, ...], *, refine_hands: bool = False
    ) -> None:
        if not supplements:
            raise ValueError("CompositeSupplementalDetector requires at least one supplement")
        if type(refine_hands) is not bool or (
            refine_hands
            and sum(isinstance(s, Nov26GogglesOnlySupplementDetector) for s in supplements) != 1
        ):
            raise ValueError("Hand refinement requires one Nov26 goggles specialist")
        self._refine_hands = refine_hands
        self._supplements = tuple(supplements)
        self._has_fall_gear = any(
            isinstance(s, PresentOnlyObjectSupplementDetector) for s in supplements
        )

    async def detect(self, frame: FrameEnvelope) -> DetectionBatch:
        unified_classes = dict(UNIFIED_PPE_15_PROFILE.class_map)
        merged: list[NormalizedDetection] = []
        provenance_sources: list[list[str]] = []
        claimed_classes: set[int] = set()
        hints: tuple[NormalizedDetection, ...] = ()
        for supplement in self._supplements:
            if self._refine_hands and isinstance(supplement, Nov26GogglesOnlySupplementDetector):
                batch, hints = await supplement.detect_with_hand_hints(frame)
            else:
                batch = await supplement.detect(frame)
            PersonAnchoredPpeDetector._require_frame(batch, frame)
            batch_classes: set[int] = set()
            for detection in batch.detections:
                if detection.class_id < 5:
                    raise ValueError(
                        "Composite supplemental detectors must emit non-core classes (>= 5) only"
                    )
                if unified_classes.get(detection.class_id) != detection.class_name:
                    raise ValueError("Supplemental class mapping must match unified-ppe-15")
                if detection.class_id in claimed_classes:
                    raise ValueError(
                        "Composite supplemental detectors have overlapping class ID "
                        f"{detection.class_id}"
                    )
                batch_classes.add(detection.class_id)
                merged.append(detection)
            claimed_classes.update(batch_classes)
            provenance_sources.append(
                [batch.model_artifact_id, batch.model_version, batch.model_sha256]
            )
        if self._refine_hands:
            _refine_hands(merged, hints)
        provenance = {
            "composition": "composite-hand-iou55-v1"
            if self._refine_hands
            else "composite-supplemental-ppe-v1",
            "supplements": provenance_sources,
        }
        if self._has_fall_gear:
            # Resolve conflicting class proposals before either tracking or
            # preview. Never infer a missing hook from conflicting evidence.
            provenance["hookExclusion"] = "same-object-goggles-iou50-center125-v1"
            eyewear = [row.bounding_box for row in merged if row.class_id == 9]
            if eyewear:
                merged = [
                    row
                    for row in merged
                    if row.class_id != 14
                    or not any(_same_small_object(row.bounding_box, box) for box in eyewear)
                ]
        digest = hashlib.sha256(
            json.dumps(provenance, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        return DetectionBatch.from_frame(
            frame,
            model_artifact_id="composite-supplemental-ppe",
            model_version="v1",
            model_sha256=digest,
            detections=tuple(merged),
        )


__all__ = [
    "CompositeSupplementalDetector",
    "Nov26GogglesOnlySupplementDetector",
    "Nov26SupplementDetector",
    "GlovesBootsSupplementDetector",
    "PersonAnchoredPpeDetector",
    "PresentOnlyObjectSupplementDetector",
    "SupplementalPpeDetector",
    "Unified15MaskOnlySupplementDetector",
]


def _overlapping_detail(a: NormalizedBoundingBox, b: NormalizedBoundingBox) -> bool:
    # A tile can truncate one copy of the same object.
    overlap = max(0, min(a.x2, b.x2) - max(a.x1, b.x1)) * max(0, min(a.y2, b.y2) - max(a.y1, b.y1))
    return overlap >= 0.5 * min((a.x2 - a.x1) * (a.y2 - a.y1), (b.x2 - b.x1) * (b.y2 - b.y1))


def _within_harness_reach(hook: NormalizedBoundingBox, belt: NormalizedBoundingBox) -> bool:
    # Only support compact objects alongside the torso, never above it (eyewear).
    height = belt.y2 - belt.y1
    width = belt.x2 - belt.x1
    return (
        belt.y1 <= hook.y1 < hook.y2 <= belt.y2
        and hook.y2 - hook.y1 <= height * 0.5
        and hook.x2 - hook.x1 <= width
        and max(belt.x1 - hook.x2, hook.x1 - belt.x2) <= height
    )


def _recheck_origin(size: int, span: int, lo: float, hi: float) -> int:
    center = (size - span) // 2
    if center + 1 < lo * size and hi * size < center + span - 1:
        return center
    return max(0, min(size - span, round(((lo + hi) * size - span) / 2)))


def _supports_hook(detection: NormalizedDetection) -> bool:
    # Overlap alone with a weak belt is insufficient to corroborate a hook.
    return detection.class_id == 1 and detection.confidence >= 0.40


def _eligible_proposal(detection: NormalizedDetection) -> bool:
    if detection.class_id != 2:
        return True
    # Large lookalikes (wheels, rope coils) can score highly even on the full image.
    box = detection.bounding_box
    area = (box.x2 - box.x1) * (box.y2 - box.y1)
    return detection.confidence >= (0.90 if area >= 0.125 else 0.50)


def _encloses_hook(outer: NormalizedBoundingBox, inner: NormalizedBoundingBox) -> bool:
    area = (inner.x2 - inner.x1) * (inner.y2 - inner.y1)
    if (outer.x2 - outer.x1) * (outer.y2 - outer.y1) < 2 * area:
        return False
    overlap = max(0, min(outer.x2, inner.x2) - max(outer.x1, inner.x1)) * max(
        0, min(outer.y2, inner.y2) - max(outer.y1, inner.y1)
    )
    return overlap >= 0.95 * area
