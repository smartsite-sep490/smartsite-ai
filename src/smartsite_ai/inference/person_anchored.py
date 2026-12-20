"""Explicit two-artifact composition: person localization separate from PPE objects."""

import hashlib
import json
from collections import OrderedDict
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
from smartsite_ai.inference.protocol import DetectorProtocol
from smartsite_ai.ingestion.envelope import FrameEnvelope


def _nested_edge_duplicate(weak: NormalizedDetection, strong: NormalizedDetection) -> bool:
    """Same clipped head/shoulders, but a weak alternative extends over a seat."""
    a, b = weak.bounding_box, strong.bounding_box
    if weak.confidence >= 0.5 or strong.confidence - weak.confidence < 0.075:
        return False
    left = max(a.x1, b.x1) <= 0.005
    right = min(a.x2, b.x2) >= 0.995
    width = min(a.x2 - a.x1, b.x2 - b.x1)
    height = min(a.y2 - a.y1, b.y2 - b.y1)
    return (
        left != right
        and abs(a.x1 - b.x1) <= width * 0.08
        and abs(a.x2 - b.x2) <= width * 0.08
        and abs(a.y1 - b.y1) <= height * 0.06
        and height * 0.15 <= abs(a.y2 - b.y2) <= height * 1.1
    )


def _needs_detail(frame: FrameEnvelope, person: NormalizedDetection) -> bool:
    box = person.bounding_box
    w = (box.x2 - box.x1) * frame.width
    h = (box.y2 - box.y1) * frame.height
    return (
        person.confidence < 0.5
        and min(w, h) >= 24  # Smaller crops lost distant people in the local replay.
        and max(w, h) <= min(frame.width, frame.height) * 0.12
        and 0.72 * h <= w <= 1.35 * h
        and min(box.x1, box.y1, 1 - box.x2, 1 - box.y2) > 0.01
    )


async def _confirmed_in_detail(
    frame: FrameEnvelope, person: NormalizedDetection, detector: DetectorProtocol
) -> bool:
    # Re-run the same model at a larger relative scale. Never use crop coordinates
    # for tracking or mix new objects from the crop into the full-frame batch.
    b = person.bounding_box
    w, h = frame.width, frame.height
    cx, cy = (b.x1 + b.x2) * w / 2, (b.y1 + b.y2) * h / 2
    bw, bh = (b.x2 - b.x1) * w, (b.y2 - b.y1) * h
    size = round(4 * max(bw, bh))
    x = min(max(0, round(cx - size / 2)), w - size)
    y = min(max(0, round(cy - size / 2)), h - size)
    data = b"".join(
        frame.payload[(row * w + x) * 3 : (row * w + x + size) * 3] for row in range(y, y + size)
    )
    crop = frame.model_copy(update=dict(width=size, height=size, payload=data))
    detail = await detector.detect(crop)
    PersonAnchoredPpeDetector._require_frame(detail, crop)
    for other in detail.detections:
        if other.class_name.casefold() != "person":
            continue
        r = other.bounding_box
        if (
            abs(x + size * (r.x1 + r.x2) / 2 - cx) <= bw * 0.5
            and abs(y + size * (r.y1 + r.y2) / 2 - cy) <= bh * 0.5
            and 0.4 * bw <= size * (r.x2 - r.x1) <= 2 * bw
            and 0.4 * bh <= size * (r.y2 - r.y1) <= 2 * bh
        ):
            return True
    return False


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
        accepted: list[NormalizedDetection] = []
        detail_used = False
        for candidate in persons.detections:
            if candidate.class_name.casefold() != "person":
                continue
            if any(_nested_edge_duplicate(candidate, strong) for strong in accepted):
                continue
            # Bound work per frame. Keep unexamined candidates in crowded scenes.
            if not detail_used and _needs_detail(frame, candidate):
                detail_used = True
                if not await _confirmed_in_detail(frame, candidate, self._persons):
                    continue
            accepted.append(candidate)
        provenance = {
            "composition": "person-anchored-ppe-v1",
            "personPostprocess": "edge-and-detail-v1",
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
                *accepted,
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
        provenance = {
            "composition": "legacy5-with-unified15-noncore-v1",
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
            detections=(
                *core.detections,
                *(d for d in supplement.detections if d.class_id >= 5),
            ),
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
        return DetectionBatch.from_frame(
            frame,
            model_artifact_id="nov26-goggles-only-supplement",
            model_version="v1",
            model_sha256=digest,
            detections=tuple(mapped_detections),
        )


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
        self._corners: OrderedDict[tuple[str, UUID], tuple[int, int]] = OrderedDict()

    async def _detail(self, frame: FrameEnvelope, raw: DetectionBatch) -> list[NormalizedDetection]:
        missing = {1, 2}.difference(d.class_id for d in raw.detections if _eligible_proposal(d))
        w, h = frame.width, frame.height
        if not missing or min(w, h) < 4:
            return []
        tw, th = round(w * 0.625), round(h * 0.625)
        candidates = []
        # Rotate on analyzed frames: source sequence numbers can advance by multiples of four.
        key = (frame.stream_id, frame.session_id)
        previous, corner = self._corners.pop(key, (-1, -1))
        if previous != frame.sequence_number:
            corner = (corner + 1) % 4
        self._corners[key] = (frame.sequence_number, corner)
        if len(self._corners) > 64:
            self._corners.popitem(last=False)
        x = w - tw if corner >= 2 else 0
        y = h - th if corner % 2 else 0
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
        has_harness = 1 not in missing or any(d.class_id == 1 for d in batch.detections)
        for d in batch.detections:
            if d.class_id not in missing:
                continue
            if self._prompt_class_map[d.class_id] != d.class_name:
                raise ValueError("Invalid detail prompt")
            if not _eligible_proposal(d):
                continue
            b = d.bounding_box
            # A tile can cut a wheel into a hook shape. Only guard artificial edges.
            if (
                d.class_id == 2
                and not has_harness
                and (
                    (x > 0 and b.x1 * tw <= 1)
                    or (y > 0 and b.y1 * th <= 1)
                    or (x + tw < w and b.x2 * tw >= tw - 1)
                    or (y + th < h and b.y2 * th >= th - 1)
                )
            ):
                continue
            box = NormalizedBoundingBox(
                x1=(x + tw * b.x1) / w,
                x2=(x + tw * b.x2) / w,
                y1=(y + th * b.y1) / h,
                y2=(y + th * b.y2) / h,
            )
            candidates.append(d.model_copy(update={"bounding_box": box}))
        kept: list[NormalizedDetection] = []
        for d in sorted(candidates, key=lambda row: -row.confidence):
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
        detail = (
            await self._detail(frame, raw)
            if self._fall_gear_detail and len(raw.detections) < 1024
            else []
        )
        for detection in (*raw.detections, *detail):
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
            provenance["fallGearDetail"] = "rotating-corner-625-v4"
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


class CompositeSupplementalDetector:
    """Combine multiple disjoint non-core supplemental detectors for SupplementalPpeDetector.

    Preserves core ``0..4`` isolation by rejecting any core class ``< 5`` or overlapping
    canonical class IDs across child supplements.
    """

    def __init__(self, supplements: tuple[DetectorProtocol, ...]) -> None:
        if not supplements:
            raise ValueError("CompositeSupplementalDetector requires at least one supplement")
        self._supplements = tuple(supplements)

    async def detect(self, frame: FrameEnvelope) -> DetectionBatch:
        unified_classes = dict(UNIFIED_PPE_15_PROFILE.class_map)
        merged: list[NormalizedDetection] = []
        provenance_sources: list[list[str]] = []
        claimed_classes: set[int] = set()
        for supplement in self._supplements:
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
        provenance = {
            "composition": "composite-supplemental-ppe-v1",
            "supplements": provenance_sources,
        }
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
