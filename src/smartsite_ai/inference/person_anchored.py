"""Explicit two-artifact composition: person localization separate from PPE objects."""

import hashlib
import json
from typing import ClassVar

from smartsite_ai.inference.models import DetectionBatch, NormalizedDetection
from smartsite_ai.inference.ppe_profiles import (
    LEGACY_PPE_5_PROFILE,
    NOV26_12_CLASS_MAP,
    UNIFIED_PPE_15_PROFILE,
)
from smartsite_ai.inference.protocol import DetectorProtocol
from smartsite_ai.ingestion.envelope import FrameEnvelope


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
            "adapter": "nov26-supplement-gbg-v1",
            "emitNegatives": self._emit_negatives,
            "source": [raw.model_artifact_id, raw.model_version, raw.model_sha256],
        }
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


__all__ = [
    "Nov26SupplementDetector",
    "PersonAnchoredPpeDetector",
    "SupplementalPpeDetector",
]
