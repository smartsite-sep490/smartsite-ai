"""Provider-neutral async detector and optional localization protocols."""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from smartsite_ai.inference.models import DetectionBatch, NormalizedBoundingBox
from smartsite_ai.ingestion.envelope import FrameEnvelope

if TYPE_CHECKING:
    from smartsite_ai.pipelines._geometry import FaceEyeMouthLandmarks, OwnerBoxKey


@runtime_checkable
class DetectorProtocol(Protocol):
    """Consume an immutable frame and return normalized detections."""

    async def detect(self, frame: FrameEnvelope) -> DetectionBatch:
        """Detect objects in one frame without provider-specific semantics."""
        ...


@runtime_checkable
class EyeLandmarkExtractorProtocol(Protocol):
    """Consume one frame and owner boxes to extract same-frame eye/nose/mouth landmarks."""

    def extract_eye_landmarks(
        self, frame: FrameEnvelope, owner_boxes: Sequence[NormalizedBoundingBox]
    ) -> Mapping["OwnerBoxKey", "FaceEyeMouthLandmarks"]:
        """Return validated same-frame landmarks keyed by owner bounding box."""
        ...

    def close(self) -> None:
        """Release underlying extractor state idempotently."""
        ...
