"""Provider-neutral async detector and optional localization protocols."""

from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from typing import Protocol, runtime_checkable

from smartsite_ai.inference.landmark_models import FaceEyeMouthLandmarks, OwnerBoxKey
from smartsite_ai.inference.models import DetectionBatch, NormalizedBoundingBox
from smartsite_ai.ingestion.envelope import FrameEnvelope

# A preview may share the same detector instance but must not consume the
# durable crop schedule. Propagates through composed async detector calls.
preliminary_inference = ContextVar("preliminary_inference", default=False)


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
    ) -> Mapping[OwnerBoxKey, FaceEyeMouthLandmarks]:
        """Return validated same-frame landmarks keyed by owner bounding box."""
        ...

    def close(self) -> None:
        """Release underlying extractor state idempotently."""
        ...
