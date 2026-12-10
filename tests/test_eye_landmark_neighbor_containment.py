"""Nearby person boxes must not lend a face outside the requested owner."""

from smartsite_ai.inference.models import NormalizedBoundingBox
from smartsite_ai.pipelines._geometry import (
    FaceEyeMouthLandmarks,
    lookup_face_landmarks,
    owner_box_key,
)


def test_high_iou_neighbor_face_outside_requested_person_is_not_borrowed() -> None:
    requested = NormalizedBoundingBox(x1=0.0, y1=0.0, x2=0.8, y2=1.0)
    neighbor = NormalizedBoundingBox(x1=0.02, y1=0.0, x2=0.82, y2=1.0)
    face = FaceEyeMouthLandmarks(
        face_box=NormalizedBoundingBox(x1=0.80, y1=0.1, x2=0.82, y2=0.3),
        eye_mid=(0.81, 0.16),
        nose=(0.81, 0.20),
        mouth_mid=(0.81, 0.25),
        eye_span=0.01,
        score=0.95,
    )
    landmarks = {owner_box_key(neighbor): face}

    assert lookup_face_landmarks(landmarks, neighbor) is face
    assert lookup_face_landmarks(landmarks, requested) is None
