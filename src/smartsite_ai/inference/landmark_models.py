"""Same-frame landmark values shared by inference and PPE geometry."""

from dataclasses import dataclass
from math import isfinite

from smartsite_ai.inference.models import NormalizedBoundingBox

OwnerBoxKey = tuple[float, float, float, float]


def owner_box_key(box: NormalizedBoundingBox) -> OwnerBoxKey:
    """Return a stable hashable key for a normalized owner bounding box."""

    return (box.x1, box.y1, box.x2, box.y2)


@dataclass(frozen=True, slots=True)
class FaceEyeMouthLandmarks:
    """Normalized same-frame face and five-point landmark geometry."""

    face_box: NormalizedBoundingBox
    eye_mid: tuple[float, float]
    nose: tuple[float, float]
    mouth_mid: tuple[float, float]
    eye_span: float
    score: float
    # Signed image-space change in y from the leftmost eye to the rightmost.
    eye_rise: float = 0.0

    def __post_init__(self) -> None:
        for point in (self.eye_mid, self.nose, self.mouth_mid):
            if len(point) != 2:
                raise ValueError("landmark point must contain 2 coordinates")
            x, y = point
            if not (isfinite(x) and isfinite(y) and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError("landmark coordinates must be finite and within [0, 1]")
        if not (isfinite(self.eye_span) and 0.0 <= self.eye_span <= 1.0):
            raise ValueError("eye_span must be finite and within [0, 1]")
        if (
            not isfinite(self.eye_rise)
            or abs(self.eye_rise) / 2 > min(self.eye_mid[1], 1 - self.eye_mid[1]) + 1e-12
        ):
            raise ValueError("eye endpoints must be finite and inside the image")
        if not (isfinite(self.score) and 0.0 < self.score <= 1.0):
            raise ValueError("landmark score must be finite and in (0, 1]")
