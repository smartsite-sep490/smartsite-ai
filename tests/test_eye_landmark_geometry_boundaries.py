"""Independent geometry checks across source sizes and nearby person boxes."""

import pytest

from smartsite_ai.inference.models import NormalizedBoundingBox
from smartsite_ai.pipelines._geometry import (
    FaceEyeMouthLandmarks,
    fits_goggles_face_landmarks,
    lookup_face_landmarks,
    owner_box_key,
)


def _face() -> FaceEyeMouthLandmarks:
    return FaceEyeMouthLandmarks(
        face_box=NormalizedBoundingBox(x1=0.4, y1=0.1, x2=0.6, y2=0.3),
        eye_mid=(0.5, 0.16),
        nose=(0.5, 0.2),
        mouth_mid=(0.5, 0.25),
        eye_span=0.08,
        score=0.95,
    )


@pytest.mark.parametrize(
    "dimensions", [(120, 80), (640, 480), (1920, 1080), (1080, 1920), (3840, 2160)]
)
def test_eye_and_mouth_decisions_survive_source_pixel_rounding(
    dimensions: tuple[int, int],
) -> None:
    width, height = dimensions

    def point(x: float, y: float) -> tuple[float, float]:
        return round(x * width) / width, round(y * height) / height

    def box(bounds: tuple[float, float, float, float]) -> NormalizedBoundingBox:
        x1, y1 = point(bounds[0], bounds[1])
        x2, y2 = point(bounds[2], bounds[3])
        return NormalizedBoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)

    face = FaceEyeMouthLandmarks(
        face_box=box((0.4, 0.1, 0.6, 0.3)),
        eye_mid=point(0.5, 0.16),
        nose=point(0.5, 0.2),
        mouth_mid=point(0.5, 0.25),
        eye_span=round(0.08 * width) / width,
        score=0.95,
    )
    assert fits_goggles_face_landmarks(face, box((0.44, 0.14, 0.56, 0.18)))
    assert not fits_goggles_face_landmarks(face, box((0.44, 0.23, 0.56, 0.27)))


def test_owner_rounding_recovers_one_match_but_never_chooses_between_two_people() -> None:
    owner = NormalizedBoundingBox(x1=0.3, y1=0.05, x2=0.7, y2=0.9)
    jittered = NormalizedBoundingBox(x1=0.300001, y1=0.050001, x2=0.700001, y2=0.900001)
    second = NormalizedBoundingBox(x1=0.300002, y1=0.050002, x2=0.700002, y2=0.900002)
    face = _face()
    assert lookup_face_landmarks({owner_box_key(jittered): face}, owner) is face
    assert (
        lookup_face_landmarks(
            {owner_box_key(jittered): face, owner_box_key(second): _face()}, owner
        )
        is None
    )


def test_distant_person_does_not_borrow_another_person_face_landmarks() -> None:
    owner = NormalizedBoundingBox(x1=0.05, y1=0.05, x2=0.25, y2=0.9)
    other = NormalizedBoundingBox(x1=0.6, y1=0.05, x2=0.9, y2=0.9)
    assert lookup_face_landmarks({owner_box_key(other): _face()}, owner) is None


def test_eye_center_does_not_validate_a_box_spanning_more_than_two_faces() -> None:
    face = _face()
    # Reproduced failure shape: width 2.15 * face width, height 1.23 * face height.
    # A plausible eye center and the existing height limit cannot reject it.
    oversized = NormalizedBoundingBox(x1=0.285, y1=0.037, x2=0.715, y2=0.283)
    assert not fits_goggles_face_landmarks(face, oversized)
    assert fits_goggles_face_landmarks(
        face, NormalizedBoundingBox(x1=0.38, y1=0.13, x2=0.62, y2=0.19)
    )
