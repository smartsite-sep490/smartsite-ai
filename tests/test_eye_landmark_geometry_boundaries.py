"""Independent geometry checks across source sizes and nearby person boxes."""

from dataclasses import replace

import pytest
from test_ppe_pipeline import batch, detection

from smartsite_ai.inference.models import NormalizedBoundingBox
from smartsite_ai.inference.yunet_eye_landmarks import collect_goggles_owner_boxes
from smartsite_ai.pipelines._geometry import (
    FaceEyeMouthLandmarks,
    conflicts_with_face,
    fits_goggles_face_landmarks,
    lookup_face_landmarks,
    overlaps_eye_landmark,
    owner_box_key,
)


@pytest.mark.parametrize("name", ["Gloves", "NO-Gloves", "fullbody-Harness", "Lanyard-Hook"])
def test_head_gear_without_eyewear_still_requests_landmarks_after_direct_face_ppe(name):
    owner = detection("person", (0.2, 0.05, 0.6, 0.9))
    other = detection("person", (0.65, 0.05, 0.95, 0.9))
    eyes = detection(name, (0.35, 0.14, 0.45, 0.18))
    low_lens = detection(name, (0.35, 0.48, 0.45, 0.51))
    assert collect_goggles_owner_boxes(batch(owner, low_lens)) == (owner.bounding_box,)
    waist = detection(name, (0.35, 0.60, 0.45, 0.64))
    mask = detection("Mask", (0.73, 0.20, 0.84, 0.27), 0.5)
    assert collect_goggles_owner_boxes(batch(owner, eyes)) == (owner.bounding_box,)
    assert collect_goggles_owner_boxes(batch(owner, waist)) == ()
    assert collect_goggles_owner_boxes(batch(owner, other, eyes, mask)) == (
        other.bounding_box,
        owner.bounding_box,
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


def test_goggles_must_not_span_the_entire_face():
    face = _face()
    assert not fits_goggles_face_landmarks(face, face.face_box)


@pytest.mark.parametrize(
    "code,name", [(5, "Gloves"), (6, "NO-Gloves"), (13, "fullbody-Harness"), (14, "Lanyard-Hook")]
)
def test_eye_box_is_not_hand_or_fall_gear_but_same_object_at_waist_is_kept(code, name):
    from smartsite_ai.inference.models import NormalizedDetection
    from smartsite_ai.runtime.analysis_preview import _filter_preview_ppe_objects

    owner = NormalizedBoundingBox(x1=0.2, y1=0.05, x2=0.8, y2=0.70)

    def proposal(y):
        box = NormalizedBoundingBox(x1=0.44, y1=y - 0.02, x2=0.56, y2=y + 0.02)
        return (
            NormalizedDetection(class_id=code, class_name=name, confidence=0.9, bounding_box=box),
            name,
            {},
        )

    eye, waist = proposal(0.16), proposal(0.60)
    lower_face = proposal(0.25)
    lens = NormalizedBoundingBox(x1=0.52, y1=0.14, x2=0.56, y2=0.18)
    one_lens = (eye[0].model_copy(update={"bounding_box": lens}), name, {})
    assert _filter_preview_ppe_objects(
        [eye, one_lens, lower_face, waist],
        owner_person_boxes=[owner],
        face_landmarks_by_owner={owner_box_key(owner): _face()},
    ) == [waist]


@pytest.mark.parametrize("rise", [-0.06, 0.06])
def test_tilted_lens_blocks_hand_and_fall_gear_only_on_the_actual_eye_segment(rise):
    face = replace(_face(), eye_rise=rise)
    y = face.eye_mid[1] + rise / 2
    lens = NormalizedBoundingBox(x1=0.535, y1=y - 0.006, x2=0.545, y2=y + 0.006)
    assert fits_goggles_face_landmarks(face, lens)
    assert overlaps_eye_landmark(face, lens)
    opposite = lens.model_copy(update={"x1": 0.455, "x2": 0.465})
    assert not overlaps_eye_landmark(face, opposite)
    assert not fits_goggles_face_landmarks(face, opposite)


def test_lower_eye_of_tilted_face_can_be_below_nose_height():
    face = replace(_face(), eye_rise=0.08, nose=(0.48, 0.188), mouth_mid=(0.46, 0.228))
    lens = NormalizedBoundingBox(x1=0.52, y1=0.185, x2=0.56, y2=0.215)
    assert fits_goggles_face_landmarks(face, lens)
    assert not fits_goggles_face_landmarks(
        face, NormalizedBoundingBox(x1=0.44, y1=0.185, x2=0.48, y2=0.215)
    )


def test_vertical_eye_segment_includes_off_center_lens():
    face = replace(_face(), eye_span=0.0, eye_rise=0.06)
    assert overlaps_eye_landmark(face, NormalizedBoundingBox(x1=0.49, y1=0.125, x2=0.51, y2=0.135))
    assert not overlaps_eye_landmark(
        face, NormalizedBoundingBox(x1=0.49, y1=0.21, x2=0.51, y2=0.22)
    )


@pytest.mark.parametrize("bounds", [(0.39, 0.02, 0.61, 0.17), (0.50, 0.14, 0.72, 0.205)])
def test_wide_eyewear_at_face_boundary_cannot_also_be_hand_or_fall_gear(bounds):
    face = replace(_face(), eye_span=0.12, mouth_mid=(0.50, 0.24))
    box = detection("person", bounds).bounding_box
    assert fits_goggles_face_landmarks(face, box)
    assert conflicts_with_face(face, box, harness=False)
    assert conflicts_with_face(face, box, harness=True)


def test_wide_box_covering_both_eyes_still_requires_plausible_size():
    face = replace(_face(), eye_span=0.12)
    wide = NormalizedBoundingBox(x1=0.36, y1=0.13, x2=0.64, y2=0.19)
    assert not fits_goggles_face_landmarks(face, wide)


def test_compact_lens_proposals_straddling_face_edges_do_not_hide_real_torso_gear():
    face = replace(_face(), eye_span=0.12)
    temple = NormalizedBoundingBox(x1=0.53, y1=0.14, x2=0.69, y2=0.18)
    brim = NormalizedBoundingBox(x1=0.40, y1=0.02, x2=0.60, y2=0.17)
    torso = NormalizedBoundingBox(x1=0.28, y1=0.15, x2=0.72, y2=0.64)
    assert overlaps_eye_landmark(face, temple)
    assert overlaps_eye_landmark(face, brim)
    assert not overlaps_eye_landmark(face, torso)


def test_nose_only_box_without_eye_overlap_cannot_verify_goggles():
    face = _face()
    nose = NormalizedBoundingBox(x1=0.48, y1=0.185, x2=0.52, y2=0.205)
    assert not fits_goggles_face_landmarks(face, nose)
    glasses = NormalizedBoundingBox(x1=0.44, y1=0.145, x2=0.56, y2=0.205)
    assert fits_goggles_face_landmarks(face, glasses)


def test_goggles_at_eye_height_but_outside_both_eyes_abstain():
    face = _face()
    temple = NormalizedBoundingBox(x1=0.57, y1=0.14, x2=0.62, y2=0.18)
    assert not fits_goggles_face_landmarks(face, temple)
    lens = NormalizedBoundingBox(x1=0.52, y1=0.14, x2=0.56, y2=0.18)
    assert fits_goggles_face_landmarks(face, lens)


def test_eye_center_does_not_validate_a_box_spanning_more_than_two_faces() -> None:
    face = _face()
    # Reproduced failure shape: width 2.15 * face width, height 1.23 * face height.
    # A plausible eye center and the existing height limit cannot reject it.
    oversized = NormalizedBoundingBox(x1=0.285, y1=0.037, x2=0.715, y2=0.283)
    assert not fits_goggles_face_landmarks(face, oversized)
    assert fits_goggles_face_landmarks(
        face, NormalizedBoundingBox(x1=0.38, y1=0.13, x2=0.62, y2=0.19)
    )


@pytest.mark.parametrize("harness", [True, False])
def test_mask_spanning_cheeks_cannot_verify_hand_or_fall_gear(harness):
    face = _face()
    mask = NormalizedBoundingBox(x1=0.39, y1=0.18, x2=0.61, y2=0.28)
    assert conflicts_with_face(face, mask, harness=harness)
    # Keep a hand at the cheek and equipment continuing below the chin.
    cheek = NormalizedBoundingBox(x1=0.38, y1=0.18, x2=0.46, y2=0.28)
    chest = NormalizedBoundingBox(x1=0.39, y1=0.18, x2=0.61, y2=0.60)
    assert not conflicts_with_face(face, cheek, harness=harness)
    assert not conflicts_with_face(face, chest, harness=harness)
