"""Geometry helpers shared by the PPE and restricted-zone pipelines."""

from collections.abc import Mapping

from smartsite_ai.domain.observations import BoundingBox
from smartsite_ai.inference.landmark_models import FaceEyeMouthLandmarks, OwnerBoxKey
from smartsite_ai.inference.landmark_models import owner_box_key as owner_box_key
from smartsite_ai.inference.models import NormalizedBoundingBox
from smartsite_ai.tracking.iou_tracker import bounding_box_iou


def lookup_face_landmarks(
    face_landmarks_by_owner: Mapping[OwnerBoxKey, FaceEyeMouthLandmarks] | None,
    owner_box: NormalizedBoundingBox,
    *,
    min_iou: float = 0.90,
) -> FaceEyeMouthLandmarks | None:
    """Resolve same-frame landmarks by exact owner key or unique high-IoU match."""

    if not face_landmarks_by_owner:
        return None
    exact = face_landmarks_by_owner.get(owner_box_key(owner_box))
    if exact is not None:
        return exact if box_contains_point(owner_box, box_center(exact.face_box)) else None
    matches: list[tuple[float, FaceEyeMouthLandmarks]] = []
    for (x1, y1, x2, y2), face in face_landmarks_by_owner.items():
        iou = bounding_box_iou(
            owner_box,
            NormalizedBoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
        )
        if iou >= min_iou:
            matches.append((iou, face))
    if len(matches) != 1:
        return None
    face = matches[0][1]
    return face if box_contains_point(owner_box, box_center(face.face_box)) else None


def _intersects_eye_span(face: FaceEyeMouthLandmarks, box: NormalizedBoundingBox) -> bool:
    """Check horizontal overlap with the segment between the two eye landmarks."""
    x = face.eye_mid[0]
    half_span = face.eye_span / 2
    return box.x1 <= x + half_span and box.x2 >= x - half_span


def _eye_height(face: FaceEyeMouthLandmarks, x: float) -> float:
    if not face.eye_span:
        return face.eye_mid[1]
    offset = max(-0.5, min(0.5, (x - face.eye_mid[0]) / face.eye_span))
    return face.eye_mid[1] + offset * face.eye_rise


def _intersects_eye_segment(face: FaceEyeMouthLandmarks, box: NormalizedBoundingBox) -> bool:
    if not _intersects_eye_span(face, box):
        return False
    # Clip the sloped segment to the proposal's x interval before testing y.
    if not face.eye_span:
        half = abs(face.eye_rise) / 2
        return box.y1 <= face.eye_mid[1] + half and box.y2 >= face.eye_mid[1] - half
    a, b = _eye_height(face, box.x1), _eye_height(face, box.x2)
    return box.y1 <= max(a, b) and box.y2 >= min(a, b)


def _compact_face_size(face: FaceEyeMouthLandmarks, box: NormalizedBoundingBox) -> bool:
    bounds = face.face_box
    width, height = bounds.x2 - bounds.x1, bounds.y2 - bounds.y1
    return box.y2 - box.y1 <= 1.25 * height and box.x2 - box.x1 <= 1.25 * width


def overlaps_eye_landmark(face: FaceEyeMouthLandmarks | None, box: NormalizedBoundingBox) -> bool:
    if face is None or not _intersects_eye_segment(face, box):
        return False
    center = box_center(box)
    return box_contains_point(face.face_box, center) or (
        center[1] <= face.face_box.y2 and _compact_face_size(face, box)
    )


def conflicts_with_face(
    face: FaceEyeMouthLandmarks | None, box: NormalizedBoundingBox, *, harness: bool
) -> bool:
    """Abstain on a lens or a face-only proposal without fabricating missing gear."""
    if face is None:
        return False
    if overlaps_eye_landmark(face, box):
        return True
    # A mask can cross both cheeks. Only extend lateral tolerance when
    # both central landmarks agree and the proposal stops above the chin.
    if (
        face.face_box.y1 <= box.y1
        and box.y2 <= face.face_box.y2
        and _compact_face_size(face, box)
        and box_contains_point(box, face.nose)
        and box_contains_point(box, face.mouth_mid)
    ):
        return True
    # A hand at the cheek can be real. Require an actual facial feature
    # inside a fully contained box unless the proposal is a torso harness.
    bounds = face.face_box
    return (
        bounds.x1 <= box.x1
        and box.x2 <= bounds.x2
        and bounds.y1 <= box.y1
        and box.y2 <= bounds.y2
        and (
            harness or box_contains_point(box, face.mouth_mid) or box_contains_point(box, face.nose)
        )
    )


def fits_goggles_face_landmarks(
    face: FaceEyeMouthLandmarks,
    detection_box: NormalizedBoundingBox,
    detection_center: tuple[float, float] | None = None,
) -> bool:
    """Check whether a Goggles/NO-Goggles box aligns with detected eye landmarks vs nose/mouth.

    Uses local eye-to-mouth and face dimensions so mouth/chin/neck/torso boxes are rejected
    without relying on whole-body height fractions.
    """

    face_width = face.face_box.x2 - face.face_box.x1
    face_height = face.face_box.y2 - face.face_box.y1
    if face_width <= 0.0 or face_height <= 0.0:
        return False
    center = box_center(detection_box) if detection_center is None else detection_center
    eye_x, eye_y = face.eye_mid
    _nose_x, nose_y = face.nose
    _mouth_x, mouth_y = face.mouth_mid
    if box_contains_point(detection_box, face.mouth_mid) or not _intersects_eye_span(
        face, detection_box
    ):
        return False

    eye_to_mouth = max(mouth_y - eye_y, 0.20 * face_height)
    eye_span = max(face.eye_span, 0.30 * face_width)
    cx, cy = center
    eye_y = _eye_height(face, cx)
    if box_contains_point(detection_box, face.nose) and not _intersects_eye_segment(
        face, detection_box
    ):
        return False

    # On a tilted face one eye can be below the nose in image coordinates.
    # Relax the nose cutoff only when the box actually covers that eye line.
    if cy > nose_y + 0.15 * eye_to_mouth and not (
        face.eye_rise and detection_box.y1 <= eye_y <= detection_box.y2
    ):
        return False
    if abs(cy - eye_y) >= abs(cy - mouth_y):
        return False
    if detection_box.y1 > eye_y + 0.50 * eye_to_mouth:
        return False
    if detection_box.y2 < eye_y - 0.50 * eye_to_mouth:
        return False
    if abs(cy - eye_y) > 1.0 * eye_to_mouth:
        return False
    if abs(cx - eye_x) > max(1.25 * eye_span, 0.75 * face_width):
        return False
    # shortcut: bound both dimensions; this rejects oversized boxes, not model class errors.
    return _compact_face_size(face, detection_box)


def to_observation_bounding_box(box: NormalizedBoundingBox) -> BoundingBox:
    """Convert a detector box to the locked technical-observation wire model."""

    return BoundingBox.model_validate(
        {
            "x1": box.x1,
            "y1": box.y1,
            "x2": box.x2,
            "y2": box.y2,
            "coordinateSpace": "NORMALIZED_0_1",
        }
    )


def box_center(box: NormalizedBoundingBox) -> tuple[float, float]:
    return ((box.x1 + box.x2) / 2.0, (box.y1 + box.y2) / 2.0)


def bottom_center(box: NormalizedBoundingBox) -> tuple[float, float]:
    return ((box.x1 + box.x2) / 2.0, box.y2)


def upper_half_box(box: NormalizedBoundingBox) -> NormalizedBoundingBox:
    """Return the upper vertical half of a normalized bounding box."""

    midpoint_y = (box.y1 + box.y2) / 2.0
    return NormalizedBoundingBox(
        x1=box.x1,
        y1=box.y1,
        x2=box.x2,
        y2=midpoint_y if midpoint_y > box.y1 else box.y2,
        coordinate_space=box.coordinate_space,
    )


def lower_half_box(box: NormalizedBoundingBox) -> NormalizedBoundingBox:
    """Return the lower vertical half of a normalized bounding box."""

    midpoint_y = (box.y1 + box.y2) / 2.0
    return NormalizedBoundingBox(
        x1=box.x1,
        y1=midpoint_y if midpoint_y < box.y2 else box.y1,
        x2=box.x2,
        y2=box.y2,
        coordinate_space=box.coordinate_space,
    )


def intersection_over_second(first: NormalizedBoundingBox, second: NormalizedBoundingBox) -> float:
    """Return the fraction of ``second`` covered by ``first``."""

    width = max(0.0, min(first.x2, second.x2) - max(first.x1, second.x1))
    height = max(0.0, min(first.y2, second.y2) - max(first.y1, second.y1))
    intersection = width * height
    second_area = (second.x2 - second.x1) * (second.y2 - second.y1)
    return intersection / second_area if second_area else 0.0


def point_in_polygon(
    point: tuple[float, float], coordinates: tuple[tuple[float, float], ...]
) -> bool:
    """Return whether a point is inside or on the boundary of a polygon."""

    x, y = point
    inside = False
    for index, (x1, y1) in enumerate(coordinates):
        x2, y2 = coordinates[(index + 1) % len(coordinates)]
        if _point_on_segment(point, (x1, y1), (x2, y2)):
            return True

        crosses_horizontal_ray = (y1 > y) != (y2 > y)
        if crosses_horizontal_ray:
            crossing_x = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < crossing_x:
                inside = not inside
    return inside


def _point_on_segment(
    point: tuple[float, float], first: tuple[float, float], second: tuple[float, float]
) -> bool:
    px, py = point
    x1, y1 = first
    x2, y2 = second
    cross = (px - x1) * (y2 - y1) - (py - y1) * (x2 - x1)
    if abs(cross) > 1e-12:
        return False
    return (
        min(x1, x2) - 1e-12 <= px <= max(x1, x2) + 1e-12
        and min(y1, y2) - 1e-12 <= py <= max(y1, y2) + 1e-12
    )


PPE_OWNER_MIN_COVERAGE = 0.25
GOGGLES_EYE_REGION_MIN_UPPER_HALF_COVERAGE = 0.75
GOGGLES_EYE_REGION_MAX_RELATIVE_HEIGHT = 0.35
MASK_MAX_RELATIVE_HEIGHT = 0.35
GLOVES_HAND_REGION_MAX_RELATIVE_WIDTH = 0.60
GLOVES_HAND_REGION_MAX_RELATIVE_HEIGHT = 0.45
GLOVES_HAND_REGION_MAX_RELATIVE_AREA = 0.22
GLOVES_HEAD_CROWN_MAX_RELATIVE_Y2 = 0.18
GLOVES_HEAD_CROWN_MIN_RELATIVE_CX = 0.20
GLOVES_HEAD_CROWN_MAX_RELATIVE_CX = 0.80


def box_contains_point(box: NormalizedBoundingBox, point: tuple[float, float]) -> bool:
    """Return whether a normalized point lies inside or on the boundary of ``box``."""

    x, y = point
    return box.x1 <= x <= box.x2 and box.y1 <= y <= box.y2


def fits_goggles_eye_region(
    person_box: NormalizedBoundingBox,
    detection_box: NormalizedBoundingBox,
    detection_center: tuple[float, float] | None = None,
    *,
    min_upper_half_coverage: float = GOGGLES_EYE_REGION_MIN_UPPER_HALF_COVERAGE,
    max_relative_height: float = GOGGLES_EYE_REGION_MAX_RELATIVE_HEIGHT,
) -> bool:
    """Check whether a Goggles/NO-Goggles box passes coarse upper-half eye-region geometry.

    Coarse geometric heuristic only (not face-landmark or model localization): rejects boxes
    centered in the lower half of the person box or oversized boxes (``rel_h > 0.35``) on
    close-up / upper-body framing. On full-body boxes (head + torso + legs), mouth/chin
    mislocalizations still fall inside the upper 50% and require actual face landmarks or
    model localization to filter reliably.
    """

    person_height = person_box.y2 - person_box.y1
    if person_height <= 0.0:
        return False
    center = box_center(detection_box) if detection_center is None else detection_center
    upper_half = upper_half_box(person_box)
    relative_height = (detection_box.y2 - detection_box.y1) / person_height
    return (
        box_contains_point(upper_half, center)
        and intersection_over_second(upper_half, detection_box) >= min_upper_half_coverage
        and relative_height <= max_relative_height
    )


def fits_mask_region(
    person_box: NormalizedBoundingBox,
    detection_box: NormalizedBoundingBox,
    face: FaceEyeMouthLandmarks | None = None,
) -> bool:
    """Reject whole-head/body Mask and NO-Mask boxes on close-up owners.

    shortcut: coarse size guard only; use evaluated mouth localization for full-body
    views, where a whole-head box can still fit this limit. Rejection is UNKNOWN.
    """
    if face is not None:
        eye_y = face.eye_mid[1]
        mouth_y = face.mouth_mid[1]
        if not (
            eye_y < face.nose[1] < mouth_y
            and detection_box.y1 > eye_y
            and box_contains_point(detection_box, face.mouth_mid)
            and face.face_box.x1 < box_center(detection_box)[0] < face.face_box.x2
            and detection_box.y2 <= face.face_box.y2 + (mouth_y - eye_y) * 0.5
            and detection_box.x2 - detection_box.x1 <= 1.2 * (face.face_box.x2 - face.face_box.x1)
        ):
            return False
    height = person_box.y2 - person_box.y1
    return height > 0.0 and (
        (detection_box.y2 - detection_box.y1) / height <= MASK_MAX_RELATIVE_HEIGHT
    )


def fits_gloves_hand_region(
    person_box: NormalizedBoundingBox,
    detection_box: NormalizedBoundingBox,
    detection_center: tuple[float, float] | None = None,
    *,
    max_relative_width: float = GLOVES_HAND_REGION_MAX_RELATIVE_WIDTH,
    max_relative_height: float = GLOVES_HAND_REGION_MAX_RELATIVE_HEIGHT,
    max_relative_area: float = GLOVES_HAND_REGION_MAX_RELATIVE_AREA,
    head_crown_max_relative_y2: float = GLOVES_HEAD_CROWN_MAX_RELATIVE_Y2,
    head_crown_min_relative_cx: float = GLOVES_HEAD_CROWN_MIN_RELATIVE_CX,
    head_crown_max_relative_cx: float = GLOVES_HEAD_CROWN_MAX_RELATIVE_CX,
) -> bool:
    """Check whether a Gloves/NO-Gloves box passes coarse hand-proportion and crown geometry.

    Coarse box-proportion and central top-crown geometric heuristic only, NOT hand-pose
    estimation: rejects oversized torso/whole-body boxes and boxes wholly inside the central
    top head crown, which can also abstain plausible overhead raised hands or tight
    cropped-head hand scenarios to ``UNKNOWN`` while preserving lateral/waist/lower hands.
    """

    person_width = person_box.x2 - person_box.x1
    person_height = person_box.y2 - person_box.y1
    if person_width <= 0.0 or person_height <= 0.0:
        return False
    center = box_center(detection_box) if detection_center is None else detection_center
    if not box_contains_point(person_box, center):
        return False
    relative_width = (detection_box.x2 - detection_box.x1) / person_width
    relative_height = (detection_box.y2 - detection_box.y1) / person_height
    relative_area = relative_width * relative_height
    if (
        relative_width > max_relative_width
        or relative_height > max_relative_height
        or relative_area > max_relative_area
    ):
        return False
    relative_cx = (center[0] - person_box.x1) / person_width
    relative_y2 = (detection_box.y2 - person_box.y1) / person_height
    return not (
        relative_y2 <= head_crown_max_relative_y2
        and head_crown_min_relative_cx <= relative_cx <= head_crown_max_relative_cx
    )


def fits_boots_foot_region(
    person_box: NormalizedBoundingBox,
    detection_box: NormalizedBoundingBox,
    detection_center: tuple[float, float] | None = None,
) -> bool:
    """Check whether a Boots/NO-Boots box center lies in the owner's lower half.

    Minimal upper-body guard only (not foot-pose estimation and not proof that feet
    are observable on a bottom-clipped webcam crop): rejects anatomically implausible
    boxes centered strictly in the upper half (head/chest/upper torso) symmetrically
    for ``PRESENT`` and ``MISSING`` without unmeasured height or coverage thresholds
    that can drop seated, crouched, or knee-raised boots.
    """

    if person_box.y2 <= person_box.y1:
        return False
    center = box_center(detection_box) if detection_center is None else detection_center
    return box_contains_point(lower_half_box(person_box), center)


__all__ = [
    "GLOVES_HAND_REGION_MAX_RELATIVE_AREA",
    "GLOVES_HAND_REGION_MAX_RELATIVE_HEIGHT",
    "GLOVES_HAND_REGION_MAX_RELATIVE_WIDTH",
    "GLOVES_HEAD_CROWN_MAX_RELATIVE_CX",
    "GLOVES_HEAD_CROWN_MAX_RELATIVE_Y2",
    "GLOVES_HEAD_CROWN_MIN_RELATIVE_CX",
    "GOGGLES_EYE_REGION_MAX_RELATIVE_HEIGHT",
    "GOGGLES_EYE_REGION_MIN_UPPER_HALF_COVERAGE",
    "PPE_OWNER_MIN_COVERAGE",
    "FaceEyeMouthLandmarks",
    "OwnerBoxKey",
    "bottom_center",
    "box_center",
    "box_contains_point",
    "fits_boots_foot_region",
    "fits_gloves_hand_region",
    "fits_goggles_eye_region",
    "fits_goggles_face_landmarks",
    "fits_mask_region",
    "overlaps_eye_landmark",
    "conflicts_with_face",
    "intersection_over_second",
    "lookup_face_landmarks",
    "lower_half_box",
    "owner_box_key",
    "point_in_polygon",
    "to_observation_bounding_box",
    "upper_half_box",
]
