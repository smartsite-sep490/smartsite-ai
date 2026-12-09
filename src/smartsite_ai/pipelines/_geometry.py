"""Geometry helpers shared by the PPE and restricted-zone pipelines."""

from smartsite_ai.domain.observations import BoundingBox
from smartsite_ai.inference.models import NormalizedBoundingBox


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
    "bottom_center",
    "box_center",
    "box_contains_point",
    "fits_gloves_hand_region",
    "fits_goggles_eye_region",
    "intersection_over_second",
    "point_in_polygon",
    "to_observation_bounding_box",
    "upper_half_box",
]
