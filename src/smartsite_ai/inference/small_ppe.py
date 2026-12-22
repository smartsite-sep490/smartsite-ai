"""Match repeated small PPE detections without fusing adjacent hands."""

from smartsite_ai.inference.models import NormalizedBoundingBox, NormalizedDetection
from smartsite_ai.tracking.iou_tracker import bounding_box_iou


def same_small_object(a: NormalizedBoundingBox, b: NormalizedBoundingBox) -> bool:
    # Distinct hands can overlap strongly. Require centers within one eighth
    # of the smaller dimension on each axis before applying class-wise NMS.
    return (
        abs((a.x1 + a.x2) - (b.x1 + b.x2)) <= 0.25 * min(a.x2 - a.x1, b.x2 - b.x1)
        and abs((a.y1 + a.y2) - (b.y1 + b.y2)) <= 0.25 * min(a.y2 - a.y1, b.y2 - b.y1)
        and bounding_box_iou(a, b) >= 0.5
    )


def deduplicate_small_ppe(
    rows: tuple[NormalizedDetection, ...],
) -> tuple[NormalizedDetection, ...]:
    # Even the strongest box can straddle two hands. Require pairwise agreement.
    kept: dict[int, list[int]] = {}
    groups: dict[int, list[NormalizedDetection]] = {}
    result = list(rows)
    remove: set[int] = set()
    for index in sorted(range(len(rows)), key=lambda i: -rows[i].confidence):
        d = rows[index]
        if d.class_id not in (5, 6, 9, 10):
            continue
        anchors = kept.setdefault(d.class_id, [])
        for anchor in anchors:
            if all(same_small_object(d.bounding_box, m.bounding_box) for m in groups[anchor]):
                groups[anchor].append(d)
                remove.add(index)
                break
        else:
            anchors.append(index)
            groups[index] = [d]
    for anchor, members in groups.items():
        if len(members) == 1:
            continue
        weight = sum(m.confidence for m in members)
        if weight:
            coords = {
                axis: min(
                    1.0, sum(getattr(m.bounding_box, axis) * m.confidence for m in members) / weight
                )
                for axis in ("x1", "y1", "x2", "y2")
            }
            result[anchor] = rows[anchor].model_copy(
                update={"bounding_box": NormalizedBoundingBox(**coords)}
            )
    return tuple(d for i, d in enumerate(result) if i not in remove)
