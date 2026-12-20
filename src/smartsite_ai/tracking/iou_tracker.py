"""Small deterministic IoU tracker for the technical pipeline boundary."""

from collections import Counter
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from math import isfinite
from typing import Final
from uuid import UUID

from smartsite_ai.inference.models import (
    DetectionBatch,
    NormalizedBoundingBox,
    NormalizedDetection,
)
from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.tracking.continuity import FrameContinuityPolicy
from smartsite_ai.tracking.models import TrackedFrame, TrackedPerson
from smartsite_ai.tracking.pair_trace import PairTrace
from smartsite_ai.tracking.segment_lifecycle import SegmentLifecycle, SegmentLifecycleState
from smartsite_ai.tracking.strip_trace import StripTrace, covering_edge, pixels, resolve_returns
from smartsite_ai.tracking.torso_trace import TorsoTrace, torso_rows

_DEFAULT_PERSON_CLASS_NAMES: Final[frozenset[str]] = frozenset({"person"})


def bounding_box_iou(first: NormalizedBoundingBox, second: NormalizedBoundingBox) -> float:
    """Return intersection-over-union for two normalized axis-aligned boxes."""

    intersection_width = max(0.0, min(first.x2, second.x2) - max(first.x1, second.x1))
    intersection_height = max(0.0, min(first.y2, second.y2) - max(first.y1, second.y1))
    intersection = intersection_width * intersection_height
    if intersection == 0.0:
        return 0.0

    first_area = (first.x2 - first.x1) * (first.y2 - first.y1)
    second_area = (second.x2 - second.x1) * (second.y2 - second.y1)
    return intersection / (first_area + second_area - intersection)


def _competes(
    other: NormalizedDetection,
    reference: NormalizedBoundingBox,
    other_color: tuple[int, ...],
    age: float,
    overlap: float,
    confidence: float,
    bands: tuple[tuple[int, ...], tuple[int, ...]],
) -> bool:
    rival = bounding_box_iou(other.bounding_box, reference)
    if age > 0.05 or rival < 0.60:
        return rival >= 0.60
    if rival >= overlap - 0.15:
        return True
    weak = other.confidence < 0.4 and confidence - other.confidence >= 0.22
    if weak and rival < overlap - 0.20 or overlap >= 0.90 and rival < overlap - 0.30:
        return False
    # A stable upper AND lower band can separate moderately contrasting
    # neighbours. Reject if either band drifts or the rival resembles either frame.
    if (
        overlap >= 0.92
        and min(map(len, (*bands, other_color))) >= 6
        and max(abs(bands[0][k] - bands[1][k]) for k in range(6)) <= 12
        and all(
            max(abs(other_color[k] - band[k]) for k in channels) >= 36
            for band in bands
            for channels in (range(3), range(3, 6))
        )
    ):
        return False
    # A nearly coincident crop can be rejected only if both frames
    # distinguish the competing torso from the stable one.
    return not (
        overlap >= 0.85
        and other_color
        and all(
            max(abs(x - y) for x, y in zip(other_color[:3], band[:3], strict=True)) >= 60
            for band in bands
        )
    )


def _distinct_bands(
    rival: tuple[int, ...], prior: tuple[int, ...], current: tuple[int, ...]
) -> bool:
    return len(rival) >= 6 and all(
        max(abs(band[h] - rival[h]) for h in range(k, k + 3)) >= 45
        for band in (prior, current)
        for k in (0, 3)
    )


def _covers_torso_samples(box: NormalizedBoundingBox, other: NormalizedBoundingBox) -> bool:
    width, height = box.x2 - box.x1, box.y2 - box.y1
    return (
        other.x1 <= box.x1 + width * 0.6
        and other.x2 >= box.x1 + width * 0.4
        and other.y1 <= box.y1 + height * 0.54
        and other.y2 >= box.y1 + height * 0.28
    )


def _opposite_torso_bands(previous: tuple[int, ...], current: tuple[int, ...]) -> bool:
    """Veto a match only on the same strong channel reversal in both torso bands."""
    if min(len(previous), len(current)) < 6:
        return False
    # Channel differences cancel a uniform brightness shift. A single arm
    # or a different lower garment in one band is not sufficient evidence.
    for a, b in ((0, 1), (0, 2), (1, 2)):
        old = previous[a] - previous[b]
        if abs(old) < 64:
            continue
        direction = 1 if old > 0 else -1
        if (
            direction * (previous[a + 3] - previous[b + 3]) >= 64
            and direction * (current[b] - current[a]) >= 64
            and direction * (current[b + 3] - current[a + 3]) >= 64
        ):
            return True
    return False


def _conflicting_rows(previous: tuple[int, ...], current: tuple[int, ...]) -> bool:
    if not previous or not current:
        return False
    differences = [abs(a - b) for a, b in zip(previous, current, strict=True)]
    return sum(max(differences[i : i + 3]) > 24 for i in range(0, len(differences), 3)) >= 2


def _edge_replacement(
    track: "_MutableTrack", box: NormalizedBoundingBox, shirt: tuple[int, ...]
) -> bool:
    """An exiting sliver and a new arrival can overlap at the same image edge."""
    if len(track.history) != 3 or min(len(track.shirt), len(shirt)) < 3:
        return False
    first, middle, last = (b for _, b in track.history)
    boxes = (first, middle, last, box)
    if not (all(b.x1 <= 0.005 for b in boxes) or all(b.x2 >= 0.995 for b in boxes)):
        return False
    height = last.y2 - last.y1
    if not (
        last.x2 - last.x1 < middle.x2 - middle.x1 < first.x2 - first.x1
        and height <= 0.75 * (middle.y2 - middle.y1)
        and box.y2 - box.y1 >= 1.5 * height
        and box.x2 - box.x1 >= last.x2 - last.x1
    ):
        return False
    # Uniform lighting shifts all three channels together.
    delta = [a - b for a, b in zip(track.shirt[:3], shirt[:3], strict=True)]
    return sum(map(abs, delta)) >= 240 and max(delta) - min(delta) >= 40


def _weak_side_fragment(previous: NormalizedDetection, current: NormalizedDetection) -> bool:
    """A narrow side proposal can overlap by IoU while excluding the old centre."""
    if previous.confidence < 0.5 or current.confidence >= 0.4:
        return False
    old, new = previous.bounding_box, current.bounding_box
    centre = (old.x1 + old.x2) / 2
    return (
        not new.x1 <= centre <= new.x2
        and new.x2 - new.x1 <= 0.55 * (old.x2 - old.x1)
        and new.y2 - new.y1 >= 0.8 * (old.y2 - old.y1)
    )


def _extends_to_neighbour(
    old: NormalizedBoundingBox, index: int, people: tuple[NormalizedDetection, ...]
) -> bool:
    """A stable head above newly shared legs cannot establish evidence continuity."""
    box = people[index].bounding_box
    height = old.y2 - old.y1
    width = old.x2 - old.x1
    if (
        box.y2 - old.y2 < 0.25 * height
        or abs(box.y1 - old.y1) > 0.10 * height
        or abs(box.x1 + box.x2 - old.x1 - old.x2) > 0.25 * width
    ):
        return False
    for j, other in enumerate(people):
        if j == index:
            continue
        near = other.bounding_box
        overlap = min(box.x2, near.x2) - max(box.x1, near.x1)
        if near.y1 <= old.y1 and abs(near.y2 - box.y2) <= 0.15 * height and overlap >= 0.25 * width:
            return True
    return False


def _nested_fragment(part: NormalizedDetection, whole: NormalizedDetection) -> bool:
    """Two weak proposals sharing the same crown and silhouette at different crop heights."""
    if part.confidence > 0.46 or part.confidence > whole.confidence + 0.08:
        return False
    a, b = part.bounding_box, whole.bounding_box
    w, h = b.x2 - b.x1, b.y2 - b.y1
    if (
        (min(a.x2, b.x2) > 0.999 or max(a.x1, b.x1) < 0.001)
        and w < 0.06
        and 0.45 * w < a.x2 - a.x1 < 0.8 * w
        and whole.confidence >= part.confidence + 0.20
        and (
            (part.confidence < 0.35 and max(abs(a.y1 - b.y1), abs(a.y2 - b.y2)) < 0.10 * h)
            or (
                whole.confidence >= 0.7
                and part.confidence < 0.4
                and abs(a.y1 - b.y1) < 0.03 * h
                and 0.55 * h < a.y2 - a.y1 < 1.05 * h
            )
        )
    ):
        return True
    return (
        abs(a.y1 - b.y1) <= 0.04 * h
        and 0.36 * h <= a.y2 - a.y1 <= 0.68 * h
        and max(abs(a.x1 - b.x1), abs(a.x2 - b.x2)) <= 0.22 * w
        and abs(a.x1 + a.x2 - b.x1 - b.x2) <= 0.30 * w
    )


def _body_band(
    frame: FrameEnvelope, box: NormalizedBoundingBox, *, upper: bool = False
) -> tuple[int, ...]:
    """Transient torso or lower-body colour when the opposite edge is clipped."""
    x = (box.x1 + box.x2) * frame.width / 2
    y = box.y2 * frame.height
    w = (box.x2 - box.x1) * frame.width
    h = (box.y2 - box.y1) * frame.height
    if w < 13 or h < 26 or h > frame.height * 0.3:
        return ()
    rows = (0.60, 0.78, 0.95, 1.12)
    if upper:
        y = box.y1 * frame.height
        rows = (-0.85, -1.0, -1.15, -1.25)
    offsets = [
        3 * (int(y - max(-0.87 * h, min(h * 0.48, w * dy))) * frame.width + int(x + w * dx))
        for dx in (-0.25, -0.15, 0, 0.15, 0.25)
        for dy in rows
    ]
    # The lower quartile limits contamination by bright background between legs.
    return tuple(sorted(frame.payload[i + k] for i in offsets)[4] for k in range(3))


def _shirt(
    frame: FrameEnvelope, box: NormalizedBoundingBox, *, center: float = 0.5
) -> tuple[int, ...]:
    """Transient median BGR at the torso center, never a crop or face descriptor."""
    width = (box.x2 - box.x1) * frame.width
    height = (box.y2 - box.y1) * frame.height
    if width < 10 or height < 32:
        return ()
    rows = (0.28, 0.33, 0.38)
    offsets = [
        3
        * (
            int(box.y1 * frame.height + height * r) * frame.width
            + int(box.x1 * frame.width + width * c)
        )
        for r in rows
        for c in ((0.4, 0.5, 0.6) if center == 0.5 else (center - 0.05, center, center + 0.05))
    ]
    core = tuple(sorted(frame.payload[i + k] for i in offsets)[4] for k in range(3))
    if height < 120:
        return core
    lower = [i + 3 * frame.width * int(0.16 * height) for i in offsets]
    bands = core + tuple(sorted(frame.payload[i + k] for i in lower)[4] for k in range(3))
    if width < 48:
        return bands
    # If one side disappears, the next center can fall on either third.
    for shift in (-int(width / 6), int(width / 6)):
        bands += tuple(sorted(frame.payload[i + 3 * shift + k] for i in lower)[4] for k in range(3))
    return bands


_FLANK_COLUMNS = (0.35, 0.20, 0.65, 0.80)
# Keep the paired columns first in each half. Stagger the intermediate
# columns vertically as well so a visible stripe between rows can survive.
# Only individual points use the extra samples, never the paired stripe test.
# Include the outer torso where the last unobstructed patch may sit.
# These columns cannot by themselves qualify as a textured stripe.
_POINT_COLUMNS = (0.275, 0.725, 0.425, 0.575, 0.15, 0.85)
_FLANK_STRIPS = tuple(
    (u, rows)
    for primary, staggered in (
        ((0.55, 0.65, 0.75), (0.60, 0.70, 0.80)),
        ((0.27, 0.37, 0.47), (0.22, 0.32, 0.42)),
    )
    for columns, rows in (
        (_FLANK_COLUMNS, primary),
        (_POINT_COLUMNS, primary),
        (_POINT_COLUMNS, staggered),
    )
    for u in columns
)


def _texture_score(left: tuple[int, ...], right: tuple[int, ...]) -> float:
    # Centre each colour channel to reject uniform clothing of the same colour.
    xx = xy = yy = 0.0
    for channel in range(3):
        a, b = left[channel::3], right[channel::3]
        m, n = sum(a) / len(a), sum(b) / len(b)
        for u, v in zip(a, b, strict=True):
            xx += (u - m) ** 2
            yy += (v - n) ** 2
            xy += (u - m) * (v - n)
    if min(xx, yy) < len(left) * 20**2:
        return 0.0
    return xy / (xx * yy) ** 0.5


def _flanks(frame: FrameEnvelope, box: NormalizedBoundingBox) -> tuple[int, ...]:
    """Transient colour bands on both sides of the torso, without retaining pixels."""
    width = (box.x2 - box.x1) * frame.width
    height = (box.y2 - box.y1) * frame.height
    if width < 40 or height < 120:
        return ()
    samples = []
    pixels = frame.payload
    # At 40px width adjacent columns are only about three pixels apart.
    # Shrink the sampling radius to limit overlap. The lower shirt
    # reference also needs a silhouette at least 120px high.
    # Compute the BGR byte strides once instead of building an offset list
    # and generator per channel for each person on every frame.
    stride = 3 if width < 64 or height < 140 else 6
    vertical = stride * frame.width
    for u, rows in _FLANK_STRIPS:
        x = round(box.x1 * frame.width + u * width)
        for v in rows:
            y = round(box.y1 * frame.height + v * height)
            start = 3 * (y * frame.width + x)
            for i in range(start, start + 3):
                samples.append(
                    sorted(
                        (
                            pixels[i],
                            pixels[i - stride],
                            pixels[i + stride],
                            pixels[i - vertical],
                            pixels[i + vertical],
                        )
                    )[2]
                )
    return tuple(samples)


def _side_changed(
    before: tuple[int, ...],
    after: tuple[int, ...],
    people: tuple[NormalizedDetection, ...],
    index: int,
) -> bool:
    """Reject a matching shirt when both columns on one side strongly disagree."""
    if not before or not after:
        return False

    def changed(start: int) -> bool:
        return (
            sum(
                max(abs(before[i] - after[i]) for i in range(row, row + 3)) > 40
                for row in range(start, start + 9, 3)
            )
            >= 2
        )

    box = people[index].bounding_box
    for side, opposite in ((0, 18), (18, 0)):
        if not (changed(side) and changed(side + 9)):
            continue
        # One neighbour must explain both contradictory columns. Require
        # both opposite columns to remain distinctive and unobstructed.
        if not any(
            k != index
            and _covers_stripe(box, d.bounding_box, side)
            and _covers_stripe(box, d.bounding_box, side + 9)
            for k, d in enumerate(people)
        ):
            return True
        for start in (opposite, opposite + 9):
            if any(
                k != index and _covers_stripe(box, d.bounding_box, start)
                for k, d in enumerate(people)
            ):
                return True
            samples = before[start : start + 9]
            if max(max(samples[k::3]) - min(samples[k::3]) for k in range(3)) < 32:
                return True
            if (
                sum(
                    max(abs(before[i] - after[i]) for i in range(row, row + 3)) <= 16
                    for row in range(start, start + 9, 3)
                )
                < 2
            ):
                return True
    return False


def _covers_stripe(box: NormalizedBoundingBox, other: NormalizedBoundingBox, side: int) -> bool:
    # Include median radius and pixel rounding at the minimum 64 x 140 crop.
    w, h = box.x2 - box.x1, box.y2 - box.y1
    column, rows = _FLANK_STRIPS[side // 9]
    x = box.x1 + column * w
    return (
        other.x1 <= x + 0.04 * w
        and other.x2 >= x - 0.04 * w
        and other.y1 <= box.y1 + (rows[-1] + 0.02) * h
        and other.y2 >= box.y1 + (rows[0] - 0.02) * h
    )


def _covers_flank(box: NormalizedBoundingBox, other: NormalizedBoundingBox, start: int) -> bool:
    """Check the whole sample patch, even for neighbours with tiny overall IoU."""
    # Cover rounding and the two-pixel median radius at the minimum 64x140 size.
    left, right = (0.16, 0.39) if start == 0 else (0.61, 0.84)
    w, h = box.x2 - box.x1, box.y2 - box.y1
    return (
        other.x1 <= box.x1 + right * w
        and other.x2 >= box.x1 + left * w
        and other.y1 <= box.y1 + 0.77 * h
        and other.y2 >= box.y1 + 0.53 * h
    )


def _torso_difference(
    old: NormalizedBoundingBox,
    box: NormalizedBoundingBox,
    previous: tuple[int, ...],
    current: tuple[int, ...],
    iou: float,
    confidence: float,
) -> int:
    """Compare corresponding torso bands only when the crop geometry supports it."""
    color = max(
        (abs(a - b) for a, b in zip(previous[:3], current[:3], strict=False)),
        default=256,
    )
    # Legs coming back into view shift the sampled rows. Require
    # stable upper and side edges before using the lower band.
    width = old.x2 - old.x1
    left, right = abs(box.x1 - old.x1), abs(box.x2 - old.x2)
    extended = (
        iou >= 0.70
        and max(left, right) < 0.1 * width
        and abs(old.y1 - box.y1) < 0.04 * (old.y2 - old.y1)
        and box.y2 - old.y2 > 0.15 * (old.y2 - old.y1)
        and confidence >= 0.5
    )
    if (iou >= 0.88 or extended) and len(previous) >= 6 and len(current) >= 6:
        # A raised arm may hide one band on an otherwise stationary torso.
        lower = max(abs(a - b) for a, b in zip(previous[3:6], current[3:6], strict=True))
        if lower <= 24:
            color = min(lower, color)
    # A side occlusion can move the observed center to the old left/right third.
    # Compare only the still-visible side, never whichever color is closer.
    if (
        len(previous) == 12
        and len(current) >= 6
        and iou >= 0.60
        and 0.60 * width <= box.x2 - box.x1 <= 0.76 * width
        and min(left, right) < 0.08 * width
        and max(abs(box.y1 - old.y1), abs(box.y2 - old.y2)) < 0.06 * (old.y2 - old.y1)
        and confidence >= 0.60
    ):
        side = previous[6:9] if left < right else previous[9:12]
        delta = max(abs(a - b) for a, b in zip(side, current[3:6], strict=True))
        if delta <= 24:
            color = min(delta, color)
    return color


@dataclass(frozen=True, slots=True)
class _Exposed:
    anchors: tuple[NormalizedBoundingBox, ...]
    strips: tuple[tuple[int, int], ...]
    points: tuple[int, ...]
    missing_anchor: NormalizedBoundingBox | None = None
    edge_owner: int | None = None


# Byte offsets in _flanks. A sample can support the track only where it was
# outside every other detection at the original position and on every miss.
_FLANK_POINTS = tuple((u, v) for u, rows in _FLANK_STRIPS for v in rows)


def _visible_points(
    box: NormalizedBoundingBox,
    obstacles: tuple[NormalizedBoundingBox, ...],
    points: tuple[int, ...],
) -> tuple[int, ...]:
    w, h = box.x2 - box.x1, box.y2 - box.y1
    visible = []
    for offset in points:
        u, v = _FLANK_POINTS[offset // 3]
        x, y = box.x1 + u * w, box.y1 + v * h
        if not any(
            other.x1 - 0.04 * w <= x <= other.x2 + 0.04 * w
            and other.y1 - 0.02 * h <= y <= other.y2 + 0.02 * h
            for other in obstacles
        ):
            visible.append(offset)
    return tuple(visible)


def _persistent_points(
    reference: tuple[int, ...], sampled: tuple[int, ...], points: tuple[int, ...]
) -> tuple[int, ...]:
    """Preserve contrast across the waist even when individual strips are plain."""
    if not sampled or len(points) < 4:
        return ()
    stable = tuple(
        i
        for i in points
        if max(reference[i : i + 3]) >= 16
        and min(reference[i : i + 3]) < 240
        and all(abs(reference[j] - sampled[j]) <= 24 for j in range(i, i + 3))
    )
    half = len(reference) // 2
    # Nearby columns on one row can both sample the same thin sliver
    # just outside a new obstruction. Require vertical support in each band.
    for lower_band in (True, False):
        rows = {_FLANK_POINTS[i // 3][1] for i in stable if (i < half) == lower_band}
        if len(rows) < 2:
            return ()
    for channel in range(3):
        values = sorted(reference[i + channel] for i in stable)
        if values[-2] - values[1] < 40:
            continue
        # Samples can all drift toward the same background colour while
        # individually staying within tolerance. Preserve the separation
        # of the original low and high groups at each intermediate frame.
        low = max(sampled[i + channel] for i in stable if reference[i + channel] <= values[1])
        high = min(sampled[i + channel] for i in stable if reference[i + channel] >= values[-2])
        if high - low >= 16:
            return stable
    return ()


@dataclass(slots=True)
class _MutableTrack:
    track_id: int
    detection: NormalizedDetection
    shirt: tuple[int, ...] = field(default=(), repr=False)
    upper: tuple[int, ...] = field(default=(), repr=False)
    lower: tuple[int, ...] = field(default=(), repr=False)
    flanks: tuple[int, ...] = field(default=(), repr=False)
    edge_sample: StripTrace | None = field(default=None, repr=False)
    initial_texture: tuple[int, ...] = field(default=(), repr=False)
    # Indices only. Never persist a crop or carry evidence across a missed frame.
    prior_points: tuple[int, ...] = ()
    rows: tuple[int, ...] = field(default=(), repr=False)
    exposed: _Exposed | None = None
    behind: int | None = None
    lower_required: bool = False
    rejoined_at: datetime | None = None
    missed_frames: int = 0
    confirmation_streak: int = 0
    confirmed: bool = False
    trace: TorsoTrace | None = None
    history: tuple[tuple[datetime, NormalizedBoundingBox], ...] = ()
    motion: tuple[tuple[datetime, NormalizedBoundingBox], ...] = ()

    def predicts(self, captured_at: datetime, box: NormalizedBoundingBox) -> bool:
        """Require two consistent displacements and a close return within 500 ms."""
        if self.missed_frames != 1 or len(self.motion) != 3:
            return False
        (t0, a), (t1, b), (t2, c) = self.motion
        gap = (captured_at - t2).total_seconds()
        first = (t1 - t0).total_seconds()
        last = (t2 - t1).total_seconds()
        if not (0 < first <= 0.25 and 0 < last <= 0.25 and 0 < gap <= min(0.5, 3 * last)):
            return False
        # Both measured centre velocities must independently distinguish the
        # return from a stationary replacement along the same axis. A single
        # jump after a pause or reversal can pass the edge jitter check below.
        tolerance = 0.12
        for lo, hi in (("x1", "x2"), ("y1", "y2")):
            start, middle, end = (
                (getattr(sample, lo) + getattr(sample, hi)) / 2 for sample in (a, b, c)
            )
            previous_shift = (middle - start) * gap / first
            latest_shift = (end - middle) * gap / last
            limit = tolerance * (getattr(c, hi) - getattr(c, lo))
            if (
                previous_shift * latest_shift > 0
                and min(abs(previous_shift), abs(latest_shift)) > limit
            ):
                break
        else:
            return False
        for edge, span in (
            ("x1", c.x2 - c.x1),
            ("x2", c.x2 - c.x1),
            ("y1", c.y2 - c.y1),
            ("y2", c.y2 - c.y1),
        ):
            x, y, z = getattr(a, edge), getattr(b, edge), getattr(c, edge)
            step = z - y
            if abs(step - (y - x) * last / first) > 0.10 * span:
                return False
            shift = step * gap / last
            if abs(shift) > 0.8 * span or abs(getattr(box, edge) - z - shift) > tolerance * span:
                return False
        return True


@dataclass(frozen=True, slots=True)
class _ClippedMotion:
    owner: int
    at: datetime
    x: float
    top: float
    velocity: float
    width: float
    height: float
    band: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class IoUTrackerState:
    source_key: tuple[str, UUID] | None
    camera_external_id: str | None
    last_sequence: int | None
    view_revision: int | None
    next_track_id: int
    tracks: tuple[_MutableTrack, ...]
    segments: SegmentLifecycleState
    dormant: tuple[_MutableTrack, ...] = ()
    clipped: _ClippedMotion | None = None
    hidden: tuple[_MutableTrack, ...] = ()
    composite_ids: frozenset[int] = frozenset()
    pairs: tuple[PairTrace, ...] = ()
    strips: tuple[StripTrace, ...] = ()


class IoUPersonTracker:
    """Track person detections with unambiguous one-to-one IoU association.

    This tracker deliberately tracks only temporal continuity. Its integer track ID
    is not a worker identity and is reset when the stream session changes.
    """

    def __init__(
        self,
        *,
        iou_threshold: float = 0.3,
        max_missed_frames: int = 2,
        person_class_names: frozenset[str] | set[str] = _DEFAULT_PERSON_CLASS_NAMES,
        max_segment_gap: timedelta | None = None,
        association_iou_margin: float | None = None,
        new_track_confidence: float | None = None,
        new_track_confirmation_frames: int = 1,
        require_motion_after_dropout: bool = False,
        continuity_policy: FrameContinuityPolicy | None = None,
    ) -> None:
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be between 0 and 1")
        if max_missed_frames < 0:
            raise ValueError("max_missed_frames must be non-negative")
        if association_iou_margin is not None and (
            type(association_iou_margin) not in (int, float)
            or not isfinite(association_iou_margin)
            or not 0 < association_iou_margin <= 1
        ):
            raise ValueError("association_iou_margin must be finite in (0, 1] or None")
        normalized_names = frozenset(name.casefold() for name in person_class_names)
        if new_track_confidence is not None and (
            type(new_track_confidence) not in (int, float)
            or not isfinite(new_track_confidence)
            or not 0 < new_track_confidence <= 1
        ):
            raise ValueError("new_track_confidence must be finite in (0, 1] or None")
        if not normalized_names:
            raise ValueError("person_class_names must not be empty")
        if (
            type(new_track_confirmation_frames) is not int
            or not 1 <= new_track_confirmation_frames <= 64
        ):
            raise ValueError("new_track_confirmation_frames must be an integer in [1, 64]")

        self._iou_threshold = iou_threshold
        self._max_missed_frames = max_missed_frames
        self._association_iou_margin = association_iou_margin
        self._new_track_confidence = new_track_confidence
        self._confirmation_frames = new_track_confirmation_frames
        self._require_motion_after_dropout = require_motion_after_dropout
        self._person_class_names = normalized_names
        self._source_key: tuple[str, UUID] | None = None
        self._camera_external_id: str | None = None
        self._last_sequence: int | None = None
        self._view_revision: int | None = None
        self._next_track_id = 1
        self._tracks: dict[int, _MutableTrack] = {}
        self._clipped: _ClippedMotion | None = None
        self._dormant: tuple[_MutableTrack, ...] = ()
        self._hidden: tuple[_MutableTrack, ...] = ()
        self._composite_ids: frozenset[int] = frozenset()
        self._pairs: tuple[PairTrace, ...] = ()
        self._strips: tuple[StripTrace, ...] = ()
        self._segments = SegmentLifecycle(
            max_segment_gap=max_segment_gap, continuity_policy=continuity_policy
        )

    def checkpoint_state(self) -> IoUTrackerState:
        """Capture tracker and segment continuity state before an uncommitted frame."""
        return IoUTrackerState(
            source_key=self._source_key,
            camera_external_id=self._camera_external_id,
            last_sequence=self._last_sequence,
            view_revision=self._view_revision,
            next_track_id=self._next_track_id,
            tracks=tuple(replace(track) for track in self._tracks.values()),
            segments=self._segments.checkpoint_state(),
            dormant=self._dormant,
            clipped=self._clipped,
            hidden=self._hidden,
            composite_ids=self._composite_ids,
            pairs=self._pairs,
            strips=self._strips,
        )

    def restore_state(self, state: IoUTrackerState) -> None:
        self._source_key = state.source_key
        self._camera_external_id = state.camera_external_id
        self._last_sequence = state.last_sequence
        self._view_revision = state.view_revision
        self._next_track_id = state.next_track_id
        self._tracks = {track.track_id: replace(track) for track in state.tracks}
        self._dormant = state.dormant
        self._clipped = state.clipped
        self._hidden = state.hidden
        self._composite_ids = state.composite_ids
        self._pairs = state.pairs
        self._strips = state.strips
        self._segments.restore_state(state.segments)

    def update(
        self,
        batch: DetectionBatch,
        *,
        view_revision: int | None = None,
        source_frame: FrameEnvelope | None = None,
    ) -> TrackedFrame:
        """Associate the person detections in ``batch`` with existing tracks."""

        if source_frame is not None and (
            source_frame.width != batch.frame_width
            or source_frame.height != batch.frame_height
            or source_frame.stream_id != batch.stream_id
            or source_frame.session_id != batch.session_id
            or source_frame.camera_external_id != batch.camera_external_id
            or source_frame.captured_at != batch.captured_at
            or source_frame.sequence_number != batch.sequence_number
        ):
            raise ValueError("Visual tracking requires the exact source frame")
        if view_revision is not None and (
            type(view_revision) is not int or not 1 <= view_revision <= 9_007_199_254_740_991
        ):
            raise ValueError("view_revision must be a positive safe integer or None")
        source_key = (batch.stream_id, batch.session_id)
        if self._source_key != source_key:
            self._reset_for_source(source_key)
            self._camera_external_id = batch.camera_external_id
        elif batch.camera_external_id != self._camera_external_id:
            raise ValueError("camera cannot change within a stream session")
        elif self._last_sequence is not None and batch.sequence_number <= self._last_sequence:
            raise ValueError(
                "Detection batches must be supplied in strictly increasing sequence order"
            )

        if self._view_revision != view_revision:
            # Keep the allocation counter: old IDs must not resurrect in this session.
            self._tracks.clear()
        self._view_revision = view_revision
        gap = self._segments.discontinuity_reason(batch, view_revision=view_revision)
        if gap in ("PROFILE_CHANGE", "VIEW_CHANGE") or (gap and self._confirmation_frames > 1):
            # Downstream temporal gates key numeric IDs, so never reuse one across a gap.
            self._tracks.clear()

        person_detections = tuple(
            detection
            for detection in batch.detections
            if detection.class_name.casefold() in self._person_class_names
        )
        prior_boxes = {k: t.detection.bounding_box for k, t in self._tracks.items()}
        dormant, self._dormant = self._dormant, ()
        if gap or source_frame is None:
            dormant = ()
            for track in self._tracks.values():
                track.trace = None
                track.rejoined_at = None
                track.shirt = ()
                track.lower = ()
                track.upper = ()
                track.initial_texture = ()
                track.flanks = ()
                track.prior_points = ()
                track.rows = ()
        visual_pairs = (
            source_frame is not None
            and self._new_track_confidence is None
            and self._association_iou_margin is None
            and self._confirmation_frames == 1
        )
        if visual_pairs:
            person_detections = tuple(
                d
                for d in person_detections
                if not any(
                    _nested_fragment(d, other)
                    or (not gap and self._duplicate_of_stable_person(d, other))
                    for other in person_detections
                )
            )
            if (
                not gap
                and len(person_detections) >= 2
                and len(self._tracks) + len(self._hidden) >= 2
            ):
                person_detections = self._without_composites(
                    person_detections, batch.captured_at, source_frame
                )
        expanded: set[int] = set()
        if (
            visual_pairs
            and source_frame
            and not gap
            and self._require_motion_after_dropout
            and len(person_detections) > 1
            and self._tracks
            and self._iou_threshold == 0.3
        ):
            person_detections, expanded = self._expanded_torsos(
                source_frame, person_detections, dormant
            )
            if any(t.edge_sample for t in self._tracks.values()):
                person_detections, merged = self._edge_duplicates(source_frame, person_detections)
                expanded.update(merged)
        shirts = [
            _shirt(source_frame, d.bounding_box) if source_frame and visual_pairs else ()
            for d in person_detections
        ]
        # Only bridge a single empty frame in an isolated scene. Never predict
        # boxes on absent frames or extend the retired subject segment.
        isolated = len(self._tracks) == 1 and len(person_detections) <= 1
        strong_motion_sample = bool(person_detections) and person_detections[0].confidence >= max(
            0.5, self._new_track_confidence or 0.0
        )
        if gap is not None or not isolated or (person_detections and not strong_motion_sample):
            for prior in self._tracks.values():
                prior.motion = ()
        assignments, retired_track_ids = self._associate(person_detections)
        # Keep all candidates during association so a competing box cannot
        # become unique by deletion. Never restore a missing owner by overlap
        # alone when another person could have taken the same position.
        rejected_returns: set[int] = set()
        if not isolated or self._require_motion_after_dropout:
            for track_id, prior in self._tracks.items():
                if prior.missed_frames:
                    if assignments.pop(track_id, None) is not None:
                        rejected_returns.add(track_id)
                    if not isolated and not visual_pairs:
                        retired_track_ids.add(track_id)
        # A hidden number is eligible only for the next verified pair. Even a
        # unique IoU match must not reclaim it after a failed return.
        pending = {tid for tid, tr in self._tracks.items() if tr.behind is not None}
        if (
            source_frame is not None
            and visual_pairs
            and not gap
            and retired_track_ids
            and self._iou_threshold == 0.3
        ):
            self._clipped_crossing(
                source_frame, person_detections, shirts, retired_track_ids, assignments
            )
        for tid in pending:
            if self._tracks[tid].behind is not None:
                assignments.pop(tid, None)
                retired_track_ids.add(tid)
        display_only: set[int] = set()
        if (
            source_frame is not None
            and visual_pairs
            and not gap
            and self._require_motion_after_dropout
            and self._iou_threshold == 0.3
        ):
            display_only = self._sparse_nested_pairs(
                source_frame, batch, person_detections, shirts, assignments, retired_track_ids
            )
        display_only.update(expanded)
        if visual_pairs and not gap and retired_track_ids:
            recovered = self._close_groups(
                batch,
                person_detections,
                shirts,
                retired_track_ids,
                assignments,
                display_only,
                source_frame,
            )
            retired_track_ids.difference_update(recovered)
            assignments.update(recovered)
        if isolated and strong_motion_sample and not assignments and not retired_track_ids:
            sole = next(iter(self._tracks.values()))
            if sole.predicts(batch.captured_at, person_detections[0].bounding_box):
                assignments[sole.track_id] = 0
        if (
            source_frame
            and visual_pairs
            and self._require_motion_after_dropout
            and not gap
            and retired_track_ids
        ):
            self._retain_exposed_side(
                source_frame, person_detections, assignments, retired_track_ids
            )
        # Retire the evidence segment on the first miss. Only the display number
        # can return, after independent checks on the same foreground neighbour.
        hidden, self._hidden = self._hidden, ()
        if (
            visual_pairs
            and source_frame is not None
            and not gap
            and self._require_motion_after_dropout
            and self._iou_threshold == 0.3
            and self._max_missed_frames == 2
            and (hidden or len(assignments) < len(self._tracks))
        ):
            self._bridge_hidden(
                batch,
                person_detections,
                shirts,
                assignments,
                retired_track_ids,
                hidden,
                source_frame,
            )
        # A merge elsewhere must not erase an independent visual trace.
        # Check before deletion so ambiguous former owners still veto nearby returns.
        if retired_track_ids and source_frame and dormant:
            self._resume_visible(source_frame, dormant, person_detections, assignments)
        for track_id in retired_track_ids:
            del self._tracks[track_id]
        if not retired_track_ids:
            if visual_pairs and not gap:
                self._resume_clipped(batch, person_detections, shirts, assignments)
            if source_frame and visual_pairs and not gap and self._iou_threshold == 0.3:
                self._resume_upper_band(source_frame, person_detections, assignments)
                self._resume_lower_band(source_frame, person_detections, assignments)
            if not gap and (
                not any(t.missed_frames for t in self._tracks.values())
                or (isolated and strong_motion_sample and not self._require_motion_after_dropout)
            ):
                self._resume_isolated(batch, person_detections, assignments)
            if source_frame and dormant:
                self._resume_visible(source_frame, dormant, person_detections, assignments)
        if gap or retired_track_ids or not visual_pairs or source_frame is None:
            self._clipped = None
        elif self._clipped is not None:
            self._crossing_return(source_frame, person_detections, assignments)
        # Close-group and hidden returns both need a last contradiction
        # check. A veto retires the number before new detections are created.
        if source_frame and visual_pairs and self._require_motion_after_dropout:
            for tid, index in tuple(assignments.items()):
                candidate = self._tracks[tid]
                # Even a unique IoU winner can be a different person stepping
                # in front. Do not let a cached side trace revive this number.
                if (
                    not candidate.missed_frames
                    and len(candidate.history) == 3
                    and (
                        _opposite_torso_bands(candidate.shirt, shirts[index])
                        or (
                            (
                                person_detections[index].confidence < 0.5
                                or _edge_replacement(
                                    candidate, person_detections[index].bounding_box, shirts[index]
                                )
                            )
                            and bounding_box_iou(
                                candidate.detection.bounding_box,
                                person_detections[index].bounding_box,
                            )
                            < 0.6
                            and _conflicting_rows(
                                candidate.rows,
                                torso_rows(source_frame, person_detections[index].bounding_box),
                            )
                        )
                    )
                    and tid in prior_boxes
                    and not any(
                        k != tid and _covers_torso_samples(prior_boxes[tid], box)
                        for k, box in prior_boxes.items()
                    )
                    and not any(
                        j != index
                        and _covers_torso_samples(
                            person_detections[index].bounding_box, person.bounding_box
                        )
                        for j, person in enumerate(person_detections)
                    )
                ):
                    del assignments[tid]
                    del self._tracks[tid]
                    self._strips = tuple(trace for trace in self._strips if trace.owner != tid)
                    continue
                # A weak side fragment beside a vanished detection is still
                # displayed, but cannot inherit its number or PPE evidence.
                if (
                    self._iou_threshold == 0.3
                    and len(candidate.history) == 3
                    and _weak_side_fragment(candidate.detection, person_detections[index])
                ):
                    del assignments[tid]
                    del self._tracks[tid]
                    continue
                if (
                    candidate.missed_frames >= 2
                    and candidate.flanks
                    and _side_changed(
                        candidate.flanks,
                        _flanks(source_frame, person_detections[index].bounding_box),
                        person_detections,
                        index,
                    )
                ):
                    del assignments[tid]
                    del self._tracks[tid]
        # A rejected overlap gets one chance at independent visual or
        # motion support. Do not leave a stale rival beside the replacement.
        for tid in rejected_returns.difference(assignments):
            self._tracks.pop(tid, None)
        verified_returns = {t.track_id for t in dormant if t.track_id in assignments}
        matched_detection_indexes = set(assignments.values())
        # The shared-leg frame must not inherit or seed evidence. Keep the
        # display numbers and retire this segment on the following update,
        # including after a checkpoint restore or with delayed admission.
        if self._require_motion_after_dropout and not gap and len(person_detections) > 1:
            extensions = frozenset(
                tid
                for tid, idx in assignments.items()
                if tid in prior_boxes
                and _extends_to_neighbour(prior_boxes[tid], idx, person_detections)
            )
            display_only.update(extensions)
        else:
            extensions = frozenset()

        for track_id, track in tuple(self._tracks.items()):
            detection_index = assignments.get(track_id)
            if detection_index is None:
                if self._clipped and self._clipped.owner == track_id:
                    # Keep only the motion evidence. A stale box must never win IoU.
                    del self._tracks[track_id]
                    continue
                track.missed_frames += 1
                if track.trace and source_frame:
                    trace = track.trace.advance(source_frame)
                    if trace and any(
                        trace.near(
                            source_frame, d.bounding_box, assigned=j in matched_detection_indexes
                        )
                        for j, d in enumerate(person_detections)
                    ):
                        trace = None
                    track.trace = trace
                    # A just-recovered track has no reliable velocity yet. Route
                    # another dropout through the visual gate, never stale IoU.
                    # Live visual tracks need continuous silhouette support
                    # from the first miss. Never fall back to overlap if it breaks.
                    if self._require_motion_after_dropout or len(track.history) == 1:
                        if trace:
                            self._dormant += (track,)
                        del self._tracks[track_id]
                        continue
                    if trace and track.missed_frames == 3:
                        self._dormant += (track,)
                if (
                    (not isolated and not visual_pairs)
                    or self._confirmation_frames > 1
                    or track.missed_frames > self._max_missed_frames
                ):
                    del self._tracks[track_id]
                continue

            if track.missed_frames:
                track.motion = ()
            track.initial_texture = ()
            previous_flanks = track.flanks
            previous_score = track.detection.confidence
            track.detection = person_detections[detection_index]
            track.shirt = shirts[detection_index]
            track.rows = (
                torso_rows(source_frame, track.detection.bounding_box)
                if source_frame and visual_pairs and self._require_motion_after_dropout
                else ()
            )
            track.flanks = (
                _flanks(source_frame, track.detection.bounding_box)
                if source_frame and visual_pairs and self._require_motion_after_dropout
                else ()
            )
            track.prior_points = ()
            if (
                previous_flanks
                and track.flanks
                and not track.missed_frames
                and track_id in prior_boxes
                and min(previous_score, track.detection.confidence) >= 0.6
                and any(
                    i not in matched_detection_indexes
                    and 0.25 <= d.confidence < 0.4
                    and bounding_box_iou(track.detection.bounding_box, d.bounding_box) > 0.2
                    for i, d in enumerate(person_detections)
                )
            ):
                clean = _visible_points(
                    prior_boxes[track_id],
                    tuple(b for k, b in prior_boxes.items() if k != track_id),
                    tuple(range(0, len(previous_flanks), 3)),
                )
                track.prior_points = _persistent_points(previous_flanks, track.flanks, clean)
            track.upper = (
                _body_band(source_frame, track.detection.bounding_box, upper=True)
                if visual_pairs and source_frame
                else ()
            )
            track.lower = (
                _body_band(source_frame, track.detection.bounding_box)
                if visual_pairs and source_frame
                else ()
            )
            prior = () if track.missed_frames else track.history[-2:]
            track.history = (*prior, (batch.captured_at, track.detection.bounding_box))
            if track_id not in verified_returns:
                track.trace = None
            if (
                source_frame
                and len(track.history) == 3
                and self._max_missed_frames == 2
                and self._confirmation_frames == 1
            ):
                trace = TorsoTrace.start(
                    source_frame,
                    track.detection.bounding_box,
                    allow_medium=(
                        visual_pairs
                        and self._require_motion_after_dropout
                        and track.detection.confidence >= 0.5
                    ),
                )
                if (
                    trace is None
                    and visual_pairs
                    and self._require_motion_after_dropout
                    and track.detection.confidence >= 0.25
                    and self._iou_threshold == 0.3
                ):
                    trace = TorsoTrace.moving(source_frame, track.history)
                if trace and not any(
                    j != detection_index and trace.near(source_frame, d.bounding_box)
                    for j, d in enumerate(person_detections)
                ):
                    track.trace = trace
            if (
                source_frame
                and visual_pairs
                and self._require_motion_after_dropout
                and self._iou_threshold == 0.3
                and self._max_missed_frames == 2
                and track.trace is None
                and len(track.history) >= 2
                and track_id not in display_only
                and 0 < (track.history[-1][0] - track.history[-2][0]).total_seconds() <= 0.05
                and bounding_box_iou(track.history[-2][1], track.history[-1][1]) >= 0.8
            ):
                core = TorsoTrace.from_stable_boxes(
                    source_frame,
                    track.detection.bounding_box,
                    allow_large=(
                        len(track.history) == 3
                        and track.detection.confidence >= 0.6
                        and 0 < (track.history[1][0] - track.history[0][0]).total_seconds() <= 0.05
                        and bounding_box_iou(track.history[0][1], track.history[1][1]) >= 0.8
                    ),
                )
                if core and not any(
                    j != detection_index
                    and core.near(
                        source_frame, d.bounding_box, assigned=j in matched_detection_indexes
                    )
                    for j, d in enumerate(person_detections)
                ):
                    track.trace = core
            track.missed_frames = 0
            if not track.confirmed:
                strong = (
                    self._new_track_confidence is None
                    or track.detection.confidence >= self._new_track_confidence
                )
                track.confirmation_streak = (
                    min(self._confirmation_frames, track.confirmation_streak + 1) if strong else 0
                )
                track.confirmed = track.confirmation_streak >= self._confirmation_frames

        display_only.update(self._composite_ids)
        self._composite_ids = extensions
        recovered = {}
        if (
            source_frame
            and visual_pairs
            and not gap
            and self._require_motion_after_dropout
            and self._max_missed_frames == 2
            and self._iou_threshold == 0.3
        ):
            recovered = self._recover_strips(
                source_frame, person_detections, assignments, prior_boxes, (*hidden, *dormant)
            )
            self._recover_pairs(
                source_frame,
                person_detections,
                assignments,
                recovered,
                display_only,
                prior_boxes,
                (*hidden, *dormant),
            )
        else:
            self._strips = ()
            self._pairs = ()
        new_track_ids: set[int] = set()
        for detection_index, detection in enumerate(person_detections):
            if detection_index in matched_detection_indexes:
                continue
            if (
                self._new_track_confidence is not None
                and detection.confidence < self._new_track_confidence
            ):
                continue
            if detection_index in recovered:
                track_id = recovered[detection_index]
                display_only.add(track_id)
                self._dormant = tuple(t for t in self._dormant if t.track_id != track_id)
                self._hidden = tuple(t for t in self._hidden if t.track_id != track_id)
            else:
                track_id = self._next_track_id
                self._next_track_id += 1
            self._tracks[track_id] = _MutableTrack(
                track_id=track_id,
                detection=detection,
                initial_texture=_flanks(source_frame, detection.bounding_box)
                if visual_pairs
                and source_frame
                and self._require_motion_after_dropout
                and any(
                    j != detection_index
                    and bounding_box_iou(detection.bounding_box, p.bounding_box) >= 0.5
                    for j, p in enumerate(person_detections)
                )
                else (),
                shirt=shirts[detection_index],
                confirmation_streak=1,
                confirmed=self._confirmation_frames == 1,
                history=((batch.captured_at, detection.bounding_box),),
            )
            if (
                visual_pairs
                and source_frame
                and self._require_motion_after_dropout
                and self._max_missed_frames == 2
                and self._iou_threshold == 0.3
                and detection.confidence >= 0.35
                and assignments
            ):
                seed = TorsoTrace.initial(source_frame, detection.bounding_box)
                if seed and not any(
                    j != detection_index and seed.near(source_frame, d.bounding_box)
                    for j, d in enumerate(person_detections)
                ):
                    self._tracks[track_id].trace = seed
            new_track_ids.add(track_id)

        # Discard both paths if two unseen silhouettes converge, even if
        # they separate again before the detector produces a new box.
        if len(self._dormant) > 1:
            self._dormant = tuple(
                t
                for t in self._dormant
                if t.trace
                and not any(
                    other is not t and other.trace and t.trace.conflicts(other.trace)
                    for other in self._dormant
                )
            )
        if len(self._tracks) == len(person_detections) == 1 and strong_motion_sample:
            sole = next(iter(self._tracks.values()))
            if sole.confirmed and not sole.missed_frames:
                sole.motion = (*sole.motion[-2:], (batch.captured_at, sole.detection.bounding_box))
        self._last_sequence = batch.sequence_number
        current_track_ids = set(assignments) | new_track_ids
        current_persons = tuple(
            TrackedPerson(track_id=track_id, detection=self._tracks[track_id].detection)
            for track_id in sorted(current_track_ids)
            if self._tracks[track_id].confirmed
        )
        provisional_persons = tuple(
            TrackedPerson(track_id=track_id, detection=self._tracks[track_id].detection)
            for track_id in sorted(current_track_ids)
            if not self._tracks[track_id].confirmed
        )
        return self._segments.observe(
            TrackedFrame(
                batch=batch, persons=current_persons, provisional_persons=provisional_persons
            ),
            view_revision=view_revision,
            ambiguous_track_ids=retired_track_ids | display_only,
        )

    def _recover_pairs(
        self,
        frame: FrameEnvelope,
        people: tuple[NormalizedDetection, ...],
        assigned: dict[int, int],
        recovered: dict[int, int],
        display_only: set[int],
        prior_boxes: dict[int, NormalizedBoundingBox],
        incoming: tuple[_MutableTrack, ...],
    ) -> None:
        boxes = [pixels(frame, p.bounding_box) for p in people]

        def overlaps(a: tuple[int, ...]) -> list[int]:
            x, y, r, z = a
            return [
                i
                for i, (left, top, right, bottom) in enumerate(boxes)
                if left < r and right > x and top < z and bottom > y
            ]

        keep = []
        for trace in self._pairs:
            # Do not append a split or third arrival to a composite segment,
            # even when the proposed pair fails the recovery checks below.
            if trace.missed:
                display_only.add(trace.front)
            if trace.back in assigned or trace.back in recovered.values():
                continue
            near = overlaps(trace.box)
            strong = [i for i in near if people[i].confidence >= 0.75]
            if len(strong) != 1:
                continue
            i = strong[0]
            if set(overlaps(boxes[i])) != set(near) or set(overlaps(trace.rear)).difference(near):
                continue
            if len(near) == 1 and assigned.get(trace.front) == i and trace.missed < 3:
                # A composite can contain evidence from either person even
                # when ordinary IoU keeps the foreground ID. Bound its evidence
                # to this sample, including when visual continuation fails.
                display_only.add(trace.front)
                # Even a failed trace must not carry this composite into the next sample.
                self._composite_ids = self._composite_ids.union((trace.front,))
                advanced = trace.advance(frame, boxes[i])
                if advanced:
                    keep.append(advanced)
            elif (
                len(near) == 2
                and trace.missed in (2, 3)
                and assigned.get(trace.front, i) == i
                and trace.front not in recovered.values()
                and not any(index in near and tid != trace.front for tid, index in assigned.items())
                and not set(near).intersection(recovered)
            ):
                j = next(k for k in near if k != i)
                if (
                    0.25 <= people[j].confidence < 0.5
                    and (confirmed := trace.advance(frame, boxes[i]))
                    and confirmed.fits(frame, boxes[j])
                    and not any(
                        tid not in (trace.front, trace.back) and j in overlaps(pixels(frame, other))
                        for tid, other in prior_boxes.items()
                    )
                    and not any(
                        track.track_id not in (trace.front, trace.back)
                        and j in overlaps(pixels(frame, track.detection.bounding_box))
                        for track in (*incoming, *self._hidden, *self._dormant)
                    )
                    and not any(
                        other.owner not in (trace.front, trace.back) and j in overlaps(other.box)
                        for other in self._strips
                    )
                    and not any(
                        other is not trace and j in overlaps(other.rear) for other in self._pairs
                    )
                    and set(overlaps(boxes[j])) == set(near)
                ):
                    display_only.update((trace.front, trace.back))
                    if trace.front not in assigned:
                        recovered[i] = trace.front
                    recovered[j] = trace.back
        by_index = {i: tid for tid, i in assigned.items()}
        for i, front in by_index.items():
            if people[i].confidence < 0.75 or len(self._tracks[front].history) < 3:
                continue
            near = overlaps(boxes[i])
            if len(near) != 2:
                continue
            j = next(k for k in near if k != i)
            back = by_index.get(j)
            if (
                back is None
                or not 0.25 <= people[j].confidence < 0.5
                or len(self._tracks[back].history) < 3
                or set(overlaps(boxes[j])) != set(near)
            ):
                continue
            seed = PairTrace.seed(frame, front, back, boxes[i], boxes[j])
            if seed:
                keep.append(seed)
        self._pairs = tuple(keep)
        if recovered:
            self._strips = tuple(z for z in self._strips if z.owner not in recovered.values())

    def _recover_strips(
        self,
        frame: FrameEnvelope,
        people: tuple[NormalizedDetection, ...],
        assigned: dict[int, int],
        prior_boxes: dict[int, NormalizedBoundingBox],
        incoming: tuple[_MutableTrack, ...],
    ) -> dict[int, int]:
        """Resolve only unclaimed boxes. A return always starts fresh evidence."""
        boxes = [pixels(frame, p.bounding_box) for p in people]
        occupied = set(assigned.values())
        keep = []
        choices: dict[int, list[int]] = {}
        active = {z.owner: z for z in self._strips if z.owner not in assigned}
        joint = {
            tid
            for tid, z in active.items()
            if z.peers.isdisjoint(assigned)
            and any(
                peer in active and active[peer].missed == z.missed and tid in active[peer].peers
                for peer in z.peers
            )
        }
        alternatives: dict[int, list[int]] = {}
        # Never let an older pair association override a failed joint trace.
        for tid in joint:
            if tid in self._tracks and self._tracks[tid].missed_frames:
                del self._tracks[tid]
        if joint:
            self._dormant = tuple(t for t in self._dormant if t.track_id not in joint)

        for trace in self._strips:
            if trace.owner in assigned or (
                trace.owner not in joint and trace.peers.isdisjoint(assigned)
            ):
                continue
            if trace.lower_only:
                # One independently tracked neighbour must persist for the entire gap.
                peers = trace.peers.intersection(assigned)
                if not peers:
                    continue
                trace = replace(trace, peers=peers)
            projected = trace.project_edge(assigned, boxes)
            if projected is None:
                continue
            trace = projected
            left, top, end, base = trace.box
            # An overlapping rival can disappear before the sole box returns.
            if trace.anchor is not None and (
                any(trace.rival(frame, tid, box) for tid, box in prior_boxes.items())
                or any(
                    trace.rival(frame, t.track_id, t.detection.bounding_box)
                    for t in (*incoming, *self._hidden, *self._dormant)
                )
            ):
                continue
            nearby = [
                i
                for i, (x, y, right, bottom) in enumerate(boxes)
                if i not in occupied
                and abs(x + right - left - end - 2 * trace.dx) < (end - left)
                and abs(y - top - trace.dy) < (base - top) * 0.2
            ]
            if not nearby and trace.missed < 3:
                advanced = trace.follow(frame, boxes, None)
                if advanced:
                    keep.append(advanced)
            elif trace.lower_only:
                # A stationary, partly exposed lower body is useful only when
                # the same neighbour stayed visible and the return is unique.
                if trace.missed not in (2, 3) or len(nearby) != 1 or trace.owner in joint:
                    continue
                i = nearby[0]
                x, y, right, bottom = boxes[i]
                if (
                    people[i].confidence < 0.3
                    or max(abs(x - left), abs(right - end)) > (end - left) * 0.15
                    or abs(bottom - base) > (base - top) * 0.04
                    or abs(y - top) > (base - top) * 0.12
                ):
                    continue
                alternatives[trace.owner] = nearby
                if trace.follow(frame, boxes[:i] + boxes[i + 1 :], boxes[i]):
                    choices.setdefault(i, []).append(trace.owner)
            elif trace.anchor is not None:
                # Do not use the edge to join an immediate split or a crowd.
                if not trace.missed or len(nearby) != 1 or trace.owner in joint:
                    continue
                i = nearby[0]
                peer, side, _ = trace.anchor
                other = boxes[assigned[peer]]
                x, y, right, bottom = boxes[i]
                if (
                    covering_edge(boxes[i], other) != side
                    or people[i].confidence < 0.35
                    or abs(x + right - left - end - 2 * trace.dx) > (end - left) * 0.4
                    or not 0.8 <= (right - x) / (end - left) <= 1.25
                    or not 0.85 <= (bottom - y) / (base - top) <= 1.15
                ):
                    continue
                alternatives[trace.owner] = nearby
                if trace.follow(frame, boxes[:i] + boxes[i + 1 :], boxes[i]):
                    choices.setdefault(i, []).append(trace.owner)
            elif trace.missed in (0, 2, 3) and (
                len(nearby) == 1 or (trace.owner in joint and len(nearby) == 2)
            ):
                alternatives[trace.owner] = nearby
                for i in nearby:
                    x, y, right, bottom = boxes[i]
                    if (
                        people[i].confidence < 0.5
                        or not 0.4 * (end - left) <= right - x <= 1.55 * (end - left)
                        or not 0.8 * (base - top) <= bottom - y <= 1.2 * (base - top)
                    ):
                        continue
                    if trace.missed == 0:
                        # A neighbouring box can make even a near-stationary
                        # detection ambiguous. Require an independently matched
                        # neighbour, one candidate and a tight fit in addition
                        # to the exposed clothing evidence. Reset evidence below.
                        if trace.owner in joint or len(nearby) != 1:
                            continue
                        common = max(0, min(end, right) - max(left, x)) * max(
                            0, min(base, bottom) - max(top, y)
                        )
                        union = (end - left) * (base - top) + (right - x) * (bottom - y) - common
                        if common < 0.8 * union:
                            continue
                    if trace.follow(frame, boxes[:i] + boxes[i + 1 :], boxes[i]):
                        choices.setdefault(i, []).append(trace.owner)
        # Require unambiguous independent matches for both neighbours.
        advanced_ids = {t.owner for t in keep}
        keep = [t for t in keep if t.owner not in joint or not t.peers.isdisjoint(advanced_ids)]
        for tid, i in assigned.items():
            track = self._tracks[tid]
            box = people[i].bounding_box
            track.edge_sample = None
            if len(track.history) == 3 and 32 <= boxes[i][2] - boxes[i][0] < 40:
                # Narrow distant tracks cannot provide the full torso descriptor.
                # Retain just the exposed strip for one adjacent sample.
                covers = [
                    (peer, side)
                    for peer, j in assigned.items()
                    if j != i
                    and people[j].confidence >= 0.7
                    and (side := covering_edge(boxes[i], boxes[j], min_height_ratio=1.8))
                    is not None
                ]
                if len(covers) == 1:
                    peer, side = covers[0]
                    track.edge_sample = StripTrace.start(
                        frame,
                        tid,
                        boxes[i],
                        boxes[:i] + boxes[i + 1 :],
                        frozenset({peer}),
                        anchor=(peer, side, boxes[assigned[peer]][side]),
                        narrow_edge=True,
                    )
            if len(track.history) < 2:
                continue
            weak_seed = people[i].confidence < 0.5
            if weak_seed:
                if len(track.history) != 3 or people[i].confidence < 0.25:
                    continue
                first, middle = (past for _, past in track.history[:-1])
                recent = bounding_box_iou(middle, box)
                span = bounding_box_iou(first, box)
                if recent >= 0.8 and span >= 0.8:
                    bottom = boxes[i][3]
                    stable = frozenset(
                        peer
                        for peer, j in assigned.items()
                        if j != i
                        and len(self._tracks[peer].history) == 3
                        and boxes[j][3] < bottom
                        and bounding_box_iou(box, people[j].bounding_box) > 0.08
                    )
                    if stable:
                        seed = StripTrace.start(
                            frame,
                            tid,
                            boxes[i],
                            boxes[:i] + boxes[i + 1 :],
                            stable,
                            lower_only=True,
                        )
                        if seed:
                            keep.append(seed)
                        continue
                # Gradual box expansion beside a moving edge can reduce endpoint
                # overlap even when both adjacent steps are stable.
                if (
                    people[i].confidence < 0.35
                    or recent < 0.8
                    or span < 0.7
                    or bounding_box_iou(first, middle) < 0.8
                ):
                    continue
            peers = frozenset(
                peer
                for peer, j in assigned.items()
                if i != j and bounding_box_iou(box, people[j].bounding_box) > 0.15
            )
            anchor = None
            if weak_seed and peers:
                continue
            if not peers:
                edges = [
                    (peer, side, boxes[j][side])
                    for peer, j in assigned.items()
                    if i != j and (side := covering_edge(boxes[i], boxes[j])) is not None
                ]
                if len(edges) != 1:
                    continue
                anchor = edges[0]
                if weak_seed and (
                    len(self._tracks[anchor[0]].history) != 3
                    or people[assigned[anchor[0]]].confidence < 0.7
                ):
                    continue
                peers = frozenset({anchor[0]})
            seed = StripTrace.start(
                frame,
                tid,
                boxes[i],
                boxes[:i] + boxes[i + 1 :],
                peers,
                anchor=anchor,
            )
            if seed:
                keep.append(seed)
        self._strips = tuple(keep)
        return resolve_returns(boxes, active, joint, alternatives, choices)

    def _retain_exposed_side(
        self,
        frame: FrameEnvelope,
        people: tuple[NormalizedDetection, ...],
        assigned: dict[int, int],
        retired: set[int],
    ) -> None:
        """Only rescue a stationary rear crop beside an independently matched person."""
        accepted = {}
        for tid in retired:
            t = self._tracks[tid]
            if not t.flanks or len(t.history) != 3 or t.missed_frames or t.behind is not None:
                continue
            if not 0 < (frame.captured_at - t.history[-1][0]).total_seconds() <= 0.05:
                continue
            old = t.detection.bounding_box
            if any(bounding_box_iou(old, b) < 0.85 for _, b in t.history):
                continue
            # An independently tracked passer above the first torso sample
            # in both frames cannot contribute pixels to this association.
            top = old.y1 + 0.28 * (old.y2 - old.y1)
            above = {
                k: j
                for k, j in assigned.items()
                if self._tracks[k].detection.bounding_box.y2 < top
                and people[j].bounding_box.y2 < top
                and bounding_box_iou(old, self._tracks[k].detection.bounding_box) > 0.20
                and len(self._tracks[k].history) == 3
                and not self._tracks[k].missed_frames
                and bounding_box_iou(self._tracks[k].detection.bounding_box, people[j].bounding_box)
                >= 0.85
            }
            rivals = [
                k
                for k, r in self._tracks.items()
                if k != tid
                and k not in above
                and bounding_box_iou(old, r.detection.bounding_box) > 0.20
            ]
            if len(rivals) != 1 or rivals[0] not in assigned:
                continue
            front = people[assigned[rivals[0]]].bounding_box
            candidates = [
                j
                for j, p in enumerate(people)
                if j != assigned[rivals[0]]
                and j not in above.values()
                and bounding_box_iou(old, p.bounding_box) > 0.20
            ]
            if len(candidates) != 1 or candidates[0] in assigned.values():
                continue
            i = candidates[0]
            box = people[i].bounding_box
            if (
                min(t.detection.confidence, people[i].confidence) < 0.40
                or bounding_box_iou(old, box) < 0.93
            ):
                continue
            if above and any(
                max(self._tracks[k].detection.bounding_box.y2, people[j].bounding_box.y2)
                >= box.y1 + 0.28 * (box.y2 - box.y1)
                for k, j in above.items()
            ):
                continue
            if any(
                k != tid
                and k != rivals[0]
                and k not in above
                and bounding_box_iou(box, r.detection.bounding_box) > 0.20
                for k, r in self._tracks.items()
            ):
                continue
            previous = self._tracks[rivals[0]].detection.bounding_box

            def side(b: NormalizedBoundingBox, cover: NormalizedBoundingBox) -> int | None:
                width = b.x2 - b.x1
                if cover.x2 < b.x1 + 0.61 * width:
                    return 18
                if cover.x1 > b.x1 + 0.39 * width:
                    return 0
                return None

            start = side(box, front)
            if start is None or side(old, previous) != start:
                continue
            if any(
                k != tid and _covers_flank(old, r.detection.bounding_box, start)
                for k, r in self._tracks.items()
            ) or any(
                j != i and _covers_flank(box, p.bounding_box, start) for j, p in enumerate(people)
            ):
                continue
            now = _flanks(frame, box)
            if not now:
                continue
            # Require a distinct inner/outer edge at every height. Plain
            # backgrounds and partial matches cannot carry the display ID.
            if (
                all(
                    max(abs(t.flanks[j] - t.flanks[j + 9]) for j in range(row, row + 3)) >= 45
                    for row in range(start, start + 9, 3)
                )
                and max(abs(t.flanks[j] - now[j]) for j in range(start, start + 18)) <= 16
            ):
                accepted[tid] = i
        retired.difference_update(accepted)
        assigned.update(accepted)

    def _bridge_hidden(
        self,
        batch: DetectionBatch,
        people: tuple[NormalizedDetection, ...],
        shirts: list[tuple[int, ...]],
        assigned: dict[int, int],
        retired: set[int],
        hidden: tuple[_MutableTrack, ...],
        frame: FrameEnvelope,
    ) -> None:
        """Keep a display number outside IoU matching during a short two-person merge."""

        def delta(a: tuple[int, ...], b: tuple[int, ...]) -> int:
            return max((abs(x - y) for x, y in zip(a[:3], b[:3], strict=False)), default=256)

        def distinct_lower(
            before: tuple[int, ...], after: tuple[int, ...], other: tuple[int, ...]
        ) -> bool:
            # Similar shoulders need two independent lower patches that
            # agree with their owner and differ from the other person.
            return (
                len(before) == len(after) == len(other) == 12
                and sum(
                    delta(before[k:], after[k:]) <= 24 and delta(after[k:], other[k:]) >= 60
                    for k in (3, 6, 9)
                )
                >= 2
            )

        def supported_lower(
            before: tuple[int, ...],
            after: tuple[int, ...],
            neighbour: tuple[int, ...],
            geometry: tuple[tuple[NormalizedBoundingBox, NormalizedBoundingBox], ...],
        ) -> bool:
            # At short range a crossing can obscure the centre stripe. Require
            # two stable patches when both side patches are available.
            size = min(len(before), len(after))
            if size < 6 or len(neighbour) < 6:
                return False
            patches = (3, 6, 9) if size == 12 else (3,)
            matching = [
                k
                for k in patches
                if delta(before[k:], after[k:]) <= 24 and delta(after[k:], neighbour[3:]) >= 60
            ]
            if len(matching) >= (2 if size == 12 else 1):
                return True
            # A foreground person can cover both the centre and the inner
            # side. Only the outward patch may then corroborate the upper
            # band, and both must be more stable than in the two-patch case.
            if size != 12 or len(matching) != 1 or delta(before, after) > 12:
                return False
            side = matching[0]
            if side == 3 or delta(before[side:], after[side:]) > 12:
                return False
            if side == 9:
                return all(
                    target.x2 - other.x2 >= 0.2 * (target.x2 - target.x1)
                    for target, other in geometry
                )
            return all(
                other.x1 - target.x1 >= 0.2 * (target.x2 - target.x1) for target, other in geometry
            )

        candidates = [
            t
            for tid, t in self._tracks.items()
            if tid not in assigned and not t.missed_frames and t.behind is None
        ]
        for rear in (*hidden, *candidates):
            if len(rear.history) != 3 or not rear.shirt or rear.detection.confidence < 0.25:
                continue
            old = rear.detection.bounding_box
            age = (batch.captured_at - rear.history[-1][0]).total_seconds()
            # Longer occlusion needs independent torso bands. Never use the
            # hidden box as a prediction or continue the old evidence segment.
            intervals = rear.missed_frames + 1
            extended = rear.missed_frames >= 3 or age > 0.05 * intervals
            if extended and (len(rear.shirt) < 6 or rear.detection.confidence < 0.5):
                continue
            if not 0 < age <= min(0.4, 0.1 * intervals) or any(
                bounding_box_iou(old, b) < 0.80 for _, b in rear.history
            ):
                continue
            neighbours = [
                tid
                for tid, t in self._tracks.items()
                if tid != rear.track_id and bounding_box_iou(old, t.detection.bounding_box) > 0.20
            ]
            if rear.exposed is not None and (
                rear.behind is None or len(neighbours) != 1 or neighbours[0] not in assigned
            ):
                self._bridge_exposed(frame, rear, people, assigned, retired, hidden, ())
                continue
            if not neighbours and not rear.missed_frames and rear.trace is None:
                # Light overlap can block an isolated trace without qualifying
                # as an obstruction. Bind to a stable, separately tracked peer.
                peers = [
                    tid
                    for tid, t in self._tracks.items()
                    if tid in assigned
                    and len(t.history) == 3
                    and not t.missed_frames
                    and bounding_box_iou(old, t.detection.bounding_box) > 0
                ]
                if len(peers) == 1:
                    self._bridge_exposed(
                        frame, rear, people, assigned, retired, hidden, (), edge_owner=peers[0]
                    )
                continue
            if len(neighbours) == 2 and not rear.missed_frames:
                self._bridge_exposed(
                    frame,
                    rear,
                    people,
                    assigned,
                    retired,
                    hidden,
                    tuple(self._tracks[k] for k in neighbours),
                )
                continue
            if len(neighbours) != 1:
                continue
            if neighbours[0] not in assigned:
                if not rear.missed_frames:
                    self._bridge_exposed(
                        frame,
                        rear,
                        people,
                        assigned,
                        retired,
                        hidden,
                        (self._tracks[neighbours[0]],),
                    )
                continue
            front_id = neighbours[0]
            front = self._tracks[front_id]
            i = assigned[front_id]
            lower_required = (
                rear.lower_required
                or delta(front.shirt, shirts[i]) > 24
                or delta(rear.shirt, shirts[i]) < 60
            )
            if (
                rear.behind not in (None, front_id)
                or front.missed_frames
                or len(front.history) != 3
                or not shirts[i]
                or not front.shirt
                or bounding_box_iou(front.detection.bounding_box, people[i].bounding_box) < 0.85
                or bounding_box_iou(old, people[i].bounding_box) < 0.25
                or (lower_required and not distinct_lower(front.shirt, shirts[i], rear.shirt))
                or any(
                    t is not rear and bounding_box_iou(old, t.detection.bounding_box) > 0.20
                    for t in hidden
                )
            ):
                if not rear.missed_frames or rear.exposed is not None:
                    self._bridge_exposed(frame, rear, people, assigned, retired, hidden, (front,))
                continue
            others = [
                j
                for j, d in enumerate(people)
                if j != i and bounding_box_iou(old, d.bounding_box) > 0.20
            ]
            if not others and rear.missed_frames < 3:
                # Carry both proofs while available. Never start a second
                # proof halfway through a gap or revive an interrupted one.
                if (not rear.missed_frames or rear.exposed is not None) and self._bridge_exposed(
                    frame,
                    rear,
                    people,
                    assigned,
                    retired,
                    hidden,
                    (front,),
                    behind=front_id,
                    lower_required=lower_required,
                ):
                    continue
                if not rear.missed_frames:
                    retired.add(rear.track_id)
                self._hidden += (
                    replace(
                        rear,
                        behind=front_id,
                        exposed=None,
                        lower_required=lower_required,
                        missed_frames=rear.missed_frames + 1,
                        trace=None,
                    ),
                )
            elif rear.missed_frames and len(others) == 1:
                j = others[0]
                box = people[j].bounding_box
                if (
                    j in assigned.values()
                    or people[j].confidence < 0.30
                    or bounding_box_iou(old, box) < 0.88
                    or (
                        extended
                        and (
                            people[j].confidence < 0.5
                            or len(shirts[j]) < 6
                            or delta(rear.shirt, shirts[j]) > 24
                            or not supported_lower(
                                rear.shirt,
                                shirts[j],
                                shirts[i],
                                (
                                    (old, front.detection.bounding_box),
                                    (box, people[i].bounding_box),
                                ),
                            )
                        )
                    )
                    # A small shift can introduce a third neighbour outside
                    # the old crop. Check uniqueness in both geometries.
                    or any(
                        k not in (i, j) and bounding_box_iou(d.bounding_box, box) > 0.20
                        for k, d in enumerate(people)
                    )
                    or (
                        (lower_required or delta(shirts[j], shirts[i]) < 60)
                        and (
                            people[j].confidence < 0.5
                            or delta(rear.shirt, shirts[j]) > 24
                            or not distinct_lower(rear.shirt, shirts[j], shirts[i])
                        )
                    )
                    or delta(rear.shirt, shirts[j]) > 40
                    # A matching upper band alone cannot rescue an ID when
                    # every independent lower patch contradicts the old crop.
                    or (
                        len(rear.shirt) == len(shirts[j]) == 12
                        and all(delta(rear.shirt[k:], shirts[j][k:]) > 24 for k in (3, 6, 9))
                        and any(delta(rear.shirt[k:], shirts[j][k:]) >= 60 for k in (3, 6, 9))
                    )
                    or (
                        delta(rear.shirt, shirts[j]) > 24
                        and (
                            len(rear.shirt) != 12
                            or len(shirts[j]) != 12
                            or max(abs(rear.shirt[k] - shirts[j][k]) for k in range(6, 12)) > 16
                        )
                    )
                    or any(
                        tid != front_id and bounding_box_iou(t.detection.bounding_box, box) > 0.20
                        for tid, t in self._tracks.items()
                    )
                ):
                    if rear.exposed is not None and not any(
                        k not in (i, j) and bounding_box_iou(d.bounding_box, box) > 0.20
                        for k, d in enumerate(people)
                    ):
                        self._bridge_exposed(frame, rear, people, assigned, retired, hidden, ())
                    continue
                self._tracks[rear.track_id] = replace(
                    rear,
                    exposed=None,
                    behind=None,
                    lower_required=False,
                    rejoined_at=batch.captured_at,
                )
                assigned[rear.track_id] = j

    def _bridge_exposed(
        self,
        frame: FrameEnvelope,
        rear: _MutableTrack,
        people: tuple[NormalizedDetection, ...],
        assigned: dict[int, int],
        retired: set[int],
        hidden: tuple[_MutableTrack, ...],
        neighbours: tuple[_MutableTrack, ...],
        *,
        edge_owner: int | None = None,
        behind: int | None = None,
        lower_required: bool = False,
    ) -> bool:
        """Verify a continuously visible stripe independently of a neighbour ID."""
        old = rear.detection.bounding_box
        if (
            not rear.flanks
            or rear.detection.confidence < 0.5
            or any(
                t is not rear and bounding_box_iou(old, t.detection.bounding_box) > 0.2
                for t in hidden
            )
        ):
            return False
        if rear.exposed is None:
            if (not neighbours and edge_owner is None) or any(t.missed_frames for t in neighbours):
                return False
            points = _visible_points(
                old,
                tuple(t.detection.bounding_box for t in self._tracks.values() if t is not rear),
                tuple(range(0, len(rear.flanks), 3)),
            )
            anchors = tuple(t.detection.bounding_box for t in neighbours)
            # Start with both columns on the exposed side. Once a column
            # loses support it cannot be reintroduced during this dropout.
            columns = tuple(
                i * 9
                for i, (column, _) in enumerate(_FLANK_STRIPS)
                if anchors
                and column in _FLANK_COLUMNS
                and all((column < 0.5) == (anchor.x1 > old.x1) for anchor in anchors)
            )
            columns_with_rows = tuple(
                (side, 0b111)
                for side in columns
                if not any(
                    t is not rear and _covers_stripe(old, t.detection.bounding_box, side)
                    for t in self._tracks.values()
                )
            )
            if len(neighbours) > 1 and any(len(t.history) < 3 for t in neighbours):
                # A recently acquired obstruction cannot support a single stripe.
                columns_with_rows = ()
        else:
            edge_owner = rear.exposed.edge_owner
            columns_with_rows, anchors, points = (
                rear.exposed.strips,
                rear.exposed.anchors,
                rear.exposed.points,
            )
        close = [i for i, d in enumerate(people) if bounding_box_iou(old, d.bounding_box) > 0.2]
        missing = rear.exposed.missing_anchor if rear.exposed else None
        if not rear.missed_frames and len(close) == len(anchors) - 1:
            # A detector can drop the neighbour on the same sample. Only
            # start this path at the first miss. A merged box cannot stand
            # for two anchors, and losing a second anchor ends the proof.
            absent = [
                t.detection
                for t in neighbours
                if not any(
                    bounding_box_iou(t.detection.bounding_box, people[i].bounding_box) >= 0.8
                    for i in close
                )
            ]
            if len(absent) != 1 or absent[0].confidence < 0.25:
                return False
            missing = absent[0].bounding_box
            if bounding_box_iou(old, missing) > 0.65:
                return False
            anchors = tuple(a for a in anchors if a is not missing)
            # A single weak alternate crop can mask the owner's entire torso
            # just before both detections vanish. Only reuse points that were
            # unobstructed before it appeared and persisted under that crop.
            if (
                len(points) < 4
                and rear.prior_points
                and absent[0].confidence < 0.4
                and any(t.detection is absent[0] and len(t.history) == 1 for t in neighbours)
            ):
                points = _visible_points(
                    old,
                    tuple(
                        t.detection.bounding_box
                        for t in self._tracks.values()
                        if t is not rear and t.detection is not absent[0]
                    ),
                    rear.prior_points,
                )

        if edge_owner is not None:
            # Never replace a vanished peer with a different bystander. Without
            # a central obstruction, one stripe is not sufficient evidence.
            peer = assigned.get(edge_owner)
            if (
                peer is None
                or not 0 < bounding_box_iou(old, people[peer].bounding_box) <= 0.2
                or (frame.captured_at - rear.history[-1][0]).total_seconds() > 0.20
            ):
                return False
            columns_with_rows = ()
        if missing is not None:
            if not people:
                return False
            # One textured stripe alone could be static background. Require
            # the same visible points on both bands throughout the gap.
            columns_with_rows = ()
        # Require one unique current box for each remaining obstruction.
        if not len(anchors) <= len(close) <= len(anchors) + 1 + int(missing is not None):
            return False
        fronts: list[int] = []
        for anchor in anchors:
            matches = [i for i in close if bounding_box_iou(anchor, people[i].bounding_box) >= 0.8]
            if len(matches) != 1 or matches[0] in fronts:
                return False
            front = people[matches[0]]
            if (
                front.confidence < 0.25
                or (front.confidence < 0.4 and bounding_box_iou(anchor, front.bounding_box) < 0.85)
                or bounding_box_iou(old, front.bounding_box) > 0.65
            ):
                return False
            fronts.append(matches[0])
        # Keep the missing neighbour's original geometry fixed. If it comes
        # back it masks pixels again, but must never become the rear owner.
        next_anchors = tuple(people[i].bounding_box for i in fronts)
        if missing is not None:
            returning = [
                i for i in close if bounding_box_iou(missing, people[i].bounding_box) >= 0.8
            ]
            if len(returning) > 1 or any(
                i in fronts
                or people[i].confidence < 0.4
                or bounding_box_iou(old, people[i].bounding_box) > 0.65
                for i in returning
            ):
                return False
            fronts.extend(returning)
        close = [i for i in close if i not in fronts]
        if len(close) > 1:
            return False
        sampled = _flanks(frame, old)

        # Intersect support through time. A different pair on the next
        # frame cannot replace a row lost during this dropout.
        supported = []
        for side, mask in columns_with_rows:
            if not sampled or any(
                _covers_stripe(old, d.bounding_box, side)
                for j, d in enumerate(people)
                if j not in close
            ):
                continue
            rows = [
                r
                for r in range(3)
                if mask & (1 << r)
                and all(
                    abs(rear.flanks[i] - sampled[i]) <= 24
                    for i in range(side + 3 * r, side + 3 * r + 3)
                )
            ]
            if len(rows) < 2:
                continue
            colours = [rear.flanks[side + r * 3 : side + r * 3 + 3] for r in rows]
            if max(max(channel) - min(channel) for channel in zip(*colours, strict=True)) >= 32:
                supported.append((side, sum(1 << r for r in rows)))
        obstacles = tuple(d.bounding_box for j, d in enumerate(people) if j not in close)
        points = _persistent_points(rear.flanks, sampled, _visible_points(old, obstacles, points))
        if edge_owner is not None and len(points) < 12:
            return False
        if not supported and not points:
            return False
        if not close:
            if rear.missed_frames >= 3:
                return False
            if not rear.missed_frames:
                retired.add(rear.track_id)
            self._hidden += (
                replace(
                    rear,
                    exposed=_Exposed(
                        next_anchors,
                        tuple(supported),
                        points,
                        missing,
                        edge_owner,
                    ),
                    behind=behind,
                    lower_required=lower_required,
                    missed_frames=rear.missed_frames + 1,
                    trace=None,
                ),
            )
            return True
        j = close[0]
        box = people[j].bounding_box
        overlap = bounding_box_iou(old, box)
        if (
            rear.missed_frames < 1
            or j in assigned.values()
            or people[j].confidence < 0.5
            or overlap < (0.85 if edge_owner is not None else 0.8)
            or (missing is not None and bounding_box_iou(box, missing) > 0.65)
            # The old crop can miss a new neighbour at the returning position.
            # Only the original, uniquely matched obstructions are exempt.
            or any(
                k != j and k not in fronts and bounding_box_iou(box, other.bounding_box) > 0.20
                for k, other in enumerate(people)
            )
            or any(
                bounding_box_iou(box, t.detection.bounding_box) > 0.65
                for t in self._tracks.values()
            )
        ):
            return False
        stripe_matches = any(
            not any(_covers_stripe(box, other, side) for other in obstacles)
            for side, _ in supported
        )
        if not stripe_matches:
            if rear.missed_frames < 2 or not points:
                return False
            returning_points = _persistent_points(
                rear.flanks, _flanks(frame, box), _visible_points(box, obstacles, points)
            )
            if not returning_points:
                return False
            half = len(rear.flanks) // 2
            # A different person in the same position may share a small
            # subset of the old colours. Require broad support at both
            # positions against the last missing frame, before filtering.
            if (
                edge_owner is not None
                and rear.exposed
                and (
                    len(returning_points) < 12
                    or any(
                        4 * sum((i < half) == lower for i in returning_points)
                        < 3 * sum((i < half) == lower for i in rear.exposed.points)
                        for lower in (True, False)
                    )
                )
            ):
                return False
        current = _shirt(frame, box)
        # At the edge of the geometry gate a stationary background patch
        # can outlast a moving person. Require both bands on the actual
        # returning detection, not just pixels in the old rectangle.
        shifted = overlap < 0.88
        tolerance = 12 if shifted else 24
        if (
            min(len(current), len(rear.shirt)) < 6
            or max(abs(a - b) for a, b in zip(current[:6], rear.shirt[:6], strict=True)) > tolerance
        ):
            return False
        self._tracks[rear.track_id] = replace(
            rear, exposed=None, behind=None, lower_required=False, rejoined_at=frame.captured_at
        )
        assigned[rear.track_id] = j
        return True

    def _without_composites(
        self, people: tuple[NormalizedDetection, ...], at: datetime, frame: FrameEnvelope | None
    ) -> tuple[NormalizedDetection, ...]:
        """Reject a box spanning two independently supported people at video rate."""
        prior = [t.detection.bounding_box for t in self._tracks.values()]
        stable = [
            t.detection.bounding_box
            for t in self._tracks.values()
            # A verified return resets velocity and evidence, but is still
            # a supported crop while the next two video samples arrive.
            if (
                len(t.history) == 3
                or (t.rejoined_at is not None and 0 < (at - t.rejoined_at).total_seconds() <= 0.1)
            )
            and not t.missed_frames
            and t.behind is None
            and 0 < (at - t.history[-1][0]).total_seconds() <= 0.05
        ]
        stable.extend(
            t.detection.bounding_box
            for t in self._hidden
            if 0 < (at - t.history[-1][0]).total_seconds() <= 0.15
        )
        if len(stable) < 2:
            return people
        supported = [
            d.bounding_box
            for d in people
            if d.confidence >= 0.25
            and sum(bounding_box_iou(d.bounding_box, b) >= 0.85 for b in stable) == 1
        ]

        def composite(d: NormalizedDetection) -> bool:
            box = d.bounding_box
            w, h = box.x2 - box.x1, box.y2 - box.y1
            if any(bounding_box_iou(box, b) >= 0.85 for b in prior):
                return False
            if d.confidence < 0.30 and sum(bounding_box_iou(box, b) >= 0.50 for b in prior) == 1:
                for owner in supported:
                    height = owner.y2 - owner.y1
                    if (
                        0.68 * height < h <= 0.80 * height
                        and abs(box.y1 - owner.y1) < 0.015 * height
                        and max(abs(box.x1 - owner.x1), abs(box.x2 - owner.x2)) < 0.035 * w
                        and any(bounding_box_iou(owner, b) >= 0.93 for b in stable)
                    ):
                        return True
            if any(bounding_box_iou(box, b) >= 0.75 for b in prior):
                return False
            fronts = [
                front
                for front in supported
                if 0.55 * w <= front.x2 - front.x1 <= 0.72 * w
                and max(abs(front.y1 - box.y1), abs(front.y2 - box.y2)) <= 0.025 * h
            ]
            # A weak union can survive when the narrow front proposal
            # disappears. Use prior geometry solely to veto that union.
            # Require a current rear detection and never emit a predicted box.
            inferred_front = not fronts
            if (
                inferred_front
                and frame
                and self._require_motion_after_dropout
                and d.confidence < 0.55
            ):
                for track in self._tracks.values():
                    b = track.detection.bounding_box
                    if (
                        b not in stable
                        or not track.shirt
                        or track.detection.confidence < 0.35
                        or not 0.55 * w <= b.x2 - b.x1 <= 0.72 * w
                        or max(abs(b.y1 - box.y1), abs(b.y2 - box.y2)) > 0.025 * h
                        or any(bounding_box_iou(b, c) >= 0.75 for c in supported)
                    ):
                        continue
                    sample = _shirt(frame, b)
                    if sample and max(abs(sample[k] - track.shirt[k]) for k in range(3)) <= 20:
                        fronts.append(b)
            if len(fronts) != 1:
                return False
            front = fronts[0]
            # A missed rear detection may still have a visible torso in
            # the exact frame. Do not use it as a synthetic person box.
            backs = supported if d.confidence < 0.70 else []
            if (
                not inferred_front
                and frame
                and self._require_motion_after_dropout
                and d.confidence < 0.75
            ):
                for t in self._tracks.values():
                    b = t.detection.bounding_box
                    if (
                        b.y1 >= box.y1 - 0.15 * h
                        or not t.shirt
                        or bounding_box_iou(b, front) < 0.25
                        or b not in stable
                        or any(bounding_box_iou(b, c) >= 0.75 for c in supported)
                    ):
                        continue
                    sample = _shirt(frame, b)
                    if sample and max(abs(sample[k] - t.shirt[k]) for k in range(3)) <= 10:
                        backs = [*backs, b]
            for back in backs:
                if not (
                    back.y1 < box.y1 - 0.15 * h
                    and abs(back.y2 - box.y2) <= 0.15 * h
                    and min(front.x2, back.x2) - max(front.x1, back.x1) >= 0.15 * w
                ):
                    continue
                if (abs(front.x1 - box.x1) <= 0.04 * w and abs(back.x2 - box.x2) <= 0.11 * w) or (
                    abs(front.x2 - box.x2) <= 0.04 * w and abs(back.x1 - box.x1) <= 0.11 * w
                ):
                    return True
            return False

        return tuple(d for d in people if not composite(d))

    def _edge_duplicates(
        self, frame: FrameEnvelope, people: tuple[NormalizedDetection, ...]
    ) -> tuple[tuple[NormalizedDetection, ...], set[int]]:
        """Collapse proposals differing only behind a stable foreground person."""
        boxes = [pixels(frame, d.bounding_box) for d in people]
        removed: set[int] = set()
        restored: set[int] = set()
        for track in self._tracks.values():
            seed = track.edge_sample
            if not seed or not seed.anchor or track.missed_frames:
                continue
            peer, side, _ = seed.anchor
            front = self._tracks.get(peer)
            if not front or front.missed_frames:
                continue
            matches = [
                i
                for i, d in enumerate(people)
                if d.confidence >= 0.7
                and bounding_box_iou(front.detection.bounding_box, d.bounding_box) >= 0.7
            ]
            if len(matches) != 1:
                continue
            cover = boxes[matches[0]]
            pair = [
                i
                for i, d in enumerate(people)
                if bounding_box_iou(track.detection.bounding_box, d.bounding_box) >= 0.45
            ]
            if len(pair) != 2 or any(
                people[i].confidence > 0.45
                or covering_edge(boxes[i], cover, min_height_ratio=1.8) != side
                for i in pair
            ):
                continue
            small, large = sorted(pair, key=lambda i: boxes[i][2] - boxes[i][0])
            a, b = boxes[small], boxes[large]
            w, h = a[2] - a[0], a[3] - a[1]
            if not (
                1.15 * w <= b[2] - b[0] <= 1.5 * w
                and abs(a[side] - b[side]) <= 0.08 * w
                and max(abs(a[1] - b[1]), abs(a[3] - b[3])) <= 0.06 * h
                and abs(a[side] - cover[side]) >= w * 0.3
            ):
                continue
            if any(
                other is not track
                and any(
                    bounding_box_iou(other.detection.bounding_box, people[i].bounding_box) >= 0.3
                    for i in pair
                )
                for other in self._tracks.values()
            ):
                continue
            if seed.follow(frame, [q for k, q in enumerate(boxes) if k not in pair], b):
                removed.add(small)
                restored.add(track.track_id)
        return tuple(d for i, d in enumerate(people) if i not in removed), restored

    def _expanded_torsos(
        self,
        frame: FrameEnvelope,
        people: tuple[NormalizedDetection, ...],
        dormant: tuple[_MutableTrack, ...],
    ) -> tuple[tuple[NormalizedDetection, ...], set[int]]:
        """Resolve a torso and its taller proposal only for a single visible owner.

        Compare the original footprint, not the newly visible legs. Exclude
        foreground pixels and restart evidence even when the display ID survives.
        """
        discard: set[int] = set()
        owners: set[int] = set()
        for i, short in enumerate(people):
            if short.confidence > 0.4:
                continue
            a = short.bounding_box
            nearby = [
                j
                for j, d in enumerate(people)
                if j != i and bounding_box_iou(a, d.bounding_box) >= 0.3
            ]
            if len(nearby) != 1:
                continue
            j = nearby[0]
            b = people[j].bounding_box
            w, h = b.x2 - b.x1, b.y2 - b.y1
            if not (
                people[j].confidence >= short.confidence + 0.10
                and 0.68 * h < a.y2 - a.y1 <= 0.80 * h
                and abs(a.y1 - b.y1) <= 0.03 * h
                and max(abs(a.x1 - b.x1), abs(a.x2 - b.x2)) <= 0.05 * w
            ):
                continue
            candidates = [
                t
                for t in self._tracks.values()
                if bounding_box_iou(t.detection.bounding_box, a) >= 0.3
            ]
            if len(candidates) != 1:
                continue
            t = candidates[0]
            old = t.detection.bounding_box
            if not (
                len(t.history) == 3
                and not t.missed_frames
                and t.behind is None
                and t.flanks
                and 0 < (frame.captured_at - t.history[-1][0]).total_seconds() <= 0.05
                and bounding_box_iou(old, a) >= 0.8
                and abs(old.y1 - b.y1) <= 0.04 * h
                and b.y1 + (old.y2 - old.y1) <= b.y2
            ):
                continue
            # The legs may belong to a separate person below the torso.
            # Check both proposals and the previous footprint, including
            # temporarily hidden owners, before removing any observation.
            rivals = (
                other.detection.bounding_box
                for other in (*self._tracks.values(), *self._hidden, *dormant)
                if other.track_id != t.track_id
            )
            neighbours = (d.bounding_box for k, d in enumerate(people) if k not in (i, j))
            if any(
                bounding_box_iou(other, candidate) > 0.2
                for other in (*rivals, *neighbours)
                for candidate in (a, b, old)
            ):
                continue
            crop = b.model_copy(update={"y2": b.y1 + (old.y2 - old.y1)})
            current = _flanks(frame, crop)
            if not current:
                continue
            points = _visible_points(
                old,
                tuple(o.detection.bounding_box for o in self._tracks.values() if o is not t),
                tuple(range(0, len(current), 3)),
            )
            points = _visible_points(
                crop, tuple(d.bounding_box for k, d in enumerate(people) if k not in (i, j)), points
            )
            if len(points) * 6 < len(current):
                continue
            before = tuple(t.flanks[p + c] for p in points for c in range(3))
            after = tuple(current[p + c] for p in points for c in range(3))
            if _texture_score(before, after) >= 0.85 and sum(
                abs(u - v) for u, v in zip(before, after, strict=True)
            ) <= 15 * len(before):
                discard.add(i)
                owners.add(t.track_id)
        return tuple(d for i, d in enumerate(people) if i not in discard), owners

    def _duplicate_of_stable_person(
        self, weak: NormalizedDetection, strong: NormalizedDetection
    ) -> bool:
        """Suppress alternate widths of one stationary silhouette, never two established tracks."""
        if weak.confidence > 0.46 or strong.confidence - weak.confidence < 0.09:
            return False
        a, b = weak.bounding_box, strong.bounding_box
        w, h = b.x2 - b.x1, b.y2 - b.y1
        if w > 0.08 or h > 0.3 or abs(a.y1 - b.y1) > 0.03 * h:
            return False
        overlap = min(a.x2, b.x2) - max(a.x1, b.x1)
        if overlap < 0.8 * min(w, a.x2 - a.x1):
            return False
        same_feet = abs(a.y2 - b.y2) <= 0.03 * h and bounding_box_iou(a, b) >= 0.46
        head_only = (
            weak.confidence < 0.3
            and 0.2 * h < a.y2 - a.y1 < 0.32 * h
            and b.x1 <= a.x1 < a.x2 <= b.x2
        )
        # A second crop can truncate the legs while sharing the same head
        # and both sides. Keep close neighbours unless one owner is stable.
        short_crop = (
            weak.confidence < 0.30
            and strong.confidence >= 0.60
            and 0.68 * h < a.y2 - a.y1 <= 0.80 * h
            and max(abs(a.x1 - b.x1), abs(a.x2 - b.x2)) <= 0.10 * w
        )
        if not (same_feet or head_only or short_crop):
            return False
        owners = [
            t
            for t in self._tracks.values()
            if max(bounding_box_iou(t.detection.bounding_box, r) for r in (a, b)) > 0.2
        ]
        if len(owners) != 1 or owners[0].missed_frames or len(owners[0].history) < 3:
            return False
        if short_crop and bounding_box_iou(owners[0].detection.bounding_box, b) < 0.90:
            return False
        return all(bounding_box_iou(prev, b) > 0.48 for _, prev in owners[0].history)

    def _resume_upper_band(
        self,
        frame: FrameEnvelope,
        people: tuple[NormalizedDetection, ...],
        assignments: dict[int, int],
    ) -> None:
        """A silhouette collapses to the shoulders then expands on the next sample."""
        free = set(range(len(people))) - set(assignments.values())
        if not free:
            return
        proposals: dict[int, list[int]] = {}
        for tid, t in self._tracks.items():
            if tid in assignments or t.missed_frames or not t.upper or len(t.history) < 3:
                continue
            (start, first), (_, middle), (at, last) = t.history
            dt = (at - start).total_seconds()
            elapsed = (frame.captured_at - at).total_seconds()
            if not 0 < elapsed <= 0.15 or not elapsed <= dt <= 3 * elapsed:
                continue
            w, h = last.x2 - last.x1, last.y2 - last.y1
            dx = (last.x1 + last.x2 - first.x1 - first.x2) / 2
            earlier = middle.y2 - middle.y1
            if abs(dx) < 0.1 * w or abs(dx) > 2 * w or abs(first.y1 - last.y1) > 0.13 * h:
                continue
            candidates = [
                i
                for i in free
                if abs(people[i].bounding_box.y1 - last.y1) < 0.09 * h
                and abs(people[i].bounding_box.x1 + people[i].bounding_box.x2 - last.x1 - last.x2)
                < 2.3 * w
            ]
            if len(candidates) != 1:
                continue
            i = candidates[0]
            b = people[i].bounding_box
            shift = (b.x1 + b.x2 - last.x1 - last.x2) / 2
            shrink = (
                0.35 * h < b.y2 - b.y1 < 0.5 * h
                and 0.45 * w < b.x2 - b.x1 < 0.8 * w
                and abs(shift) > 0.18 * w
            )
            expand = (
                2 * h < b.y2 - b.y1 < 3 * h
                and 1.15 * w < b.x2 - b.x1 < 2 * w
                and abs(earlier - (b.y2 - b.y1)) < 0.4 * h
                and abs(shift) < 0.45 * w
            )
            if not (people[i].confidence >= 0.3 and dx * shift > 0 and (shrink or expand)):
                continue
            if any(
                other != tid and bounding_box_iou(b, r.detection.bounding_box) > 0.05
                for other, r in self._tracks.items()
            ):
                continue
            band = _body_band(frame, b, upper=True)
            if band and max(abs(a - z) for a, z in zip(t.upper, band, strict=True)) <= 45:
                proposals.setdefault(i, []).append(tid)
        for index, owners in proposals.items():
            if len(owners) == 1:
                assignments[owners[0]] = index
                track = self._tracks[owners[0]]
                at, last = track.history[-1]
                box = people[index].bounding_box
                if self._max_missed_frames == 2 and box.y2 - box.y1 < (last.y2 - last.y1) / 2:
                    center = (box.x1 + box.x2) / 2
                    velocity = (center - (last.x1 + last.x2) / 2) / (
                        frame.captured_at - at
                    ).total_seconds()
                    self._clipped = _ClippedMotion(
                        track.track_id,
                        frame.captured_at,
                        center,
                        box.y1,
                        velocity,
                        last.x2 - last.x1,
                        last.y2 - last.y1,
                        track.upper,
                    )

    def _crossing_return(
        self,
        frame: FrameEnvelope,
        people: tuple[NormalizedDetection, ...],
        assignments: dict[int, int],
    ) -> None:
        """Bridge a short shoulder-only dropout behind already accounted-for neighbours."""
        motion = self._clipped
        assert motion is not None
        age = (frame.captured_at - motion.at).total_seconds()
        if age == 0:
            return
        self._clipped = None
        if not 0 < age <= 0.75 or motion.owner in assignments:
            return
        if set(self._tracks) - {motion.owner} != set(assignments):
            return
        predicted = motion.x + age * motion.velocity
        w, h = motion.width, motion.height
        if not any(
            b.x1 - w < predicted < b.x2 + w and abs(b.y1 - motion.top) < 0.25 * h
            for b in (people[i].bounding_box for i in assignments.values())
        ):
            return
        free = set(range(len(people))) - set(assignments.values())
        if not free:
            self._clipped = motion
            return
        if len(free) != 1:
            return
        index = free.pop()
        d = people[index]
        b = d.bounding_box
        center = (b.x1 + b.x2) / 2
        if not (
            d.confidence >= 0.30
            and (center - motion.x) * motion.velocity > 0
            and abs(center - predicted) < 0.4 * w
            and abs(b.y1 - motion.top) < 0.12 * h
            and 0.5 * w < b.x2 - b.x1 < 1.5 * w
            and 0.65 * h < b.y2 - b.y1 < 1.25 * h
            and all(bounding_box_iou(b, people[j].bounding_box) < 0.4 for j in assignments.values())
        ):
            return
        band = _body_band(frame, b, upper=True)
        if not band or max(abs(a - z) for a, z in zip(motion.band, band, strict=True)) > 40:
            return
        self._tracks[motion.owner] = _MutableTrack(motion.owner, d, missed_frames=1)
        assignments[motion.owner] = index
        # Refine speed from the observed return while preserving the original deadline.
        self._clipped = replace(motion, velocity=(center - motion.x) / age)

    def _resume_lower_band(
        self,
        frame: FrameEnvelope,
        people: tuple[NormalizedDetection, ...],
        assignments: dict[int, int],
    ) -> None:
        """Require an isolated lower edge and same motion despite a large top-edge jump."""
        for tid, t in self._tracks.items():
            if tid in assignments or t.behind is not None:
                continue
            if len(t.history) == 1 and not t.missed_frames:
                # A single clipped leg at the boundary can grow into a full
                # silhouette before ordinary IoU clears its threshold.
                at, a = t.history[0]
                if not 0 < (frame.captured_at - at).total_seconds() <= 0.15:
                    continue
                edge = [
                    i
                    for i, d in enumerate(people)
                    if (
                        min(a.x2, d.bounding_box.x2) > 0.999 or max(a.x1, d.bounding_box.x1) < 0.001
                    )
                ]
                if len(edge) != 1 or edge[0] in assignments.values():
                    continue
                i = edge[0]
                b = people[i].bounding_box
                if (
                    b.x2 - b.x1 < 0.05
                    and t.detection.confidence >= 0.6
                    and people[i].confidence >= 0.7
                    and bounding_box_iou(a, b) >= 0.25
                    and abs(a.y2 - b.y2) < 0.06 * (b.y2 - b.y1)
                    and 2 * (a.y2 - a.y1) < b.y2 - b.y1 < 3 * (a.y2 - a.y1)
                    and not any(
                        j != tid and bounding_box_iou(b, r.detection.bounding_box) > 0
                        for j, r in self._tracks.items()
                    )
                ):
                    assignments[tid] = i
                continue
            if not t.lower or len(t.history) < 2:
                continue
            start, first = t.history[0]
            at, last = t.history[-1]
            dt = (at - start).total_seconds()
            elapsed = (frame.captured_at - at).total_seconds()
            if not 0 < elapsed <= 0.35 or not 0 < dt <= 0.35:
                continue
            w, h = last.x2 - last.x1, last.y2 - last.y1
            dx = (last.x1 + last.x2 - first.x1 - first.x2) / 2
            dy = last.y2 - first.y2

            candidates = [
                i
                for i, d in enumerate(people)
                if i not in assignments.values()
                and abs(d.bounding_box.y2 - last.y2) < 0.24 * h
                and bounding_box_iou(last, d.bounding_box) > 0.09
            ]
            if len(candidates) != 1:
                continue
            i = candidates[0]
            d = people[i]
            b = d.bounding_box
            shift = (b.x1 + b.x2 - last.x1 - last.x2) / 2
            if not (
                d.confidence >= 0.25
                and 0.06 * w <= abs(dx) <= 0.65 * w
                and dx * shift > 0
                and abs(dx * elapsed / dt - shift) < 0.30 * w
                and abs(last.y2 + dy * elapsed / dt - b.y2) < 0.10 * h
                and 0.45 * w < b.x2 - b.x1 < 1.9 * w
                and (0.5 * h < b.y2 - b.y1 < 0.7 * h or 1.65 * h < b.y2 - b.y1 < 2.7 * h)
            ):
                continue
            if any(
                other != tid and bounding_box_iou(b, r.detection.bounding_box) > 0.07
                for other, r in self._tracks.items()
            ):
                continue
            band = _body_band(frame, b)
            if band and max(abs(a - z) for a, z in zip(t.lower, band, strict=True)) <= 40:
                assignments[tid] = i

    def _resume_isolated(
        self,
        batch: DetectionBatch,
        people: tuple[NormalizedDetection, ...],
        assignments: dict[int, int],
    ) -> None:
        """Bridge up to one empty sample only for unopposed, overlapping horizontal motion."""
        if (
            not people
            or len(assignments) == len(people)
            or self._new_track_confidence is not None
            or self._confirmation_frames != 1
        ):
            return
        for tid, t in self._tracks.items():
            if tid in assignments or t.missed_frames > 1 or len(t.history) != 3:
                continue
            (ta, a), (tb, b), (tc, c) = t.history
            dt = (tc - tb).total_seconds()
            gap = (batch.captured_at - tc).total_seconds()
            if not (
                0 < dt <= 0.5
                and 0.5 * dt <= (tb - ta).total_seconds() <= 1.5 * dt
                and 0.6 * dt <= gap <= min(0.8, 2.5 * dt)
            ):
                continue
            dx1 = (b.x1 + b.x2 - a.x1 - a.x2) / 2
            dx2 = (c.x1 + c.x2 - b.x1 - b.x2) / 2
            if dx1 * dx2 <= 0 or not 0.4 * abs(dx1) <= abs(dx2) <= 2.5 * abs(dx1):
                continue
            shift = (dx1 + dx2) * gap / (tc - ta).total_seconds()
            if abs(shift) > c.x2 - c.x1 or not 0 <= c.x1 + shift < c.x2 + shift <= 1:
                continue
            projected = c.model_copy(update=dict(x1=c.x1 + shift, x2=c.x2 + shift))
            candidates = [
                i
                for i, d in enumerate(people)
                if bounding_box_iou(c, d.bounding_box) > 0
                or bounding_box_iou(projected, d.bounding_box) > 0
            ]
            if len(candidates) != 1 or candidates[0] in assignments.values():
                continue
            index = candidates[0]
            current = people[index].bounding_box
            if bounding_box_iou(c, current) <= 0 or bounding_box_iou(projected, current) < max(
                0.4, self._iou_threshold
            ):
                continue
            if any(
                other != tid and bounding_box_iou(track.detection.bounding_box, current) > 0
                for other, track in self._tracks.items()
            ):
                continue
            assignments[tid] = index

    def _resume_visible(
        self,
        frame: FrameEnvelope,
        dormant: tuple[_MutableTrack, ...],
        detections: tuple[NormalizedDetection, ...],
        assignments: dict[int, int],
    ) -> None:
        # Dormant owners never compete in ordinary IoU matching. Only small
        # silhouettes with continuous support can outlive the three-miss window.
        occupied = set(assignments.values())
        for track in dormant:
            previous = track.trace
            if previous is None:
                continue
            distant = previous.distant(frame)
            elapsed = (frame.captured_at - track.history[-1][0]).total_seconds()
            # Restrict larger subjects to brief video-rate dropouts. The old
            # torso location and the returning crop must agree independently.
            if previous.drift and (elapsed > 0.2 or track.missed_frames > 3):
                continue
            if previous.medium and elapsed > 0.20:
                continue
            if not 0 < elapsed <= (2.5 if distant else 1.5):
                continue
            nearby = [
                i
                for i, d in enumerate(detections)
                if previous.near(frame, d.bounding_box, assigned=i in occupied)
            ]
            if not nearby:
                if track.missed_frames >= (6 if distant else 3):
                    continue
                advanced = previous.advance(frame)
                if advanced and not any(
                    advanced.near(frame, d.bounding_box, assigned=j in occupied)
                    for j, d in enumerate(detections)
                ):
                    self._dormant += (
                        replace(track, trace=advanced, missed_frames=track.missed_frames + 1),
                    )
                continue
            if (previous.drift or previous.core_motion) and track.missed_frames < 2:
                continue
            if len(nearby) != 1 or nearby[0] in assignments.values():
                continue
            index = nearby[0]
            candidate = detections[index]

            if candidate.confidence < max(
                self._new_track_confidence or 0.0,
                0.5
                if previous.medium
                or previous.single_sighting
                or (previous.core_motion and previous.h > 0.25 * frame.height)
                else 0.4
                if previous.core_motion
                else 0.3,
            ):
                continue
            if previous.medium:
                # A person beside the trace is safe only if independently
                # accounted for. A new rival in the return frame vetoes reuse.
                established = {
                    assigned_index
                    for tid, assigned_index in assignments.items()
                    if not self._tracks[tid].missed_frames and len(self._tracks[tid].history) == 3
                }
                if any(
                    j != index and j not in established and previous.borders(frame, d.bounding_box)
                    for j, d in enumerate(detections)
                ):
                    continue
            trace = previous.match_return(frame, candidate.bounding_box)
            if not trace or any(
                j != index and trace.near(frame, d.bounding_box, assigned=j in occupied)
                for j, d in enumerate(detections)
            ):
                continue
            if any(
                trace.near(frame, t.detection.bounding_box)
                for tid, t in self._tracks.items()
                if not (previous.drift or previous.core_motion) or tid not in assignments
            ) or any(
                other is not track
                and other.trace
                and other.trace.near(frame, candidate.bounding_box)
                for other in dormant
            ):
                continue
            self._tracks[track.track_id] = replace(
                track, trace=trace if distant and not previous.drift else None
            )
            assignments[track.track_id] = index
            occupied.add(index)

    def _resume_clipped(
        self,
        batch: DetectionBatch,
        people: tuple[NormalizedDetection, ...],
        shirts: list[tuple[int, ...]],
        assignments: dict[int, int],
    ) -> None:
        """A partial upper body behind one independently tracked foreground person."""
        free = set(range(len(people))) - set(assignments.values())
        if not free:
            return
        for tid, track in self._tracks.items():
            if (
                tid in assignments
                or track.missed_frames != 1
                or len(track.history) != 3
                or not track.shirt
            ):
                continue
            (start, first), _, (at, last) = track.history
            elapsed = (batch.captured_at - at).total_seconds()
            dt = (at - start).total_seconds()
            if not 0 < elapsed <= 0.35 or not 0.6 * elapsed <= dt <= 1.5 * elapsed:
                continue
            w, h = last.x2 - last.x1, last.y2 - last.y1
            dx = (last.x1 + last.x2 - first.x1 - first.x2) / 2
            if not 0.10 * w < abs(dx) < 0.8 * w:
                continue
            nearby = [i for i in free if bounding_box_iou(last, people[i].bounding_box) > 0]
            if len(nearby) != 1:
                continue
            i = nearby[0]
            box = people[i].bounding_box
            shift = (box.x1 + box.x2 - last.x1 - last.x2) / 2
            if not (
                people[i].confidence >= 0.5
                and 0.45 * h <= box.y2 - box.y1 <= 0.80 * h
                and 0.5 * w <= box.x2 - box.x1 <= 1.15 * w
                and abs(box.y1 - last.y1) <= 0.06 * h
                and shift * dx > 0
                and abs(shift - dx * elapsed / dt) <= 0.5 * w
                and shirts[i]
                and max(abs(a - b) for a, b in zip(track.shirt[:3], shirts[i][:3], strict=True))
                <= 32
            ):
                continue
            rivals = [
                j
                for j, d in enumerate(people)
                if j != i and bounding_box_iou(box, d.bounding_box) > 0
            ]
            if len(rivals) != 1:
                continue
            foreground = rivals[0]
            owners = [
                t
                for t in self._tracks
                if t != tid and bounding_box_iou(self._tracks[t].detection.bounding_box, box) > 0
            ]
            if len(owners) != 1 or assignments.get(owners[0]) != foreground:
                continue
            front = people[foreground].bounding_box
            if (
                front.y1 > box.y1 + 0.15 * h
                and bounding_box_iou(front, self._tracks[owners[0]].detection.bounding_box) >= 0.7
            ):
                assignments[tid] = i
                free.remove(i)

    @staticmethod
    def _consistent_step(track: _MutableTrack, box: NormalizedBoundingBox, at: datetime) -> bool:
        if len(track.history) != 3 or track.missed_frames > 1:
            return False
        (start, a), (_, b), (end, c) = track.history
        dt = (end - start).total_seconds()
        gap = (at - end).total_seconds()
        if not 0 < dt <= 0.6 or not 0.3 * dt <= gap <= min(0.45, 1.1 * dt):
            return False
        x0, x1, x2, x3 = ((p.x1 + p.x2) / 2 for p in (a, b, c, box))
        if (x1 - x0) * (x2 - x1) <= 0 or (x2 - x1) * (x3 - x2) <= 0:
            return False
        width = c.x2 - c.x1
        return abs(x3 - x2 - (x2 - x0) * gap / dt) < 0.35 * width and abs(x3 - x2) < width

    def _clipped_crossing(
        self,
        frame: FrameEnvelope,
        people: tuple[NormalizedDetection, ...],
        shirts: list[tuple[int, ...]],
        retired: set[int],
        assignments: dict[int, int],
    ) -> None:
        """Resolve a converging pair when one upper body disappears for one sample."""

        def center(b: NormalizedBoundingBox) -> float:
            return (b.x1 + b.x2) / 2

        def delta(a: tuple[int, ...], b: tuple[int, ...]) -> int:
            return max((abs(x - y) for x, y in zip(a[:3], b[:3], strict=False)), default=256)

        def prefers(
            sample: tuple[int, ...], expected: tuple[int, ...], rival: tuple[int, ...]
        ) -> bool:
            # Require separation both on the worst channel and across all three.
            if not sample or not expected or not rival:
                return False
            advantage = sum(
                abs(a - b) - abs(c - b)
                for a, b, c in zip(rival[:3], sample[:3], expected[:3], strict=True)
            )
            return delta(expected, sample) + 5 <= delta(rival, sample) and advantage >= 20

        for rear_id in sorted(retired):
            if rear_id not in retired:
                continue
            rear = self._tracks[rear_id]
            if (
                len(rear.history) != 3
                or not rear.shirt
                or (rear.missed_frames and rear.behind is None)
            ):
                continue
            back = rear.detection.bounding_box
            bw = back.x2 - back.x1
            if not 0.05 <= back.y2 - back.y1 <= 0.20 or bw > 0.12:
                continue
            old_x = center(rear.history[0][1])
            drift = center(back) - old_x
            if not max(0.5 / frame.width, 0.025 * bw) <= abs(drift) <= bw:
                continue
            candidates = [
                j for j, d in enumerate(people) if bounding_box_iou(back, d.bounding_box) > 0.15
            ]
            if len(candidates) not in (1, 2) or set(candidates).intersection(assignments.values()):
                continue
            owners = {
                t
                for t, tr in self._tracks.items()
                if any(
                    bounding_box_iou(tr.detection.bounding_box, people[j].bounding_box) > 0.20
                    for j in candidates
                )
            }
            if len(owners) != 2 or rear_id not in owners or not owners <= retired:
                continue
            front_id = (owners - {rear_id}).pop()
            front = self._tracks[front_id]
            if (
                rear.behind not in (None, front_id)
                or front.missed_frames
                or len(front.history) != 3
            ):
                continue
            box = front.detection.bounding_box
            fw, fh = box.x2 - box.x1, box.y2 - box.y1
            if not (
                0.4 * fh < back.y2 - back.y1 < 0.7 * fh
                and 0.55 * fw < bw < 0.9 * fw
                and abs(back.y1 - box.y1) < 0.16 * fh
                and drift * (center(box) - center(front.history[0][1])) < 0
                and drift * (center(box) - center(back)) > 0
                and delta(rear.shirt, front.shirt) >= 10
                and 0 < (frame.captured_at - rear.history[-1][0]).total_seconds() <= 0.45
            ):
                continue
            if any(
                j not in candidates and bounding_box_iou(box, d.bounding_box) >= self._iou_threshold
                for j, d in enumerate(people)
            ):
                continue
            visible = [
                j
                for j in candidates
                if people[j].confidence >= 0.55
                and bounding_box_iou(box, people[j].bounding_box)
                > (
                    0.50
                    if self._consistent_step(front, people[j].bounding_box, frame.captured_at)
                    else 0.60
                )
                and abs(people[j].bounding_box.y2 - box.y2) < 0.08 * fh
                and abs(people[j].bounding_box.x2 - people[j].bounding_box.x1 - fw) < 0.2 * fw
                and (center(people[j].bounding_box) - center(box)) * drift < 0
                and delta(front.shirt, shirts[j]) <= 30
            ]
            if len(visible) != 1:
                continue
            i = visible[0]
            if len(candidates) == 1:
                if rear.behind is not None or not prefers(shirts[i], front.shirt, rear.shirt):
                    continue
                rear.behind = front_id
                rear.trace = None
            else:
                j = next(k for k in candidates if k != i)
                new = people[j].bounding_box
                shift = center(new) - center(back)
                if not (
                    people[j].confidence >= 0.30
                    and shift * drift > 0
                    and abs(shift) < 0.75 * bw
                    and abs(new.y1 - back.y1) < 0.06 * fh
                    and 0.80 * bw <= new.x2 - new.x1 <= 1.2 * bw
                    and 0.80 * fh <= new.y2 - new.y1 <= 1.2 * fh
                    and (center(new) - center(people[i].bounding_box)) * drift > 0
                ):
                    continue
                side = _shirt(frame, new, center=0.30 if drift < 0 else 0.70)
                if delta(rear.shirt, side) > 22 or not prefers(side, rear.shirt, front.shirt):
                    continue
                # During the split, the center can still show the person in front.
                shirts[j] = side
                rear.behind = None
                assignments[rear_id] = j
            assignments[front_id] = i
            retired.difference_update(owners)

    def _retain_foreground(
        self,
        batch: DetectionBatch,
        people: tuple[NormalizedDetection, ...],
        shirts: list[tuple[int, ...]],
        group: set[int],
        indexes: set[int],
        edges: dict[int, set[int]],
        result: dict[int, int],
    ) -> None:
        # A weak split on a neighbour must not retire a separately visible
        # foreground person. Never resolve the remainder by elimination.
        for tid in group:
            track = self._tracks[tid]
            if track.missed_frames or not track.history or not track.shirt:
                continue
            age = (batch.captured_at - track.history[-1][0]).total_seconds()
            # Short histories have no velocity estimate. Only bridge consecutive
            # high-rate frames with stronger evidence in both directions.
            recent = len(track.history) < 3
            if not 0 < age <= (0.05 if recent else 0.15):
                continue
            old = track.detection.bounding_box
            for i in edges[tid]:
                d = people[i]
                box = d.bounding_box
                overlap = bounding_box_iou(old, box)
                if overlap < (0.85 if recent else 0.80) or not shirts[i]:
                    continue

                difference = _torso_difference(
                    old, box, track.shirt, shirts[i], overlap, d.confidence
                )
                # A short central occlusion may leave both lateral bands visible.
                # Require distinct sides so a uniform background cannot confirm a return.
                sides_match = (
                    not recent
                    and age <= 0.05
                    and overlap >= 0.95
                    and track.detection.confidence >= 0.35
                    and d.confidence >= 0.25
                    and difference <= 48
                    and len(track.shirt) == len(shirts[i]) == 12
                    and max(abs(track.shirt[k] - track.shirt[k + 3]) for k in range(6, 9)) >= 48
                    and max(abs(track.shirt[k] - shirts[i][k]) for k in range(6, 12))
                    <= (16 if difference <= 12 else 12)
                )
                # Permit one brief confidence dip on a stationary, previously
                # strong owner. A rival crop must still lose the reciprocal checks.
                if d.confidence < 0.35 and not (
                    age <= 0.05
                    and (
                        sides_match
                        or (
                            d.confidence >= 0.28
                            and track.detection.confidence >= 0.50
                            and difference <= 12
                        )
                    )
                    and overlap >= 0.92
                    and not any(
                        j != i
                        and bounding_box_iou(people[j].bounding_box, old) >= 0.60
                        and not (
                            sides_match
                            and difference <= 12
                            and shirts[j]
                            and max(abs(shirts[j][k] - shirts[i][k]) for k in range(3)) >= 60
                        )
                        for j in indexes
                    )
                    and not any(
                        bounding_box_iou(self._tracks[t].detection.bounding_box, box) >= 0.60
                        for t in group - {tid}
                    )
                ):
                    continue

                # Require a clear winner against both current proposals and
                # prior owners. Otherwise a weak alternate crop on two successive
                # frames can veto a strong match even after losing in both directions.
                confidence = min(d.confidence, track.detection.confidence)
                bands = (track.shirt, shirts[i])
                if any(
                    _competes(people[j], old, shirts[j], age, overlap, confidence, bands)
                    for j in indexes - {i}
                ):
                    continue
                if any(
                    _competes(
                        self._tracks[t].detection,
                        box,
                        self._tracks[t].shirt,
                        age,
                        overlap,
                        confidence,
                        bands,
                    )
                    for t in group - {tid}
                ):
                    continue
                if difference <= 24 or sides_match:
                    result[tid] = i
                    break

    def _exposed_after_split(
        self,
        frame: FrameEnvelope,
        people: tuple[NormalizedDetection, ...],
        tid: int,
        i: int,
        owners: tuple[tuple[int, int], ...],
        *,
        crossing: bool,
    ) -> bool:
        """A widening small box can put its centre on background after a crossing."""
        track = self._tracks[tid]
        old, box = track.detection.bounding_box, people[i].bounding_box
        h, w = old.y2 - old.y1, box.x2 - box.x1
        if (
            track.missed_frames
            or len(track.shirt) != 3
            or min(track.detection.confidence, people[i].confidence) < 0.6
            or (not crossing and not 1.4 <= w / (old.x2 - old.x1) <= 2)
            or max(abs(box.y1 - old.y1), abs(box.y2 - old.y2)) > (0.12 if crossing else 0.1) * h
            or any(
                k != i and bounding_box_iou(box, p.bounding_box) > (0.2 if crossing else 0.05)
                for k, p in enumerate(people)
            )
        ):
            return False
        neighbours = [
            k
            for k, t in self._tracks.items()
            if k != tid
            and (
                bounding_box_iou(old, t.detection.bounding_box) > 0
                or bounding_box_iou(box, t.detection.bounding_box) > 0
            )
        ]
        if len(neighbours) != 1:
            return False
        other = neighbours[0]
        j = dict(owners).get(other)
        prior = self._tracks[other].detection.bounding_box
        if (
            j is None
            or bounding_box_iou(prior, people[j].bounding_box) < 0.7
            or prior.y1 > old.y1 - 0.3 * h
            or bounding_box_iou(old, prior) <= 0
        ):
            return False
        # Both patches must be clear of the other box and agree with the former torso.
        rightward = box.x1 + box.x2 > old.x1 + old.x2
        rival = people[j].bounding_box
        if rival.x2 <= box.x1 + 0.2 * w and rightward:
            centers = (0.25, 0.35)
        elif (
            rival.x1 >= box.x2 - 0.2 * w
            and not rightward
            or crossing
            and rightward
            and rival.x2 <= box.x1 + 0.55 * w
        ):
            centers = (0.65, 0.75)
        elif crossing and not rightward and rival.x1 >= box.x2 - 0.55 * w:
            centers = (0.25, 0.35)
        else:
            return False
        for reference in (self._tracks[other].shirt, _shirt(frame, rival)):
            if (
                len(reference) != 3
                or max(abs(x - y) for x, y in zip(track.shirt, reference, strict=True)) < 70
            ):
                return False
        for center in centers:
            band = _shirt(frame, box, center=center)
            if (
                len(band) != 3
                or max(abs(x - y) for x, y in zip(track.shirt, band, strict=True)) > 32
            ):
                return False
        return True

    @staticmethod
    def _consistent_exposed_edge(
        track: _MutableTrack, box: NormalizedBoundingBox, at: datetime
    ) -> bool:
        """For a dropped sample, check the trailing edge of a narrowing silhouette."""
        if len(track.history) != 3 or track.missed_frames:
            return False
        (start, a), (middle, b), (end, c) = track.history
        dt = (end - start).total_seconds()
        gap = (at - end).total_seconds()
        if not 0.15 < gap <= 0.25 or not 0.6 * dt <= gap <= 1.2 * dt:
            return False
        if not 0.3 * dt <= (middle - start).total_seconds() <= 0.7 * dt:
            return False
        width = c.x2 - c.x1
        if (
            not width < b.x2 - b.x1 <= a.x2 - a.x1 + 0.05 * width
            or not 1.2 * width <= box.x2 - box.x1 <= 1.8 * width
        ):
            return False
        # The opposite edge stalled during the approach, so the centre
        # velocity underestimates travel once the detector widens again.
        sign = 1 if box.x1 + box.x2 > c.x1 + c.x2 else -1
        x0, x1, x2, x3 = (v.x1 if sign == 1 else -v.x2 for v in (a, b, c, box))
        leading = [v.x2 if sign == 1 else -v.x1 for v in (a, b, c)]
        return (
            max(leading) - min(leading) < 0.2 * width
            and x0 < x1 < x2 < x3
            and abs(x1 - x0 - (x2 - x0) * (middle - start).total_seconds() / dt) < 0.15 * width
            and 0.25 * width < x3 - x2 < width
            and abs(x3 - x2 - (x2 - x0) * gap / dt) < 0.2 * width
        )

    @staticmethod
    def _crossing_step(track: _MutableTrack, box: NormalizedBoundingBox, at: datetime) -> bool:
        """Check the visible trailing edge when a crossing spans several capture slots."""
        if track.missed_frames or len(track.history) != 3:
            return False
        (start, a), (middle, b), (end, c) = track.history
        dt = (end - start).total_seconds()
        gap = (at - end).total_seconds()
        if not 0 < dt <= 0.4 or not 0.25 < gap <= 0.4:
            return False
        width = c.x2 - c.x1
        h = c.y2 - c.y1
        if not 0.65 * width <= box.x2 - box.x1 <= 1.75 * width or any(
            max(abs(q.y1 - c.y1), abs(q.y2 - c.y2)) > 0.12 * h for q in (a, b, box)
        ):
            return False
        right = box.x1 + box.x2 > c.x1 + c.x2
        x0, x1, x2, x3 = (q.x1 if right else -q.x2 for q in (a, b, c, box))
        return (
            x0 < x1 < x2 < x3
            and 0.2 * width < x2 - x0
            and abs(x1 - x0 - (x2 - x0) * (middle - start).total_seconds() / dt) < 0.15 * width
            and abs(x3 - x2 - (x2 - x0) * gap / dt) < 0.35 * width
            and x3 - x2 <= 1.6 * width
        )

    def _sparse_nested_pairs(
        self,
        frame: FrameEnvelope,
        batch: DetectionBatch,
        people: tuple[NormalizedDetection, ...],
        shirts: list[tuple[int, ...]],
        assigned: dict[int, int],
        retired: set[int],
    ) -> set[int]:
        """Recover a moving lower box when the taller composite already has an owner."""
        display_only: set[int] = set()
        free = set(range(len(people))).difference(assigned.values())
        if not free or not assigned:
            return display_only
        owners = tuple(assigned.items())
        for tid in sorted(self._tracks.keys() - assigned.keys() - retired):
            t = self._tracks[tid]
            if not t.history:
                continue
            elapsed = (batch.captured_at - t.history[-1][0]).total_seconds()
            if not 0.15 < elapsed <= 0.4:
                continue
            if elapsed > 0.25:
                candidates = [
                    i
                    for i in free
                    if self._crossing_step(t, people[i].bounding_box, batch.captured_at)
                ]
            else:
                candidates = [
                    i
                    for i in free
                    if 0.2
                    <= bounding_box_iou(t.detection.bounding_box, people[i].bounding_box)
                    < self._iou_threshold
                    and (
                        self._consistent_step(t, people[i].bounding_box, batch.captured_at)
                        or self._consistent_exposed_edge(
                            t, people[i].bounding_box, batch.captured_at
                        )
                    )
                ]
            if len(candidates) != 1:
                continue
            i = candidates[0]
            # A free detection can still have two plausible incoming paths.
            # Never break this tie by iteration order.
            if elapsed > 0.25 and any(
                k != tid
                and k not in assigned
                and self._crossing_step(other, people[i].bounding_box, batch.captured_at)
                for k, other in self._tracks.items()
            ):
                continue
            nested = [
                (k, j)
                for k, j in owners
                if bounding_box_iou(people[i].bounding_box, people[j].bounding_box) > 0.55
            ]
            if (
                not nested
                and (
                    elapsed > 0.25
                    or self._consistent_step(t, people[i].bounding_box, batch.captured_at)
                )
                and self._exposed_after_split(
                    frame, people, tid, i, owners, crossing=elapsed > 0.25
                )
            ):
                assigned[tid] = i
                display_only.add(tid)
                free.remove(i)
                continue
            if len(nested) != 1:
                continue
            owner, j = nested[0]
            if owner in display_only or self._lower_owner(
                batch, people, shirts, {tid, owner}, {i, j}, sparse=True
            ) != (tid, i):
                continue
            assigned[tid] = i
            display_only.update((tid, owner))
            free.remove(i)
        return display_only

    def _lower_owner(
        self,
        batch: DetectionBatch,
        people: tuple[NormalizedDetection, ...],
        shirts: list[tuple[int, ...]],
        group: set[int],
        indexes: set[int],
        *,
        sparse: bool = False,
    ) -> tuple[int, int] | None:
        """Protect only the visible lower person when two small proposals nest."""
        tid, other = sorted(group, key=lambda k: -self._tracks[k].detection.bounding_box.y1)
        i, j = sorted(indexes, key=lambda k: -people[k].bounding_box.y1)
        t, rival = self._tracks[tid], self._tracks[other]
        old, prior = t.detection.bounding_box, rival.detection.bounding_box
        box, alternate = people[i].bounding_box, people[j].bounding_box
        h = old.y2 - old.y1
        if (
            len(t.history) != 3
            or t.missed_frames
            or rival.missed_frames
            or not 0
            < (gap := (batch.captured_at - t.history[-1][0]).total_seconds())
            <= (0.4 if sparse else 0.25)
            or (
                gap > 0.15
                and not self._consistent_step(t, box, batch.captured_at)
                and not (
                    sparse
                    and (
                        self._consistent_exposed_edge(t, box, batch.captured_at)
                        or self._crossing_step(t, box, batch.captured_at)
                    )
                )
            )
            or min(t.detection.confidence, people[i].confidence) < 0.50
            or bounding_box_iou(old, box) < (0.2 if sparse else 0.40)
            or max(abs(old.y1 - box.y1), abs(old.y2 - box.y2)) > 0.10 * h
            or min(old.y1 - prior.y1, box.y1 - alternate.y1) < 0.30 * h
            or not (
                (abs(old.y2 - prior.y2) < 0.05 * h and bounding_box_iou(old, prior) > 0.55)
                or (
                    abs(box.y2 - alternate.y2) < 0.05 * h
                    and bounding_box_iou(box, alternate) > 0.55
                )
            )
            or any(len(band) != 3 for band in (t.shirt, rival.shirt, shirts[i], shirts[j]))
            or any(
                k not in indexes and bounding_box_iou(d.bounding_box, box) > 0.20
                for k, d in enumerate(people)
            )
            or any(
                k not in group and bounding_box_iou(r.detection.bounding_box, old) > 0.20
                for k, r in self._tracks.items()
            )
        ):
            return None

        def delta(a: tuple[int, ...], b: tuple[int, ...]) -> int:
            return max(abs(x - y) for x, y in zip(a, b, strict=True))

        if delta(t.shirt, shirts[i]) > 40 or any(
            delta(a, b) < 70 for a in (t.shirt, shirts[i]) for b in (rival.shirt, shirts[j])
        ):
            return None
        return tid, i

    def _keep_shifted_numbers(
        self,
        batch: DetectionBatch,
        people: tuple[NormalizedDetection, ...],
        shirts: list[tuple[int, ...]],
        pending: set[int],
        occupied: set[int],
        frame: FrameEnvelope,
    ) -> dict[int, int]:
        """Preserve display numbers only on adjacent frames with two stable torso bands."""
        kept: dict[int, int] = {}
        for tid in pending:
            track = self._tracks[tid]
            if (
                track.behind is not None
                or track.missed_frames
                or not track.history
                or len(track.shirt) < 6
                or not 0 < (batch.captured_at - track.history[-1][0]).total_seconds() <= 0.05
            ):
                continue
            old = track.detection.bounding_box
            for idx, detection in enumerate(people):
                if idx in occupied or len(shirts[idx]) < 6:
                    continue
                box = detection.bounding_box
                overlap = bounding_box_iou(old, box)
                scores = (track.detection.confidence, detection.confidence)
                # For two weak samples require a tighter fit than for one weak
                # sample beside a strong one. Never continue the evidence segment.
                weak = min(scores) < 0.35 or max(scores) < 0.45
                if overlap < 0.65:
                    continue
                sample = shirts[idx]
                # A shortened box moves both sampling rows up even if the
                # torso stays put. Sample at the previous height only while
                # both previous bands are still inside this detection.
                h, w = old.y2 - old.y1, old.x2 - old.x1
                anchored = (
                    len(track.history) >= 2
                    and overlap >= 0.75
                    and detection.confidence >= 0.4
                    and 0.75 * h <= box.y2 - box.y1 <= 0.90 * h
                    and abs(box.y1 - old.y1) <= 0.04 * h
                    and max(abs(box.x1 - old.x1), abs(box.x2 - old.x2)) <= 0.1 * w
                )
                if anchored:
                    sample = _shirt(frame, old)
                    if len(sample) < 6:
                        continue
                elif weak and overlap < (
                    0.70 if min(scores) >= 0.30 and max(scores) >= 0.50 else 0.80
                ):
                    continue
                # For a stationary crop with distinct flanks, the middle can
                # belong to an occluder. Require both previous sides as well.
                if (
                    weak
                    and overlap >= 0.95
                    and len(track.shirt) == 12
                    and max(abs(track.shirt[k] - track.shirt[k + 3]) for k in range(6, 9)) >= 48
                    and (
                        len(shirts[idx]) != 12
                        or any(abs(track.shirt[k] - shirts[idx][k]) > 32 for k in range(6, 12))
                    )
                ):
                    continue
                tolerance = 16 if weak and not anchored else 18
                if any(abs(track.shirt[k] - sample[k]) > tolerance for k in range(6)):
                    continue
                # Check every competitor in both directions, including assigned owners.
                # A prior assignment must never turn a tie into a unique match.
                limit = min(0.50, overlap - 0.25)

                rivals = (
                    (bounding_box_iou(old, other.bounding_box), shirts[j])
                    for j, other in enumerate(people)
                    if j != idx
                )
                owners = (
                    (bounding_box_iou(box, other.detection.bounding_box), other.shirt)
                    for key, other in self._tracks.items()
                    if key != tid
                )
                # A close rival needs clear separation in both colour bands
                # from both frames, in addition to a strong geometric lead.
                if any(
                    (
                        (weak or anchored)
                        and iou >= self._iou_threshold
                        and not _distinct_bands(rival, track.shirt, sample)
                    )
                    or iou >= limit
                    and (
                        len(track.history) < 2
                        or min(scores) < 0.5
                        or overlap < 0.80
                        or iou >= min(0.65, overlap - 0.20)
                        or not _distinct_bands(rival, track.shirt, sample)
                    )
                    for competitors in (rivals, owners)
                    for iou, rival in competitors
                ):
                    continue
                kept[tid] = idx
                break
        return kept

    def _nested_return(
        self, frame: FrameEnvelope, group: set[int], detection: NormalizedDetection
    ) -> tuple[bool, int | None]:
        """Resolve a dominant box and a weaker inner crop collapsing to one.

        Only the display ID can persist. A colour match at the centre alone
        must not rescue a replacement when both silhouettes are plausible.
        """
        outer, inner = sorted(
            (self._tracks[t] for t in group), key=lambda t: t.detection.bounding_box.x1
        )
        a, b = outer.detection.bounding_box, inner.detection.bounding_box
        current = detection.bounding_box
        if not (
            outer.detection.confidence >= 0.75
            and bounding_box_iou(a, b) >= 0.5
            and detection.confidence >= 0.75
            and a.x1 < b.x1 < b.x2 < a.x2
            and abs(a.y1 - b.y1) <= 0.08 * (a.y2 - a.y1)
            and abs(a.y2 - b.y2) <= 0.08 * (a.y2 - a.y1)
            and bounding_box_iou(a, current) >= 0.9
            and bounding_box_iou(b, current) <= 0.75
            and all(
                not t.missed_frames
                and len(t.history) == 1
                and 0 < (frame.captured_at - t.history[0][0]).total_seconds() <= 0.05
                for t in (outer, inner)
            )
        ):
            return False, None
        if inner.detection.confidence >= 0.45:
            return True, None
        now = _flanks(frame, current)
        if not now or not outer.initial_texture or not inner.initial_texture:
            return True, None
        # Correlation removes channel means. A different shirt can share the
        # same pattern, or static edges can dominate a plain torso. Check raw
        # colour in the middle independently of the surrounding silhouettes.
        core = [3 * i for i, (x, _) in enumerate(_FLANK_POINTS) if 0.3 < x < 0.7]
        for channel in range(3):
            changes = [outer.initial_texture[i + channel] - now[i + channel] for i in core]
            if abs(sum(changes)) > 24 * len(core) or sum(map(abs, changes)) > 40 * len(core):
                return True, None
        score = _texture_score(outer.initial_texture, now)
        if score >= 0.75 and score - _texture_score(inner.initial_texture, now) >= 0.15:
            return True, outer.track_id
        return True, None

    def _close_groups(
        self,
        batch: DetectionBatch,
        people: tuple[NormalizedDetection, ...],
        shirts: list[tuple[int, ...]],
        retired: set[int],
        assigned: dict[int, int],
        display_only: set[int],
        frame: FrameEnvelope | None,
    ) -> dict[int, int]:
        """Require a complete set of reciprocal winners. Splits and merges retire the group."""
        edges = {}
        owners: dict[int, set[int]] = {}
        blocked = set(assigned.values())
        for tid, track in self._tracks.items():
            if tid in assigned or track.behind is not None:
                continue
            old = track.detection.bounding_box
            edges[tid] = set()
            for idx, d in enumerate(people):
                if idx in blocked:
                    continue
                overlap = bounding_box_iou(old, d.bounding_box)
                if overlap > 0 and (
                    overlap >= self._iou_threshold
                    or (
                        self._iou_threshold <= 0.3
                        and self._consistent_step(track, d.bounding_box, batch.captured_at)
                    )
                ):
                    edges[tid].add(idx)
                    owners.setdefault(idx, set()).add(tid)
        result = {}
        for group, indexes in self._components(edges, owners):
            if not group.intersection(retired):
                continue
            if (
                self._require_motion_after_dropout
                and frame
                and len(group) == 2
                and len(indexes) == 1
            ):
                idx = next(iter(indexes))
                handled, winner = self._nested_return(frame, group, people[idx])
                if handled:
                    if winner is not None:
                        display_only.add(winner)
                        result[winner] = idx
                    continue
            self._retain_foreground(batch, people, shirts, group, indexes, edges, result)
            if (
                self._require_motion_after_dropout
                and len(group) == len(indexes) == 2
                and not group.intersection(result)
            ):
                lower = self._lower_owner(batch, people, shirts, group, indexes)
                if lower is not None and lower[1] not in result.values():
                    display_only.add(lower[0])
                    result[lower[0]] = lower[1]
                    continue
            if len(group) < 2 or len(group) != len(indexes):
                continue
            scores = {}
            for t in group:
                track = self._tracks[t]
                old = track.detection.bounding_box
                if (
                    not track.shirt
                    or not 0 < (batch.captured_at - track.history[-1][0]).total_seconds() <= 0.45
                ):
                    break
                for i in edges[t]:
                    d = people[i]
                    box = d.bounding_box
                    iou = bounding_box_iou(old, box)
                    color = _torso_difference(old, box, track.shirt, shirts[i], iou, d.confidence)
                    top = abs(old.y1 - box.y1) / min(old.y2 - old.y1, box.y2 - box.y1)
                    moving = self._consistent_step(track, box, batch.captured_at)
                    clipped = max(old.y2 - old.y1, box.y2 - box.y1) >= 1.4 * min(
                        old.y2 - old.y1, box.y2 - box.y1
                    )
                    compatible = (
                        iou >= 0.50
                        or (track.missed_frames and color <= 30 and iou >= self._iou_threshold)
                        or (iou >= 0.36 and top <= 0.06 and color <= 32 and clipped)
                        or (moving and color <= 42 and (iou >= self._iou_threshold or top <= 0.10))
                    )
                    partial = (
                        clipped
                        and box.y2 < old.y2
                        and top <= 0.05
                        and color <= 20
                        and (
                            iou >= 0.48
                            or (
                                iou >= 0.40
                                and color <= 14
                                and abs(box.x1 - old.x1) + abs(box.x2 - old.x2)
                                < 0.25 * (old.x2 - old.x1)
                            )
                        )
                        and d.confidence >= 0.28
                    )
                    if (
                        # Geometry alone can dominate a stale mutual match.
                        # After two misses use the same colour tolerance as
                        # the exposed-strip return path.
                        color <= (24 if track.missed_frames >= 2 else 54)
                        and top <= 0.2
                        and (d.confidence >= 0.3 or partial)
                        and compatible
                    ):
                        # With feet hidden, area IoU penalizes the correct shorter
                        # box. Require horizontal agreement and a stable upper edge.
                        if clipped and top <= 0.05 and color <= 20 and box.y2 < old.y2:
                            horizontal = (min(box.x2, old.x2) - max(box.x1, old.x1)) / (
                                max(box.x2, old.x2) - min(box.x1, old.x1)
                            )
                            if horizontal >= 0.8:
                                iou = (iou + horizontal) / 2
                        scores[t, i] = iou - 0.5 * top - color / 255 + (0.2 if moving else 0)
                    else:
                        scores[t, i] = -1.0
            if len(scores) != sum(len(edges[t]) for t in group):
                continue
            matches = self._separated_components(scores, 0.18)
            if (
                all(t not in result or result[t] == i for t, i in matches.items())
                and len(matches) == len(group)
                and all(scores[t, i] > 0.15 for t, i in matches.items())
            ):
                result.update(matches)
        if frame and self._require_motion_after_dropout and self._iou_threshold == 0.3:
            shifted = self._keep_shifted_numbers(
                batch,
                people,
                shirts,
                retired.difference(result),
                blocked.union(result.values()),
                frame,
            )
            display_only.update(shifted)
            result.update(shifted)
        return result

    def _associate(
        self, detections: tuple[NormalizedDetection, ...]
    ) -> tuple[dict[int, int], set[int]]:
        if self._new_track_confidence is None:
            return self._match(detections)
        high = tuple(
            i for i, d in enumerate(detections) if d.confidence >= self._new_track_confidence
        )
        low = tuple(
            i for i, d in enumerate(detections) if d.confidence < self._new_track_confidence
        )
        high_matches, retired = self._match(tuple(detections[i] for i in high))
        assignments = {track: high[index] for track, index in high_matches.items()}
        remaining = set(self._tracks) - assignments.keys() - retired
        # Removing an assigned owner must not make its competing weak box look unique.
        blocked_boxes = tuple(detections[i].bounding_box for i in high) + tuple(
            self._tracks[track].detection.bounding_box for track in set(self._tracks) - remaining
        )
        low = tuple(
            i
            for i in low
            if not any(
                (overlap := bounding_box_iou(detections[i].bounding_box, box)) > 0
                and overlap >= self._iou_threshold
                for box in blocked_boxes
            )
        )
        low_matches, low_retired = self._match(
            tuple(detections[i] for i in low), eligible_track_ids=remaining
        )
        assignments.update((track, low[index]) for track, index in low_matches.items())
        return assignments, retired | low_retired

    def _match(
        self,
        detections: tuple[NormalizedDetection, ...],
        *,
        eligible_track_ids: set[int] | None = None,
    ) -> tuple[dict[int, int], set[int]]:
        candidates: list[tuple[int, int]] = []
        scores: dict[tuple[int, int], float] = {}
        for track_id, track in self._tracks.items():
            if eligible_track_ids is not None and track_id not in eligible_track_ids:
                continue
            for detection_index, detection in enumerate(detections):
                iou = bounding_box_iou(track.detection.bounding_box, detection.bounding_box)
                # Zero overlap provides no continuity, even at the lowest threshold.
                if iou > 0 and iou >= self._iou_threshold:
                    candidates.append((track_id, detection_index))
                    if self._association_iou_margin is not None:
                        scores[track_id, detection_index] = iou

        track_counts = Counter(track_id for track_id, _ in candidates)
        detection_counts = Counter(index for _, index in candidates)
        assignments = {
            track_id: index
            for track_id, index in candidates
            if track_counts[track_id] == 1 and detection_counts[index] == 1
        }
        if self._association_iou_margin is not None:
            assignments.update(self._separated_components(scores, self._association_iou_margin))
        # Retire ambiguous owners permanently: a later frame must not resurrect
        # their pending PPE/Zone state after a crossing, merge or split.
        retired_track_ids = set(track_counts) - assignments.keys()
        return assignments, retired_track_ids

    @staticmethod
    def _components(
        by_track: Mapping[int, Collection[int]], by_detection: Mapping[int, Collection[int]]
    ) -> Iterator[tuple[set[int], set[int]]]:
        remaining = set(by_track)
        while remaining:
            pending = {min(remaining)}
            tracks: set[int] = set()
            indexes: set[int] = set()
            while pending:
                track = pending.pop()
                if track in tracks:
                    continue
                tracks.add(track)
                for index in by_track[track]:
                    indexes.add(index)
                    pending.update(set(by_detection[index]) - tracks)
            remaining.difference_update(tracks)
            yield tracks, indexes

    def _separated_components(
        self, scores: dict[tuple[int, int], float], margin: float
    ) -> dict[int, int]:
        """Opt-in geometric evidence only; incomplete or weak components still retire."""
        by_track: dict[int, dict[int, float]] = {}
        by_detection: dict[int, dict[int, float]] = {}
        for (track_id, index), score in scores.items():
            by_track.setdefault(track_id, {})[index] = score
            by_detection.setdefault(index, {})[track_id] = score

        def separated_best(values: dict[int, float]) -> int | None:
            ranked = sorted(values.items(), key=lambda item: (-item[1], item[0]))
            if len(ranked) == 1 or ranked[0][1] - ranked[1][1] > margin:
                return ranked[0][0]
            return None

        best_track = {track: separated_best(values) for track, values in by_track.items()}
        best_detection = {index: separated_best(values) for index, values in by_detection.items()}
        accepted: dict[int, int] = {}
        for tracks, indexes in self._components(by_track, by_detection):
            matches = {
                track: index
                for track in tracks
                if (index := best_track[track]) is not None and best_detection[index] == track
            }
            # A high-scoring survivor must not inherit an unresolved merge/split component.
            if len(matches) == len(tracks) == len(indexes):
                accepted.update(matches)
        return accepted

    def _reset_for_source(self, source_key: tuple[str, UUID]) -> None:
        self._dormant = ()
        self._hidden = ()
        self._composite_ids = frozenset()
        self._clipped = None
        self._strips = ()
        self._pairs = ()
        self._source_key = source_key
        self._last_sequence = None
        self._next_track_id = 1
        self._tracks.clear()


__all__ = ["IoUPersonTracker", "bounding_box_iou"]
