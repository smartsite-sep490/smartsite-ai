"""Short, per-stream display continuity using only exposed clothing samples."""

from dataclasses import dataclass, field, replace
from datetime import datetime

from smartsite_ai.inference.models import NormalizedBoundingBox
from smartsite_ai.ingestion.envelope import FrameEnvelope

Rect = tuple[int, int, int, int]
Point = tuple[int, int, int, int, int]


def pixels(frame: FrameEnvelope, b: NormalizedBoundingBox) -> Rect:
    return (
        round(b.x1 * frame.width),
        round(b.y1 * frame.height),
        round(b.x2 * frame.width),
        round(b.y2 * frame.height),
    )


def _blocked(x: int, y: int, boxes: list[Rect]) -> bool:
    return any(left <= x <= right and top <= y <= bottom for left, top, right, bottom in boxes)


@dataclass(frozen=True, slots=True)
class StripTrace:
    """Fixed reference for a short detector gap, never for identifying a worker.

    Seed only from non-overlapping pixels. A blocked sample is excluded from
    the comparison, never replaced by pixels from the foreground person.
    """

    owner: int
    box: Rect
    at: datetime
    peers: frozenset[int]
    sequence: int
    size: tuple[int, int]
    points: tuple[Point, ...] = field(repr=False)
    dx: int = 0
    dy: int = 0
    missed: int = 0

    @classmethod
    def start(
        cls, frame: FrameEnvelope, owner: int, box: Rect, others: list[Rect], peers: frozenset[int]
    ) -> "StripTrace | None":
        left, top, end, base = box
        w, h = end - left, base - top
        if w < 40 or h < 110:
            return None
        points = []
        for j in range(3, 14):
            x = left + round(w * j / 16)
            for k in range(7, 25):
                y = top + round(h * k / 32)
                if not _blocked(x, y, others):
                    i = 3 * (y * frame.width + x)
                    points.append(
                        (x, y, frame.payload[i], frame.payload[i + 1], frame.payload[i + 2])
                    )
        if (
            len(points) < 18
            or max(max(v[c] for v in points) - min(v[c] for v in points) for c in (2, 3, 4)) < 55
        ):
            return None
        return cls(
            owner,
            box,
            frame.captured_at,
            peers,
            frame.sequence_number,
            (frame.width, frame.height),
            tuple(points),
        )

    def follow(
        self, frame: FrameEnvelope, others: list[Rect], target: Rect | None
    ) -> "StripTrace | None":
        if frame.sequence_number != self.sequence + 1 or (frame.width, frame.height) != self.size:
            return None
        if not 0 < (frame.captured_at - self.at).total_seconds() <= 0.05:
            return None
        left, top, end, base = self.box
        w, h = end - left, base - top
        sx = max(1, round(w * 0.035))
        sy = max(1, round(h * 0.012))
        # Only boxes intersecting the search envelope can hide a point.
        others = [
            (x, y, right, bottom)
            for x, y, right, bottom in others
            if x <= end + self.dx
            and right >= left + self.dx
            and y <= base + self.dy
            and bottom >= top + self.dy
        ]
        best = None
        data = frame.payload
        # Require both absolute and relative support as neighbours move.
        min_count = max(16, len(self.points) * 0.30)
        xs = {point[0] for point in self.points}
        for a in (0, -1, 1, -2, 2, -3, 3):
            dx = self.dx + a * sx
            # Compute column occlusion once for all vertical offsets.
            columns = {x: [(lo, hi) for x1, lo, x2, hi in others if x1 <= x + dx <= x2] for x in xs}
            for j in (0, -1, 1, -2, 2):
                dy = self.dy + j * sy
                count = total = good = 0
                matches = []
                for x, y, c0, c1, c2 in self.points:
                    u, v = x + dx, y + dy
                    if not (0 <= u < frame.width and 0 <= v < frame.height):
                        continue
                    if target and not (target[0] < u < target[2] and target[1] < v < target[3]):
                        continue
                    if columns[x] and any(lo <= v <= hi for lo, hi in columns[x]):
                        continue
                    i = 3 * (v * frame.width + u)
                    error = abs(data[i] - c0) + abs(data[i + 1] - c1) + abs(data[i + 2] - c2)
                    count += 1
                    total += min(error, 180)
                    if error <= 60:
                        good += 1
                        matches.append((c0, c1, c2, data[i], data[i + 1], data[i + 2]))
                if (
                    count < min_count
                    or good < count * (0.80 if target and count <= 40 else 0.60)
                    or total > count * (54 if target else 60)
                ):
                    continue
                score = total / count + abs(a) + abs(j)
                if (best is None or score < best[0]) and _distinctive(matches):
                    best = score, dx, dy
        if best is None:
            return None
        return replace(
            self,
            at=frame.captured_at,
            sequence=frame.sequence_number,
            dx=best[1],
            dy=best[2],
            missed=self.missed + 1,
        )


def _distinctive(matches: list[tuple[int, int, int, int, int, int]]) -> bool:
    # A flat patch of dark clothing can fit another uniform. Require the
    # same spatial contrast in the same channel at multiple points.
    for c in range(3):
        ref = sorted(m[c] for m in matches)
        if ref[-2] - ref[1] < 40:
            continue
        low = [m[c + 3] for m in matches if m[c] <= ref[1]]
        high = [m[c + 3] for m in matches if m[c] >= ref[-2]]
        if sum(high) / len(high) - sum(low) / len(low) >= 30:
            return True
    return False
