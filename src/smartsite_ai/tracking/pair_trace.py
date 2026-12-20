"""Conservative display-only recovery for a pair collapsing into one proposal."""

from dataclasses import dataclass, replace
from datetime import datetime

from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.tracking.strip_trace import Rect


def _signature(frame: FrameEnvelope, box: Rect, side: int) -> tuple[int, ...]:
    left, top, right, bottom = box
    result = []
    for dx in (5, 12, 52, 65):
        x = left + round((right - left) * (dx if side < 0 else 100 - dx) / 100)
        for dy in (27, 31, 35, 39, 43, 47, 51):
            y = top + round((bottom - top) * dy / 100)
            i = (y * frame.width + x) * 3
            result.extend(frame.payload[i : i + 3])
    return tuple(result)


def _exposed(
    frame: FrameEnvelope, front: Rect, back: Rect, side: int, *, outer: bool = False
) -> tuple[int, ...]:
    # Sample a narrow strip strictly outside the foreground, even if most
    # of the rear detection is hidden. Never infer its colour from the cover.
    lo, hi = (back[0], front[0]) if side < 0 else (front[2] + 1, back[2])
    if hi - lo < (12 if outer else 6):
        return ()
    result = []
    for row in range(29, 48, 3):
        y = back[1] + round((back[3] - back[1]) * row / 100)
        start = 3 * (y * frame.width + (hi - 5 if (side < 0) != outer else lo))
        strip = frame.payload[start : start + 15]
        result.extend(sum(strip[c::3]) // 5 for c in range(3))
    return tuple(result)


def _error(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    return sum(abs(x - y) for x, y in zip(a, b, strict=True)) / len(a)


def _same_center(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
    # Folds and shadows can darken one side of the shirt. Require the same
    # channel differences and limit the average change in brightness.
    if _error(a, b) <= 26:
        return True
    if _error(a, b) > 45:
        return False
    delta = [x - y for x, y in zip(a, b, strict=True)]
    return (
        sum(max(delta[i : i + 3]) - min(delta[i : i + 3]) for i in range(0, len(delta), 3))
        <= 14 * 16
    )


@dataclass(frozen=True, slots=True)
class PairTrace:
    front: int
    back: int
    box: Rect
    side: int
    sample: tuple[int, ...]
    exposed: tuple[int, ...]
    outer: tuple[int, ...]
    rear: Rect
    at: datetime
    sequence: int
    size: tuple[int, int]
    missed: int = 0

    @classmethod
    def seed(
        cls, frame: FrameEnvelope, front: int, back: int, a: Rect, b: Rect
    ) -> "PairTrace|None":
        x, y, r, z = a
        w, h = r - x, z - y
        if (
            w < 48
            or h < 110
            or not 0.5 * w <= b[2] - b[0] <= w
            or not 0.9 * h <= b[3] - b[1] <= 1.1 * h
            or abs(b[1] - y) > 0.12 * h
        ):
            return None
        shift = (b[0] + b[2] - x - r) / 2
        if not 0.25 * w <= abs(shift) <= 0.6 * w:
            return None
        side = -1 if shift < 0 else 1
        sample = _signature(frame, a, side)
        if _error(sample[:42], sample[42:]) < 45 or max(sample[:42]) - min(sample[:42]) < 60:
            return None
        exposed = _exposed(frame, a, b, side)
        if not exposed or _error(exposed, sample[42:63]) < 35:
            return None
        return cls(
            front,
            back,
            a,
            side,
            sample,
            exposed,
            _exposed(frame, a, b, side, outer=True),
            b,
            frame.captured_at,
            frame.sequence_number,
            (frame.width, frame.height),
        )

    def advance(self, frame: FrameEnvelope, a: Rect) -> "PairTrace|None":
        x, y, r, z = self.box
        if (
            self.sequence + 1 != frame.sequence_number
            or self.size != (frame.width, frame.height)
            or not 0 < (frame.captured_at - self.at).total_seconds() <= 0.05
            or max(abs(a[0] - x), abs(a[2] - r)) > 0.13 * (r - x)
            or max(abs(a[1] - y), abs(a[3] - z)) > 0.05 * (z - y)
        ):
            return None
        sample = _signature(frame, a, self.side)
        if (
            _error(sample[:42], sample[42:]) < 40
            or _error(sample[:42], self.sample[:42]) > 26
            or not _same_center(sample[42:], self.sample[42:])
        ):
            return None
        return replace(
            self,
            at=frame.captured_at,
            sequence=frame.sequence_number,
            box=a,
            rear=(
                self.rear[0] + a[0] - x,
                self.rear[1] + a[1] - y,
                self.rear[2] + a[0] - x,
                self.rear[3] + a[1] - y,
            ),
            missed=self.missed + 1,
        )

    def fits(self, frame: FrameEnvelope, b: Rect) -> bool:
        x, y, r, z = self.box
        w, h = r - x, z - y
        outer = _exposed(frame, self.box, b, self.side, outer=True)
        if outer and (not self.outer or _error(outer, self.outer) > 40):
            return False
        exposed = _exposed(frame, self.box, b, self.side)
        if (
            not exposed
            # A uniformly coloured patch can agree with the mean of a
            # different shirt. Require vertical contrast on the returning side.
            or max(max(exposed[c::3]) - min(exposed[c::3]) for c in range(3)) < 55
            or _error(exposed, self.exposed) > 40
            or _error(exposed, self.sample[42:63]) < 35
        ):
            return False
        return (
            0.05 * w < self.side * (b[0] + b[2] - x - r) / 2 < 0.32 * w
            and 0.65 * w < b[2] - b[0] <= w
            and max(abs(y - b[1]), abs(z - b[3])) < 0.08 * h
            and (b[0] < x < b[2] < r if self.side < 0 else x < b[0] < r < b[2])
        )
