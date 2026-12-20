"""Short, per-stream display continuity using only exposed clothing samples."""

from dataclasses import dataclass, field, replace
from datetime import datetime
from statistics import median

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
    recent: tuple[Point, ...] = field(default=(), repr=False)
    dx: int = 0
    dy: int = 0
    missed: int = 0
    # A taller occluder can cover most of a distant person despite a tiny IoU.
    # Keep its original edge only as a search origin, never as match evidence.
    anchor: tuple[int, int, int] | None = None

    lower_only: bool = False
    narrow_edge: bool = False

    def rival(self, frame: FrameEnvelope, tid: int, box: NormalizedBoundingBox) -> bool:
        if tid == self.owner or tid in self.peers:
            return False
        left, top, end, base = self.box
        x, y, r, b = pixels(frame, box)
        # Include the path from the seed to the projected edge. A rival can
        # leave this path just before a detector box reappears there.
        if y >= base + max(0, self.dy) or b <= top + min(0, self.dy):
            return False
        if x < end + self.dx and r > left + self.dx:
            return True
        # Only a sliver of an old box can brush the trailing edge while
        # the two tracks separate. Require a full interior sample there.
        inset = (end - left) / 8
        return x < end + max(0, self.dx) - inset and r > left + min(0, self.dx) + inset

    def project_edge(self, assigned: dict[int, int], boxes: list[Rect]) -> "StripTrace | None":
        if self.anchor is None:
            return self
        peer, side, origin = self.anchor
        if peer not in assigned:
            return None
        other = boxes[assigned[peer]]
        shift = other[side] - origin
        width = self.box[2] - self.box[0]
        if abs(shift - self.dx) > width / 2 or abs(shift) > width:
            return None
        x, y, r, b = self.box
        if covering_edge((x + shift, y, r + shift, b), other) != side:
            return None
        return replace(self, dx=shift)

    @classmethod
    def start(
        cls,
        frame: FrameEnvelope,
        owner: int,
        box: Rect,
        others: list[Rect],
        peers: frozenset[int],
        *,
        anchor: tuple[int, int, int] | None = None,
        lower_only: bool = False,
        narrow_edge: bool = False,
    ) -> "StripTrace | None":
        left, top, end, base = box
        w, h = end - left, base - top
        if w < (32 if narrow_edge else 40) or h < (96 if anchor else 110):
            return None
        points = []
        # Keep interior samples when two or more columns are exposed.
        # Below four pixels per grid step, the only remaining shoulder
        # may be closer to the box edge. Never sample through another box.
        for j in range(4, 29) if lower_only else (*range(3, 14), 1, 2, 14, 15):
            if j == 1 and (w >= 64 or len(points) > 18):
                break
            x = left + round(w * j / (32 if lower_only else 16))
            for k in range(50, 63) if lower_only else range(7, 25):
                y = top + round(h * k / (64 if lower_only else 32))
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
        if lower_only:
            # A single horizontal boundary (floor or shadow) is not a texture.
            textured_rows = 0
            for row in {p[1] for p in points}:
                colors = [p[2:] for p in points if p[1] == row]
                if any(max(c) - min(c) >= 55 for c in zip(*colors, strict=True)):
                    textured_rows += 1
            if textured_rows < 2:
                return None
        return cls(
            owner,
            box,
            frame.captured_at,
            peers,
            frame.sequence_number,
            (frame.width, frame.height),
            tuple(points),
            anchor=anchor,
            lower_only=lower_only,
            narrow_edge=narrow_edge,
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
        if target and _similar_peer(frame, target, others):
            return None
        sx = 1 if self.lower_only else max(1, round(w * 0.035))
        sy = 1 if self.lower_only else max(1, round(h * 0.012))
        # Only boxes intersecting the search envelope can hide a point.
        others = [
            (x, y, right, bottom)
            for x, y, right, bottom in others
            if x <= end + self.dx + 3 * sx
            and right >= left + self.dx - 3 * sx
            and y <= base + self.dy + 2 * sy
            and bottom >= top + self.dy - 2 * sy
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
                if self.lower_only and (count < 36 or good < 0.65 * count):
                    continue
                if (
                    count < min_count
                    or good < count * (0.80 if target and count <= 40 else 0.60)
                    or total > count * (54 if target else 60)
                ):
                    continue
                score = total / count + abs(a) + abs(j)
                if (best is None or score < best[0]) and _distinctive(matches):
                    best = score, dx, dy
        # Narrow edges are one-frame duplicate checks, not gap recoveries.
        check_body = self.anchor is not None and not self.narrow_edge
        if best is None and target and self.recent and not self.lower_only and not check_body:
            return self._confirm_return(frame, others, target, sx, sy)
        if best is None:
            return None
        if target and not check_body:
            # The caller only needs confirmation. Do not seed from the return.
            return self
        recent = []
        for x, y, *_ in self.points:
            u, v = x + best[1], y + best[2]
            if target and not (target[0] < u < target[2] and target[1] < v < target[3]):
                continue
            if 0 <= u < frame.width and 0 <= v < frame.height and not _blocked(u, v, others):
                i = 3 * (v * frame.width + u)
                recent.append((x, y, data[i], data[i + 1], data[i + 2]))
        if check_body and not self._vertical_support(recent):
            return None
        if target:
            return self
        return replace(
            self,
            at=frame.captured_at,
            sequence=frame.sequence_number,
            recent=tuple(recent),
            dx=best[1],
            dy=best[2],
            missed=self.missed + 1,
        )

    def _vertical_support(self, current: list[Point]) -> bool:
        """Reject uniform bodies next to bright static vertical edges."""
        left, top, right, bottom = self.box
        mid = top + (bottom - top) // 2

        def profile(points: tuple[Point, ...] | list[Point]) -> list[float] | None:
            core = [p for p in points if (right - left) <= 4 * (p[0] - left) <= 3 * (right - left)]
            upper = [p for p in core if p[1] < mid]
            lower = [p for p in core if p[1] >= mid]
            if min(len(upper), len(lower)) < 9:
                return None
            return [median(p[c] for p in row) for row in (upper, lower) for c in (2, 3, 4)]

        # A median alone misses replacements covering just under half a band.
        # Compare only exposed, corresponding pixels, independently per band.
        original = {(x, y): (b, g, r) for x, y, b, g, r in self.points}
        for upper_band in (True, False):
            errors = [
                max(abs(a - b) for a, b in zip(original[x, y], (b0, g, r), strict=True))
                for x, y, b0, g, r in current
                if (y < mid) == upper_band and right - left <= 4 * (x - left) <= 3 * (right - left)
            ]
            if sum(error > 60 for error in errors) > len(errors) * 0.25:
                return False
        ref = profile(self.points)
        now = profile(current)
        if not ref or not now:
            return False
        if any(abs(a - b) > 10 for a, b in zip(ref, now, strict=True)):
            return False
        if any(
            abs(ref[c] - ref[c + 3]) >= 5 and (ref[c] - ref[c + 3]) * (now[c] - now[c + 3]) >= 25
            for c in range(3)
        ):
            return True

        # Dark clothing may have no overall top/bottom colour change. Require
        # repeated vertical texture inside the body, not the wall at its edge.
        columns: dict[int, list[tuple[tuple[int, ...], tuple[int, ...]]]] = {}
        for x, y, b, g, r in current:
            if right - left <= 4 * (x - left) <= 3 * (right - left):
                columns.setdefault(x, []).append((original[x, y], (b, g, r)))
        matching = 0
        for column in columns.values():
            if len(column) < 9:
                continue
            for c in range(3):
                before = [a[c] for a, _ in column]
                after = [b[c] for _, b in column]
                if min(max(before) - min(before), max(after) - min(after)) >= 16 and sum(
                    abs(u - v) for u, v in zip(before, after, strict=True)
                ) <= 8 * len(column):
                    matching += 1
                    break
        return matching >= 2

    def _confirm_return(
        self, frame: FrameEnvelope, others: list[Rect], target: Rect, sx: int, sy: int
    ) -> "StripTrace | None":
        # Illumination and perspective can drift over several frames. A weak
        # direct match needs both close agreement with the preceding observation
        # and high spatial correlation with the immutable, pre-gap template.
        original = {(x, y): (a, b, c) for x, y, a, b, c in self.points}
        data = frame.payload
        for a in (0, -1, 1, -2, 2, -3, 3):
            dx = self.dx + a * sx
            for j in (0, -1, 1, -2, 2):
                dy = self.dy + j * sy
                pairs = []
                for x, y, p, q, r in self.recent:
                    u, v = x + dx, y + dy
                    if not (target[0] < u < target[2] and target[1] < v < target[3]) or _blocked(
                        u, v, others
                    ):
                        continue
                    i = 3 * (v * frame.width + u)
                    pairs.append((*original[x, y], p, q, r, data[i], data[i + 1], data[i + 2]))
                if len(pairs) < 18:
                    continue
                previous = sum(
                    min(180, sum(abs(v[i] - v[i + 3]) for i in range(3, 6))) for v in pairs
                ) / len(pairs)
                if previous > 44:
                    continue
                first = sum(
                    min(180, sum(abs(v[i] - v[i + 6]) for i in range(3))) for v in pairs
                ) / len(pairs)
                if first > 70:
                    continue
                reference = _correlation(pairs, 0)
                if reference >= 0.95:
                    return self
                # A moving foreground can leave only a narrow exposed strip.
                # Require a shrinking footprint and two high-contrast matches
                # within the tight colour budget, never a recent match alone.
                if (
                    self.missed in (2, 3)
                    and len(pairs) < len(self.recent) < len(self.points)
                    and first <= 40
                    and reference >= 0.88
                    and _correlation(pairs, 3) >= 0.82
                ):
                    return self
        return None


def _correlation(pairs: list[tuple[int, ...]], offset: int) -> float:
    xx = yy = xy = 0.0
    count = len(pairs)
    for c in range(3):
        xmean = sum(v[c + offset] for v in pairs) / count
        ymean = sum(v[c + 6] for v in pairs) / count
        for v in pairs:
            x = v[c + offset] - xmean
            y = v[c + 6] - ymean
            xx += x * x
            yy += y * y
            xy += x * y
    if min(xx, yy) <= count * 3 * 20**2:
        return 0.0
    return xy / (xx * yy) ** 0.5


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


def _similar_peer(frame: FrameEnvelope, target: Rect, others: list[Rect]) -> bool:
    # A visible patch shared by two uniforms is not evidence for reusing a number.
    left, top, right, bottom = target
    w, h = right - left, bottom - top
    data = frame.payload
    for x, y, r, b in others:
        if x > right + w or r < left - w or y >= bottom or b <= top or r - x < 10 or b - y < 40:
            continue
        count = error = 0
        for j in range(3, 14):
            u = left + round(w * j / 16)
            peer_u = x + round((r - x) * j / 16)
            for k in range(7, 25):
                v = top + round(h * k / 32)
                if _blocked(u, v, others):
                    continue
                peer_v = y + round((b - y) * k / 32)
                if left <= peer_u <= right and top <= peer_v <= bottom:
                    continue
                i = 3 * (v * frame.width + u)
                q = 3 * (peer_v * frame.width + peer_u)
                count += 1
                error += (
                    abs(data[i] - data[q])
                    + abs(data[i + 1] - data[q + 1])
                    + abs(data[i + 2] - data[q + 2])
                )
        if count >= 16 and error < count * 54:
            return True
    return False


def resolve_returns(
    boxes: list[Rect],
    active: dict[int, StripTrace],
    joint: set[int],
    candidates: dict[int, list[int]],
    choices: dict[int, list[int]],
) -> dict[int, int]:
    """Require a unique match in both directions and a stable neighbouring track.

    Joint returns depend on one another. Remove unsupported matches together
    until stable so detection order cannot change the decision.
    """
    owners = {i: ids[0] for i, ids in choices.items() if len(ids) == 1}
    matched = {
        tid: i
        for i, tid in owners.items()
        if sum(tid in choices.get(k, ()) for k in candidates[tid]) == 1
    }

    def ordered(tid: int, peer: int) -> bool:
        old = active[tid].box
        other = active[peer].box
        new = boxes[matched[tid]]
        neighbour = boxes[matched[peer]]
        before = old[0] + old[2] - other[0] - other[2]
        after = new[0] + new[2] - neighbour[0] - neighbour[2]
        return before * after > 0

    while True:
        rejected = set()
        for tid in joint.intersection(matched):
            # A candidate left unaccounted for could be a new person.
            if any(owners.get(i) not in matched for i in candidates[tid]):
                rejected.add(tid)
                continue
            trace = active[tid]
            neighbours = [
                peer
                for peer in trace.peers
                if peer in matched
                and active[peer].missed == trace.missed
                and tid in active[peer].peers
            ]
            if not neighbours or not all(ordered(tid, peer) for peer in neighbours):
                rejected.add(tid)
        if not rejected:
            return {i: tid for tid, i in matched.items()}
        for tid in rejected:
            del matched[tid]


def covering_edge(box: Rect, other: Rect, *, min_height_ratio: float = 2.0) -> int | None:
    """Index of the single foreground edge cutting across a smaller body."""
    left, top, right, bottom = box
    x, y, r, b = other
    if not (y < top and b > bottom and b - y >= min_height_ratio * (bottom - top)):
        return None
    if left < x < right < r:
        return 0
    if x < left < r < right:
        return 2
    return None
