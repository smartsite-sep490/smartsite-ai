"""Short, local visual continuity for isolated people during detector gaps. No new boxes."""

from dataclasses import dataclass, field, replace

from smartsite_ai.inference.models import NormalizedBoundingBox
from smartsite_ai.ingestion.envelope import FrameEnvelope


def _patch(frame: FrameEnvelope, x: int, y: int, w: int, h: int) -> tuple[int, ...]:
    # Mean torso BGR plus left/right context. Never retain a frame or face crop.
    data = frame.payload
    result = []
    for dx in (0, -0.75, 0.75):
        offsets = [
            3 * ((y + round(h * dy)) * frame.width + x + round(w * (dx + j)))
            for dy in (0.24, 0.30, 0.36, 0.42)
            for j in (-0.1, 0, 0.1)
        ]
        for channel in range(3):
            result.append(sum(data[i + channel] for i in offsets) // len(offsets))
    return tuple(result)


def _bands(frame: FrameEnvelope, x: int, y: int, w: int, h: int) -> tuple[int, ...]:
    data = frame.payload
    values = []
    for row in (0.24, 0.30, 0.36, 0.42):
        base = (y + round(h * row)) * frame.width + x
        points = [3 * (base + round(w * col / 10)) for col in (-2, -1, 0, 1, 2)]
        for channel in range(3):
            values.append(sum(data[i + channel] for i in points) // len(points))
    return tuple(values)


def _contrast(frame: FrameEnvelope, x: int, y: int, w: int, h: int) -> tuple[float, ...]:
    """Unit-length spatial contrast, without brightness, color or original pixels."""
    data = frame.payload
    samples = []
    for row in (0.16, 0.24, 0.32, 0.40, 0.48):
        base = (y + round(h * row)) * frame.width + x
        for col in range(-3, 4):
            offset = 3 * (base + round(w * col / 5))
            samples.append(data[offset] + data[offset + 1] + data[offset + 2])
    mean = sum(samples) / len(samples)
    centered = [value - mean for value in samples]
    norm = sum(v * v for v in centered) ** 0.5
    if norm < 1:
        return ()
    return tuple(v / norm for v in centered)


@dataclass(frozen=True, slots=True)
class TorsoTrace:
    x: int
    y: int
    w: int
    h: int
    reference: tuple[int, ...] = field(repr=False)

    contrast: tuple[float, ...] = field(default=(), repr=False)

    # Four horizontal torso rows, never a crop.
    bands: tuple[int, ...] = field(default=(), repr=False)

    medium: bool = False

    @classmethod
    def start(
        cls, frame: FrameEnvelope, box: NormalizedBoundingBox, *, allow_medium: bool = False
    ) -> "TorsoTrace | None":
        w = round((box.x2 - box.x1) * frame.width)
        h = round((box.y2 - box.y1) * frame.height)
        x = round((box.x2 + box.x1) * frame.width / 2)
        y = round(box.y1 * frame.height)
        if not (
            10 <= w <= h
            and 32 <= h <= frame.height * (0.60 if allow_medium else 0.25)
            and w <= x < frame.width - w
        ):
            return None
        if h > frame.height * 0.25:
            bands = _bands(frame, x, y, w, h)
            if not any(max(bands[k::3]) - min(bands[k::3]) >= 45 for k in range(3)):
                return None
            return cls(x, y, w, h, (), bands=bands, medium=True)
        ref = _patch(frame, x, y, w, h)
        if any(sum(abs(ref[c] - ref[c + i]) for c in range(3)) < 90 for i in (3, 6)):
            return None
        return cls(x, y, w, h, ref, bands=_bands(frame, x, y, w, h))

    def advance(self, frame: FrameEnvelope) -> "TorsoTrace | None":
        # Match against the original signal on every sample to prevent gradual drift.
        if self.medium:
            return self if self._consistent_bands(frame, self.x, self.y, self.w, self.h) else None
        scores = []
        for step in range(-4, 5):
            x = self.x + round(step * self.w / 6)
            if not self.w <= x < frame.width - self.w:
                continue
            patch = _patch(frame, x, self.y, self.w, self.h)
            # Flat or inverted contrast can be a wall replacing a visible torso.
            if any(
                sum(
                    (patch[c] - patch[c + i]) * (self.reference[c] - self.reference[c + i])
                    for c in range(3)
                )
                <= 0
                for i in (3, 6)
            ):
                continue
            delta = [abs(a - b) for a, b in zip(patch, self.reference, strict=True)]
            if max(delta[:3]) <= 40 and sum(delta) <= 9 * 32:
                scores.append((sum(delta), abs(step), x))
        if not scores:
            return None
        score, _, best = min(scores)
        if any(abs(x - best) > 0.5 * self.w and cost <= score + 45 for cost, _, x in scores):
            return None
        return replace(
            self,
            x=best,
            contrast=_contrast(frame, best, self.y, self.w, self.h) if self.distant(frame) else (),
        )

    def _consistent_bands(self, frame: FrameEnvelope, x: int, y: int, w: int, h: int) -> bool:
        current = _bands(frame, x, y, w, h)
        errors = [abs(a - b) for a, b in zip(current, self.bands, strict=True)]
        if not self.medium:
            # The same average shirt colour can conceal reversed stripes.
            return max(errors) <= 40 and sum(errors) <= 20 * len(errors)
        if max(errors) > 35 or sum(errors) > 15 * len(errors):
            return False
        # A blank object must not inherit a contrasting shirt pattern.
        for channel in range(3):
            before = self.bands[channel::3]
            after = current[channel::3]
            if (
                max(before) - min(before) >= 45
                and after[before.index(max(before))] - after[before.index(min(before))] < 15
            ):
                return False
        return True

    def distant(self, frame: FrameEnvelope) -> bool:
        return self.h <= 0.15 * frame.height

    def conflicts(self, other: "TorsoTrace") -> bool:
        return (
            abs(self.x - other.x) <= 1.5 * max(self.w, other.w)
            and self.y < other.y + other.h
            and other.y < self.y + self.h
        )

    def borders(self, frame: FrameEnvelope, box: NormalizedBoundingBox) -> bool:
        return (
            box.x1 * frame.width < self.x + self.w
            and box.x2 * frame.width > self.x - self.w
            and box.y1 * frame.height < self.y + self.h
            and box.y2 * frame.height > self.y
        )

    def near(self, frame: FrameEnvelope, box: NormalizedBoundingBox) -> bool:
        if self.medium:
            # This trace samples only the central 40% of the body. Leave a
            # 15% margin on both sides for motion, never sample a neighbour.
            return (
                box.x1 * frame.width < self.x + 0.35 * self.w
                and box.x2 * frame.width > self.x - 0.35 * self.w
                and box.y1 * frame.height < self.y + 0.65 * self.h
                and box.y2 * frame.height > self.y + 0.15 * self.h
            )
        return (
            box.x1 * frame.width < self.x + 1.5 * self.w
            and box.x2 * frame.width > self.x - 1.5 * self.w
            and box.y1 * frame.height < self.y + self.h
            and box.y2 * frame.height > self.y
        )

    def match_return(self, frame: FrameEnvelope, box: NormalizedBoundingBox) -> "TorsoTrace | None":
        """Require detector geometry and continued torso contrast at the same position."""
        distant = self.distant(frame)
        top = round(box.y1 * frame.height)
        if not (
            abs(top - self.y) <= (0.25 if distant else 0.15) * self.h
            and 0.5 * self.h <= (box.y2 - box.y1) * frame.height <= 1.35 * self.h
            and 0.5 * self.w <= (box.x2 - box.x1) * frame.width <= 1.5 * self.w
        ):
            return None
        # Prefer the same row. If clipping shifted the silhouette, allow only
        # the measured detector top as an alternative, never a free row search.
        trace = self.advance(frame)
        if trace is None and distant and top != self.y:
            trace = replace(self, y=top).advance(frame)
        if trace is None or abs((box.x1 + box.x2) * frame.width / 2 - trace.x) > 0.4 * self.w:
            return None
        if self.bands:
            w = round((box.x2 - box.x1) * frame.width)
            h = round((box.y2 - box.y1) * frame.height)
            x = round((box.x1 + box.x2) * frame.width / 2)
            if self.medium and not (
                0.8 * self.w <= w <= 1.2 * self.w and 0.85 * self.h <= h <= 1.15 * self.h
            ):
                return None
            if not self._consistent_bands(frame, x, top, w, h):
                return None
            if self.medium:
                # Run the final neighbour veto at the detector's current
                # position, after checking the old location independently.
                return replace(trace, x=x, y=top, w=w, h=h)
        if distant and not self._same_pattern(frame, trace.x):
            return None
        return trace

    def _same_pattern(self, frame: FrameEnvelope, x: int) -> bool:
        # Compare the last missing sample with this return. Bound the search
        # to nine positions around the supported path, not other people.
        if not self.contrast:
            return False
        for dx in (0, -0.13, 0.13):
            for dy in (0, -0.08, 0.08):
                pattern = _contrast(
                    frame, x + round(dx * self.w), self.y + round(dy * self.h), self.w, self.h
                )
                if (
                    pattern
                    and sum(a * b for a, b in zip(pattern, self.contrast, strict=True)) >= 0.65
                ):
                    return True
        return False
