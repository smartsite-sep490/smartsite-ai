"""Short, local visual continuity for isolated people during detector gaps. No new boxes."""

from dataclasses import dataclass, field, replace
from datetime import datetime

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


def torso_rows(frame: FrameEnvelope, box: NormalizedBoundingBox) -> tuple[int, ...]:
    """Four interior rows used only as negative evidence for weak matches."""
    w = round((box.x2 - box.x1) * frame.width)
    h = round((box.y2 - box.y1) * frame.height)
    if w < 24 or h < 48:
        return ()
    x = int((box.x1 + box.x2) * frame.width / 2)
    y = round(box.y1 * frame.height)
    return _bands(frame, x, y, w, h)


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


def _core_signature(frame: FrameEnvelope, x: int, y: int, w: int, h: int) -> tuple[float, ...]:
    """Normalized central torso contrast; reject flat patches before correlation."""
    samples = []
    for row in range(4, 14):
        base = (y + round(row * h / 20)) * frame.width + x
        for col in range(-2, 3):
            offset = 3 * (base + round(w * col / 16))
            samples.append(sum(frame.payload[offset : offset + 3]))
    mean = sum(samples) / len(samples)
    centered = [v - mean for v in samples]
    norm = sum(v * v for v in centered) ** 0.5
    if norm < 3 * 20 * len(samples) ** 0.5:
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
    drift: tuple[datetime, float] | None = None

    core_motion: tuple[datetime, int] | None = None

    @classmethod
    def from_stable_boxes(
        cls, frame: FrameEnvelope, box: NormalizedBoundingBox, *, allow_large: bool
    ) -> "TorsoTrace | None":
        w = round((box.x2 - box.x1) * frame.width)
        h = round((box.y2 - box.y1) * frame.height)
        x = int((box.x1 + box.x2) * frame.width / 2)
        y = round(box.y1 * frame.height)
        if not (
            0.15 * frame.height < h <= (0.80 if allow_large else 0.25) * frame.height
            and 24 <= w <= (0.55 if h > 0.25 * frame.height else 0.35) * h
            and w <= x < frame.width - w
        ):
            return None
        signature = _core_signature(frame, x, y, w, h)
        if not signature:
            return None
        # Repeated horizontal bands give no evidence for horizontal position.
        if (
            h > 0.25 * frame.height
            and sum(
                max(signature[i : i + 5]) - min(signature[i : i + 5])
                for i in range(0, len(signature), 5)
            )
            < 1.0
        ):
            return None
        return cls(x, y, w, h, (), contrast=signature, core_motion=(frame.captured_at, 0))

    def _follow_core(self, frame: FrameEnvelope) -> "TorsoTrace | None":
        assert self.core_motion
        last, step = self.core_motion
        if not 0 < (frame.captured_at - last).total_seconds() <= 0.05:
            return None
        # Compare to the initial visible sample throughout. Never update the
        # template from the background during a detector gap.
        large = self.h > 0.25 * frame.height
        radius = min(20, round(self.w * 0.10)) if large else min(12, round(self.w / 5))
        vertical = min(4, 2 * (self.h // 180)) if large else 0
        scores = []
        for dy in range(-vertical, vertical + 1, 2):
            y = self.y + dy
            if y < 0 or y + round(0.65 * self.h) >= frame.height:
                continue
            for dx in range(-radius, radius + 1):
                x = self.x + dx
                if not self.w <= x < frame.width - self.w:
                    continue
                signature = _core_signature(frame, x, y, self.w, self.h)
                if signature:
                    scores.append(
                        (sum(a * b for a, b in zip(signature, self.contrast, strict=True)), dx, dy)
                    )
        if not scores:
            return None
        score, dx, dy = max(scores)
        if large:
            if score < 0.86 or (step and abs(dx - step) > 0.07 * self.w):
                return None
        else:
            if score < (0.75 if step else 0.90) or abs(dx) < 0.04 * self.w:
                return None
            if step and (dx * step <= 0 or abs(dx - step) > 0.07 * self.w):
                return None
        if any(
            abs(other - dx) > 0.12 * self.w and value >= score - 0.08 for value, other, _ in scores
        ):
            return None
        return replace(self, x=self.x + dx, y=self.y + dy, core_motion=(frame.captured_at, dx))

    @property
    def single_sighting(self) -> bool:
        """Zero velocity denotes a fixed sample without an estimated trajectory."""
        return self.drift is not None and self.drift[1] == 0

    @classmethod
    def moving(
        cls, frame: FrameEnvelope, history: tuple[tuple[datetime, NormalizedBoundingBox], ...]
    ) -> "TorsoTrace | None":
        """Short fallback for narrow silhouettes with poor background contrast."""
        (ta, a), (tb, b), (tc, c) = history
        dt = (tc - tb).total_seconds()
        if not 0 < dt <= 0.05 or not 0.85 * dt <= (tb - ta).total_seconds() <= 1.15 * dt:
            return None
        w = round((c.x2 - c.x1) * frame.width)
        h = round((c.y2 - c.y1) * frame.height)
        if not 16 <= w <= 0.4 * h or not 64 <= h <= 0.15 * frame.height:
            return None
        if any(
            not 0.75 * w <= (r.x2 - r.x1) * frame.width <= 1.25 * w
            or abs(r.y1 - c.y1) * frame.height > 0.10 * h
            for r in (a, b)
        ):
            return None
        xa, xb, xc = [(r.x1 + r.x2) * frame.width / 2 for r in (a, b, c)]
        step = (xc - xa) / 2
        if not 0.1 * w <= abs(step) <= 0.3 * w or abs(xb - xa - step) > 0.05 * w:
            return None
        return cls._narrow(frame, c, w, h, step / dt)

    @classmethod
    def initial(cls, frame: FrameEnvelope, box: NormalizedBoundingBox) -> "TorsoTrace | None":
        """One confirmed sighting supplies no velocity. Require stronger contrast."""
        w = round((box.x2 - box.x1) * frame.width)
        h = round((box.y2 - box.y1) * frame.height)
        if not 16 <= w <= 0.4 * h or not 64 <= h <= 0.15 * frame.height:
            return None
        return cls._narrow(frame, box, w, h, 0.0)

    @classmethod
    def _narrow(
        cls, frame: FrameEnvelope, c: NormalizedBoundingBox, w: int, h: int, speed: float
    ) -> "TorsoTrace | None":
        x, y = round((c.x1 + c.x2) * frame.width / 2), round(c.y1 * frame.height)
        bands = _bands(frame, x, y, w, h)
        contrasts = [max(bands[k::3]) - min(bands[k::3]) for k in range(3)]
        if max(contrasts) < 32 or (not speed and (max(contrasts) < 60 or min(contrasts) < 30)):
            return None
        # A stripe continuing outside the target can be a wall or a railing.
        if not w <= x < frame.width - w:
            return None
        for side in (-1, 1):
            context = _bands(frame, x + side * (w // 2), y, w, h)
            if sum(abs(a - b) for a, b in zip(context, bands, strict=True)) < 10 * len(bands):
                return None
        return cls(x, y, w, h, (), bands=bands, drift=(frame.captured_at, speed))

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
        if self.core_motion:
            return self._follow_core(frame)
        if self.drift:
            last, speed = self.drift
            elapsed = (frame.captured_at - last).total_seconds()
            x = round(self.x + elapsed * speed)
            if (
                not 0 < elapsed <= 0.05
                or abs(x - self.x) > 0.35 * self.w
                or not self.w <= x < frame.width - self.w
            ):
                return None
            if not self._consistent_bands(frame, x, self.y, self.w, self.h):
                return None
            return replace(self, x=x, drift=(frame.captured_at, speed))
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
        if self.drift:
            # Contrast must survive across rows, even as brightness changes.
            if self.single_sighting and (max(errors) > 35 or sum(errors) > 15 * len(errors)):
                return False
            if max(errors) > 40 or sum(errors) > 22 * len(errors):
                return False
            for k in range(3):
                old, new = self.bands[k::3], current[k::3]
                if (
                    max(old) - min(old) >= 32
                    and new[old.index(max(old))] - new[old.index(min(old))] < 15
                ):
                    return False
            return True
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

    def near(
        self, frame: FrameEnvelope, box: NormalizedBoundingBox, *, assigned: bool = False
    ) -> bool:
        if self.core_motion:
            # A tall neighbour's outer edge may partially overlap a narrow
            # sample. Its centre must stay well outside the tracked torso.
            left, right = box.x1 * frame.width, box.x2 * frame.width
            if (
                assigned
                and (box.y2 - box.y1) * frame.height > 1.3 * self.h
                and abs((left + right) / 2 - self.x) > 0.85 * self.w
                and (right < self.x + 0.10 * self.w or left > self.x - 0.10 * self.w)
            ):
                return False
            return (
                box.x1 * frame.width < self.x + 0.16 * self.w
                and box.x2 * frame.width > self.x - 0.16 * self.w
                and box.y1 * frame.height < self.y + 0.66 * self.h
                and box.y2 * frame.height > self.y + 0.19 * self.h
            )
        if self.medium or self.drift:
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
        if self.core_motion:
            trace = self._follow_core(frame)
            if (
                not trace
                or abs(trace.x - (box.x1 + box.x2) * frame.width / 2) > 0.1 * self.w
                or abs(top - self.y) > 0.05 * self.h
                or abs(round((box.x2 - box.x1) * frame.width) - self.w) > 0.15 * self.w
                or abs((box.y2 - box.y1) * frame.height - self.h) > 0.1 * self.h
            ):
                return None
            return trace
        # Prefer the same row. If clipping shifted the silhouette, allow only
        # the measured detector top as an alternative, never a free row search.
        if self.drift and self.single_sighting:
            # Check the measured return directly. The last missing sample
            # already had to match at the original position without searching.
            x = round((box.x1 + box.x2) * frame.width / 2)
            w = round((box.x2 - box.x1) * frame.width)
            h = round((box.y2 - box.y1) * frame.height)
            if not (
                0 < (frame.captured_at - self.drift[0]).total_seconds() <= 0.05
                and abs(x - self.x) <= 0.35 * self.w
                and abs(top - self.y) <= 0.08 * self.h
                and 0.8 * self.w <= w <= 1.2 * self.w
                and 0.85 * self.h <= h <= 1.15 * self.h
                and self._consistent_bands(frame, x, top, w, h)
            ):
                return None
            return replace(self, x=x, y=top, w=w, h=h)
        trace = self.advance(frame)
        if trace is None and not self.drift and distant and top != self.y:
            trace = replace(self, y=top).advance(frame)
        if trace is None or abs((box.x1 + box.x2) * frame.width / 2 - trace.x) > 0.4 * self.w:
            return None
        if self.bands:
            w = round((box.x2 - box.x1) * frame.width)
            h = round((box.y2 - box.y1) * frame.height)
            x = round((box.x1 + box.x2) * frame.width / 2)
            if (self.medium or self.drift) and not (
                0.8 * self.w <= w <= 1.2 * self.w and 0.85 * self.h <= h <= 1.15 * self.h
            ):
                return None
            if not self._consistent_bands(frame, x, top, w, h):
                return None
            if self.drift:
                if abs(x - trace.x) > 0.2 * self.w or abs(top - self.y) > 0.08 * self.h:
                    return None
                return replace(trace, x=x, y=top, w=w, h=h)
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
