"""Small deterministic IoU tracker for the technical pipeline boundary."""

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite
from typing import Final
from uuid import UUID

from smartsite_ai.inference.models import (
    DetectionBatch,
    NormalizedBoundingBox,
    NormalizedDetection,
)
from smartsite_ai.tracking.continuity import FrameContinuityPolicy
from smartsite_ai.tracking.models import TrackedFrame, TrackedPerson
from smartsite_ai.tracking.segment_lifecycle import SegmentLifecycle, SegmentLifecycleState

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


@dataclass(slots=True)
class _MutableTrack:
    track_id: int
    detection: NormalizedDetection
    missed_frames: int = 0
    confirmation_streak: int = 0
    confirmed: bool = False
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
class IoUTrackerState:
    source_key: tuple[str, UUID] | None
    camera_external_id: str | None
    last_sequence: int | None
    view_revision: int | None
    next_track_id: int
    tracks: tuple[_MutableTrack, ...]
    segments: SegmentLifecycleState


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
        require_motion_after_dropout: bool = False,
        person_class_names: frozenset[str] | set[str] = _DEFAULT_PERSON_CLASS_NAMES,
        max_segment_gap: timedelta | None = None,
        association_iou_margin: float | None = None,
        new_track_confidence: float | None = None,
        new_track_confirmation_frames: int = 1,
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
        self._require_motion_after_dropout = require_motion_after_dropout
        self._association_iou_margin = association_iou_margin
        self._new_track_confidence = new_track_confidence
        self._confirmation_frames = new_track_confirmation_frames
        self._person_class_names = normalized_names
        self._source_key: tuple[str, UUID] | None = None
        self._camera_external_id: str | None = None
        self._last_sequence: int | None = None
        self._view_revision: int | None = None
        self._next_track_id = 1
        self._tracks: dict[int, _MutableTrack] = {}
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
            tracks=tuple(
                _MutableTrack(
                    track_id=track.track_id,
                    detection=track.detection,
                    missed_frames=track.missed_frames,
                    confirmation_streak=track.confirmation_streak,
                    confirmed=track.confirmed,
                    motion=track.motion,
                )
                for track in self._tracks.values()
            ),
            segments=self._segments.checkpoint_state(),
        )

    def restore_state(self, state: IoUTrackerState) -> None:
        self._source_key = state.source_key
        self._camera_external_id = state.camera_external_id
        self._last_sequence = state.last_sequence
        self._view_revision = state.view_revision
        self._next_track_id = state.next_track_id
        self._tracks = {
            track.track_id: _MutableTrack(
                track_id=track.track_id,
                detection=track.detection,
                missed_frames=track.missed_frames,
                confirmation_streak=track.confirmation_streak,
                confirmed=track.confirmed,
                motion=track.motion,
            )
            for track in state.tracks
        }
        self._segments.restore_state(state.segments)

    def update(self, batch: DetectionBatch, *, view_revision: int | None = None) -> TrackedFrame:
        """Associate the person detections in ``batch`` with existing tracks."""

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

        boundary = self._segments.discontinuity_reason(batch, view_revision=view_revision)
        # Overlay history uses numeric IDs. A geometry or detector change
        # must retire these IDs even for single-frame admission. Ordinary
        # sampling gaps retain the configured legacy re-association policy.
        if boundary in ("VIEW_CHANGE", "PROFILE_CHANGE") or (
            self._confirmation_frames > 1 and boundary is not None
        ):
            self._tracks.clear()
        self._view_revision = view_revision

        person_detections = tuple(
            detection
            for detection in batch.detections
            if detection.class_name.casefold() in self._person_class_names
        )
        # Only bridge a single empty frame in an isolated scene. Never predict
        # boxes on absent frames or extend the retired subject segment.
        isolated = len(self._tracks) == 1 and len(person_detections) <= 1
        strong_motion_sample = bool(person_detections) and person_detections[0].confidence >= max(
            0.5, self._new_track_confidence or 0.0
        )
        if boundary is not None or not isolated or (person_detections and not strong_motion_sample):
            for prior in self._tracks.values():
                prior.motion = ()
        assignments, retired_track_ids = self._associate(person_detections)
        # Keep all candidates during association so a competing box cannot
        # become unique by deletion. Never restore a missing owner by overlap
        # alone when another person could have taken the same position.
        if not isolated or self._require_motion_after_dropout:
            for track_id, prior in self._tracks.items():
                if prior.missed_frames:
                    assignments.pop(track_id, None)
                    if not isolated:
                        retired_track_ids.add(track_id)
        if isolated and strong_motion_sample and not assignments and not retired_track_ids:
            sole = next(iter(self._tracks.values()))
            if sole.predicts(batch.captured_at, person_detections[0].bounding_box):
                assignments[sole.track_id] = 0
        for track_id in retired_track_ids:
            del self._tracks[track_id]
        matched_detection_indexes = set(assignments.values())

        for track_id, track in tuple(self._tracks.items()):
            detection_index = assignments.get(track_id)
            if detection_index is None:
                track.missed_frames += 1
                if (
                    not isolated
                    or self._confirmation_frames > 1
                    or track.missed_frames > self._max_missed_frames
                ):
                    del self._tracks[track_id]
                continue

            if track.missed_frames:
                track.motion = ()
            track.detection = person_detections[detection_index]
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

        new_track_ids: set[int] = set()
        for detection_index, detection in enumerate(person_detections):
            if detection_index in matched_detection_indexes:
                continue
            if (
                self._new_track_confidence is not None
                and detection.confidence < self._new_track_confidence
            ):
                continue
            track_id = self._next_track_id
            self._next_track_id += 1
            self._tracks[track_id] = _MutableTrack(
                track_id=track_id,
                detection=detection,
                confirmation_streak=1,
                confirmed=self._confirmation_frames == 1,
            )
            new_track_ids.add(track_id)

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
            ambiguous_track_ids=retired_track_ids,
        )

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
        remaining = set(by_track)
        accepted: dict[int, int] = {}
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
        self._source_key = source_key
        self._last_sequence = None
        self._next_track_id = 1
        self._tracks.clear()


__all__ = ["IoUPersonTracker", "bounding_box_iou"]
