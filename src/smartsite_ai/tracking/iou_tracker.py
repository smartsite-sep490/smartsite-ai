"""Small deterministic IoU tracker for the technical pipeline boundary."""

from collections import Counter
from dataclasses import dataclass
from datetime import timedelta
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
_NEAR_CAMERA_MIN_WIDTH: Final[float] = 0.55
_NEAR_CAMERA_MIN_HEIGHT: Final[float] = 0.60
_NEAR_CAMERA_MIN_AREA: Final[float] = 0.40
_NEAR_CAMERA_MIN_BOTTOM: Final[float] = 0.92
_NEAR_CAMERA_MIN_IOU: Final[float] = 0.55
_NEAR_CAMERA_MIN_IOMIN: Final[float] = 0.75
_NEAR_CAMERA_MIN_VERTICAL_IOU: Final[float] = 0.85
_NEAR_CAMERA_MIN_HEIGHT_RATIO: Final[float] = 0.85
_NEAR_CAMERA_MIN_WIDTH_RATIO: Final[float] = 0.75
_NEAR_CAMERA_MAX_TOP_DIFF_RATIO: Final[float] = 0.10
_NEAR_CAMERA_MAX_BOTTOM_DIFF_RATIO: Final[float] = 0.06
_NEAR_CAMERA_MAX_CENTER_X_DIFF_RATIO: Final[float] = 0.30
_NEAR_CAMERA_MAX_CENTER_Y_DIFF_RATIO: Final[float] = 0.10
_NEAR_CAMERA_OWNER_MIN_IOU: Final[float] = 0.50
_DISTINCT_ANCHOR_MAX_IOU: Final[float] = 0.15
_DISTINCT_ANCHOR_MIN_SEP_RATIO: Final[float] = 0.75
_DISTINCT_HELMET_CLASS_NAMES: Final[frozenset[str]] = frozenset(
    {
        "hard_hat",
        "hard hat",
        "hardhat",
        "helmet",
        "safety helmet",
        "no-hardhat",
        "no hardhat",
        "no_hardhat",
        "no helmet",
    }
)
_DISTINCT_MASK_CLASS_NAMES: Final[frozenset[str]] = frozenset(
    {"mask", "no-mask", "no_mask", "no mask"}
)
_DISTINCT_GOGGLES_CLASS_NAMES: Final[frozenset[str]] = frozenset(
    {"goggles", "no-goggles", "no_goggles", "no_goggle", "no goggle", "no goggles"}
)
_DISTINCT_VEST_CLASS_NAMES: Final[frozenset[str]] = frozenset(
    {
        "safety_vest",
        "safety vest",
        "high visibility vest",
        "vest",
        "no-safety vest",
        "no safety vest",
        "no_safety_vest",
        "no vest",
    }
)
_DISTINCT_ANCHOR_FAMILIES: Final[tuple[frozenset[str], ...]] = (
    _DISTINCT_HELMET_CLASS_NAMES,
    _DISTINCT_MASK_CLASS_NAMES,
    _DISTINCT_GOGGLES_CLASS_NAMES,
    _DISTINCT_VEST_CLASS_NAMES,
)


def _box_area(box: NormalizedBoundingBox) -> float:
    return (box.x2 - box.x1) * (box.y2 - box.y1)


def _is_near_camera_box(box: NormalizedBoundingBox) -> bool:
    width = box.x2 - box.x1
    height = box.y2 - box.y1
    return (
        width >= _NEAR_CAMERA_MIN_WIDTH
        and height >= _NEAR_CAMERA_MIN_HEIGHT
        and width * height >= _NEAR_CAMERA_MIN_AREA
        and box.y2 >= _NEAR_CAMERA_MIN_BOTTOM
    )


def _vertical_iou(first: NormalizedBoundingBox, second: NormalizedBoundingBox) -> float:
    intersection = max(0.0, min(first.y2, second.y2) - max(first.y1, second.y1))
    if intersection == 0.0:
        return 0.0
    union = max(first.y2, second.y2) - min(first.y1, second.y1)
    return intersection / union


def _box_contains_center(container: NormalizedBoundingBox, other: NormalizedBoundingBox) -> bool:
    cx = (other.x1 + other.x2) / 2.0
    cy = (other.y1 + other.y2) / 2.0
    return container.x1 <= cx <= container.x2 and container.y1 <= cy <= container.y2


def _is_near_camera_duplicate_pair(
    first: NormalizedBoundingBox, second: NormalizedBoundingBox
) -> bool:
    if not (_is_near_camera_box(first) and _is_near_camera_box(second)):
        return False

    first_w = first.x2 - first.x1
    first_h = first.y2 - first.y1
    second_w = second.x2 - second.x1
    second_h = second.y2 - second.y1
    first_area = first_w * first_h
    second_area = second_w * second_h

    inter_w = max(0.0, min(first.x2, second.x2) - max(first.x1, second.x1))
    inter_h = max(0.0, min(first.y2, second.y2) - max(first.y1, second.y1))
    intersection = inter_w * inter_h
    if intersection == 0.0:
        return False

    min_area = min(first_area, second_area)
    if intersection / (first_area + second_area - intersection) < _NEAR_CAMERA_MIN_IOU:
        return False
    if intersection / min_area < _NEAR_CAMERA_MIN_IOMIN:
        return False
    if _vertical_iou(first, second) < _NEAR_CAMERA_MIN_VERTICAL_IOU:
        return False

    min_h = min(first_h, second_h)
    max_h = max(first_h, second_h)
    min_w = min(first_w, second_w)
    max_w = max(first_w, second_w)
    if (
        min_h / max_h < _NEAR_CAMERA_MIN_HEIGHT_RATIO
        or min_w / max_w < _NEAR_CAMERA_MIN_WIDTH_RATIO
    ):
        return False
    if abs(first.y1 - second.y1) / max_h > _NEAR_CAMERA_MAX_TOP_DIFF_RATIO:
        return False
    if abs(first.y2 - second.y2) / max_h > _NEAR_CAMERA_MAX_BOTTOM_DIFF_RATIO:
        return False

    first_cx = (first.x1 + first.x2) / 2.0
    first_cy = (first.y1 + first.y2) / 2.0
    second_cx = (second.x1 + second.x2) / 2.0
    second_cy = (second.y1 + second.y2) / 2.0
    if abs(first_cx - second_cx) / min_w > _NEAR_CAMERA_MAX_CENTER_X_DIFF_RATIO:
        return False
    if abs(first_cy - second_cy) / min_h > _NEAR_CAMERA_MAX_CENTER_Y_DIFF_RATIO:
        return False
    return _box_contains_center(first, second) and _box_contains_center(second, first)


def _has_distinct_anchor_evidence(
    first: NormalizedBoundingBox,
    second: NormalizedBoundingBox,
    non_person_detections: tuple[NormalizedDetection, ...],
) -> bool:
    for family in _DISTINCT_ANCHOR_FAMILIES:
        anchors: list[tuple[NormalizedBoundingBox, bool, bool]] = []
        for detection in non_person_detections:
            if detection.class_name.casefold() not in family:
                continue
            box = detection.bounding_box
            cx = (box.x1 + box.x2) / 2.0
            cy = (box.y1 + box.y2) / 2.0
            in_first = first.x1 <= cx <= first.x2 and first.y1 <= cy <= first.y2
            in_second = second.x1 <= cx <= second.x2 and second.y1 <= cy <= second.y2
            if in_first or in_second:
                anchors.append((box, in_first, in_second))
        for i, (box_a, a_first, a_second) in enumerate(anchors):
            a_cx = (box_a.x1 + box_a.x2) / 2.0
            a_cy = (box_a.y1 + box_a.y2) / 2.0
            a_w = box_a.x2 - box_a.x1
            a_h = box_a.y2 - box_a.y1
            for box_b, b_first, b_second in anchors[i + 1 :]:
                if (a_first and not a_second and b_second and not b_first) or (
                    b_first and not b_second and a_second and not a_first
                ):
                    return True
                b_cx = (box_b.x1 + box_b.x2) / 2.0
                b_cy = (box_b.y1 + box_b.y2) / 2.0
                min_w = min(a_w, box_b.x2 - box_b.x1)
                min_h = min(a_h, box_b.y2 - box_b.y1)
                if bounding_box_iou(box_a, box_b) < _DISTINCT_ANCHOR_MAX_IOU and (
                    abs(a_cx - b_cx) >= _DISTINCT_ANCHOR_MIN_SEP_RATIO * min_w
                    or abs(a_cy - b_cy) >= _DISTINCT_ANCHOR_MIN_SEP_RATIO * min_h
                ):
                    return True
    return False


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

        if self._view_revision != view_revision:
            # Keep the allocation counter: old IDs must not resurrect in this session.
            self._tracks.clear()
        self._view_revision = view_revision
        if self._confirmation_frames > 1 and self._segments.discontinuity_reason(
            batch, view_revision=view_revision
        ):
            # Downstream temporal gates key numeric IDs, so never reuse one across a gap.
            self._tracks.clear()

        person_detections = tuple(
            detection
            for detection in batch.detections
            if detection.class_name.casefold() in self._person_class_names
        )
        person_detections = self._deduplicate_near_camera_persons(
            person_detections, batch.detections
        )
        assignments, retired_track_ids = self._associate(person_detections)
        for track_id in retired_track_ids:
            del self._tracks[track_id]
        matched_detection_indexes = set(assignments.values())

        for track_id, track in tuple(self._tracks.items()):
            detection_index = assignments.get(track_id)
            if detection_index is None:
                track.missed_frames += 1
                if self._confirmation_frames > 1 or track.missed_frames > self._max_missed_frames:
                    del self._tracks[track_id]
                continue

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

    def _single_supporting_stable_track(
        self, first: NormalizedBoundingBox, second: NormalizedBoundingBox
    ) -> _MutableTrack | None:
        overlapping = [
            track
            for track in self._tracks.values()
            if bounding_box_iou(track.detection.bounding_box, first) > 0.0
            or bounding_box_iou(track.detection.bounding_box, second) > 0.0
        ]
        if len(overlapping) != 1:
            return None
        owner = overlapping[0]
        if not owner.confirmed or owner.missed_frames != 0:
            return None
        if not _is_near_camera_box(owner.detection.bounding_box):
            return None
        min_owner_iou = max(self._iou_threshold, _NEAR_CAMERA_OWNER_MIN_IOU)
        if (
            bounding_box_iou(owner.detection.bounding_box, first) < min_owner_iou
            or bounding_box_iou(owner.detection.bounding_box, second) < min_owner_iou
        ):
            return None
        return owner

    def _deduplicate_near_camera_persons(
        self,
        person_detections: tuple[NormalizedDetection, ...],
        all_detections: tuple[NormalizedDetection, ...],
    ) -> tuple[NormalizedDetection, ...]:
        if len(person_detections) < 2 or not self._tracks:
            return person_detections

        non_person_detections = tuple(
            detection
            for detection in all_detections
            if detection.class_name.casefold() not in self._person_class_names
        )

        def stable_track_iou(detection: NormalizedDetection) -> float:
            return max(
                (
                    bounding_box_iou(track.detection.bounding_box, detection.bounding_box)
                    for track in self._tracks.values()
                    if track.confirmed and track.missed_frames == 0
                ),
                default=0.0,
            )

        ranked = sorted(
            range(len(person_detections)),
            key=lambda idx: (
                -stable_track_iou(person_detections[idx]),
                -person_detections[idx].confidence,
                -_box_area(person_detections[idx].bounding_box),
                idx,
            ),
        )
        kept_indexes: list[int] = []
        for idx in ranked:
            candidate = person_detections[idx].bounding_box
            is_duplicate = False
            for kept_idx in kept_indexes:
                kept_box = person_detections[kept_idx].bounding_box
                if (
                    _is_near_camera_duplicate_pair(candidate, kept_box)
                    and self._single_supporting_stable_track(candidate, kept_box) is not None
                    and not _has_distinct_anchor_evidence(
                        candidate, kept_box, non_person_detections
                    )
                ):
                    is_duplicate = True
                    break
            if not is_duplicate:
                kept_indexes.append(idx)
        return tuple(person_detections[idx] for idx in sorted(kept_indexes))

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
