"""Internal lifecycle claims, not qualified physical identity or wire admission."""

from datetime import timedelta
from uuid import uuid4

import pytest
from test_tracking import batch, detection

from smartsite_ai.evaluation.tracking_continuity import (
    TrackingMatch,
    evaluate_tracking_continuity,
)
from smartsite_ai.tracking import IoUPersonTracker


def person(left=0.1, right=0.4):
    return detection("person", (left, 0.1, right, 0.8))


def claim(frame):
    assert len(frame.subject_segments) == 1
    return frame.subject_segments[0]


def moving(sequence, *lefts, ms=None, confidence=0.9):
    raw = batch(sequence, *(detection("person", (x, 0.1, x + 0.2, 0.8), confidence) for x in lefts))
    return raw.model_copy(
        update={"captured_at": batch(0).captured_at + timedelta(milliseconds=ms or sequence * 100)}
    )


def test_one_brief_occlusion_can_keep_motion_id_but_never_evidence_continuity():
    tracker = IoUPersonTracker()
    for seq, x in enumerate((0.1, 0.16, 0.22), 1):
        before = tracker.update(moving(seq, x))
    assert not tracker.update(moving(4)).persons
    state = tracker.checkpoint_state()
    for _ in range(2):
        returned = tracker.update(moving(5, 0.34))
        assert returned.persons[0].track_id == before.persons[0].track_id
        assert claim(returned).segment_id != claim(before).segment_id
        assert claim(returned).previous_sequence_number is None
        tracker.restore_state(state)


@pytest.mark.parametrize(
    "after",
    [
        moving(5, 0.34, 0.7),
        moving(5, 0.34, ms=1800),
        moving(5, 0.34, confidence=0.21),
        moving(5, 0.45),
        moving(6, 0.34),
        moving(5, 0.10),
    ],
)
def test_motion_never_bridges_ambiguous_weak_or_stale_gaps(after):
    tracker = IoUPersonTracker()
    for seq, x in enumerate((0.1, 0.16, 0.22), 1):
        before = tracker.update(moving(seq, x))
    tracker.update(moving(4))
    returned = tracker.update(after)
    assert all(p.track_id != before.persons[0].track_id for p in returned.persons)


def test_adjacent_unique_match_preserves_segment_with_original_previous_sequence():
    tracker = IoUPersonTracker()
    first = claim(tracker.update(batch(1, person())))
    second = claim(tracker.update(batch(2, person())))
    assert first.segment_id == second.segment_id
    assert first.reason == "INITIAL" and first.previous_sequence_number is None
    assert second.reason is None and second.previous_sequence_number == 1


def test_empty_frame_retires_segment_once_even_when_numeric_track_can_reappear():
    tracker = IoUPersonTracker()
    first_frame = tracker.update(batch(1, person()))
    first = claim(first_frame)
    empty = tracker.update(batch(2))
    assert empty.persons == () and empty.subject_segments == ()
    assert [(item.segment_id, item.reason) for item in empty.retired_segments] == [
        (first.segment_id, "LOST_TRACK")
    ]
    later = tracker.update(batch(3, person()))
    assert later.persons[0].track_id == first_frame.persons[0].track_id
    assert claim(later).segment_id != first.segment_id
    assert later.retired_segments == ()


def test_merge_retires_ambiguous_segments_without_breaking_disconnected_bystander():
    tracker = IoUPersonTracker()
    first = tracker.update(batch(1, person(0.1, 0.4), person(0.3, 0.6), person(0.75, 0.95)))
    second = tracker.update(batch(2, person(0.2, 0.5), person(0.75, 0.95)))
    assert {item.segment_id for item in second.retired_segments} == {
        item.segment_id for item in first.subject_segments[:2]
    }
    assert all(item.reason == "AMBIGUOUS_ASSOCIATION" for item in second.retired_segments)
    assert second.subject_segments[0].segment_id == first.subject_segments[2].segment_id
    assert second.subject_segments[1].reason == "INITIAL"


def test_view_change_retires_old_segment_and_same_view_refresh_keeps_new_one():
    tracker = IoUPersonTracker()
    first = claim(tracker.update(batch(1, person()), view_revision=1))
    changed = tracker.update(batch(2, person()), view_revision=2)
    assert claim(changed).segment_id != first.segment_id
    assert claim(changed).reason == "VIEW_CHANGE"
    assert changed.retired_segments[0].segment_id == first.segment_id
    assert changed.retired_segments[0].reason == "VIEW_CHANGE"
    assert (
        claim(tracker.update(batch(3, person()), view_revision=2)).segment_id
        == claim(changed).segment_id
    )


def test_sequence_gap_capture_regression_and_model_change_never_continue_segment():
    for changed, reason in (
        (batch(3, person()), "FRAME_DISCONTINUITY"),
        (
            batch(2, person()).model_copy(
                update={"captured_at": batch(1).captured_at - timedelta(seconds=1)}
            ),
            "FRAME_DISCONTINUITY",
        ),
        (batch(2, person()).model_copy(update={"model_sha256": "b" * 64}), "PROFILE_CHANGE"),
        (batch(2, person()).model_copy(update={"frame_width": 800}), "VIEW_CHANGE"),
    ):
        tracker = IoUPersonTracker()
        first = claim(tracker.update(batch(1, person())))
        result = tracker.update(changed)
        assert claim(result).segment_id != first.segment_id
        assert claim(result).reason == reason
        assert result.retired_segments[0].reason == reason


@pytest.mark.parametrize(
    "change", [{"model_sha256": "b" * 64}, {"frame_width": 800}, {"frame_height": 700}]
)
def test_new_view_or_detector_does_not_inherit_numeric_overlay_owner(change):
    tracker = IoUPersonTracker()
    old = tracker.update(batch(1, person()))
    changed = tracker.update(batch(2, person()).model_copy(update=change))
    assert changed.persons[0].track_id != old.persons[0].track_id
    assert changed.retired_segments[0].segment_id == claim(old).segment_id
    following = tracker.update(batch(3, person()).model_copy(update=change))
    assert following.persons[0].track_id == changed.persons[0].track_id
    assert claim(following).segment_id == claim(changed).segment_id


def test_new_session_never_reuses_segment_or_emits_old_scope_retirement_as_current():
    tracker = IoUPersonTracker()
    old = claim(tracker.update(batch(1, person())))
    changed = tracker.update(batch(1, person()).model_copy(update={"session_id": uuid4()}))
    assert claim(changed).segment_id != old.segment_id
    assert claim(changed).reason == "RECONNECT"
    assert changed.retired_segments == ()


def test_rejected_batch_does_not_advance_or_replace_segment_predecessor():
    tracker = IoUPersonTracker()
    first = claim(tracker.update(batch(1, person()), view_revision=1))
    for wrong, revision in (
        (batch(1, person()), 2),
        (batch(2, person()).model_copy(update={"camera_external_id": "other-camera"}), 2),
        (batch(2, person()), True),
    ):
        with pytest.raises(ValueError):
            tracker.update(wrong, view_revision=revision)
    second = claim(tracker.update(batch(2, person()), view_revision=1))
    assert second.segment_id == first.segment_id
    assert second.previous_sequence_number == 1


def test_retirement_is_not_reemitted_or_resurrected_after_multiple_empty_frames():
    tracker = IoUPersonTracker()
    first = claim(tracker.update(batch(1, person())))
    assert tracker.update(batch(2)).retired_segments[0].segment_id == first.segment_id
    for sequence in (3, 4):
        empty = tracker.update(batch(sequence))
        assert empty.retired_segments == () and empty.subject_segments == ()
    returned = claim(tracker.update(batch(5, person())))
    assert returned.segment_id != first.segment_id


@pytest.mark.parametrize("elapsed_us,continues", [(749999, True), (750000, True), (750001, False)])
def test_explicit_segment_gap_uses_exact_capture_duration(elapsed_us, continues):
    # Synthetic boundary values, not a qualified camera/profile threshold.
    tracker = IoUPersonTracker(max_segment_gap=timedelta(microseconds=750000))
    first_frame = tracker.update(batch(1, person()))
    first = claim(first_frame)
    second_batch = batch(2, person()).model_copy(
        update={"captured_at": batch(1).captured_at + timedelta(microseconds=elapsed_us)}
    )
    second = tracker.update(second_batch)
    assert second.persons[0].track_id == first_frame.persons[0].track_id
    assert (claim(second).segment_id == first.segment_id) is continues
    if continues:
        assert claim(second).previous_sequence_number == 1
        assert second.retired_segments == ()
    else:
        assert claim(second).previous_sequence_number is None
        assert claim(second).reason == "FRAME_DISCONTINUITY"
        assert [(item.segment_id, item.reason) for item in second.retired_segments] == [
            (first.segment_id, "FRAME_DISCONTINUITY")
        ]
        third = tracker.update(
            batch(3, person()).model_copy(
                update={"captured_at": second_batch.captured_at + timedelta(microseconds=1)}
            )
        )
        assert claim(third).segment_id == claim(second).segment_id
        assert claim(third).previous_sequence_number == 2
        assert third.retired_segments == ()


@pytest.mark.parametrize("invalid", [True, 0.5, "1s", timedelta(0), timedelta(seconds=-1)])
def test_invalid_segment_gap_is_rejected_at_construction(invalid):
    with pytest.raises(ValueError, match="max_segment_gap"):
        IoUPersonTracker(max_segment_gap=invalid)


def test_legacy_unconfigured_gap_policy_remains_unchanged():
    tracker = IoUPersonTracker()
    first = claim(tracker.update(batch(1, person())))
    later = tracker.update(
        batch(2, person()).model_copy(
            update={"captured_at": batch(1).captured_at + timedelta(hours=1)}
        )
    )
    assert claim(later).segment_id == first.segment_id
    assert later.retired_segments == ()


def test_gap_to_captured_empty_retires_once_without_claiming_exit():
    tracker = IoUPersonTracker(max_segment_gap=timedelta(seconds=1))
    first = claim(tracker.update(batch(1, person())))
    empty_batch = batch(2).model_copy(
        update={"captured_at": batch(1).captured_at + timedelta(seconds=2)}
    )
    empty = tracker.update(empty_batch)
    assert empty.persons == () and empty.subject_segments == ()
    assert [(item.segment_id, item.reason) for item in empty.retired_segments] == [
        (first.segment_id, "FRAME_DISCONTINUITY")
    ]
    later = tracker.update(
        batch(3).model_copy(update={"captured_at": empty_batch.captured_at + timedelta(seconds=1)})
    )
    assert later.subject_segments == () and later.retired_segments == ()


def test_crossing_after_brief_dropout_does_not_transfer_evidence():
    tracker = IoUPersonTracker()
    first = tracker.update(moving(1, 0.10, 0.50))
    second = tracker.update(moving(2, 0.18, 0.42))
    before_track_ids = {item.track_id for item in second.persons}
    before_ids = {item.segment_id for item in second.subject_segments}
    assert len(before_ids) == 2
    assert before_ids == {item.segment_id for item in first.subject_segments}

    empty = tracker.update(moving(3))
    assert not empty.persons
    assert empty.subject_segments == ()
    assert {item.segment_id for item in empty.retired_segments} == before_ids
    assert all(item.reason == "LOST_TRACK" for item in empty.retired_segments)

    # People cross during the brief blank and re-occupy each other's prior boxes.
    returned = tracker.update(moving(4, 0.42, 0.18))
    returned_track_ids = {item.track_id for item in returned.persons}
    returned_segment_ids = {item.segment_id for item in returned.subject_segments}
    assert len(returned.persons) == 2
    assert before_track_ids.isdisjoint(returned_track_ids)
    assert before_ids.isdisjoint(returned_segment_ids)
    assert all(
        segment.previous_sequence_number is None and segment.reason == "INITIAL"
        for segment in returned.subject_segments
    )
    assert returned.retired_segments == ()

    def track_at(frame, left: float) -> str:
        return str(
            next(
                item.track_id
                for item in frame.persons
                if abs(item.detection.bounding_box.x1 - left) < 1e-9
            )
        )

    session = str(first.batch.session_id)
    matches = [
        TrackingMatch("camera-01", "clip-1", session, 1, "person-a", track_at(first, 0.10)),
        TrackingMatch("camera-01", "clip-1", session, 1, "person-b", track_at(first, 0.50)),
        TrackingMatch("camera-01", "clip-1", session, 2, "person-a", track_at(second, 0.18)),
        TrackingMatch("camera-01", "clip-1", session, 2, "person-b", track_at(second, 0.42)),
        TrackingMatch("camera-01", "clip-1", session, 3, "person-a", None),
        TrackingMatch("camera-01", "clip-1", session, 3, "person-b", None),
        TrackingMatch("camera-01", "clip-1", session, 4, "person-a", track_at(returned, 0.42)),
        TrackingMatch("camera-01", "clip-1", session, 4, "person-b", track_at(returned, 0.18)),
    ]
    report = evaluate_tracking_continuity(matches)
    assert report.track_subject_changes == 0
    assert report.identity_switches == 2  # Both new IDs are intentional after crossing.
    assert report.fragments_after_miss == 2
    assert report.unmatched_samples == 2
    assert report.session_boundary_continuations == 0


@pytest.mark.parametrize("step", [0, 0.003, -0.003])
def test_live_dropout_rejects_stationary_replacement_and_detector_jitter(step):
    tracker = IoUPersonTracker(require_motion_after_dropout=True, max_missed_frames=1)
    for seq in range(1, 4):
        before = tracker.update(moving(seq, 0.2 + step * seq))
    assert not tracker.update(moving(4)).persons
    returned = tracker.update(moving(5, 0.2 + step * 3))
    assert returned.persons[0].track_id != before.persons[0].track_id
    assert claim(returned).segment_id != claim(before).segment_id


def test_live_dropout_preserves_only_motion_id_on_clear_trajectory():
    tracker = IoUPersonTracker(require_motion_after_dropout=True, max_missed_frames=1)
    for seq, x in enumerate((0.1, 0.16, 0.22), 1):
        before = tracker.update(moving(seq, x))
    assert not tracker.update(moving(4)).persons
    returned = tracker.update(moving(5, 0.34))
    assert returned.persons[0].track_id == before.persons[0].track_id
    assert claim(returned).segment_id != claim(before).segment_id
    session = str(before.batch.session_id)
    report = evaluate_tracking_continuity(
        [
            TrackingMatch(
                "camera-01", "clip-1", session, 3, "person-a", str(before.persons[0].track_id)
            ),
            TrackingMatch("camera-01", "clip-1", session, 4, "person-a", None),
            TrackingMatch(
                "camera-01", "clip-1", session, 5, "person-a", str(returned.persons[0].track_id)
            ),
        ]
    )
    assert report.identity_switches == report.track_subject_changes == 0
    assert report.fragments_after_miss == report.unmatched_samples == 1


@pytest.mark.parametrize("first_x", [0.2, 0.203])
def test_live_dropout_requires_two_aligned_displacements(first_x):
    tracker = IoUPersonTracker(require_motion_after_dropout=True, max_missed_frames=1)
    # A stationary or reversing prefix followed by one jump is not a trajectory.
    for seq, x in enumerate((first_x, 0.2, 0.216), 1):
        before = tracker.update(moving(seq, x))
    assert not tracker.update(moving(4)).persons
    returned = tracker.update(moving(5, 0.248))
    assert returned.persons[0].track_id != before.persons[0].track_id
    assert claim(returned).segment_id != claim(before).segment_id
