from datetime import timedelta

import pytest
from test_mf05_mf06_pipeline import configuration, make_pipeline
from test_tracking import batch, detection

from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.tracking import IoUPersonTracker


def make_sample(k, *, missing=False, color=b"\x20\x30\x40", rival=False, distant=False):
    x = 240 + min(k, 5) * 4
    boxes = (
        []
        if missing
        else [
            detection("person", ((x - 10) / 640, 0.25, (x + 10) / 640, 0.34 if distant else 0.45))
        ]
    )
    if rival:
        boxes.append(detection("person", ((x + 11) / 640, 0.25, (x + 31) / 640, 0.45)))
    b = batch(k, *boxes).model_copy(
        update={"captured_at": batch(0).captured_at + timedelta(milliseconds=k * 320)}
    )
    pixels = bytearray(b"\xb0" * 640 * 480 * 3)
    for y in range(120, 170):
        start = (y * 640 + x - 7) * 3
        pixels[start : start + 42] = color * 14
    frame = FrameEnvelope(
        stream_id=b.stream_id,
        camera_external_id=b.camera_external_id,
        session_id=b.session_id,
        sequence_number=k,
        captured_at=b.captured_at,
        width=640,
        height=480,
        payload=bytes(pixels),
    )
    return b, frame


def sample(tracker, k, *, revision=1, **kwargs):
    b, frame = make_sample(k, **kwargs)
    return tracker.update(b, source_frame=frame, view_revision=revision)


def test_three_misses_restore_only_the_display_number():
    tracker = IoUPersonTracker()
    for k in range(3):
        before = sample(tracker, k)
    for k in range(3, 6):
        assert not sample(tracker, k, missing=True).persons
    checkpoint = tracker.checkpoint_state()
    after = sample(tracker, 6)
    assert after.persons[0].track_id == before.persons[0].track_id
    assert after.subject_segments[0].segment_id != before.subject_segments[0].segment_id
    tracker.restore_state(checkpoint)
    assert sample(tracker, 6).persons[0].track_id == 1


@pytest.mark.parametrize(
    "case", ["replacement", "blank", "rival", "revision", "expired", "budget", "nearby"]
)
def test_do_not_reuse_an_uncertain_owner(case):
    tracker = IoUPersonTracker(max_missed_frames=1 if case == "budget" else 2)
    for k in range(3):
        sample(tracker, k)
    for k in range(3, 6):
        sample(
            tracker,
            k,
            missing=True,
            color=b"\xb0" * 3 if k == 4 and case == "blank" else b"\x20\x30\x40",
            rival=case == "nearby" and k == 4,
        )
    if case == "expired":
        sample(tracker, 6, missing=True)
    result = sample(
        tracker,
        7 if case == "expired" else 6,
        color=b"\x20\x30\xfe" if case == "replacement" else b"\x20\x30\x40",
        rival=case == "rival",
        revision=2 if case == "revision" else 1,
    )
    assert result.persons and all(p.track_id != 1 for p in result.persons)


def test_pipeline_recovery_with_exact_source_frames():
    pipeline = make_pipeline()
    ids = []
    for k in range(7):
        b, frame = make_sample(k, missing=3 <= k < 6)
        event = pipeline.observe(
            b,
            source_frame=frame,
            region_configuration=configuration(),
            event_id=f"00000000-0000-4000-8000-00000000001{k}",
        )
        ids.append(None if event is None else event.observations[0].track_id)
    assert ids == [1, 1, 1, None, None, None, 1]


def test_frame_binding_failure_does_not_consume_recovery():
    tracker = IoUPersonTracker()
    for k in range(6):
        sample(tracker, k, missing=k >= 3)
    b, frame = make_sample(6)
    with pytest.raises(ValueError, match="exact source"):
        tracker.update(
            b, source_frame=frame.model_copy(update={"sequence_number": 5}), view_revision=1
        )
    assert sample(tracker, 6).persons[0].track_id == 1


def test_uniform_occluder_with_similar_color_breaks_continuity():
    tracker = IoUPersonTracker()
    for k in range(7):
        result = sample(tracker, k, missing=3 <= k < 6, color=bytes([176 if k == 4 else 141]) * 3)
    assert result.persons[0].track_id != 1


def test_small_person_six_misses_and_second_dropout():
    tracker = IoUPersonTracker()
    for k in range(3):
        sample(tracker, k, distant=True)
    for k in range(3, 9):
        assert not sample(tracker, k, distant=True, missing=True).persons
        if k == 6:
            state = tracker.checkpoint_state()
    assert sample(tracker, 9, distant=True).persons[0].track_id == 1
    for k in (10, 11):
        assert not sample(tracker, k, distant=True, missing=True).persons
    assert sample(tracker, 12, distant=True).persons[0].track_id == 1
    tracker.restore_state(state)
    for k in (7, 8):
        sample(tracker, k, distant=True, missing=True)
    assert sample(tracker, 9, distant=True).persons[0].track_id == 1


@pytest.mark.parametrize(
    "case", ["rival", "substitute", "hidden", "seven", "no_frame", "profile", "timeout", "revision"]
)
def test_long_gap_rejects_unreliable_visual_match(case):
    tracker = IoUPersonTracker()
    for k in range(9):
        b, f = make_sample(
            k,
            distant=True,
            missing=k >= 3,
            rival=k == 7 and case == "rival",
            color=b"\xb0" * 3 if k == 7 and case == "hidden" else b"\x20\x30\x40",
        )
        if k == 7 and case == "profile":
            b = b.model_copy(update={"model_version": "new"})
        tracker.update(
            b,
            source_frame=None if case == "no_frame" and k == 7 else f,
            view_revision=2 if case == "revision" and k == 7 else 1,
        )
    if case == "seven":
        sample(tracker, 9, missing=True, distant=True)
    b, f = make_sample(
        10 if case == "seven" else 9,
        distant=True,
        color=b"\xff\x30\x40" if case == "substitute" else b"\x20\x30\x40",
    )
    if case == "timeout":
        change = {"captured_at": b.captured_at + timedelta(seconds=1)}
        b, f = b.model_copy(update=change), f.model_copy(update=change)
    assert tracker.update(b, source_frame=f, view_revision=1).persons[0].track_id != 1


def test_same_center_color_but_different_silhouette_is_not_a_match():
    tracker = IoUPersonTracker()
    for k in range(9):
        sample(tracker, k, distant=True, missing=k >= 3)
    b, f = make_sample(9, distant=True)
    # Same center and sides as the stored color signature, but just a
    # narrow stripe in the middle of a much wider, light-colored object.
    pixels = bytearray(f.payload)
    for y in range(120, 170):
        start = (640 * y + 253) * 3
        pixels[start : start + 42] = b"\xff" * 15 + b"\x20\x30\x40" * 5 + b"\xff" * 12
    result = tracker.update(
        b, source_frame=f.model_copy(update={"payload": bytes(pixels)}), view_revision=1
    )
    assert result.persons[0].track_id != 1


@pytest.mark.parametrize("misses", [1, 2, 3, 6])
def test_live_short_and_long_visual_recovery_requires_unbroken_support(misses):
    for replaced in (False, True):
        tracker = IoUPersonTracker(require_motion_after_dropout=True)
        for k in range(3):
            before = sample(tracker, k, distant=True)
        for k in range(3, 3 + misses):
            color = b"\xb0" * 3 if replaced and k == 3 else b"\x20\x30\x40"
            assert not sample(tracker, k, missing=True, color=color, distant=True).persons
        after = sample(tracker, 3 + misses, distant=True)
        assert (after.persons[0].track_id == before.persons[0].track_id) != replaced
        assert after.subject_segments[0].segment_id != before.subject_segments[0].segment_id


@pytest.mark.parametrize("merge_at", [4, 6])
def test_unrelated_merge_does_not_erase_a_distant_visual_return(merge_at):
    tracker = IoUPersonTracker(require_motion_after_dropout=True)
    for k in range(7):
        b, frame = make_sample(k, missing=3 <= k < 6, distant=True)
        # Two neighbours on the right collapse into one ambiguous box.
        right = [(0.72, 0.2, 0.85, 0.6), (0.77, 0.2, 0.90, 0.6)]
        if k >= merge_at:
            right = [(0.74, 0.2, 0.88, 0.6)]
        extra = tuple(detection("person", box) for box in right)
        result = tracker.update(
            b.model_copy(update={"detections": b.detections + extra}), source_frame=frame
        )
        left = [p.track_id for p in result.persons if p.bounding_box.x1 < 0.5]
        assert left == ([] if 3 <= k < 6 else [1])


@pytest.mark.parametrize("gap", [2, 3])
@pytest.mark.parametrize(
    "case", ["visible", "covered", "rival", "replacement", "slow", "neighbour", "flat", "occluded"]
)
def test_medium_person_requires_continuous_visual_support(gap, case):
    tracker = IoUPersonTracker(require_motion_after_dropout=True)
    for k in range(4 + gap):
        x = 240 + 2 * k
        target = detection("person", ((x - 40) / 640, 0.25, (x + 40) / 640, 0.75))
        missing = 3 <= k < 3 + gap
        boxes = [] if missing else [target]
        if case == "neighbour" or (case == "rival" and k == 3 + gap):
            boxes.append(detection("person", (0.49, 0.25, 0.60, 0.75)))
        if case == "occluded" and k == 3:
            boxes.append(detection("person", (0.406, 0.25, 0.55, 0.75)))
        stamp = batch(0).captured_at + timedelta(milliseconds=k * (100 if case == "slow" else 33))
        b = batch(k, *boxes).model_copy(update={"captured_at": stamp})
        _, frame = make_sample(k)
        pixels = bytearray(b"\xb0" * 640 * 480 * 3)
        if not (k == 4 and case == "covered"):
            for row in range(120, 360):
                start = (row * 640 + x - 34) * 3
                colour = 40 if row < 200 else 90
                if case == "flat":
                    colour = 64
                if case == "replacement" and k == 3 + gap:
                    colour = 130 - colour
                pixels[start : start + 68 * 3] = bytes([colour]) * (68 * 3)
        result = tracker.update(
            b,
            source_frame=frame.model_copy(update={"payload": bytes(pixels), "captured_at": stamp}),
        )
        if missing:
            assert all(p.track_id != 1 for p in result.persons)
        if k == 2:
            first = result.subject_segments[0].segment_id
    assert result.persons
    owners = [p.track_id for p in result.persons if p.bounding_box == target.bounding_box]
    assert len(owners) == 1
    assert (owners == [1]) == (case in ("visible", "neighbour"))
    if case == "neighbour":
        assert any(p.track_id == 2 and p.bounding_box.x1 == 0.49 for p in result.persons)
    assert all(seg.segment_id != first for seg in result.subject_segments)


def test_same_mean_shirt_colour_cannot_hide_reversed_stripes():
    tracker = IoUPersonTracker(require_motion_after_dropout=True)
    for k in range(6):
        b, frame = make_sample(k, missing=3 <= k < 5)
        pixels = bytearray(frame.payload)
        x = 240 + min(k, 5) * 4
        for y in range(120, 170):
            start = (y * 640 + x - 7) * 3
            shade = 25 if (y < 152) != (k == 5) else 95
            pixels[start : start + 42] = bytes([shade]) * 42
        result = tracker.update(b, source_frame=frame.model_copy(update={"payload": bytes(pixels)}))
    assert result.persons[0].track_id != 1


@pytest.mark.parametrize("edges", [(0.401, 0.505), (0.28, 0.37)])
def test_weak_sidelobe_cannot_inherit_a_strong_person(edges):
    tracker = IoUPersonTracker(require_motion_after_dropout=True)
    for k in range(4):
        box = (0.30, 0.2, 0.50, 0.70) if k < 3 else (edges[0], 0.2, edges[1], 0.70)
        b, frame = make_sample(k)
        stamp = batch(0).captured_at + timedelta(milliseconds=k * 33)
        b = b.model_copy(
            update={
                "detections": (detection("person", box, 0.9 if k < 3 else 0.31),),
                "captured_at": stamp,
            }
        )
        result = tracker.update(b, source_frame=frame.model_copy(update={"captured_at": stamp}))
        if k == 2:
            first = result.subject_segments[0].segment_id
    assert result.persons[0].track_id != 1
    assert result.subject_segments[0].segment_id != first
