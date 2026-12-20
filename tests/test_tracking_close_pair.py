"""Same-frame evidence for resolving overlapping person pairs."""

from datetime import timedelta

import pytest
from test_tracking import batch, detection

from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.tracking import IoUPersonTracker
from smartsite_ai.tracking.continuity import FrameContinuityPolicy

A = (0.30, 0.30, 0.50, 0.80)
B = (0.36, 0.19, 0.56, 0.69)
RED = b"\x15\x15\xdc"
BLUE = b"\xdd\x22\x22"


def observe(
    tracker,
    k,
    people,
    *,
    revision=1,
    period=100,
    confidence=0.95,
    stripe=None,
    sides=None,
    flank=None,
    stripe_rows=None,
    inner_rows=None,
    shoulder_rows=None,
    covered_tint=None,
    lower_center=None,
    right_patch=None,
    visible_bodies=None,
    narrow_band=None,
    band_x=299,
    band_shift=0,
):
    b = batch(
        k,
        *(
            detection("person", box, confidence if j == 0 else 0.94)
            for j, (box, _) in enumerate(people)
        ),
    )
    b = b.model_copy(
        update={"captured_at": batch(0).captured_at + timedelta(milliseconds=period * k)}
    )
    pixels = bytearray(640 * 480 * 3)
    for (x, y, r, z), color in people if visible_bodies is None else visible_bodies:
        center = round(320 * (x + r))
        for row in range(round(y * 480), round(z * 480)):
            start = (row * 640 + center - 17) * 3
            pixels[start : start + 105] = color * 35
    if stripe is not None:
        center, tint = stripe
        for row in range(194, 280):
            start = (row * 640 + center - 17) * 3
            pixels[start : start + 105] = tint * 35
    if lower_center:
        for y in range(207, 245):
            start = (y * 640 + 270) * 3
            pixels[start : start + 63] = lower_center * 21
    if covered_tint:
        for y in range(231, 310):
            start = (y * 640 + 254) * 3
            pixels[start : start + 63] = covered_tint * 21
    if right_patch:
        for y in range(194, 280):
            start = (y * 640 + 263) * 3
            pixels[start : start + 60] = right_patch * 20
    if sides:
        for x, shade in zip((235, 277), sides, strict=True):
            for y in range(195, 284):
                start = (y * 640 + x - 14) * 3
                pixels[start : start + 87] = shade * 29
    if flank:
        for x, shade in zip((293, 305), flank, strict=True):
            for y in range(228, 305):
                start = (y * 640 + x - 4) * 3
                pixels[start : start + 27] = shade * 9
    if narrow_band:
        for y, shade in ((167, BLUE), (194, BLUE), (241, narrow_band), (268, narrow_band)):
            for row in range(y + band_shift - 3, y + band_shift + 4):
                start = (row * 640 + band_x - 3) * 3
                pixels[start : start + 21] = shade * 7
    if shoulder_rows:
        for y, color in zip((167, 194, 220), shoulder_rows, strict=True):
            for row in range(y - 4, y + 5):
                start = (row * 640 + 301) * 3
                pixels[start : start + 27] = color * 9
    for x, rows in ((305, stripe_rows), (293, inner_rows)):
        if rows is None:
            continue
        for y, color in zip((241, 268, 294), rows, strict=True):
            for row in range(y - 4, y + 5):
                start = (row * 640 + x - 4) * 3
                pixels[start : start + 27] = color * 9
    frame = FrameEnvelope(
        stream_id=b.stream_id,
        session_id=b.session_id,
        camera_external_id=b.camera_external_id,
        captured_at=b.captured_at,
        width=640,
        height=480,
        sequence_number=k,
        payload=bytes(pixels),
    )
    return {
        p.track_id: p.bounding_box.x1
        for p in tracker.update(b, source_frame=frame, view_revision=revision).persons
    }


def test_close_pair_matches_by_position_and_color_despite_reversed_order():
    t = IoUPersonTracker()
    observe(t, 0, [(A, RED), (B, BLUE)])
    assert observe(t, 1, [(B, BLUE), (A, RED)]) == {1: 0.30, 2: 0.36}


def test_color_contradiction_or_merge_cannot_inherit_either_id():
    for case in [[(A, BLUE), (B, RED)], [(A, RED)], [(A, RED), (B, BLUE), (B, BLUE)]]:
        t = IoUPersonTracker()
        observe(t, 0, [(A, RED), (B, BLUE)])
        assert not {1, 2}.intersection(observe(t, 1, case))


def test_close_pair_cannot_cross_view_revision():
    t = IoUPersonTracker()
    observe(t, 0, [(A, RED), (B, BLUE)])
    assert not {1, 2}.intersection(observe(t, 1, [(B, BLUE), (A, RED)], revision=2))


def test_indistinguishable_overlaps_do_not_resolve_by_order():
    t = IoUPersonTracker()
    observe(t, 0, [(A, RED), (A, RED)])
    assert set(observe(t, 1, [(A, RED), (A, RED)])) == {3, 4}


def test_partial_return_behind_foreground_needs_motion_and_color():
    for color in (RED, BLUE):
        t = IoUPersonTracker()
        for k, center in enumerate((0.75, 0.72, 0.70)):
            observe(
                t,
                k,
                [
                    ((center - 0.04, 0.25, center + 0.04, 0.55), RED),
                    ((0.55, 0.36, 0.64, 0.71), BLUE),
                ],
            )
        observe(t, 3, [((0.56, 0.36, 0.65, 0.71), BLUE)])
        # A cropped detection reappears near the head of the other person.
        partial = (0.62, 0.25, 0.67, 0.41)
        result = observe(t, 4, [((0.56, 0.36, 0.65, 0.71), BLUE), (partial, color)])
        assert (1 in result) == (color == RED)
        assert result[2] == 0.56


def test_five_hz_crossings_use_both_trajectories_without_swapping_clipped_boxes():
    t = IoUPersonTracker()
    for k, (left, right) in enumerate(((0.31, 0.67), (0.36, 0.62), (0.41, 0.57), (0.46, 0.52))):
        red = (left - 0.09, 0.24, left + 0.09, 0.53 if k == 3 else 0.69)
        blue = (right - 0.09, 0.38, right + 0.09, 0.83)
        assert observe(t, k, [(red, RED), (blue, BLUE)], period=200) == {1: red[0], 2: blue[0]}
    result = observe(
        t, 4, [((0.34, 0.37, 0.52, 0.82), BLUE), ((0.42, 0.27, 0.60, 0.72), RED)], period=200
    )
    assert result == {1: 0.42, 2: 0.34}


def test_partly_hidden_pair_requires_strong_spatial_and_color_agreement():
    clipped = (0.36, 0.19, 0.56, 0.49)
    for color in [BLUE, RED]:
        t = IoUPersonTracker()
        observe(t, 0, [(A, RED), (B, BLUE)])
        ids = observe(t, 1, [(clipped, color), (A, RED)], confidence=0.29)
        if color == BLUE:
            assert ids == {1: 0.30, 2: 0.36}
        else:
            assert not {1, 2}.intersection(ids)


def test_lateral_occlusion_samples_only_the_remaining_side():
    original = (0.30, 0.30, 0.54, 0.80)
    cropped = (0.30, 0.30, 0.46, 0.80)
    other = (0.37, 0.19, 0.57, 0.69)
    for side in (0.38, 0.46):
        t = IoUPersonTracker()
        observe(t, 0, [(original, BLUE), (other, BLUE)], stripe=(round(side * 640), RED))
        ids = observe(t, 1, [(cropped, RED), (other, BLUE)])
        if side == 0.38:
            assert ids == {1: 0.30, 2: 0.37}
        else:
            assert not {1, 2}.intersection(ids)


def test_lower_band_when_feet_reappear_requires_same_top_and_torso():
    short = (0.36, 0.19, 0.56, 0.59)
    for tint in (RED, BLUE):
        t = IoUPersonTracker()
        observe(t, 0, [(A, RED), (short, BLUE)])
        ids = observe(t, 1, [(A, RED), (B, RED)], stripe=(round(0.46 * 640), tint))
        if tint == BLUE:
            assert ids == {1: 0.30, 2: 0.36}
        else:
            assert not {1, 2}.intersection(ids)


def _approach(t, color=BLUE):
    for k in range(3):
        front = (0.26 + 0.01 * k, 0.31, 0.40 + 0.01 * k, 0.61)
        back = (0.38 - 0.02 * k, 0.28, 0.48 - 0.02 * k, 0.47)
        observe(t, k, [(front, RED), (back, color), ((0.68, 0.43, 0.80, 0.73), RED)])


def test_one_sample_clipped_crossing_only_displays_visible_people():
    t = IoUPersonTracker()
    _approach(t)
    foreground = (0.298, 0.29, 0.438, 0.61)
    third = (0.68, 0.43, 0.80, 0.73)
    assert observe(t, 3, [(foreground, RED), (third, RED)]) == {1: 0.298, 3: 0.68}
    after = (0.32, 0.30, 0.46, 0.61)
    rear = (0.30, 0.28, 0.40, 0.58)
    assert observe(t, 4, [(rear, BLUE), (third, RED), (after, RED)]) == {1: 0.32, 2: 0.30, 3: 0.68}


def test_missing_companion_cannot_be_reused_for_an_unrelated_person():
    t = IoUPersonTracker()
    _approach(t)
    observe(t, 3, [((0.298, 0.29, 0.438, 0.61), RED)])
    assert 2 not in observe(t, 4, [((0.34, 0.28, 0.44, 0.47), RED)])


def test_hidden_track_expires_on_ambiguous_split_or_discontinuity():
    front = ((0.32, 0.30, 0.46, 0.61), RED)
    back = ((0.30, 0.28, 0.40, 0.58), BLUE)
    for scene, revision, step in [
        ([front, back, back], 1, 4),
        ([front, (back[0], RED)], 1, 4),
        ([front, back], 2, 4),
        ([front, back], 1, 9),
        ([], 1, 4),
    ]:
        t = IoUPersonTracker()
        _approach(t)
        assert observe(t, 3, [((0.298, 0.29, 0.438, 0.61), RED)]) == {1: 0.298}
        assert 2 not in observe(t, step, scene, revision=revision)
        assert 2 not in observe(t, step + 1, [front, back], revision=revision)


def test_identical_torsos_do_not_resolve_merge_by_motion_alone():
    t = IoUPersonTracker()
    _approach(t, color=RED)
    assert not {1, 2}.intersection(observe(t, 3, [((0.298, 0.29, 0.438, 0.61), RED)]))


def test_three_neighbours_require_reciprocal_visual_matches_even_when_input_order_changes():
    left = ((0.1, 0.3, 0.32, 0.72), RED)
    mid = ((0.2, 0.3, 0.42, 0.72), BLUE)
    right = ((0.3, 0.3, 0.52, 0.72), b"\x11\xdd\x11")
    for scene, accepted in [
        ([right, mid, left], True),
        ([right, left], False),
        ([right, mid, mid, left], False),
        ([right, (mid[0], RED), left], False),
    ]:
        t = IoUPersonTracker()
        observe(t, 0, [left, mid, right])
        ids = observe(t, 1, scene)
        if accepted:
            assert ids == {1: 0.1, 2: 0.2, 3: 0.3}
        else:
            assert not set(ids).intersection({1, 2, 3})


def test_stable_foreground_keeps_its_number_when_background_splits():
    front = ((0.20, 0.32, 0.40, 0.74), RED)
    back = ((0.30, 0.32, 0.50, 0.74), BLUE)
    fragment = ((0.32, 0.33, 0.49, 0.68), BLUE)
    for color, keep in [(RED, True), (BLUE, False)]:
        t = IoUPersonTracker()
        for i in range(4):
            observe(t, i, [front, back])
        ids = observe(t, 4, [fragment, back, (front[0], color)])
        assert (ids.get(1) == 0.2) == keep
        assert 2 not in ids


def test_fast_frames_can_hold_a_distinct_new_foreground_without_claiming_a_split():
    front = ((0.20, 0.32, 0.40, 0.74), RED)
    back = ((0.30, 0.32, 0.50, 0.74), BLUE)
    fragment = ((0.32, 0.33, 0.49, 0.68), BLUE)
    for period, expected in [(33, True), (200, False)]:
        t = IoUPersonTracker()
        observe(t, 0, [front, back], period=period)
        ids = observe(t, 1, [fragment, back, front], period=period)
        assert (ids.get(1) == 0.2) == expected
        assert 2 not in ids


def test_weak_sliver_does_not_interrupt_a_clean_high_rate_match():
    front = ((0.2, 0.3, 0.4, 0.7), RED)
    fragment = ((0.25, 0.3, 0.4, 0.7), RED)
    for confidence, keep in [(0.27, True), (0.70, False)]:
        t = IoUPersonTracker()
        observe(t, 0, [front], period=33)
        ids = observe(t, 1, [fragment, front], period=33, confidence=confidence)
        assert (ids.get(1) == 0.2) == keep


def test_repeated_alternate_crop_cannot_steal_the_stable_torso():
    front = ((0.2, 0.3, 0.4, 0.7), RED)
    narrow = ((0.268, 0.3, 0.4, 0.7), RED)
    for period, color, keep in [(33, RED, True), (33, BLUE, False), (200, RED, False)]:
        t = IoUPersonTracker()
        observe(t, 0, [narrow, front], period=period, confidence=0.27)
        ids = observe(t, 1, [narrow, (front[0], color)], period=period, confidence=0.27)
        assert (ids.get(1) == 0.2) == keep


def test_repeated_equal_crops_do_not_resolve_by_order():
    t = IoUPersonTracker()
    same = ((0.2, 0.3, 0.4, 0.7), RED)
    observe(t, 0, [same, same], period=33, confidence=0.3)
    assert not {1, 2}.intersection(observe(t, 1, [same, same], period=33, confidence=0.3))


def test_shifted_torso_beside_a_split_keeps_only_the_display_number():
    before = ((0.20, 0.30, 0.40, 0.70), RED)
    moved = ((0.234, 0.30, 0.434, 0.70), RED)
    other = ((0.30, 0.30, 0.50, 0.70), BLUE)
    for group in ([moved, other], [other, moved]):
        tracker = IoUPersonTracker(require_motion_after_dropout=True)
        observe(tracker, 0, [before], period=33)
        previous = tracker.checkpoint_state().segments.previous
        prior = {item.segment_id for item in previous.subject_segments}
        assert prior
        assert observe(tracker, 1, group, period=33).get(1) == moved[0][0]
        current = tracker.checkpoint_state().segments.previous
        assert prior.isdisjoint(item.segment_id for item in current.subject_segments)


def test_shifted_torso_rejects_rivals_changed_colours_and_slow_samples():
    for left, colour, period in [(0.26, RED, 33), (0.30, BLUE, 33), (0.30, RED, 100)]:
        tracker = IoUPersonTracker(require_motion_after_dropout=True)
        observe(tracker, 0, [((0.20, 0.30, 0.40, 0.70), RED)], period=period)
        group = [((0.234, 0.30, 0.434, 0.70), colour), ((left, 0.30, left + 0.20, 0.70), BLUE)]
        assert 1 not in observe(tracker, 1, group, period=period)


@pytest.mark.parametrize("reverse", [False, True])
def test_established_torso_beside_entering_rival_needs_clear_lead_and_distinct_bands(reverse):
    for case in ("distinct", "same", "one_band", "tie", "weak", "recent", "slow"):
        tracker = IoUPersonTracker(require_motion_after_dropout=True)
        old = ((0.20, 0.30, 0.40, 0.70), RED)
        moved = ((0.22, 0.30, 0.42, 0.70), RED)
        left = 0.22 if case == "tie" else 0.264
        rival = ((left, 0.30, left + 0.20, 0.70), RED if case == "same" else BLUE)
        period = 100 if case == "slow" else 33
        n = 1 if case == "recent" else 2
        for step in range(n):
            observe(
                tracker, step, [old], period=period, confidence=0.42 if case == "weak" else 0.95
            )
        before = tracker.checkpoint_state().segments.previous
        group = [rival, moved] if reverse else [moved, rival]
        bodies = [moved, rival]
        if case == "one_band":
            bodies.append(((left, 0.46, left + 0.20, 0.70), RED))
        result = observe(tracker, n, group, period=period, visible_bodies=bodies)
        if case == "distinct":
            assert result.get(1) == moved[0][0]
        else:
            assert 1 not in result, case
        after = tracker.checkpoint_state().segments.previous
        assert {s.segment_id for s in before.subject_segments}.isdisjoint(
            s.segment_id for s in after.subject_segments
        )


def test_consistent_crops_survive_an_unrelated_split_at_video_rate():
    a = ((0.2, 0.3, 0.4, 0.7), RED)
    b = ((0.24, 0.3, 0.44, 0.7), BLUE)
    c = ((0.33, 0.3, 0.53, 0.7), RED)
    t = IoUPersonTracker()
    observe(t, 0, [a, b, c], period=33)
    now = observe(t, 1, [b, c, a, c], period=33)
    assert now.get(1) == 0.2 and now.get(2) == 0.24
    assert 3 not in now


def test_fast_high_overlap_uses_distinct_torso_bands_only():
    a = ((0.2, 0.3, 0.44, 0.7), RED)
    b = ((0.24, 0.3, 0.48, 0.7), BLUE)
    c = ((0.34, 0.3, 0.58, 0.7), RED)
    for colour, keep in [(BLUE, True), (RED, False)]:
        t = IoUPersonTracker()
        b = (b[0], colour)
        observe(t, 0, [a, b, c], period=33)
        now = observe(t, 1, [b, c, a, c], period=33)
        assert (now.get(1) == 0.2) == keep
        assert 3 not in now


def test_one_weak_crop_needs_strong_recent_owner_and_exclusive_visual_match():
    a = ((0.2, 0.3, 0.4, 0.7), RED)
    b = ((0.28, 0.3, 0.48, 0.7), BLUE)
    for previous, current, shade, period, keep in [
        (0.9, 0.30, RED, 33, True),
        (0.3, 0.30, RED, 33, False),
        (0.9, 0.30, BLUE, 33, False),
        (0.9, 0.30, RED, 100, False),
        (0.9, 0.25, RED, 33, False),
    ]:
        t = IoUPersonTracker()
        initial = observe(t, 0, [a, b], period=period, confidence=previous)
        owner = next(k for k, x in initial.items() if x == 0.2)
        ids = observe(t, 1, [(a[0], shade), b, b], period=period, confidence=current)
        assert (ids.get(owner) == 0.2) == keep
        assert not (initial.keys() - {owner}) & ids.keys()


def test_rejected_return_cannot_retire_its_replacement_on_the_next_frame():
    tracker = IoUPersonTracker(require_motion_after_dropout=True)
    scene = [(A, RED), ((0.75, 0.19, 0.9, 0.69), BLUE)]
    initial = observe(tracker, 0, scene, period=33)
    observe(tracker, 1, scene[1:], period=33)
    replacement = [(A, BLUE), scene[1]]
    returned = observe(tracker, 2, replacement, period=33)
    assert 1 in initial and 1 not in returned
    assert observe(tracker, 3, replacement, period=33) == returned


def test_two_stable_bands_distinguish_moderate_contrast_neighbours():
    a = ((0.2, 0.3, 0.44, 0.7), RED)
    c = ((0.34, 0.3, 0.58, 0.7), RED)
    for shade, keep in [(bytes([65, 65, 176]), True), (bytes([26, 26, 215]), False)]:
        b = ((0.24, 0.3, 0.48, 0.7), shade)
        t = IoUPersonTracker(require_motion_after_dropout=True)
        observe(t, 0, [a, b, c], period=33)
        now = observe(t, 1, [b, c, a, c], period=33)
        assert (now.get(1) == 0.2) == keep
        assert 3 not in now


def test_weak_shorter_duplicate_requires_a_single_stable_owner():
    full = ((0.41, 0.3, 0.45, 0.5), RED)
    crop = ((0.408, 0.3, 0.45, 0.445), RED)
    for confidence, count in [(0.26, 1), (0.65, 2)]:
        tracker = IoUPersonTracker(require_motion_after_dropout=True)
        for k in range(3):
            observe(tracker, k, [full])
        result = observe(tracker, 3, [crop, full], confidence=confidence)
        assert len(result) == count
        if count == 1:
            assert result == {1: 0.41}
    fresh = IoUPersonTracker(require_motion_after_dropout=True)
    assert len(observe(fresh, 0, [crop, full], confidence=0.26)) == 2


def test_wide_composite_requires_two_stable_people_and_no_third_owner():
    front = ((0.30, 0.30, 0.40, 0.80), RED)
    back = ((0.35, 0.18, 0.46, 0.75), BLUE)
    wide = ((0.30, 0.30, 0.46, 0.80), RED)
    for reverse in (True, False):
        tracker = IoUPersonTracker(require_motion_after_dropout=True)
        for k in range(4):
            before = observe(tracker, k, [front, back], period=33)
        assert len(before) == 2
        for k in range(4, 7):
            people = [wide, front, back] if reverse else [wide, back, front]
            assert observe(tracker, k, people, period=33, confidence=0.55) == before

    for scene in ([wide, front, back], [front], [back], []):
        tracker = IoUPersonTracker(require_motion_after_dropout=True)
        for k in range(3):
            observe(tracker, k, scene, period=33)
        assert len(observe(tracker, 3, [wide, front, back], period=33, confidence=0.55)) == 3


def test_weak_torso_beside_stable_neighbour_does_not_reset_owner():
    front = ((0.30, 0.30, 0.40, 0.80), RED)
    back = ((0.35, 0.18, 0.46, 0.75), BLUE)
    short = ((0.35, 0.18, 0.46, 0.59), BLUE)
    t = IoUPersonTracker(require_motion_after_dropout=True)
    for k in range(3):
        before = observe(t, k, [front, back], period=33)
    assert observe(t, 3, [short, front, back], period=33, confidence=0.26) == before


def test_brief_central_occlusion_requires_both_distinct_sides():
    person = ((0.30, 0.30, 0.50, 0.70), RED)
    neighbour = ((0.39, 0.30, 0.59, 0.70), BLUE)
    for sides, keep in [((RED, BLUE), True), ((RED, RED), False), ((BLUE, RED), False)]:
        t = IoUPersonTracker(require_motion_after_dropout=True)
        for k in range(3):
            observe(t, k, [person, neighbour], period=33, sides=(RED, BLUE))
        ids = observe(
            t,
            3,
            [(person[0], bytes([60, 65, 180])), neighbour],
            period=33,
            confidence=0.27,
            sides=sides,
        )
        assert (ids.get(1) == 0.30) == keep


def test_stable_sides_keep_foreground_only_when_alternate_crop_is_distinct():
    person = ((0.3, 0.3, 0.5, 0.7), RED)
    for width, keep in [(0.32, True), (0.205, False)]:
        t = IoUPersonTracker(require_motion_after_dropout=True)
        for k in range(3):
            observe(t, k, [person], period=33, sides=(RED, BLUE))
        rival = ((0.30, 0.30, 0.30 + width, 0.7), BLUE)
        ids = observe(t, 3, [person, rival], period=33, confidence=0.33, sides=(RED, BLUE))
        assert (1 in ids) == keep


def test_hidden_neighbour_returns_only_with_independent_support():
    front = ((0.30, 0.30, 0.40, 0.80), RED)
    back = ((0.34, 0.18, 0.46, 0.75), BLUE)
    for misses, returned, keep in [
        (1, [back], True),
        (2, [back], True),
        (3, [back], True),
        (4, [back], False),
        (1, [(back[0], RED)], False),
        (1, [back, back], False),
    ]:
        t = IoUPersonTracker(require_motion_after_dropout=True)
        for k in range(3):
            assert observe(t, k, [front, back], period=33) == {1: 0.30, 2: 0.34}
        previous = t.checkpoint_state().segments.previous
        segment = next(s.segment_id for s in previous.subject_segments if s.track_id == 2)
        for k in range(3, 3 + misses):
            assert observe(t, k, [front], period=33) == {1: 0.30}
        state = t.checkpoint_state()
        scene = [*returned, front]
        result = observe(t, 3 + misses, scene, period=33)
        assert (result.get(2) == 0.34) == keep
        current = t.checkpoint_state().segments.previous
        assert all(s.segment_id != segment for s in current.subject_segments)
        if keep:
            assert (
                next(
                    s for s in current.subject_segments if s.track_id == 2
                ).previous_sequence_number
                is None
            )
        t.restore_state(state)
        assert observe(t, 3 + misses, scene, period=33) == result
        t.restore_state(state)
        assert 2 not in observe(t, 3 + misses, scene, revision=2, period=33)


def test_confirmed_return_keeps_composite_filter_until_fresh_history_is_ready():
    front = ((0.30, 0.30, 0.40, 0.80), RED)
    back = ((0.34, 0.18, 0.46, 0.75), BLUE)
    combined = ((0.30, 0.30, 0.46, 0.80), RED)
    t = IoUPersonTracker(require_motion_after_dropout=True)
    for k in range(3):
        observe(t, k, [front, back], period=33)
    assert observe(t, 3, [front], period=33) == {1: 0.30}
    for k in range(4, 8):
        assert observe(t, k, [combined, front, back], period=33, confidence=0.55) == {
            1: 0.30,
            2: 0.34,
        }


def test_near_stationary_occlusion_needs_stable_exposed_flank_and_front():
    front = ((0.34, 0.30, 0.44, 0.80), RED)
    rear = (0.38, 0.20, 0.50, 0.75)
    for flank, other, keep in [
        ((BLUE, RED), RED, True),
        ((RED, BLUE), RED, False),
        ((BLUE, RED), BLUE, False),
    ]:
        t = IoUPersonTracker(require_motion_after_dropout=True)
        for k in range(4):
            initial = observe(t, k, [front, (rear, BLUE)], period=33, flank=(BLUE, RED))
        result = observe(t, 4, [(front[0], other), (rear, RED)], period=33, flank=flank)
        assert (result == initial) == keep


def test_weakly_overlapping_third_person_can_still_cover_the_exposed_flank():
    front = ((0.34, 0.30, 0.44, 0.80), RED)
    rear = (0.38, 0.20, 0.50, 0.75)
    third = ((0.47, 0.44, 0.59, 0.91), BLUE)
    for enters in (True, False):
        t = IoUPersonTracker(require_motion_after_dropout=True)
        for k in range(4):
            people = [front, (rear, BLUE)]
            if not enters:
                people.append(third)
            initial = observe(t, k, people, period=33, flank=(BLUE, RED))
        rear_id = next(i for i, x in initial.items() if x == rear[0])
        people = [front, (rear, RED)]
        if enters:
            people.append(third)
        result = observe(t, 4, people, period=33, flank=(BLUE, RED))
        assert rear_id not in result
        assert rear[0] in result.values()


def test_hidden_return_matching_only_upper_band_cannot_inherit_rear_id():
    front = ((0.30, 0.30, 0.40, 0.80), RED)
    back = ((0.34, 0.18, 0.46, 0.75), BLUE)
    for misses in (1, 2):
        tracker = IoUPersonTracker(require_motion_after_dropout=True)
        for k in range(3):
            assert observe(tracker, k, [front, back], period=33) == {1: 0.30, 2: 0.34}
        for k in range(3, 3 + misses):
            assert observe(tracker, k, [front], period=33) == {1: 0.30}
        # Same upper shirt, but a different colour across every lower band.
        result = observe(tracker, 3 + misses, [back, front], period=33, stripe=(256, RED))
        assert result == {1: 0.30, 3: 0.34}


def test_hidden_return_rejects_mixed_moderate_and_strong_lower_disagreement():
    front = ((0.30, 0.30, 0.40, 0.80), RED)
    back = ((0.34, 0.18, 0.46, 0.75), BLUE)
    tracker = IoUPersonTracker(require_motion_after_dropout=True)
    for k in range(3):
        assert observe(tracker, k, [front, back], period=33) == {1: 0.30, 2: 0.34}
    for k in (3, 4):
        assert observe(tracker, k, [front], period=33) == {1: 0.30}
    changed = bytes((185, 34, 34))
    result = observe(tracker, 5, [back, front], period=33, stripe=(256, changed), right_patch=RED)
    assert result == {1: 0.30, 3: 0.34}


def test_hidden_return_must_have_one_neighbour_in_current_geometry_too():
    front = ((0.30, 0.30, 0.40, 0.80), RED)
    back = ((0.34, 0.18, 0.46, 0.75), BLUE)
    shifted = ((0.347, 0.18, 0.467, 0.75), BLUE)
    third = ((0.422, 0.18, 0.542, 0.75), BLUE)
    for scene in ([front, shifted, third], [third, shifted, front]):
        tracker = IoUPersonTracker(require_motion_after_dropout=True)
        for k in range(3):
            assert observe(tracker, k, [front, back], period=33) == {1: 0.30, 2: 0.34}
        assert observe(tracker, 3, [front], period=33) == {1: 0.30}
        # Third proposal overlaps the old crop by 19%, the new crop by 23%.
        result = observe(tracker, 4, scene, period=33)
        assert 2 not in result
        assert result[1] == 0.30
        assert sorted(result.values()) == [0.30, 0.347, 0.422]


def test_independently_tracked_passer_above_exposed_side_does_not_break_continuity():
    front = ((0.34, 0.30, 0.44, 0.80), RED)
    rear = (0.38, 0.20, 0.50, 0.75)
    passer = ((0.386, 0.16, 0.495, 0.335), b"\x11\xdd\x11")
    for established in (True, False):
        t = IoUPersonTracker(require_motion_after_dropout=True)
        for k in range(4):
            scene = [front, (rear, BLUE)]
            if established:
                scene.append(passer)
            initial = observe(t, k, scene, period=33, flank=(BLUE, RED))
        result = observe(t, 4, [passer, front, (rear, RED)], period=33, flank=(BLUE, RED))
        assert (result.get(2) == rear[0]) == established
        if established:
            assert result == initial


def test_distant_lower_person_keeps_number_beside_a_taller_merged_proposal():
    rear = ((0.39, 0.32, 0.42, 0.48), BLUE)
    front = ((0.37, 0.40, 0.414, 0.56), RED)
    merged = ((0.381, 0.32, 0.438, 0.56), BLUE)
    visible = ((0.38, 0.40, 0.437, 0.56), RED)
    for reverse in (True, False):
        for colour, rival in ((RED, BLUE), (BLUE, BLUE), (RED, RED)):
            t = IoUPersonTracker(require_motion_after_dropout=True)
            for k in range(3):
                assert observe(t, k, [front, rear], stripe=(251, RED)) == {1: 0.37, 2: 0.39}
            scene = [(merged[0], rival), (visible[0], colour)]
            if reverse:
                scene.reverse()
            before = t.checkpoint_state().segments.previous
            result = observe(t, 3, scene, stripe=(261, colour))
            keep = colour == RED and rival == BLUE
            assert (result.get(1) == 0.38) == keep
            assert 2 not in result
            if keep:
                after = t.checkpoint_state().segments.previous
                assert {s.segment_id for s in before.subject_segments}.isdisjoint(
                    s.segment_id for s in after.subject_segments
                )
                assert observe(t, 4, scene, stripe=(261, colour))[1] == 0.38
                split = [((0.395, 0.40, 0.441, 0.56), BLUE), rear]
                assert 1 not in observe(t, 5, split, stripe=(267, BLUE))


def test_sparse_nested_pair_needs_consistent_motion_before_retaining_display_number():
    rear = ((0.39, 0.32, 0.42, 0.48), BLUE)
    merged = ((0.381, 0.32, 0.438, 0.56), BLUE)
    visible = ((0.38, 0.40, 0.437, 0.56), RED)
    for starts, keep in (((0.34, 0.355, 0.37), True), ((0.37, 0.37, 0.37), False)):
        tracker = IoUPersonTracker(require_motion_after_dropout=True)
        for k, x in enumerate(starts):
            front = ((x, 0.40, x + 0.044, 0.56), RED)
            assert (
                observe(
                    tracker, k, [front, rear], period=200, stripe=(round(640 * (x + 0.022)), RED)
                )[1]
                == x
            )
        result = observe(tracker, 3, [merged, visible], period=200, stripe=(261, RED))
        assert (result.get(1) == 0.38) == keep


def test_sparse_motion_below_iou_gate_preserves_display_only_with_contrast():
    rear = ((0.39, 0.32, 0.42, 0.48), BLUE)
    merged = ((0.382, 0.32, 0.425, 0.56), BLUE)
    for colour in (RED, BLUE):
        tracker = IoUPersonTracker(require_motion_after_dropout=True)
        for k, x in enumerate((0.31, 0.33, 0.35)):
            front = ((x, 0.40, x + 0.04, 0.56), RED)
            assert (
                observe(
                    tracker, k, [front, rear], period=200, stripe=(round(640 * (x + 0.02)), RED)
                )[1]
                == x
            )
        visible = ((0.37, 0.40, 0.425, 0.56), colour)
        before = tracker.checkpoint_state().segments.previous
        result = observe(tracker, 3, [merged, visible], period=200, stripe=(255, colour))
        assert (result.get(1) == 0.37) == (colour == RED)
        if colour == RED:
            after = tracker.checkpoint_state().segments.previous
            assert {s.segment_id for s in before.subject_segments}.isdisjoint(
                s.segment_id for s in after.subject_segments
            )


def test_sparse_widening_after_crossing_requires_exposed_colour_and_resets_segment():
    for other, shade, extra in (
        (BLUE, RED, []),
        (RED, RED, []),
        (BLUE, BLUE, []),
        (BLUE, RED, [((0.423, 0.39, 0.46, 0.55), RED)]),
    ):
        rear = ((0.371, 0.27, 0.405, 0.45), other)
        tracker = IoUPersonTracker(require_motion_after_dropout=True)
        for k, x in enumerate((0.36, 0.375, 0.39)):
            front = ((x, 0.40, x + 0.032, 0.56), RED)
            assert observe(tracker, k, [rear, front], period=200)[2] == x
        before = tracker.checkpoint_state().segments.previous
        widened = ((0.403, 0.40, 0.456, 0.56), b"\x90\x90\x90")
        result = observe(tracker, 3, [rear, widened, *extra], period=200, stripe=(255, shade))
        assert (result.get(2) == 0.403) == (other == BLUE and shade == RED and not extra)
        if other == BLUE and shade == RED and not extra:
            after = tracker.checkpoint_state().segments.previous
            assert before.subject_segments[1].segment_id not in {
                s.segment_id for s in after.subject_segments
            }


def test_dropped_sample_near_a_nested_pair_needs_consistent_exposed_edge():
    rear = ((0.39, 0.32, 0.415, 0.48), BLUE)
    merged = ((0.384, 0.32, 0.427, 0.56), BLUE)
    for start, colour, retain, skip in (
        (0.354, RED, True, 0),
        (0.376, RED, False, 0),
        (0.354, BLUE, False, 0),
        (0.35, RED, True, 1),
    ):
        tracker = IoUPersonTracker(
            require_motion_after_dropout=True,
            continuity_policy=FrameContinuityPolicy(
                max_source_sequence_gap=2, max_capture_gap=timedelta(milliseconds=250)
            ),
        )
        for k, (x, right) in enumerate(((start, 0.397), (0.364, 0.398), (0.37, 0.399))):
            front = ((x, 0.40, right, 0.56), RED)
            assert (
                observe(
                    tracker,
                    k + (skip if k else 0),
                    [front, rear],
                    stripe=(round(320 * (x + right)), RED),
                )[1]
                == x
            )
        visible = ((0.383, 0.40, 0.426, 0.56), colour)
        before = tracker.checkpoint_state().segments.previous
        result = observe(tracker, 4 + skip, [merged, visible], stripe=(259, colour))
        assert (result.get(1) == 0.383) == retain
        if retain:
            after = tracker.checkpoint_state().segments.previous
            assert {s.segment_id for s in before.subject_segments}.isdisjoint(
                s.segment_id for s in after.subject_segments
            )


def test_longer_merge_needs_two_matching_bands_and_a_continuous_neighbour():
    front = ((0.30, 0.30, 0.40, 0.80), RED)
    back = ((0.34, 0.18, 0.46, 0.75), BLUE)
    for misses, period, changed, keep in (
        (3, 33, False, True),
        (2, 100, False, True),
        (3, 100, False, True),
        (3, 100, True, False),
        (4, 33, False, False),
        (3, 120, False, False),
    ):
        t = IoUPersonTracker(require_motion_after_dropout=True)
        for k in range(3):
            assert observe(t, k, [front, back], period=period) == {1: 0.30, 2: 0.34}
        for k in range(3, 3 + misses):
            assert observe(t, k, [front], period=period) == {1: 0.30}
        checkpoint = t.checkpoint_state()
        for order in ([front, back], [back, front]):
            t.restore_state(checkpoint)
            result = observe(
                t, 3 + misses, order, period=period, stripe=(256, RED) if changed else None
            )
            assert (result.get(2) == 0.34) == keep
            if keep:
                segments = t.checkpoint_state().segments.previous.subject_segments
                assert next(s for s in segments if s.track_id == 2).previous_sequence_number is None


def test_sparse_crossing_after_two_or_three_missing_frames_needs_distinct_stable_neighbour():
    rear = ((0.39, 0.29, 0.42, 0.45), BLUE)
    for elapsed, colour, keep in (
        (3, RED, True),
        (4, RED, True),
        (4, BLUE, False),
        (5, RED, False),
    ):
        tracker = IoUPersonTracker(
            require_motion_after_dropout=True,
            continuity_policy=FrameContinuityPolicy(
                max_source_sequence_gap=5, max_capture_gap=timedelta(milliseconds=500)
            ),
        )
        for k, x in enumerate((0.34, 0.355, 0.37)):
            front = ((x, 0.4, x + 0.04, 0.56), RED)
            assert observe(tracker, k, [front, rear], stripe=(round((x + 0.02) * 640), RED))[1] == x
        x = 0.37 + elapsed * 0.015
        before = tracker.checkpoint_state().segments.previous
        result = observe(
            tracker,
            2 + elapsed,
            [rear, ((x, 0.4, x + 0.04, 0.56), colour)],
            stripe=(round((x + 0.02) * 640), colour),
        )
        assert (result.get(1) == x) == keep
        if keep:
            after = tracker.checkpoint_state().segments.previous
            assert before.subject_segments[0].segment_id not in {
                s.segment_id for s in after.subject_segments
            }


def test_three_misses_allow_only_a_supported_outer_patch_on_exposed_side():
    front = ((0.30, 0.30, 0.40, 0.80), RED)
    back = ((0.34, 0.18, 0.46, 0.75), BLUE)
    for stripe_x, keep in ((240, True), (272, False)):
        t = IoUPersonTracker(require_motion_after_dropout=True)
        for k in range(3):
            observe(t, k, [front, back], period=33)
        for k in range(3, 6):
            observe(t, k, [front], period=33)
        result = observe(t, 6, [front, back], stripe=(stripe_x, RED), period=33)
        assert (result.get(2) == 0.34) == keep


def test_dropout_with_similar_shirts_requires_unbroken_exposed_texture():
    front = ((0.34, 0.30, 0.44, 0.80), BLUE)
    rear = ((0.38, 0.20, 0.50, 0.75), BLUE)
    pattern = (BLUE, RED, BLUE)
    for misses in (2, 3):
        for fault in (None, "flat", "lower", "replacement", "covered", "interrupted", "revision"):
            t = IoUPersonTracker(require_motion_after_dropout=True)
            rows = (BLUE,) * 3 if fault == "flat" else pattern
            for k in range(3):
                initial = observe(t, k, [front, rear], period=33, stripe_rows=rows)
            target = next(i for i, left in initial.items() if left == 0.38)
            for k in range(3, 3 + misses):
                people = [front]
                if fault == "covered" and k == 4:
                    people.append(((0.47, 0.44, 0.59, 0.91), RED))
                visible = observe(
                    t,
                    k,
                    people,
                    period=33,
                    stripe_rows=None if fault == "interrupted" and k == 4 else rows,
                )
                assert target not in visible
            saved = t.checkpoint_state()
            for order in ([front, rear], [rear, front]):
                t.restore_state(saved)
                result = observe(
                    t,
                    3 + misses,
                    order,
                    period=33,
                    revision=2 if fault == "revision" else 1,
                    stripe=(282, RED) if fault == "lower" else None,
                    stripe_rows=(RED, BLUE, RED) if fault == "replacement" else rows,
                )
                assert (result.get(target) == 0.38) == (fault is None), fault
                if fault is None:
                    segments = t.checkpoint_state().segments.previous.subject_segments
                    assert (
                        next(s for s in segments if s.track_id == target).previous_sequence_number
                        is None
                    )


def test_slightly_shifted_return_needs_two_matching_torso_bands_beside_exposed_stripe():
    front = ((0.34, 0.30, 0.44, 0.80), BLUE)
    rear = ((0.38, 0.20, 0.50, 0.75), BLUE)
    pattern = (BLUE, RED, BLUE)
    for changed in (False, True):
        t = IoUPersonTracker(require_motion_after_dropout=True)
        for k in range(3):
            initial = observe(t, k, [front, rear], period=33, stripe_rows=pattern)
        target = next(i for i, left in initial.items() if left == 0.38)
        for k in range(3, 6):
            observe(t, k, [front], period=33, stripe_rows=pattern)
        shifted = ((0.39, 0.21, 0.51, 0.76), BLUE)
        result = observe(
            t,
            6,
            [front, shifted],
            period=33,
            stripe_rows=pattern,
            stripe=(282, RED) if changed else None,
        )
        assert (result.get(target) == 0.39) == (not changed)


def test_inner_stripe_must_remain_visible_on_every_frame_of_a_dropout():
    front = ((0.34, 0.30, 0.44, 0.80), BLUE)
    rear = ((0.38, 0.20, 0.50, 0.75), BLUE)
    pattern = (BLUE, RED, BLUE)
    for fault in (None, "swap", "blocked"):
        t = IoUPersonTracker(require_motion_after_dropout=True)
        for k in range(3):
            initial = observe(t, k, [front, rear], period=33, inner_rows=pattern)
        target = next(i for i, left in initial.items() if left == 0.38)
        for k in range(3, 6):
            visible = [front]
            if fault == "blocked" and k == 4:
                visible.append(((0.455, 0.46, 0.58, 0.95), RED))
            swap = fault == "swap" and k == 4
            assert target not in observe(
                t,
                k,
                visible,
                period=33,
                inner_rows=None if swap else pattern,
                stripe_rows=pattern if swap else None,
            )
        result = observe(t, 6, [front, rear], period=33, inner_rows=pattern)
        assert (result.get(target) == 0.38) == (fault is None)


def test_missing_front_is_not_replaced_by_a_weak_box_covering_both_people():
    front = ((0.30, 0.30, 0.40, 0.80), RED)
    back = ((0.35, 0.18, 0.46, 0.75), BLUE)
    wide = ((0.30, 0.30, 0.46, 0.80), RED)
    for others in ([], [((0.76, 0.1, 0.9, 0.8), BLUE)]):
        for confidence in (0.45, 0.95):
            t = IoUPersonTracker(require_motion_after_dropout=True)
            for k in range(4):
                before = observe(t, k, [front, back], period=33)
            result = observe(
                t,
                4,
                [wide, back, *others],
                period=33,
                confidence=confidence,
                visible_bodies=[front, back, *others],
            )
            if confidence < 0.5:
                assert sorted(result.values()) == [0.35] + [0.76] * len(others)
            else:
                assert len(result) == 2 + len(others)
            assert len(before) == 2


def test_close_group_after_two_misses_needs_stronger_colour_support():
    for colour in (BLUE, bytes((185, 34, 34))):
        t = IoUPersonTracker(require_motion_after_dropout=True)
        front = ((0.23, 0.27, 0.295, 0.63), BLUE)
        rear = ((0.264, 0.28, 0.339, 0.674), BLUE)
        for k in range(4):
            assert observe(t, k, [front, rear], period=33) == {1: 0.23, 2: 0.264}
        for k in (4, 5):
            assert observe(t, k, [front], period=33) == {1: 0.23}
        result = observe(
            t,
            6,
            [((0.239, 0.27, 0.301, 0.64), BLUE), ((0.269, 0.285, 0.345, 0.674), colour)],
            period=33,
        )
        assert (result.get(2) == 0.269) == (colour == BLUE)


def test_two_stable_obstructions_need_a_continuous_exposed_stripe():
    rear = ((0.38, 0.20, 0.50, 0.75), BLUE)
    left = ((0.34, 0.30, 0.44, 0.80), BLUE)
    high = ((0.35, 0.10, 0.46, 0.52), RED)
    pattern = (BLUE, RED, BLUE)
    for misses in (2, 3):
        for fault in (None, "vanish", "interrupted", "replacement", "new"):
            t = IoUPersonTracker(require_motion_after_dropout=True)
            for k in range(3):
                initial = observe(t, k, [left, high, rear], period=33, stripe_rows=pattern)
            target = next(i for i, x in initial.items() if x == 0.38)
            for k in range(3, 3 + misses):
                scene = [left] if k == 4 and fault == "vanish" else [high, left]
                rows = None if k == 4 and fault == "interrupted" else pattern
                assert target not in observe(t, k, scene, period=33, stripe_rows=rows)
            saved = t.checkpoint_state()
            for order in ([left, high, rear], [rear, high, left]):
                t.restore_state(saved)
                if fault == "new":
                    order.append(((0.41, 0.20, 0.51, 0.78), RED))
                result = observe(
                    t,
                    3 + misses,
                    order,
                    period=33,
                    stripe_rows=pattern,
                    stripe=(282, RED) if fault == "replacement" else None,
                )
                assert (result.get(target) == 0.38) == (fault is None)


def test_similar_shoulders_require_two_distinct_lower_patches_through_return():
    front = ((0.30, 0.30, 0.40, 0.80), BLUE)
    rear = ((0.34, 0.18, 0.46, 0.75), BLUE)
    for misses in (2, 3):
        for replacement in (False, True):
            t = IoUPersonTracker(require_motion_after_dropout=True)
            for k in range(3):
                before = observe(t, k, [front, rear], period=33, stripe=(256, RED))
            target = next(i for i, x in before.items() if x == 0.34)
            for k in range(3, 3 + misses):
                assert target not in observe(t, k, [front], period=33)
            result = observe(
                t, 3 + misses, [rear, front], period=33, stripe=None if replacement else (256, RED)
            )
            assert (result.get(target) == 0.34) == (not replacement)


def test_matching_shirt_does_not_override_a_changed_side_after_two_misses():
    front = ((0.34, 0.30, 0.44, 0.80), RED)
    rear = ((0.38, 0.20, 0.50, 0.75), BLUE)
    for replacement in (False, True):
        t = IoUPersonTracker(require_motion_after_dropout=True)
        for k in range(3):
            initial = observe(t, k, [front, rear], period=33, flank=(BLUE, BLUE))
        target = next(i for i, x in initial.items() if x == 0.38)
        for k in (3, 4):
            assert target not in observe(t, k, [front], period=33)
        result = observe(
            t, 5, [rear, front], period=33, flank=(RED, RED) if replacement else (BLUE, BLUE)
        )
        assert (result.get(target) == 0.38) == (not replacement)


def test_partial_stripe_needs_same_two_distinct_rows_throughout():
    front = ((0.34, 0.30, 0.44, 0.80), BLUE)
    rear = ((0.38, 0.20, 0.50, 0.75), BLUE)
    original = (BLUE, RED, BLUE)
    neutral = bytes((80, 80, 80))
    for fault in (None, "alternate", "flat", "return"):
        t = IoUPersonTracker(require_motion_after_dropout=True)
        for k in range(3):
            initial = observe(t, k, [front, rear], period=33, stripe_rows=original)
        target = next(i for i, x in initial.items() if x == 0.38)
        for k in range(3, 6):
            rows = (neutral, RED, BLUE)
            if fault == "alternate" and k == 4:
                rows = (BLUE, RED, neutral)
            if fault == "flat":
                rows = (BLUE, neutral, BLUE)
            assert target not in observe(t, k, [front], period=33, stripe_rows=rows)
        result = observe(
            t,
            6,
            [rear, front],
            period=33,
            stripe_rows=original if fault != "return" else (BLUE, BLUE, RED),
        )
        assert (result.get(target) == 0.38) == (fault is None)


def test_covered_side_colour_change_needs_stable_opposite_texture():
    front = ((0.34, 0.30, 0.445, 0.80), RED)
    rear = ((0.38, 0.20, 0.50, 0.75), BLUE)
    for textured in (True, False):
        t = IoUPersonTracker(require_motion_after_dropout=True)
        rows = (BLUE, RED, BLUE) if textured else (BLUE, BLUE, BLUE)
        for k in range(3):
            initial = observe(t, k, [front, rear], period=33, stripe_rows=rows, inner_rows=rows)
        target = next(i for i, x in initial.items() if x == 0.38)
        for k in (3, 4):
            observe(t, k, [front], period=33)
        result = observe(
            t,
            5,
            [front, rear],
            period=33,
            stripe_rows=rows,
            inner_rows=rows,
            covered_tint=bytes((90, 95, 100)),
        )
        assert (result.get(target) == 0.38) == textured


def test_continuous_upper_patch_survives_untextured_lower_torso():
    front = ((0.34, 0.30, 0.44, 0.80), BLUE)
    rear = ((0.38, 0.20, 0.50, 0.75), BLUE)
    pattern = (BLUE, RED, BLUE)
    for misses in (2, 3):
        for fault in (None, "covered", "interrupted", "changed"):
            t = IoUPersonTracker(require_motion_after_dropout=True)
            for k in range(3):
                initial = observe(t, k, [front, rear], period=33, shoulder_rows=pattern)
            target = next(i for i, x in initial.items() if x == 0.38)
            for k in range(3, 3 + misses):
                scene = [front]
                if fault == "covered" and k == 4:
                    scene.append(((0.47, 0.28, 0.55, 0.42), RED))
                rows = None if fault == "interrupted" and k == 4 else pattern
                assert target not in observe(t, k, scene, period=33, shoulder_rows=rows)
            result = observe(
                t,
                3 + misses,
                [rear, front],
                period=33,
                shoulder_rows=(RED, BLUE, RED) if fault == "changed" else pattern,
            )
            assert (result.get(target) == 0.38) == (fault is None)


def test_foreground_contrast_loss_needs_uninterrupted_alternative_support():
    front = ((0.34, 0.30, 0.44, 0.80), RED)
    rear = ((0.38, 0.20, 0.50, 0.75), BLUE)
    pattern = (BLUE, RED, BLUE)
    for misses in (2, 3):
        for interrupted in (False, True):
            t = IoUPersonTracker(require_motion_after_dropout=True)
            for k in range(3):
                initial = observe(t, k, [front, rear], period=33, shoulder_rows=pattern)
            target = next(i for i, x in initial.items() if x == 0.38)
            for k in range(3, 3 + misses):
                person = front if k == 3 else (front[0], BLUE)
                rows = None if interrupted and k == 3 else pattern
                assert target not in observe(t, k, [person], period=33, shoulder_rows=rows)
            result = observe(
                t, 3 + misses, [rear, (front[0], BLUE)], period=33, shoulder_rows=pattern
            )
            assert (result.get(target) == 0.38) == (not interrupted)


def test_exposed_upper_and_lower_colour_survive_without_a_vertical_edge():
    # Two plain bands with a boundary between strips. No single strip has texture.
    front = ((0.34, 0.30, 0.44, 0.80), BLUE)
    rear = ((0.38, 0.20, 0.50, 0.75), BLUE)
    colours = {"stripe_rows": (RED,) * 3, "shoulder_rows": (BLUE,) * 3}
    for misses in (2, 3):
        for fault in (None, "covered", "flat", "changed", "duplicate", "view", "lost"):
            tracker = IoUPersonTracker(require_motion_after_dropout=True)
            for k in range(3):
                before = observe(tracker, k, [front, rear], period=33, **colours)
            target = next(i for i, x in before.items() if x == 0.38)
            for k in range(3, 3 + misses):
                people = [front]
                samples = colours
                if k == 4:
                    if fault == "covered":
                        people.append(((0.47, 0.28, 0.55, 0.42), RED))
                    if fault == "flat":
                        samples = dict(colours, shoulder_rows=(RED,) * 3)
                    if fault == "lost":
                        people = []
                assert target not in observe(tracker, k, people, period=33, **samples)
            state = tracker.checkpoint_state()
            for order in ([front, rear], [rear, front]):
                tracker.restore_state(state)
                if fault == "duplicate":
                    order.append(rear)
                result = observe(
                    tracker,
                    3 + misses,
                    order,
                    period=33,
                    revision=2 if fault == "view" else 1,
                    stripe=(282, RED) if fault == "changed" else None,
                    **colours,
                )
                assert (result.get(target) == 0.38) == (fault is None), fault
                if fault is None:
                    subjects = tracker.checkpoint_state().segments.previous.subject_segments
                    assert (
                        next(s for s in subjects if s.track_id == target).previous_sequence_number
                        is None
                    )


def test_matching_foreground_band_cannot_link_a_replacement_to_the_hidden_person():
    front = ((0.34, 0.30, 0.455, 0.80), BLUE)
    rear = ((0.38, 0.20, 0.50, 0.75), BLUE)
    patches = {"stripe_rows": (RED, BLUE, RED), "shoulder_rows": (BLUE, RED, BLUE)}
    for misses in (2, 3):
        tracker = IoUPersonTracker(require_motion_after_dropout=True)
        for k in range(3):
            seen = observe(tracker, k, [front, rear], period=33, **patches)
        target = next(i for i, x in seen.items() if x == 0.38)
        for k in range(3, 3 + misses):
            assert target not in observe(tracker, k, [front], period=33, **patches)
        # Both central bands overlap the obstruction. The unchanged lower
        # colour can belong to that person, not the new upper torso.
        result = observe(
            tracker, 3 + misses, [(rear[0], RED), front], period=33, lower_center=BLUE, **patches
        )
        assert target not in result
        assert 0.38 in result.values()


def test_new_neighbour_of_shifted_return_blocks_exposed_points_recovery():
    front = ((0.34, 0.30, 0.44, 0.80), BLUE)
    rear = ((0.38, 0.20, 0.50, 0.75), BLUE)
    patches = {"stripe_rows": (RED,) * 3, "shoulder_rows": (BLUE,) * 3}
    for misses in (2, 3):
        tracker = IoUPersonTracker(require_motion_after_dropout=True)
        for k in range(3):
            seen = observe(tracker, k, [front, rear], period=33, **patches)
        target = next(i for i, x in seen.items() if x == 0.38)
        for k in range(3, 3 + misses):
            assert target not in observe(tracker, k, [front], period=33, **patches)
        checkpoint = tracker.checkpoint_state()
        # The extra neighbour competes only at the old position, then only
        # at the new position. In isolation both small shifts are legitimate.
        for shift_x, rival_x in ((0.385, 0.302), (0.375, 0.298)):
            shifted = ((shift_x, 0.20, shift_x + 0.12, 0.75), BLUE)
            rival = ((rival_x, 0.20, rival_x + 0.12, 0.75), RED)
            for order in ([shifted, front], [front, shifted]):
                tracker.restore_state(checkpoint)
                control = observe(tracker, 3 + misses, order, period=33, **patches)
                assert control.get(target) == shift_x
            for scene in ([shifted, front, rival], [rival, front, shifted]):
                tracker.restore_state(checkpoint)
                result = observe(tracker, 3 + misses, scene, period=33, **patches)
                assert target not in result
                assert sorted(result.values()) == [rival_x, 0.34, shift_x]


def test_missing_obstruction_requires_continuous_two_band_evidence_and_unique_return():
    rear = ((0.38, 0.20, 0.50, 0.75), BLUE)
    left = ((0.34, 0.30, 0.44, 0.80), BLUE)
    high = ((0.35, 0.10, 0.46, 0.52), RED)
    distant = ((0.75, 0.2, 0.91, 0.7), RED)
    patches = {"stripe_rows": (RED,) * 3, "shoulder_rows": (BLUE,) * 3}
    for remaining in ([], [high]):
        for misses in (2, 3):
            for fault in (
                None,
                "front_returns",
                "replaced",
                "lost",
                "rival",
                "revision",
                "flat",
                "empty",
            ):
                tracker = IoUPersonTracker(require_motion_after_dropout=True)
                for k in range(3):
                    seen = observe(
                        tracker, k, [left, *remaining, rear, distant], period=33, **patches
                    )
                owner = next(i for i, x in seen.items() if x == 0.38)
                for k in range(3, 3 + misses):
                    visible = [*remaining, distant]
                    samples = patches
                    if fault == "front_returns" and k >= 4:
                        visible.append(left)
                    if k == 4:
                        if fault == "lost":
                            samples = {}
                        if fault == "flat":
                            samples = dict(patches, shoulder_rows=(RED,) * 3)
                        if fault == "empty":
                            visible = []
                    assert owner not in observe(tracker, k, visible, period=33, **samples)
                state = tracker.checkpoint_state()
                scene = [rear, *remaining, distant]
                if fault == "front_returns":
                    scene.append(left)
                if fault == "rival":
                    scene.append(((0.41, 0.2, 0.53, 0.75), BLUE))
                for order in (scene, scene[::-1]):
                    tracker.restore_state(state)
                    result = observe(
                        tracker,
                        3 + misses,
                        order,
                        period=33,
                        revision=2 if fault == "revision" else 1,
                        stripe=(282, RED) if fault == "replaced" else None,
                        **patches,
                    )
                    assert (result.get(owner) == 0.38) == (fault in (None, "front_returns")), (
                        remaining,
                        misses,
                        fault,
                    )
                    if fault is None:
                        segments = tracker.checkpoint_state().segments.previous.subject_segments
                        segment = next(s for s in segments if s.track_id == owner)
                        assert segment.previous_sequence_number is None


def test_return_cannot_use_one_merged_detection_as_both_obstructions():
    left = ((0.34, 0.30, 0.44, 0.80), BLUE)
    second = ((0.325, 0.30, 0.425, 0.80), RED)
    merged = ((0.3325, 0.30, 0.4325, 0.80), BLUE)
    rear = ((0.38, 0.20, 0.50, 0.75), BLUE)
    distant = ((0.75, 0.20, 0.91, 0.70), RED)
    patches = {"stripe_rows": (RED,) * 3, "shoulder_rows": (BLUE,) * 3}
    for misses in (2, 3):
        tracker = IoUPersonTracker(require_motion_after_dropout=True)
        for k in range(3):
            seen = observe(tracker, k, [second, left, rear, distant], period=33, **patches)
        owner = next(i for i, x in seen.items() if x == 0.38)
        assert owner not in observe(tracker, 3, [left, distant], period=33, **patches)
        for k in range(4, 3 + misses):
            assert owner not in observe(tracker, k, [merged, distant], period=33, **patches)
        state = tracker.checkpoint_state()
        for scene in ([merged, distant, rear], [rear, distant, merged]):
            tracker.restore_state(state)
            result = observe(tracker, 3 + misses, scene, period=33, **patches)
            assert 0.38 in result.values()
            assert owner not in result


def test_an_intermediate_flat_patch_cannot_support_two_initially_distinct_bands():
    left = ((0.34, 0.30, 0.44, 0.80), BLUE)
    rear = ((0.38, 0.20, 0.50, 0.75), BLUE)
    distant = ((0.75, 0.20, 0.91, 0.70), RED)
    patches = {"stripe_rows": (bytes([100] * 3),) * 3, "shoulder_rows": (bytes([148] * 3),) * 3}
    flat = (bytes([124] * 3),) * 3
    for interrupted in (False, True):
        tracker = IoUPersonTracker(require_motion_after_dropout=True)
        for k in range(3):
            seen = observe(tracker, k, [left, rear, distant], period=33, **patches)
        owner = next(i for i, x in seen.items() if x == 0.38)
        for k in (3, 4):
            samples = (
                dict(stripe_rows=flat, shoulder_rows=flat) if interrupted and k == 4 else patches
            )
            assert owner not in observe(tracker, k, [distant], period=33, **samples)
        result = observe(tracker, 5, [rear, distant], period=33, **patches)
        assert (result.get(owner) == 0.38) == (not interrupted)


def test_one_weak_obstruction_cannot_enable_a_stationary_reassociation():
    left = ((0.34, 0.30, 0.44, 0.80), BLUE)
    rear = ((0.38, 0.20, 0.50, 0.75), BLUE)
    other = ((0.75, 0.20, 0.91, 0.70), RED)
    patches = {"stripe_rows": (RED,) * 3, "shoulder_rows": (BLUE,) * 3}
    tracker = IoUPersonTracker(require_motion_after_dropout=True)
    for k in range(2):
        seen = observe(tracker, k, [rear, other], period=33, **patches)
    owner = next(i for i, x in seen.items() if x == 0.38)
    assert owner in observe(tracker, 2, [left, rear, other], confidence=0.10, period=33, **patches)
    for k in (3, 4):
        assert owner not in observe(tracker, k, [other], period=33, **patches)
    assert owner not in observe(tracker, 5, [rear, other], period=33, **patches)


@pytest.mark.parametrize("band_shift", [0, 13])
@pytest.mark.parametrize("band_x", [299, 309])
def test_thin_exposed_band_needs_distinct_points_at_both_heights(band_shift, band_x):
    rear = ((0.38, 0.20, 0.50, 0.75), BLUE)
    front = ((0.34, 0.30, 0.44, 0.80), BLUE)
    distant = ((0.75, 0.2, 0.91, 0.7), RED)
    for misses in (2, 3):
        for fault in ("absent", "flat", "different", "continuous"):
            tracker = IoUPersonTracker(require_motion_after_dropout=True)
            for k in range(3):
                seen = observe(
                    tracker,
                    k,
                    [front, rear, distant],
                    period=33,
                    band_shift=band_shift,
                    band_x=band_x,
                    narrow_band=RED,
                )
            owner = next(i for i, x in seen.items() if x == 0.38)
            for k in range(3, 3 + misses):
                band = RED
                if k == 4:
                    if fault == "absent":
                        band = None
                    if fault == "flat":
                        band = BLUE
                seen = observe(
                    tracker,
                    k,
                    [distant],
                    period=33,
                    band_shift=band_shift,
                    band_x=band_x,
                    narrow_band=band,
                )
                assert owner not in seen
            result = observe(
                tracker,
                3 + misses,
                [distant, rear],
                period=33,
                band_shift=band_shift,
                band_x=band_x,
                narrow_band=BLUE if fault == "different" else RED,
            )
            assert (result.get(owner) == 0.38) == (fault == "continuous"), (misses, fault)


def test_transient_weak_overlap_needs_independent_texture_before_and_through_dropout():
    owner = ((0.38, 0.20, 0.50, 0.75), BLUE)
    extra = ((0.395, 0.18, 0.58, 0.77), RED)
    distant = ((0.75, 0.2, 0.91, 0.7), RED)
    textured = {"stripe_rows": (RED,) * 3, "shoulder_rows": (BLUE,) * 3}
    for misses in (2, 3):
        for fault in ("clean", "new-colours", "established", "strong", "gap", "replacement"):
            tracker = IoUPersonTracker(require_motion_after_dropout=True)
            for k in range(3):
                others = [extra] if k == 2 or (fault == "established" and k == 1) else []
                samples = {} if fault == "new-colours" and k < 2 else textured
                seen = observe(
                    tracker,
                    k,
                    [*others, owner, distant],
                    period=33,
                    confidence=0.95 if not others or fault == "strong" else 0.30,
                    **samples,
                )
                if k == 1:
                    tid = next(i for i, x in seen.items() if x == 0.38)
            assert seen.get(tid) == 0.38
            for k in range(3, 3 + misses):
                samples = {} if fault == "gap" and k == 4 else textured
                assert tid not in observe(tracker, k, [distant], period=33, **samples)
            state = tracker.checkpoint_state()
            for scene in ([distant, owner], [owner, distant]):
                tracker.restore_state(state)
                samples = {} if fault == "replacement" else textured
                actual = observe(tracker, 3 + misses, scene, period=33, **samples)
                assert (actual.get(tid) == 0.38) == (fault == "clean"), (misses, fault)


@pytest.mark.parametrize("gap", [2, 3])
@pytest.mark.parametrize(
    "case",
    ["same", "replaced", "obscured", "lost_neighbour", "partial", "late", "rival", "new_view"],
)
def test_grazing_neighbour_needs_continuous_support(gap, case):
    t = IoUPersonTracker(require_motion_after_dropout=True)
    # IoU 1/7. The upper torso is plain, but the waist remains distinct.
    neighbour = ((0.45, 0.30, 0.65, 0.80), BLUE)
    owner = (A, RED)
    for k in range(gap + 4):
        returning = k == gap + 3
        missing = 3 <= k < gap + 3
        person = (A, BLUE) if returning and case == "replaced" else owner
        others = [] if case == "lost_neighbour" and k == 4 else [neighbour]
        if case == "rival" and returning:
            others.append(((0.22, 0.30, 0.42, 0.80), BLUE))
        scene = others if missing else [*others, person]
        blocked = case == "obscured" and k == 4
        result = observe(
            t,
            k,
            list(reversed(scene)) if k % 2 else scene,
            visible_bodies=others if blocked else [*others, person],
            period=100 if case == "late" else 33,
            revision=2 if case == "new_view" and returning else 1,
            sides=None if blocked else (BLUE, BLUE),
            stripe=None if blocked else (221, RED if returning and case == "partial" else BLUE),
        )
        if k == 2:
            original = next(tid for tid, x in result.items() if x == A[0])
        if missing:
            assert original not in result
    assert (result.get(original) == A[0]) == (case == "same")


@pytest.mark.parametrize("gap", [2, 3])
@pytest.mark.parametrize("fault", [None, "hidden", "swapped", "too_small"])
def test_small_rear_torso_requires_continuous_contrast(gap, fault):
    t = IoUPersonTracker(require_motion_after_dropout=True)
    width = 36 if fault == "too_small" else 46
    rear = (((256 - width / 2) / 640, 0.30, (256 + width / 2) / 640, 0.56), BLUE)
    front = ((0.40, 0.30, 0.47, 0.56), BLUE)
    for k in range(gap + 4):
        missing = 3 <= k < gap + 3
        scene = [front] if missing else [front, rear]
        blank = fault == "hidden" and k == 4
        swapped = fault == "swapped" and k == gap + 3
        result = observe(
            t,
            k,
            scene,
            period=33,
            visible_bodies=[front] if blank else [front, rear],
            stripe=None if blank or swapped else (250, RED),
        )
        if k == 2:
            owner = next(tid for tid, x in result.items() if x == rear[0][0])
        if missing:
            assert owner not in result
    assert (result.get(owner) == rear[0][0]) == (fault is None)


@pytest.mark.parametrize("gap", [2, 3])
@pytest.mark.parametrize("fault", ["none", "blank", "reverse", "diverge", "late", "rival", "wall"])
@pytest.mark.parametrize("initial", [False, True])
def test_distant_stripe_needs_continuous_pixels_and_unique_return(gap, fault, initial):
    tracker = IoUPersonTracker(require_motion_after_dropout=True)
    for k in range(gap + 4):
        missing = 3 <= k < gap + 3
        x = 210 if initial else 210 + 5 * k
        centre = x + (11 if fault == "diverge" and k == gap + 3 else 0)
        bounds = ((centre - 12) / 640, 150 / 480, (centre + 12) / 640, 218 / 480)
        peer = ((x + (18 if initial else 14)) / 640, 105 / 480, (x + 90) / 640, 300 / 480)
        people = [detection("person", peer)]
        if not missing and (not initial or k >= 2):
            people.append(detection("person", bounds, 0.55 if initial and k > 2 else 0.37))
        if fault == "rival" and k == 4:
            people.append(detection("person", bounds))
        stamp = batch(0).captured_at + timedelta(milliseconds=k * (100 if fault == "late" else 33))
        b = batch(k, *people).model_copy(update={"captured_at": stamp})
        pixels = bytearray(b"\x55" * 640 * 480 * 3)
        if not (k == 3 and fault == "blank"):
            for row in range(164, 183):
                radius = 55 if fault == "wall" else (6 if initial else 7)
                offset = (row * 640 + centre - radius) * 3
                bright = (173 <= row < 177) != (fault == "reverse" and k == gap + 3)
                length = (2 * radius + 1) * 3
                pixels[offset : offset + length] = (
                    bytes([150 if bright else (45 if initial else 75)]) * length
                )
        frame = FrameEnvelope(
            stream_id=b.stream_id,
            session_id=b.session_id,
            camera_external_id=b.camera_external_id,
            captured_at=stamp,
            width=640,
            height=480,
            sequence_number=k,
            payload=bytes(pixels),
        )
        tracked = tracker.update(b, source_frame=frame)
        ids = {p.track_id: p.bounding_box.x1 for p in tracked.persons}
        if k == 2:
            original = next(i for i, left in ids.items() if left == bounds[0])
            segment = next(s.segment_id for s in tracked.subject_segments if s.track_id == original)
        if missing and fault != "rival":
            assert original not in ids
    assert (ids.get(original) == bounds[0]) == (fault == "none")

    if fault == "none":
        returned = next(s for s in tracked.subject_segments if s.track_id == original)
        assert returned.segment_id != segment
        assert returned.previous_sequence_number is None


@pytest.mark.parametrize("reverse", [False, True])
def test_unequal_group_preserves_only_clear_high_rate_owner(reverse):
    # Left person moves slightly away while the neighbour disappears.
    left = (0.27, 0.30, 0.47, 0.80)
    for rival, returning, period, keep in (
        (BLUE, RED, 33, True),
        (RED, RED, 33, False),
        (BLUE, BLUE, 33, False),
        (BLUE, RED, 200, False),
    ):
        tracker = IoUPersonTracker(require_motion_after_dropout=True)
        people = [(A, RED), ((0.36, 0.30, 0.56, 0.80), rival)]
        prior = observe(tracker, 0, people[::-1] if reverse else people, period=period)
        owner = next(tid for tid, x in prior.items() if x == A[0])
        old_segments = {
            s.segment_id for s in tracker.checkpoint_state().segments.previous.subject_segments
        }
        result = observe(tracker, 1, [(left, returning)], period=period, confidence=0.31)
        assert len(result) == 1
        assert set(result).intersection(prior) == ({owner} if keep else set())
        assert old_segments.isdisjoint(
            s.segment_id for s in tracker.checkpoint_state().segments.previous.subject_segments
        )


@pytest.mark.parametrize("reverse", [False, True])
def test_shorter_crop_resamples_old_torso_rows_only_when_anchored(reverse):
    for replaced in (False, True):
        t = IoUPersonTracker(require_motion_after_dropout=True)
        pair = [(A, RED), ((0.36, 0.30, 0.56, 0.80), BLUE)]
        # A short stripe falls inside the shorter crop's lower sample but
        # outside the old one's. The underlying two bands must still match.
        stripe = ((0.30, 0.47, 0.50, 0.51), BLUE)
        for k in range(2):
            before = observe(t, k, pair[::-1] if reverse else pair, period=33)
        owner = next(tid for tid, x in before.items() if x == A[0])
        body = (A, BLUE if replaced else RED)
        result = observe(
            t,
            2,
            [((0.30, 0.30, 0.50, 0.71), RED)],
            period=33,
            confidence=0.45,
            visible_bodies=[body, stripe],
        )
        assert (owner in result) == (not replaced)
        assert len(result) == 1


@pytest.mark.parametrize("missed", [2, 3])
@pytest.mark.parametrize(
    "fault",
    [None, "blank", "different", "static", "slow", "rival", "view", "new_edge", "reversal", "weak"],
)
def test_narrow_visible_torso_needs_continuous_unique_motion(missed, fault):
    t = IoUPersonTracker(require_motion_after_dropout=True)
    for k in range(missed + 3):
        last = k == missed + 2
        x = 300 if fault == "static" else 300 - 2 * max(0, k - 1)
        if fault == "reversal" and k == 3:
            x = 300
        rect = ((x - 15) / 640, 0.25, (x + 15) / 640, 0.25 + 100 / 480)
        boxes = [rect] if k < 2 or last else []
        if fault == "rival" and last:
            boxes.append(((x - 7) / 640, 0.25, (x + 23) / 640, 0.25 + 100 / 480))
        if fault == "new_edge" and last:
            boxes.append(((x - 68) / 640, 0.1, (x - 1) / 640, 0.75))
        confidence = 0.31 if fault == "weak" and last else 0.6
        b = batch(k, *(detection("person", box, confidence) for box in boxes))
        b = b.model_copy(
            update={
                "captured_at": batch(0).captured_at
                + timedelta(milliseconds=(100 if fault == "slow" else 33) * k)
            }
        )
        pixels = bytearray(640 * 480 * 3)
        if not (fault == "blank" and k == 2):
            for row in range(140, 190):
                for dx in range(-5, 6):
                    value = (row * 37 + dx * 71) % 240
                    if fault == "different" and last:
                        value = 255 - value
                    offset = (row * 640 + x + dx) * 3
                    pixels[offset : offset + 3] = bytes([value]) * 3
        frame = FrameEnvelope(
            stream_id=b.stream_id,
            session_id=b.session_id,
            camera_external_id=b.camera_external_id,
            captured_at=b.captured_at,
            width=640,
            height=480,
            sequence_number=k,
            payload=bytes(pixels),
        )
        result = t.update(b, source_frame=frame, view_revision=2 if fault == "view" and last else 1)
        if k == 1:
            original = result.persons[0].track_id
            segments = {s.segment_id for s in result.subject_segments}
        if k >= 2 and not last:
            assert not result.persons
        if last:
            assert (original in {p.track_id for p in result.persons}) == (fault is None)
            assert segments.isdisjoint(s.segment_id for s in result.subject_segments)


@pytest.mark.parametrize("missed", [2, 3])
@pytest.mark.parametrize("fault", [None, "replace", "blank", "rival", "weak", "stripe", "diagonal"])
def test_large_visible_torso_needs_unique_continuous_texture(missed, fault):
    tracker = IoUPersonTracker(require_motion_after_dropout=True)
    for k in range(missed + 4):
        last = k == missed + 3
        step = max(0, k - 2) if fault == "diagonal" else 0
        x, y = 320 + 6 * step, 120 + 2 * step
        half_width = 33.9 if last and fault == "diagonal" else 40
        rect = ((x - half_width) / 640, y / 480, (x + half_width) / 640, (y + 200) / 480)
        boxes = [rect] if k < 3 or last else []
        if fault == "rival" and last:
            boxes.append((300 / 640, 0.25, 380 / 640, 320 / 480))
        confidence = 0.42 if fault == "weak" and last else 0.8
        b = batch(k, *(detection("person", box, confidence) for box in boxes))
        b = b.model_copy(
            update={"captured_at": batch(0).captured_at + timedelta(milliseconds=33 * k)}
        )
        pixels = bytearray(640 * 480 * 3)
        if not (fault == "blank" and k == 3):
            for row in range(160, 251):
                for dx in range(-26, 27):
                    value = (row * 37 + abs(dx) * 71 + row * abs(dx)) % 240
                    value = 127 if dx == 0 else value if dx < 0 else 254 - value
                    if fault == "stripe":
                        value = 60 if row % 20 == 10 else 190
                    if fault == "replace" and last:
                        value = 255 - value
                    offset = ((row + 2 * step) * 640 + x + dx) * 3
                    pixels[offset : offset + 3] = bytes([value]) * 3
        frame = FrameEnvelope(
            stream_id=b.stream_id,
            session_id=b.session_id,
            camera_external_id=b.camera_external_id,
            captured_at=b.captured_at,
            width=640,
            height=480,
            sequence_number=k,
            payload=bytes(pixels),
        )
        result = tracker.update(b, source_frame=frame, view_revision=1)
        if k == 2:
            original = result.persons[0].track_id
            segments = {s.segment_id for s in result.subject_segments}
        if k >= 3 and not last:
            assert not result.persons
        if last:
            assert (original in {p.track_id for p in result.persons}) == (
                fault in (None, "diagonal")
            )
            assert segments.isdisjoint(s.segment_id for s in result.subject_segments)


@pytest.mark.parametrize("missed", [2, 3])
@pytest.mark.parametrize(
    "fault",
    [
        None,
        "donor",
        "covered",
        "flat",
        "rival",
        "view",
        "late",
        "absent",
        "discontinuity",
        "matching_peer",
        "narrow_return",
        "fragment",
        "gradual_light",
        "abrupt_light",
        "peer_lost",
        "similar",
        "weak",
        "hidden",
    ],
)
def test_exposed_strips_only_bridge_consistent_crowded_tracks(missed, fault):
    tracker = IoUPersonTracker(require_motion_after_dropout=True)
    for k in range(missed + 4):
        last = k == missed + 3
        x = 180 + k * 4
        target = (x / 640, 0.25, (x + 140) / 640, 0.875)
        front = ((x + 78) / 640, 0.16, (x + 220) / 640, 0.93)
        if last and fault in ("narrow_return", "fragment"):
            visible_width = 60 if fault == "narrow_return" else 45
            target = (x / 640, 0.25, (x + visible_width) / 640, 0.875)
        boxes = [front]
        if k < 3 or last:
            boxes.append(target)
        if fault == "rival" and last:
            boxes.append(((x - 45) / 640, 0.25, (x + 95) / 640, 0.875))
        if fault == "peer_lost" and k == 3:
            boxes = []
        if fault == "hidden" and k == 3:
            boxes = [((x + 4) / 640, 0.16, (x + 220) / 640, 0.93)]
        sequence = k + int(fault == "discontinuity" and k >= 3)
        b = batch(
            sequence,
            *(
                detection(
                    "person", box, 0.4 if fault == "weak" and last and box == target else 0.86
                )
                for box in boxes
            ),
        )
        b = b.model_copy(
            update={
                "captured_at": batch(0).captured_at
                + timedelta(milliseconds=k * (100 if fault == "late" else 33))
            }
        )
        pixels = bytearray(640 * 480 * 3)
        for row in range(120, 420):
            value = 40 if fault == "flat" else 30 + (row // 24 * 53) % 181
            if (last and fault == "donor") or (k == 3 and fault == "covered"):
                value = 255 - value
            if fault == "similar" and last:
                value = 30 + ((540 - row) // 24 * 53) % 181
            if k == 3 and fault == "absent":
                value = 0
            i = (row * 640 + x) * 3
            shift = 0
            if fault == "gradual_light":
                shift = 22 if last else min(16, max(0, k - 2) * 8)
            if fault == "abrupt_light" and last:
                shift = 22
            pixels[i : i + 78 * 3] = bytes([value + shift, 40 + shift, 255 - value + shift]) * 78
            pixels[i + 78 * 3 : i + 220 * 3] = BLUE * 142
        if last and fault == "matching_peer":
            for row in range(77, 446):
                source = 120 + round((row - 77) * 300 / 369)
                value = 30 + (source // 24 * 53) % 181
                i = (row * 640 + x + 78) * 3
                pixels[i : i + 142 * 3] = bytes([value, 40, 255 - value]) * 142
        frame = FrameEnvelope(
            stream_id=b.stream_id,
            session_id=b.session_id,
            camera_external_id=b.camera_external_id,
            captured_at=b.captured_at,
            width=640,
            height=480,
            sequence_number=sequence,
            payload=bytes(pixels),
        )
        if k == 4:
            state = tracker.checkpoint_state()
            tracker = IoUPersonTracker(require_motion_after_dropout=True)
            tracker.restore_state(state)
        result = tracker.update(
            b, source_frame=frame, view_revision=2 if last and fault == "view" else 1
        )
        ids = {p.detection.bounding_box.x1: p.track_id for p in result.persons}
        if k == 2:
            original = ids[target[0]]
            peer = ids[front[0]]
            segments = {s.segment_id for s in result.subject_segments}
        if k > 2 and not last:
            assert original not in ids.values()
        if last:
            assert (ids.get(target[0]) == original) == (
                fault in (None, "gradual_light", "narrow_return")
            )
            if fault in (None, "gradual_light", "narrow_return"):
                assert ids[front[0]] == peer
                returned = {s.segment_id for s in result.subject_segments if s.track_id == original}
                assert len(returned) == 1 and segments.isdisjoint(returned)


@pytest.mark.parametrize("missed", [2, 3])
@pytest.mark.parametrize("fault", [None, "substitute", "ambiguous", "lost_texture", "one_returns"])
def test_simultaneous_crowd_dropout_requires_independent_support(missed, fault):
    tracker = IoUPersonTracker(require_motion_after_dropout=True)
    for k in range(missed + 4):
        last = k == missed + 3
        x = 180 + 3 * k
        boxes = [((x + offset) / 640, 0.25, (x + offset + 140) / 640, 0.875) for offset in (0, 80)]
        people = boxes if k < 3 or last else []
        if last and fault == "one_returns":
            people = boxes[:1]
        if last and fault == "ambiguous":
            people = boxes + [((x - 14) / 640, 0.25, (x + 126) / 640, 0.875)]
        b = batch(k, *(detection("person", box, 0.89) for box in reversed(people)))
        b = b.model_copy(
            update={"captured_at": batch(0).captured_at + timedelta(milliseconds=33 * k)}
        )
        pixels = bytearray(640 * 480 * 3)
        for row in range(120, 420):
            v = 30 + (row // 24 * 53) % 181
            w = 25 + (row // 18 * 41) % 181
            if fault == "substitute" and last:
                w = 255 - w
            start = (row * 640 + x) * 3
            pixels[start : start + 660] = (
                bytes([v, 40, 255 - v]) * 95 + bytes([40, 255 - w, w]) * 125
            )
            if fault == "lost_texture" and k == 3:
                pixels[start + 3 * 95 : start + 660] = bytes(125 * 3)
        frame = FrameEnvelope(
            stream_id=b.stream_id,
            session_id=b.session_id,
            camera_external_id=b.camera_external_id,
            captured_at=b.captured_at,
            width=640,
            height=480,
            sequence_number=k,
            payload=bytes(pixels),
        )
        result = tracker.update(b, source_frame=frame, view_revision=1)
        ids = [
            p.track_id for p in sorted(result.persons, key=lambda p: p.detection.bounding_box.x1)
        ]
        if k == 2:
            original = ids
            assert len(original) == 2
        elif k > 2 and not last:
            assert ids == []
        if last:
            if fault is None:
                assert ids == original
            else:
                assert set(original).isdisjoint(ids)


@pytest.mark.parametrize("mismatch", [None, "recent", "reference", "uniform"])
@pytest.mark.parametrize("missed", [2, 3])
def test_partial_return_needs_contrast_and_agreement_with_both_samples(mismatch, missed):
    from smartsite_ai.tracking.strip_trace import StripTrace

    b = batch(4)
    pixels = bytearray(640 * 480 * 3)
    original = []
    recent = []
    for j in range(72):
        y = 120 + j * 3
        shade = 100 + 30 * (-1 if j % 2 else 1)
        noise = (21, 21, -21, -21, 0, 0, 0, 0)[j % 8]
        first = shade + noise
        last = shade - noise
        if mismatch == "reference":
            first = 200 - first
        if mismatch == "recent":
            last = 200 - last
        if mismatch == "uniform":
            first = last = shade = 100
        original.append((130, y, first, first, first))
        if j < 36:
            recent.append((130, y, last, last, last))
        i = 3 * (640 * y + 130)
        pixels[i : i + 3] = bytes([shade] * 3)
    f = FrameEnvelope(
        stream_id=b.stream_id,
        session_id=b.session_id,
        camera_external_id=b.camera_external_id,
        captured_at=b.captured_at,
        width=640,
        height=480,
        sequence_number=4,
        payload=bytes(pixels),
    )
    trace = StripTrace(
        1,
        (100, 100, 230, 380),
        b.captured_at - timedelta(milliseconds=33),
        frozenset({2}),
        3,
        (640, 480),
        tuple(original),
        tuple(recent),
        missed=missed,
    )
    assert (trace.follow(f, [(0, 174, 250, 400)], trace.box) is not None) == (mismatch is None)


@pytest.mark.parametrize("gap", [2, 3])
@pytest.mark.parametrize("fault", [None, "swap", "occluded", "flat"])
def test_distant_shoulder_keeps_display_id_only_with_continuous_texture(gap, fault):
    tracker = IoUPersonTracker(require_motion_after_dropout=True)
    for k in range(gap + 4):
        last = k == gap + 3
        x = 210 + k * 2
        edge = x + (0 if fault == "occluded" and k == 3 else 9)
        target = (x / 640, 0.25, (x + 48) / 640, 0.55)
        front = (edge / 640, 0.125, (edge + 86) / 640, 0.65)
        boxes = [front, target] if last or k < 3 else [front]
        b = batch(k, *(detection("person", box, 0.85) for box in boxes))
        b = b.model_copy(
            update={"captured_at": batch(0).captured_at + timedelta(milliseconds=33 * k)}
        )
        pixels = bytearray(640 * 480 * 3)
        for row in range(60, 312):
            value = 50 if fault == "flat" else 30 + (row // 12 * 53) % 181
            if fault == "swap" and last:
                value = 255 - value
            base = (row * 640 + x) * 3
            pixels[base : base + 27] = bytes([value, 40, 255 - value]) * 9
            start = (row * 640 + edge) * 3
            pixels[start : start + 258] = BLUE * 86
        frame = FrameEnvelope(
            stream_id=b.stream_id,
            session_id=b.session_id,
            camera_external_id=b.camera_external_id,
            captured_at=b.captured_at,
            width=640,
            height=480,
            sequence_number=k,
            payload=bytes(pixels),
        )
        result = tracker.update(b, source_frame=frame)
        ids = {p.detection.bounding_box.x1: p.track_id for p in result.persons}
        if k == 2:
            original = ids[target[0]]
            segments = {s.segment_id for s in result.subject_segments}
        if k > 2 and not last:
            assert original not in ids.values()
        if last:
            assert (ids[target[0]] == original) == (fault is None)
            returned = [
                s.segment_id for s in result.subject_segments if s.track_id == ids[target[0]]
            ]
            assert len(returned) == 1 and segments.isdisjoint(returned)


@pytest.mark.parametrize(
    ("x", "dx", "neighbour"), [(103, -6, (40, 100, 99, 300)), (145, 6, (149, 100, 200, 300))]
)
def test_moving_shoulder_must_not_sample_a_neighbour_outside_previous_box(x, dx, neighbour):
    from smartsite_ai.tracking.strip_trace import StripTrace

    b = batch(4)
    pixels = bytearray(640 * 480 * 3)
    points = []
    for j in range(18):
        y = 150 + j * 5
        shade = 80 if j % 2 else 180
        points.append((x, y, shade, shade, shade))
        i = 3 * (640 * y + x + dx)
        pixels[i : i + 3] = bytes([shade] * 3)
    frame = FrameEnvelope(
        stream_id=b.stream_id,
        session_id=b.session_id,
        camera_external_id=b.camera_external_id,
        captured_at=b.captured_at,
        width=640,
        height=480,
        sequence_number=4,
        payload=bytes(pixels),
    )
    trace = StripTrace(
        1,
        (100, 100, 148, 300),
        b.captured_at - timedelta(milliseconds=33),
        frozenset({2}),
        3,
        (640, 480),
        tuple(points),
    )
    assert trace.follow(frame, [], None) is not None
    assert trace.follow(frame, [neighbour], None) is None


@pytest.mark.parametrize("fault", [None, "changed", "drift", "competing", "no_peer"])
def test_adjacent_strip_needs_stable_geometry_and_independent_neighbour(fault):
    from smartsite_ai.tracking.strip_trace import StripTrace

    tracker = IoUPersonTracker(require_motion_after_dropout=True)
    observe(tracker, 0, [(A, RED), (B, BLUE)], period=33)
    b = batch(1)

    def image(color):
        pixels = bytearray(640 * 480 * 3)
        for row in range(144, 384):
            i = 3 * (640 * row + 192)
            pixels[i : i + 38 * 3] = (color if row < 260 else BLUE) * 38
        return FrameEnvelope(
            stream_id=b.stream_id,
            session_id=b.session_id,
            camera_external_id=b.camera_external_id,
            captured_at=batch(0).captured_at,
            width=640,
            height=480,
            sequence_number=0,
            payload=bytes(pixels),
        )

    trace = StripTrace.start(
        image(RED), 1, (192, 144, 320, 384), [(230, 91, 358, 331)], frozenset({2})
    )
    assert trace
    tracker._strips = (trace,)
    frame = image(BLUE if fault == "changed" else RED)
    frame = frame.model_copy(
        update={"captured_at": frame.captured_at + timedelta(milliseconds=33), "sequence_number": 1}
    )
    target = (0.26, 0.30, 0.46, 0.80) if fault == "drift" else A
    people = (detection("person", target, 0.92), detection("person", B, 0.95))
    if fault == "competing":
        people += (people[0],)
    result = tracker._recover_strips(
        frame, people, {} if fault == "no_peer" else {2: 1}, prior_boxes={}, incoming=()
    )
    assert result == ({0: 1} if fault is None else {})


@pytest.mark.parametrize("change", ["both", "one_band", "lighting", "same"])
def test_unambiguous_overlap_does_not_carry_an_id_to_a_replacement(change):
    tracker = IoUPersonTracker(require_motion_after_dropout=True)
    neighbor = (0.47, 0.31, 0.64, 0.81)
    wider = (0.29, 0.30, 0.53, 0.80)
    for frame in range(3):
        assert observe(tracker, frame, [(A, RED), (neighbor, BLUE)]) == {1: 0.30, 2: 0.47}
    # The adjacent person remains visible. Only the first torso changes.
    current = {"both": BLUE, "lighting": bytes((51, 51, 250))}.get(change, RED)
    bodies = [(neighbor, BLUE), (wider, current)]
    visible = bodies.copy()
    if change == "one_band":
        visible.append(((0.29, 0.42, 0.53, 0.50), BLUE))
    result = observe(tracker, 3, bodies, visible_bodies=visible)
    assert result[2] == 0.47
    assert (1 in result) == (change != "both")
    assert sorted(result.values()) == [0.29, 0.47]


@pytest.mark.parametrize("gap", [1, 2, 3])
@pytest.mark.parametrize(
    "fault",
    [None, "replacement", "lost_texture", "second_candidate", "reverse", "mirror", "peer_lost"],
)
@pytest.mark.parametrize("weak_seed", [False, True])
def test_small_person_returns_beside_moving_foreground(gap, fault, weak_seed):
    check_moving_edge(gap, fault, weak_seed)


@pytest.mark.parametrize(
    "fault", ["rival", "shirt", "brown", "wall_gap", "moving_rival", "partial_shirt"]
)
@pytest.mark.parametrize("seed_confidence", [0.4, 0.52])
def test_anchor_rejects_background_and_competitors(fault, seed_confidence):
    check_moving_edge(2, fault, True, seed_confidence)


@pytest.mark.parametrize("seed_confidence", [0.4, 0.52])
def test_separating_edge_retains_dark_textured_track(seed_confidence):
    check_moving_edge(2, "textured", True, seed_confidence)


def check_moving_edge(gap, fault, weak_seed, seed_confidence=0.4):
    tracker = IoUPersonTracker(require_motion_after_dropout=True)
    exposed = 34 if weak_seed else 23
    segments = []
    for k in range(4 + gap):
        dx = max(0, k - 2) * 12
        x = 200 - dx if fault == "moving_rival" else 160 + dx
        # Adjacent IoUs exceed 0.8, but the visible box grows by a quarter.
        width = (38, 43)[k] if weak_seed and k < 2 else 48
        target = (x / 640, 0.4, (x + width) / 640, 0.625)
        peer = ((x + exposed) / 640, 0.05, (x + 205) / 640, 0.95)
        returning = k == gap + 3
        if fault == "mirror":
            target = (1 - target[2], target[1], 1 - target[0], target[3])
            peer = (1 - peer[2], peer[1], 1 - peer[0], peer[3])
        boxes = [] if fault == "peer_lost" and k == 3 else [peer]
        if k <= 2 or returning:
            boxes.append(target)
        if returning and fault == "second_candidate":
            boxes.append(((x - 5) / 640, 0.4, (x + 43) / 640, 0.625))
        if fault == "rival" and k == 3:
            boxes.append((112 / 640, 0.4, 168 / 640, 0.625))
        if fault == "textured" and k == 3:
            boxes.append((112 / 640, 0.4, 163 / 640, 0.625))
        if fault == "moving_rival" and k == 3:
            boxes.append((150 / 640, 0.4, 198 / 640, 0.625))
        if fault == "reverse":
            boxes.reverse()
        b = batch(
            k,
            *(
                detection(
                    "person",
                    box,
                    (0.4 if returning else seed_confidence)
                    if box == target and (returning or weak_seed)
                    else 0.85,
                )
                for box in boxes
            ),
        )
        at = batch(0).captured_at + timedelta(milliseconds=33 * k)
        pixels = bytearray(640 * 480 * 3)
        for y in range(192, 300):
            start = 3 * (640 * y + (640 - x - exposed if fault == "mirror" else x))
            color = RED if y < 244 else BLUE
            if (fault == "replacement" and returning) or (fault == "lost_texture" and k == 3):
                color = b"\x12\xbb\x11"
            pixels[start : start + exposed * 3] = color * exposed
            if fault in ("shirt", "brown") or (fault == "wall_gap" and k > 2):
                color = bytes([30] * 3)
                if returning and fault == "shirt" and 216 <= y <= 235:
                    color = RED
                if returning and fault == "brown":
                    color = bytes([30, 45, 55])
                pixels[start : start + 3 * exposed] = bytes([220] * 3) * 20 + color * (exposed - 20)
            if fault == "textured":
                # Two thin stripes on dark clothing, same median in both bands.
                stripe = bytes([120 if 222 <= y <= 230 or 252 <= y <= 260 else 20] * 3)
                pixels[start : start + 3 * exposed] = stripe * exposed
            if fault == "partial_shirt":
                color = bytes([30 if y < 246 else 36] * 3)
                if returning and 216 <= y <= 226:
                    color = RED
                pixels[start : start + 3 * exposed] = bytes([220] * 3) * 15 + color * (exposed - 15)
        frame = FrameEnvelope(
            stream_id=b.stream_id,
            session_id=b.session_id,
            camera_external_id=b.camera_external_id,
            captured_at=at,
            width=640,
            height=480,
            sequence_number=k,
            payload=bytes(pixels),
        )
        result = tracker.update(b.model_copy(update={"captured_at": at}), source_frame=frame)
        if 2 < k < gap + 3:
            assert len(result.persons) == len(boxes)
        if k == 2 or returning:
            tid = next(p.track_id for p in result.persons if p.bounding_box.x1 == target[0])
            segments.append(
                (tid, next(s.segment_id for s in result.subject_segments if s.track_id == tid))
            )
    assert (segments[0][0] == segments[1][0]) == (fault in (None, "reverse", "mirror", "textured"))
    assert segments[0][1] != segments[1][1]


@pytest.mark.parametrize("replace_person", [False, True])
def test_weak_sideways_match_needs_consistent_exposed_rows(replace_person):
    tracker = IoUPersonTracker(require_motion_after_dropout=True)
    for k in range(3):
        assert observe(tracker, k, [(A, RED)], period=33) == {1: A[0]}
    moved = (0.37, 0.30, 0.57, 0.8)
    ids = observe(
        tracker,
        3,
        [(moved, bytes((50, 60, 170)) if replace_person else RED)],
        confidence=0.4,
        period=33,
    )
    assert (1 in ids) == (not replace_person)


@pytest.mark.parametrize("gap", [2, 3])
@pytest.mark.parametrize("fault", [None, "swap", "flat", "covered", "rival", "lost_peer"])
def test_lower_strip_only_restores_stable_display_with_unbroken_evidence(gap, fault):
    tracker = IoUPersonTracker(require_motion_after_dropout=True)
    for k in range(gap + 5):
        last = k == gap + 4
        target = (240, 180, 320, 380)
        peer = (258, 56, 360, 380 if fault == "covered" and k == 4 else 350)
        boxes = [] if fault == "lost_peer" and k == 4 else [(peer, 0.86)]
        if last or k < 4:
            boxes.append((target, 0.36))
        if last and fault == "rival":
            boxes.append(((225, 180, 301, 383), 0.62))
        b = batch(
            k,
            *(
                detection("person", (x / 640, y / 480, r / 640, z / 480), c)
                for (x, y, r, z), c in boxes
            ),
        )
        b = b.model_copy(
            update={"captured_at": batch(0).captured_at + timedelta(milliseconds=33 * k)}
        )
        pixels = bytearray(640 * 480 * 3)
        for y in range(351, 380):
            for x in range(240, 320):
                value = 50 if fault == "flat" else (x * 7 + y * 11) % 240
                if last and fault == "swap":
                    value = 255 - value
                pos = (640 * y + x) * 3
                pixels[pos : pos + 3] = bytes([value, 40, 255 - value])
        frame = FrameEnvelope(
            stream_id=b.stream_id,
            session_id=b.session_id,
            camera_external_id=b.camera_external_id,
            captured_at=b.captured_at,
            width=640,
            height=480,
            sequence_number=k,
            payload=bytes(pixels),
        )
        result = tracker.update(b, source_frame=frame)
        ids = {p.detection.bounding_box.x1: p.track_id for p in result.persons}
        if k == 3:
            original = ids[240 / 640]
            segments = {s.segment_id for s in result.subject_segments}
        if k >= 4 and not last:
            assert original not in ids.values()
        if last:
            assert (original in ids.values()) == (fault is None)
            assert segments.isdisjoint(
                s.segment_id for s in result.subject_segments if s.track_id == original
            )


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize(
    "fault", [None, "replacement", "flat", "ambiguous", "late", "miss", "inner"]
)
def test_nested_crop_collapse_needs_an_independent_visual_winner(reverse, fault):
    tracker = IoUPersonTracker(require_motion_after_dropout=True)
    outer = (0.3, 0.1, 0.55, 0.9)
    inner = (0.34, 0.12, 0.51, 0.89)
    first = [(outer, 0.85), (inner, 0.8 if fault == "ambiguous" else 0.41)]
    if reverse:
        first.reverse()
    for k in range(3 if fault == "miss" else 2):
        choices = (
            first if not k else [(inner if fault == "inner" else (0.3, 0.1, 0.533, 0.9), 0.84)]
        )
        if fault == "miss" and k == 1:
            choices = []
        b = batch(k, *(detection("person", box, score) for box, score in choices))
        b = b.model_copy(
            update={
                "captured_at": batch(0).captured_at
                + timedelta(milliseconds=(125 if fault == "late" else 33) * k)
            }
        )
        pixels = bytearray(640 * 480 * 3)
        for x in range(192, 352):
            stripe = int((x - 192) * 12 / (160 if not k else 149))
            val = 90 if fault == "flat" else (stripe * 73) % 240
            if fault == "replacement" and k:
                val = 255 - val
            for c in range(3):
                pixels[x * 3 + c :: 1920] = bytes([val]) * 480
        frame = FrameEnvelope(
            stream_id=b.stream_id,
            session_id=b.session_id,
            camera_external_id=b.camera_external_id,
            captured_at=b.captured_at,
            width=640,
            height=480,
            sequence_number=k,
            payload=bytes(pixels),
        )
        result = tracker.update(b, source_frame=frame)
        if k == 0:
            assert len(result.persons) == 2
            original = next(p.track_id for p in result.persons if p.detection.confidence > 0.82)
            segments = {s.segment_id for s in result.subject_segments}
        elif choices:
            assert (result.persons[0].track_id == original) == (fault is None)
            if fault is None:
                assert segments.isdisjoint(s.segment_id for s in result.subject_segments)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("fault", [None, "flat", "different", "tie", "shifted", "late", "blocked"])
def test_returning_legs_require_unique_top_aligned_torso(reverse, fault):
    tracker = IoUPersonTracker(require_motion_after_dropout=True)
    for k in range(4):
        torso = (0.4, 0.2, 0.56, 0.67)
        choices = [(torso, 0.55), ((0.22, 0.06, 0.44, 0.98), 0.93)]
        if k == 3:
            choices[0] = ((0.4, 0.2, 0.56, 0.85), 0.49)
            choices.append(((0.402, 0.204, 0.558, 0.655), 0.48 if fault == "tie" else 0.32))
            if fault == "shifted":
                choices[-1] = ((0.43, 0.204, 0.59, 0.64), 0.32)
            if fault == "blocked":
                choices.append(((0.45, 0.1, 0.66, 0.9), 0.86))
        if reverse:
            choices.reverse()
        b = batch(k, *(detection("person", box, score) for box, score in choices))
        b = b.model_copy(
            update={
                "captured_at": batch(0).captured_at
                + timedelta(milliseconds=33 * k + (90 if k == 3 and fault == "late" else 0))
            }
        )
        image = bytearray(640 * 480 * 3)
        for y in range(480):
            v = 100 if fault == "flat" else (y // 12 * 77) % 240
            if k == 3 and fault == "different":
                v = 255 - v
            image[y * 1920 : (y + 1) * 1920] = bytes([v]) * 1920
        frame = FrameEnvelope(
            stream_id=b.stream_id,
            session_id=b.session_id,
            camera_external_id=b.camera_external_id,
            captured_at=b.captured_at,
            width=640,
            height=480,
            sequence_number=k,
            payload=bytes(image),
        )
        result = tracker.update(b, source_frame=frame)
        if k == 2:
            old = next(p.track_id for p in result.persons if p.detection.confidence < 0.6)
            prior = {v.segment_id for v in result.subject_segments if v.track_id == old}
    matches = [p for p in result.persons if p.track_id == old]
    assert bool(matches) == (fault is None)
    if matches:
        assert matches[0].detection.confidence == 0.49
        assert prior.isdisjoint(v.segment_id for v in result.subject_segments)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("scene", ["color_offset", "static_bg", "flanking_bystanders"])
def test_nested_crop_collapse_rejects_cross_person_carry(reverse, scene):
    tracker = IoUPersonTracker(require_motion_after_dropout=True)
    w, h = 640, 480
    outer = (0.30, 0.10, 0.55, 0.90)
    inner = (0.34, 0.12, 0.51, 0.89) if scene == "color_offset" else (0.36, 0.11, 0.49, 0.89)
    current = (0.30, 0.10, 0.533, 0.90)
    extras = (
        [((0.14, 0.10, 0.375, 0.90), 0.90), ((0.475, 0.10, 0.71, 0.90), 0.90)]
        if scene == "flanking_bystanders"
        else []
    )
    for k in (0, 1):
        dets = ([(outer, 0.85), (inner, 0.41)] if k == 0 else [(current, 0.84)]) + extras
        if reverse:
            dets.reverse()
        b = batch(k, *(detection("person", box, conf) for box, conf in dets))
        b = b.model_copy(
            update={"captured_at": batch(0).captured_at + timedelta(milliseconds=33 * k)}
        )
        pixels = bytearray(w * h * 3)
        if scene == "color_offset":
            span = 160 if k == 0 else 149
            for x in range(192, 352):
                rel = (x - 192) / span
                v = (
                    90
                    if 0.25 <= rel <= 0.42
                    else 45
                    if 0.42 < rel <= 0.65
                    else 0
                    if rel < 0.25
                    else 75
                )
                for y in range(48, 432):
                    v2 = v + (25 if y < 240 else 0)
                    color = (v2 + 120, v2 + 10, v2 + 10) if k == 0 else (v2 + 10, v2 + 80, v2 + 130)
                    i = 3 * (y * w + x)
                    pixels[i : i + 3] = bytes(color)
        elif scene == "static_bg":
            body = b"\x1e\x1e\xb4" if k == 0 else b"\xb4\x1e\x1e"
            for y in range(h):
                for x in range(w):
                    c = b"\xf0\xf0\xf0" if x < 240 else b"\x0f\x0f\x0f" if x > 304 else body
                    i = 3 * (y * w + x)
                    pixels[i : i + 3] = c
        else:
            pixels[:] = b"\x80\x80\x80" * (w * h)
            body = b"\x1e\x1e\xb4" if k == 0 else b"\xb4\x1e\x1e"
            for y in range(48, 432):
                for x in range(192, 352):
                    pixels[3 * (y * w + x) : 3 * (y * w + x) + 3] = body
                for x in range(90, 240):
                    pixels[3 * (y * w + x) : 3 * (y * w + x) + 3] = b"\xf0\xf0\xf0"
                for x in range(304, 454):
                    pixels[3 * (y * w + x) : 3 * (y * w + x) + 3] = b"\x0f\x0f\x0f"
        frame = FrameEnvelope(
            stream_id=b.stream_id,
            session_id=b.session_id,
            camera_external_id=b.camera_external_id,
            captured_at=b.captured_at,
            width=w,
            height=h,
            sequence_number=k,
            payload=bytes(pixels),
        )
        result = tracker.update(b, source_frame=frame)
        if k == 0:
            original = next(
                p.track_id
                for p in result.persons
                if abs(p.detection.bounding_box.x1 - outer[0]) < 1e-6
                and p.detection.confidence == 0.85
            )
        else:
            cur = next(
                p for p in result.persons if abs(p.detection.bounding_box.x1 - current[0]) < 1e-6
            )
            assert cur.track_id != original


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("fault", [None, "flat", "replacement", "uncovered", "late"])
def test_narrow_duplicate_requires_same_exposed_sleeve(reverse, fault):
    tracker = IoUPersonTracker(require_motion_after_dropout=True)
    for k in range(4):
        x = 210 + k * 3
        front = x + 14 if k < 3 else x + 21
        choices = [
            ((front / 640, 0.1, 0.66, 0.94), 0.9),
            ((x / 640, 0.25, (x + 37) / 640, 0.65), 0.33),
        ]
        if k == 3:
            choices.append((((x + 2) / 640, 0.25, (x + 51) / 640, 0.66), 0.27))
            if fault == "uncovered":
                choices[0] = ((0.6, 0.1, 0.86, 0.94), 0.9)
        if reverse:
            choices.reverse()
        b = batch(k, *(detection("person", box, score) for box, score in choices))
        b = b.model_copy(
            update={
                "captured_at": batch(0).captured_at
                + timedelta(milliseconds=k * 33 + (80 if fault == "late" and k == 3 else 0))
            }
        )
        image = bytearray(640 * 480 * 3)
        for y in range(120, 312):
            v = 90 if fault == "flat" else (y // 10 * 57) % 235
            if fault == "replacement" and k == 3:
                v = 255 - v
            start = 3 * (640 * y + x)
            image[start : start + 63] = bytes([v]) * 63
        frame = FrameEnvelope(
            stream_id=b.stream_id,
            session_id=b.session_id,
            camera_external_id=b.camera_external_id,
            captured_at=b.captured_at,
            width=640,
            height=480,
            sequence_number=k,
            payload=bytes(image),
        )
        result = tracker.update(b, source_frame=frame)
        if k == 2:
            old = next(p.track_id for p in result.persons if p.detection.confidence < 0.5)
            prior = {v.segment_id for v in result.subject_segments if v.track_id == old}
    assert len(result.persons) == (2 if fault is None else 3)
    if fault is None:
        assert old in {p.track_id for p in result.persons}
        assert prior.isdisjoint(v.segment_id for v in result.subject_segments)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("where", ["prior", "prior_low", "current", "shift"])
def test_expanded_torso_preserves_short_proposal_when_a_rival_can_own_the_extension(reverse, where):
    tracker = IoUPersonTracker(require_motion_after_dropout=True)
    image = b"".join(bytes([(y // 12 * 77) % 240]) * 1920 for y in range(480))
    for k in range(4):
        x = 0.315 if where == "shift" and k == 3 else 0.3
        choices = [((x, 0.1, x + 0.2, 0.66), 0.38)]
        if k < 3 and where.startswith("prior"):
            choices.append(((0.31, 0.60 if where == "prior" else 0.62, 0.49, 0.86), 0.85))
        if k == 3:
            choices.append(((x, 0.1, x + 0.2, 0.86), 0.55))
            if where == "current":
                choices.append(((0.35, 0.44, 0.55, 0.86), 0.85))
            if where == "shift":
                choices.append(((0.2, 0.1, 0.4, 0.66), 0.85))
        if reverse:
            choices.reverse()
        b = batch(k, *(detection("person", box, score) for box, score in choices))
        b = b.model_copy(
            update={"captured_at": batch(0).captured_at + timedelta(milliseconds=k * 33)}
        )
        frame = FrameEnvelope(
            stream_id=b.stream_id,
            session_id=b.session_id,
            camera_external_id=b.camera_external_id,
            captured_at=b.captured_at,
            width=640,
            height=480,
            sequence_number=k,
            payload=image,
        )
        result = tracker.update(b, source_frame=frame)
    assert any(p.detection.confidence == 0.38 for p in result.persons)


@pytest.mark.parametrize("gap", [2, 3])
@pytest.mark.parametrize(
    "failure",
    [
        "none",
        "swap",
        "cut",
        "same",
        "third",
        "missing_edge",
        "stranger",
        "rival",
        "shift",
        "flat_return",
        "sliver",
        "dormant_rival",
        "hidden_rival",
    ],
)
def test_two_distinct_shirts_inside_one_box_do_not_share_evidence(gap, failure):
    tracker = IoUPersonTracker(require_motion_after_dropout=True)
    front = (0.4, 0.2, 0.56, 0.77)
    back = (0.355, 0.18, 0.465, 0.77)
    returned = (0.385, 0.18, 0.53, 0.77)
    if failure == "sliver":
        returned = (0.365, 0.18, 0.51, 0.77)
    if failure in ("dormant_rival", "hidden_rival"):
        returned = (225 / 640, 0.18, 325 / 640, 0.77)
    for k in range(4 + gap):
        boxes = [front, back] if k < 3 else [front]
        if failure == "rival" and k == 3:
            boxes.append((0.31, 0.22, 0.395, 0.73))
        if failure == "shift" and k == 3 + gap:
            front = (0.418, 0.2, 0.578, 0.77)
            returned = (0.403, 0.18, 0.548, 0.77)
        if k == 3 + gap:
            boxes = [returned, front]
            if failure == "shift":
                boxes.append((0.565, 0.21, 0.70, 0.73))
            if failure == "third":
                boxes.append((0.38, 0.21, 0.47, 0.73))
        b = batch(k, *(detection("person", box, 0.84 if box == front else 0.34) for box in boxes))
        b = b.model_copy(
            update={"captured_at": batch(0).captured_at + timedelta(milliseconds=k * 33)}
        )
        image = bytearray(640 * 480 * 3)
        a, c = RED, BLUE
        if failure == "same":
            a = c
        if failure == "swap" and k == 3 + gap:
            a, c = c, a
        if failure == "missing_edge" and k == 3:
            a = c
        for y in range(140, 265):
            i = (y * 640 + round(640 * front[0]) - 21) * 3
            image[i : i + 120 * 3] = (a if y < 200 else bytes(x // 2 for x in a)) * 44 + c * 76
            if failure == "sliver" and k == 3 + gap:
                image[i : i + 48] = b"\x03\xe0\xdf" * 16
            if failure == "flat_return" and k == 3 + gap:
                image[i : i + 63] = bytes(3 * x // 4 for x in a) * 21
            if failure == "stranger":
                exposed = b"\x10\xbb\x16" if k < 3 else b"\x03\xe0\xdf"
                image[i : i + 63] = exposed * 21
        env = FrameEnvelope(
            stream_id=b.stream_id,
            session_id=b.session_id,
            camera_external_id=b.camera_external_id,
            captured_at=b.captured_at,
            width=640,
            height=480,
            sequence_number=k,
            payload=bytes(image),
        )
        if k == 3 + gap and failure in ("dormant_rival", "hidden_rival"):
            from dataclasses import replace

            state = tracker.checkpoint_state()
            rival = replace(
                state.tracks[0],
                track_id=state.next_track_id,
                detection=detection("person", (134 / 640, 0.2, 226 / 640, 0.77), 0.8),
                missed_frames=1,
            )
            tracker.restore_state(
                replace(
                    state,
                    next_track_id=state.next_track_id + 1,
                    **{failure.split("_")[0]: (rival,)},
                )
            )
        result = tracker.update(
            b, source_frame=env, view_revision=2 if k >= 3 and failure == "cut" else 1
        )
        ids = {p.bounding_box.x1: p.track_id for p in result.persons}
        if failure == "missing_edge" and k == 3:
            composite_segments = {seg.segment_id for seg in result.subject_segments}
        if failure == "missing_edge" and k == 4:
            assert composite_segments.isdisjoint(seg.segment_id for seg in result.subject_segments)
        if k == 2:
            old = ids
            previous_segments = {seg.segment_id for seg in result.subject_segments}
        if k == 3 and failure == "none":
            assert previous_segments.isdisjoint(seg.segment_id for seg in result.subject_segments)
        if k == 2 + gap:
            merged_segments = {seg.segment_id for seg in result.subject_segments}
    if failure in ("swap", "third"):
        assert merged_segments.isdisjoint(seg.segment_id for seg in result.subject_segments)
    if failure == "none":
        assert merged_segments.isdisjoint(seg.segment_id for seg in result.subject_segments)
        assert previous_segments
        assert previous_segments.isdisjoint(seg.segment_id for seg in result.subject_segments)
        assert ids[returned[0]] == old[back[0]]
        assert ids[front[0]] == old[front[0]]
    else:
        assert old[back[0]] not in ids.values()


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("change", ["replacement", "lighting", "same", "interior", "steady"])
def test_clipped_exit_cannot_pass_its_number_to_new_arrival(right, change):
    tracker = IoUPersonTracker(require_motion_after_dropout=True)
    old = bytes((77, 93, 51))
    new = bytes((213, 213, 233))
    if change == "lighting":
        new = bytes(c + 110 for c in old)
    if change == "same":
        new = old
    for k, (width, top, base) in enumerate(
        [(42, 100, 398), (30, 144, 381), (19, 206, 362), (21, 188, 461)]
    ):
        if change == "steady" and k < 3:
            width, top, base = 19, 206, 362
        width *= 2
        x = 150 if change == "interior" else 0
        if right:
            x = 640 - x - width
        box = (x / 640, top / 480, (x + width) / 640, base / 480)
        result = observe(tracker, k, [(box, new if k == 3 else old)], period=33, confidence=0.55)
        if k == 2:
            prior = set(result)
    assert (prior != set(result)) == (change == "replacement")


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("case", ["collision", "alone", "separate", "steady", "distant_feet"])
@pytest.mark.parametrize("mode", ["normal", "held", "no_pixels", "confirmed"])
def test_sudden_extension_to_neighbour_feet_preserves_display_only(case, reverse, mode):
    tracker = IoUPersonTracker(
        require_motion_after_dropout=True,
        new_track_confirmation_frames=2 if mode == "confirmed" else 1,
    )
    for k in range(6):
        bottom = 0.69 if (k == 3 or (k > 3 and mode == "held")) and case != "steady" else 0.62
        boxes = [(0.51, 0.42, 0.55, bottom)]
        left = 0.39 if case == "separate" else 0.49
        if case != "alone":
            boxes.append((left, 0.35, left + 0.035, 0.84 if case == "distant_feet" else 0.71))
        if reverse:
            boxes.reverse()
        b = batch(k, *(detection("person", box, 0.65) for box in boxes))
        b = b.model_copy(
            update={"captured_at": batch(0).captured_at + timedelta(milliseconds=33 * k)}
        )
        env = FrameEnvelope(
            stream_id=b.stream_id,
            session_id=b.session_id,
            camera_external_id=b.camera_external_id,
            captured_at=b.captured_at,
            width=640,
            height=480,
            sequence_number=k,
            payload=bytes(640 * 480 * 3),
        )
        result = tracker.update(b, source_frame=None if mode == "no_pixels" else env)
        ids = {p.bounding_box.x1: p.track_id for p in result.persons}
        if k == 2:
            before = ids
        if k >= 3:
            assert ids == before
            for seg in result.subject_segments:
                split = k in (3, 4) and case == "collision" and seg.track_id == ids[0.51]
                assert (seg.previous_sequence_number is None) == split
