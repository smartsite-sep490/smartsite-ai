from test_tracking_close_pair import RED, observe

from smartsite_ai.tracking import IoUPersonTracker


def test_aligned_upper_fragment_does_not_split_one_person_into_multiple_tracks():
    body = (0.30, 0.30, 0.36, 0.50)
    fragment = (0.303, 0.30, 0.36, 0.42)
    t = IoUPersonTracker()
    assert observe(t, 0, [(body, RED)]) == {1: 0.30}
    assert observe(t, 1, [(fragment, RED), (body, RED)], confidence=0.28) == {1: 0.30}
    assert observe(t, 2, [(body, RED)]) == {1: 0.30}


def test_offset_or_well_supported_second_person_is_not_removed():
    body = (0.30, 0.30, 0.36, 0.50)
    for bounds, confidence in [((0.318, 0.30, 0.378, 0.42), 0.3), ((0.303, 0.30, 0.36, 0.42), 0.8)]:
        assert (
            len(observe(IoUPersonTracker(), 0, [(bounds, RED), (body, RED)], confidence=confidence))
            == 2
        )


def test_clipped_lower_body_returns_only_with_consistent_visual_support():
    for color, match in [(RED, True), (b"\xdf\x10\x10", False)]:
        t = IoUPersonTracker()
        for i in range(3):
            x = 0.30 + 0.006 * i
            assert observe(t, i, [((x, 0.40, x + 0.04, 0.50 - 0.005 * i), RED)]) == {1: x}
        for i in (3, 4):
            assert not observe(t, i, [])
        now = observe(t, 5, [((0.318, 0.24, 0.386, 0.472), color)], confidence=0.32)
        assert (1 in now) == match


def test_lower_anchor_refuses_reversal_or_two_possible_matches():
    for boxes in [
        [(0.28, 0.24, 0.348, 0.472)],
        [(0.318, 0.24, 0.386, 0.472), (0.32, 0.24, 0.388, 0.472)],
    ]:
        t = IoUPersonTracker()
        for i in range(3):
            x = 0.30 + 0.006 * i
            observe(t, i, [((x, 0.40, x + 0.04, 0.50 - 0.005 * i), RED)])
        for i in (3, 4):
            observe(t, i, [])
        assert 1 not in observe(t, 5, [(box, RED) for box in boxes], confidence=0.32)


def test_weak_edge_sliver_is_suppressed_only_at_frame_boundary():
    t = IoUPersonTracker()
    body = (0.973, 0.3, 1.0, 0.5)
    fragment = (0.983, 0.31, 1.0, 0.50)
    assert observe(t, 0, [(fragment, RED), (body, RED)], confidence=0.29) == {1: 0.973}
    assert (
        len(
            observe(
                IoUPersonTracker(),
                0,
                [((0.783, 0.31, 0.8, 0.5), RED), ((0.773, 0.30, 0.8, 0.5), RED)],
                confidence=0.29,
            )
        )
        == 2
    )


def test_upper_body_clipping_follows_motion_without_conflating_a_newcomer():
    for colour, same in [(RED, True), (b"\xf0\x10\x10", False)]:
        t = IoUPersonTracker()
        for i in range(3):
            x = 0.5 - 0.004 * i
            assert observe(t, i, [((x, 0.3, x + 0.036, 0.46), RED)]) == {1: x}
        clipped = (0.463, 0.298, 0.486, 0.365)
        assert (1 in observe(t, 3, [(clipped, colour)], confidence=0.39)) == same
        if same:
            assert observe(t, 4, [((0.453, 0.299, 0.487, 0.46), RED)], confidence=0.4) == {1: 0.453}


def test_upper_body_return_refuses_multiple_clipped_candidates():
    t = IoUPersonTracker()
    for i in range(3):
        x = 0.5 - 0.004 * i
        assert observe(t, i, [((x, 0.3, x + 0.036, 0.46), RED)]) == {1: x}
    candidates = [((0.463, 0.298, 0.486, 0.365), RED), ((0.471, 0.301, 0.490, 0.370), RED)]
    assert 1 not in observe(t, 3, candidates, confidence=0.39)


def test_moving_fragment_returns_after_crossing_a_continuously_visible_neighbour():
    for scenario in ("match", "colour", "cut", "ambiguous", "late"):
        t = IoUPersonTracker()
        neighbour = ((0.421, 0.31, 0.451, 0.47), RED)
        for i in range(3):
            x = 0.5 - 0.008 * i
            observe(t, i, [((x, 0.30, x + 0.04, 0.46), RED), neighbour])
        clipped = (0.476, 0.30, 0.500, 0.365)
        assert 1 in observe(t, 3, [(clipped, RED), neighbour])
        k = 8 if scenario != "late" else 12
        for i in range(4, k):
            assert observe(t, i, [neighbour]) == {2: 0.421}
        x = 0.488 - 0.016 * (k - 3)
        target = ((x - 0.015, 0.298, x + 0.015, 0.436), RED)
        if scenario == "colour":
            # Paint the returning fragment last.
            target = (target[0], b"\xdd\x22\x22")
        people = [neighbour, target]
        if scenario == "ambiguous":
            people.append(((x - 0.012, 0.298, x + 0.012, 0.436), RED))
        now = observe(t, k, people, revision=2 if scenario == "cut" else 1)
        assert (now.get(1) == target[0][0]) == (scenario == "match")
        if scenario == "match":
            neighbour = ((0.414, 0.31, 0.444, 0.47), RED)
            assert observe(t, k + 1, [neighbour]) == {2: 0.414}
            assert 1 in observe(t, k + 2, [neighbour, ((x - 0.047, 0.299, x - 0.017, 0.436), RED)])


def test_single_stable_silhouette_rejects_weak_aligned_duplicate_and_head():
    t = IoUPersonTracker()
    person = ((0.4, 0.3, 0.44, 0.46), RED)
    weak = ((0.384, 0.301, 0.436, 0.461), RED)
    head = ((0.411, 0.301, 0.434, 0.343), RED)
    for i in range(4):
        assert observe(t, i, [person]) == {1: 0.4}
    for i, extra in enumerate([weak, head, weak], 4):
        assert observe(t, i, [extra, person], confidence=0.28) == {1: 0.4}
    assert len(observe(IoUPersonTracker(), 0, [weak, person], confidence=0.34)) == 2
    assert len(observe(t, 7, [weak, person], confidence=0.87)) == 2


def test_edge_entry_keeps_one_track_when_the_detector_also_reports_an_upper_sliver():
    t = IoUPersonTracker()
    # A person enters from the right and expands from a clipped leg box.
    assert observe(t, 0, [((0.979, 0.642, 1.0, 0.716), RED)]) == {1: 0.979}
    body = ((0.973, 0.53, 1.0, 0.71), RED)
    for i, fragment in enumerate([(0.985, 0.53, 1.0, 0.64), (0.982, 0.53, 1.0, 0.71)], 1):
        assert observe(t, i, [(fragment, RED), body], confidence=0.39) == {1: 0.973}
