"""Two-scale recovery is positive-only, source-bound and never changes other classes."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from smartsite_ai.inference.goggles_scale_consensus import (
    GogglesScaleConsensusDetector,
    _project_positives,
)
from smartsite_ai.inference.models import DetectionBatch, NormalizedBoundingBox, NormalizedDetection
from smartsite_ai.ingestion.envelope import FrameEnvelope


@pytest.fixture(autouse=True)
def fake_image_resize(monkeypatch):
    """Keep default CI independent of optional native vision dependencies."""

    def pad(source, factor):
        scale = 640 / (max(source.width, source.height) * factor)
        width, height = max(1, round(source.width * scale)), max(1, round(source.height * scale))
        return FrameEnvelope(
            **{**source.model_dump(), "width": 640, "height": 640, "payload": bytes(640 * 640 * 3)}
        ), ((640 - width) // 2, (640 - height) // 2, width, height)

    monkeypatch.setattr("smartsite_ai.inference.goggles_scale_consensus._pad_frame", pad)


def frame():
    return FrameEnvelope(
        stream_id="test",
        session_id=uuid4(),
        camera_external_id="synthetic",
        captured_at=datetime(2026, 12, 12, tzinfo=UTC),
        sequence_number=3,
        width=160,
        height=120,
        payload=bytes(160 * 120 * 3),
    )


def det(cid=4, name="goggles", bounds=(0.2, 0.1, 0.5, 0.3), confidence=0.8):
    return NormalizedDetection(
        class_id=cid,
        class_name=name,
        confidence=confidence,
        bounding_box=NormalizedBoundingBox(x1=bounds[0], y1=bounds[1], x2=bounds[2], y2=bounds[3]),
    )


def padded(obj, factor):
    rw, rh = round(640 / factor), round(480 / factor)
    left, top = (640 - rw) // 2, (640 - rh) // 2
    b = obj.bounding_box
    return obj.model_copy(
        update={
            "bounding_box": NormalizedBoundingBox(
                x1=(left + b.x1 * rw) / 640,
                y1=(top + b.y1 * rh) / 640,
                x2=(left + b.x2 * rw) / 640,
                y2=(top + b.y2 * rh) / 640,
            )
        }
    )


class ScriptedDetector:
    def __init__(self, outputs, mismatch=None):
        self.outputs = list(outputs)
        self.seen = []
        self.mismatch = mismatch

    async def detect(self, source):
        self.seen.append(source)
        result = DetectionBatch.from_frame(
            source,
            model_artifact_id="fake",
            model_version="v1",
            model_sha256="a" * 64,
            detections=tuple(self.outputs.pop(0)),
        )
        return (
            result.model_copy(update=self.mismatch)
            if self.mismatch and len(self.seen) > 1
            else result
        )


@pytest.mark.parametrize(
    "cid,name,opposite,label", [(1, "gloves", 8, "no_gloves"), (4, "goggles", 7, "no_goggle")]
)
def test_distance_consensus_requires_same_frame_agreement_and_respects_negatives(
    cid, name, opposite, label
):
    from smartsite_ai.inference.goggles_scale_consensus import DistanceDetailDetector

    source = frame()
    source = source.model_copy(update={"height": 160, "payload": bytes(160 * 160 * 3)})
    small = det(cid, name, (0.4, 0.4, 0.6, 0.6))
    large = det(cid, name, (0.42, 0.42, 0.58, 0.58))
    negative = det(opposite, label, (0.45, 0.45, 0.55, 0.55))
    for direct, second, expected in [
        ((), (large,), 1),
        ((), (), 0),
        ((), (large, large), 0),
        ((), (large.model_copy(update={"confidence": 0.29}),), 0),
        ((negative,), (large,), 0),
        ((), (large, negative), 0),
    ]:
        raw = ScriptedDetector([direct, (small,), second])
        batch = asyncio.run(DistanceDetailDetector(raw).detect(source))
        assert [f.width for f in raw.seen] == ([160, 80] if direct else [160, 80, 100])
        assert len(batch.detections) == len(direct) + expected
        if expected:
            assert batch.detections[0].bounding_box.x1 == pytest.approx(0.45)
        else:
            assert batch.detections == direct


@pytest.mark.parametrize("cid,name", [(1, "gloves"), (4, "goggles")])
def test_distance_detail_avoids_duplicate_zoom_and_preserves_source_boxes(cid, name):
    from smartsite_ai.inference.goggles_scale_consensus import DistanceDetailDetector

    src = frame().model_copy(update={"height": 160, "payload": bytes(160 * 160 * 3)})
    observed = det(cid, name, (0.45, 0.45, 0.55, 0.55))
    small = det(cid, name, (0.4, 0.4, 0.6, 0.6))
    large = det(cid, name, (0.44, 0.42, 0.60, 0.58))
    direct = ScriptedDetector([(observed,), (small,)])
    assert asyncio.run(DistanceDetailDetector(direct).detect(src)).detections == (observed,)
    assert len(direct.seen) == 2
    zoom = ScriptedDetector([(), (small,), (large,)])
    recovered = asyncio.run(DistanceDetailDetector(zoom).detect(src)).detections
    assert recovered[0].bounding_box.x1 == pytest.approx(0.45625 if cid == 1 else 0.45)


@pytest.mark.parametrize(
    "cid,name,opposite,label", [(1, "gloves", 8, "no_gloves"), (4, "goggles", 7, "no_goggle")]
)
def test_distance_skips_recheck_for_contradicted_first_tile(cid, name, opposite, label):
    from smartsite_ai.inference.goggles_scale_consensus import DistanceDetailDetector

    src = frame()
    candidate = det(cid, name, (0.4, 0.4, 0.6, 0.6))
    contrary = det(opposite, label, (0.41, 0.41, 0.59, 0.59))
    raw = ScriptedDetector([(), (candidate, contrary), ()])
    result = asyncio.run(DistanceDetailDetector(raw).detect(src))
    assert not result.detections
    assert len(raw.seen) == 2


@pytest.mark.parametrize("cid,name", [(1, "gloves"), (4, "goggles")])
@pytest.mark.parametrize("stronger", [0, 1])
def test_two_distinct_pairs_can_touch_without_suppressing_each_other(cid, name, stronger):
    from smartsite_ai.inference.goggles_scale_consensus import DistanceDetailDetector

    source = frame().model_copy(update={"height": 160, "payload": bytes(160 * 160 * 3)})

    def scale(lefts, width, top, bottom):
        return tuple(
            det(cid, name, (x, top, x + width, bottom), 0.9 if i == stronger else 0.8)
            for i, x in enumerate(lefts)
        )

    first = scale([0.2, 0.4], 0.3, 0.4, 0.6)
    second = scale([0.26, 0.42], 0.24, 0.42, 0.58)
    result = asyncio.run(
        DistanceDetailDetector(ScriptedDetector([(), first, second])).detect(source)
    )
    assert sorted(d.bounding_box.x1 for d in result.detections) == pytest.approx([0.35, 0.45])


def test_distinct_goggles_runner_cannot_spend_glove_budget_or_suppress_glove_recovery():
    from smartsite_ai.inference.goggles_scale_consensus import DistanceDetailDetector

    src = frame()
    eye = det(4, "goggles", (0.1, 0.1, 0.3, 0.3))
    hand = det(1, "gloves", (0.4, 0.4, 0.6, 0.6))
    match = det(1, "gloves", (0.42, 0.42, 0.58, 0.58))
    raw = ScriptedDetector([(), (eye,), ()])
    result = asyncio.run(DistanceDetailDetector(raw, include_goggles=False).detect(src))
    assert not result.detections
    assert len(raw.seen) == 2
    mixed = ScriptedDetector([(), (eye, hand), (match,)])
    result = asyncio.run(DistanceDetailDetector(mixed, include_goggles=False).detect(src))
    assert [d.class_id for d in result.detections] == [1]
    assert len(mixed.seen) == 3


@pytest.mark.anyio
async def test_distance_durable_sweep_is_independent_of_preview_frames():
    from smartsite_ai.inference.goggles_scale_consensus import DistanceDetailDetector
    from smartsite_ai.runtime.inference_lane import PriorityDetectorLane

    source = frame().model_copy(update={"payload": bytes(range(256)) * 225})
    detector = ScriptedDetector([()] * 54)
    lane = PriorityDetectorLane(DistanceDetailDetector(detector))
    for seq in range(27):
        run = lane.detect_durable if seq % 3 == 0 else lane.try_detect_preliminary
        await run(source.model_copy(update={"sequence_number": seq}))
    crops = detector.seen[1::2]
    assert len({item.payload for item in crops[::3]}) == 9
    assert crops[1].payload == crops[0].payload


@pytest.mark.parametrize("cid,name", [(1, "gloves"), (4, "goggles")])
def test_distance_refines_unique_direct_box_without_changing_score_or_conflicts(cid, name):
    from smartsite_ai.inference.goggles_scale_consensus import DistanceDetailDetector

    src = frame().model_copy(update={"height": 160, "payload": bytes(160 * 160 * 3)})
    observed = det(cid, name, (0.45, 0.45, 0.55, 0.55), 0.6)
    detail = det(cid, name, (0.44, 0.4, 0.64, 0.6), 0.9)
    negative = det(
        8 if cid == 1 else 7, "no_gloves" if cid == 1 else "no_goggle", (0.46, 0.45, 0.51, 0.55)
    )
    for direct, zoom in [
        ((observed,), (detail,)),
        ((observed, negative), (detail,)),
        ((observed,), (detail, negative)),
        ((observed,), (detail, detail)),
        ((observed, observed), (detail,)),
    ]:
        scripted = ScriptedDetector([direct, zoom])
        out = asyncio.run(DistanceDetailDetector(scripted).detect(src)).detections
        assert len(scripted.seen) == 2
        if len(direct) == len(zoom) == 1:
            # Higher-confidence crop has four times the area at detector input.
            assert out[0].bounding_box.x1 == pytest.approx(0.45 + 0.02 * 6 / 7)
            assert out[0].bounding_box.x2 == pytest.approx(0.55 + 0.02 * 6 / 7)
            assert out[0].confidence == observed.confidence
        else:
            assert out == tuple(sorted(direct, key=lambda row: -row.confidence))

    weak = detail.model_copy(update={"confidence": 0.3})
    scripted = ScriptedDetector([(observed,), (weak,)])
    result = asyncio.run(DistanceDetailDetector(scripted).detect(src))
    assert result.detections[0].bounding_box.x1 == pytest.approx(0.46)
    assert result.detections[0].confidence == observed.confidence


def test_distance_rotates_only_on_new_frames_and_keeps_original_core():
    from smartsite_ai.inference.goggles_scale_consensus import DistanceDetailDetector

    src = frame()
    src = src.model_copy(update={"payload": bytes(range(160)) * 360})
    helmet = det(0, "helmet")
    vest = det(2, "vest")
    raw = ScriptedDetector([(helmet, vest), (helmet, vest)] * 4)
    detector = DistanceDetailDetector(raw)
    for f in (
        src,
        src,
        src.model_copy(update={"sequence_number": 12}),
        frame().model_copy(update={"payload": src.payload}),
    ):
        assert asyncio.run(detector.detect(f)).detections == (helmet, vest)
    assert [f.payload[0] for f in raw.seen[1::2]] == [120, 120, 0, 120]


def test_two_scales_recover_same_positive_on_original_frame_without_other_classes():
    source = frame()
    # Factor is relative to the 640-pixel canvas, not the original frame size.
    expected = det()
    other = det(1, "gloves")
    raw = ScriptedDetector([(other,), (padded(expected, 4),), (padded(expected, 6),)])
    result = asyncio.run(GogglesScaleConsensusDetector(raw).detect(source))
    assert len(raw.seen) == 3
    assert [(f.width, f.height) for f in raw.seen] == [(160, 120), (640, 640), (640, 640)]
    assert (
        result.sequence_number == source.sequence_number and result.session_id == source.session_id
    )
    assert result.frame_width == 160 and result.frame_height == 120
    assert other in result.detections
    recovered = [d for d in result.detections if d.class_id == 4]
    assert len(recovered) == 1
    assert recovered[0].bounding_box.x1 == pytest.approx(0.2)
    assert recovered[0].bounding_box.y2 == pytest.approx(0.3)


@pytest.mark.parametrize("existing", [det(), det(7, "no_goggle")])
def test_existing_eyewear_evidence_is_preserved_without_extra_inference(existing):
    raw = ScriptedDetector([(existing,)])
    result = asyncio.run(GogglesScaleConsensusDetector(raw).detect(frame()))
    assert len(raw.seen) == 1
    assert result.detections == (existing,)


@pytest.mark.parametrize(
    "second", [(), (det(7, "no_goggle"),), (det(bounds=(0.6, 0.6, 0.9, 0.9)),)]
)
def test_absence_negative_or_disagreement_never_invents_missing_or_present(second):
    first = det()
    raw = ScriptedDetector([(), (padded(first, 4),), tuple(padded(d, 6) for d in second)])
    assert asyncio.run(GogglesScaleConsensusDetector(raw).detect(frame())).detections == ()


@pytest.mark.parametrize("evidence", [det(7, "no_goggle"), det()])
def test_recover_missing_head_without_overriding_neighbor(evidence):
    left = det(5, "Person", (0.05, 0.05, 0.55, 0.95))
    right = det(5, "Person", (0.65, 0.1, 0.95, 0.9))
    target = det(bounds=(0.71, 0.15, 0.88, 0.22))
    background = det(bounds=(0.67, 0.72, 0.90, 0.90))
    rows = (left, right, evidence)
    raw = ScriptedDetector(
        [rows, *(tuple(padded(d, f) for d in (det(), target, background)) for f in (4, 6))]
    )
    result = asyncio.run(GogglesScaleConsensusDetector(raw).detect(frame()))
    assert len(raw.seen) == 3
    assert len(result.detections) == 4
    assert all(row in result.detections for row in rows)
    assert any(
        d.class_id == 4 and d.bounding_box.x1 == pytest.approx(0.71) for d in result.detections
    )


def test_ambiguous_head_cannot_override_direct_negative():
    left = det(5, "Person", (0.05, 0.05, 0.55, 0.95))
    right = det(5, "Person", (0.41, 0.10, 0.90, 0.90))
    target = det(bounds=(0.43, 0.15, 0.53, 0.23))
    rows = (left, right, det(7, "no_goggle"))
    raw = ScriptedDetector([rows, (padded(target, 4),), (padded(target, 6),)])
    result = asyncio.run(GogglesScaleConsensusDetector(raw).detect(frame()))
    assert len(result.detections) == 3


def test_background_padding_and_ambiguous_agreement_are_rejected():
    background = det(bounds=(0.01, 0.01, 0.1, 0.1))
    a = det()
    raw = ScriptedDetector([(), (background, padded(a, 4)), (padded(a, 6), padded(a, 6))])
    assert asyncio.run(GogglesScaleConsensusDetector(raw).detect(frame())).detections == ()


@pytest.mark.parametrize("mismatch", [{"sequence_number": 99}, {"model_sha256": "b" * 64}])
def test_scaled_batches_must_match_the_source_frame_and_artifact(mismatch):
    raw = ScriptedDetector([(), (padded(det(), 4),)], mismatch=mismatch)
    with pytest.raises(ValueError):
        asyncio.run(GogglesScaleConsensusDetector(raw).detect(frame()))


def test_invalid_raw_taxonomy_is_not_silently_ignored():
    raw = ScriptedDetector([(det(4, "gloves"),)])
    with pytest.raises(ValueError, match="nov26"):
        asyncio.run(GogglesScaleConsensusDetector(raw).detect(frame()))


@pytest.mark.parametrize("error", [RuntimeError("failed scale"), asyncio.CancelledError()])
def test_recovery_errors_and_cancellation_propagate_without_emitting_evidence(error):
    class FailingDetector(ScriptedDetector):
        async def detect(self, source):
            if self.seen:
                raise error
            return await super().detect(source)

    with pytest.raises(type(error)):
        asyncio.run(GogglesScaleConsensusDetector(FailingDetector([()])).detect(frame()))


def test_recovered_confidence_uses_lower_score():
    raw = ScriptedDetector(
        [(), (padded(det(confidence=0.9), 4),), (padded(det(confidence=0.4), 6),)]
    )
    result = asyncio.run(GogglesScaleConsensusDetector(raw).detect(frame()))
    assert result.detections[0].confidence == 0.4


@pytest.mark.parametrize("left,kept", [(0.35, True), (0.349, False)])
def test_projection_requires_ninety_percent_source_coverage(left, kept):
    source = frame()
    batch = DetectionBatch.from_frame(
        source,
        model_artifact_id="fake",
        model_version="v1",
        model_sha256="a" * 64,
        detections=(det(bounds=(left, 0.4, 0.6, 0.45)),),
    )
    result = _project_positives(batch, (240, 240, 160, 160))
    assert bool(result) is kept
    if kept:
        assert result[0].bounding_box.x1 == 0.0


@pytest.mark.parametrize(
    "cid,name,negative,label", [(1, "gloves", 8, "no_gloves"), (4, "goggles", 7, "no_goggle")]
)
@pytest.mark.parametrize("score,edge,expected", [(0.05, 0.41, 1), (0.8, 0.41, 0), (0.05, 0.59, 0)])
def test_far_detail_rejects_only_weak_clipped_sliver_veto(
    cid, name, negative, label, score, edge, expected
):
    from smartsite_ai.inference.goggles_scale_consensus import DistanceDetailDetector

    src = frame()
    first = det(cid, name, (0.4, 0.4, 0.6, 0.6))
    second = det(cid, name, (0.42, 0.42, 0.58, 0.58))
    fragment = det(negative, label, (0, 0.4, edge, 0.6), score)
    raw = ScriptedDetector([(), (first, fragment), (second,)])
    output = asyncio.run(DistanceDetailDetector(raw).detect(src))
    assert len(output.detections) == expected


@pytest.mark.parametrize("score,expected", [(0.08, 0), (0.3, 1)])
def test_low_confidence_eyewear_cannot_be_promoted_by_padding(score, expected):
    raw = ScriptedDetector([(), (padded(det(), 4),), (padded(det(confidence=score), 6),)])
    output = asyncio.run(GogglesScaleConsensusDetector(raw).detect(frame()))
    assert len(output.detections) == expected


def test_one_pixel_negative_overlap_still_blocks_a_subpixel_glove():
    from smartsite_ai.inference.goggles_scale_consensus import DistanceDetailDetector

    small = det(1, "gloves", (0.4, 0.4, 0.41, 0.6))
    second = det(1, "gloves", (0.42, 0.42, 0.428, 0.58))
    fragment = det(8, "no_gloves", (0, 0.4, 0.41, 0.6), 0.27)
    raw = ScriptedDetector([(), (small, fragment), (second,)])
    assert not asyncio.run(DistanceDetailDetector(raw).detect(frame())).detections


@pytest.mark.parametrize("cid,name", [(1, "gloves"), (4, "goggles")])
@pytest.mark.parametrize("case", ["agree", "ambiguous", "shift", "negative", "diverge"])
def test_distant_tight_localization_is_only_a_refinement(cid, name, case):
    from smartsite_ai.inference.goggles_scale_consensus import DistanceDetailDetector

    src = frame().model_copy(update={"width": 640, "height": 640, "payload": bytes(640 * 640 * 3)})
    observed = det(cid, name, (0.45, 0.45, 0.55, 0.55), 0.6)
    first = det(cid, name, (0.42, 0.40, 0.62, 0.60), 0.9)
    tight = det(cid, name, (0.36, 0.36, 0.64, 0.64), 0.9)
    rows = {
        "agree": (tight,),
        "diverge": (det(cid, name, (0.29, 0.367, 0.557, 0.633), 0.9),),
        "ambiguous": (tight, tight),
        "shift": (det(cid, name, (0.1, 0.1, 0.3, 0.3)),),
        "negative": (
            tight,
            det(
                8 if cid == 1 else 7, "no_gloves" if cid == 1 else "no_goggle", (0.4, 0.4, 0.6, 0.6)
            ),
        ),
    }
    raw = ScriptedDetector([(observed,), (first,), rows[case]])
    result = asyncio.run(DistanceDetailDetector(raw).detect(src))
    assert [f.width for f in raw.seen] == [640, 320, 240]
    assert len(result.detections) == 1
    found = result.detections[0]
    assert found.confidence == observed.confidence
    if case == "agree" and cid == 4:
        # Only a corroborated tight eyewear view gets the 3/8 crop weight.
        assert found.bounding_box.x1 == pytest.approx(0.45 - 0.0025 * 21 / 23)
    else:
        assert found.bounding_box.x1 == pytest.approx(
            0.45 + {"agree": -0.0025, "negative": 0}.get(case, 0.01) * 6 / 7
        )


def test_tight_crop_cannot_expand_into_an_adjacent_vetoed_glove():
    from smartsite_ai.inference.goggles_scale_consensus import DistanceDetailDetector

    src = frame().model_copy(update={"width": 640, "height": 640, "payload": bytes(640 * 640 * 3)})
    raw = ScriptedDetector(
        [
            (det(1, "gloves", (0.45, 0.45, 0.55, 0.55), 0.6),),
            (
                det(1, "gloves", (0.41, 0.4, 0.61, 0.6), 0.9),
                det(1, "gloves", (0.62, 0.4, 0.74, 0.6)),
                det(8, "no_gloves", (0.7, 0.4, 0.9, 0.6)),
            ),
            (det(1, "gloves", (0.394, 0.367, 0.687, 0.633), 0.9),),
        ]
    )
    out = asyncio.run(DistanceDetailDetector(raw).detect(src))
    assert len(out.detections) == 1
    assert out.detections[0].bounding_box.x2 == pytest.approx(0.55 + 0.005 * 6 / 7)


@pytest.mark.parametrize("width,expected", [(319, [319, 160]), (320, [320, 160, 120])])
def test_tight_crop_size_floor(width, expected):
    from smartsite_ai.inference.goggles_scale_consensus import DistanceDetailDetector

    src = frame().model_copy(
        update={"width": width, "height": width, "payload": bytes(width * width * 3)}
    )
    raw = ScriptedDetector(
        [(det(bounds=(0.45, 0.45, 0.55, 0.55)),), (det(bounds=(0.42, 0.4, 0.62, 0.6)),), ()]
    )
    asyncio.run(DistanceDetailDetector(raw).detect(src))
    assert [f.width for f in raw.seen] == expected


@pytest.mark.parametrize("cid,name", [(1, "gloves"), (4, "goggles")])
def test_weak_zoom_can_localize_strong_direct_but_never_create_gear(cid, name):
    from smartsite_ai.inference.goggles_scale_consensus import DistanceDetailDetector

    src = frame().model_copy(update={"width": 640, "height": 640, "payload": bytes(640 * 640 * 3)})
    observed = det(cid, name, (0.45, 0.45, 0.55, 0.55), 0.8)
    weak = det(cid, name, (0.42, 0.4, 0.62, 0.6), 0.27)
    raw = ScriptedDetector([(observed,), (weak,), ()])
    out = asyncio.run(DistanceDetailDetector(raw).detect(src))
    assert len(out.detections) == 1
    assert 0.45 < out.detections[0].bounding_box.x1 < 0.46
    assert out.detections[0].confidence == observed.confidence
    unsupported = ScriptedDetector([(), (weak,)])
    assert not asyncio.run(DistanceDetailDetector(unsupported).detect(src)).detections


@pytest.mark.parametrize("cid,name", [(1, "gloves"), (4, "goggles")])
def test_less_confident_tight_match_preserves_first_crop_localization(cid, name):
    from smartsite_ai.inference.goggles_scale_consensus import DistanceDetailDetector

    src = frame().model_copy(update={"width": 640, "height": 640, "payload": bytes(640 * 640 * 3)})
    observed = det(cid, name, (0.45, 0.45, 0.55, 0.55), 0.6)
    first = det(cid, name, (0.42, 0.40, 0.62, 0.60), 0.9)
    tight = det(cid, name, (0.36, 0.36, 0.64, 0.64), 0.5)
    raw = ScriptedDetector([(observed,), (first,), (tight,)])
    result = asyncio.run(DistanceDetailDetector(raw).detect(src))
    (localized,) = result.detections
    assert localized.confidence == observed.confidence
    assert localized.class_id == cid
    assert 0.45 < localized.bounding_box.x1 < 0.4586
    assert len(raw.seen) == 3


@pytest.mark.parametrize("blocked", [False, True])
def test_distinct_glove_pair_beside_direct_hand_requires_clear_negative_evidence(blocked):
    from smartsite_ai.inference.goggles_scale_consensus import DistanceDetailDetector

    source = frame().model_copy(
        update={"width": 640, "height": 640, "payload": bytes(640 * 640 * 3)}
    )
    direct = det(1, "gloves", (0.35, 0.45, 0.46, 0.55), 0.9)
    other = det(1, "gloves", (0.4, 0.4, 0.6, 0.6), 0.8)
    second = det(1, "gloves", (0.42, 0.42, 0.58, 0.58), 0.9)
    negative = det(8, "no_gloves", (0.57, 0.45, 0.61, 0.55))
    raw = ScriptedDetector([(direct,), (other,), (second, negative) if blocked else (second,)])
    rows = asyncio.run(DistanceDetailDetector(raw).detect(source)).detections
    assert rows[0] == direct
    assert len(rows) == (1 if blocked else 2)


def test_nested_glove_cannot_be_recovered_as_a_second_hand():
    from smartsite_ai.inference.goggles_scale_consensus import DistanceDetailDetector

    source = frame().model_copy(
        update={"width": 640, "height": 640, "payload": bytes(640 * 640 * 3)}
    )
    direct = det(1, "gloves", (0.3, 0.3, 0.7, 0.7), 0.9)
    nested = det(1, "gloves", (0.4, 0.4, 0.6, 0.6), 0.8)
    raw = ScriptedDetector([(direct,), (nested,)])
    assert asyncio.run(DistanceDetailDetector(raw).detect(source)).detections == (direct,)
    assert len(raw.seen) == 2


def test_center_zoom_includes_glove_crossing_crop_border():
    from smartsite_ai.inference.goggles_scale_consensus import DistanceDetailDetector

    src = frame().model_copy(
        update={
            "width": 640,
            "height": 640,
            "payload": b"".join(x.to_bytes(3, "little") for x in range(640)) * 640,
        }
    )
    glove = det(1, "gloves", (0.24, 0.4, 0.29, 0.5), 0.8)
    raw = ScriptedDetector([(glove,), ()])
    assert asyncio.run(DistanceDetailDetector(raw).detect(src)).detections == (glove,)
    assert int.from_bytes(raw.seen[1].payload[:3], "little") < 0.24 * 640


def test_partial_eye_crop_cannot_shrink_a_full_frame_observation():
    from smartsite_ai.inference.goggles_scale_consensus import DistanceDetailDetector

    src = frame().model_copy(update={"width": 640, "height": 640, "payload": bytes(640 * 640 * 3)})
    eyes = det(4, "goggles", (0.4, 0.24, 0.5, 0.32), 0.8)
    partial = det(4, "goggles", (0.30, 0.01, 0.50, 0.14), 0.9)
    raw = ScriptedDetector([(eyes,), (partial,), ()])
    assert asyncio.run(DistanceDetailDetector(raw).detect(src)).detections == (eyes,)


def test_two_scale_agreement_does_not_assign_eyewear_between_overlapping_heads():
    people = (det(5, "Person", (0.1, 0.1, 0.65, 0.9)), det(5, "Person", (0.4, 0.1, 0.9, 0.9)))
    target = det(bounds=(0.42, 0.15, 0.55, 0.22))
    raw = ScriptedDetector([people, (padded(target, 4),), (padded(target, 6),)])
    result = asyncio.run(GogglesScaleConsensusDetector(raw).detect(frame()))
    assert not any(d.class_id == 4 for d in result.detections)
    assert all(person in result.detections for person in people)


@pytest.mark.parametrize("overlap", [True, False])
def test_distant_glove_must_have_one_consistent_owner_in_crowd(overlap):
    from smartsite_ai.inference.goggles_scale_consensus import DistanceDetailDetector

    source = frame().model_copy(
        update={"width": 640, "height": 640, "payload": bytes(640 * 640 * 3)}
    )
    people = (
        det(5, "Person", (0.1, 0.1, 0.65, 0.9)),
        det(5, "Person", (0.4 if overlap else 0.7, 0.1, 0.9, 0.9)),
    )
    first = det(1, "gloves", (0.4, 0.4, 0.6, 0.6), 0.8)
    second = det(1, "gloves", (0.42, 0.42, 0.58, 0.58), 0.9)
    raw = ScriptedDetector([people, (first,), (second,)])
    rows = asyncio.run(DistanceDetailDetector(raw).detect(source)).detections
    assert all(person in rows for person in people)
    assert len(rows) == (2 if overlap else 3)
