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


@pytest.mark.parametrize("existing", [det(), det(7, "no_goggle")])
def test_other_person_can_recover_eyewear_without_contradicting_direct_evidence(existing):
    a = det(5, "Person", (0.1, 0.05, 0.51, 0.98))
    b = det(5, "Person", (0.55, 0.05, 0.95, 0.99))
    right = det(bounds=(0.62, 0.10, 0.84, 0.22))
    guesses = [det(), right, det(bounds=(0.65, 0.64, 0.8, 0.74))]
    raw = ScriptedDetector(
        [(a, b, existing), *(tuple(padded(g, factor) for g in guesses) for factor in (4, 6))]
    )
    result = asyncio.run(GogglesScaleConsensusDetector(raw).detect(frame()))
    assert all(d in result.detections for d in (a, b, existing))
    assert len(result.detections) == 4
    extra = [d for d in result.detections if d not in (a, b, existing)]
    assert extra[0].class_id == 4 and extra[0].bounding_box.x1 == pytest.approx(0.62)


def test_ambiguous_eye_region_never_overrides_direct_evidence():
    a = det(5, "Person", (0.1, 0.05, 0.65, 0.98))
    b = det(5, "Person", (0.44, 0.05, 0.95, 0.99))
    ambiguous = det(bounds=(0.5, 0.1, 0.62, 0.22))
    direct = det(7, "no_goggle")
    raw = ScriptedDetector([(a, b, direct), (padded(ambiguous, 4),), (padded(ambiguous, 6),)])
    assert asyncio.run(GogglesScaleConsensusDetector(raw).detect(frame())).detections == (
        a,
        b,
        direct,
    )
