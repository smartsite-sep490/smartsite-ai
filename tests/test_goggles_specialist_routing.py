"""Focused TDD suite for optional Goggles-only specialist routing (Issue #176)."""

from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from test_nov26_supplement_runtime import _legacy5_core_detections, _nov26_all_detections
from test_person_anchored_detector import FakeDetector, frame

from smartsite_ai.inference.models import NormalizedDetection
from smartsite_ai.inference.person_anchored import (
    CompositeSupplementalDetector,
    Nov26GogglesOnlySupplementDetector,
    Nov26SupplementDetector,
    PersonAnchoredPpeDetector,
    SupplementalPpeDetector,
)
from smartsite_ai.inference.ppe_profiles import (
    GOGGLES_SUPPLEMENT_PROFILES,
    NOV26_12_CLASS_MAP,
)
from smartsite_ai.inference.protocol import DetectorProtocol


def _expected_legacy_nov26_sha(
    *, emit_negatives: bool, artifact_id: str = "fake", version: str = "test", sha: str = "d" * 64
) -> str:
    provenance = {
        "adapter": "nov26-supplement-gbg-v1",
        "emitNegatives": emit_negatives,
        "source": [artifact_id, version, sha],
    }
    return hashlib.sha256(
        json.dumps(provenance, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def test_goggles_supplement_profile_constant_is_pinned() -> None:
    assert GOGGLES_SUPPLEMENT_PROFILES == ("nov26-goggles-only",)


@pytest.mark.parametrize("emit_negatives", [False, True])
def test_nov26_default_include_goggles_preserves_exact_legacy_provenance_and_outputs(
    emit_negatives: bool,
) -> None:
    source = frame()
    raw = FakeDetector(_nov26_all_detections(), sha="d" * 64)
    default_adapter = Nov26SupplementDetector(raw, emit_negatives=emit_negatives)
    explicit_true = Nov26SupplementDetector(
        raw, emit_negatives=emit_negatives, include_goggles=True
    )

    assert default_adapter.includes_goggles is True
    assert explicit_true.includes_goggles is True

    default_batch = asyncio.run(default_adapter.detect(source))
    explicit_batch = asyncio.run(explicit_true.detect(source))

    assert default_batch.detections == explicit_batch.detections
    assert default_batch.model_artifact_id == "nov26-supplement"
    expected_sha = _expected_legacy_nov26_sha(emit_negatives=emit_negatives)
    assert default_batch.model_sha256 == expected_sha
    assert explicit_batch.model_sha256 == expected_sha


@pytest.mark.parametrize("emit_negatives", [False, True])
def test_nov26_include_goggles_false_drops_only_goggles_and_preserves_gloves_boots_verbatim(
    emit_negatives: bool,
) -> None:
    source = frame()
    raw = FakeDetector(_nov26_all_detections(), sha="d" * 64)
    full_batch = asyncio.run(
        Nov26SupplementDetector(raw, emit_negatives=emit_negatives).detect(source)
    )
    no_goggles = Nov26SupplementDetector(raw, emit_negatives=emit_negatives, include_goggles=False)
    assert no_goggles.includes_goggles is False
    reduced_batch = asyncio.run(no_goggles.detect(source))

    expected_kept = tuple(d for d in full_batch.detections if d.class_id not in (9, 10))
    assert reduced_batch.detections == expected_kept
    if emit_negatives:
        assert [(d.class_id, d.class_name) for d in reduced_batch.detections] == [
            (5, "Gloves"),
            (6, "NO-Gloves"),
            (7, "Boots"),
            (8, "NO-Boots"),
        ]
    else:
        assert [(d.class_id, d.class_name) for d in reduced_batch.detections] == [
            (5, "Gloves"),
            (7, "Boots"),
        ]
    assert reduced_batch.model_sha256 != full_batch.model_sha256


@pytest.mark.parametrize("bad_bool", [1, 0, "true", "false", None])
def test_adapters_enforce_strict_boolean_flags(bad_bool: object) -> None:
    raw = FakeDetector(())
    with pytest.raises(ValueError, match="boolean"):
        Nov26SupplementDetector(raw, include_goggles=bad_bool)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="boolean"):
        Nov26GogglesOnlySupplementDetector(raw, emit_negatives=bad_bool)  # type: ignore[arg-type]


def test_goggles_only_adapter_maps_strictly_goggles_classes_and_drops_other_ten_labels() -> None:
    source = frame()
    raw = FakeDetector(_nov26_all_detections(), sha="c" * 64)
    present_adapter = Nov26GogglesOnlySupplementDetector(raw)
    assert isinstance(present_adapter, DetectorProtocol)
    assert present_adapter.emits_negatives is False

    present_batch = asyncio.run(present_adapter.detect(source))
    assert present_batch.model_artifact_id == "nov26-goggles-only-supplement"
    assert [(d.class_id, d.class_name) for d in present_batch.detections] == [(9, "Goggles")]

    neg_adapter = Nov26GogglesOnlySupplementDetector(raw, emit_negatives=True)
    assert neg_adapter.emits_negatives is True
    neg_batch = asyncio.run(neg_adapter.detect(source))
    assert [(d.class_id, d.class_name) for d in neg_batch.detections] == [
        (9, "Goggles"),
        (10, "NO-Goggles"),
    ]
    assert neg_batch.model_sha256 != present_batch.model_sha256

    other_sha_batch = asyncio.run(
        Nov26GogglesOnlySupplementDetector(
            FakeDetector(_nov26_all_detections(), sha="e" * 64), emit_negatives=True
        ).detect(source)
    )
    assert other_sha_batch.model_sha256 != neg_batch.model_sha256


@pytest.mark.parametrize(
    ("class_id", "class_name"),
    [
        (4, "Goggles"),
        (7, "NO-Goggles"),
        (1, "Gloves"),
        (99, "goggles"),
    ],
)
def test_goggles_only_adapter_rejects_malformed_nov26_labels(
    class_id: int, class_name: str
) -> None:
    bad = NormalizedDetection(
        class_id=class_id,
        class_name=class_name,
        confidence=0.8,
        bounding_box={"x1": 0.2, "y1": 0.2, "x2": 0.4, "y2": 0.4},
    )
    with pytest.raises(ValueError, match="nov26-12"):
        asyncio.run(Nov26GogglesOnlySupplementDetector(FakeDetector((bad,))).detect(frame()))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("camera_external_id", "other-cam"),
        ("stream_id", "other-stream"),
        ("session_id", uuid4()),
        ("sequence_number", 99),
        ("frame_width", 8),
        ("frame_height", 8),
        ("captured_at", datetime(2026, 1, 1, tzinfo=UTC)),
    ],
)
def test_goggles_only_adapter_rejects_unbound_frame_metadata(field: str, value: object) -> None:
    raw = FakeDetector((), mismatch={field: value})
    with pytest.raises(ValueError, match="frame"):
        asyncio.run(Nov26GogglesOnlySupplementDetector(raw).detect(frame()))


@pytest.mark.parametrize(
    "error", [RuntimeError("goggles provider unavailable"), asyncio.CancelledError()]
)
def test_goggles_only_adapter_propagates_provider_failure_without_fallback(
    error: BaseException,
) -> None:
    class _FailingDetector:
        async def detect(self, _source: object) -> object:
            raise error

    with pytest.raises(type(error)):
        asyncio.run(Nov26GogglesOnlySupplementDetector(_FailingDetector()).detect(frame()))  # type: ignore[arg-type]


def test_disjoint_composite_routing_preserves_non_goggles_exact_and_rejects_overlap() -> None:
    source = frame()
    baseline_raw = FakeDetector(
        (
            NormalizedDetection(
                class_id=1,
                class_name="gloves",
                confidence=0.71,
                bounding_box={"x1": 0.1, "y1": 0.5, "x2": 0.2, "y2": 0.6},
            ),
            NormalizedDetection(
                class_id=3,
                class_name="boots",
                confidence=0.72,
                bounding_box={"x1": 0.15, "y1": 0.8, "x2": 0.25, "y2": 0.95},
            ),
            NormalizedDetection(
                class_id=4,
                class_name="goggles",
                confidence=0.55,
                bounding_box={"x1": 0.2, "y1": 0.2, "x2": 0.35, "y2": 0.3},
            ),
            NormalizedDetection(
                class_id=8,
                class_name="no_gloves",
                confidence=0.61,
                bounding_box={"x1": 0.3, "y1": 0.5, "x2": 0.4, "y2": 0.6},
            ),
            NormalizedDetection(
                class_id=9,
                class_name="no_boots",
                confidence=0.62,
                bounding_box={"x1": 0.3, "y1": 0.8, "x2": 0.4, "y2": 0.95},
            ),
        ),
        sha="a" * 64,
    )
    specialist_raw = FakeDetector(
        (
            # Specialist may emit gloves/boots in its raw 12-class head; adapter MUST drop them!
            NormalizedDetection(
                class_id=1,
                class_name="gloves",
                confidence=0.99,
                bounding_box={"x1": 0.5, "y1": 0.5, "x2": 0.6, "y2": 0.6},
            ),
            NormalizedDetection(
                class_id=3,
                class_name="boots",
                confidence=0.99,
                bounding_box={"x1": 0.5, "y1": 0.8, "x2": 0.6, "y2": 0.95},
            ),
            NormalizedDetection(
                class_id=7,
                class_name="no_goggle",
                confidence=0.88,
                bounding_box={"x1": 0.21, "y1": 0.21, "x2": 0.34, "y2": 0.29},
            ),
        ),
        sha="b" * 64,
    )

    core_dets = _legacy5_core_detections()
    coco_person = NormalizedDetection(
        class_id=0,
        class_name="person",
        confidence=0.95,
        bounding_box={"x1": 0.05, "y1": 0.1, "x2": 0.5, "y2": 0.98},
    )

    routed = PersonAnchoredPpeDetector(
        ppe=SupplementalPpeDetector(
            core=FakeDetector(core_dets, sha="c" * 64),
            supplement=CompositeSupplementalDetector(
                (
                    Nov26SupplementDetector(
                        baseline_raw, emit_negatives=True, include_goggles=False
                    ),
                    Nov26GogglesOnlySupplementDetector(specialist_raw, emit_negatives=True),
                )
            ),
        ),
        persons=FakeDetector((coco_person,), sha="e" * 64),
    )
    batch = asyncio.run(routed.detect(source))
    by_id = {d.class_id: d for d in batch.detections}
    assert set(by_id) == {0, 1, 2, 3, 4, 5, 6, 7, 8, 10}
    assert by_id[5].confidence == 0.71  # baseline gloves, NOT specialist 0.99
    assert by_id[7].confidence == 0.72  # baseline boots, NOT specialist 0.99
    assert by_id[10].confidence == 0.88  # specialist NO-Goggles, NOT baseline goggles 0.55

    # Empty specialist output MUST NOT fabricate NO-Goggles / MISSING
    empty_specialist = Nov26GogglesOnlySupplementDetector(
        FakeDetector((), sha="f" * 64), emit_negatives=True
    )
    empty_batch = asyncio.run(empty_specialist.detect(source))
    assert empty_batch.detections == ()

    # Overlapping composition (baseline include_goggles=True + specialist) MUST fail closed
    overlapping = CompositeSupplementalDetector(
        (
            Nov26SupplementDetector(baseline_raw, emit_negatives=True, include_goggles=True),
            Nov26GogglesOnlySupplementDetector(
                FakeDetector(
                    tuple(
                        NormalizedDetection(
                            class_id=cid,
                            class_name=name,
                            confidence=0.8,
                            bounding_box={"x1": 0.2, "y1": 0.2, "x2": 0.3, "y2": 0.3},
                        )
                        for cid, name in NOV26_12_CLASS_MAP
                        if cid == 4
                    ),
                    sha="b" * 64,
                ),
                emit_negatives=True,
            ),
        )
    )
    with pytest.raises(ValueError, match="overlapping class ID 9"):
        asyncio.run(overlapping.detect(source))
