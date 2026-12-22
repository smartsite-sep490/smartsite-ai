"""Focused TDD suite for optional Goggles-only specialist routing (Issue #176)."""

from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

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
    assert GOGGLES_SUPPLEMENT_PROFILES == (
        "nov26-goggles-only",
        "nov26-goggles-two-scale",
        "nov26-goggles-hand-refine",
        "nov26-goggles-two-scale-hand-refine",
    )


@pytest.mark.parametrize("cid", [1, 8])
def test_hand_refinement_only_moves_unique_agreeing_primary_boxes(cid):
    rows = _nov26_all_detections()
    hand = rows[cid]
    other = rows[8 if cid == 1 else 1]
    hint = hand.model_copy(
        update={"bounding_box": hand.bounding_box.model_copy(update={"x1": 0.22})}
    )

    def run(primary, hints, enabled=True):
        detector = CompositeSupplementalDetector(
            (
                Nov26SupplementDetector(
                    FakeDetector(primary), include_goggles=False, emit_negatives=True
                ),
                Nov26GogglesOnlySupplementDetector(FakeDetector(hints), emit_negatives=True),
            ),
            refine_hands=enabled,
        )
        return asyncio.run(detector.detect(frame()))

    original = run((hand,), (hint,), False)
    improved = run((hand,), (hint,))
    assert improved.model_sha256 != original.model_sha256
    assert len(improved.detections) == 1
    assert improved.detections[0].bounding_box.x1 == pytest.approx(0.21)
    assert improved.detections[0].confidence == hand.confidence
    assert run((), (hint,)).detections == ()
    for hints in [(other,), (hint, hint), (hint, other)]:
        assert run((hand,), hints).detections == original.detections
    assert run((hand, hand), (hint,)).detections == run((hand, hand), (), False).detections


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
    # for both Goggles (9) and NO-Goggles (10).
    for overlap_raw_id, overlap_canon_id in ((4, 9), (7, 10)):
        overlap_det = tuple(
            NormalizedDetection(
                class_id=cid,
                class_name=name,
                confidence=0.8,
                bounding_box={"x1": 0.2, "y1": 0.2, "x2": 0.3, "y2": 0.3},
            )
            for cid, name in NOV26_12_CLASS_MAP
            if cid == overlap_raw_id
        )
        overlapping = CompositeSupplementalDetector(
            (
                Nov26SupplementDetector(
                    FakeDetector(overlap_det, sha="a" * 64),
                    emit_negatives=True,
                    include_goggles=True,
                ),
                Nov26GogglesOnlySupplementDetector(
                    FakeDetector(overlap_det, sha="b" * 64),
                    emit_negatives=True,
                ),
            )
        )
        with pytest.raises(ValueError, match=f"overlapping class ID {overlap_canon_id}"):
            asyncio.run(overlapping.detect(source))


# --- Task 2: Optional manifest serialization, validation, and 6-runner lifecycle ---

_PRE_CHANGE_DEFAULT_JSON_STR = (
    '{"schemaVersion":"1","modelSpec":"/tmp/core-legacy5.json","personModelSpec":null,'
    '"supplementModelSpec":"/tmp/nov26-spec.json","supplementModelProfile":"nov26-12",'
    '"supplementEmitNegatives":true,"maskSupplementModelSpec":null,'
    '"maskSupplementModelProfile":null,"maskTrackingProfileSha256":null,'
    '"presentOnlyObjectModelSpec":null,"presentOnlyObjectModelProfile":null,'
    '"eyeLocalizationModelSpec":null,"experimentalModelProfile":null,'
    '"observationSchemaVersion":"1.1.0","pollIntervalSeconds":5.0,"staleAfterSeconds":60.0,'
    '"deliveryIntervalSeconds":0.25,"evidenceMaxBytes":1048576,"cameras":[{"streamId":"cam-1",'
    '"cameraId":"aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeee1","cameraExternalId":"CAM-1",'
    '"ppeRegionId":"11111111-1111-4111-8111-111111111111",'
    '"source":{"kind":"path","path":"/tmp/video.mp4"},"live":false,'
    '"partitionedFrameDelivery":false,"generationBoundEventDelivery":false,'
    '"assignedConfiguration":false,"targetFps":null,"outbox":"/tmp/outbox.sqlite3",'
    '"generationCredentialFile":null,"evidenceDir":null,"trackedV17":null,'
    '"sampledContinuity":null,"personTracking":null,"zoneAnchor":"BOTTOM_CENTER",'
    '"privateEvidenceUpload":false}]}'
)
_PRE_CHANGE_DEFAULT_JSON_SHA256 = "1a08bc11a6fd7ec1ec3fd8cdc3e35cae065186fc468efed9f9950a73344e6cde"
_PRE_CHANGE_DEFAULT_CANON_SHA256 = (
    "87936ee3db7992661d33d7a4265988399aa00a7b580e53ad8175bdd085500340"
)


def _manifest_doc(base_dir: str = "/tmp", **overrides: object) -> dict[str, object]:
    doc: dict[str, object] = {
        "schemaVersion": "1",
        "modelSpec": f"{base_dir}/core-legacy5.json",
        "supplementModelSpec": f"{base_dir}/nov26-spec.json",
        "supplementModelProfile": "nov26-12",
        "supplementEmitNegatives": True,
        "observationSchemaVersion": "1.1.0",
        "cameras": [
            {
                "streamId": "cam-1",
                "cameraId": "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeee1",
                "cameraExternalId": "CAM-1",
                "ppeRegionId": "11111111-1111-4111-8111-111111111111",
                "source": {"kind": "path", "path": f"{base_dir}/video.mp4"},
                "live": False,
                "outbox": f"{base_dir}/outbox.sqlite3",
            }
        ],
    }
    doc.update(overrides)
    return doc


def test_default_absent_manifest_preserves_exact_pre_change_json_bytes_and_old_null_fields() -> (
    None
):
    from smartsite_ai.runtime.manifest import parse_manifest

    manifest = parse_manifest(_manifest_doc())
    assert manifest.goggles_supplement_model_spec is None
    assert manifest.goggles_supplement_model_profile is None

    dumped = manifest.model_dump(by_alias=True, mode="json")
    assert "gogglesSupplementModelSpec" not in dumped
    assert "gogglesSupplementModelProfile" not in dumped
    # All existing optional null fields MUST remain present verbatim!
    assert dumped["personModelSpec"] is None
    assert dumped["maskSupplementModelSpec"] is None
    assert dumped["eyeLocalizationModelSpec"] is None

    dumped_python = manifest.model_dump(by_alias=True)
    assert "gogglesSupplementModelSpec" not in dumped_python
    assert "gogglesSupplementModelProfile" not in dumped_python

    json_str = manifest.model_dump_json(by_alias=True)
    assert json_str == _PRE_CHANGE_DEFAULT_JSON_STR
    assert hashlib.sha256(json_str.encode("utf-8")).hexdigest() == _PRE_CHANGE_DEFAULT_JSON_SHA256
    canon = json.dumps(dumped, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert hashlib.sha256(canon).hexdigest() == _PRE_CHANGE_DEFAULT_CANON_SHA256

    # Round-trip remains byte-identical
    reparsed = parse_manifest(json.loads(json_str))
    assert reparsed.model_dump_json(by_alias=True) == _PRE_CHANGE_DEFAULT_JSON_STR


@pytest.mark.parametrize("profile", GOGGLES_SUPPLEMENT_PROFILES)
def test_goggles_manifest_validation_binding_and_generation_round_trip(tmp_path, profile) -> None:
    from pathlib import Path
    from uuid import UUID

    from smartsite_ai.runtime.generation_manifest import bind_generation_manifest
    from smartsite_ai.runtime.manifest import CameraRuntimeError, bind_manifest, parse_manifest

    core_spec = tmp_path / "core.json"
    nov26_spec = tmp_path / "nov26.json"
    goggles_spec = tmp_path / "goggles.json"
    video = tmp_path / "video.mp4"
    for fp in (core_spec, nov26_spec, goggles_spec, video):
        fp.write_text("{}", encoding="utf-8")

    valid_doc = _manifest_doc(
        str(tmp_path),
        modelSpec=str(core_spec),
        supplementModelSpec=str(nov26_spec),
        gogglesSupplementModelSpec=str(goggles_spec),
        gogglesSupplementModelProfile=profile,
        cameras=[
            {
                "streamId": "cam-1",
                "cameraId": "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeee1",
                "cameraExternalId": "CAM-1",
                "ppeRegionId": "11111111-1111-4111-8111-111111111111",
                "source": {"kind": "path", "path": str(video)},
                "live": False,
                "outbox": str(tmp_path / "outbox.sqlite3"),
            }
        ],
    )
    parsed = parse_manifest(valid_doc)
    assert parsed.goggles_supplement_model_spec == str(goggles_spec)
    assert parsed.goggles_supplement_model_profile == profile

    dumped = parsed.model_dump(by_alias=True, mode="json")
    assert dumped["gogglesSupplementModelSpec"] == str(goggles_spec)
    assert dumped["gogglesSupplementModelProfile"] == profile
    assert parse_manifest(json.loads(parsed.model_dump_json(by_alias=True))) == parsed

    # bind_manifest preserves exact path object semantics (no unrequested .resolve())
    bound = bind_manifest(parsed, {})
    assert bound.goggles_supplement_model_spec == goggles_spec

    # bind_generation_manifest preserves goggles fields when configured
    rebound = bind_generation_manifest(
        parsed,
        tmp_path / "gen.json",
        UUID("aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeee1"),
        tmp_path / "outbox.sqlite3",
    )
    assert rebound.goggles_supplement_model_spec == str(goggles_spec)
    assert rebound.goggles_supplement_model_profile == profile

    # Missing specialist spec file on disk fails closed in bind_manifest before any model opens
    missing_spec = tmp_path / "missing-goggles.json"
    missing_parsed = parse_manifest({**valid_doc, "gogglesSupplementModelSpec": str(missing_spec)})
    with pytest.raises(CameraRuntimeError, match="goggles supplement model spec"):
        bind_manifest(missing_parsed, {})

    # Invalid pairings / profiles / schema / relative paths / experimental combos all fail closed
    for bad_overrides in (
        {"gogglesSupplementModelSpec": str(goggles_spec), "gogglesSupplementModelProfile": None},
        {"gogglesSupplementModelSpec": None, "gogglesSupplementModelProfile": "nov26-goggles-only"},
        {"gogglesSupplementModelProfile": "nov26-12"},
        {"gogglesSupplementModelSpec": "relative/goggles.json"},
        {
            "supplementModelSpec": None,
            "supplementModelProfile": None,
            "supplementEmitNegatives": False,
        },
        {"observationSchemaVersion": "1.0.0"},
        {"experimentalModelProfile": "unified-ppe-15"},
    ):
        with pytest.raises(CameraRuntimeError):
            parse_manifest({**valid_doc, **bad_overrides})

    # Verify corrupt specialist artifact fails closed in real loader (no fallback)
    bad_weights = tmp_path / "bad-goggles.pt"
    bad_weights.write_bytes(b"corrupt-bytes")
    corrupt_spec = tmp_path / "corrupt-goggles.json"
    corrupt_spec.write_text(
        json.dumps(
            {
                "artifactId": "goggles-specialist",
                "version": "v1",
                "modelFamily": "yolo11s",
                "artifactPath": str(bad_weights),
                "sha256": "0" * 64,
                "sourceUrl": "https://example.invalid/local",
                "license": "AGPL-3.0",
                "classMap": {str(k): v for k, v in NOV26_12_CLASS_MAP},
                "confidenceThreshold": 0.25,
                "iouThreshold": 0.7,
                "imageSize": [640, 640],
                "device": "cpu",
            }
        ),
        encoding="utf-8",
    )
    from smartsite_ai.inference.loading import (
        ArtifactValidationError,
        load_yolo11_supplemental_detector,
    )

    with pytest.raises(ArtifactValidationError, match="checksum"):
        load_yolo11_supplemental_detector(
            Path(corrupt_spec),
            runner_factory=lambda: None,
            profile="nov26-12",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("with_goggles_specialist", [False, True])
@pytest.mark.parametrize("profile", GOGGLES_SUPPLEMENT_PROFILES)
def test_camera_runtime_runner_lifecycle_five_vs_six_models_and_failure_cleanup(
    tmp_path, monkeypatch, with_goggles_specialist: bool, profile
) -> None:
    from types import SimpleNamespace

    from smartsite_ai.config import Settings
    from smartsite_ai.inference.yolo import DetectorUnavailableError
    from smartsite_ai.tools import run_camera_runtime

    core_spec = tmp_path / "core.json"
    nov26_spec = tmp_path / "nov26.json"
    goggles_spec = tmp_path / "goggles.json"
    mask_spec = tmp_path / "mask.json"
    yoloe_spec = tmp_path / "yoloe.json"
    person_spec = tmp_path / "person.json"
    pe_path = tmp_path / "prompts.npy"
    video = tmp_path / "video.mp4"
    for fp in (core_spec, nov26_spec, goggles_spec, mask_spec, yoloe_spec, person_spec, video):
        fp.write_text("{}", encoding="utf-8")
    pe_path.write_bytes(b"pe")
    pe_sha = hashlib.sha256(pe_path.read_bytes()).hexdigest()
    prompts_3 = ((0, "face mask"), (1, "safety harness"), (2, "carabiner"))

    doc = _manifest_doc(
        str(tmp_path),
        modelSpec=str(core_spec),
        personModelSpec=str(person_spec),
        supplementModelSpec=str(nov26_spec),
        supplementModelProfile="nov26-12",
        supplementEmitNegatives=True,
        maskSupplementModelSpec=str(mask_spec),
        maskSupplementModelProfile="mask-two-class",
        presentOnlyObjectModelSpec=str(yoloe_spec),
        presentOnlyObjectModelProfile="yoloe-present-mhh-3",
        cameras=[
            {
                "streamId": "cam-1",
                "cameraId": "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeee1",
                "cameraExternalId": "CAM-1",
                "ppeRegionId": "11111111-1111-4111-8111-111111111111",
                "source": {"kind": "path", "path": str(video)},
                "live": False,
                "outbox": str(tmp_path / "outbox.sqlite3"),
            }
        ],
    )
    if with_goggles_specialist:
        doc["gogglesSupplementModelSpec"] = str(goggles_spec)
        doc["gogglesSupplementModelProfile"] = profile
    manifest_path = tmp_path / "runtime.json"
    manifest_path.write_text(json.dumps(doc), encoding="utf-8")

    events: list[str] = []
    nov26_include_goggles_seen: list[bool] = []
    goggles_only_init_count = 0
    captured_warmup_batches: list[object] = []

    class _TrackedYoloRunner(run_camera_runtime.UltralyticsYoloRunner):
        def __init__(self, label: str) -> None:
            super().__init__()
            self._label = label

        def close(self) -> None:
            events.append(f"close:{self._label}")
            super().close()

    class _TrackedYoloeRunner(run_camera_runtime.UltralyticsYoloePresentOnlyRunner):
        def __init__(self) -> None:
            super().__init__(
                prompt_embedding_path=pe_path,
                prompt_embedding_sha256=pe_sha,
                prompt_names=tuple(name for _, name in prompts_3),
            )

        def close(self) -> None:
            events.append("close:yoloe")
            super().close()

    orig_nov26_cls = run_camera_runtime.Nov26SupplementDetector
    orig_goggles_cls = run_camera_runtime.Nov26GogglesOnlySupplementDetector

    class _SpyNov26(orig_nov26_cls):
        def __init__(self, detector, **kwargs) -> None:
            nov26_include_goggles_seen.append(kwargs.get("include_goggles", True))
            super().__init__(detector, **kwargs)

    class _SpyGogglesOnly(orig_goggles_cls):
        def __init__(self, detector, **kwargs) -> None:
            from smartsite_ai.inference.goggles_scale_consensus import (
                GogglesScaleConsensusDetector,
            )

            assert isinstance(detector, GogglesScaleConsensusDetector) == (
                profile in ("nov26-goggles-two-scale", "nov26-goggles-two-scale-hand-refine")
            )
            nonlocal goggles_only_init_count
            goggles_only_init_count += 1
            super().__init__(detector, **kwargs)

    baseline_nov26_dets = (
        NormalizedDetection(
            class_id=1,
            class_name="gloves",
            confidence=0.71,
            bounding_box={"x1": 0.1, "y1": 0.5, "x2": 0.2, "y2": 0.6},
        ),
        NormalizedDetection(
            class_id=4,
            class_name="goggles",
            confidence=0.41,
            bounding_box={"x1": 0.2, "y1": 0.2, "x2": 0.3, "y2": 0.3},
        ),
    )
    specialist_goggles_dets = (
        NormalizedDetection(
            class_id=1,
            class_name="gloves",
            confidence=0.99,
            bounding_box={"x1": 0.5, "y1": 0.5, "x2": 0.6, "y2": 0.6},
        ),
        NormalizedDetection(
            class_id=7,
            class_name="no_goggle",
            confidence=0.88,
            bounding_box={"x1": 0.22, "y1": 0.22, "x2": 0.32, "y2": 0.32},
        ),
    )

    def _make_loaders(*, fail_on: str | None = None):
        runners = {
            "core": _TrackedYoloRunner("core"),
            "nov26": _TrackedYoloRunner("nov26"),
            "goggles": _TrackedYoloRunner("goggles"),
            "mask": _TrackedYoloRunner("mask"),
            "person": _TrackedYoloRunner("person"),
            "yoloe": _TrackedYoloeRunner(),
        }

        def _load_core(*_a, **_kw):
            return FakeDetector(_legacy5_core_detections(), sha="1" * 64), runners["core"], None, {}

        def _load_supp(path, *args, **kwargs):
            assert kwargs.get("profile") == "nov26-12"
            assert kwargs.get("runner_factory") is run_camera_runtime.UltralyticsYoloRunner
            if Path(path) == goggles_spec:
                if fail_on == "goggles":
                    raise DetectorUnavailableError("goggles load failed")
                if fail_on == "bad_goggles_runner":

                    class _BogusClosableRunner:
                        def close(self) -> None:
                            events.append("close:bad_goggles")

                    return (
                        FakeDetector(specialist_goggles_dets, sha="2" * 64),
                        _BogusClosableRunner(),
                        None,
                        {},
                    )
                return (
                    FakeDetector(specialist_goggles_dets, sha="2" * 64),
                    runners["goggles"],
                    None,
                    {},
                )
            return FakeDetector(baseline_nov26_dets, sha="3" * 64), runners["nov26"], None, {}

        def _load_mask(*_a, **_kw):
            return FakeDetector((), sha="4" * 64), runners["mask"], None, {}

        def _load_yoloe(*_a, **_kw):
            return FakeDetector((), sha="5" * 64), runners["yoloe"], None, {}

        def _load_person(*_a, **_kw):
            if fail_on == "person":
                raise DetectorUnavailableError("person load failed")
            return FakeDetector((), sha="6" * 64), runners["person"], None, {}

        return _load_core, _load_supp, _load_mask, _load_yoloe, _load_person

    orig_serializing = run_camera_runtime.SerializingDetector

    class _CapturingSerializing(orig_serializing):
        async def detect(self, current):
            if fail_warmup[0]:
                raise RuntimeError("warmup boom")
            res = await super().detect(current)
            captured_warmup_batches.append(res)
            return res

    fail_warmup = [False]
    l_core, l_supp, l_mask, l_yoloe, l_person = _make_loaders()
    monkeypatch.setattr(run_camera_runtime, "load_yolo11_detector", l_core)
    monkeypatch.setattr(run_camera_runtime, "load_yolo11_supplemental_detector", l_supp)
    monkeypatch.setattr(run_camera_runtime, "load_yolo11_mask_supplement_detector", l_mask)
    monkeypatch.setattr(
        run_camera_runtime,
        "load_present_only_artifact_spec",
        lambda *_a, **_kw: SimpleNamespace(
            fall_gear_detail=False,
            paired_hook_detail=False,
            early_hook_detail=False,
            artifact=SimpleNamespace(class_map=prompts_3),
            prompt_embedding_path=pe_path,
            prompt_embedding_sha256=pe_sha,
        ),
    )
    monkeypatch.setattr(run_camera_runtime, "load_yoloe_present_only_artifact", l_yoloe)
    monkeypatch.setattr(run_camera_runtime, "load_yolo11_person_detector", l_person)
    monkeypatch.setattr(run_camera_runtime, "Nov26SupplementDetector", _SpyNov26)
    monkeypatch.setattr(run_camera_runtime, "Nov26GogglesOnlySupplementDetector", _SpyGogglesOnly)
    monkeypatch.setattr(run_camera_runtime, "SerializingDetector", _CapturingSerializing)

    async def _fake_preflight(*_a, **_kw):
        return None, ()

    monkeypatch.setattr(run_camera_runtime, "preflight_manifest", _fake_preflight)
    settings = Settings(
        _env_file=None,
        backend_ingestion_url="http://127.0.0.1:3001/api/v1/ai/observations",
        backend_service_token="test-token-123456",
    )

    report = asyncio.run(
        run_camera_runtime._run_manifest_report(  # noqa: SLF001
            manifest_path, settings=settings, check_only=True
        )
    )
    assert report.cameras[0].status == "configuration_checked"
    assert nov26_include_goggles_seen == [not with_goggles_specialist]
    assert goggles_only_init_count == (1 if with_goggles_specialist else 0)

    expected_closes = {"close:core", "close:nov26", "close:mask", "close:yoloe", "close:person"}
    if with_goggles_specialist:
        expected_closes.add("close:goggles")
    assert set(events) == expected_closes

    # Inspect actual warmup batch class ownership!
    warm_by_id = {d.class_id: d for d in captured_warmup_batches[-1].detections}  # type: ignore[attr-defined]
    assert warm_by_id[5].confidence == 0.71  # baseline gloves always preserved
    if with_goggles_specialist:
        assert 9 not in warm_by_id
        assert warm_by_id[10].confidence == 0.88  # specialist NO-Goggles routed
    else:
        assert warm_by_id[9].confidence == 0.41  # baseline goggles untouched
        assert 10 not in warm_by_id

    if with_goggles_specialist:
        # 1) Failure while loading goggles specialist closes ONLY already-opened core & nov26
        events.clear()
        l_core_f, l_supp_fail, l_mask_f, l_yoloe_f, l_person_f = _make_loaders(fail_on="goggles")
        monkeypatch.setattr(run_camera_runtime, "load_yolo11_detector", l_core_f)
        monkeypatch.setattr(run_camera_runtime, "load_yolo11_supplemental_detector", l_supp_fail)
        monkeypatch.setattr(run_camera_runtime, "load_yolo11_mask_supplement_detector", l_mask_f)
        monkeypatch.setattr(run_camera_runtime, "load_yoloe_present_only_artifact", l_yoloe_f)
        monkeypatch.setattr(run_camera_runtime, "load_yolo11_person_detector", l_person_f)
        with pytest.raises(DetectorUnavailableError, match="goggles load failed"):
            asyncio.run(
                run_camera_runtime._run_manifest_report(  # noqa: SLF001
                    manifest_path, settings=settings, check_only=True
                )
            )
        assert set(events) == {"close:core", "close:nov26"}

        # 1b) Unexpected non-UltralyticsYoloRunner raises TypeError and closes all opened runners
        events.clear()
        l_core_b, l_supp_bad, l_mask_b, l_yoloe_b, l_person_b = _make_loaders(
            fail_on="bad_goggles_runner"
        )
        monkeypatch.setattr(run_camera_runtime, "load_yolo11_detector", l_core_b)
        monkeypatch.setattr(run_camera_runtime, "load_yolo11_supplemental_detector", l_supp_bad)
        monkeypatch.setattr(run_camera_runtime, "load_yolo11_mask_supplement_detector", l_mask_b)
        monkeypatch.setattr(run_camera_runtime, "load_yoloe_present_only_artifact", l_yoloe_b)
        monkeypatch.setattr(run_camera_runtime, "load_yolo11_person_detector", l_person_b)
        with pytest.raises(TypeError, match="goggles supplement loader returned an unexpected"):
            asyncio.run(
                run_camera_runtime._run_manifest_report(  # noqa: SLF001
                    manifest_path, settings=settings, check_only=True
                )
            )
        assert set(events) == {"close:core", "close:nov26", "close:bad_goggles"}

        # 2) Failure while loading later person runner closes goggles runner too (exact set)!
        events.clear()
        l_core2, l_supp2, l_mask2, l_yoloe2, l_person_fail = _make_loaders(fail_on="person")
        monkeypatch.setattr(run_camera_runtime, "load_yolo11_detector", l_core2)
        monkeypatch.setattr(run_camera_runtime, "load_yolo11_supplemental_detector", l_supp2)
        monkeypatch.setattr(run_camera_runtime, "load_yolo11_mask_supplement_detector", l_mask2)
        monkeypatch.setattr(run_camera_runtime, "load_yoloe_present_only_artifact", l_yoloe2)
        monkeypatch.setattr(run_camera_runtime, "load_yolo11_person_detector", l_person_fail)
        with pytest.raises(DetectorUnavailableError, match="person load failed"):
            asyncio.run(
                run_camera_runtime._run_manifest_report(  # noqa: SLF001
                    manifest_path, settings=settings, check_only=True
                )
            )
        assert set(events) == {
            "close:core",
            "close:nov26",
            "close:goggles",
            "close:mask",
            "close:yoloe",
        }

        # 3) Failure during synthetic warmup closes ALL 6 runners!
        events.clear()
        l_core3, l_supp3, l_mask3, l_yoloe3, l_person3 = _make_loaders()
        monkeypatch.setattr(run_camera_runtime, "load_yolo11_detector", l_core3)
        monkeypatch.setattr(run_camera_runtime, "load_yolo11_supplemental_detector", l_supp3)
        monkeypatch.setattr(run_camera_runtime, "load_yolo11_mask_supplement_detector", l_mask3)
        monkeypatch.setattr(run_camera_runtime, "load_yoloe_present_only_artifact", l_yoloe3)
        monkeypatch.setattr(run_camera_runtime, "load_yolo11_person_detector", l_person3)
        fail_warmup[0] = True
        with pytest.raises(RuntimeError, match="warmup boom"):
            asyncio.run(
                run_camera_runtime._run_manifest_report(  # noqa: SLF001
                    manifest_path, settings=settings, check_only=True
                )
            )
        assert set(events) == {
            "close:core",
            "close:nov26",
            "close:goggles",
            "close:mask",
            "close:yoloe",
            "close:person",
        }

        # 4) supplementEmitNegatives=False propagates to goggles specialist (suppresses NO-Goggles)
        # Note: mask_supplement_model_spec itself requires supplementEmitNegatives=True, so omit
        # mask supplement here to exercise the valid nov26 + goggles-specialist present-only config.
        fail_warmup[0] = False
        events.clear()
        captured_warmup_batches.clear()
        l_core4, l_supp4, l_mask4, l_yoloe4, l_person4 = _make_loaders()
        monkeypatch.setattr(run_camera_runtime, "load_yolo11_detector", l_core4)
        monkeypatch.setattr(run_camera_runtime, "load_yolo11_supplemental_detector", l_supp4)
        monkeypatch.setattr(run_camera_runtime, "load_yolo11_mask_supplement_detector", l_mask4)
        monkeypatch.setattr(run_camera_runtime, "load_yoloe_present_only_artifact", l_yoloe4)
        monkeypatch.setattr(run_camera_runtime, "load_yolo11_person_detector", l_person4)
        no_neg_doc = dict(
            doc,
            supplementEmitNegatives=False,
            maskSupplementModelSpec=None,
            maskSupplementModelProfile=None,
        )
        no_neg_manifest = tmp_path / "runtime-no-neg.json"
        no_neg_manifest.write_text(json.dumps(no_neg_doc), encoding="utf-8")
        no_neg_report = asyncio.run(
            run_camera_runtime._run_manifest_report(  # noqa: SLF001
                no_neg_manifest, settings=settings, check_only=True
            )
        )
        assert no_neg_report.cameras[0].status == "configuration_checked"
        no_neg_by_id = {d.class_id: d for d in captured_warmup_batches[-1].detections}  # type: ignore[attr-defined]
        assert 10 not in no_neg_by_id
        assert no_neg_by_id[5].confidence == 0.71
        assert set(events) == {
            "close:core",
            "close:nov26",
            "close:goggles",
            "close:yoloe",
            "close:person",
        }


@pytest.mark.parametrize("with_goggles_specialist", [False, True])
def test_browser_worker_derived_manifest_omits_absent_and_forwards_present_goggles_specialist(
    tmp_path, with_goggles_specialist: bool
) -> None:
    from types import SimpleNamespace
    from uuid import UUID

    from smartsite_ai.browser_worker_control import BrowserWorkerHostManager
    from smartsite_ai.runtime.manifest import parse_manifest
    from smartsite_ai.tools.run_source_control import HostManifest

    site_id = "77777777-7777-4777-8777-777777777777"
    ev_dir = tmp_path / "ev"
    ev_dir.mkdir()
    doc: dict[str, object] = {
        "schemaVersion": "1",
        "modelSpec": str(tmp_path / "core.json"),
        "supplementModelSpec": str(tmp_path / "nov26.json"),
        "supplementModelProfile": "nov26-12",
        "supplementEmitNegatives": True,
        "observationSchemaVersion": "1.1.0",
        "cameras": [
            {
                "streamId": "cam-template",
                "cameraId": "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeee1",
                "cameraExternalId": "CAM-TPL",
                "ppeRegionId": "11111111-1111-4111-8111-111111111111",
                "source": {"kind": "browser"},
                "live": True,
                "outbox": str(tmp_path / "tpl.sqlite3"),
                "generationCredentialFile": str(tmp_path / "tpl-gen.json"),
                "evidenceDir": str(ev_dir),
                "trackedV17": {
                    "siteId": site_id,
                    "profileSha256": "b" * 64,
                    "pendingSeconds": 60,
                    "predecessorWaitSeconds": 10,
                    "maxPending": 16,
                    "maxBytes": 1_000_000,
                },
            }
        ],
    }
    if with_goggles_specialist:
        doc["gogglesSupplementModelSpec"] = str(tmp_path / "goggles.json")
        doc["gogglesSupplementModelProfile"] = "nov26-goggles-only"

    runtime_manifest = tmp_path / "runtime.json"
    runtime_manifest.write_text(json.dumps(doc), encoding="utf-8")
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    profile = SimpleNamespace(
        site_id=UUID(site_id),
        runtime_manifest=runtime_manifest,
        state_directory=state_dir,
        browser_worker_preview_ports=(18901,),
    )
    host = HostManifest.model_validate(
        {
            "host_id": "test-host-01",
            "label": "Test Browser Worker Host",
            "scopes": [[site_id, "*"]],
            "webcams": {},
            "videos": {},
            "networks": [],
        }
    )
    manager = BrowserWorkerHostManager(
        profile=profile,  # type: ignore[arg-type]
        host=host,
        environ={
            "SMARTSITE_AI_BACKEND_INGESTION_URL": "https://api.example.test",
            "SMARTSITE_AI_BACKEND_SERVICE_TOKEN": "backend-secret-token-for-test-only",
            "SMARTSITE_AI_PREVIEW_SERVICE_TOKEN": "preview-secret-token-for-test-only",
        },
    )
    derived_bytes = manager._derive_manifest_bytes(
        site_id=site_id,
        camera_id="bbbbbbbb-bbbb-4ccc-8ddd-eeeeeeeeeee2",
        camera_external_id="CAM-BROWSER-02",
        outbox_path=tmp_path / "child.sqlite3",
        evidence_dir=ev_dir,
        generation_file=tmp_path / "child-gen.json",
    )
    derived_raw = json.loads(derived_bytes.decode("utf-8"))
    derived = parse_manifest(derived_raw)
    if with_goggles_specialist:
        assert derived_raw["gogglesSupplementModelSpec"] == str(tmp_path / "goggles.json")
        assert derived_raw["gogglesSupplementModelProfile"] == "nov26-goggles-only"
        assert derived.goggles_supplement_model_profile == "nov26-goggles-only"
    else:
        assert "gogglesSupplementModelSpec" not in derived_raw
        assert "gogglesSupplementModelProfile" not in derived_raw
        assert derived.goggles_supplement_model_spec is None


@pytest.mark.parametrize("with_goggles_specialist", [False, True])
def test_source_control_child_memory_binding_preserves_or_omits_goggles_specialist(
    tmp_path: Path, with_goggles_specialist: bool
) -> None:
    from test_source_control_child_profile import inputs

    from smartsite_ai.runtime.generation_manifest import bind_generation_manifest
    from smartsite_ai.runtime.manifest import bind_manifest, parse_manifest
    from smartsite_ai.runtime.source_control_child import bind_source_control_child_memory
    from smartsite_ai.source_control_models import SourcePolicy

    value, bundle, credential_path, _, expected, env = inputs(tmp_path)
    nov26_spec = tmp_path / "nov26-child.json"
    nov26_spec.write_text("{}", encoding="utf-8")
    value["supplementModelSpec"] = str(nov26_spec)
    value["supplementModelProfile"] = "nov26-12"
    value["supplementEmitNegatives"] = True
    value["observationSchemaVersion"] = "1.1.0"

    goggles_spec = tmp_path / "goggles-child.json"
    if with_goggles_specialist:
        goggles_spec.write_text("{}", encoding="utf-8")
        value["gogglesSupplementModelSpec"] = str(goggles_spec)
        value["gogglesSupplementModelProfile"] = "nov26-goggles-only"

    manifest = parse_manifest(value)
    gen_bound = bind_generation_manifest(
        manifest,
        credential_path,
        UUID(bundle.camera_id),
        Path(manifest.cameras[0].outbox),
    )
    op_bound, _ = bind_source_control_child_memory(
        gen_bound,
        policy=SourcePolicy({"usb0": 0}, {}, ()),
        scopes={(value["cameras"][0]["trackedV17"]["siteId"], bundle.camera_external_id)},
        camera_id=UUID(bundle.camera_id),
        environ=env,
        expected=expected,
    )
    dumped = op_bound.model_dump(by_alias=True, mode="json")
    runtime_bound = bind_manifest(op_bound, env)
    if with_goggles_specialist:
        assert dumped["gogglesSupplementModelSpec"] == str(goggles_spec)
        assert dumped["gogglesSupplementModelProfile"] == "nov26-goggles-only"
        assert runtime_bound.goggles_supplement_model_spec == goggles_spec
    else:
        assert "gogglesSupplementModelSpec" not in dumped
        assert "gogglesSupplementModelProfile" not in dumped
        assert runtime_bound.goggles_supplement_model_spec is None


def test_end_to_end_pipeline_and_tracked_overlay_preserve_non_goggles_parity() -> None:
    from test_policy_configuration_bundle import content as v20_content
    from test_policy_configuration_bundle import packet as v20_packet

    from smartsite_ai.domain.policy_configuration_bundle import CameraPolicyConfigurationBundle
    from smartsite_ai.ingestion.envelope import FrameEnvelope
    from smartsite_ai.pipelines import Mf05Mf06Pipeline, RestrictedZonePipeline
    from smartsite_ai.runtime.analysis_preview import (
        AnalysisFrame,
        encode_overlay_metadata_v2_tracked,
    )
    from smartsite_ai.runtime.assembly import _ppe_pipeline_for_runtime
    from smartsite_ai.tracking import IoUPersonTracker

    body = v20_content()
    body["cameraExternalId"] = "CAM-E2E"
    body["cameraPpePolicy"] = {
        "mode": "EXPLICIT",
        "requiredPpe": ["HARD_HAT", "SAFETY_VEST", "GLOVES", "BOOTS", "GOGGLES"],
    }
    body["regions"][0]["ppePolicy"] = {
        "mode": "EXPLICIT",
        "requiredPpe": ["HARD_HAT", "SAFETY_VEST", "GLOVES", "BOOTS", "GOGGLES"],
    }
    body["regions"][0]["polygon"] = {
        "coordinates": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    }
    config = CameraPolicyConfigurationBundle.from_wire_bytes(v20_packet(body))
    ppe_region_id = config.regions[0].region_id
    person_det = NormalizedDetection(
        class_id=0,
        class_name="person",
        confidence=0.92,
        bounding_box={"x1": 0.2, "y1": 0.1, "x2": 0.6, "y2": 0.95},
    )
    core_dets = (
        NormalizedDetection(
            class_id=1,
            class_name="Hardhat",
            confidence=0.9,
            bounding_box={"x1": 0.3, "y1": 0.1, "x2": 0.5, "y2": 0.22},
        ),
        NormalizedDetection(
            class_id=4,
            class_name="NO-Safety Vest",
            confidence=0.84,
            bounding_box={"x1": 0.28, "y1": 0.35, "x2": 0.52, "y2": 0.65},
        ),
    )
    baseline_nov26_raw = FakeDetector(
        (
            NormalizedDetection(
                class_id=1,
                class_name="gloves",
                confidence=0.79,
                bounding_box={"x1": 0.22, "y1": 0.52, "x2": 0.30, "y2": 0.62},
            ),
            NormalizedDetection(
                class_id=3,
                class_name="boots",
                confidence=0.81,
                bounding_box={"x1": 0.30, "y1": 0.85, "x2": 0.42, "y2": 0.94},
            ),
            NormalizedDetection(
                class_id=4,
                class_name="goggles",
                confidence=0.45,
                bounding_box={"x1": 0.34, "y1": 0.20, "x2": 0.46, "y2": 0.26},
            ),
        ),
        sha="a" * 64,
    )
    specialist_raw = FakeDetector(
        (
            NormalizedDetection(
                class_id=8,
                class_name="no_gloves",
                confidence=0.99,
                bounding_box={"x1": 0.22, "y1": 0.52, "x2": 0.30, "y2": 0.62},
            ),
            NormalizedDetection(
                class_id=9,
                class_name="no_boots",
                confidence=0.99,
                bounding_box={"x1": 0.30, "y1": 0.85, "x2": 0.42, "y2": 0.94},
            ),
            NormalizedDetection(
                class_id=7,
                class_name="no_goggle",
                confidence=0.88,
                bounding_box={"x1": 0.34, "y1": 0.20, "x2": 0.46, "y2": 0.26},
            ),
        ),
        sha="b" * 64,
    )

    det_5slot = PersonAnchoredPpeDetector(
        ppe=SupplementalPpeDetector(
            core=FakeDetector(core_dets, sha="c" * 64),
            supplement=Nov26SupplementDetector(baseline_nov26_raw, emit_negatives=True),
        ),
        persons=FakeDetector((person_det,), sha="d" * 64),
    )
    det_6slot = PersonAnchoredPpeDetector(
        ppe=SupplementalPpeDetector(
            core=FakeDetector(core_dets, sha="c" * 64),
            supplement=CompositeSupplementalDetector(
                (
                    Nov26SupplementDetector(
                        baseline_nov26_raw, emit_negatives=True, include_goggles=False
                    ),
                    Nov26GogglesOnlySupplementDetector(specialist_raw, emit_negatives=True),
                )
            ),
        ),
        persons=FakeDetector((person_det,), sha="d" * 64),
    )

    def _run_pair(detector: DetectorProtocol):
        pipe = Mf05Mf06Pipeline(
            tracker=IoUPersonTracker(new_track_confidence=0.35, new_track_confirmation_frames=1),
            ppe=_ppe_pipeline_for_runtime(
                experimental_model_profile=None,
                supplement_model_profile="nov26-12",
                supplement_emit_negatives=True,
                allow_mask=False,
            ),
            zones=RestrictedZonePipeline(),
            ppe_region_id=ppe_region_id,
            schema_version="1.1.0",
            tracked_v17=True,
            tracked_wire_version="1.7.0",
        )
        sid = uuid4()
        ts = datetime(2026, 12, 10, 9, 0, 0, tzinfo=UTC)
        fr = FrameEnvelope(
            stream_id="cam-e2e",
            session_id=sid,
            camera_external_id="CAM-E2E",
            captured_at=ts + timedelta(milliseconds=250),
            width=640,
            height=480,
            sequence_number=1,
            payload=bytes(640 * 480 * 3),
        )
        batch = asyncio.run(detector.detect(fr))
        obs = pipe.observe_frame(batch, region_configuration=config, event_id=str(uuid4()))
        overlay = encode_overlay_metadata_v2_tracked(
            AnalysisFrame(
                frame=fr,
                observation=obs,
                configuration=config,
                ppe_region_id=ppe_region_id,
                confirmed_ppe_items=frozenset(),
                raw_detections=batch,
            )
        )
        return obs, overlay

    obs_5, ov_5 = _run_pair(det_5slot)
    obs_6, ov_6 = _run_pair(det_6slot)

    non_goggles_5 = [o for o in obs_5.observations if getattr(o, "ppe_item", None) != "GOGGLES"]
    non_goggles_6 = [o for o in obs_6.observations if getattr(o, "ppe_item", None) != "GOGGLES"]
    assert non_goggles_5 == non_goggles_6

    ov_non_goggles_5 = [
        d
        for d in ov_5["modelObjects"]["detections"]
        if d["className"] not in ("Goggles", "NO-Goggles")
    ]
    ov_non_goggles_6 = [
        d
        for d in ov_6["modelObjects"]["detections"]
        if d["className"] not in ("Goggles", "NO-Goggles")
    ]
    assert ov_non_goggles_5 == ov_non_goggles_6

    goggles_5 = [o for o in obs_5.observations if getattr(o, "ppe_item", None) == "GOGGLES"]
    goggles_6 = [o for o in obs_6.observations if getattr(o, "ppe_item", None) == "GOGGLES"]
    assert [(o.status, o.confidence) for o in goggles_5] == [("PRESENT", 0.45)]
    assert [(o.status, o.confidence) for o in goggles_6] == [("MISSING", 0.88)]
