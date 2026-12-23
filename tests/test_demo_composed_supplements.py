"""TDD tests for Option M-B Demo Composed Supplements:
Core legacy-ppe-5 (0..4, unchanged) + Nov26 Gloves/Boots/Goggles (5..10) +
single-pass YOLOE present-only Mask(11)/fullbody-Harness(13)/Lanyard-Hook(14).

Verifies:
- PresentOnlyObjectSupplementDetector maps ONLY pinned 3-prompt indices -> (11, 13, 14)
  and NEVER emits core 0..4, 5..10, NO-Mask(12), or any MISSING/negative class.
- CompositeSupplementalDetector merges non-overlapping supplements cleanly while
  preserving core Person/Hardhat/Vest byte-for-byte via SupplementalPpeDetector.
- Pinned .pt + .npy loader validates BOTH SHA-256 digests, forbids pickle/symlinks/
  non-finite/wrong-shape embeddings, checks YOLOE provider metadata, and closes cleanly.
- Runtime manifest/assembly/wiring stay default OFF, keep wire v1.7.0 five-PPE ingestion
  unchanged without claiming unified-15 core weights or v1.8 Mask write support, and
  surface positive 11/13/14 boxes strictly in preview modelObjects (OBJECT_DETECTION_ONLY).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import pytest
from test_person_anchored_detector import FakeDetector, frame

from smartsite_ai.domain.policy_configuration_bundle import CameraPolicyConfigurationBundle
from smartsite_ai.inference.artifacts import ArtifactNotFoundError, ArtifactValidationError
from smartsite_ai.inference.loading import (
    ProviderModelMetadata,
    load_present_only_artifact_spec,
    load_yoloe_present_only_detector,
)
from smartsite_ai.inference.models import NormalizedDetection
from smartsite_ai.inference.person_anchored import (
    CompositeSupplementalDetector,
    Nov26SupplementDetector,
    PersonAnchoredPpeDetector,
    PresentOnlyObjectSupplementDetector,
    SupplementalPpeDetector,
)
from smartsite_ai.inference.ppe_profiles import (
    LEGACY_PPE_5_PROFILE,
    NOV26_12_CLASS_MAP,
    YOLOE_PRESENT_MHH_3_CANONICAL_MAP,
    composed_runtime_capabilities,
)
from smartsite_ai.inference.ultralytics_runner import UltralyticsYoloePresentOnlyRunner
from smartsite_ai.inference.yolo import DetectorUnavailableError
from smartsite_ai.pipelines.analysis_frame import AnalysisFrame
from smartsite_ai.pipelines.mf05_mf06 import Mf05Mf06Pipeline
from smartsite_ai.pipelines.zones import RestrictedZonePipeline
from smartsite_ai.runtime.analysis_preview import encode_analysis_frame, encode_overlay_metadata
from smartsite_ai.runtime.assembly import _ppe_pipeline_for_runtime, assemble_sessions
from smartsite_ai.runtime.manifest import (
    CameraRuntimeError,
    bind_manifest,
    parse_manifest,
)
from smartsite_ai.tracking.iou_tracker import IoUPersonTracker

_PROMPTS_3: tuple[tuple[int, str], ...] = (
    (0, "face mask"),
    (1, "safety harness"),
    (2, "carabiner"),
)


def _legacy5_dets() -> tuple[NormalizedDetection, ...]:
    return tuple(
        NormalizedDetection(
            class_id=cid,
            class_name=name,
            confidence=0.82,
            bounding_box={"x1": 0.2, "y1": 0.15, "x2": 0.55, "y2": 0.85},
        )
        for cid, name in LEGACY_PPE_5_PROFILE.class_map
    )


def _nov26_dets() -> tuple[NormalizedDetection, ...]:
    return tuple(
        NormalizedDetection(
            class_id=cid,
            class_name=name,
            confidence=0.75,
            bounding_box={"x1": 0.25, "y1": 0.25, "x2": 0.45, "y2": 0.75},
        )
        for cid, name in NOV26_12_CLASS_MAP
    )


def _yoloe_3_dets() -> tuple[NormalizedDetection, ...]:
    return tuple(
        NormalizedDetection(
            class_id=cid,
            class_name=name,
            confidence=0.61,
            bounding_box={"x1": 0.3, "y1": 0.2, "x2": 0.45, "y2": 0.5},
        )
        for cid, name in _PROMPTS_3
    )


def _write_npy_f32(path: Path, shape: tuple[int, ...], values: list[float] | None = None) -> str:
    """Write a standard NumPy v1.0 C-order little-endian float32 .npy file without numpy."""
    count = 1
    for dim in shape:
        count *= dim
    vals = [1.0] * count if values is None else values
    header = f"{{'descr': '<f4', 'fortran_order': False, 'shape': {shape!r}, }}".encode("latin1")
    pad = (16 - ((10 + len(header) + 1) % 16)) % 16
    header_padded = header + (b" " * pad) + b"\n"
    raw = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header_padded)) + header_padded
    raw += struct.pack(f"<{count}f", *vals)
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _write_valid_yoloe_spec(tmp_path: Path, **overrides: Any) -> tuple[Path, Path, Path, str, str]:
    weights = tmp_path / "yoloe-11s-seg.pt"
    weights.write_bytes(b"synthetic-yoloe-weights")
    pt_sha = hashlib.sha256(weights.read_bytes()).hexdigest()

    pe_path = tmp_path / "prompts.npy"
    pe_sha = _write_npy_f32(pe_path, (1, 3, 512))

    doc: dict[str, Any] = {
        "artifactId": "yoloe-11s-present-mhh-demo",
        "version": "v1",
        "modelFamily": "yoloe11s",
        "artifactPath": str(weights),
        "sha256": pt_sha,
        "promptEmbeddingPath": str(pe_path),
        "promptEmbeddingSha256": pe_sha,
        "sourceUrl": "https://github.com/ultralytics/assets",
        "license": "AGPL-3.0",
        "classMap": {str(k): v for k, v in _PROMPTS_3},
        "confidenceThreshold": 0.25,
        "iouThreshold": 0.45,
        "imageSize": [640, 640],
        "device": "cpu",
    }
    doc.update(overrides)
    spec_path = tmp_path / "yoloe-spec.json"
    spec_path.write_text(json.dumps(doc), encoding="utf-8")
    return spec_path, weights, pe_path, pt_sha, pe_sha


def test_present_only_adapter_maps_only_11_13_14_and_forbids_negatives() -> None:
    source = frame()
    raw = FakeDetector(_yoloe_3_dets(), sha="1" * 64)
    adapter = PresentOnlyObjectSupplementDetector(
        raw,
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="2" * 64,
    )
    batch = asyncio.run(adapter.detect(source))
    assert [(d.class_id, d.class_name) for d in batch.detections] == [
        (11, "Mask"),
        (13, "fullbody-Harness"),
        (14, "Lanyard-Hook"),
    ]
    assert batch.model_artifact_id == "present-only-object-supplement"
    assert YOLOE_PRESENT_MHH_3_CANONICAL_MAP == (
        (0, (11, "Mask")),
        (1, (13, "fullbody-Harness")),
        (2, (14, "Lanyard-Hook")),
    )
    # Never emits class 12 (NO-Mask) or any core/negative class
    assert all(d.class_id in (11, 13, 14) for d in batch.detections)

    # Provenance digest binds embedding SHA, prompt map, and source SHA
    adapter_diff_pe = PresentOnlyObjectSupplementDetector(
        raw,
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="3" * 64,
    )
    assert asyncio.run(adapter_diff_pe.detect(source)).model_sha256 != batch.model_sha256

    # Rejects unexpected class ID or mismatched prompt name
    bad_id = FakeDetector(
        (
            NormalizedDetection(
                class_id=3,
                class_name="NO-Mask",
                confidence=0.8,
                bounding_box={"x1": 0.1, "y1": 0.1, "x2": 0.2, "y2": 0.2},
            ),
        ),
        sha="1" * 64,
    )
    with pytest.raises(ValueError, match="present-only"):
        asyncio.run(
            PresentOnlyObjectSupplementDetector(
                bad_id, prompt_class_map=_PROMPTS_3, prompt_embedding_sha256="2" * 64
            ).detect(source)
        )

    bad_name = FakeDetector(
        (
            NormalizedDetection(
                class_id=0,
                class_name="NO-Mask",
                confidence=0.8,
                bounding_box={"x1": 0.1, "y1": 0.1, "x2": 0.2, "y2": 0.2},
            ),
        ),
        sha="1" * 64,
    )
    with pytest.raises(ValueError, match="present-only"):
        asyncio.run(
            PresentOnlyObjectSupplementDetector(
                bad_name, prompt_class_map=_PROMPTS_3, prompt_embedding_sha256="2" * 64
            ).detect(source)
        )


def test_composite_supplement_preserves_core_0_to_4_and_enforces_disjoint_noncore() -> None:
    source = frame()
    core_dets = _legacy5_dets()
    coco_person = NormalizedDetection(
        class_id=0,
        class_name="person",
        confidence=0.95,
        bounding_box={"x1": 0.2, "y1": 0.15, "x2": 0.55, "y2": 0.85},
    )
    nov26 = Nov26SupplementDetector(FakeDetector(_nov26_dets(), sha="a" * 64))
    yoloe = PresentOnlyObjectSupplementDetector(
        FakeDetector(_yoloe_3_dets(), sha="b" * 64),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="c" * 64,
    )
    composite = CompositeSupplementalDetector((nov26, yoloe))
    full = PersonAnchoredPpeDetector(
        ppe=SupplementalPpeDetector(
            core=FakeDetector(core_dets, sha="d" * 64), supplement=composite
        ),
        persons=FakeDetector((coco_person,), sha="e" * 64),
    )

    batch = asyncio.run(full.detect(source))
    assert tuple(d for d in batch.detections if d.class_id == 0) == (coco_person,)
    assert tuple(d for d in batch.detections if 1 <= d.class_id <= 4) == core_dets[1:]
    assert [(d.class_id, d.class_name) for d in batch.detections if d.class_id >= 5] == [
        (5, "Gloves"),
        (7, "Boots"),
        (9, "Goggles"),
        (11, "Mask"),
        (13, "fullbody-Harness"),
        (14, "Lanyard-Hook"),
    ]

    # Empty tuple rejected
    with pytest.raises(ValueError, match="at least one"):
        CompositeSupplementalDetector(())

    # Core class leakage from a supplement rejected
    leaking = FakeDetector(
        (
            NormalizedDetection(
                class_id=1,
                class_name="Hardhat",
                confidence=0.9,
                bounding_box={"x1": 0.1, "y1": 0.1, "x2": 0.2, "y2": 0.2},
            ),
        ),
        sha="f" * 64,
    )
    with pytest.raises(ValueError, match="non-core"):
        asyncio.run(CompositeSupplementalDetector((leaking,)).detect(source))

    # Overlapping canonical class across two supplements rejected
    dup_mask = PresentOnlyObjectSupplementDetector(
        FakeDetector(_yoloe_3_dets()[:1], sha="9" * 64),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="c" * 64,
    )
    with pytest.raises(ValueError, match="overlapping"):
        asyncio.run(CompositeSupplementalDetector((yoloe, dup_mask)).detect(source))


def test_loader_verifies_pinned_yoloe_pt_and_npy_and_fails_closed(tmp_path: Path) -> None:
    spec_path, _pt, pe_path, pt_sha, pe_sha = _write_valid_yoloe_spec(tmp_path)
    loaded_spec = load_present_only_artifact_spec(spec_path, profile="yoloe-present-mhh-3")
    assert loaded_spec.artifact.sha256 == pt_sha
    assert loaded_spec.prompt_embedding_sha256 == pe_sha
    assert loaded_spec.artifact.class_map == _PROMPTS_3

    class _FakeYoloeRunner:
        closed = False

        @property
        def provider_metadata(self) -> ProviderModelMetadata:
            return ProviderModelMetadata.model_validate(
                {
                    "providerName": "ultralytics",
                    "providerVersion": "8.4.155",
                    "architecture": "yoloe11",
                    "variant": "s",
                    "task": "segment",
                    "classMap": {str(k): v for k, v in _PROMPTS_3},
                }
            )

        def load(self, _artifact: Any) -> None:
            return None

        def predict(self, _frame: Any) -> tuple[()]:
            return ()

        def close(self) -> None:
            self.closed = True

    det, runner, artifact, cmap = load_yoloe_present_only_detector(
        spec_path,
        runner_factory=lambda _spec: _FakeYoloeRunner(),
        profile="yoloe-present-mhh-3",
    )
    assert artifact.sha256 == pt_sha
    assert dict(cmap) == dict(_PROMPTS_3)
    runner.close()
    assert runner.closed

    # Wrong .npy SHA fails closed
    bad_sha_spec, *_ = _write_valid_yoloe_spec(tmp_path, promptEmbeddingSha256="0" * 64)
    with pytest.raises(ArtifactValidationError, match="SHA-256"):
        load_yoloe_present_only_detector(
            bad_sha_spec,
            runner_factory=lambda _spec: _FakeYoloeRunner(),
            profile="yoloe-present-mhh-3",
        )

    # Missing .npy fails closed
    missing_pe_spec, *_ = _write_valid_yoloe_spec(
        tmp_path, promptEmbeddingPath=str(tmp_path / "missing.npy")
    )
    with pytest.raises(ArtifactNotFoundError):
        load_yoloe_present_only_detector(
            missing_pe_spec,
            runner_factory=lambda _spec: _FakeYoloeRunner(),
            profile="yoloe-present-mhh-3",
        )

    # Wrong .npy shape fails closed inside runner load
    bad_pe = tmp_path / "bad-shape.npy"
    bad_pe_sha = _write_npy_f32(bad_pe, (1, 2, 512))
    bad_shape_runner = UltralyticsYoloePresentOnlyRunner(
        prompt_embedding_path=bad_pe,
        prompt_embedding_sha256=bad_pe_sha,
        prompt_names=tuple(name for _, name in _PROMPTS_3),
        model_factory=lambda _p, _names, _vals, _shape: SimpleNamespace(),
    )
    with pytest.raises(DetectorUnavailableError, match="shape"):
        bad_shape_runner.load(artifact)

    # Non-finite .npy fails closed inside runner load
    nan_pe = tmp_path / "nan.npy"
    vals = [1.0] * (3 * 512)
    vals[0] = float("nan")
    nan_pe_sha = _write_npy_f32(nan_pe, (1, 3, 512), vals)
    nan_runner = UltralyticsYoloePresentOnlyRunner(
        prompt_embedding_path=nan_pe,
        prompt_embedding_sha256=nan_pe_sha,
        prompt_names=tuple(name for _, name in _PROMPTS_3),
        model_factory=lambda _p, _names, _vals, _shape: SimpleNamespace(),
    )
    with pytest.raises(DetectorUnavailableError, match="finite"):
        nan_runner.load(artifact)

    # Pickled / object-dtype .npy fails closed inside runner load
    obj_pe = tmp_path / "object.npy"
    obj_header = b"{'descr': '|O', 'fortran_order': False, 'shape': (1, 3, 512), }\n"
    obj_raw = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(obj_header)) + obj_header + b"pickle"
    obj_pe.write_bytes(obj_raw)
    obj_runner = UltralyticsYoloePresentOnlyRunner(
        prompt_embedding_path=obj_pe,
        prompt_embedding_sha256=hashlib.sha256(obj_raw).hexdigest(),
        prompt_names=tuple(name for _, name in _PROMPTS_3),
        model_factory=lambda _p, _names, _vals, _shape: SimpleNamespace(),
    )
    with pytest.raises(DetectorUnavailableError, match="dtype"):
        obj_runner.load(artifact)

    # Wrong modelFamily (non-yoloe) fails closed
    wrong_fam_spec, *_ = _write_valid_yoloe_spec(tmp_path, modelFamily="yolo11s")
    with pytest.raises(ArtifactValidationError, match="yoloe11"):
        load_present_only_artifact_spec(wrong_fam_spec, profile="yoloe-present-mhh-3")

    # Wrong classMap count (e.g. adding class 3) fails closed
    wrong_map_spec, *_ = _write_valid_yoloe_spec(
        tmp_path,
        classMap={"0": "face mask", "1": "safety harness", "2": "carabiner", "3": "NO-Mask"},
    )
    with pytest.raises(ArtifactValidationError, match="yoloe-present-mhh-3"):
        load_present_only_artifact_spec(wrong_map_spec, profile="yoloe-present-mhh-3")


def test_manifest_runtime_profile_and_v17_preview_keep_11_13_14_object_only(tmp_path: Path) -> None:
    def make_doc(**overrides: Any) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schemaVersion": "1",
            "modelSpec": "/tmp/core-legacy5.json",
            "supplementModelSpec": "/tmp/nov26-spec.json",
            "supplementModelProfile": "nov26-12",
            "presentOnlyObjectModelSpec": "/tmp/yoloe-spec.json",
            "presentOnlyObjectModelProfile": "yoloe-present-mhh-3",
            "observationSchemaVersion": "1.1.0",
            "cameras": [
                {
                    "streamId": "cam-1",
                    "cameraId": "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeee1",
                    "cameraExternalId": "CAM-1",
                    "ppeRegionId": "11111111-1111-4111-8111-111111111111",
                    "source": {"kind": "path", "path": "/tmp/video.mp4"},
                    "live": False,
                    "outbox": "/tmp/outbox.sqlite3",
                }
            ],
        }
        doc.update(overrides)
        return doc

    ok = parse_manifest(make_doc())
    assert ok.present_only_object_model_profile == "yoloe-present-mhh-3"
    assert ok.experimental_model_profile is None

    # Standalone present-only (without nov26) also valid on 1.0.0 or 1.1.0
    ok_standalone = parse_manifest(
        make_doc(
            supplementModelSpec=None,
            supplementModelProfile=None,
            observationSchemaVersion="1.0.0",
        )
    )
    assert ok_standalone.present_only_object_model_profile == "yoloe-present-mhh-3"

    # Invalid pairings fail closed (never claim unified-15 core or v1.8 wire)
    for bad in (
        {"presentOnlyObjectModelProfile": None},
        {"presentOnlyObjectModelSpec": None},
        {"presentOnlyObjectModelSpec": "relative/yoloe.json"},
        {"experimentalModelProfile": "unified-ppe-15"},
    ):
        with pytest.raises(CameraRuntimeError, match="camera runtime manifest is invalid"):
            parse_manifest(make_doc(**bad))

    # Derived runtime capabilities truthfully separate wearable policy vs object-only preview
    caps = composed_runtime_capabilities(
        experimental_model_profile=None,
        supplement_model_profile="nov26-12",
        supplement_emit_negatives=False,
        present_only_object_model_profile="yoloe-present-mhh-3",
    )
    assert caps.core_profile == "legacy-ppe-5"
    assert caps.wearer_policy_items == ("HARD_HAT", "SAFETY_VEST")
    assert caps.object_preview_only_items == (
        "GLOVES",
        "BOOTS",
        "GOGGLES",
        "MASK",
        "FULL_BODY_HARNESS",
        "LANYARD_HOOK",
    )
    assert caps.supports_v18_mask_wire is False

    # Pipeline keeps v1.7 5-PPE ingestion strictly without Mask/Harness/Hook MISSING
    pipeline = _ppe_pipeline_for_runtime(
        experimental_model_profile=None,
        supplement_model_profile="nov26-12",
        supplement_emit_negatives=False,
        allow_mask=False,
    )
    assert pipeline.supported_items == ("HARD_HAT", "SAFETY_VEST")
    assert pipeline.allows_mask is False

    # End-to-end AnalysisFrame -> encode_analysis_frame / encode_overlay_metadata on v1.7/v2.0
    from test_policy_configuration_bundle import content as v20_content
    from test_policy_configuration_bundle import packet as v20_packet

    body = v20_content()
    body["cameraExternalId"] = "cam-01"
    body["cameraPpePolicy"] = {"mode": "EXPLICIT", "requiredPpe": ["HARD_HAT", "SAFETY_VEST"]}
    body["regions"][0]["ppePolicy"] = {
        "mode": "EXPLICIT",
        "requiredPpe": ["HARD_HAT", "SAFETY_VEST"],
    }
    body["regions"][0]["polygon"] = {
        "coordinates": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    }
    v20 = CameraPolicyConfigurationBundle.from_wire_bytes(v20_packet(body))

    source = frame().model_copy(update={"camera_external_id": "cam-01"})
    core_dets = (
        NormalizedDetection(
            class_id=1,
            class_name="Hardhat",
            confidence=0.90,
            bounding_box={"x1": 0.28, "y1": 0.16, "x2": 0.45, "y2": 0.30},
        ),
        NormalizedDetection(
            class_id=3,
            class_name="Safety Vest",
            confidence=0.91,
            bounding_box={"x1": 0.26, "y1": 0.35, "x2": 0.48, "y2": 0.62},
        ),
    )
    coco_person = NormalizedDetection(
        class_id=0,
        class_name="person",
        confidence=0.95,
        bounding_box={"x1": 0.2, "y1": 0.15, "x2": 0.55, "y2": 0.85},
    )
    composed = PersonAnchoredPpeDetector(
        ppe=SupplementalPpeDetector(
            core=FakeDetector(core_dets, sha="d" * 64),
            supplement=CompositeSupplementalDetector(
                (
                    Nov26SupplementDetector(FakeDetector(_nov26_dets(), sha="a" * 64)),
                    PresentOnlyObjectSupplementDetector(
                        FakeDetector(_yoloe_3_dets(), sha="b" * 64),
                        prompt_class_map=_PROMPTS_3,
                        prompt_embedding_sha256="c" * 64,
                    ),
                )
            ),
        ),
        persons=FakeDetector((coco_person,), sha="e" * 64),
    )
    raw_batch = asyncio.run(composed.detect(source))
    mf = Mf05Mf06Pipeline(
        tracker=IoUPersonTracker(),
        ppe=pipeline,
        zones=RestrictedZonePipeline(entry_confirmation_frames=10),
        ppe_region_id=v20.regions[0].region_id,
        schema_version="1.1.0",
        tracked_v17=True,
        tracked_wire_version="1.7.0",
    )
    obs = mf.observe_frame(raw_batch, region_configuration=v20, event_id=str(UUID(int=77)))
    assert all(
        item.ppe_item in ("HARD_HAT", "SAFETY_VEST")
        for item in obs.observations
        if getattr(item, "type", None) == "PPE"
    )

    analysis_item = AnalysisFrame(
        frame=source,
        observation=obs,
        configuration=v20,
        ppe_region_id=v20.regions[0].region_id,
        confirmed_ppe_items=frozenset(),
        raw_detections=raw_batch,
    )
    for pkt in (encode_overlay_metadata(analysis_item), encode_analysis_frame(analysis_item)):
        # Immutable v1 preview envelope keeps legacy modelFamily="yolo11s" for Backend/Web wire
        # compatibility; actual composed provenance (core + nov26 + YOLOE .pt/.npy + person) is
        # cryptographically bound in artifactId and artifactSha256 rather than modelFamily.
        assert pkt["modelObjects"]["modelFamily"] == "yolo11s"
        assert pkt["modelObjects"]["scope"] == "OBJECT_DETECTION_ONLY"
        assert pkt["modelObjects"]["experimental"] is True
        assert pkt["modelObjects"]["artifactId"] == "person-anchored-ppe"
        assert pkt["modelObjects"]["artifactSha256"] == raw_batch.model_sha256
        assert pkt["modelObjects"]["artifactSha256"] != "d" * 64
        model_names = [d["className"] for d in pkt["modelObjects"]["detections"]]
        assert "Mask" in model_names
        assert "fullbody-Harness" in model_names
        assert "Lanyard-Hook" in model_names
        assert "NO-Mask" not in model_names
        assert pkt["detections"][0]["alertState"] == "COMPLIANT"
        assert pkt["detections"][0]["confirmedMissingItems"] == []
        for det in pkt["detections"]:
            assert set(det["ppeStatus"].keys()).issubset(
                {"HARD_HAT", "SAFETY_VEST", "GLOVES", "BOOTS", "GOGGLES"}
            )

    # Provenance integrity: changing either YOLOE .pt SHA or .npy SHA changes modelObjects
    # artifactSha256 even while the legacy v1 envelope retains modelFamily == "yolo11s".
    alt_pe_composed = PersonAnchoredPpeDetector(
        ppe=SupplementalPpeDetector(
            core=FakeDetector(core_dets, sha="d" * 64),
            supplement=CompositeSupplementalDetector(
                (
                    Nov26SupplementDetector(FakeDetector(_nov26_dets(), sha="a" * 64)),
                    PresentOnlyObjectSupplementDetector(
                        FakeDetector(_yoloe_3_dets(), sha="b" * 64),
                        prompt_class_map=_PROMPTS_3,
                        prompt_embedding_sha256="8" * 64,
                    ),
                )
            ),
        ),
        persons=FakeDetector((coco_person,), sha="e" * 64),
    )
    alt_pt_composed = PersonAnchoredPpeDetector(
        ppe=SupplementalPpeDetector(
            core=FakeDetector(core_dets, sha="d" * 64),
            supplement=CompositeSupplementalDetector(
                (
                    Nov26SupplementDetector(FakeDetector(_nov26_dets(), sha="a" * 64)),
                    PresentOnlyObjectSupplementDetector(
                        FakeDetector(_yoloe_3_dets(), sha="9" * 64),
                        prompt_class_map=_PROMPTS_3,
                        prompt_embedding_sha256="c" * 64,
                    ),
                )
            ),
        ),
        persons=FakeDetector((coco_person,), sha="e" * 64),
    )
    alt_pe_batch = asyncio.run(alt_pe_composed.detect(source))
    alt_pt_batch = asyncio.run(alt_pt_composed.detect(source))
    for alt_batch in (alt_pe_batch, alt_pt_batch):
        alt_frame = AnalysisFrame(
            frame=source,
            observation=obs,
            configuration=v20,
            ppe_region_id=v20.regions[0].region_id,
            confirmed_ppe_items=frozenset(),
            raw_detections=alt_batch,
        )
        alt_pkt = encode_overlay_metadata(alt_frame)
        assert alt_pkt["modelObjects"]["modelFamily"] == "yolo11s"
        assert alt_pkt["modelObjects"]["artifactId"] == "person-anchored-ppe"
        assert alt_pkt["modelObjects"]["artifactSha256"] == alt_batch.model_sha256
        assert alt_pkt["modelObjects"]["artifactSha256"] != raw_batch.model_sha256


def test_bind_manifest_and_assemble_sessions_enable_preview_for_present_only(
    tmp_path: Path,
) -> None:
    core_spec = tmp_path / "core.json"
    yoloe_spec = tmp_path / "yoloe.json"
    vid = tmp_path / "clip.mp4"
    core_spec.write_text("{}", encoding="utf-8")
    yoloe_spec.write_text("{}", encoding="utf-8")
    vid.write_bytes(b"fake")

    manifest = parse_manifest(
        {
            "schemaVersion": "1",
            "modelSpec": str(core_spec),
            "presentOnlyObjectModelSpec": str(yoloe_spec),
            "presentOnlyObjectModelProfile": "yoloe-present-mhh-3",
            "cameras": [
                {
                    "streamId": "cam-1",
                    "cameraId": "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeee1",
                    "cameraExternalId": "CAM-1",
                    "ppeRegionId": "11111111-1111-4111-8111-111111111111",
                    "source": {"kind": "path", "path": str(vid)},
                    "live": False,
                    "outbox": str(tmp_path / "outbox.sqlite3"),
                }
            ],
        }
    )
    bound = bind_manifest(manifest, {})
    assert bound.present_only_object_model_spec == yoloe_spec

    # assemble_sessions accepts present_only_object_model_profile without nov26 or unified-15
    assert "present_only_object_model_profile" in assemble_sessions.__code__.co_varnames


def test_browser_worker_and_run_camera_runtime_preserve_and_cleanup_composed_supplements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from smartsite_ai.browser_worker_control import BrowserWorkerHostManager
    from smartsite_ai.config import Settings
    from smartsite_ai.tools import run_camera_runtime
    from smartsite_ai.tools.run_source_control import HostManifest

    # 1) BrowserWorkerHostManager preserves nov26-12 and yoloe-present-mhh-3 in derived manifest
    site_id = "77777777-7777-4777-8777-777777777777"
    cam_id = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeee2"
    ev_dir = tmp_path / "ev"
    ev_dir.mkdir()
    core_spec = tmp_path / "core.json"
    nov26_spec = tmp_path / "nov26.json"
    yoloe_spec = tmp_path / "yoloe.json"
    person_spec = tmp_path / "person.json"
    for p in (core_spec, nov26_spec, yoloe_spec, person_spec):
        p.write_text("{}", encoding="utf-8")

    runtime_manifest = tmp_path / "runtime.json"
    runtime_manifest.write_text(
        json.dumps(
            {
                "schemaVersion": "1",
                "modelSpec": str(core_spec),
                "personModelSpec": str(person_spec),
                "supplementModelSpec": str(nov26_spec),
                "supplementModelProfile": "nov26-12",
                "presentOnlyObjectModelSpec": str(yoloe_spec),
                "presentOnlyObjectModelProfile": "yoloe-present-mhh-3",
                "observationSchemaVersion": "1.1.0",
                "cameras": [
                    {
                        "streamId": "cam-tpl",
                        "cameraId": "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeee1",
                        "cameraExternalId": "CAM-TPL",
                        "ppeRegionId": "11111111-1111-4111-8111-111111111111",
                        "source": {"kind": "browser"},
                        "live": True,
                        "assignedConfiguration": True,
                        "outbox": str(tmp_path / "tpl.sqlite3"),
                        "generationCredentialFile": str(tmp_path / "tpl-cred.json"),
                        "evidenceDir": str(ev_dir),
                        "trackedV17": {
                            "siteId": site_id,
                            "profileSha256": "a" * 64,
                            "pendingSeconds": 20.0,
                            "predecessorWaitSeconds": 2.0,
                            "maxPending": 16,
                            "maxBytes": 2_000_000,
                            "wireVersion": "1.7.0",
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    profile = SimpleNamespace(
        site_id=UUID(site_id),
        runtime_manifest=runtime_manifest,
        state_directory=state_dir,
        browser_worker_preview_ports=(62041,),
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
    mgr = BrowserWorkerHostManager(
        profile=profile,  # type: ignore[arg-type]
        host=host,
        environ={
            "SMARTSITE_AI_BACKEND_INGESTION_URL": "https://api.example.test",
            "SMARTSITE_AI_BACKEND_SERVICE_TOKEN": "backend-secret-token-for-test-only",
            "SMARTSITE_AI_PREVIEW_SERVICE_TOKEN": "preview-secret-token-for-test-only",
        },
    )
    derived_bytes = mgr._derive_manifest_bytes(  # noqa: SLF001
        site_id=site_id,
        camera_id=cam_id,
        camera_external_id="CAM-DEMO",
        outbox_path=tmp_path / "child.sqlite3",
        evidence_dir=ev_dir,
        generation_file=tmp_path / "child-cred.json",
    )
    derived = parse_manifest(json.loads(derived_bytes.decode("utf-8")))
    assert derived.supplement_model_spec == str(nov26_spec)
    assert derived.supplement_model_profile == "nov26-12"
    assert derived.present_only_object_model_spec == str(yoloe_spec)
    assert derived.present_only_object_model_profile == "yoloe-present-mhh-3"
    assert derived.cameras[0].tracked_v17 is not None
    assert derived.cameras[0].tracked_v17.wire_version == "1.7.0"

    # 2) Partial-failure cleanup in run_camera_runtime closes core + nov26 + yoloe runners cleanly
    closed_order: list[str] = []

    class _TrackedYoloRunner(run_camera_runtime.UltralyticsYoloRunner):
        def __init__(self, label: str) -> None:
            super().__init__()
            self._label = label

        def close(self) -> None:
            closed_order.append(self._label)
            super().close()

    class _TrackedYoloeRunner(run_camera_runtime.UltralyticsYoloePresentOnlyRunner):
        def __init__(self) -> None:
            super().__init__(
                prompt_embedding_path=tmp_path / "pe.npy",
                prompt_embedding_sha256="c" * 64,
                prompt_names=tuple(name for _, name in _PROMPTS_3),
            )

        def close(self) -> None:
            closed_order.append("yoloe")
            super().close()

    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"fake")
    rt_manifest = tmp_path / "rt-check.json"
    rt_manifest.write_text(
        json.dumps(
            {
                "schemaVersion": "1",
                "modelSpec": str(core_spec),
                "personModelSpec": str(person_spec),
                "supplementModelSpec": str(nov26_spec),
                "supplementModelProfile": "nov26-12",
                "presentOnlyObjectModelSpec": str(yoloe_spec),
                "presentOnlyObjectModelProfile": "yoloe-present-mhh-3",
                "observationSchemaVersion": "1.1.0",
                "cameras": [
                    {
                        "streamId": "cam-1",
                        "cameraId": cam_id,
                        "cameraExternalId": "CAM-1",
                        "ppeRegionId": "11111111-1111-4111-8111-111111111111",
                        "source": {"kind": "path", "path": str(clip)},
                        "live": False,
                        "outbox": str(tmp_path / "outbox.sqlite3"),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    core_r = _TrackedYoloRunner("core")
    nov26_r = _TrackedYoloRunner("nov26")
    yoloe_r = _TrackedYoloeRunner()

    monkeypatch.setattr(
        run_camera_runtime,
        "load_yolo11_detector",
        lambda *_a, **_kw: (FakeDetector(_legacy5_dets(), sha="d" * 64), core_r, None, {}),
    )
    monkeypatch.setattr(
        run_camera_runtime,
        "load_yolo11_supplemental_detector",
        lambda *_a, **_kw: (FakeDetector(_nov26_dets(), sha="a" * 64), nov26_r, None, {}),
    )
    monkeypatch.setattr(
        run_camera_runtime,
        "load_present_only_artifact_spec",
        lambda *_a, **_kw: SimpleNamespace(
            artifact=SimpleNamespace(class_map=_PROMPTS_3),
            fall_gear_detail=True,
            paired_hook_detail=False,
            early_hook_detail=False,
            prompt_embedding_path=tmp_path / "pe.npy",
            prompt_embedding_sha256="c" * 64,
        ),
    )
    monkeypatch.setattr(
        run_camera_runtime,
        "load_yoloe_present_only_artifact",
        lambda *_a, **_kw: (FakeDetector(_yoloe_3_dets(), sha="b" * 64), yoloe_r, None, {}),
    )

    def _boom_person(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("person load failed")

    monkeypatch.setattr(run_camera_runtime, "load_yolo11_person_detector", _boom_person)

    async def _fake_preflight(*_a: Any, **_kw: Any) -> tuple[None, tuple[Any, ...]]:
        return None, ()

    monkeypatch.setattr(run_camera_runtime, "preflight_manifest", _fake_preflight)

    settings = Settings(
        _env_file=None,
        backend_ingestion_url="http://127.0.0.1:3001/api/v1/ai/observations",
        backend_service_token="test-token-123456",
    )
    with pytest.raises(RuntimeError, match="person load failed"):
        asyncio.run(
            run_camera_runtime._run_manifest_report(  # noqa: SLF001
                rt_manifest, settings=settings, check_only=True
            )
        )
    assert closed_order == ["yoloe", "nov26", "core"]


def test_run_camera_runtime_reads_present_only_spec_once_without_toctou(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression test: runner and PresentOnlyObjectSupplementDetector must share one spec read."""
    from smartsite_ai.config import Settings
    from smartsite_ai.inference import loading as inference_loading
    from smartsite_ai.tools import run_camera_runtime

    spec_path, _weights, _pe_path, _pt_sha, pe_sha_v1 = _write_valid_yoloe_spec(tmp_path)
    core_spec = tmp_path / "core.json"
    core_spec.write_text("{}", encoding="utf-8")
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"fake")
    rt_manifest = tmp_path / "rt-toctou.json"
    rt_manifest.write_text(
        json.dumps(
            {
                "schemaVersion": "1",
                "modelSpec": str(core_spec),
                "presentOnlyObjectModelSpec": str(spec_path),
                "presentOnlyObjectModelProfile": "yoloe-present-mhh-3",
                "cameras": [
                    {
                        "streamId": "cam-1",
                        "cameraId": "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeee2",
                        "cameraExternalId": "CAM-1",
                        "ppeRegionId": "11111111-1111-4111-8111-111111111111",
                        "source": {"kind": "path", "path": str(clip)},
                        "live": False,
                        "outbox": str(tmp_path / "outbox.sqlite3"),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    spec_read_count = 0
    original_load_spec = inference_loading.load_present_only_artifact_spec

    def _counting_load_spec(
        path: Path, *, profile: Any = "yoloe-present-mhh-3"
    ) -> inference_loading.PresentOnlyArtifactSpec:
        nonlocal spec_read_count
        spec_read_count += 1
        result = original_load_spec(path, profile=profile)
        # Simulate an attacker / concurrent writer mutating the spec JSON right after read #1.
        mutated = json.loads(path.read_text(encoding="utf-8"))
        mutated["promptEmbeddingSha256"] = "0" * 64
        mutated["classMap"] = {"0": "mutated-mask", "1": "mutated-harness", "2": "mutated-hook"}
        path.write_text(json.dumps(mutated), encoding="utf-8")
        return result

    monkeypatch.setattr(inference_loading, "load_present_only_artifact_spec", _counting_load_spec)
    monkeypatch.setattr(run_camera_runtime, "load_present_only_artifact_spec", _counting_load_spec)

    captured_runner_init: dict[str, Any] = {}
    captured_wrapper_init: dict[str, Any] = {}
    original_wrapper_cls = run_camera_runtime.PresentOnlyObjectSupplementDetector

    class _SpyYoloeRunner(run_camera_runtime.UltralyticsYoloePresentOnlyRunner):
        def __init__(self, **kwargs: Any) -> None:
            captured_runner_init.update(kwargs)
            super().__init__(
                **kwargs,
                model_factory=lambda _p, names, _vals, _shape: SimpleNamespace(
                    task="segment",
                    names=dict(enumerate(names)),
                    model=SimpleNamespace(yaml={"scale": "s", "yaml_file": "yoloe-11s-seg.yaml"}),
                    predict=lambda **_kw: (),
                ),
                image_factory=lambda _frame: None,
                provider_version_factory=lambda: "8.4.155",
            )

    class _SpyWrapper(original_wrapper_cls):
        def __init__(self, detector: Any, **kwargs: Any) -> None:
            captured_wrapper_init.update(kwargs)
            super().__init__(detector, **kwargs)

    class _FakeCoreRunner(run_camera_runtime.UltralyticsYoloRunner):
        pass

    monkeypatch.setattr(run_camera_runtime, "UltralyticsYoloePresentOnlyRunner", _SpyYoloeRunner)
    monkeypatch.setattr(run_camera_runtime, "PresentOnlyObjectSupplementDetector", _SpyWrapper)
    monkeypatch.setattr(
        run_camera_runtime,
        "load_yolo11_detector",
        lambda *_a, **_kw: (
            FakeDetector(_legacy5_dets(), sha="d" * 64),
            _FakeCoreRunner(),
            None,
            {},
        ),
    )

    async def _fake_preflight(*_a: Any, **_kw: Any) -> tuple[None, tuple[Any, ...]]:
        return None, ()

    monkeypatch.setattr(run_camera_runtime, "preflight_manifest", _fake_preflight)

    settings = Settings(
        _env_file=None,
        backend_ingestion_url="http://127.0.0.1:3001/api/v1/ai/observations",
        backend_service_token="test-token-123456",
    )
    report = asyncio.run(
        run_camera_runtime._run_manifest_report(  # noqa: SLF001
            rt_manifest, settings=settings, check_only=True
        )
    )
    assert report.cameras[0].status == "configuration_checked"
    assert spec_read_count == 1
    assert captured_runner_init["prompt_embedding_sha256"] == pe_sha_v1
    assert captured_wrapper_init["prompt_embedding_sha256"] == pe_sha_v1
    assert captured_runner_init["prompt_names"] == tuple(
        name for _, name in captured_wrapper_init["prompt_class_map"]
    )
    assert captured_wrapper_init["prompt_class_map"] == _PROMPTS_3


def test_prompt_embedding_verification_hardening_parity_in_loading_and_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-1 regressions: parent link/junction, broken leaf link, bounded read, compare_digest."""
    import hmac
    import subprocess
    import sys

    from smartsite_ai.inference import loading as inference_loading
    from smartsite_ai.inference import ultralytics_runner

    max_bytes = 1_048_576
    real_dir = tmp_path / "real-dir"
    real_dir.mkdir()
    pe_file = real_dir / "prompts.npy"
    pe_sha = _write_npy_f32(pe_file, (1, 3, 512))

    # 1) Parent directory junction / symlink rejected in BOTH loading and runner
    linked_parent = tmp_path / "linked-parent"
    created_real_parent_link = False
    if sys.platform == "win32":
        completed = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(linked_parent), str(real_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        created_real_parent_link = completed.returncode == 0 and linked_parent.exists()
    else:
        try:
            linked_parent.symlink_to(real_dir, target_is_directory=True)
            created_real_parent_link = True
        except OSError:
            created_real_parent_link = False

    try:
        assert created_real_parent_link, "test environment must create parent junction/symlink"
        via_link = linked_parent / "prompts.npy"
        with pytest.raises(ArtifactValidationError, match="symlink, junction, or reparse") as exc:
            inference_loading._verify_prompt_embedding_file(via_link, pe_sha)  # noqa: SLF001
        assert type(exc.value) is ArtifactValidationError
        with pytest.raises(DetectorUnavailableError, match="symlink, junction, or reparse"):
            ultralytics_runner._read_verified_prompt_embedding_npy(  # noqa: SLF001
                via_link, expected_sha256=pe_sha, expected_prompt_count=3
            )
    finally:
        if created_real_parent_link and linked_parent.exists():
            if sys.platform == "win32":
                linked_parent.rmdir()
            else:
                linked_parent.unlink()

    # 2) Broken leaf symlink fails with ArtifactValidationError (NEVER ArtifactNotFoundError)
    #    in loading and DetectorUnavailableError ("symlink, junction, or reparse") in runner.
    missing_target = tmp_path / "does-not-exist.npy"
    broken_link = tmp_path / "broken-leaf.npy"
    try:
        broken_link.symlink_to(missing_target)
        created_broken_symlink = True
    except OSError:
        created_broken_symlink = False

    if created_broken_symlink:
        with pytest.raises(ArtifactValidationError, match="symlink, junction, or reparse") as exc:
            inference_loading._verify_prompt_embedding_file(broken_link, pe_sha)  # noqa: SLF001
        assert not isinstance(exc.value, ArtifactNotFoundError)
        with pytest.raises(DetectorUnavailableError, match="symlink, junction, or reparse"):
            ultralytics_runner._read_verified_prompt_embedding_npy(  # noqa: SLF001
                broken_link, expected_sha256=pe_sha, expected_prompt_count=3
            )
    else:
        # Fallback if OS privilege blocks file symlinks: simulate broken leaf link via lstat.
        orig_is_symlink = Path.is_symlink
        orig_lstat = Path.lstat

        def _fake_is_symlink(self: Path) -> bool:
            if self == broken_link:
                return True
            return orig_is_symlink(self)

        def _fake_lstat(self: Path) -> Any:
            if self == broken_link:
                return SimpleNamespace(st_file_attributes=0)
            return orig_lstat(self)

        with monkeypatch.context() as mp:
            mp.setattr(Path, "is_symlink", _fake_is_symlink)
            mp.setattr(Path, "lstat", _fake_lstat)
            with pytest.raises(
                ArtifactValidationError, match="symlink, junction, or reparse"
            ) as exc:
                inference_loading._verify_prompt_embedding_file(broken_link, pe_sha)  # noqa: SLF001
            assert not isinstance(exc.value, ArtifactNotFoundError)
            with pytest.raises(DetectorUnavailableError, match="symlink, junction, or reparse"):
                ultralytics_runner._read_verified_prompt_embedding_npy(  # noqa: SLF001
                    broken_link, expected_sha256=pe_sha, expected_prompt_count=3
                )

    # 3) Bounded read (max + 1) without unbounded read_bytes() or stat()-only trust
    oversized = real_dir / "oversized.npy"
    oversized.write_bytes(b"\x00" * (max_bytes + 64))
    oversized_sha = hashlib.sha256(oversized.read_bytes()).hexdigest()

    read_limits: list[int | None] = []
    orig_open = Path.open

    class _TrackingReader:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def read(self, size: int = -1) -> bytes:
            read_limits.append(size)
            return self._inner.read(size)

        def __enter__(self) -> _TrackingReader:
            return self

        def __exit__(self, *args: Any) -> Any:
            return self._inner.__exit__(*args)

    def _tracking_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        fh = orig_open(self, *args, **kwargs)
        if self.name in {"oversized.npy", "prompts.npy"}:
            return _TrackingReader(fh)
        return fh

    with monkeypatch.context() as mp:
        mp.setattr(Path, "open", _tracking_open)
        mp.setattr(
            Path,
            "read_bytes",
            lambda _self: (_ for _ in ()).throw(AssertionError("unbounded read_bytes forbidden")),
        )
        with pytest.raises(ArtifactValidationError, match="1 MiB"):
            inference_loading._verify_prompt_embedding_file(oversized, oversized_sha)  # noqa: SLF001
        with pytest.raises(DetectorUnavailableError, match="1 MiB"):
            ultralytics_runner._read_verified_prompt_embedding_npy(  # noqa: SLF001
                oversized, expected_sha256=oversized_sha, expected_prompt_count=3
            )
    assert read_limits == [max_bytes + 1, max_bytes + 1]

    # 4) Constant-time hmac.compare_digest used in BOTH loading and runner
    compare_calls: list[tuple[str, str]] = []
    orig_compare = hmac.compare_digest

    def _spy_compare(a: Any, b: Any) -> bool:
        compare_calls.append((str(a), str(b)))
        return orig_compare(a, b)

    with monkeypatch.context() as mp:
        mp.setattr(hmac, "compare_digest", _spy_compare)
        inference_loading._verify_prompt_embedding_file(pe_file, pe_sha)  # noqa: SLF001
        values, shape = ultralytics_runner._read_verified_prompt_embedding_npy(  # noqa: SLF001
            pe_file, expected_sha256=pe_sha, expected_prompt_count=3
        )
    assert shape == (1, 3, 512)
    assert len(values) == 3 * 512
    assert compare_calls == [(pe_sha, pe_sha), (pe_sha, pe_sha)]


def test_fall_gear_detail_requires_explicit_boolean(tmp_path: Path) -> None:
    for enabled, paired in [(False, True), (True, 1), (True, "true")]:
        path, *_ = _write_valid_yoloe_spec(
            tmp_path, fallGearDetail=enabled, pairedHookDetail=paired
        )
        with pytest.raises(ArtifactValidationError):
            load_present_only_artifact_spec(path)
    path, *_ = _write_valid_yoloe_spec(tmp_path, fallGearDetail=True, pairedHookDetail=True)
    assert load_present_only_artifact_spec(path).paired_hook_detail is True
    path, *_ = _write_valid_yoloe_spec(tmp_path)
    assert load_present_only_artifact_spec(path).fall_gear_detail is False
    path, *_ = _write_valid_yoloe_spec(tmp_path, fallGearDetail=True)
    assert load_present_only_artifact_spec(path).fall_gear_detail is True
    for invalid in ("true", 1, None):
        path, *_ = _write_valid_yoloe_spec(tmp_path, fallGearDetail=invalid)
        with pytest.raises(ArtifactValidationError):
            load_present_only_artifact_spec(path)


def test_early_hook_detail_is_opt_in_and_requires_paired_verification(tmp_path: Path) -> None:
    for paired, early in [(False, True), (True, 1), (True, "true")]:
        path, *_ = _write_valid_yoloe_spec(
            tmp_path, fallGearDetail=True, pairedHookDetail=paired, earlyHookDetail=early
        )
        with pytest.raises(ArtifactValidationError):
            load_present_only_artifact_spec(path)
    for early in [False, True]:
        path, *_ = _write_valid_yoloe_spec(
            tmp_path,
            fallGearDetail=True,
            pairedHookDetail=True,
            **({"earlyHookDetail": True} if early else {}),
        )
        assert load_present_only_artifact_spec(path).early_hook_detail is early
