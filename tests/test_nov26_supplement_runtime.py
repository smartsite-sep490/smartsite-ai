"""Opt-in Nov 2026 12-class supplemental runtime adapter, loader, manifest, and pipeline tests.

Verifies:
- Default runtime stays untouched (supplement OFF by default).
- Nov26SupplementDetector maps 12-class Nov 2026 labels -> canonical unified-15 non-core IDs,
  excludes forklift(10) and core classes (0,2,5,6,11), and NEVER claims Mask/Harness/Hook.
- Core Person / Hardhat / Safety Vest detections survive byte-for-byte via SupplementalPpeDetector
  and outer PersonAnchoredPpeDetector.
- emit_negatives defaults to False (visible Gloves/Boots/Goggles only -> zero false missing alerts);
  explicit emit_negatives=True maps NO-Gloves/NO-Boots/NO-Goggles while never inferring MISSING
  from absence or partial-body occlusion.
- Runtime manifest & preflight expose ONLY supported policy families (never Mask/Harness/Hook,
  and never GLOVES/BOOTS/GOGGLES policy when emit_negatives=False).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import pytest
from test_configuration_bundle_store import bundle as make_v1_bundle
from test_person_anchored_detector import FakeDetector, frame

from smartsite_ai.domain.regions import CameraRegionConfiguration
from smartsite_ai.inference.loading import (
    ArtifactValidationError,
    ProviderModelMetadata,
    load_supplemental_artifact_spec,
    load_yolo11_supplemental_detector,
)
from smartsite_ai.inference.models import NormalizedDetection
from smartsite_ai.inference.person_anchored import (
    Nov26SupplementDetector,
    PersonAnchoredPpeDetector,
    SupplementalPpeDetector,
)
from smartsite_ai.inference.ppe_profiles import LEGACY_PPE_5_PROFILE, NOV26_12_CLASS_MAP
from smartsite_ai.pipelines.mf05_mf06 import Mf05Mf06Pipeline
from smartsite_ai.pipelines.ppe import PpePipeline
from smartsite_ai.pipelines.zones import RestrictedZonePipeline
from smartsite_ai.runtime.assembly import preflight_manifest
from smartsite_ai.runtime.manifest import CameraRuntimeError, parse_manifest
from smartsite_ai.tracking.iou_tracker import IoUPersonTracker


def _nov26_all_detections() -> tuple[NormalizedDetection, ...]:
    return tuple(
        NormalizedDetection(
            class_id=cid,
            class_name=name,
            confidence=0.85,
            bounding_box={"x1": 0.2, "y1": 0.25, "x2": 0.45, "y2": 0.75},
        )
        for cid, name in NOV26_12_CLASS_MAP
    )


def _legacy5_core_detections() -> tuple[NormalizedDetection, ...]:
    return tuple(
        NormalizedDetection(
            class_id=cid,
            class_name=name,
            confidence=0.77,
            bounding_box={"x1": 0.15, "y1": 0.15, "x2": 0.50, "y2": 0.85},
        )
        for cid, name in LEGACY_PPE_5_PROFILE.class_map
    )


def test_nov26_adapter_preserves_core_excludes_forklift_and_defaults_to_present_only() -> None:
    source = frame()
    core_dets = _legacy5_core_detections()
    raw_nov26 = FakeDetector(_nov26_all_detections(), sha="d" * 64)

    # Default emit_negatives=False: visible Gloves/Boots/Goggles only (no NO-*, forklift, or core)
    present_adapter = Nov26SupplementDetector(raw_nov26)
    present_batch = asyncio.run(present_adapter.detect(source))
    assert [(d.class_id, d.class_name) for d in present_batch.detections] == [
        (5, "Gloves"),
        (7, "Boots"),
        (9, "Goggles"),
    ]
    assert present_batch.model_artifact_id == "nov26-supplement"

    # Composed with SupplementalPpeDetector + PersonAnchoredPpeDetector: core Person/Hat/Vest exact!
    coco_person = NormalizedDetection(
        class_id=0,
        class_name="person",
        confidence=0.95,
        bounding_box={"x1": 0.15, "y1": 0.15, "x2": 0.50, "y2": 0.85},
    )
    composed_present = asyncio.run(
        PersonAnchoredPpeDetector(
            ppe=SupplementalPpeDetector(core=FakeDetector(core_dets), supplement=present_adapter),
            persons=FakeDetector((coco_person,), sha="e" * 64),
        ).detect(source)
    )
    assert tuple(d for d in composed_present.detections if d.class_id == 0) == (coco_person,)
    assert tuple(d for d in composed_present.detections if 1 <= d.class_id <= 4) == core_dets[1:]
    assert [(d.class_id, d.class_name) for d in composed_present.detections if d.class_id >= 5] == [
        (5, "Gloves"),
        (7, "Boots"),
        (9, "Goggles"),
    ]

    # Explicit emit_negatives=True adds NO-Gloves(6), NO-Boots(8), NO-Goggles(10) only; still
    # excludes forklift(10), core(0,2,5,6,11), and NEVER emits Mask/Harness/Hook(11..14).
    neg_adapter = Nov26SupplementDetector(raw_nov26, emit_negatives=True)
    neg_batch = asyncio.run(neg_adapter.detect(source))
    assert [(d.class_id, d.class_name) for d in neg_batch.detections] == [
        (5, "Gloves"),
        (6, "NO-Gloves"),
        (7, "Boots"),
        (8, "NO-Boots"),
        (9, "Goggles"),
        (10, "NO-Goggles"),
    ]
    assert neg_batch.model_sha256 != present_batch.model_sha256
    assert all(d.class_id <= 10 for d in neg_batch.detections)


def test_nov26_adapter_rejects_taxonomy_drift_and_non_bool_flag() -> None:
    with pytest.raises(ValueError, match="boolean"):
        Nov26SupplementDetector(FakeDetector(()), emit_negatives="yes")  # type: ignore[arg-type]

    drifted = NormalizedDetection(
        class_id=7,
        class_name="NO-Goggles",  # nov26 expects singular "no_goggle"
        confidence=0.8,
        bounding_box={"x1": 0.2, "y1": 0.2, "x2": 0.4, "y2": 0.4},
    )
    with pytest.raises(ValueError, match="nov26-12"):
        asyncio.run(Nov26SupplementDetector(FakeDetector((drifted,))).detect(frame()))


def test_nov26_negative_output_and_partial_body_observability_never_infer_missing() -> None:
    region_id = "11111111-1111-4111-8111-111111111111"
    cfg = CameraRegionConfiguration.from_wire_bytes(
        json.dumps(
            {
                "schemaVersion": "1.0.0",
                "configurationVersion": 1,
                "cameraExternalId": "cam-01",
                "regions": [
                    {
                        "regionId": region_id,
                        "geometryVersion": 1,
                        "coordinateSpace": "NORMALIZED_0_1",
                        "polygon": {
                            "coordinates": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
                        },
                    }
                ],
            }
        ).encode("utf-8")
    )
    source = frame().model_copy(update={"camera_external_id": "cam-01"})

    # Partial body (person touches frame edge / no Gloves/Boots/Goggles detections at all):
    # even with emit_negatives=True, absence MUST remain UNKNOWN (zero fabricated MISSING!).
    partial_person = NormalizedDetection(
        class_id=0,
        class_name="Person",
        confidence=0.92,
        bounding_box={"x1": 0.0, "y1": 0.3, "x2": 0.4, "y2": 1.0},
    )
    ppe_pipe = PpePipeline.for_supplemental_profile("nov26-12", emit_negatives=True)
    assert ppe_pipe.supported_items == ("HARD_HAT", "SAFETY_VEST", "GLOVES", "BOOTS", "GOGGLES")
    assert not ppe_pipe.allows_mask
    assert not ppe_pipe.regional_presence_enabled

    pipeline = Mf05Mf06Pipeline(
        tracker=IoUPersonTracker(),
        ppe=ppe_pipe,
        zones=RestrictedZonePipeline(),
        ppe_region_id=region_id,
        schema_version="1.1.0",
    )
    empty_supplement = asyncio.run(
        SupplementalPpeDetector(
            core=FakeDetector((partial_person,)),
            supplement=Nov26SupplementDetector(FakeDetector(()), emit_negatives=True),
        ).detect(source)
    )
    ev = pipeline.process(empty_supplement, region_configuration=cfg, event_id=str(UUID(int=1)))
    assert ev is not None
    assert [o for o in ev.observations if o.type == "PPE"] == []

    # Present-only profile only advertises core policy items (never GLOVES/BOOTS/GOGGLES missing!)
    present_only_pipe = PpePipeline.for_supplemental_profile("nov26-12", emit_negatives=False)
    assert present_only_pipe.supported_items == ("HARD_HAT", "SAFETY_VEST")


def test_loader_verifies_exact_nov26_12_taxonomy_and_provider_metadata(tmp_path: Path) -> None:
    weights = tmp_path / "nov26-best.pt"
    weights.write_bytes(b"synthetic-nov26-weights")
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    spec_path = tmp_path / "nov26-spec.json"
    doc = {
        "artifactId": "nov26-balance-only-12class",
        "version": "v1",
        "modelFamily": "yolo11s",
        "artifactPath": str(weights),
        "sha256": digest,
        "sourceUrl": "https://github.com/ultralytics/assets",
        "license": "AGPL-3.0 artifact; CC-BY-4.0 data",
        "classMap": {str(k): v for k, v in NOV26_12_CLASS_MAP},
        "confidenceThreshold": 0.25,
        "iouThreshold": 0.7,
        "imageSize": [640, 640],
        "device": "cpu",
    }
    spec_path.write_text(json.dumps(doc), encoding="utf-8")

    spec = load_supplemental_artifact_spec(spec_path, profile="nov26-12")
    assert spec.class_map == NOV26_12_CLASS_MAP

    class _FakeRunner:
        closed = False

        @property
        def provider_metadata(self) -> ProviderModelMetadata:
            return ProviderModelMetadata.model_validate(
                {
                    "providerName": "ultralytics",
                    "providerVersion": "8.4.0",
                    "architecture": "yolo11",
                    "variant": "s",
                    "task": "detect",
                    "classMap": {str(k): v for k, v in NOV26_12_CLASS_MAP},
                }
            )

        def load(self, _artifact: Any) -> None:
            return None

        def predict(self, _frame: Any) -> tuple[()]:
            return ()

        def close(self) -> None:
            self.closed = True

    det, runner, artifact, class_map = load_yolo11_supplemental_detector(
        spec_path, runner_factory=_FakeRunner, profile="nov26-12"
    )
    assert artifact.sha256 == digest
    assert dict(class_map) == dict(NOV26_12_CLASS_MAP)
    runner.close()

    # Wrong taxonomy must fail closed
    bad_spec = tmp_path / "bad-nov26.json"
    bad_doc = {**doc, "classMap": {**doc["classMap"], "11": "Mask"}}
    bad_spec.write_text(json.dumps(bad_doc), encoding="utf-8")
    with pytest.raises(ArtifactValidationError, match="nov26-12"):
        load_supplemental_artifact_spec(bad_spec, profile="nov26-12")


def test_manifest_and_preflight_expose_only_actual_nov26_capabilities(tmp_path: Path) -> None:
    def make_doc(**overrides: Any) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schemaVersion": "1",
            "modelSpec": "/tmp/core-legacy5.json",
            "supplementModelSpec": "/tmp/nov26-spec.json",
            "supplementModelProfile": "nov26-12",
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
    assert ok.supplement_model_profile == "nov26-12"
    assert ok.supplement_emit_negatives is False

    ok_neg = parse_manifest(make_doc(supplementEmitNegatives=True))
    assert ok_neg.supplement_emit_negatives is True

    # Invalid pairings must fail closed
    for bad_overrides in (
        {"supplementModelProfile": None},
        {"supplementModelSpec": None},
        {
            "supplementModelSpec": None,
            "supplementModelProfile": None,
            "supplementEmitNegatives": True,
        },
        {"experimentalModelProfile": "unified-ppe-15"},
        {"observationSchemaVersion": "1.0.0"},
    ):
        with pytest.raises(CameraRuntimeError, match="camera runtime manifest is invalid"):
            parse_manifest(make_doc(**bad_overrides))

    # Preflight: emit_negatives=False rejects GLOVES policy; emit_negatives=True accepts GLOVES.
    async def check_preflight(emit_negatives: bool, ppe_item: str) -> bool:
        from smartsite_ai.integrations.backend_configuration_client import ConfigurationBundleResult

        current = make_v1_bundle(ppe=ppe_item)

        class _Client:
            async def fetch_bundle(self, *_a: Any, **_kw: Any) -> ConfigurationBundleResult:
                return ConfigurationBundleResult(bundle=current, etag='"v1"')

            async def aclose(self) -> None:
                return None

        cam = SimpleNamespace(
            stream_id="cam-1",
            camera_external_id=current.camera_external_id,
            entry=SimpleNamespace(
                camera_id=UUID(current.camera_id),
                ppe_region_id=UUID(current.regions[0].region_id),
                generation_credential_file=None,
                assigned_configuration=False,
                source=SimpleNamespace(kind="path"),
                tracked_v17=None,
                partitioned_frame_delivery=True,
            ),
        )
        bound = SimpleNamespace(
            cameras=(cam,),
            manifest=SimpleNamespace(
                experimental_model_profile=None,
                supplement_model_profile="nov26-12",
                supplement_emit_negatives=emit_negatives,
                poll_interval_seconds=2.0,
                stale_after_seconds=10.0,
            ),
        )
        failure, plans = await preflight_manifest(
            bound,  # type: ignore[arg-type]
            configuration_client_factory=lambda: _Client(),  # type: ignore[arg-type]
        )
        return failure is None and len(plans) == 1

    assert asyncio.run(check_preflight(False, "HARD_HAT")) is True
    assert asyncio.run(check_preflight(False, "GLOVES")) is False
    assert asyncio.run(check_preflight(True, "GLOVES")) is True


def test_nov26_supplement_keeps_v17_and_preserves_mf06_restricted_zone_flow() -> None:
    """Supplemental Gloves/Boots/Goggles stays on v1.7 + v2.0 so MF06 Zones keep working."""
    from test_policy_configuration_bundle import content as v20_content
    from test_policy_configuration_bundle import packet as v20_packet

    from smartsite_ai.domain.policy_configuration_bundle import CameraPolicyConfigurationBundle
    from smartsite_ai.domain.tracked_observations import TrackedZoneEntryObservation

    body = v20_content()
    body["cameraExternalId"] = "cam-01"
    body["cameraPpePolicy"] = {"mode": "EXPLICIT", "requiredPpe": ["HARD_HAT", "GLOVES"]}
    body["regions"][0]["ppePolicy"] = {"mode": "EXPLICIT", "requiredPpe": ["HARD_HAT", "GLOVES"]}
    body["regions"][0]["polygon"] = {
        "coordinates": [[0.1, 0.1], [0.6, 0.1], [0.6, 0.9], [0.1, 0.9]]
    }
    v20 = CameraPolicyConfigurationBundle.from_wire_bytes(v20_packet(body))

    pipeline = Mf05Mf06Pipeline(
        tracker=IoUPersonTracker(),
        ppe=PpePipeline.for_supplemental_profile("nov26-12", emit_negatives=True),
        zones=RestrictedZonePipeline(),
        ppe_region_id=v20.regions[0].region_id,
        schema_version="1.1.0",
        tracked_v17=True,
        tracked_wire_version="1.7.0",
    )
    f1 = frame().model_copy(update={"camera_external_id": "cam-01", "sequence_number": 1})
    f2 = f1.model_copy(
        update={
            "sequence_number": 2,
            "captured_at": datetime(2026, 12, 1, 12, 0, 1, tzinfo=UTC),
        }
    )
    f3 = f1.model_copy(
        update={
            "sequence_number": 3,
            "captured_at": datetime(2026, 12, 1, 12, 0, 2, tzinfo=UTC),
        }
    )
    f4 = f1.model_copy(
        update={
            "sequence_number": 4,
            "captured_at": datetime(2026, 12, 1, 12, 0, 3, tzinfo=UTC),
        }
    )
    # Frame 1: outside zone (bottom-center x=0.62); Frames 2-4: step inside zone (x=0.58, IoU=0.67
    # so IoU track continues across the boundary and meets 3-frame zone confirmation!).
    outside_p = NormalizedDetection(
        class_id=0,
        class_name="Person",
        confidence=0.9,
        bounding_box={"x1": 0.52, "y1": 0.2, "x2": 0.72, "y2": 0.8},
    )
    inside_p = NormalizedDetection(
        class_id=0,
        class_name="Person",
        confidence=0.9,
        bounding_box={"x1": 0.48, "y1": 0.2, "x2": 0.68, "y2": 0.8},
    )
    gloves_nov26 = NormalizedDetection(
        class_id=1,
        class_name="gloves",
        confidence=0.88,
        bounding_box={"x1": 0.52, "y1": 0.45, "x2": 0.62, "y2": 0.60},
    )
    b1 = asyncio.run(
        SupplementalPpeDetector(
            core=FakeDetector((outside_p,)),
            supplement=Nov26SupplementDetector(FakeDetector(()), emit_negatives=True),
        ).detect(f1)
    )
    inside_batches = [
        asyncio.run(
            SupplementalPpeDetector(
                core=FakeDetector((inside_p,)),
                supplement=Nov26SupplementDetector(
                    FakeDetector((gloves_nov26,)), emit_negatives=True
                ),
            ).detect(f)
        )
        for f in (f2, f3, f4)
    ]
    obs1 = pipeline.observe_frame(b1, region_configuration=v20, event_id=str(UUID(int=10)))
    obs_list = [
        pipeline.observe_frame(b, region_configuration=v20, event_id=str(UUID(int=11 + i)))
        for i, b in enumerate(inside_batches)
    ]
    assert obs1.tracked_wire_version == "1.7.0"
    assert all(obs.tracked_wire_version == "1.7.0" for obs in obs_list)
    assert any(
        o.type == "PPE" and o.ppe_item == "GLOVES" and o.status == "PRESENT"
        for o in obs_list[-1].observations
    )
    assert any(isinstance(o, TrackedZoneEntryObservation) for o in obs_list[-1].observations)
