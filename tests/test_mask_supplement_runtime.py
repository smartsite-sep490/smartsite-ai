"""TDD tests for opt-in Mask/NO-Mask AI supplement path (classes 11 and 12 only).

Proves strict guardrails:
- Default v1.7 / v2.0 behavior stays disabled and unchanged (allow_mask=False).
- Unified15MaskOnlySupplementDetector forwards strictly canonical classes 11 (Mask)
  and 12 (NO-Mask), dropping all 0..10 and 13..14 detections so baseline 5 PPE families
  (HARD_HAT, SAFETY_VEST, GLOVES, BOOTS, GOGGLES) are untouched.
- PresentOnlyObjectSupplementDetector(include_mask=False) suppresses duplicate class 11
  when the explicit Mask+NO-Mask supplement owns class 11, while preserving Harness (13)
  and Hook (14) strictly as PRESENT_ONLY preview objects.
- PpePipeline.for_supplemental_profile("nov26-12", emit_negatives=True, allow_mask=True)
  requires explicit Mask/NO-Mask detections on a clear single track and keeps absent or
  occluded faces and ambiguous overlaps as UNKNOWN (never inferred MISSING).
- Manifest, preflight, assembly, runtime loader/cleanup, and v1.8+v2.1 wire encoding fail
  closed on invalid pairings and preserve 250ms detect-ahead freshness default.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest
from test_demo_composed_supplements import (
    _PROMPTS_3,
    _legacy5_dets,
    _nov26_dets,
    _write_valid_yoloe_spec,
    _yoloe_3_dets,
)
from test_mask_v18_producer_wiring import (
    CAMERA_EXT,
    CAMERA_ID,
    PROFILE_SHA,
    REGION_ONE,
    SITE_ID,
    _batch,
    _credential,
    _det,
    _frame,
    _make_v21_bundle,
    _v18_schema_validator,
)
from test_person_anchored_detector import FakeDetector, frame
from test_policy_configuration_bundle import content as v20_content
from test_policy_configuration_bundle import packet as v20_packet

from smartsite_ai.config import Settings
from smartsite_ai.core.region_configuration_store import RegionConfigurationStore
from smartsite_ai.domain.mask_policy_configuration_bundle import MASK_POLICY_PPE_ITEMS
from smartsite_ai.domain.policy_configuration_bundle import CameraPolicyConfigurationBundle
from smartsite_ai.domain.tracked_observations import (
    MaskTrackedObservationEvent,
    RegionalSupplementalPpeObservation,
)
from smartsite_ai.inference.artifacts import ArtifactValidationError
from smartsite_ai.inference.loading import (
    ProviderModelMetadata,
    load_mask_supplement_artifact_spec,
    load_yolo11_mask_supplement_detector,
)
from smartsite_ai.inference.models import NormalizedDetection
from smartsite_ai.inference.person_anchored import (
    CompositeSupplementalDetector,
    Nov26SupplementDetector,
    PersonAnchoredPpeDetector,
    PresentOnlyObjectSupplementDetector,
    SupplementalPpeDetector,
    Unified15MaskOnlySupplementDetector,
)
from smartsite_ai.inference.ppe_profiles import (
    LEGACY_PPE_5_PROFILE,
    MASK_ONLY_SUPPLEMENT_CLASSES,
    NOV26_12_CLASS_MAP,
    UNIFIED_PPE_15_PROFILE,
    composed_runtime_capabilities,
)
from smartsite_ai.inference.yolo import DetectorUnavailableError
from smartsite_ai.ingestion.config import StreamConfig
from smartsite_ai.integrations.backend_configuration_client import ConfigurationBundleResult
from smartsite_ai.pipelines.analysis_frame import AnalysisFrame
from smartsite_ai.pipelines.ppe import PpePipeline
from smartsite_ai.pipelines.tracked_frame_encoder import encode_complete_tracked_frame
from smartsite_ai.processing_worker import _DEFAULT_DETECT_AHEAD_MAX_AGE_SECONDS
from smartsite_ai.runtime.analysis_preview import encode_analysis_frame, encode_overlay_metadata
from smartsite_ai.runtime.assembly import (
    _ppe_pipeline_for_runtime,
    assemble_sessions,
    preflight_manifest,
)
from smartsite_ai.runtime.manifest import CameraRuntimeError, bind_manifest, parse_manifest
from smartsite_ai.tools import run_camera_runtime
from smartsite_ai.tracking.iou_tracker import IoUPersonTracker


def _unified15_all_detections() -> tuple[NormalizedDetection, ...]:
    return tuple(
        NormalizedDetection(
            class_id=cid,
            class_name=name,
            confidence=0.83,
            bounding_box={"x1": 0.25, "y1": 0.22, "x2": 0.45, "y2": 0.45},
        )
        for cid, name in UNIFIED_PPE_15_PROFILE.class_map
    )


def _write_mask_spec(tmp_path: Path, **overrides: Any) -> tuple[Path, Path, str]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    weights = tmp_path / "mask-candidate-unqualified.pt"
    weights.write_bytes(b"synthetic-mask-weights")
    sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    doc: dict[str, Any] = {
        "artifactId": "mask-supplement-synthetic-test",
        "version": "v1",
        "modelFamily": "yolo11s",
        "artifactPath": str(weights),
        "sha256": sha,
        "sourceUrl": "https://github.com/ultralytics/assets",
        "license": "AGPL-3.0",
        "classMap": {str(cid): name for cid, name in UNIFIED_PPE_15_PROFILE.class_map},
        "confidenceThreshold": 0.25,
        "iouThreshold": 0.7,
        "imageSize": [832, 832],
        "device": "cpu",
    }
    doc.update(overrides)
    spec_path = tmp_path / "mask-spec.json"
    spec_path.write_text(json.dumps(doc), encoding="utf-8")
    return spec_path, weights, sha


def _write_nov26_spec(tmp_path: Path) -> Path:
    weights = tmp_path / "nov26-weights.pt"
    weights.write_bytes(b"synthetic-nov26-weights")
    sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    spec_path = tmp_path / "nov26-spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "artifactId": "nov26-test",
                "version": "v1",
                "modelFamily": "yolo11s",
                "artifactPath": str(weights),
                "sha256": sha,
                "sourceUrl": "https://github.com/ultralytics/assets",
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
    return spec_path


def _write_core_and_person_specs(tmp_path: Path) -> tuple[Path, Path]:
    core_weights = tmp_path / "core.pt"
    core_weights.write_bytes(b"core")
    core_spec = tmp_path / "core-spec.json"
    core_spec.write_text("{}", encoding="utf-8")
    person_spec = tmp_path / "person-spec.json"
    person_spec.write_text("{}", encoding="utf-8")
    return core_spec, person_spec


def test_mask_only_adapter_filters_strictly_to_11_and_12_and_validates_taxonomy() -> None:
    source = frame()
    assert MASK_ONLY_SUPPLEMENT_CLASSES == ((11, "Mask"), (12, "NO-Mask"))
    raw = FakeDetector(_unified15_all_detections(), sha="c" * 64)
    adapter = Unified15MaskOnlySupplementDetector(raw)
    batch = asyncio.run(adapter.detect(source))

    assert [(d.class_id, d.class_name) for d in batch.detections] == [
        (11, "Mask"),
        (12, "NO-Mask"),
    ]
    assert batch.model_artifact_id == "unified15-mask-only-supplement"
    assert batch.model_version == "v1"

    # Rejects taxonomy drift on non-mask classes too (e.g. class 1 named Helmet).
    drifted = NormalizedDetection(
        class_id=1,
        class_name="helmet",
        confidence=0.9,
        bounding_box={"x1": 0.2, "y1": 0.2, "x2": 0.4, "y2": 0.4},
    )
    with pytest.raises(ValueError, match="unified-ppe-15"):
        asyncio.run(Unified15MaskOnlySupplementDetector(FakeDetector((drifted,))).detect(source))

    # Rejects mismatched frame provenance.
    mismatch_det = FakeDetector((), mismatch={"sequence_number": source.sequence_number + 1})
    with pytest.raises(ValueError, match="different source frame"):
        asyncio.run(Unified15MaskOnlySupplementDetector(mismatch_det).detect(source))


def test_present_only_suppresses_mask_when_dedicated_adapter_owns_11_and_preserves_5_families() -> (
    None
):
    source = frame()
    raw_yoloe = FakeDetector(_yoloe_3_dets(), sha="1" * 64)
    default_yoloe = PresentOnlyObjectSupplementDetector(
        raw_yoloe,
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="2" * 64,
    )
    assert default_yoloe.includes_mask is True
    default_batch = asyncio.run(default_yoloe.detect(source))
    assert [d.class_id for d in default_batch.detections] == [11, 13, 14]

    suppressed_yoloe = PresentOnlyObjectSupplementDetector(
        raw_yoloe,
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="2" * 64,
        include_mask=False,
    )
    assert suppressed_yoloe.includes_mask is False
    suppressed_batch = asyncio.run(suppressed_yoloe.detect(source))
    assert [(d.class_id, d.class_name) for d in suppressed_batch.detections] == [
        (13, "fullbody-Harness"),
        (14, "Lanyard-Hook"),
    ]
    assert suppressed_batch.model_sha256 != default_batch.model_sha256

    with pytest.raises(ValueError, match="boolean"):
        PresentOnlyObjectSupplementDetector(
            raw_yoloe,
            prompt_class_map=_PROMPTS_3,
            prompt_embedding_sha256="2" * 64,
            include_mask="no",  # type: ignore[arg-type]
        )

    # Prompt 0 drift still fails closed even when include_mask=False.
    drifted_prompt0 = NormalizedDetection(
        class_id=0,
        class_name="helmet",
        confidence=0.9,
        bounding_box={"x1": 0.2, "y1": 0.2, "x2": 0.4, "y2": 0.4},
    )
    drifted_yoloe = PresentOnlyObjectSupplementDetector(
        FakeDetector((drifted_prompt0,)),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="2" * 64,
        include_mask=False,
    )
    with pytest.raises(ValueError, match="present-only taxonomy"):
        asyncio.run(drifted_yoloe.detect(source))

    # Composed stack: legacy-5 + person + nov26 + mask-only + yoloe(include_mask=False)
    core_dets = _legacy5_dets()
    coco_person = NormalizedDetection(
        class_id=0,
        class_name="person",
        confidence=0.95,
        bounding_box={"x1": 0.2, "y1": 0.15, "x2": 0.55, "y2": 0.85},
    )
    nov26 = Nov26SupplementDetector(FakeDetector(_nov26_dets(), sha="a" * 64), emit_negatives=True)
    mask_only = Unified15MaskOnlySupplementDetector(
        FakeDetector(_unified15_all_detections(), sha="c" * 64)
    )
    composite = CompositeSupplementalDetector((nov26, mask_only, suppressed_yoloe))
    composed = asyncio.run(
        PersonAnchoredPpeDetector(
            ppe=SupplementalPpeDetector(core=FakeDetector(core_dets), supplement=composite),
            persons=FakeDetector((coco_person,), sha="b" * 64),
        ).detect(source)
    )
    assert tuple(d for d in composed.detections if d.class_id == 0) == (coco_person,)
    assert tuple(d for d in composed.detections if 1 <= d.class_id <= 4) == core_dets[1:]
    assert sorted((d.class_id, d.class_name) for d in composed.detections if d.class_id >= 5) == [
        (5, "Gloves"),
        (6, "NO-Gloves"),
        (7, "Boots"),
        (8, "NO-Boots"),
        (9, "Goggles"),
        (10, "NO-Goggles"),
        (11, "Mask"),
        (12, "NO-Mask"),
        (13, "fullbody-Harness"),
        (14, "Lanyard-Hook"),
    ]

    # Duplicate class 11 fails closed if include_mask=True collides with mask_only.
    with pytest.raises(ValueError, match="overlapping class ID 11"):
        asyncio.run(CompositeSupplementalDetector((nov26, mask_only, default_yoloe)).detect(source))


def test_mask_supplement_loader_validates_yolo11_and_unified15_taxonomy(tmp_path: Path) -> None:
    spec_path, _weights, expected_sha = _write_mask_spec(tmp_path)
    spec = load_mask_supplement_artifact_spec(spec_path, profile="unified15-mask-only")
    assert spec.sha256 == expected_sha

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
                    "classMap": {str(k): v for k, v in UNIFIED_PPE_15_PROFILE.class_map},
                }
            )

        def load(self, _artifact: Any) -> None:
            return None

        def predict(self, _frame: Any) -> tuple[()]:
            return ()

        def close(self) -> None:
            self.closed = True

    _det, runner, artifact, class_map = load_yolo11_mask_supplement_detector(
        spec_path, runner_factory=_FakeRunner, profile="unified15-mask-only"
    )
    assert artifact.artifact_id == "mask-supplement-synthetic-test"
    assert artifact.sha256 == expected_sha
    assert dict(class_map) == dict(UNIFIED_PPE_15_PROFILE.class_map)
    runner.close()
    assert runner.closed

    bad_spec, _, _ = _write_mask_spec(
        tmp_path / "bad",
        classMap={str(k): v for k, v in NOV26_12_CLASS_MAP},
    )
    with pytest.raises(ArtifactValidationError, match="unified-ppe-15"):
        load_mask_supplement_artifact_spec(bad_spec, profile="unified15-mask-only")

    with pytest.raises(ArtifactValidationError, match="unsupported mask supplement"):
        load_mask_supplement_artifact_spec(spec_path, profile="wrong")  # type: ignore[arg-type]


def test_supplemental_pipeline_allow_mask_requires_explicit_negative_and_preserves_unknown() -> (
    None
):
    # Default stays False and unchanged on 5 items.
    default_pipe = PpePipeline.for_supplemental_profile("nov26-12", emit_negatives=True)
    assert default_pipe.allows_mask is False
    assert default_pipe.supported_items == ("HARD_HAT", "SAFETY_VEST", "GLOVES", "BOOTS", "GOGGLES")

    with pytest.raises(ValueError, match="emit_negatives=True"):
        PpePipeline.for_supplemental_profile("nov26-12", emit_negatives=False, allow_mask=True)
    with pytest.raises(ValueError, match="boolean"):
        PpePipeline.for_supplemental_profile(
            "nov26-12",
            emit_negatives=True,
            allow_mask="yes",  # type: ignore[arg-type]
        )

    mask_pipe = PpePipeline.for_supplemental_profile(
        "nov26-12", emit_negatives=True, allow_mask=True
    )
    assert mask_pipe.allows_mask is True
    assert mask_pipe.supported_items == MASK_POLICY_PPE_ITEMS
    assert mask_pipe.regional_presence_enabled is False

    bundle = _make_v21_bundle()
    now = datetime(2026, 12, 4, 12, 0, 0, tzinfo=UTC)
    f1 = _frame(1, now)
    p1 = (0.2, 0.2, 0.45, 0.8)

    # 1) Absent/unobservable face + Harness/Hook: MASK=UNKNOWN; Harness/Hook excluded.
    batch_absent = _batch(
        f1,
        (
            _det("Person", p1),
            _det("Hardhat", (0.25, 0.2, 0.4, 0.35)),
            _det("fullbody-Harness", (0.25, 0.35, 0.4, 0.65)),
            _det("Lanyard-Hook", (0.25, 0.35, 0.38, 0.50)),
        ),
    )
    t_absent = IoUPersonTracker().update(batch_absent, view_revision=bundle.view_revision)
    obs_absent = mask_pipe.process(t_absent, bundle.regions[0])
    assert {(o.ppe_item, o.status) for o in obs_absent} == {("HARD_HAT", "PRESENT")}
    assert mask_pipe.process_regional_presence(t_absent, bundle.regions[0]) == ()

    # 2) Explicit NO-Mask on clear track -> MASK: MISSING; explicit Mask -> MASK: PRESENT.
    batch_nomask = _batch(
        _frame(2, now), (_det("Person", p1), _det("NO-Mask", (0.28, 0.25, 0.38, 0.36)))
    )
    t_nomask = IoUPersonTracker().update(batch_nomask, view_revision=bundle.view_revision)
    obs_nomask = mask_pipe.process(t_nomask, bundle.regions[0])
    assert len(obs_nomask) == 1
    assert isinstance(obs_nomask[0], RegionalSupplementalPpeObservation)
    assert obs_nomask[0].ppe_item == "MASK"
    assert obs_nomask[0].status == "MISSING"

    batch_mask = _batch(
        _frame(3, now), (_det("Person", p1), _det("Mask", (0.28, 0.25, 0.38, 0.36)))
    )
    t_mask = IoUPersonTracker().update(batch_mask, view_revision=bundle.view_revision)
    obs_mask = mask_pipe.process(t_mask, bundle.regions[0])
    assert {(o.ppe_item, o.status) for o in obs_mask} == {("MASK", "PRESENT")}

    # 3) Multi-person ambiguity keeps MASK UNKNOWN.
    p2 = (0.30, 0.22, 0.55, 0.82)
    shared_nomask = _det("NO-Mask", (0.32, 0.26, 0.42, 0.38))
    batch_ambig = _batch(_frame(4, now), (_det("Person", p1), _det("Person", p2), shared_nomask))
    t_ambig = IoUPersonTracker().update(batch_ambig, view_revision=bundle.view_revision)
    assert mask_pipe.process(t_ambig, bundle.regions[0]) == ()

    # 4) Contradictory Mask + NO-Mask on one track stays UNKNOWN.
    batch_conflict = _batch(
        _frame(5, now),
        (
            _det("Person", p1),
            _det("Mask", (0.28, 0.25, 0.38, 0.36)),
            _det("NO-Mask", (0.28, 0.25, 0.38, 0.36)),
        ),
    )
    t_conflict = IoUPersonTracker().update(batch_conflict, view_revision=bundle.view_revision)
    assert mask_pipe.process(t_conflict, bundle.regions[0]) == ()


def test_capabilities_manifest_and_browser_host_derive_mask_optin(tmp_path: Path) -> None:
    # Capabilities: v1.7 unchanged when mask supplement absent; v1.8 enabled and Mask removed from
    # object_preview_only_items when paired with nov26-12 (emit_negatives=True).
    caps = composed_runtime_capabilities(
        experimental_model_profile=None,
        supplement_model_profile="nov26-12",
        supplement_emit_negatives=True,
        present_only_object_model_profile="yoloe-present-mhh-3",
        mask_supplement_model_profile="unified15-mask-only",
    )
    assert caps.core_profile == LEGACY_PPE_5_PROFILE.name
    assert caps.wearer_policy_items == MASK_POLICY_PPE_ITEMS
    assert caps.object_preview_only_items == ("FULL_BODY_HARNESS", "LANYARD_HOOK")
    assert caps.supports_v18_mask_wire is True

    with pytest.raises(ValueError):
        composed_runtime_capabilities(
            experimental_model_profile="unified-ppe-15",
            supplement_model_profile=None,
            supplement_emit_negatives=False,
            mask_supplement_model_profile="unified15-mask-only",
        )

    core_spec, person_spec = _write_core_and_person_specs(tmp_path)
    nov26_spec = _write_nov26_spec(tmp_path)
    mask_spec, _, _ = _write_mask_spec(tmp_path)
    yoloe_spec, _, _, _, _ = _write_valid_yoloe_spec(tmp_path)
    ev_dir = tmp_path / "ev"
    ev_dir.mkdir()
    cred_file = tmp_path / "cred.json"
    cred_file.write_text("{}", encoding="utf-8")
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"mp4")

    def make_doc(**overrides: Any) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schemaVersion": "1",
            "modelSpec": str(core_spec),
            "personModelSpec": str(person_spec),
            "supplementModelSpec": str(nov26_spec),
            "supplementModelProfile": "nov26-12",
            "supplementEmitNegatives": True,
            "maskSupplementModelSpec": str(mask_spec),
            "maskSupplementModelProfile": "unified15-mask-only",
            "presentOnlyObjectModelSpec": str(yoloe_spec),
            "presentOnlyObjectModelProfile": "yoloe-present-mhh-3",
            "observationSchemaVersion": "1.1.0",
            "cameras": [
                {
                    "streamId": "cam-1",
                    "cameraId": CAMERA_ID,
                    "cameraExternalId": CAMERA_EXT,
                    "ppeRegionId": REGION_ONE,
                    "source": {"kind": "path", "path": str(clip)},
                    "live": True,
                    "outbox": str(tmp_path / "outbox.sqlite3"),
                    "generationCredentialFile": str(cred_file),
                    "evidenceDir": str(ev_dir),
                    "trackedV17": {
                        "siteId": SITE_ID,
                        "profileSha256": PROFILE_SHA,
                        "pendingSeconds": 60.0,
                        "predecessorWaitSeconds": 10.0,
                        "maxPending": 16,
                        "maxBytes": 1_000_000,
                        "wireVersion": "1.8.0",
                    },
                }
            ],
        }
        doc.update(overrides)
        return doc

    parsed = parse_manifest(make_doc())
    assert parsed.mask_supplement_model_profile == "unified15-mask-only"
    assert parsed.mask_supplement_model_spec == str(mask_spec)
    assert parsed.cameras[0].tracked_v17 is not None
    assert parsed.cameras[0].tracked_v17.wire_version == "1.8.0"

    bound = bind_manifest(parsed, {})
    assert bound.mask_supplement_model_spec == mask_spec

    for bad in (
        {"maskSupplementModelSpec": None},
        {"maskSupplementModelProfile": None},
        {"maskSupplementModelSpec": "relative/mask.json"},
        {"supplementEmitNegatives": False},
        {
            "supplementModelSpec": None,
            "supplementModelProfile": None,
            "supplementEmitNegatives": False,
        },
        {"observationSchemaVersion": "1.0.0"},
        {
            "supplementModelSpec": None,
            "supplementModelProfile": None,
            "supplementEmitNegatives": False,
            "presentOnlyObjectModelSpec": None,
            "presentOnlyObjectModelProfile": None,
            "experimentalModelProfile": "unified-ppe-15",
        },
        {
            "maskSupplementModelSpec": None,
            "maskSupplementModelProfile": None,
        },
    ):
        with pytest.raises(CameraRuntimeError, match="camera runtime manifest is invalid"):
            parse_manifest(make_doc(**bad))

    # BrowserWorkerHostManager preserves maskSupplementModelSpec/Profile & v1.8 in derived manifest.
    from smartsite_ai.browser_worker_control import BrowserWorkerHostManager
    from smartsite_ai.tools.run_source_control import HostManifest

    browser_manifest = make_doc()
    browser_manifest["cameras"][0]["source"] = {"kind": "browser"}
    browser_manifest["cameras"][0]["assignedConfiguration"] = True
    rt_path = tmp_path / "browser-rt.json"
    rt_path.write_text(json.dumps(browser_manifest), encoding="utf-8")
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    mgr = BrowserWorkerHostManager(
        profile=SimpleNamespace(
            site_id=UUID(SITE_ID),
            runtime_manifest=rt_path,
            state_directory=state_dir,
            browser_worker_preview_ports=(62041,),
        ),  # type: ignore[arg-type]
        host=HostManifest.model_validate(
            {
                "host_id": "test-host-01",
                "label": "Test Host",
                "scopes": [[SITE_ID, "*"]],
                "webcams": {},
                "videos": {},
                "networks": [],
            }
        ),
        environ={
            "SMARTSITE_AI_BACKEND_INGESTION_URL": "https://api.example.test",
            "SMARTSITE_AI_BACKEND_SERVICE_TOKEN": "backend-secret-token-for-test-only",
            "SMARTSITE_AI_PREVIEW_SERVICE_TOKEN": "preview-secret-token-for-test-only",
        },
    )
    derived = parse_manifest(
        json.loads(
            mgr._derive_manifest_bytes(  # noqa: SLF001
                site_id=SITE_ID,
                camera_id=CAMERA_ID,
                camera_external_id=CAMERA_EXT,
                outbox_path=tmp_path / "child.sqlite3",
                evidence_dir=ev_dir,
                generation_file=tmp_path / "child-cred.json",
            ).decode("utf-8")
        )
    )
    assert derived.mask_supplement_model_profile == "unified15-mask-only"
    assert derived.mask_supplement_model_spec == str(mask_spec)
    assert derived.cameras[0].tracked_v17 is not None
    assert derived.cameras[0].tracked_v17.wire_version == "1.8.0"


@pytest.mark.anyio
async def test_composed_v18_preflight_assembly_wire_and_preview_preserve_250ms_and_boundaries(
    tmp_path: Path,
) -> None:
    v21 = _make_v21_bundle()
    cred = _credential()

    class _Client:
        async def fetch_bundle(self, *_args: Any, **_kwargs: Any) -> ConfigurationBundleResult:
            return ConfigurationBundleResult(bundle=v21, etag=f'"sha256:{v21.bundle_sha256}"')

        async def aclose(self) -> None:
            return None

    client = _Client()
    ev_dir = tmp_path / "ev"
    ev_dir.mkdir()
    entry = SimpleNamespace(
        stream_id="cam-mask-stream",
        camera_id=UUID(CAMERA_ID),
        ppe_region_id=UUID(REGION_ONE),
        generation_credential_file=None,
        assigned_configuration=False,
        source=SimpleNamespace(kind="path"),
        tracked_v17=SimpleNamespace(
            site_id=UUID(SITE_ID),
            profile_sha256=PROFILE_SHA,
            pending_seconds=60.0,
            predecessor_wait_seconds=10.0,
            max_pending=16,
            max_bytes=1_000_000,
            wire_version="1.8.0",
        ),
        sampled_continuity=None,
        person_tracking=None,
        zone_anchor="BOTTOM_CENTER",
        private_evidence_upload=False,
        partitioned_frame_delivery=False,
        generation_bound_event_delivery=False,
    )
    camera = SimpleNamespace(
        stream_id="cam-mask-stream",
        camera_external_id=CAMERA_EXT,
        outbox=tmp_path / "runtime.sqlite3",
        evidence_dir=ev_dir,
        source_config=StreamConfig(
            stream_id="cam-mask-stream",
            camera_external_id=CAMERA_EXT,
            source_url="fake://v18-mask-supp",
            is_live=True,
        ),
        entry=entry,
    )
    bound = SimpleNamespace(
        cameras=(camera,),
        manifest=SimpleNamespace(
            experimental_model_profile=None,
            supplement_model_profile="nov26-12",
            supplement_emit_negatives=True,
            mask_supplement_model_profile="unified15-mask-only",
            present_only_object_model_profile="yoloe-present-mhh-3",
            observation_schema_version="1.1.0",
            poll_interval_seconds=2.0,
            stale_after_seconds=10.0,
        ),
    )

    # Fails closed on cross-version mismatch: v1.8 rejects v2.0 bundle and v1.7 rejects v2.1 bundle.
    v20_body = v20_content()
    v20_body["cameraId"] = CAMERA_ID
    v20_body["cameraExternalId"] = CAMERA_EXT
    v20_body["regions"][0]["regionId"] = REGION_ONE
    v20_bundle = CameraPolicyConfigurationBundle.from_wire_bytes(v20_packet(v20_body))

    class _V20Client:
        async def fetch_bundle(self, *_args: Any, **_kwargs: Any) -> ConfigurationBundleResult:
            return ConfigurationBundleResult(
                bundle=v20_bundle, etag=f'"sha256:{v20_bundle.bundle_sha256}"'
            )

        async def aclose(self) -> None:
            return None

    v20_client = _V20Client()
    bad_v18_on_v20, _ = await preflight_manifest(
        bound,  # type: ignore[arg-type]
        configuration_client_factory=lambda: v20_client,  # type: ignore[arg-type]
        policy_v2_client_factory=lambda: v20_client,  # type: ignore[arg-type]
        policy_v21_client_factory=lambda: v20_client,  # type: ignore[arg-type]
        generation_override=cred,
        check_only=True,
    )
    assert bad_v18_on_v20 is not None

    entry_v17 = SimpleNamespace(
        **{
            **vars(entry),
            "tracked_v17": SimpleNamespace(**{**vars(entry.tracked_v17), "wire_version": "1.7.0"}),
        }
    )
    cam_v17 = SimpleNamespace(**{**vars(camera), "entry": entry_v17})
    bound_v17 = SimpleNamespace(
        cameras=(cam_v17,),
        manifest=SimpleNamespace(
            experimental_model_profile=None,
            supplement_model_profile="nov26-12",
            supplement_emit_negatives=True,
            mask_supplement_model_profile=None,
            present_only_object_model_profile="yoloe-present-mhh-3",
            observation_schema_version="1.1.0",
            poll_interval_seconds=2.0,
            stale_after_seconds=10.0,
        ),
    )
    bad_v17_on_v21, _ = await preflight_manifest(
        bound_v17,  # type: ignore[arg-type]
        configuration_client_factory=lambda: client,  # type: ignore[arg-type]
        policy_v2_client_factory=lambda: client,  # type: ignore[arg-type]
        generation_override=cred,
        check_only=True,
    )
    assert bad_v17_on_v21 is not None

    ok_v17, plans_v17 = await preflight_manifest(
        bound_v17,  # type: ignore[arg-type]
        configuration_client_factory=lambda: v20_client,  # type: ignore[arg-type]
        policy_v2_client_factory=lambda: v20_client,  # type: ignore[arg-type]
        generation_override=cred,
        check_only=True,
    )
    assert ok_v17 is None and len(plans_v17) == 1
    sessions_v17 = assemble_sessions(
        plans_v17,
        FakeDetector(()),  # type: ignore[arg-type]
        backend_client_factory=lambda: None,  # type: ignore[arg-type]
        source_factory=lambda _cfg: SimpleNamespace(config=_cfg),
        evidence_max_bytes=1_048_576,
        delivery_interval_seconds=0.1,
        supplement_model_profile="nov26-12",
        supplement_emit_negatives=True,
        present_only_object_model_profile="yoloe-present-mhh-3",
        observation_schema_version="1.1.0",
    )
    assert sessions_v17[0].worker._pipeline.tracked_wire_version == "1.7.0"
    assert sessions_v17[0].worker._pipeline.allows_mask is False

    # Fails closed if v2.1 client missing; succeeds with v2.1 client + composes 1.8 session.
    fail_res, _ = await preflight_manifest(
        bound,  # type: ignore[arg-type]
        configuration_client_factory=lambda: client,  # type: ignore[arg-type]
        policy_v2_client_factory=lambda: client,  # type: ignore[arg-type]
        generation_override=cred,
        check_only=True,
    )
    assert fail_res is not None

    ok_res, plans = await preflight_manifest(
        bound,  # type: ignore[arg-type]
        configuration_client_factory=lambda: client,  # type: ignore[arg-type]
        policy_v2_client_factory=lambda: client,  # type: ignore[arg-type]
        policy_v21_client_factory=lambda: client,  # type: ignore[arg-type]
        generation_override=cred,
        check_only=True,
    )
    assert ok_res is None and len(plans) == 1

    sessions = assemble_sessions(
        plans,
        FakeDetector(()),  # type: ignore[arg-type]
        backend_client_factory=lambda: None,  # type: ignore[arg-type]
        source_factory=lambda _cfg: SimpleNamespace(config=_cfg),
        evidence_max_bytes=1_048_576,
        delivery_interval_seconds=0.1,
        supplement_model_profile="nov26-12",
        supplement_emit_negatives=True,
        mask_supplement_model_profile="unified15-mask-only",
        present_only_object_model_profile="yoloe-present-mhh-3",
        observation_schema_version="1.1.0",
        request_tracked_frame_progress=True,
        tracked_frame_detect_ahead=True,
    )
    worker = sessions[0].worker
    assert worker._pipeline.tracked_wire_version == "1.8.0"
    assert worker._pipeline.allows_mask is True
    assert worker._experimental_object_preview is True
    assert (
        worker._tracked_detect_ahead_max_age_seconds
        == _DEFAULT_DETECT_AHEAD_MAX_AGE_SECONDS
        == 0.25
    )

    # Invalid runtime combinations still rejected.
    with pytest.raises(CameraRuntimeError):
        _ppe_pipeline_for_runtime(
            experimental_model_profile=None,
            supplement_model_profile="nov26-12",
            supplement_emit_negatives=False,
            allow_mask=True,
            present_only_object_model_profile="yoloe-present-mhh-3",
            mask_supplement_model_profile="unified15-mask-only",
        )
    with pytest.raises(CameraRuntimeError):
        _ppe_pipeline_for_runtime(
            experimental_model_profile=None,
            supplement_model_profile=None,
            supplement_emit_negatives=False,
            allow_mask=True,
            present_only_object_model_profile=None,
            mask_supplement_model_profile="unified15-mask-only",
        )

    # End-to-end composed detections -> v1.8 wire schema + camera scope + preview boundary.
    source = _frame(1, datetime(2026, 12, 4, 12, 0, 0, tzinfo=UTC))
    in_region_box = {"x1": 0.2, "y1": 0.2, "x2": 0.45, "y2": 0.8}
    outside_box = {"x1": 0.7, "y1": 0.2, "x2": 0.9, "y2": 0.8}
    coco_people = (
        NormalizedDetection(
            class_id=0, class_name="person", confidence=0.96, bounding_box=in_region_box
        ),
        NormalizedDetection(
            class_id=0, class_name="person", confidence=0.95, bounding_box=outside_box
        ),
    )
    core_dets = (
        NormalizedDetection(
            class_id=1,
            class_name="Hardhat",
            confidence=0.9,
            bounding_box={"x1": 0.25, "y1": 0.2, "x2": 0.4, "y2": 0.35},
        ),
    )
    raw_u15 = (
        _det("Person", (0.2, 0.2, 0.45, 0.8)),  # dropped by Mask-only adapter!
        _det("Hardhat", (0.21, 0.21, 0.35, 0.35), conf=0.55),  # dropped by Mask-only adapter!
        _det("NO-Mask", (0.28, 0.24, 0.38, 0.36), conf=0.88),
        _det("Mask", (0.75, 0.24, 0.85, 0.36), conf=0.91),
    )
    raw_yoloe = (
        NormalizedDetection(
            class_id=0,
            class_name="face mask",
            confidence=0.77,
            bounding_box={"x1": 0.28, "y1": 0.24, "x2": 0.38, "y2": 0.36},
        ),
        NormalizedDetection(
            class_id=1,
            class_name="safety harness",
            confidence=0.84,
            bounding_box={"x1": 0.24, "y1": 0.36, "x2": 0.42, "y2": 0.65},
        ),
        NormalizedDetection(
            class_id=2,
            class_name="carabiner",
            confidence=0.82,
            bounding_box={"x1": 0.26, "y1": 0.38, "x2": 0.34, "y2": 0.48},
        ),
    )
    composed = await PersonAnchoredPpeDetector(
        ppe=SupplementalPpeDetector(
            core=FakeDetector(core_dets),
            supplement=CompositeSupplementalDetector(
                (
                    Nov26SupplementDetector(FakeDetector(()), emit_negatives=True),
                    Unified15MaskOnlySupplementDetector(FakeDetector(raw_u15, sha="c" * 64)),
                    PresentOnlyObjectSupplementDetector(
                        FakeDetector(raw_yoloe, sha="e" * 64),
                        prompt_class_map=_PROMPTS_3,
                        prompt_embedding_sha256="f" * 64,
                        include_mask=False,
                    ),
                )
            ),
        ),
        persons=FakeDetector(coco_people, sha="c" * 64),
    ).detect(source)

    store = RegionConfigurationStore(
        allow_policy_v2=False,
        allow_policy_v21=True,
        supported_ppe_items=frozenset(worker._pipeline._ppe.supported_items),
    )
    await store.apply_bundle(v21)
    obs_frame = worker._pipeline.observe(
        composed,
        region_configuration=v21,
        event_id=str(uuid4()),
    )
    assert obs_frame is not None
    assert obs_frame.tracked_wire_version == "1.8.0"
    assert {
        (o.ppe_item, o.status, type(o).__name__) for o in obs_frame.observations if o.type == "PPE"
    } >= {
        ("HARD_HAT", "PRESENT", "PpeObservation"),
        ("MASK", "MISSING", "RegionalSupplementalPpeObservation"),
        ("MASK", "PRESENT", "MaskCameraPpeObservation"),
    }
    assert all(
        o.ppe_item not in ("FULL_BODY_HARNESS", "LANYARD_HOOK")
        for o in obs_frame.observations
        if o.type == "PPE"
    )

    parts, _refs = encode_complete_tracked_frame(
        obs_frame,
        scope_sha256="d" * 64,
        profile_sha256=PROFILE_SHA,
    )
    assert len(parts) == 1
    assert parts[0]["schemaVersion"] == "1.8.0"
    _v18_schema_validator().validate(parts[0])
    MaskTrackedObservationEvent.model_validate(parts[0])

    # Preview v1 keeps ppeStatus within 5 canonical items while raw modelObjects keeps 12/11/13/14.
    af = AnalysisFrame(
        frame=source,
        observation=obs_frame,
        configuration=v21,
        ppe_region_id=REGION_ONE,
        confirmed_ppe_items=frozenset({(1, "HARD_HAT"), (1, "MASK")}),
        raw_detections=composed,
    )
    meta = encode_overlay_metadata(af)
    for person in meta["detections"]:
        assert "MASK" not in person["ppeStatus"]
        assert "MASK" not in person["confirmedMissingItems"]
    model_classes = [(d["classId"], d["className"]) for d in meta["modelObjects"]["detections"]]
    assert (12, "NO-Mask") in model_classes
    assert (11, "Mask") in model_classes
    assert (13, "fullbody-Harness") in model_classes
    assert (14, "Lanyard-Hook") in model_classes
    # Duplicate YOLOE mask (conf 0.77) must NOT appear when explicit Mask adapter owns class 11.
    assert not any(
        d["classId"] == 11 and abs(d["confidence"] - 0.77) < 1e-6
        for d in meta["modelObjects"]["detections"]
    )
    assert encode_analysis_frame(af)  # smoke JPEG+metadata encoding succeeds


def test_run_camera_runtime_loads_mask_suppresses_yoloe_mask_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    core_spec, person_spec = _write_core_and_person_specs(tmp_path)
    nov26_spec = _write_nov26_spec(tmp_path)
    mask_spec, _, _ = _write_mask_spec(tmp_path)
    yoloe_spec, _, pe_path, _, pe_sha = _write_valid_yoloe_spec(tmp_path)
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"mp4")
    manifest_path = tmp_path / "rt-mask.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schemaVersion": "1",
                "modelSpec": str(core_spec),
                "personModelSpec": str(person_spec),
                "supplementModelSpec": str(nov26_spec),
                "supplementModelProfile": "nov26-12",
                "supplementEmitNegatives": True,
                "maskSupplementModelSpec": str(mask_spec),
                "maskSupplementModelProfile": "unified15-mask-only",
                "presentOnlyObjectModelSpec": str(yoloe_spec),
                "presentOnlyObjectModelProfile": "yoloe-present-mhh-3",
                "observationSchemaVersion": "1.1.0",
                "cameras": [
                    {
                        "streamId": "cam-1",
                        "cameraId": CAMERA_ID,
                        "cameraExternalId": CAMERA_EXT,
                        "ppeRegionId": REGION_ONE,
                        "source": {"kind": "path", "path": str(clip)},
                        "live": False,
                        "outbox": str(tmp_path / "outbox.sqlite3"),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    events_order: list[str] = []
    captured_yoloe_include_mask: list[bool] = []
    orig_present_wrapper = run_camera_runtime.PresentOnlyObjectSupplementDetector

    class _TrackedYoloRunner(run_camera_runtime.UltralyticsYoloRunner):
        def __init__(self, label: str) -> None:
            super().__init__()
            self._label = label

        def close(self) -> None:
            events_order.append(f"close:{self._label}")
            super().close()

    class _TrackedYoloeRunner(run_camera_runtime.UltralyticsYoloePresentOnlyRunner):
        def __init__(self) -> None:
            super().__init__(
                prompt_embedding_path=pe_path,
                prompt_embedding_sha256=pe_sha,
                prompt_names=tuple(name for _, name in _PROMPTS_3),
            )

        def close(self) -> None:
            events_order.append("close:yoloe")
            super().close()

    class _SpyYoloeWrapper(orig_present_wrapper):
        def __init__(self, detector: Any, **kwargs: Any) -> None:
            captured_yoloe_include_mask.append(kwargs.get("include_mask", True))
            super().__init__(detector, **kwargs)

    core_r = _TrackedYoloRunner("core")
    nov26_r = _TrackedYoloRunner("nov26")
    mask_r = _TrackedYoloRunner("mask")
    person_r = _TrackedYoloRunner("person")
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
        "load_yolo11_mask_supplement_detector",
        lambda *_a, **_kw: (
            FakeDetector(_unified15_all_detections(), sha="c" * 64),
            mask_r,
            None,
            {},
        ),
    )
    monkeypatch.setattr(
        run_camera_runtime,
        "load_present_only_artifact_spec",
        lambda *_a, **_kw: SimpleNamespace(
            artifact=SimpleNamespace(class_map=_PROMPTS_3),
            prompt_embedding_path=pe_path,
            prompt_embedding_sha256=pe_sha,
        ),
    )
    monkeypatch.setattr(
        run_camera_runtime,
        "load_yoloe_present_only_artifact",
        lambda *_a, **_kw: (FakeDetector(_yoloe_3_dets(), sha="e" * 64), yoloe_r, None, {}),
    )
    monkeypatch.setattr(
        run_camera_runtime,
        "load_yolo11_person_detector",
        lambda *_a, **_kw: (FakeDetector((), sha="f" * 64), person_r, None, {}),
    )
    monkeypatch.setattr(run_camera_runtime, "PresentOnlyObjectSupplementDetector", _SpyYoloeWrapper)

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
            manifest_path, settings=settings, check_only=True
        )
    )
    assert report.cameras[0].status == "configuration_checked"
    assert captured_yoloe_include_mask == [False]
    assert set(events_order) == {
        "close:core",
        "close:nov26",
        "close:mask",
        "close:yoloe",
        "close:person",
    }

    # Partial load failure (e.g. person load fails) closes already-opened mask runner too!
    events_order.clear()
    monkeypatch.setattr(
        run_camera_runtime,
        "load_yolo11_person_detector",
        lambda *_a, **_kw: (_ for _ in ()).throw(DetectorUnavailableError("boom")),
    )
    with pytest.raises(DetectorUnavailableError, match="boom"):
        asyncio.run(
            run_camera_runtime._run_manifest_report(  # noqa: SLF001
                manifest_path, settings=settings, check_only=True
            )
        )
    assert {"close:core", "close:nov26", "close:mask", "close:yoloe"} <= set(events_order)
