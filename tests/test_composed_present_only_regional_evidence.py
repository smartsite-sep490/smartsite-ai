"""Regression tests: yoloe-present-mhh-3 emits PRESENT-only Harness/Hook on composed runtimes."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import jsonschema
import pytest
from referencing import Registry, Resource
from test_mask_supplement_runtime import (
    _PROMPTS_3,
    REGION_ONE,
    FakeDetector,
    _frame,
    _make_v21_bundle,
    _v18_schema_validator,
    v20_content,
    v20_packet,
)

from smartsite_ai.domain.policy_configuration_bundle import CameraPolicyConfigurationBundle
from smartsite_ai.domain.tracked_observations import (
    MaskTrackedObservationEvent,
    TrackedObservationEvent,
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
    UNIFIED_PPE_15_PROFILE,
    MaskSupplementProfile,
)
from smartsite_ai.pipelines import Mf05Mf06Pipeline, RestrictedZonePipeline
from smartsite_ai.pipelines.analysis_frame import AnalysisFrame
from smartsite_ai.pipelines.ppe import PpePipeline
from smartsite_ai.pipelines.ppe_temporal import (
    TemporalPpeCandidateGate,
    events_for_delivery,
    tracked_delivery_frame,
)
from smartsite_ai.pipelines.tracked_frame_encoder import encode_complete_tracked_frame
from smartsite_ai.runtime.analysis_preview import encode_analysis_frame, encode_overlay_metadata
from smartsite_ai.runtime.assembly import _ppe_pipeline_for_runtime
from smartsite_ai.runtime.manifest import CameraRuntimeError
from smartsite_ai.tracking import IoUPersonTracker

ROOT = Path(__file__).resolve().parents[1]
IN_REGION = {"x1": 0.2, "y1": 0.2, "x2": 0.45, "y2": 0.8}
OUTSIDE = {"x1": 0.7, "y1": 0.2, "x2": 0.9, "y2": 0.8}
HARNESS_DET = NormalizedDetection(
    class_id=1,
    class_name="safety harness",
    confidence=0.84,
    bounding_box={"x1": 0.24, "y1": 0.36, "x2": 0.42, "y2": 0.65},
)
HOOK_DET = NormalizedDetection(
    class_id=2,
    class_name="carabiner",
    confidence=0.82,
    bounding_box={"x1": 0.26, "y1": 0.38, "x2": 0.34, "y2": 0.48},
)
OUTSIDE_HARNESS_DET = NormalizedDetection(
    class_id=1,
    class_name="safety harness",
    confidence=0.85,
    bounding_box={"x1": 0.72, "y1": 0.36, "x2": 0.88, "y2": 0.65},
)
OUTSIDE_HOOK_DET = NormalizedDetection(
    class_id=2,
    class_name="carabiner",
    confidence=0.83,
    bounding_box={"x1": 0.74, "y1": 0.38, "x2": 0.82, "y2": 0.48},
)


def _v17_schema_validator() -> jsonschema.Draft202012Validator:
    schemas = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((ROOT / "contracts/schemas").rglob("*.json"))
    ]
    v17_schema = json.loads(
        (ROOT / "contracts/schemas/v1.7/technical-observation-event.json").read_text(
            encoding="utf-8"
        )
    )
    registry = Registry().with_resources(
        [(schema["$id"], Resource.from_contents(schema)) for schema in schemas if "$id" in schema]
    )
    return jsonschema.Draft202012Validator(
        v17_schema, registry=registry, format_checker=jsonschema.FormatChecker()
    )


def _make_v20_bundle(
    *, region_mode: str = "INHERIT"
) -> tuple[CameraPolicyConfigurationBundle, str]:
    body = v20_content()
    region = {
        **body["regions"][0],
        "polygon": {"coordinates": [[0.0, 0.0], [0.6, 0.0], [0.6, 1.0], [0.0, 1.0]]},
    }
    if region_mode == "DISABLED":
        region["ppePolicy"] = {"mode": "DISABLED", "reason": "Disabled for test"}
    elif region_mode == "EXPLICIT":
        region["ppePolicy"] = {"mode": "EXPLICIT", "requiredPpe": ["HARD_HAT", "SAFETY_VEST"]}
    body["regions"] = [region]
    return CameraPolicyConfigurationBundle.from_wire_bytes(v20_packet(body)), region["regionId"]


async def _composed_batch(
    *,
    core: tuple[NormalizedDetection, ...],
    mask_raw: tuple[NormalizedDetection, ...],
    yoloe_raw: tuple[NormalizedDetection, ...],
    persons: tuple[NormalizedDetection, ...],
    nov26_raw: tuple[NormalizedDetection, ...] = (),
    mask_profile: MaskSupplementProfile = "mask-two-class",
    seq: int = 1,
):
    frame = _frame(seq, datetime(2026, 12, 6, 5, 0, seq, tzinfo=UTC))
    detector = PersonAnchoredPpeDetector(
        ppe=SupplementalPpeDetector(
            core=FakeDetector(core),
            supplement=CompositeSupplementalDetector(
                (
                    Nov26SupplementDetector(FakeDetector(nov26_raw), emit_negatives=True),
                    Unified15MaskOnlySupplementDetector(
                        FakeDetector(mask_raw, sha="c" * 64), profile=mask_profile
                    ),
                    PresentOnlyObjectSupplementDetector(
                        FakeDetector(yoloe_raw, sha="e" * 64),
                        prompt_class_map=_PROMPTS_3,
                        prompt_embedding_sha256="f" * 64,
                        include_mask=False,
                    ),
                )
            ),
        ),
        persons=FakeDetector(persons, sha="a" * 64),
    )
    return frame, await detector.detect(frame)


@pytest.mark.anyio
async def test_v18_mask_two_class_and_yoloe_emits_present_only_harness_hook_on_wire() -> None:
    bundle = _make_v21_bundle()
    ppe = _ppe_pipeline_for_runtime(
        experimental_model_profile=None,
        supplement_model_profile="nov26-12",
        supplement_emit_negatives=True,
        allow_mask=True,
        present_only_object_model_profile="yoloe-present-mhh-3",
        mask_supplement_model_profile="mask-two-class",
    )
    pipeline = Mf05Mf06Pipeline(
        tracker=IoUPersonTracker(),
        ppe=ppe,
        zones=RestrictedZonePipeline(),
        ppe_region_id=REGION_ONE,
        schema_version="1.1.0",
        tracked_v17=True,
        tracked_wire_version="1.8.0",
    )
    _, batch = await _composed_batch(
        core=(
            NormalizedDetection(
                class_id=1,
                class_name="Hardhat",
                confidence=0.9,
                bounding_box={"x1": 0.25, "y1": 0.2, "x2": 0.4, "y2": 0.35},
            ),
        ),
        mask_raw=(
            NormalizedDetection(
                class_id=1,
                class_name="NO-Mask",
                confidence=0.88,
                bounding_box={"x1": 0.28, "y1": 0.24, "x2": 0.38, "y2": 0.36},
            ),
        ),
        yoloe_raw=(HARNESS_DET, HOOK_DET),
        persons=(
            NormalizedDetection(
                class_id=0, class_name="person", confidence=0.95, bounding_box=IN_REGION
            ),
            NormalizedDetection(
                class_id=0, class_name="person", confidence=0.95, bounding_box=OUTSIDE
            ),
        ),
    )
    obs = pipeline.observe_frame(batch, region_configuration=bundle, event_id=str(uuid4()))
    gate = TemporalPpeCandidateGate(confirmation_frames=1, allow_mask=ppe.allows_mask)
    confirmed = gate.update(
        stream_id=batch.stream_id,
        session_id=batch.session_id,
        observed_at=batch.captured_at,
        active_track_ids=[o.track_id for o in obs.observations if o.type == "PERSON"],
        observations=[o for o in obs.observations if o.type == "PPE"],
        camera_configuration_version=bundle.configuration_version,
    )
    assert [c.ppe_item for c in confirmed] == ["MASK"]
    parts, _ = encode_complete_tracked_frame(
        tracked_delivery_frame(obs, confirmed),
        scope_sha256="d" * 64,
        profile_sha256="b" * 64,
    )
    _v18_schema_validator().validate(parts[0])
    MaskTrackedObservationEvent.model_validate(parts[0])
    ppe_items = {
        (o["ppeItem"], o["status"]) for o in parts[0]["observations"] if o["type"] == "PPE"
    }
    assert ("MASK", "MISSING") in ppe_items
    assert ("FULL_BODY_HARNESS", "PRESENT") in ppe_items
    assert ("LANYARD_HOOK", "PRESENT") in ppe_items
    assert ("FULL_BODY_HARNESS", "MISSING") not in ppe_items
    assert ("LANYARD_HOOK", "MISSING") not in ppe_items


@pytest.mark.anyio
async def test_mixed_host_v17_camera_emits_harness_hook_without_leaking_mask_two_class() -> None:
    bundle, region_id = _make_v20_bundle()
    ppe = _ppe_pipeline_for_runtime(
        experimental_model_profile=None,
        supplement_model_profile="nov26-12",
        supplement_emit_negatives=True,
        allow_mask=False,
        present_only_object_model_profile="yoloe-present-mhh-3",
        mask_supplement_model_profile="mask-two-class",
    )
    assert ppe.regional_presence_enabled is True
    assert ppe.regional_presence_includes_mask is False
    pipeline = Mf05Mf06Pipeline(
        tracker=IoUPersonTracker(),
        ppe=ppe,
        zones=RestrictedZonePipeline(),
        ppe_region_id=region_id,
        schema_version="1.1.0",
        tracked_v17=True,
        tracked_wire_version="1.7.0",
    )
    _, batch = await _composed_batch(
        core=(
            NormalizedDetection(
                class_id=2,
                class_name="NO-Hardhat",
                confidence=0.9,
                bounding_box={"x1": 0.25, "y1": 0.2, "x2": 0.4, "y2": 0.35},
            ),
        ),
        mask_raw=(
            NormalizedDetection(
                class_id=0,
                class_name="Mask",
                confidence=0.92,
                bounding_box={"x1": 0.28, "y1": 0.24, "x2": 0.38, "y2": 0.36},
            ),
            NormalizedDetection(
                class_id=1,
                class_name="NO-Mask",
                confidence=0.91,
                bounding_box={"x1": 0.74, "y1": 0.24, "x2": 0.84, "y2": 0.36},
            ),
        ),
        yoloe_raw=(HARNESS_DET, HOOK_DET, OUTSIDE_HARNESS_DET, OUTSIDE_HOOK_DET),
        persons=(
            NormalizedDetection(
                class_id=0, class_name="person", confidence=0.95, bounding_box=IN_REGION
            ),
            NormalizedDetection(
                class_id=0, class_name="person", confidence=0.95, bounding_box=OUTSIDE
            ),
        ),
    )
    batch = batch.model_copy(update={"camera_external_id": bundle.camera_external_id})
    obs = pipeline.observe_frame(batch, region_configuration=bundle, event_id=str(uuid4()))
    gate = TemporalPpeCandidateGate(confirmation_frames=1, allow_mask=ppe.allows_mask)
    confirmed = gate.update(
        stream_id=batch.stream_id,
        session_id=batch.session_id,
        observed_at=batch.captured_at,
        active_track_ids=[o.track_id for o in obs.observations if o.type == "PERSON"],
        observations=[o for o in obs.observations if o.type == "PPE"],
        camera_configuration_version=bundle.configuration_version,
    )
    assert [c.ppe_item for c in confirmed] == ["HARD_HAT"]
    parts, _ = encode_complete_tracked_frame(
        tracked_delivery_frame(obs, confirmed),
        scope_sha256="d" * 64,
        profile_sha256="b" * 64,
    )
    assert parts[0]["schemaVersion"] == "1.7.0"
    _v17_schema_validator().validate(parts[0])
    TrackedObservationEvent.model_validate(parts[0])
    ppe_obs = [o for o in parts[0]["observations"] if o["type"] == "PPE"]
    ppe_items = {(o["ppeItem"], o["status"]) for o in ppe_obs}
    assert ("HARD_HAT", "MISSING") in ppe_items
    assert ("FULL_BODY_HARNESS", "PRESENT") in ppe_items
    assert ("LANYARD_HOOK", "PRESENT") in ppe_items
    assert all(o["ppeItem"] != "MASK" for o in ppe_obs)
    # Track 2 is outside the polygon; Harness/Hook must stay strictly region-bound.
    assert all(
        o["trackId"] == 1 and "regionId" in o and "scope" not in o
        for o in ppe_obs
        if o["ppeItem"] in ("FULL_BODY_HARNESS", "LANYARD_HOOK")
    )


@pytest.mark.anyio
async def test_harness_hook_alone_never_triggers_delivery_or_missing_violation() -> None:
    bundle = _make_v21_bundle()
    ppe = _ppe_pipeline_for_runtime(
        experimental_model_profile=None,
        supplement_model_profile="nov26-12",
        supplement_emit_negatives=True,
        allow_mask=True,
        present_only_object_model_profile="yoloe-present-mhh-3",
        mask_supplement_model_profile="mask-two-class",
    )
    pipeline = Mf05Mf06Pipeline(
        tracker=IoUPersonTracker(),
        ppe=ppe,
        zones=RestrictedZonePipeline(),
        ppe_region_id=REGION_ONE,
        schema_version="1.1.0",
        tracked_v17=True,
        tracked_wire_version="1.8.0",
    )
    _, batch = await _composed_batch(
        core=(
            NormalizedDetection(
                class_id=1,
                class_name="Hardhat",
                confidence=0.9,
                bounding_box={"x1": 0.25, "y1": 0.2, "x2": 0.4, "y2": 0.35},
            ),
        ),
        mask_raw=(
            NormalizedDetection(
                class_id=0,
                class_name="Mask",
                confidence=0.9,
                bounding_box={"x1": 0.28, "y1": 0.24, "x2": 0.38, "y2": 0.36},
            ),
        ),
        yoloe_raw=(HARNESS_DET, HOOK_DET),
        persons=(
            NormalizedDetection(
                class_id=0, class_name="person", confidence=0.95, bounding_box=IN_REGION
            ),
        ),
    )
    obs = pipeline.observe_frame(batch, region_configuration=bundle, event_id=str(uuid4()))
    gate = TemporalPpeCandidateGate(confirmation_frames=1, allow_mask=ppe.allows_mask)
    confirmed = gate.update(
        stream_id=batch.stream_id,
        session_id=batch.session_id,
        observed_at=batch.captured_at,
        active_track_ids=[1],
        observations=[o for o in obs.observations if o.type == "PPE"],
        camera_configuration_version=bundle.configuration_version,
    )
    assert confirmed == ()
    assert events_for_delivery(obs, confirmed) == ()


def test_without_yoloe_present_only_profile_regional_presence_stays_disabled() -> None:
    ppe = _ppe_pipeline_for_runtime(
        experimental_model_profile=None,
        supplement_model_profile="nov26-12",
        supplement_emit_negatives=True,
        allow_mask=True,
        present_only_object_model_profile=None,
        mask_supplement_model_profile="mask-two-class",
    )
    assert ppe.regional_presence_enabled is False
    assert ppe.regional_presence_includes_mask is False


@pytest.mark.anyio
async def test_enable_regional_presence_guards_boolean_and_allow_mask_invariant() -> None:
    base = PpePipeline()
    for bad in ("yes", 1, 0, None):
        with pytest.raises(ValueError, match="boolean"):
            base.enable_regional_presence(include_mask=bad)  # type: ignore[arg-type]

    supp_mask = PpePipeline.for_supplemental_profile(
        "nov26-12", emit_negatives=True, allow_mask=True
    )
    with pytest.raises(ValueError, match="allow_mask"):
        supp_mask.enable_regional_presence(include_mask=True)
    assert supp_mask.regional_presence_enabled is False
    assert supp_mask.regional_presence_includes_mask is False

    unified_v18 = PpePipeline.for_model_profile(UNIFIED_PPE_15_PROFILE, allow_mask=True)
    assert unified_v18.regional_presence_enabled is True
    assert unified_v18.regional_presence_includes_mask is False
    with pytest.raises(ValueError, match="allow_mask"):
        unified_v18.enable_regional_presence(include_mask=True)

    # Direct process_regional_presence() on unified-ppe-15 + allow_mask=True must never emit MASK.
    bundle = _make_v21_bundle()
    _, batch = await _composed_batch(
        core=(),
        mask_raw=(
            NormalizedDetection(
                class_id=0,
                class_name="Mask",
                confidence=0.91,
                bounding_box={"x1": 0.28, "y1": 0.24, "x2": 0.38, "y2": 0.36},
            ),
        ),
        yoloe_raw=(HARNESS_DET, HOOK_DET),
        persons=(
            NormalizedDetection(
                class_id=0, class_name="person", confidence=0.95, bounding_box=IN_REGION
            ),
        ),
    )
    tracked = IoUPersonTracker().update(batch, view_revision=bundle.view_revision)
    direct_presence = unified_v18.process_regional_presence(tracked, bundle.regions[0])
    assert {(o.ppe_item, o.status) for o in direct_presence} == {
        ("FULL_BODY_HARNESS", "PRESENT"),
        ("LANYARD_HOOK", "PRESENT"),
    }

    unified_v17 = PpePipeline.for_model_profile(UNIFIED_PPE_15_PROFILE, allow_mask=False)
    assert unified_v17.regional_presence_enabled is True
    assert unified_v17.regional_presence_includes_mask is True

    with pytest.raises(CameraRuntimeError, match="unsupported present-only object profile"):
        _ppe_pipeline_for_runtime(
            experimental_model_profile=None,
            supplement_model_profile="nov26-12",
            supplement_emit_negatives=True,
            allow_mask=False,
            present_only_object_model_profile="unknown-present-only",  # type: ignore[arg-type]
            mask_supplement_model_profile=None,
        )


@pytest.mark.anyio
@pytest.mark.parametrize("mask_profile", ["mask-two-class", "unified15-mask-only"])
async def test_same_frame_all_eight_families_composed_wire_and_preview_boundaries(
    mask_profile: MaskSupplementProfile,
) -> None:
    bundle = _make_v21_bundle()
    ppe = _ppe_pipeline_for_runtime(
        experimental_model_profile=None,
        supplement_model_profile="nov26-12",
        supplement_emit_negatives=True,
        allow_mask=True,
        present_only_object_model_profile="yoloe-present-mhh-3",
        mask_supplement_model_profile=mask_profile,
    )
    assert ppe.allows_mask is True
    assert ppe.regional_presence_enabled is True
    assert ppe.regional_presence_includes_mask is False

    pipeline = Mf05Mf06Pipeline(
        tracker=IoUPersonTracker(),
        ppe=ppe,
        zones=RestrictedZonePipeline(),
        ppe_region_id=REGION_ONE,
        schema_version="1.1.0",
        tracked_v17=True,
        tracked_wire_version="1.8.0",
    )
    mask_id_present, mask_id_missing = (0, 1) if mask_profile == "mask-two-class" else (11, 12)
    source_frame, batch = await _composed_batch(
        mask_profile=mask_profile,
        core=(
            NormalizedDetection(
                class_id=1,
                class_name="Hardhat",
                confidence=0.92,
                bounding_box={"x1": 0.25, "y1": 0.2, "x2": 0.4, "y2": 0.32},
            ),
            NormalizedDetection(
                class_id=4,
                class_name="NO-Safety Vest",
                confidence=0.87,
                bounding_box={"x1": 0.24, "y1": 0.34, "x2": 0.42, "y2": 0.58},
            ),
            NormalizedDetection(
                class_id=2,
                class_name="NO-Hardhat",
                confidence=0.91,
                bounding_box={"x1": 0.74, "y1": 0.2, "x2": 0.86, "y2": 0.32},
            ),
        ),
        nov26_raw=(
            NormalizedDetection(
                class_id=1,
                class_name="gloves",
                confidence=0.85,
                bounding_box={"x1": 0.21, "y1": 0.48, "x2": 0.29, "y2": 0.6},
            ),
            NormalizedDetection(
                class_id=9,
                class_name="no_boots",
                confidence=0.86,
                bounding_box={"x1": 0.25, "y1": 0.68, "x2": 0.41, "y2": 0.79},
            ),
            NormalizedDetection(
                class_id=4,
                class_name="goggles",
                confidence=0.89,
                bounding_box={"x1": 0.27, "y1": 0.22, "x2": 0.39, "y2": 0.29},
            ),
        ),
        mask_raw=(
            NormalizedDetection(
                class_id=mask_id_missing,
                class_name="NO-Mask",
                confidence=0.88,
                bounding_box={"x1": 0.28, "y1": 0.26, "x2": 0.38, "y2": 0.36},
            ),
            NormalizedDetection(
                class_id=mask_id_present,
                class_name="Mask",
                confidence=0.9,
                bounding_box={"x1": 0.75, "y1": 0.26, "x2": 0.85, "y2": 0.36},
            ),
        ),
        yoloe_raw=(
            # Duplicate YOLOE face mask (conf 0.77) must be suppressed when dedicated Mask owns 11.
            NormalizedDetection(
                class_id=0,
                class_name="face mask",
                confidence=0.77,
                bounding_box={"x1": 0.28, "y1": 0.26, "x2": 0.38, "y2": 0.36},
            ),
            HARNESS_DET,
            HOOK_DET,
            OUTSIDE_HARNESS_DET,
            OUTSIDE_HOOK_DET,
        ),
        persons=(
            NormalizedDetection(
                class_id=0, class_name="person", confidence=0.96, bounding_box=IN_REGION
            ),
            NormalizedDetection(
                class_id=0, class_name="person", confidence=0.95, bounding_box=OUTSIDE
            ),
        ),
    )

    obs = pipeline.observe_frame(batch, region_configuration=bundle, event_id=str(uuid4()))
    gate = TemporalPpeCandidateGate(confirmation_frames=1, allow_mask=ppe.allows_mask)
    confirmed = gate.update(
        stream_id=batch.stream_id,
        session_id=batch.session_id,
        observed_at=batch.captured_at,
        active_track_ids=[o.track_id for o in obs.observations if o.type == "PERSON"],
        observations=[o for o in obs.observations if o.type == "PPE"],
        camera_configuration_version=bundle.configuration_version,
    )
    assert {(c.track_id, c.ppe_item) for c in confirmed} == {
        (1, "SAFETY_VEST"),
        (1, "BOOTS"),
        (1, "MASK"),
        (2, "HARD_HAT"),
    }

    parts, _ = encode_complete_tracked_frame(
        tracked_delivery_frame(obs, confirmed),
        scope_sha256="d" * 64,
        profile_sha256="b" * 64,
    )
    assert len(parts) == 1
    assert parts[0]["schemaVersion"] == "1.8.0"
    _v18_schema_validator().validate(parts[0])
    MaskTrackedObservationEvent.model_validate(parts[0])

    t1_ppe = [o for o in parts[0]["observations"] if o["type"] == "PPE" and o["trackId"] == 1]
    assert len(t1_ppe) == 8
    assert {(o["ppeItem"], o["status"]) for o in t1_ppe} == {
        ("HARD_HAT", "PRESENT"),
        ("SAFETY_VEST", "MISSING"),
        ("GLOVES", "PRESENT"),
        ("BOOTS", "MISSING"),
        ("GOGGLES", "PRESENT"),
        ("MASK", "MISSING"),
        ("FULL_BODY_HARNESS", "PRESENT"),
        ("LANYARD_HOOK", "PRESENT"),
    }
    assert all(
        o.get("regionId") == REGION_ONE and o.get("geometryVersion") == 1 and "scope" not in o
        for o in t1_ppe
    )

    t2_ppe = [o for o in parts[0]["observations"] if o["type"] == "PPE" and o["trackId"] == 2]
    assert len(t2_ppe) == 2
    assert {(o["ppeItem"], o["status"]) for o in t2_ppe} == {
        ("HARD_HAT", "MISSING"),
        ("MASK", "PRESENT"),
    }
    assert all(o.get("scope") == "CAMERA" and "regionId" not in o for o in t2_ppe)

    # Preview & overlay-metadata v1 stay strictly on 5 canonical wearer items while modelObjects
    # exposes raw Harness/Hook and Mask without the suppressed YOLOE face mask proposal.
    af = AnalysisFrame(
        frame=source_frame,
        observation=obs,
        configuration=bundle,
        ppe_region_id=REGION_ONE,
        confirmed_ppe_items=frozenset({(1, "SAFETY_VEST"), (1, "BOOTS"), (1, "MASK")}),
        raw_detections=batch,
    )
    forbidden_v1 = {"MASK", "FULL_BODY_HARNESS", "LANYARD_HOOK"}
    for pkt in (encode_overlay_metadata(af), encode_analysis_frame(af)):
        for det in pkt["detections"]:
            assert not (set(det["ppeStatus"]) & forbidden_v1)
            assert not (set(det["confirmedMissingItems"]) & forbidden_v1)
        raw_objs = pkt["modelObjects"]["detections"]
        assert {o["className"] for o in raw_objs} >= {
            "NO-Mask",
            "Mask",
            "fullbody-Harness",
            "Lanyard-Hook",
        }
        assert not any(o["classId"] == 11 and abs(o["confidence"] - 0.77) < 1e-6 for o in raw_objs)


@pytest.mark.anyio
async def test_association_and_region_boundary_guards_fail_closed() -> None:
    def _make_pipeline() -> Mf05Mf06Pipeline:
        ppe = _ppe_pipeline_for_runtime(
            experimental_model_profile=None,
            supplement_model_profile="nov26-12",
            supplement_emit_negatives=True,
            allow_mask=True,
            present_only_object_model_profile="yoloe-present-mhh-3",
            mask_supplement_model_profile="mask-two-class",
        )
        return Mf05Mf06Pipeline(
            tracker=IoUPersonTracker(),
            ppe=ppe,
            zones=RestrictedZonePipeline(),
            ppe_region_id=REGION_ONE,
            schema_version="1.1.0",
            tracked_v17=True,
            tracked_wire_version="1.8.0",
        )

    bundle = _make_v21_bundle()

    # 1) Overlapping two people competing for the same Harness/Hook boxes -> abstain (0 emitted).
    person_left = {"x1": 0.18, "y1": 0.2, "x2": 0.44, "y2": 0.8}
    person_right = {"x1": 0.26, "y1": 0.2, "x2": 0.52, "y2": 0.8}
    shared_harness = NormalizedDetection(
        class_id=1,
        class_name="safety harness",
        confidence=0.86,
        bounding_box={"x1": 0.30, "y1": 0.36, "x2": 0.40, "y2": 0.62},
    )
    shared_hook = NormalizedDetection(
        class_id=2,
        class_name="carabiner",
        confidence=0.85,
        bounding_box={"x1": 0.32, "y1": 0.40, "x2": 0.38, "y2": 0.48},
    )
    clear_left_hat = NormalizedDetection(
        class_id=1,
        class_name="Hardhat",
        confidence=0.92,
        bounding_box={"x1": 0.19, "y1": 0.21, "x2": 0.25, "y2": 0.30},
    )
    _, batch_overlap = await _composed_batch(
        core=(clear_left_hat,),
        mask_raw=(),
        yoloe_raw=(shared_harness, shared_hook),
        persons=(
            NormalizedDetection(
                class_id=0, class_name="person", confidence=0.96, bounding_box=person_left
            ),
            NormalizedDetection(
                class_id=0, class_name="person", confidence=0.95, bounding_box=person_right
            ),
        ),
        seq=1,
    )
    obs_overlap = _make_pipeline().observe_frame(
        batch_overlap, region_configuration=bundle, event_id=str(uuid4())
    )
    assert not [
        o
        for o in obs_overlap.observations
        if o.type == "PPE" and o.ppe_item in ("FULL_BODY_HARNESS", "LANYARD_HOOK")
    ]
    assert [
        (o.track_id, o.ppe_item, o.status) for o in obs_overlap.observations if o.type == "PPE"
    ] == [(1, "HARD_HAT", "PRESENT")]

    # 1b) Competitor OUTSIDE the polygon overlapping the same Harness/Hook -> also abstain.
    person_edge_in = {"x1": 0.35, "y1": 0.2, "x2": 0.58, "y2": 0.8}  # bottom-center x=0.465 (IN)
    person_edge_out = {"x1": 0.50, "y1": 0.2, "x2": 0.74, "y2": 0.8}  # bottom-center x=0.62 (OUT)
    border_harness = NormalizedDetection(
        class_id=1,
        class_name="safety harness",
        confidence=0.86,
        bounding_box={"x1": 0.51, "y1": 0.36, "x2": 0.57, "y2": 0.62},
    )
    border_hook = NormalizedDetection(
        class_id=2,
        class_name="carabiner",
        confidence=0.85,
        bounding_box={"x1": 0.52, "y1": 0.40, "x2": 0.56, "y2": 0.48},
    )
    _, batch_cross_boundary = await _composed_batch(
        core=(),
        mask_raw=(),
        yoloe_raw=(border_harness, border_hook),
        persons=(
            NormalizedDetection(
                class_id=0, class_name="person", confidence=0.96, bounding_box=person_edge_in
            ),
            NormalizedDetection(
                class_id=0, class_name="person", confidence=0.95, bounding_box=person_edge_out
            ),
        ),
        seq=6,
    )
    obs_cross = _make_pipeline().observe_frame(
        batch_cross_boundary, region_configuration=bundle, event_id=str(uuid4())
    )
    assert not [
        o
        for o in obs_cross.observations
        if o.type == "PPE" and o.ppe_item in ("FULL_BODY_HARNESS", "LANYARD_HOOK")
    ]

    # 2) Person strictly outside polygon with camera-scope MISSING + clear Harness/Hook ->
    #    0 Harness/Hook on wire and no mixed CAMERA/REGION scope on the track.
    _, batch_outside = await _composed_batch(
        core=(
            NormalizedDetection(
                class_id=2,
                class_name="NO-Hardhat",
                confidence=0.9,
                bounding_box={"x1": 0.74, "y1": 0.2, "x2": 0.86, "y2": 0.32},
            ),
        ),
        mask_raw=(
            NormalizedDetection(
                class_id=1,
                class_name="NO-Mask",
                confidence=0.89,
                bounding_box={"x1": 0.75, "y1": 0.25, "x2": 0.85, "y2": 0.35},
            ),
        ),
        yoloe_raw=(OUTSIDE_HARNESS_DET, OUTSIDE_HOOK_DET),
        persons=(
            NormalizedDetection(
                class_id=0, class_name="person", confidence=0.95, bounding_box=OUTSIDE
            ),
        ),
        seq=2,
    )
    pipe_outside = _make_pipeline()
    obs_outside = pipe_outside.observe_frame(
        batch_outside, region_configuration=bundle, event_id=str(uuid4())
    )
    gate_outside = TemporalPpeCandidateGate(confirmation_frames=1, allow_mask=True)
    confirmed_outside = gate_outside.update(
        stream_id=batch_outside.stream_id,
        session_id=batch_outside.session_id,
        observed_at=batch_outside.captured_at,
        active_track_ids=[1],
        observations=[o for o in obs_outside.observations if o.type == "PPE"],
        camera_configuration_version=bundle.configuration_version,
    )
    parts_outside, _ = encode_complete_tracked_frame(
        tracked_delivery_frame(obs_outside, confirmed_outside),
        scope_sha256="d" * 64,
        profile_sha256="b" * 64,
    )
    _v18_schema_validator().validate(parts_outside[0])
    MaskTrackedObservationEvent.model_validate(parts_outside[0])
    outside_ppe = [o for o in parts_outside[0]["observations"] if o["type"] == "PPE"]
    assert {(o["ppeItem"], o["status"]) for o in outside_ppe} == {
        ("HARD_HAT", "MISSING"),
        ("MASK", "MISSING"),
    }
    assert all(o.get("scope") == "CAMERA" and "regionId" not in o for o in outside_ppe)

    # 3) Region policy DISABLED -> 0 Harness/Hook and 0 regional PPE inside polygon.
    disabled_bundle = _make_v21_bundle(region_mode="DISABLED")
    _, batch_disabled = await _composed_batch(
        core=(
            NormalizedDetection(
                class_id=1,
                class_name="Hardhat",
                confidence=0.9,
                bounding_box={"x1": 0.25, "y1": 0.2, "x2": 0.4, "y2": 0.35},
            ),
        ),
        mask_raw=(
            NormalizedDetection(
                class_id=0,
                class_name="Mask",
                confidence=0.9,
                bounding_box={"x1": 0.28, "y1": 0.24, "x2": 0.38, "y2": 0.36},
            ),
        ),
        yoloe_raw=(HARNESS_DET, HOOK_DET),
        persons=(
            NormalizedDetection(
                class_id=0, class_name="person", confidence=0.95, bounding_box=IN_REGION
            ),
        ),
        seq=3,
    )
    obs_disabled = _make_pipeline().observe_frame(
        batch_disabled, region_configuration=disabled_bundle, event_id=str(uuid4())
    )
    assert [o for o in obs_disabled.observations if o.type == "PPE"] == []

    # 4) Absent or unassociated floating Harness/Hook -> 0 emitted (never inferred MISSING).
    floating_harness = NormalizedDetection(
        class_id=1,
        class_name="safety harness",
        confidence=0.88,
        bounding_box={"x1": 0.01, "y1": 0.01, "x2": 0.09, "y2": 0.09},
    )
    for seq_idx, yoloe_inputs in ((4, ()), (5, (floating_harness,))):
        _, batch_none = await _composed_batch(
            core=(),
            mask_raw=(),
            yoloe_raw=yoloe_inputs,
            persons=(
                NormalizedDetection(
                    class_id=0, class_name="person", confidence=0.95, bounding_box=IN_REGION
                ),
            ),
            seq=seq_idx,
        )
        obs_none = _make_pipeline().observe_frame(
            batch_none, region_configuration=bundle, event_id=str(uuid4())
        )
        assert not [
            o
            for o in obs_none.observations
            if o.type == "PPE" and o.ppe_item in ("FULL_BODY_HARNESS", "LANYARD_HOOK")
        ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("supplement_profile", "emit_negatives", "schema_version"),
    [
        (None, False, "1.0.0"),
        ("nov26-12", False, "1.1.0"),
        ("nov26-12", True, "1.1.0"),
    ],
)
async def test_legacy_v17_yoloe_without_mask_supplement_emits_present_only_mask_harness_hook(
    supplement_profile: str | None,
    emit_negatives: bool,
    schema_version: str,
) -> None:
    bundle, region_id = _make_v20_bundle()
    ppe = _ppe_pipeline_for_runtime(
        experimental_model_profile=None,
        supplement_model_profile=supplement_profile,  # type: ignore[arg-type]
        supplement_emit_negatives=emit_negatives,
        allow_mask=False,
        present_only_object_model_profile="yoloe-present-mhh-3",
        mask_supplement_model_profile=None,
    )
    assert ppe.allows_mask is False
    assert "MASK" not in ppe.supported_items
    assert ppe.regional_presence_enabled is True
    assert ppe.regional_presence_includes_mask is True

    pipeline = Mf05Mf06Pipeline(
        tracker=IoUPersonTracker(),
        ppe=ppe,
        zones=RestrictedZonePipeline(),
        ppe_region_id=region_id,
        schema_version=schema_version,  # type: ignore[arg-type]
        tracked_v17=True,
        tracked_wire_version="1.7.0",
    )

    frame = _frame(1, datetime(2026, 12, 6, 5, 10, 1, tzinfo=UTC)).model_copy(
        update={"camera_external_id": bundle.camera_external_id}
    )
    yoloe_raw = (
        NormalizedDetection(
            class_id=0,
            class_name="face mask",
            confidence=0.81,
            bounding_box={"x1": 0.28, "y1": 0.24, "x2": 0.38, "y2": 0.36},
        ),
        HARNESS_DET,
        HOOK_DET,
        # Proposals on outside person must not leak onto CAMERA scope.
        NormalizedDetection(
            class_id=0,
            class_name="face mask",
            confidence=0.83,
            bounding_box={"x1": 0.75, "y1": 0.24, "x2": 0.85, "y2": 0.36},
        ),
        OUTSIDE_HARNESS_DET,
        OUTSIDE_HOOK_DET,
    )
    yoloe_adapter = PresentOnlyObjectSupplementDetector(
        FakeDetector(yoloe_raw, sha="e" * 64),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="f" * 64,
        include_mask=True,
    )
    supplement = (
        CompositeSupplementalDetector(
            (
                Nov26SupplementDetector(FakeDetector(()), emit_negatives=emit_negatives),
                yoloe_adapter,
            )
        )
        if supplement_profile == "nov26-12"
        else yoloe_adapter
    )
    detector = PersonAnchoredPpeDetector(
        ppe=SupplementalPpeDetector(
            core=FakeDetector(
                (
                    NormalizedDetection(
                        class_id=1,
                        class_name="Hardhat",
                        confidence=0.92,
                        bounding_box={"x1": 0.25, "y1": 0.2, "x2": 0.4, "y2": 0.35},
                    ),
                    NormalizedDetection(
                        class_id=2,
                        class_name="NO-Hardhat",
                        confidence=0.9,
                        bounding_box={"x1": 0.74, "y1": 0.2, "x2": 0.86, "y2": 0.32},
                    ),
                )
            ),
            supplement=supplement,
        ),
        persons=FakeDetector(
            (
                NormalizedDetection(
                    class_id=0, class_name="person", confidence=0.96, bounding_box=IN_REGION
                ),
                NormalizedDetection(
                    class_id=0, class_name="person", confidence=0.95, bounding_box=OUTSIDE
                ),
            ),
            sha="a" * 64,
        ),
    )
    batch = await detector.detect(frame)
    obs = pipeline.observe_frame(batch, region_configuration=bundle, event_id=str(uuid4()))

    gate = TemporalPpeCandidateGate(confirmation_frames=1, allow_mask=False)
    confirmed = gate.update(
        stream_id=batch.stream_id,
        session_id=batch.session_id,
        observed_at=batch.captured_at,
        active_track_ids=[o.track_id for o in obs.observations if o.type == "PERSON"],
        observations=[o for o in obs.observations if o.type == "PPE"],
        camera_configuration_version=bundle.configuration_version,
    )
    assert [(c.track_id, c.ppe_item) for c in confirmed] == [(2, "HARD_HAT")]

    parts, _ = encode_complete_tracked_frame(
        tracked_delivery_frame(obs, confirmed),
        scope_sha256="d" * 64,
        profile_sha256="b" * 64,
    )
    assert len(parts) == 1
    assert parts[0]["schemaVersion"] == "1.7.0"
    _v17_schema_validator().validate(parts[0])
    TrackedObservationEvent.model_validate(parts[0])

    t1_ppe = [o for o in parts[0]["observations"] if o["type"] == "PPE" and o["trackId"] == 1]
    assert {(o["ppeItem"], o["status"]) for o in t1_ppe} == {
        ("HARD_HAT", "PRESENT"),
        ("MASK", "PRESENT"),
        ("FULL_BODY_HARNESS", "PRESENT"),
        ("LANYARD_HOOK", "PRESENT"),
    }
    assert all("regionId" in o and "scope" not in o for o in t1_ppe)
    assert all(
        o["status"] == "PRESENT"
        for o in t1_ppe
        if o["ppeItem"] in ("MASK", "FULL_BODY_HARNESS", "LANYARD_HOOK")
    )

    t2_ppe = [o for o in parts[0]["observations"] if o["type"] == "PPE" and o["trackId"] == 2]
    assert {(o["ppeItem"], o["status"]) for o in t2_ppe} == {("HARD_HAT", "MISSING")}
    assert all(o.get("scope") == "CAMERA" and "regionId" not in o for o in t2_ppe)


@pytest.mark.anyio
async def test_nontracked_legacy_v11_pipeline_with_yoloe_never_emits_regional_supplementals() -> (
    None
):
    from smartsite_ai.domain.regions import CameraRegionConfiguration

    region_cfg = CameraRegionConfiguration.from_wire_bytes(
        json.dumps(
            {
                "schemaVersion": "1.0.0",
                "configurationVersion": 1,
                "cameraExternalId": "CAM-MASK-01",
                "regions": [
                    {
                        "regionId": REGION_ONE,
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
    ppe = _ppe_pipeline_for_runtime(
        experimental_model_profile=None,
        supplement_model_profile="nov26-12",
        supplement_emit_negatives=True,
        allow_mask=False,
        present_only_object_model_profile="yoloe-present-mhh-3",
        mask_supplement_model_profile=None,
    )
    pipeline = Mf05Mf06Pipeline(
        tracker=IoUPersonTracker(),
        ppe=ppe,
        zones=RestrictedZonePipeline(),
        ppe_region_id=REGION_ONE,
        schema_version="1.1.0",
        tracked_v17=False,
    )
    frame = _frame(1, datetime(2026, 12, 6, 5, 20, 1, tzinfo=UTC))
    detector = PersonAnchoredPpeDetector(
        ppe=SupplementalPpeDetector(
            core=FakeDetector(
                (
                    NormalizedDetection(
                        class_id=1,
                        class_name="Hardhat",
                        confidence=0.92,
                        bounding_box={"x1": 0.25, "y1": 0.2, "x2": 0.4, "y2": 0.35},
                    ),
                )
            ),
            supplement=CompositeSupplementalDetector(
                (
                    Nov26SupplementDetector(FakeDetector(()), emit_negatives=True),
                    PresentOnlyObjectSupplementDetector(
                        FakeDetector(
                            (
                                NormalizedDetection(
                                    class_id=0,
                                    class_name="face mask",
                                    confidence=0.81,
                                    bounding_box={"x1": 0.28, "y1": 0.24, "x2": 0.38, "y2": 0.36},
                                ),
                                HARNESS_DET,
                                HOOK_DET,
                            ),
                            sha="e" * 64,
                        ),
                        prompt_class_map=_PROMPTS_3,
                        prompt_embedding_sha256="f" * 64,
                        include_mask=True,
                    ),
                )
            ),
        ),
        persons=FakeDetector(
            (
                NormalizedDetection(
                    class_id=0, class_name="person", confidence=0.96, bounding_box=IN_REGION
                ),
            ),
            sha="a" * 64,
        ),
    )
    batch = await detector.detect(frame)
    event = pipeline.process(batch, region_configuration=region_cfg, event_id=str(uuid4()))
    assert event is not None
    assert [(o.ppe_item, o.status) for o in event.observations if o.type == "PPE"] == [
        ("HARD_HAT", "PRESENT")
    ]


@pytest.mark.anyio
async def test_fall_gear_detail_preserves_full_frame_and_remaps_only_missing_class() -> None:
    frame = _frame(1, datetime(2026, 12, 6, 5, 0, 1, tzinfo=UTC))
    frame = frame.model_copy(update={"width": 8, "height": 8, "payload": bytes(range(192))})

    corners = []

    class Detail:
        async def detect(self, source):
            if source.width == 8:
                return await FakeDetector((HARNESS_DET,)).detect(source)
            assert source.width == source.height == 5
            assert len(source.payload) == 75
            corners.append(source.payload[0])
            rows = (HOOK_DET, HOOK_DET, OUTSIDE_HARNESS_DET) if source.payload[0] == 81 else ()
            return await FakeDetector(rows).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="f" * 64,
        fall_gear_detail=True,
    )
    for i in range(4):
        result = await detector.detect(frame.model_copy(update={"sequence_number": i * 8}))
        assert len(corners) == i + 1
        if i < 3:
            assert [r.class_id for r in result.detections] == [13]
    assert corners == [0, 72, 9, 81]
    assert [r.class_id for r in result.detections] == [13, 14]
    assert result.detections[0].bounding_box == HARNESS_DET.bounding_box
    assert result.detections[1].bounding_box.x1 == pytest.approx((3 + 5 * 0.26) / 8)
    assert result.detections[1].bounding_box.y2 == pytest.approx((3 + 5 * 0.48) / 8)


@pytest.mark.anyio
async def test_fall_gear_detail_rejects_changed_artifact() -> None:
    frame = _frame(1, datetime(2026, 12, 6, 5, 0, 1, tzinfo=UTC))
    frame = frame.model_copy(update={"width": 8, "height": 8, "payload": bytes(192)})

    class Changed:
        async def detect(self, source):
            return await FakeDetector((), sha=("a" if source.width == 8 else "b") * 64).detect(
                source
            )

    detector = PresentOnlyObjectSupplementDetector(
        Changed(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="f" * 64,
        fall_gear_detail=True,
    )
    with pytest.raises(ValueError, match="Detail model changed"):
        await detector.detect(frame)


@pytest.mark.anyio
async def test_detail_limits_nested_hook_to_localized_box_and_preserves_other_items() -> None:
    frame = _frame(1, datetime(2026, 12, 6, 5, 0, 1, tzinfo=UTC))
    outer = NormalizedDetection(
        class_id=2, class_name="carabiner", confidence=0.90, bounding_box=IN_REGION
    )
    rows = (HARNESS_DET, outer, HOOK_DET, OUTSIDE_HOOK_DET)
    for detail in (False, True):
        detector = PresentOnlyObjectSupplementDetector(
            FakeDetector(rows),
            prompt_class_map=_PROMPTS_3,
            prompt_embedding_sha256="f" * 64,
            fall_gear_detail=detail,
        )
        result = await detector.detect(frame)
        expected = (HARNESS_DET, HOOK_DET, OUTSIDE_HOOK_DET) if detail else rows
        assert sorted((d.bounding_box for d in result.detections), key=lambda b: b.x1) == sorted(
            (d.bounding_box for d in expected), key=lambda b: b.x1
        )


@pytest.mark.anyio
async def test_detail_rejects_weak_and_oversized_hook_without_blocking_recovery() -> None:
    frame = _frame(1, datetime(2026, 12, 6, 5, 0, 1, tzinfo=UTC))
    frame = frame.model_copy(update={"width": 8, "height": 8, "payload": bytes(192)})
    large = NormalizedDetection(
        class_id=2, class_name="carabiner", confidence=0.75, bounding_box=IN_REGION
    )
    weak = HOOK_DET.model_copy(update={"confidence": 0.40})

    class Detail:
        async def detect(self, source):
            rows = (HARNESS_DET, large, weak) if source.width == 8 else (large, weak, HOOK_DET)
            return await FakeDetector(rows).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="f" * 64,
        fall_gear_detail=True,
    )
    result = await detector.detect(frame)
    assert [(d.class_id, d.confidence) for d in result.detections] == [(13, 0.84), (14, 0.82)]
    assert result.detections[1].bounding_box.x1 == pytest.approx(0.26 * 5 / 8)


@pytest.mark.anyio
async def test_detail_drops_hook_cut_by_artificial_edge_without_gear_context() -> None:
    frame = _frame(1, datetime(2026, 12, 6, 5, 0, 1, tzinfo=UTC))
    frame = frame.model_copy(update={"width": 8, "height": 8, "payload": bytes(192)})
    clipped = NormalizedDetection(
        class_id=2,
        class_name="carabiner",
        confidence=0.94,
        bounding_box={"x1": 0.5, "y1": 0.2, "x2": 0.9999, "y2": 0.9},
    )
    for context in ((), (HARNESS_DET,), (OUTSIDE_HARNESS_DET,)):

        class Detail:
            async def detect(self, source, context=context):
                return await FakeDetector(context if source.width == 8 else (clipped,)).detect(
                    source
                )

        detector = PresentOnlyObjectSupplementDetector(
            Detail(),
            prompt_class_map=_PROMPTS_3,
            prompt_embedding_sha256="f" * 64,
            fall_gear_detail=True,
        )
        result = await detector.detect(frame)
        expected = [13, 14] if context == (HARNESS_DET,) else ([13] if context else [])
        assert sorted(d.class_id for d in result.detections) == expected
