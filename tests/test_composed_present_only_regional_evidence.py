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
@pytest.mark.parametrize("reverse", [False, True])
async def test_paired_confusers_do_not_emit_hook_or_replace_core(reverse):
    core = (
        NormalizedDetection(
            class_id=1,
            class_name="Hardhat",
            confidence=0.92,
            bounding_box={"x1": 0.25, "y1": 0.1, "x2": 0.4, "y2": 0.2},
        ),
        NormalizedDetection(
            class_id=4,
            class_name="NO-Safety Vest",
            confidence=0.87,
            bounding_box=HARNESS_DET.bounding_box,
        ),
    )
    eyewear = NormalizedDetection(
        class_id=4,
        class_name="goggles",
        confidence=0.89,
        bounding_box={"x1": 0.27, "y1": 0.22, "x2": 0.39, "y2": 0.29},
    )
    false_hook = HOOK_DET.model_copy(update={"bounding_box": eyewear.bounding_box})
    gear = (HOOK_DET, false_hook, HARNESS_DET)
    _, batch = await _composed_batch(
        core=core,
        nov26_raw=(eyewear,),
        mask_raw=(),
        yoloe_raw=gear[::-1] if reverse else gear,
        persons=(
            NormalizedDetection(
                class_id=0, class_name="person", confidence=0.95, bounding_box=IN_REGION
            ),
        ),
    )
    assert tuple(d for d in batch.detections if 1 <= d.class_id <= 4) == core
    assert [d.bounding_box for d in batch.detections if d.class_id == 9] == [eyewear.bounding_box]
    assert [d.bounding_box for d in batch.detections if d.class_id == 14] == [HOOK_DET.bounding_box]
    assert not any(d.class_id == 6 for d in batch.detections)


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

    # Return the same physical hook in tile coordinates. Repeating normalized
    # full-frame boxes on a smaller crop would create unrelated objects.
    class SameScene:
        async def detect(self, source):
            if source.width == frame.width:
                return await FakeDetector(rows).detect(source)
            b = HOOK_DET.bounding_box
            tile_box = type(b)(
                x1=b.x1 * frame.width / source.width,
                x2=b.x2 * frame.width / source.width,
                y1=b.y1 * frame.height / source.height,
                y2=b.y2 * frame.height / source.height,
            )
            return await FakeDetector(
                (HOOK_DET.model_copy(update={"bounding_box": tile_box}),)
            ).detect(source)

    for detail in (False, True):
        detector = PresentOnlyObjectSupplementDetector(
            SameScene(),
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
async def test_detail_keeps_tight_hook_before_confidence_deduplication() -> None:
    frame = _frame(1, datetime(2026, 12, 6, 5, 0, 1, tzinfo=UTC))
    frame = frame.model_copy(update={"width": 80, "height": 80, "payload": bytes(19200)})
    outer = NormalizedDetection(
        class_id=2, class_name="carabiner", confidence=0.96, bounding_box=IN_REGION
    )

    class Detail:
        async def detect(self, source):
            duplicate = HOOK_DET.model_copy(update={"confidence": 0.70})
            rows = (
                (HARNESS_DET,)
                if source.width == 80
                else (outer, duplicate, HOOK_DET, OUTSIDE_HOOK_DET)
            )
            return await FakeDetector(rows).detect(source)

    result = await PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="f" * 64,
        fall_gear_detail=True,
    ).detect(frame)
    assert sorted((d.class_id, d.confidence) for d in result.detections) == [
        (13, 0.84),
        (14, 0.82),
        (14, 0.83),
    ]
    assert sorted(
        d.bounding_box.x1 for d in result.detections if d.class_id == 14
    ) == pytest.approx([0.26 * 5 / 8, 0.74 * 5 / 8])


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
        expected = [13, 14] if context == (HARNESS_DET,) else [13] if context else []
        assert sorted(d.class_id for d in result.detections) == expected


@pytest.mark.anyio
@pytest.mark.parametrize("near", [False, True])
async def test_cut_hook_uses_same_crop_harness_in_source_coordinates(near):
    frame = _frame(1, datetime(2026, 12, 6, 5, 0, 1, tzinfo=UTC))
    frame = frame.model_copy(update={"width": 80, "height": 80, "payload": bytes(19200)})
    clipped = HOOK_DET.model_copy(
        update={"bounding_box": HOOK_DET.bounding_box.model_copy(update={"x1": 0.8, "x2": 1.0})}
    )
    harness = OUTSIDE_HARNESS_DET if near else HARNESS_DET

    class Detail:
        async def detect(self, source):
            return await FakeDetector(() if source.width == 80 else (clipped, harness)).detect(
                source
            )

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="f" * 64,
        fall_gear_detail=True,
    )
    result = await detector.detect(frame)
    assert sorted(d.class_id for d in result.detections) == ([13, 14] if near else [13])


@pytest.mark.anyio
@pytest.mark.parametrize("class_id", [5, 6, 9, 10])
async def test_composed_detector_suppresses_only_same_center_duplicates(class_id):
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC))
    names = dict(UNIFIED_PPE_15_PROFILE.class_map)

    def obj(cid, x, score):
        return NormalizedDetection(
            class_id=cid,
            class_name=names[cid],
            confidence=score,
            bounding_box={"x1": x, "y1": 0.25, "x2": x + 0.20, "y2": 0.35},
        )

    core = (obj(1, 0.1, 0.8), obj(3, 0.2, 0.9))
    weak = obj(class_id, 0.205, 0.62)
    strong = obj(class_id, 0.20, 0.91)
    neighbor = obj(class_id, 0.26, 0.77)
    opposite = obj(class_id + 1 if class_id % 2 else class_id - 1, 0.20, 0.74)
    result = await SupplementalPpeDetector(
        core=FakeDetector(core), supplement=FakeDetector((weak, neighbor, opposite, strong))
    ).detect(frame)
    fused, *rest = result.detections
    assert rest == [core[1], core[0], neighbor, opposite]
    assert fused.confidence == strong.confidence
    assert fused.class_id == class_id
    expected = (0.205 * 0.62 + 0.20 * 0.91) / (0.62 + 0.91)
    assert fused.bounding_box.x1 == pytest.approx(expected)
    assert fused.bounding_box.x2 == pytest.approx(expected + 0.20)


@pytest.mark.anyio
@pytest.mark.parametrize("score", [0.35, 0.46, 0.50])
@pytest.mark.parametrize("edge", ["tile", "source", "complete"])
async def test_weak_harness_cut_at_artificial_seam_does_not_count(edge, score):
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC)).model_copy(
        update={"width": 80, "height": 80, "payload": bytes(19200)}
    )
    bounds = {"tile": (0.6, 1.0), "source": (0, 0.4), "complete": (0.3, 0.7)}
    x1, x2 = bounds[edge]
    belt = HARNESS_DET.model_copy(
        update={
            "confidence": score,
            "bounding_box": HARNESS_DET.bounding_box.model_copy(update={"x1": x1, "x2": x2}),
        }
    )

    class Detail:
        async def detect(self, source):
            return await FakeDetector((belt,) if source.width == 50 else ()).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="a" * 64,
        fall_gear_detail=True,
        paired_hook_detail=True,
    )
    result = await detector.detect(frame)
    expected = [] if edge == "tile" and score < 0.5 else [13]
    assert [d.class_id for d in result.detections] == expected


@pytest.mark.anyio
@pytest.mark.parametrize("score", [0.29, 0.45, 0.5])
async def test_rejected_seam_harness_cannot_support_a_hook(score):
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC)).model_copy(
        update={"width": 80, "height": 80, "payload": bytes(19200)}
    )
    belt = HARNESS_DET.model_copy(
        update={
            "confidence": score,
            "bounding_box": HARNESS_DET.bounding_box.model_copy(update={"x1": 0.2, "x2": 1.0}),
        }
    )

    class Detail:
        async def detect(self, source):
            return await FakeDetector((belt, HOOK_DET) if source.width == 50 else ()).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="a" * 64,
        fall_gear_detail=True,
        paired_hook_detail=True,
    )
    result = await detector.detect(frame)
    assert {d.class_id for d in result.detections} == ({13, 14} if score >= 0.5 else set())


@pytest.mark.anyio
@pytest.mark.parametrize("source_kind", ["corner", "partial", "tile", "clipped", "ambiguous"])
@pytest.mark.parametrize("score", [0.289, 0.40])
async def test_weak_belt_alone_cannot_validate_a_hook(source_kind, score):
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC)).model_copy(
        update={"width": 80, "height": 80, "payload": bytes(19200)}
    )
    belt = HARNESS_DET.model_copy(
        update={
            "confidence": score,
            "bounding_box": HARNESS_DET.bounding_box.model_copy(
                update={"x1": 0.0, "y1": 0.0, "x2": 0.95, "y2": 0.96}
            ),
        }
    )
    edge = HOOK_DET.model_copy(
        update={"bounding_box": HOOK_DET.bounding_box.model_copy(update={"x1": 0.0, "x2": 0.12})}
    )

    class Detail:
        async def detect(self, source):
            if source.width == 80:
                rows = {
                    "corner": (belt,),
                    "partial": (belt, edge),
                    "tile": (),
                    "clipped": (),
                    "ambiguous": (),
                }
            else:
                rows = {
                    "corner": (HOOK_DET,),
                    "partial": (),
                    "tile": (belt, HOOK_DET),
                    "clipped": (belt, edge),
                    "ambiguous": (belt, belt, HOOK_DET),
                }
            return await FakeDetector(rows[source_kind]).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="a" * 64,
        fall_gear_detail=True,
        paired_hook_detail=True,
    )
    result = await detector.detect(frame)
    expected = score >= 0.4 or source_kind == "tile"
    assert {d.class_id for d in result.detections} == ({13, 14} if expected else {13})


@pytest.mark.anyio
@pytest.mark.parametrize("paired", [True, False])
async def test_paired_mode_requires_support_for_partial_source_hook(paired):
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC))
    frame = frame.model_copy(update={"width": 80, "height": 80, "payload": bytes(19200)})
    edge = HOOK_DET.model_copy(
        update={"bounding_box": HOOK_DET.bounding_box.model_copy(update={"x1": 0.0, "x2": 0.12})}
    )
    local = HARNESS_DET.model_copy(
        update={"bounding_box": HARNESS_DET.bounding_box.model_copy(update={"x1": 0.0})}
    )

    class Detail:
        async def detect(self, source):
            rows = (edge, local if paired else OUTSIDE_HARNESS_DET) if source.width == 80 else ()
            return await FakeDetector(rows).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="a" * 64,
        fall_gear_detail=True,
        paired_hook_detail=True,
    )
    result = await detector.detect(frame)
    assert [d.class_id for d in result.detections] == ([13, 14] if paired else [13])


@pytest.mark.anyio
@pytest.mark.parametrize("position", ["straddle", "away", "clipped", "weak"])
@pytest.mark.parametrize("belt_score", [0.29, 0.85])
async def test_paired_side_detail_needs_local_harness_edge(position, belt_score):
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC))
    frame = frame.model_copy(update={"width": 200, "height": 200, "payload": bytes(120000)})
    widths = []

    class Detail:
        async def detect(self, source):
            widths.append(source.width)
            if source.width == 200:
                belt = HARNESS_DET.model_copy(update={"confidence": belt_score})
                return await FakeDetector((belt,)).detect(source)
            if source.width != 66:
                return await FakeDetector(()).detect(source)
            x1, x2 = {"away": (0.1, 0.2), "clipped": (0.0, 0.56)}.get(position, (0.34, 0.56))
            hook = HOOK_DET.model_copy(
                update={
                    "bounding_box": type(HOOK_DET.bounding_box)(x1=x1, y1=0.35, x2=x2, y2=0.52),
                    "confidence": 0.49 if position == "weak" else 0.82,
                }
            )
            return await FakeDetector((hook,)).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="a" * 64,
        fall_gear_detail=True,
        paired_hook_detail=True,
    )
    for n in range(10):
        result = await detector.detect(frame.model_copy(update={"sequence_number": n + 1}))
        if n >= 8:
            expected = {13, 14} if position == "straddle" else {13}
            assert {d.class_id for d in result.detections} == expected
            assert len(result.detections) == len(expected)
            if position == "straddle":
                hook = next(d for d in result.detections if d.class_id == 14)
                assert hook.bounding_box.x1 == pytest.approx(
                    (0.24 if n == 8 else 0.42) - 0.16 * 0.33
                )
    assert widths == [200, 125] * 4 + [200, 100] * 4 + [200, 66] * 2


@pytest.mark.anyio
@pytest.mark.parametrize("clipped,weak", [(True, False), (False, True), (False, False)])
async def test_center_recovers_pair_when_full_frame_misses_harness(clipped, weak):
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC))
    frame = frame.model_copy(update={"width": 200, "height": 200, "payload": bytes(120000)})
    widths = []

    class Detail:
        async def detect(self, source):
            widths.append(source.width)
            if source.width == 200 or len(widths) <= 16:
                return await FakeDetector(()).detect(source)
            harness = HARNESS_DET.model_copy(
                update={
                    "confidence": 0.44 if weak else 0.81,
                    "bounding_box": type(HARNESS_DET.bounding_box)(
                        x1=0 if clipped else 0.2, y1=0.1, x2=0.8, y2=0.9
                    ),
                }
            )
            return await FakeDetector((harness, HOOK_DET)).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="a" * 64,
        fall_gear_detail=True,
        paired_hook_detail=True,
    )
    for n in range(10):
        result = await detector.detect(frame.model_copy(update={"sequence_number": n + 1}))
        if n >= 8:
            assert sorted(d.class_id for d in result.detections) == (
                [] if clipped or weak else [13, 14]
            )
            if not clipped and not weak:
                size = widths[-1]
                assert next(
                    d for d in result.detections if d.class_id == 13
                ).bounding_box.x1 == pytest.approx(((200 - size) // 2 + size * 0.2) / 200)
    assert widths == [200, 125] * 4 + [200, 100] * 4 + [200, 125, 200, 75]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "mode", ["pair", "alone", "ambiguous", "weak", "different", "high", "seen"]
)
async def test_clipped_center_hook_requires_matching_complete_view_and_one_harness(mode):
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC))
    frame = frame.model_copy(update={"width": 240, "height": 240, "payload": bytes(240 * 240 * 3)})
    widths = []

    def located(row, coords, score):
        x1, y1, x2, y2 = coords
        return row.model_copy(
            update={
                "confidence": score,
                "bounding_box": type(row.bounding_box)(x1=x1, y1=y1, x2=x2, y2=y2),
            }
        )

    class Detail:
        async def detect(self, source):
            widths.append(source.width)
            rows = []
            if source.width == 240 and mode == "seen":
                rows = [located(HOOK_DET, (0.64, 0.50, 0.70, 0.55), 0.85)]
            if source.width == 90:
                rows = [located(HOOK_DET, (0.87, 0.5, 1, 0.62), 0.53)]
            if source.width == 160:
                hook = located(HOOK_DET, (0.71, 0.5, 0.79, 0.57), 0.49 if mode == "weak" else 0.52)
                if mode == "different":
                    hook = located(HOOK_DET, (0.6, 0.5, 0.68, 0.57), 0.8)
                rows = [hook]
                if mode != "alone":
                    rows.append(
                        located(
                            HARNESS_DET, (0.21, 0.34 if mode != "high" else 0.58, 0.46, 0.76), 0.45
                        )
                    )
                if mode == "ambiguous":
                    rows.append(located(HARNESS_DET, (0.48, 0.34, 0.67, 0.76), 0.85))
            return await FakeDetector(tuple(rows)).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="a" * 64,
        fall_gear_detail=True,
        paired_hook_detail=True,
    )
    for n in range(10):
        result = await detector.detect(frame.model_copy(update={"sequence_number": n + 1}))
    assert len(widths) == (20 if mode == "seen" else 21)
    hooks = [row for row in result.detections if row.class_id == 14]
    assert len(hooks) == int(mode in ("pair", "seen"))
    if mode == "pair":
        assert hooks[0].bounding_box.x2 == pytest.approx((40 + 0.79 * 160) / 240)


@pytest.mark.anyio
@pytest.mark.parametrize("bottom", [False, True])
@pytest.mark.parametrize("support", ["matched", "wrong", "weak-cut", "strong-cut"])
async def test_off_center_seam_recheck_follows_fragment_but_requires_same_belt(bottom, support):
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC)).model_copy(
        update={
            "width": 240,
            "height": 240,
            "payload": b"".join(bytes([i]) * 720 for i in range(240)),
        }
    )
    origins = []

    def located(row, x1, y1, x2, y2):
        if bottom:
            y1, y2 = 1 - y2, 1 - y1
        return row.model_copy(
            update={"bounding_box": type(row.bounding_box)(x1=x1, y1=y1, x2=x2, y2=y2)}
        )

    class Detail:
        async def detect(self, source):
            rows = ()
            if source.width == 240:
                rows = (located(HARNESS_DET, 0.30, 0.02, 0.45, 0.30),)
            elif source.width == 120 and source.sequence_number == 7 + int(bottom):
                rows = (located(HOOK_DET, 0, 0.16, 0.04, 0.24),)
            elif source.width == 160:
                origins.append(source.payload[0])
                if source.payload[0] == (80 if bottom else 0):
                    belt = (
                        located(HARNESS_DET, 0.60, 0.03, 0.82, 0.45)
                        if support == "wrong"
                        else located(HARNESS_DET, 0.20, 0.03, 0.425, 0.45)
                    )
                    if support.endswith("-cut"):
                        belt = located(HARNESS_DET, 0, 0.03, 0.425, 0.45).model_copy(
                            update={"confidence": 0.46 if support == "weak-cut" else 0.8}
                        )
                    rows = (belt, located(HOOK_DET, 0.49, 0.12, 0.535, 0.18))
            return await FakeDetector(rows).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="a" * 64,
        fall_gear_detail=True,
        paired_hook_detail=True,
    )
    for n in range(7 + int(bottom)):
        result = await detector.detect(frame.model_copy(update={"sequence_number": n + 1}))
    assert origins == [80 if bottom else 0]
    hooks = [row.bounding_box for row in result.detections if row.class_id == 14]
    assert len(hooks) == int(support in ("matched", "strong-cut"))
    if hooks:
        assert hooks[0].y1 == pytest.approx(0.88 if bottom else 0.08)


@pytest.mark.anyio
@pytest.mark.parametrize("shifted", [False, True])
@pytest.mark.parametrize("other_hook", [False, True])
async def test_corner_seam_recheck_must_keep_the_same_harness(shifted, other_hook):
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC)).model_copy(
        update={"width": 240, "height": 240, "payload": bytes(240 * 240 * 3)}
    )

    def located(row, x1, y1, x2, y2):
        return row.model_copy(
            update={"bounding_box": type(row.bounding_box)(x1=x1, y1=y1, x2=x2, y2=y2)}
        )

    class Detail:
        async def detect(self, source):
            rows = ()
            if source.width == 240:
                rows = (located(HARNESS_DET, 0.31, 0.41, 0.46, 0.66),)
                if other_hook:
                    rows += (OUTSIDE_HOOK_DET,)
            elif source.width == 120 and source.sequence_number == 8:
                rows = (located(HOOK_DET, 0.275, 0, 0.38, 0.09),)
            elif source.width == 160:
                belt = (
                    located(HARNESS_DET, 0.21, 0.34, 0.46, 0.76)
                    if not shifted
                    else located(HARNESS_DET, 0.8, 0.34, 0.95, 0.76)
                )
                rows = (belt, located(HOOK_DET, 0.71, 0.5, 0.79, 0.57))
            return await FakeDetector(rows).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="a" * 64,
        fall_gear_detail=True,
        paired_hook_detail=True,
    )
    for n in range(8):
        result = await detector.detect(frame.model_copy(update={"sequence_number": n + 1}))
    hooks = [row.bounding_box for row in result.detections if row.class_id == 14]
    assert len(hooks) == int(other_hook) + int(not shifted)
    if not shifted:
        assert any(box.x1 == pytest.approx(0.64) for box in hooks)
    assert sum(row.class_id == 13 for row in result.detections) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("other", [False, True])
async def test_recheck_includes_nearby_harness_outside_center_without_borrowing_another(other):
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC)).model_copy(
        update={"width": 180, "height": 180, "payload": bytes(range(180)) * 540}
    )

    def row(d, coords):
        x1, y1, x2, y2 = coords
        return d.model_copy(
            update={"bounding_box": type(d.bounding_box)(x1=x1, y1=y1, x2=x2, y2=y2)}
        )

    left = (0.02, 0.25, 0.14, 0.55)
    right = (0.34, 0.25, 0.46, 0.55)
    belts = [left, right] if other else [left]
    origins = []

    class Detail:
        async def detect(self, source):
            rows = []
            if source.width == 180:
                rows = [row(HARNESS_DET, belt) for belt in belts]
            elif source.width == 90 and source.sequence_number == 5:
                rows = [row(HOOK_DET, (0.38, 0.92, 0.50, 1))]
            elif source.width == 120:
                origin = source.payload[0] // 3
                origins.append(origin)

                def crop(box):
                    return [
                        (v * 180 - (origin if i % 2 == 0 else 30)) / 120 for i, v in enumerate(box)
                    ]

                rows = [row(HARNESS_DET, crop(belt)) for belt in belts if belt[0] * 180 >= origin]
                rows.append(row(HOOK_DET, crop((0.19, 0.46, 0.25, 0.51))))
            return await FakeDetector(tuple(rows)).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="a" * 64,
        fall_gear_detail=True,
        paired_hook_detail=True,
    )
    for n in range(5):
        result = await detector.detect(frame.model_copy(update={"sequence_number": n + 1}))
    assert origins == [0]
    hooks = [d for d in result.detections if d.class_id == 14]
    assert len(hooks) == int(not other)
    if hooks:
        assert hooks[0].bounding_box.x1 == pytest.approx(0.19)


@pytest.mark.anyio
async def test_side_detail_visits_both_harnesses_despite_reversed_confidence_order():
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC))
    frame = frame.model_copy(
        update={"width": 200, "height": 200, "payload": bytes(range(200)) * 600}
    )
    left = HARNESS_DET
    right = left.model_copy(
        update={"bounding_box": left.bounding_box.model_copy(update={"x1": 0.64, "x2": 0.82})}
    )
    starts = []

    class Detail:
        async def detect(self, source):
            if source.width == 66:
                starts.append(source.payload[0])
            score = 0.83 if source.sequence_number <= 10 else 0.85
            rows = (left, right.model_copy(update={"confidence": score}))
            return await FakeDetector(rows if source.width == 200 else ()).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="a" * 64,
        fall_gear_detail=True,
        paired_hook_detail=True,
    )
    for n in range(20):
        await detector.detect(frame.model_copy(update={"sequence_number": n + 1}))
    assert starts == [(x - 33) * 3 % 200 for x in (48, 84, 128, 164)]


@pytest.mark.anyio
@pytest.mark.parametrize("change", ["stable", "left_disappears", "right_moves"])
async def test_second_side_uses_current_belt_even_if_other_belt_disappears(change):
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC)).model_copy(
        update={"width": 200, "height": 200, "payload": bytes(range(200)) * 600}
    )
    starts = []

    class Detail:
        async def detect(self, source):
            rows = ()
            if source.width == 200:
                last = source.sequence_number == 20
                shift = 0.02 if last and change == "right_moves" else 0
                right = HARNESS_DET.model_copy(
                    update={
                        "bounding_box": HARNESS_DET.bounding_box.model_copy(
                            update={"x1": 0.64 + shift, "x2": 0.82 + shift}
                        )
                    }
                )
                rows = (right,) if last and change == "left_disappears" else (HARNESS_DET, right)
            elif source.sequence_number >= 19:
                starts.append((source.width, source.payload[0]))
            return await FakeDetector(rows).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="a" * 64,
        fall_gear_detail=True,
        paired_hook_detail=True,
    )
    for n in range(20):
        await detector.detect(frame.model_copy(update={"sequence_number": n + 1}))
    end = 167 if change == "right_moves" else 164  # rightmost crop is clamped to x=134
    assert starts == [(66, (x - 33) * 3 % 200) for x in (128, end)]


@pytest.mark.anyio
async def test_hook_durable_turns_are_not_consumed_by_preview():
    from smartsite_ai.runtime.inference_lane import PriorityDetectorLane

    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC)).model_copy(
        update={"width": 200, "height": 200, "payload": bytes(120000)}
    )
    widths = []

    class Detail:
        async def detect(self, source):
            if source.width != 200:
                widths.append(source.width)
            return await FakeDetector(()).detect(source)

    lane = PriorityDetectorLane(
        PresentOnlyObjectSupplementDetector(
            Detail(),
            prompt_class_map=_PROMPTS_3,
            prompt_embedding_sha256="a" * 64,
            fall_gear_detail=True,
            paired_hook_detail=True,
        )
    )
    for seq in range(20):
        run = lane.try_detect_preliminary if seq % 2 else lane.detect_durable
        await run(frame.model_copy(update={"sequence_number": seq}))
    assert widths[::2] == widths[1::2] == [125] * 4 + [100] * 4 + [125, 75]


@pytest.mark.anyio
@pytest.mark.parametrize("local_pair", [True, False])
async def test_paired_detail_revisits_center_after_visible_worker_edges(local_pair):
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC))
    frame = frame.model_copy(update={"width": 200, "height": 200, "payload": bytes(120000)})
    widths = []

    class Detail:
        async def detect(self, source):
            widths.append(source.width)
            rows = ()
            if source.width == 200:
                rows = (OUTSIDE_HARNESS_DET, OUTSIDE_HOOK_DET)
            elif source.width == 75:
                rows = (HARNESS_DET, HOOK_DET) if local_pair else (HOOK_DET,)
            return await FakeDetector(rows).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="a" * 64,
        fall_gear_detail=True,
        paired_hook_detail=True,
    )
    for n in range(20):
        result = await detector.detect(frame.model_copy(update={"sequence_number": n + 1}))
    ids = sorted(d.class_id for d in result.detections)
    assert ids == ([13, 13, 14, 14] if local_pair else [13, 14])
    assert len(widths) == 40
    assert widths[17:20:2] == [66, 66]
    assert widths[-3::2] == [125, 75]
    fresh = await detector.detect(frame.model_copy(update={"sequence_number": 21}))
    assert sorted(d.class_id for d in fresh.detections) == [13, 14]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "case",
    ["right", "left", "weak", "shift", "clipped", "lost", "two", "moving", "far", "ambiguous"],
)
async def test_hook_beside_harness_needs_two_matching_views(case):
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC))
    frame = frame.model_copy(update={"width": 400, "height": 400, "payload": bytes(480000)})
    calls = []

    class Detail:
        async def detect(self, source):
            belt = HARNESS_DET.model_copy(
                update={
                    "bounding_box": type(HOOK_DET.bounding_box)(
                        x1=0.54 if case == "left" else 0.20,
                        x2=0.80 if case == "left" else 0.46,
                        y1=0.24,
                        y2=0.88,
                    )
                }
            )
            if source.sequence_number not in (11, 13, 15, 17, 18):
                return await FakeDetector((belt,) if source.width == 400 else ()).detect(source)
            calls.append(source.width)
            if source.width == 400:
                rows = (
                    ()
                    if case == "lost"
                    else (belt, OUTSIDE_HARNESS_DET)
                    if case == "two"
                    else (belt,)
                )
                return await FakeDetector(rows).detect(source)
            if source.width == 250 or source.sequence_number >= 15:
                return await FakeDetector(()).detect(source)
            scale = source.width / 400
            second = source.width == 132
            x = (0.23 if case == "left" else 0.71) - (0 if case == "left" else 1 - scale)
            if second and case == "shift":
                x += 0.04
            y = 0.5 + {"moving": 0.03, "far": 0.08}.get(case, 0) / scale
            hook = HOOK_DET.model_copy(
                update={
                    "confidence": 0.49 if case == "weak" and second else 0.8,
                    "bounding_box": type(HOOK_DET.bounding_box)(
                        x1=x / scale,
                        x2=(x + 0.06) / scale,
                        y1=y,
                        y2=1.0 if case == "clipped" and second else y + 0.08 / scale,
                    ),
                }
            )
            if second and case == "ambiguous":
                other = hook.model_copy(
                    update={
                        "bounding_box": type(HOOK_DET.bounding_box)(
                            x1=0.56, x2=0.70, y1=0.45, y2=0.60
                        )
                    }
                )
                return await FakeDetector((hook, other)).detect(source)
            return await FakeDetector((hook,)).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="a" * 64,
        fall_gear_detail=True,
        paired_hook_detail=True,
    )
    for n in range(11):
        result = await detector.detect(frame.model_copy(update={"sequence_number": n + 1}))
    hooks = [row for row in result.detections if row.class_id == 14]
    if case in ("left", "right", "moving"):
        assert len(hooks) == 1
        assert hooks[0].bounding_box.x1 == pytest.approx(0.23 if case == "left" else 0.71)
    else:
        assert not hooks
    if case == "far":
        assert calls == [400, 200]
    else:
        assert calls == ([400, 250] if case in ("lost", "two") else [400, 200, 132])
    if case in ("right", "left"):
        calls.clear()
        hits = []
        for seq in range(12, 24):
            result = await detector.detect(frame.model_copy(update={"sequence_number": seq}))
            if any(row.class_id == 14 for row in result.detections):
                hits.append(seq)
        # One bounded retry after a miss at 15. The second miss at 17
        # resumes regular sweeps. Neither frame carries the old hook.
        assert hits == [13]
        assert calls == [400, 200, 132, 400, 200, 400, 200, 400, 250]


@pytest.mark.anyio
@pytest.mark.parametrize("paired", [True, False])
async def test_paired_detail_rotates_scales_and_requires_local_context(paired):
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC))
    frame = frame.model_copy(update={"width": 80, "height": 80, "payload": bytes(19200)})
    widths = []

    class Detail:
        async def detect(self, source):
            widths.append(source.width)
            if source.width == 80:
                return await FakeDetector(()).detect(source)
            rows = (HOOK_DET, HARNESS_DET) if paired else (HOOK_DET, OUTSIDE_HARNESS_DET)
            return await FakeDetector(rows).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="a" * 64,
        fall_gear_detail=True,
        paired_hook_detail=True,
    )
    for n in range(8):
        result = await detector.detect(frame.model_copy(update={"sequence_number": 4 * n + 1}))
        assert [d.class_id for d in result.detections] == ([13, 14] if paired else [13])
    assert widths == [80, 50] * 4 + [80, 40] * 4
    if paired:
        assert result.detections[1].bounding_box.x1 == pytest.approx(0.63)


@pytest.mark.anyio
@pytest.mark.parametrize("paired", [True, False])
async def test_distant_full_frame_gear_does_not_hide_second_local_pair(paired):
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC))
    frame = frame.model_copy(update={"width": 80, "height": 80, "payload": bytes(19200)})
    calls = []

    class Detail:
        async def detect(self, source):
            calls.append(source.width)
            if source.width == 80:
                rows = (OUTSIDE_HARNESS_DET, OUTSIDE_HOOK_DET)
            else:
                rows = (HOOK_DET, HARNESS_DET) if paired else (HOOK_DET,)
            return await FakeDetector(rows).detect(source)

    result = await PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="f" * 64,
        fall_gear_detail=True,
    ).detect(frame)
    assert calls == [80, 50]
    assert [d.class_id for d in result.detections] == ([13, 13, 14, 14] if paired else [13, 14])
    if paired:
        assert result.detections[-1].bounding_box.x1 == pytest.approx(0.26 * 5 / 8)


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["known-harness", "known-hook", "enclosing-hook", "same-tile"])
async def test_detail_can_complete_local_pair_after_cross_scale_deduplication(mode):
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC))
    frame = frame.model_copy(update={"width": 80, "height": 80, "payload": bytes(19200)})

    def located(obj, b):
        return obj.model_copy(
            update={"bounding_box": type(obj.bounding_box)(x1=b[0], y1=b[1], x2=b[2], y2=b[3])}
        )

    harness = located(HARNESS_DET, (0.15, 0.225, 0.2625, 0.40625))
    hook = located(HOOK_DET, (0.1625, 0.2375, 0.2125, 0.30))
    distant = (OUTSIDE_HARNESS_DET, OUTSIDE_HOOK_DET)
    full = {
        "known-harness": (*distant, harness),
        "known-hook": (*distant, hook),
        "enclosing-hook": (located(HOOK_DET, (0.10, 0.18, 0.35, 0.41)),),
        "same-tile": (
            located(HARNESS_DET, (0.41, 0.22, 0.58, 0.55)),
            located(HOOK_DET, (0.43, 0.25, 0.5, 0.32)),
        ),
    }[mode]

    class Detail:
        async def detect(self, source):
            return await FakeDetector(
                full if source.width == 80 else (HOOK_DET, HARNESS_DET)
            ).detect(source)

    result = await PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="f" * 64,
        fall_gear_detail=True,
    ).detect(frame)
    expected_count = 1 if mode == "enclosing-hook" else 2
    for cid, local in [(13, harness), (14, hook)]:
        boxes = [d.bounding_box for d in result.detections if d.class_id == cid]
        assert len(boxes) == expected_count
        assert min(b.x1 for b in boxes) == pytest.approx(local.bounding_box.x1)


@pytest.mark.anyio
@pytest.mark.parametrize("left", [True, False])
@pytest.mark.parametrize(("early", "arrival"), [(True, 1), (True, 4), (False, 1)])
async def test_inner_seam_hook_recheck_contains_observed_connector(left, early, arrival):
    # Store source x in B/G so only a crop actually covering the connector can detect it.
    row = b"".join(bytes([x % 256, x // 256, 0]) for x in range(400))
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC)).model_copy(
        update={"width": 400, "height": 400, "payload": row * 400}
    )
    box = type(HOOK_DET.bounding_box)
    belt = HARNESS_DET.model_copy(
        update={
            "bounding_box": box(
                x1=0.54 if left else 0.20, x2=0.80 if left else 0.46, y1=0.24, y2=0.88
            )
        }
    )
    edge = 160 if left else 216

    class Detail:
        async def detect(self, source):
            origin = int.from_bytes(source.payload[:2], "little")
            width = source.width
            rows = (belt,) if width == 400 and source.sequence_number >= arrival else ()
            if (
                source.sequence_number == (arrival if early else 11)
                and width < 400
                and origin < edge
                and edge + 24 < origin + width
            ):
                rows = (
                    HOOK_DET.model_copy(
                        update={
                            "bounding_box": box(
                                x1=(edge - origin) / width,
                                x2=(edge + 24 - origin) / width,
                                y1=0.5 - 16 / width,
                                y2=0.5 + 16 / width,
                            )
                        }
                    ),
                )
            return await FakeDetector(rows).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="a" * 64,
        fall_gear_detail=True,
        paired_hook_detail=True,
        early_hook_detail=early,
    )
    for seq in range(1, arrival + 1 if early else 12):
        result = await detector.detect(frame.model_copy(update={"sequence_number": seq}))
    assert [d.bounding_box.x1 for d in result.detections if d.class_id == 14] == pytest.approx(
        [edge / 400]
    )


@pytest.mark.anyio
async def test_near_zero_corner_strap_cannot_supply_harness_or_hook():
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC)).model_copy(
        update={"width": 400, "height": 400, "payload": bytes(480000)}
    )

    class Detail:
        async def detect(self, source):
            rows = (
                ()
                if source.width == 400
                else (HARNESS_DET.model_copy(update={"confidence": 0.05}), HOOK_DET)
            )
            return await FakeDetector(rows).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="a" * 64,
        fall_gear_detail=True,
        paired_hook_detail=True,
    )
    assert not (await detector.detect(frame)).detections


@pytest.mark.anyio
async def test_seam_revisit_preserves_second_harness_edge():
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC)).model_copy(
        update={"width": 400, "height": 400, "payload": bytes(480000)}
    )
    box = type(HOOK_DET.bounding_box)
    belt = HARNESS_DET.model_copy(update={"bounding_box": box(x1=0.2, x2=0.46, y1=0.24, y2=0.88)})
    widths = []

    class Detail:
        async def detect(self, source):
            width = source.width
            widths.append(width)
            rows = (belt,) if width == 400 else ()
            if width in (200, 132) and source.sequence_number % 2:
                x = (0.71 * 400 - (400 - width)) / width
                rows = (
                    HOOK_DET.model_copy(
                        update={
                            "confidence": 0.8,
                            "bounding_box": box(
                                x1=x, x2=x + 24 / width, y1=0.5, y2=0.5 + 32 / width
                            ),
                        }
                    ),
                )
            return await FakeDetector(rows).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="a" * 64,
        fall_gear_detail=True,
        paired_hook_detail=True,
        early_hook_detail=True,
    )
    for seq in range(1, 21):
        await detector.detect(frame.model_copy(update={"sequence_number": seq}))
    # Left edge, two fresh seam scales, right edge of the same harness.
    assert widths[-7:] == [400, 132, 400, 200, 132, 400, 132]


@pytest.mark.anyio
@pytest.mark.parametrize("case", ["agree", "weak", "clip", "drift", "two", "missing"])
async def test_center_harness_requires_two_complete_scales(case):
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC)).model_copy(
        update={"width": 400, "height": 400, "payload": bytes(480000)}
    )
    box = type(HARNESS_DET.bounding_box)

    class Detail:
        async def detect(self, source):
            width = source.width
            rows = ()
            if source.sequence_number == 10 and width in (150, 200):
                shift = 20 if case == "drift" and width == 200 else 0
                belt = HARNESS_DET.model_copy(
                    update={
                        "confidence": 0.39 if case == "weak" and width == 200 else 0.45,
                        "bounding_box": box(
                            x1=0.5 + (shift - 16) / width,
                            x2=0.5 + (shift + 16) / width,
                            y1=0 if case == "clip" and width == 150 else 0.5 - 24 / width,
                            y2=0.5 + 24 / width,
                        ),
                    }
                )
                rows = (belt,)
                if width == 200:
                    if case == "two":
                        rows = (belt, belt)
                    if case == "missing":
                        rows = ()
            return await FakeDetector(rows).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="a" * 64,
        fall_gear_detail=True,
        paired_hook_detail=True,
        early_hook_detail=True,
    )
    for n in range(10):
        result = await detector.detect(frame.model_copy(update={"sequence_number": n + 1}))
    assert [d.class_id for d in result.detections] == ([13] if case == "agree" else [])


@pytest.mark.anyio
@pytest.mark.parametrize("support", ["none", "distant", "near"])
async def test_early_hook_rejects_isolated_full_frame_lookalike(support):
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC)).model_copy(
        update={"width": 400, "height": 400, "payload": bytes(480000)}
    )
    box = type(HOOK_DET.bounding_box)
    hook = HOOK_DET.model_copy(update={"bounding_box": box(x1=0.7, x2=0.76, y1=0.5, y2=0.58)})
    belt = HARNESS_DET.model_copy(
        update={"bounding_box": box(x1=0.2, x2=0.5, y1=0.2, y2=0.9 if support == "near" else 0.4)}
    )

    class Detail:
        async def detect(self, source):
            rows = (hook,) if support == "none" else (hook, belt)
            return await FakeDetector(rows if source.width == 400 else ()).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="a" * 64,
        fall_gear_detail=True,
        paired_hook_detail=True,
        early_hook_detail=True,
    )
    result = await detector.detect(frame)
    assert any(d.class_id == 14 for d in result.detections) == (support == "near")


@pytest.mark.anyio
@pytest.mark.parametrize("score", [0.45, 0.75])
async def test_isolated_hook_can_use_strong_detail_belt_only(score):
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC)).model_copy(
        update={"width": 400, "height": 400, "payload": bytes(480000)}
    )
    box = type(HOOK_DET.bounding_box)
    hook = HOOK_DET.model_copy(update={"bounding_box": box(x1=0.33, x2=0.38, y1=0.3, y2=0.35)})
    belt = HARNESS_DET.model_copy(
        update={"confidence": score, "bounding_box": box(x1=0.28, x2=0.55, y1=0.2, y2=0.84)}
    )

    class Detail:
        async def detect(self, source):
            return await FakeDetector((hook,) if source.width == 400 else (belt,)).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="a" * 64,
        fall_gear_detail=True,
        paired_hook_detail=True,
        early_hook_detail=True,
    )
    result = await detector.detect(frame)
    assert any(d.class_id == 14 for d in result.detections) == (score >= 0.5)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "score,secondary,expected",
    [(0.36, 0.72, True), (0.29, 0.8, False), (0.42, 0.49, False), (0.85, 0.72, True)],
)
async def test_seam_candidate_needs_strong_second_view(score, secondary, expected):
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC)).model_copy(
        update={"width": 400, "height": 400, "payload": bytes(480000)}
    )
    box = type(HOOK_DET.bounding_box)
    belt = HARNESS_DET.model_copy(update={"bounding_box": box(x1=0.2, x2=0.46, y1=0.2, y2=0.88)})

    class Detail:
        async def detect(self, source):
            w = source.width
            if w == 400:
                return await FakeDetector((belt,)).detect(source)
            hook = HOOK_DET.model_copy(
                update={
                    "confidence": score if w == 200 else secondary,
                    "bounding_box": box(x1=1 - 108 / w, x2=1 - 84 / w, y1=0.5, y2=0.5 + 28 / w),
                }
            )
            if score == 0.85 and w == 200:
                return await FakeDetector(
                    (hook, hook.model_copy(update={"confidence": 0.31}))
                ).detect(source)
            return await FakeDetector((hook,)).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="a" * 64,
        fall_gear_detail=True,
        paired_hook_detail=True,
        early_hook_detail=True,
    )
    result = await detector.detect(frame)
    hooks = [d for d in result.detections if d.class_id == 14]
    assert len(hooks) == int(expected)
    if expected:
        assert hooks[0].confidence == (secondary if score < 0.50 else score)


@pytest.mark.anyio
@pytest.mark.parametrize("clipped_again", [True, False])
@pytest.mark.parametrize("score", [0.43, 0.81])
async def test_clipped_center_belt_needs_complete_recentered_confirmation(clipped_again, score):
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC)).model_copy(
        update={
            "width": 400,
            "height": 400,
            "payload": b"".join(x.to_bytes(3, "little") for x in range(400)) * 400,
        }
    )
    box = type(HOOK_DET.bounding_box)

    class Detail:
        async def detect(self, source):
            w = source.width
            if source.sequence_number != 10 or w not in (150, 200):
                return await FakeDetector(()).detect(source)
            origin = int.from_bytes(source.payload[:3], "little")
            if w == 200 and origin != 55:
                return await FakeDetector(()).detect(source)
            belt = HARNESS_DET.model_copy(
                update={
                    "confidence": score,
                    "bounding_box": box(
                        x1=0 if w == 150 or clipped_again else (123 - origin) / w,
                        x2=(185 - origin) / w,
                        y1=0.5 - 30 / w,
                        y2=0.5 + 40 / w,
                    ),
                }
            )
            return await FakeDetector((belt,)).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="a" * 64,
        fall_gear_detail=True,
        paired_hook_detail=True,
        early_hook_detail=True,
    )
    for n in range(10):
        result = await detector.detect(frame.model_copy(update={"sequence_number": n + 1}))
    assert [d.class_id for d in result.detections] == ([] if clipped_again else [13])
    if not clipped_again:
        assert result.detections[0].bounding_box.x1 == pytest.approx(123 / 400)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "case", ["confirmed", "weak", "shifted", "duplicate", "clipped", "oversize"]
)
async def test_side_proposal_needs_unique_strong_recheck_on_same_frame(case):
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC)).model_copy(
        update={"width": 400, "height": 400, "payload": bytes(480000)}
    )
    calls = []

    class Detail:
        async def detect(self, source):
            calls.append((source.sequence_number, source.width))
            if source.width == 400:
                return await FakeDetector((HARNESS_DET,)).detect(source)
            if source.width not in (132, 90):
                return await FakeDetector(()).detect(source)
            primary = source.width == 132
            lo, hi = (0.40, 0.60) if primary else (0.35, 0.65)
            if case == "oversize":
                lo, hi = (0.33, 0.67) if primary else (0.22, 0.78)
            y = 0.0 if primary and case == "clipped" else lo
            if not primary and case == "shifted":
                y += 0.1
            hook = HOOK_DET.model_copy(
                update={
                    "bounding_box": type(HOOK_DET.bounding_box)(x1=lo, y1=y, x2=hi, y2=hi),
                    "confidence": 0.46
                    if primary or case == "weak"
                    else (0.95 if case == "oversize" else 0.78),
                }
            )
            rows = (hook, hook) if case == "duplicate" and not primary else (hook,)
            return await FakeDetector(rows).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="a" * 64,
        fall_gear_detail=True,
        paired_hook_detail=True,
        early_hook_detail=True,
    )
    for n in range(1, 15):
        result = await detector.detect(frame.model_copy(update={"sequence_number": n}))
        if (n, 132) in calls:
            break
    assert (n, 132) in calls
    assert ((n, 90) in calls) == (case != "clipped")
    hooks = [d for d in result.detections if d.class_id == 14]
    assert [d.confidence for d in hooks] == ([0.78] if case == "confirmed" else [])


@pytest.mark.anyio
@pytest.mark.parametrize("case", ["match", "rounded", "clipped", "elsewhere", "duplicate", "weak"])
@pytest.mark.parametrize("probe", ["valid", "duplicate", "clipped", "weak", "above"])
async def test_corner_fragment_only_guides_complete_harness_recheck(case, probe):
    frame = _frame(1, datetime(2026, 12, 6, tzinfo=UTC)).model_copy(
        update={"width": 400, "height": 400, "payload": bytes(480000)}
    )
    box = type(HOOK_DET.bounding_box)
    calls = []

    class Detail:
        async def detect(self, source):
            calls.append(source.width)
            rows = ()
            if source.width == 200 and source.sequence_number == 5:
                rows = (
                    HARNESS_DET.model_copy(
                        update={
                            "confidence": 0.35,
                            "bounding_box": box(
                                x1=0.68, y1=0.52, x2=0.994 if case == "rounded" else 1, y2=1
                            ),
                        }
                    ),
                )
            if source.width == 132:
                left = {"clipped": 0.0, "elsewhere": 0.01, "rounded": 0.594}.get(case, 0.55)
                belt = HARNESS_DET.model_copy(
                    update={
                        "confidence": 0.49 if case == "weak" else 0.75,
                        "bounding_box": box(
                            x1=left, y1=0.12, x2=0.16 if case == "elsewhere" else 0.90, y2=0.45
                        ),
                    }
                )
                rows = (belt, belt) if case == "duplicate" else (belt,)
            if source.width == 110:
                hook = HOOK_DET.model_copy(
                    update={
                        "confidence": 0.49 if probe == "weak" else 0.75,
                        "bounding_box": box(
                            x1=0 if probe == "clipped" else 0.36,
                            y1=0.05 if probe == "above" else 0.27,
                            x2=0.62,
                            y2=0.21 if probe == "above" else 0.49,
                        ),
                    }
                )
                rows = (hook, hook) if probe == "duplicate" else (hook,)
            return await FakeDetector(rows).detect(source)

    detector = PresentOnlyObjectSupplementDetector(
        Detail(),
        prompt_class_map=_PROMPTS_3,
        prompt_embedding_sha256="a" * 64,
        fall_gear_detail=True,
        paired_hook_detail=True,
        early_hook_detail=True,
    )
    for n in range(1, 6):
        calls.clear()
        result = await detector.detect(frame.model_copy(update={"sequence_number": n}))
    confirmed = case in ("match", "rounded")
    assert calls == [400, 200, 132] + ([110] if confirmed else [])
    assert [d.class_id for d in result.detections if d.class_id == 14] == (
        [14] if confirmed and probe == "valid" else []
    )
    assert [d.confidence for d in result.detections if d.class_id == 13] == (
        [0.75] if case in ("match", "rounded") else []
    )
    if case == "rounded":
        assert next(
            d for d in result.detections if d.class_id == 13
        ).bounding_box.x2 == pytest.approx((101 + 132 * 0.90) / 400)
