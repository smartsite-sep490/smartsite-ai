"""The existing two-class checkpoint must use an explicit, isolated source taxonomy."""

import asyncio

import pytest
from test_mask_supplement_runtime import (
    FakeDetector,
    _setup_mixed_v17_v18_manifest,
    _write_mask_spec,
    frame,
)

from smartsite_ai.inference.artifacts import ArtifactValidationError
from smartsite_ai.inference.loading import load_mask_supplement_artifact_spec
from smartsite_ai.inference.models import NormalizedDetection
from smartsite_ai.inference.person_anchored import Unified15MaskOnlySupplementDetector
from smartsite_ai.inference.ppe_profiles import composed_runtime_capabilities
from smartsite_ai.runtime.assembly import _ppe_pipeline_for_runtime
from smartsite_ai.runtime.manifest import parse_manifest

PROFILE = "mask-two-class"


def detection(class_id, name):
    return NormalizedDetection(
        class_id=class_id,
        class_name=name,
        confidence=0.8,
        bounding_box={"x1": 0.25, "y1": 0.22, "x2": 0.45, "y2": 0.45},
    )


def test_two_class_source_remaps_without_claiming_core_person_or_hat():
    adapter = Unified15MaskOnlySupplementDetector(
        FakeDetector((detection(0, "Mask"), detection(1, "NO-Mask"))), profile=PROFILE
    )
    result = asyncio.run(adapter.detect(frame()))
    assert [(d.class_id, d.class_name) for d in result.detections] == [
        (11, "Mask"),
        (12, "NO-Mask"),
    ]
    assert result.model_artifact_id == "mask-two-class-supplement"
    empty = Unified15MaskOnlySupplementDetector(FakeDetector(()), profile=PROFILE)
    assert asyncio.run(empty.detect(frame())).detections == ()
    for class_id, name in [(0, "Person"), (1, "Mask"), (2, "NO-Mask")]:
        with pytest.raises(ValueError, match="class mapping"):
            asyncio.run(
                Unified15MaskOnlySupplementDetector(
                    FakeDetector((detection(class_id, name),)), profile=PROFILE
                ).detect(frame())
            )


def test_two_class_artifact_rejects_reversed_labels_and_unified_checkpoint(tmp_path):
    good, _, _ = _write_mask_spec(tmp_path / "good", classMap={"0": "Mask", "1": "NO-Mask"})
    assert dict(load_mask_supplement_artifact_spec(good, profile=PROFILE).class_map) == {
        0: "Mask",
        1: "NO-Mask",
    }
    for index, mapping in enumerate([{"0": "NO-Mask", "1": "Mask"}, {"0": "Mask"}]):
        bad, _, _ = _write_mask_spec(tmp_path / str(index), classMap=mapping)
        with pytest.raises(ArtifactValidationError):
            load_mask_supplement_artifact_spec(bad, profile=PROFILE)
    unified, _, _ = _write_mask_spec(tmp_path / "unified")
    with pytest.raises(ArtifactValidationError):
        load_mask_supplement_artifact_spec(unified, profile=PROFILE)
    with pytest.raises(ArtifactValidationError):
        load_mask_supplement_artifact_spec(good, profile="unified15-mask-only")


def test_two_class_capability_preserves_core_and_present_only_harness_hook(tmp_path):
    caps = composed_runtime_capabilities(
        experimental_model_profile=None,
        supplement_model_profile="nov26-12",
        supplement_emit_negatives=True,
        mask_supplement_model_profile=PROFILE,
        present_only_object_model_profile="yoloe-present-mhh-3",
    )
    assert caps.core_profile == "legacy-ppe-5"
    assert caps.supports_v18_mask_wire
    assert caps.wearer_policy_items == (
        "HARD_HAT",
        "SAFETY_VEST",
        "GLOVES",
        "BOOTS",
        "GOGGLES",
        "MASK",
    )
    assert caps.object_preview_only_items == ("FULL_BODY_HARNESS", "LANYARD_HOOK")
    _ppe_pipeline_for_runtime(
        experimental_model_profile=None,
        supplement_model_profile="nov26-12",
        supplement_emit_negatives=True,
        allow_mask=True,
        present_only_object_model_profile="yoloe-present-mhh-3",
        mask_supplement_model_profile=PROFILE,
    )
    bound, *_ = _setup_mixed_v17_v18_manifest(tmp_path)
    document = bound.manifest.model_dump(mode="json", by_alias=True)
    document["maskSupplementModelProfile"] = PROFILE
    parsed = parse_manifest(document)
    assert parsed.mask_supplement_model_profile == PROFILE
    assert [camera.tracked_v17.wire_version for camera in parsed.cameras] == ["1.7.0", "1.8.0"]
