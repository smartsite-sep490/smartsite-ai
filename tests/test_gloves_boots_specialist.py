"""Strict replacement-slot routing; this suite does not approve model accuracy."""

import asyncio
import hashlib
import json
from pathlib import Path

import pytest
from test_goggles_specialist_routing import _manifest_doc
from test_person_anchored_detector import FakeDetector, frame

from smartsite_ai.inference.loading import ArtifactValidationError, load_supplemental_artifact_spec
from smartsite_ai.inference.models import NormalizedDetection
from smartsite_ai.inference.person_anchored import (
    CompositeSupplementalDetector,
    GlovesBootsSupplementDetector,
    Nov26GogglesOnlySupplementDetector,
)
from smartsite_ai.inference.ppe_profiles import GLOVES_BOOTS_FOUR_CLASS_MAP
from smartsite_ai.runtime.manifest import CameraRuntimeError, parse_manifest


def _raw() -> tuple[NormalizedDetection, ...]:
    return tuple(
        NormalizedDetection(
            class_id=i,
            class_name=name,
            confidence=0.71 + i * 0.01,
            bounding_box={"x1": 0.1, "y1": 0.5, "x2": 0.2, "y2": 0.6},
        )
        for i, name in enumerate(("Gloves", "NO-Gloves", "Boots", "NO-Boots"))
    )


@pytest.mark.parametrize("negative", [False, True])
def test_four_class_maps_only_gloves_boots_without_inventing_absent_items(negative: bool):
    adapter = GlovesBootsSupplementDetector(FakeDetector(_raw()), emit_negatives=negative)
    batch = asyncio.run(adapter.detect(frame()))
    assert [
        (d.class_id, d.class_name) for d in sorted(batch.detections, key=lambda d: d.class_id)
    ] == (
        [(5, "Gloves"), (6, "NO-Gloves"), (7, "Boots"), (8, "NO-Boots")]
        if negative
        else [(5, "Gloves"), (7, "Boots")]
    )
    glove = next(d for d in batch.detections if d.class_id == 5)
    assert glove.confidence == _raw()[0].confidence
    assert glove.bounding_box == _raw()[0].bounding_box
    assert (
        asyncio.run(GlovesBootsSupplementDetector(FakeDetector(())).detect(frame())).detections
        == ()
    )


@pytest.mark.parametrize("bad", [1, "true", None])
def test_four_class_requires_explicit_boolean(bad):
    with pytest.raises(ValueError, match="boolean"):
        GlovesBootsSupplementDetector(FakeDetector(()), emit_negatives=bad)


@pytest.mark.parametrize(
    "class_id,name", [(0, "gloves"), (1, "NO-Boots"), (4, "Goggles"), (0, "Person")]
)
def test_four_class_rejects_unknown_or_mislabelled_class(class_id, name):
    raw = NormalizedDetection(
        class_id=class_id,
        class_name=name,
        confidence=0.9,
        bounding_box={"x1": 0.1, "y1": 0.1, "x2": 0.2, "y2": 0.2},
    )
    with pytest.raises(ValueError, match="gloves-boots-four-class"):
        asyncio.run(GlovesBootsSupplementDetector(FakeDetector((raw,))).detect(frame()))


def test_four_class_and_existing_goggles_specialist_remain_disjoint():
    glasses = NormalizedDetection(
        class_id=4,
        class_name="goggles",
        confidence=0.82,
        bounding_box={"x1": 0.2, "y1": 0.2, "x2": 0.3, "y2": 0.3},
    )
    detector = CompositeSupplementalDetector(
        (
            GlovesBootsSupplementDetector(FakeDetector(_raw()), emit_negatives=True),
            Nov26GogglesOnlySupplementDetector(FakeDetector((glasses,)), emit_negatives=True),
        )
    )
    batch = asyncio.run(detector.detect(frame()))
    assert sorted(d.class_id for d in batch.detections) == [5, 6, 7, 8, 9]


def test_four_class_artifact_requires_exact_class_map(tmp_path: Path):
    weights = tmp_path / "synthetic.pt"
    weights.write_bytes(b"not-real-model-weights")
    path = tmp_path / "spec.json"
    doc = dict(
        artifactId="synthetic-four",
        version="test",
        modelFamily="yolo11s",
        artifactPath=str(weights),
        sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        sourceUrl="https://example.invalid/synthetic",
        license="synthetic",
        classMap=dict((str(i), label) for i, label in GLOVES_BOOTS_FOUR_CLASS_MAP),
        confidenceThreshold=0.25,
        iouThreshold=0.7,
        imageSize=[640, 640],
        device="cpu",
    )
    path.write_text(json.dumps(doc))
    assert (
        load_supplemental_artifact_spec(path, profile="gloves-boots-four-class").class_map
        == GLOVES_BOOTS_FOUR_CLASS_MAP
    )
    doc["classMap"]["4"] = "Goggles"
    path.write_text(json.dumps(doc))
    with pytest.raises(ArtifactValidationError, match="gloves-boots-four-class"):
        load_supplemental_artifact_spec(path, profile="gloves-boots-four-class")


def test_four_class_runtime_requires_existing_goggles_specialist_and_preserves_mask():
    doc = _manifest_doc(
        supplementModelProfile="gloves-boots-four-class",
        gogglesSupplementModelSpec="/tmp/goggles.json",
        gogglesSupplementModelProfile="nov26-goggles-only",
        maskSupplementModelSpec="/tmp/mask.json",
        maskSupplementModelProfile="mask-two-class",
    )
    parsed = parse_manifest(doc)
    assert parsed.supplement_model_profile == "gloves-boots-four-class"
    assert parsed.mask_supplement_model_profile == "mask-two-class"
    for bad in (
        {"gogglesSupplementModelSpec": None, "gogglesSupplementModelProfile": None},
        {"experimentalModelProfile": "unified-ppe-15"},
        {"observationSchemaVersion": "1.0.0"},
    ):
        with pytest.raises(CameraRuntimeError):
            parse_manifest(doc | bad)
