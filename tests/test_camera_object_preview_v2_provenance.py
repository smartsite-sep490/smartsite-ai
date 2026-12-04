"""Provenance and synthetic wire parity checks for vendored Task 4 v2 preview contracts."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from test_optin_overlay_metadata_stream import _sample_event
from test_processing_worker import _configuration

from smartsite_ai.inference.models import DetectionBatch, NormalizedDetection
from smartsite_ai.inference.ppe_profiles import UNIFIED_PPE_15_PROFILE
from smartsite_ai.ingestion.testing import make_test_frame
from smartsite_ai.pipelines.analysis_frame import AnalysisFrame, PreliminaryObjectFrame
from smartsite_ai.runtime.analysis_preview import (
    MAX_OVERLAY_METADATA_BYTES,
    PRELIMINARY_OBJECT_CLASS_IDS,
    encode_overlay_metadata,
    encode_overlay_metadata_v2_preliminary,
    encode_overlay_metadata_v2_tracked,
)

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS_DIR = ROOT / "contracts"
METADATA_PATH = CONTRACTS_DIR / "metadata.json"

PLATFORM_PREVIEW_V2_COMMIT = "446ba3168491fd8149ef6adf1bc31e99780da595"

EXPECTED_DIGESTS = {
    "contracts/camera-object-preview-v2.md": (
        "531a43ae9e842c514bf49ca5d254a51a0e3ab746dd9a1275d6973031d510bd0a"
    ),
    "contracts/src/camera-preview.ts": (
        "e0bb95a6e61dec810115b3450cb5202f268b09cb1f7f4f635797f690f3ead2c0"
    ),
    "contracts/test/camera-object-preview.test.ts": (
        "2b5cd319cf042acd2942fa868bc99f4dac4eb981a2cc188d91c9684ca63d106b"
    ),
}


def test_camera_object_preview_v2_provenance_lf_and_source_blob_parity() -> None:
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    entry = metadata["cameraObjectPreviewV2"]
    assert entry["overlayVersion"] == 2
    assert entry["sourceRepository"] == "smartsite-sep490/smartsite"
    assert entry["sourceCommitSha"] == PLATFORM_PREVIEW_V2_COMMIT
    assert re.fullmatch(r"[0-9a-f]{40}", entry["sourceCommitSha"])
    assert entry["sourceCommitSha"] not in {
        metadata["sourceCommitSha"],
        metadata["cameraPolicyConfigurationBundle"]["sourceCommitSha"],
        metadata["trackedTechnicalObservationVersions"][-1]["sourceCommitSha"],
        metadata["aiFrameEvidenceReceipt"]["sourceCommitSha"],
        metadata["cameraSourceActivationState"]["sourceCommitSha"],
        metadata["maskVersionedContracts"]["sourceCommitSha"],
        metadata["trackedPartDelivery"]["sourceCommitSha"],
    }

    assert entry["docPath"] == "contracts/camera-object-preview-v2.md"
    assert entry["sourceDocPath"] == entry["docPath"]
    assert entry["contractPath"] == "contracts/src/camera-preview.ts"
    assert entry["sourceContractPath"] == entry["contractPath"]
    assert entry["testPath"] == "contracts/test/camera-object-preview.test.ts"
    assert entry["sourceTestPath"] == entry["testPath"]

    pinned_pairs = [
        (entry["docPath"], entry["docSha256"]),
        (entry["contractPath"], entry["contractSha256"]),
        (entry["testPath"], entry["testSha256"]),
    ]
    assert {rel for rel, _digest in pinned_pairs} == set(EXPECTED_DIGESTS)
    for rel_path, expected_digest in pinned_pairs:
        assert expected_digest == EXPECTED_DIGESTS[rel_path]
        raw = (ROOT / rel_path).read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {rel_path}"
        assert hashlib.sha256(raw).hexdigest() == expected_digest

    ci_text = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "cameraObjectPreviewV2" in ci_text
    for rel_path in EXPECTED_DIGESTS:
        assert rel_path in ci_text
        assert f"smartsite_ai/{rel_path}" in ci_text

    source_candidates = (ROOT.parent / "smartsite", ROOT.parents[1] / "repos/smartsite")
    for candidate in source_candidates:
        if not (candidate / ".git").exists():
            continue
        exists = subprocess.run(
            ["git", "-C", str(candidate), "cat-file", "-t", PLATFORM_PREVIEW_V2_COMMIT],
            capture_output=True,
            text=True,
            check=False,
        )
        if exists.returncode != 0 or exists.stdout.strip() != "commit":
            continue
        for rel_path in EXPECTED_DIGESTS:
            blob = subprocess.run(
                ["git", "-C", str(candidate), "show", f"{PLATFORM_PREVIEW_V2_COMMIT}:{rel_path}"],
                capture_output=True,
                check=True,
            ).stdout
            assert (ROOT / rel_path).read_bytes() == blob


def test_camera_object_preview_v2_canonical_wire_vectors_match_producer() -> None:
    # Derived directly from contracts/test/camera-object-preview.test.ts and
    # contracts/camera-object-preview-v2.md (commit 446ba3168491fd8149ef6adf1bc31e99780da595).
    now = datetime(2026, 12, 4, 12, 0, 0, tzinfo=UTC)
    max_seq = 9_223_372_036_854_775_807
    session_id = UUID("11111111-1111-4111-8111-111111111111")
    frame = make_test_frame(
        "live",
        max_seq,
        camera_external_id="112",
        captured_at=now,
        session_id=session_id,
    )
    config = _configuration()

    # Empty positive-only preliminary object list is valid per canonical test.
    empty_batch = DetectionBatch.from_frame(
        frame,
        model_artifact_id="synthetic-preview",
        model_version="v1",
        model_sha256="a" * 64,
        detections=(),
    )
    empty_prelim = encode_overlay_metadata_v2_preliminary(
        PreliminaryObjectFrame(frame, config, "ppe", empty_batch)
    )
    assert empty_prelim["type"] == "overlay-metadata"
    assert empty_prelim["overlayVersion"] == 2
    assert empty_prelim["overlayStage"] == "PRELIMINARY_OBJECT_PREVIEW"
    assert empty_prelim["sourceKind"] == "LIVE"
    assert empty_prelim["cameraExternalId"] == "112"
    assert empty_prelim["sessionId"] == str(session_id)
    assert empty_prelim["sequenceNumber"] == str(max_seq)
    assert empty_prelim["modelObjects"]["scope"] == "OBJECT_DETECTION_ONLY"
    assert empty_prelim["modelObjects"]["detections"] == []
    for forbidden in (
        "trackId",
        "ppeStatus",
        "alertState",
        "confirmedMissingItems",
        "detections",
        "zoneDetections",
        "workerId",
        "zoneId",
        "allowed",
        "imageDataUrl",
    ):
        assert forbidden not in empty_prelim

    # All canonical positive classes 0,1,3,5,7,9,11,13,14 retained; negative classes excluded.
    class_map = dict(UNIFIED_PPE_15_PROFILE.class_map)
    all_detections = tuple(
        NormalizedDetection(
            class_id=cid,
            class_name=name,
            confidence=0.9,
            bounding_box={"x1": 0.1, "y1": 0.1, "x2": 0.8, "y2": 0.9},
        )
        for cid, name in UNIFIED_PPE_15_PROFILE.class_map
    )
    mixed_batch = DetectionBatch.from_frame(
        frame,
        model_artifact_id="synthetic-preview",
        model_version="v1",
        model_sha256="a" * 64,
        detections=all_detections,
    )
    prelim = encode_overlay_metadata_v2_preliminary(
        PreliminaryObjectFrame(frame, config, "ppe", mixed_batch)
    )
    assert [
        (entry["classId"], entry["className"]) for entry in prelim["modelObjects"]["detections"]
    ] == [(cid, class_map[cid]) for cid in sorted(PRELIMINARY_OBJECT_CLASS_IDS)]

    # TRACKED_ANALYSIS stage preserves tracked payload keys while v1 omits overlayStage.
    analysis_item = AnalysisFrame(
        frame, _sample_event(frame), config, "ppe", frozenset(), raw_detections=mixed_batch
    )
    v1_payload = encode_overlay_metadata(analysis_item)
    v2_tracked = encode_overlay_metadata_v2_tracked(analysis_item)
    assert v1_payload["overlayVersion"] == 1
    assert "overlayStage" not in v1_payload
    assert v2_tracked["overlayVersion"] == 2
    assert v2_tracked["overlayStage"] == "TRACKED_ANALYSIS"
    assert isinstance(v2_tracked["detections"], list)
    assert isinstance(v2_tracked["zoneDetections"], list)
    assert (
        len(json.dumps(v2_tracked, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
        <= MAX_OVERLAY_METADATA_BYTES
    )
