"""Immutable provenance and paired producer/consumer parity tests for safety-face drain."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator, FormatChecker
from referencing import Registry, Resource

from smartsite_ai.domain.safety_face_drain import (
    SAFETY_FACE_DRAIN_ENDPOINT_PATH,
    SafetyFaceDrainRequest,
    SafetyFaceDrainResponse,
)

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS_DIR = ROOT / "contracts"
METADATA_PATH = CONTRACTS_DIR / "metadata.json"

SMARTSITE_MAIN_COMMIT = "ac07e6ffb3074ed7ab3d2fc9813109fd4e9fd3ed"
DRAIN_SCHEMA_PATH = "contracts/schemas/v1/safety-face-worker-drain.json"
CONTEXT_SCHEMA_PATH = "contracts/schemas/v1/worker-event-delivery-context.json"

EXPECTED_DIGESTS = {
    DRAIN_SCHEMA_PATH: "585a438b5669429b69746d1f529af473994062b61d2cd6a1ad85bbd9e0076bba",
    CONTEXT_SCHEMA_PATH: "bcaaee2aab62bcecdc409e23c1362163adf0ba15a76432b353c9a2ab73ea736c",
}


def _load_validators() -> tuple[Draft202012Validator, Draft202012Validator]:
    drain_schema = json.loads((ROOT / DRAIN_SCHEMA_PATH).read_text(encoding="utf-8"))
    context_schema = json.loads((ROOT / CONTEXT_SCHEMA_PATH).read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(drain_schema)
    Draft202012Validator.check_schema(context_schema)
    registry = Registry().with_resources(
        [
            (context_schema["$id"], Resource.from_contents(context_schema)),
            (drain_schema["$id"], Resource.from_contents(drain_schema)),
        ]
    )
    req_validator = Draft202012Validator(
        drain_schema, registry=registry, format_checker=FormatChecker()
    )
    resp_validator = Draft202012Validator(
        {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$ref": f"{drain_schema['$id']}#/$defs/response",
        },
        registry=registry,
        format_checker=FormatChecker(),
    )
    return req_validator, resp_validator


def test_safety_face_worker_drain_provenance_lf_ci_and_source_blob_parity() -> None:
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    entry = metadata["safetyFaceWorkerDrain"]
    assert entry["schemaVersion"] == "1.0.0"
    assert entry["sourceRepository"] == "smartsite-sep490/smartsite"
    assert entry["sourceCommitSha"] == SMARTSITE_MAIN_COMMIT
    assert re.fullmatch(r"[0-9a-f]{40}", entry["sourceCommitSha"])
    assert entry["sourceCommitSha"] not in {
        metadata["sourceCommitSha"],
        metadata["cameraPolicyConfigurationBundle"]["sourceCommitSha"],
        metadata["trackedTechnicalObservationVersions"][-1]["sourceCommitSha"],
        metadata["aiFrameEvidenceReceipt"]["sourceCommitSha"],
        metadata["cameraSourceActivationState"]["sourceCommitSha"],
        metadata["maskVersionedContracts"]["sourceCommitSha"],
        metadata["trackedPartDelivery"]["sourceCommitSha"],
        metadata["cameraObjectPreviewV2"]["sourceCommitSha"],
    }

    assert entry["path"] == entry["sourcePath"] == DRAIN_SCHEMA_PATH
    assert entry["deliveryContextPath"] == entry["sourceDeliveryContextPath"] == CONTEXT_SCHEMA_PATH

    pinned_pairs = [
        (entry["path"], entry["schemaSha256"]),
        (entry["deliveryContextPath"], entry["deliveryContextSha256"]),
    ]
    assert {rel for rel, _digest in pinned_pairs} == set(EXPECTED_DIGESTS)
    for rel_path, expected_digest in pinned_pairs:
        assert expected_digest == EXPECTED_DIGESTS[rel_path]
        raw = (ROOT / rel_path).read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {rel_path}"
        assert hashlib.sha256(raw).hexdigest() == expected_digest

    ci_text = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "safetyFaceWorkerDrain" in ci_text
    for rel_path in EXPECTED_DIGESTS:
        assert rel_path in ci_text
        assert f"smartsite_ai/{rel_path}" in ci_text

    source_candidates = (ROOT.parent / "smartsite", ROOT.parents[1] / "repos/smartsite")
    for candidate in source_candidates:
        if not (candidate / ".git").exists():
            continue
        exists = subprocess.run(
            ["git", "-C", str(candidate), "cat-file", "-t", SMARTSITE_MAIN_COMMIT],
            capture_output=True,
            text=True,
            check=False,
        )
        if exists.returncode != 0 or exists.stdout.strip() != "commit":
            continue
        for rel_path in EXPECTED_DIGESTS:
            blob = subprocess.run(
                ["git", "-C", str(candidate), "show", f"{SMARTSITE_MAIN_COMMIT}:{rel_path}"],
                capture_output=True,
                check=True,
            ).stdout
            assert (ROOT / rel_path).read_bytes() == blob


def test_paired_producer_and_consumer_vectors_match_canonical_backend_contract() -> None:
    """Verify exact parity with smartsite contracts/test/safety-face-worker.test.ts at ac07e6ff."""
    req_validator, resp_validator = _load_validators()
    assert SAFETY_FACE_DRAIN_ENDPOINT_PATH == "/api/v1/integrations/ai/safety-face/jobs/drain"

    canonical_request: dict[str, Any] = {
        "schemaVersion": "1.0.0",
        "siteId": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        "context": {
            "schemaVersion": "1.0.0",
            "cameraId": "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb",
            "workerGenerationId": "cccccccc-cccc-4ccc-8ccc-cccccccccccc",
            "streamSessionId": "dddddddd-dddd-4ddd-8ddd-dddddddddddd",
            "configurationVersion": 1,
            "bundleSha256": "a" * 64,
            "viewRevision": 1,
            "receiptCommandId": "eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee",
            "sourceKind": "LIVE",
        },
    }
    req_validator.validate(canonical_request)
    parsed_req = SafetyFaceDrainRequest.model_validate(canonical_request)
    assert parsed_req.to_wire_dict() == canonical_request

    invalid_requests: list[Any] = [
        {},
        {**canonical_request, "workerId": canonical_request["siteId"]},
        {**canonical_request, "limit": 1},
        {**canonical_request, "siteId": "invalid"},
        {**canonical_request, "context": {**canonical_request["context"], "sourceKind": "REPLAY"}},
        {
            **canonical_request,
            "context": {**canonical_request["context"], "secret": "not-in-body"},
        },
    ]
    for bad in invalid_requests:
        assert not req_validator.is_valid(bad)
        with pytest.raises(ValueError):
            SafetyFaceDrainRequest.model_validate(bad)

    for state in ("DISABLED", "IDLE", "BUSY", "PROCESSED"):
        expected_processed = 1 if state == "PROCESSED" else 0
        valid_resp = {
            "schemaVersion": "1.0.0",
            "state": state,
            "processed": expected_processed,
        }
        resp_validator.validate(valid_resp)
        parsed_resp = SafetyFaceDrainResponse.model_validate(valid_resp)
        assert parsed_resp.model_dump(mode="json", by_alias=True) == valid_resp

        for bad_resp in (
            {**valid_resp, "workerId": canonical_request["siteId"]},
            {**valid_resp, "processed": 2},
            {**valid_resp, "processed": 1 - expected_processed},
            {**valid_resp, "processed": bool(expected_processed)},
        ):
            assert not resp_validator.is_valid(bad_resp)
            with pytest.raises(ValueError):
                SafetyFaceDrainResponse.model_validate(bad_resp)
