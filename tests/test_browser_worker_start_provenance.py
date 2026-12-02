"""Canonical provenance and consumer alignment tests for browser-worker-start v1."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator, FormatChecker
from pydantic import ValidationError

from smartsite_ai.browser_worker_control import BrowserWorkerStartRequest

CONTRACTS_DIR = Path(__file__).resolve().parents[1] / "contracts"
METADATA_PATH = CONTRACTS_DIR / "metadata.json"
SCHEMA_PATH = CONTRACTS_DIR / "schemas/v1/browser-worker-start.json"

EXPECTED_COMMIT_SHA = "6c6637e60f13f4705c426531fc6f60ac566c0c8a"
EXPECTED_SCHEMA_SHA256 = "39b9b1393b99b68ae1c7630210d36fbfff03583ce18ee66caf3b9dd7bd379aa3"


def _load_schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _validator() -> Draft202012Validator:
    schema = _load_schema()
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=FormatChecker())


def _canonical_start_payload() -> dict[str, Any]:
    return {
        "cameraExternalId": "browser-cam-01",
        "reader": {
            "siteId": "11111111-1111-4111-8111-111111111111",
            "cameraId": "22222222-2222-4222-8222-222222222222",
            "leaseId": "33333333-3333-4333-8333-333333333333",
            "readerSecret": "A" * 43,
        },
        "generation": {
            "workerGenerationId": "44444444-4444-4444-8444-444444444444",
            "streamSessionId": "33333333-3333-4333-8333-333333333333",
            "secret": "B" * 43,
            "expiresAt": "2026-12-02T09:00:00.000Z",
        },
    }


def test_vendored_browser_worker_start_provenance_matches_platform_main() -> None:
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    entry = metadata["browserWorkerStart"]
    schema_bytes = SCHEMA_PATH.read_bytes()
    actual_sha256 = hashlib.sha256(schema_bytes).hexdigest()

    assert entry["schemaVersion"] == "1.0.0"
    assert entry["sourceRepository"] == "smartsite-sep490/smartsite"
    assert entry["sourceCommitSha"] == EXPECTED_COMMIT_SHA
    assert entry["path"] == "contracts/schemas/v1/browser-worker-start.json"
    assert entry["sourcePath"] == "contracts/schemas/v1/browser-worker-start.json"
    assert re.fullmatch(r"[0-9a-f]{64}", entry["schemaSha256"])
    assert entry["schemaSha256"] == actual_sha256
    assert actual_sha256 == EXPECTED_SCHEMA_SHA256

    schema = _load_schema()
    Draft202012Validator.check_schema(schema)
    assert schema["$id"] == "https://smartsite.fun/contracts/v1/browser-worker-start.json"


def test_browser_worker_start_request_aligns_with_vendored_schema_on_valid_payload() -> None:
    validator = _validator()
    payload = _canonical_start_payload()

    validator.validate(payload)
    parsed = BrowserWorkerStartRequest.model_validate(payload)

    assert parsed.camera_external_id == payload["cameraExternalId"]
    assert parsed.reader.site_id == payload["reader"]["siteId"]
    assert parsed.reader.camera_id == payload["reader"]["cameraId"]
    assert parsed.reader.lease_id == payload["reader"]["leaseId"]
    assert parsed.reader.reader_secret.get_secret_value() == payload["reader"]["readerSecret"]
    assert parsed.generation.worker_generation_id == payload["generation"]["workerGenerationId"]
    assert parsed.generation.stream_session_id == payload["generation"]["streamSessionId"]
    assert parsed.generation.secret.get_secret_value() == payload["generation"]["secret"]
    assert parsed.generation.expires_at == payload["generation"]["expiresAt"]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.pop("cameraExternalId"),
        lambda p: p.pop("reader"),
        lambda p: p.pop("generation"),
        lambda p: p.__setitem__("extraRoot", True),
        lambda p: p["reader"].__setitem__("extraReader", True),
        lambda p: p["generation"].__setitem__("extraGen", True),
        lambda p: p.__setitem__("cameraExternalId", ""),
        lambda p: p.__setitem__("cameraExternalId", "x" * 129),
        lambda p: p["reader"].__setitem__("siteId", "not-a-uuid"),
        lambda p: p["reader"].__setitem__("cameraId", "not-a-uuid"),
        lambda p: p["reader"].__setitem__("leaseId", "not-a-uuid"),
        lambda p: p["reader"].__setitem__("readerSecret", "short"),
        lambda p: p["reader"].__setitem__("readerSecret", "!" * 43),
        lambda p: p["generation"].__setitem__("workerGenerationId", "not-a-uuid"),
        lambda p: p["generation"].__setitem__("streamSessionId", "not-a-uuid"),
        lambda p: p["generation"].__setitem__("secret", "short"),
        lambda p: p["generation"].__setitem__("secret", "!" * 43),
        lambda p: p["generation"].__setitem__("expiresAt", "not-a-timestamp"),
    ],
)
def test_browser_worker_start_invalid_payloads_fail_closed_in_schema_and_consumer(mutate) -> None:
    validator = _validator()
    payload = copy.deepcopy(_canonical_start_payload())
    mutate(payload)

    assert list(validator.iter_errors(payload)), "Expected JSON Schema rejection"
    with pytest.raises(ValidationError):
        BrowserWorkerStartRequest.model_validate(payload)
