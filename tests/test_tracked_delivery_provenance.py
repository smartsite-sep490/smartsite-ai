"""Canonical Backend artifacts and the Python reader must agree on wire outcomes."""

import hashlib
import json
import re
from pathlib import Path

from jsonschema import Draft202012Validator

from smartsite_ai.domain.tracked_part_delivery import TrackedPartDelivery

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "contracts/schemas/v1/tracked-part-delivery-response.json"
EXAMPLES = "contracts/examples/v1/tracked-part-delivery-responses.json"


def test_combined_delivery_has_immutable_independent_backend_provenance():
    metadata = json.loads((ROOT / "contracts/metadata.json").read_text())
    entry = metadata["trackedPartDelivery"]
    assert entry["schemaVersion"] == "1.0.0"
    assert entry["sourceRepository"] == "smartsite-sep490/smartsite"
    assert re.fullmatch(r"[a-f0-9]{40}", entry["sourceCommitSha"])
    assert entry["path"] == entry["sourcePath"] == SCHEMA
    assert entry["examplePath"] == entry["sourceExamplePath"] == EXAMPLES
    assert entry["schemaSha256"] == hashlib.sha256((ROOT / SCHEMA).read_bytes()).hexdigest()
    assert entry["exampleSha256"] == hashlib.sha256((ROOT / EXAMPLES).read_bytes()).hexdigest()
    assert metadata["sourceCommitSha"] != entry["sourceCommitSha"]


def test_canonical_combined_delivery_examples_have_matching_python_and_json_schema_meaning():
    schema = json.loads((ROOT / SCHEMA).read_text())
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    examples = json.loads((ROOT / EXAMPLES).read_text())
    statuses = set()
    for example in examples.values():
        validator.validate(example)
        parsed = TrackedPartDelivery.model_validate(example)
        statuses.add(parsed.frame.status)
        assert parsed.model_dump(by_alias=True, mode="json") == example
    assert statuses == {"SEALED", "PENDING", "REVIEW_ONLY"}
