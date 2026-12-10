"""Canonical Main bytes and producer/schema parity for physical recovery."""

import asyncio
import hashlib
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from test_source_runtime_status import SCOPE, request, setup

from smartsite_ai.source_resume_models import ResumePrepare
from smartsite_ai.source_runtime_models import RuntimeStatusRequest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "a87118214615f1b831151612e6669b2a573f43ea"


def validator(name):
    schema = json.loads((ROOT / f"contracts/schemas/v1.0/{name}.json").read_text())
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def test_runtime_contract_bytes_are_pinned_to_canonical_merged_main():
    entry = json.loads((ROOT / "contracts/metadata.json").read_text())["sourceRuntimeStatus"]
    assert entry["sourceRepository"] == "smartsite-sep490/smartsite"
    assert entry["sourceCommitSha"] == SOURCE
    assert len(entry["files"]) == 7
    for file in entry["files"]:
        assert file["path"] == file["sourcePath"]
        assert hashlib.sha256((ROOT / file["path"]).read_bytes()).hexdigest() == file["sha256"]


@pytest.mark.parametrize("name", ["source-runtime-status-request", "source-runtime-exit-prepare"])
def test_canonical_commands_are_accepted_by_producer(name):
    example = json.loads((ROOT / f"contracts/examples/v1.0/{name}.json").read_text())
    validator(name).validate(example)
    model = RuntimeStatusRequest if name.endswith("request") else ResumePrepare
    assert model.model_validate(example).model_dump() == example


@pytest.mark.parametrize("state", ["RUNNING", "EXITED", "STOPPED", "RECONCILIATION_REQUIRED"])
def test_real_producer_status_obeys_canonical_response_schema(tmp_path, state):
    active, driver = setup(tmp_path)
    driver.runtime_state = lambda *_args: state
    reply = asyncio.run(active.runtime_status(SCOPE, request()))
    validator("source-runtime-status").validate({"schemaVersion": "1.0.0", **reply})
