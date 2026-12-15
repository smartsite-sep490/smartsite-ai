"""Offline enrolled runtime upgrades preserve attribution and reject active owners."""

import hashlib
import json
import socket
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path

import pytest
from test_site_source_operator import configured, enroll
from test_source_operator import CONTROL_TOKEN, _op

from smartsite_ai.tools.enrolled_runtime_upgrade import upgrade_enrolled_runtime


@pytest.fixture(autouse=True)
def synthetic_probe(monkeypatch):
    async def capture(_source, _live):
        return {
            "width": 2,
            "height": 2,
            "capturedAt": datetime.now(UTC).isoformat(),
            "imageDataUrl": "data:image/jpeg;base64,/9j/2Q==",
        }

    monkeypatch.setattr("smartsite_ai.tools.run_source_control.capture_source", capture)


def prepared(tmp_path):
    client, owners, path, doc, env = configured(tmp_path)
    camera = "7ac82dcb-2456-45de-af5d-625c3a839ebf"
    assert (
        enroll(
            client,
            f"/v1/source-control/{doc['siteId']}/extra",
            {
                "Authorization": f"Bearer {CONTROL_TOKEN}",
                "X-SmartSite-Camera-Id": camera,
            },
        ).status_code
        == 200
    )
    runtime_path = Path(doc["runtimeManifest"])
    old = runtime_path.read_bytes()
    new = json.loads(old)
    new["deliveryIntervalSeconds"] = 0.1
    candidate = tmp_path / "candidate.json"
    candidate.write_text(json.dumps(new))
    child = Path(doc["stateDirectory"]) / "enrolled" / camera / "runtime-manifest.json"
    pinned = hashlib.sha256(old).hexdigest()
    return path, doc, env, runtime_path, old, candidate, child, pinned


def test_parent_template_upgrade_restores_enrolled_operator_without_touching_state(tmp_path):
    path, doc, env, runtime, old, candidate, child, pin = prepared(tmp_path)
    # Reproduce actual regression: ordinary startup rejects changed parent bytes.
    runtime.write_bytes(candidate.read_bytes())
    with pytest.raises(ValueError, match="Enrolled template changed"):
        _op().build_operator_app(path, env)
    runtime.write_bytes(old)
    state = child.parent / "outbox.sqlite"
    state.write_bytes(b"preserve pending outbox")
    report = upgrade_enrolled_runtime(
        path,
        candidate,
        expected_parent_sha256=pin,
        expected_candidate_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
        control_port=62039,
    )
    assert report["applied"] is False
    assert runtime.read_bytes() == old
    upgrade_enrolled_runtime(
        path,
        candidate,
        expected_parent_sha256=pin,
        expected_candidate_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
        control_port=62039,
        apply=True,
    )
    assert state.read_bytes() == b"preserve pending outbox"
    assert json.loads(child.read_bytes())["deliveryIntervalSeconds"] == 0.1
    _, restored = _op().build_operator_app(path, env)
    assert len(restored.drivers) == 2
    assert all(driver.process is None for driver in restored.drivers.values())


def test_upgrade_rejects_active_control_or_changed_identity_without_writes(tmp_path):
    path, doc, env, runtime, old, candidate, child, pin = prepared(tmp_path)
    profile = _op().load_operator_profile(path)
    preview_ports = {
        profile.preview_port,
        *profile.enrollment_preview_ports,
        *profile.browser_worker_preview_ports,
    }
    with ExitStack() as stack:
        # The OS ephemeral range includes the fixture's preview ports.
        # Keep collisions bound until a distinct control port is selected.
        collisions = []
        for _ in range(len(preview_ports) + 1):
            listener = stack.enter_context(socket.socket())
            listener.bind(("127.0.0.1", 0))
            if listener.getsockname()[1] not in preview_ports:
                break
            collisions.append(listener)
        else:
            pytest.fail("No distinct loopback control port")
        for occupied in collisions:
            occupied.close()
        listener.listen()
        with pytest.raises(ValueError, match="stopped"):
            upgrade_enrolled_runtime(
                path,
                candidate,
                expected_parent_sha256=pin,
                expected_candidate_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
                control_port=listener.getsockname()[1],
                apply=True,
            )
    assert runtime.read_bytes() == old
    with pytest.raises(ValueError, match="Distinct control and preview ports"):
        upgrade_enrolled_runtime(
            path,
            candidate,
            expected_parent_sha256=pin,
            expected_candidate_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
            control_port=profile.preview_port,
            apply=True,
        )
    assert runtime.read_bytes() == old
    changed = json.loads(candidate.read_bytes())
    changed["cameras"][0]["cameraId"] = "5e63e218-2553-4a33-a4c6-e28070aa9fa7"
    candidate.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="Camera"):
        upgrade_enrolled_runtime(
            path,
            candidate,
            expected_parent_sha256=pin,
            expected_candidate_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
            control_port=62039,
            apply=True,
        )
    assert runtime.read_bytes() == old


def test_upgrade_rejects_unresolved_browser_owner_and_tampered_child(tmp_path):
    path, doc, env, runtime, old, candidate, child, pin = prepared(tmp_path)
    markers = Path(doc["stateDirectory"]) / "browser-workers" / "some-camera"
    markers.mkdir(parents=True)
    marker = markers / "generation-owner.json"
    marker.write_text("{}")
    with pytest.raises(ValueError, match="owner"):
        upgrade_enrolled_runtime(
            path,
            candidate,
            expected_parent_sha256=pin,
            expected_candidate_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
            control_port=62039,
            apply=True,
        )
    marker.unlink()
    changed = json.loads(child.read_bytes())
    changed["cameras"][0]["outbox"] = str(tmp_path / "different.sqlite")
    child.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="child"):
        upgrade_enrolled_runtime(
            path,
            candidate,
            expected_parent_sha256=pin,
            expected_candidate_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
            control_port=62039,
            apply=True,
        )
    assert runtime.read_bytes() == old


def test_upgrade_rejects_active_capture_and_control_lease(tmp_path):
    from uuid import UUID

    from smartsite_ai.ingestion.configuration_process_lease import ConfigurationProcessLease
    from smartsite_ai.operator_lifecycle_lease import operator_lifecycle_lease

    path, doc, env, runtime, old, candidate, child, pin = prepared(tmp_path)
    capture = json.loads(Path(doc["captureManifest"]).read_bytes())
    locks = [
        ConfigurationProcessLease(Path(capture["lockDirectory"]), UUID(capture["resourceId"])),
        operator_lifecycle_lease(Path(doc["stateDirectory"])),
    ]
    for lease in locks:
        lease.acquire()
        try:
            with pytest.raises(RuntimeError, match="ownership"):
                upgrade_enrolled_runtime(
                    path,
                    candidate,
                    expected_parent_sha256=pin,
                    expected_candidate_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
                    control_port=62039,
                    apply=True,
                )
        finally:
            lease.release()
        assert runtime.read_bytes() == old


def test_upgrade_checks_both_hashes_and_rolls_back_failed_replace(tmp_path, monkeypatch):
    from smartsite_ai.tools import enrolled_runtime_upgrade as module

    path, doc, env, runtime, old, candidate, child, pin = prepared(tmp_path)
    previous_child = child.read_bytes()
    with pytest.raises(ValueError, match="candidate"):
        upgrade_enrolled_runtime(
            path,
            candidate,
            expected_parent_sha256=pin,
            expected_candidate_sha256="0" * 64,
            control_port=62039,
            apply=True,
        )
    original = module._atomic

    def fail_parent(target, raw):
        if target == runtime and raw == candidate.read_bytes():
            raise OSError("synthetic replacement failure")
        return original(target, raw)

    monkeypatch.setattr(module, "_atomic", fail_parent)
    with pytest.raises(OSError, match="synthetic"):
        upgrade_enrolled_runtime(
            path,
            candidate,
            expected_parent_sha256=pin,
            expected_candidate_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
            control_port=62039,
            apply=True,
        )
    assert child.read_bytes() == previous_child
    assert runtime.read_bytes() == old


def test_upgrade_preserves_generation_metadata_and_checks_derived_capture_lease(tmp_path):
    from uuid import uuid4

    from smartsite_ai.ingestion.configuration_process_lease import ConfigurationProcessLease

    path, doc, env, runtime, old, candidate, child, pin = prepared(tmp_path)
    capture = json.loads(Path(doc["captureManifest"]).read_bytes())
    # SourceProcessDriver uses state/generation.json for non-secret ownership metadata;
    # child credential.json is the distinct runtime credential and must remain untouched.
    alias = uuid4()
    metadata = child.parent / "generation.json"
    metadata.write_text(
        json.dumps({"workerGenerationId": str(uuid4()), "captureLeaseResourceId": str(alias)})
    )
    credential = child.parent / "credential.json"
    credential.write_bytes(b"private synthetic credential")
    before = metadata.read_bytes()
    lease = ConfigurationProcessLease(Path(capture["lockDirectory"]), alias)
    lease.acquire()
    try:
        with pytest.raises(RuntimeError, match="ownership"):
            upgrade_enrolled_runtime(
                path,
                candidate,
                expected_parent_sha256=pin,
                expected_candidate_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
                control_port=62039,
                apply=True,
            )
    finally:
        lease.release()
    upgrade_enrolled_runtime(
        path,
        candidate,
        expected_parent_sha256=pin,
        expected_candidate_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
        control_port=62039,
        apply=True,
    )
    assert metadata.read_bytes() == before
    assert credential.read_bytes() == b"private synthetic credential"


def test_upgrade_rejects_foreign_capture_profile_and_stale_parent_hash(tmp_path):
    path, doc, env, runtime, old, candidate, child, pin = prepared(tmp_path)
    parameters = dict(
        expected_parent_sha256=pin,
        expected_candidate_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
        control_port=62039,
        apply=True,
    )
    with pytest.raises(ValueError, match="parent"):
        upgrade_enrolled_runtime(
            path, candidate, **{**parameters, "expected_parent_sha256": "0" * 64}
        )
    capture_path = child.parent / "capture-manifest.json"
    capture = json.loads(capture_path.read_bytes())
    capture["resourceId"] = "5e63e218-2553-4a33-a4c6-e28070aa9fa7"
    capture_path.write_text(json.dumps(capture))
    with pytest.raises(ValueError, match="capture attribution"):
        upgrade_enrolled_runtime(path, candidate, **parameters)
    capture["resourceId"] = json.loads(Path(doc["captureManifest"]).read_bytes())["resourceId"]
    capture_path.write_text(json.dumps(capture, separators=(",", ":")))
    saved_path = child.parent / "operator-profile.json"
    saved = json.loads(saved_path.read_bytes())
    saved["stateDirectory"] = doc["stateDirectory"]
    saved_path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="child attribution"):
        upgrade_enrolled_runtime(path, candidate, **parameters)
    assert runtime.read_bytes() == old
