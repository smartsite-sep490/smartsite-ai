"""Trusted Site camera enrollment; no physical camera or inference is used."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from test_source_operator import CONTROL_TOKEN, _op, _operator_bundle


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


def enroll(client, base, headers):
    return client.post(
        base + "/probe", headers=headers, json={"kind": "WEBCAM", "deviceId": "usb0"}
    )


def configured(tmp_path: Path, *, browser_budget: int | None = None):
    path, doc, env = _operator_bundle(tmp_path)
    host = Path(str(doc["hostManifest"]))
    value = json.loads(host.read_text())
    value["scopes"] = [[doc["siteId"], "*"]]
    host.write_text(json.dumps(value))
    doc["enrollmentPreviewPorts"] = [62037, 62038]
    if browser_budget is not None:
        doc["browserWorkerGenerationMaxLifetimeSeconds"] = browser_budget
    path.write_text(json.dumps(doc))
    app, owners = _op().build_operator_app(path, env)
    return TestClient(app), owners, path, doc, env


def test_watchdog_propagates_to_newly_enrolled_physical_camera(tmp_path):
    _, _, path, doc, env = configured(tmp_path)
    directory = tmp_path / "supervisor"
    directory.mkdir()
    app, owners = _op().build_operator_app(
        path, env, supervisor_directory=directory, stall_timeout=120
    )
    headers = {
        "Authorization": f"Bearer {CONTROL_TOKEN}",
        "X-SmartSite-Camera-Id": str(uuid4()),
    }
    with TestClient(app) as client:
        result = enroll(client, f"/v1/source-control/{doc['siteId']}/new-camera", headers)
        assert result.status_code == 200
        assert len(owners.drivers) == 2
        for driver in owners.drivers.values():
            assert driver.resume_command == (*driver.command, "--prediction-stall-seconds", "120")


def test_browser_session_budget_does_not_change_physical_child_profile(tmp_path):
    client, _, _, doc, _ = configured(tmp_path, browser_budget=28800)
    camera = str(uuid4())
    headers = {
        "Authorization": f"Bearer {CONTROL_TOKEN}",
        "X-SmartSite-Camera-Id": camera,
    }
    result = enroll(client, f"/v1/source-control/{doc['siteId']}/physical-camera", headers)
    assert result.status_code == 200, result.text
    child = Path(str(doc["stateDirectory"])) / "enrolled" / camera / "operator-profile.json"
    assert "browserWorkerGenerationMaxLifetimeSeconds" not in json.loads(child.read_text())


def test_enrollment_requires_authenticated_exact_site_and_uuid_before_state_creation(tmp_path):
    client, owners, _, doc, _ = configured(tmp_path)
    target = f"/v1/source-control/{doc['siteId']}/new-camera/capabilities"
    root = Path(str(doc["stateDirectory"])) / "enrolled"
    assert not root.exists()
    for headers in [
        {},
        {"Authorization": f"Bearer {CONTROL_TOKEN}"},
        {"Authorization": f"Bearer {CONTROL_TOKEN}", "X-SmartSite-Camera-Id": "bad"},
    ]:
        assert client.get(target, headers=headers).status_code in {400, 401}
        assert not root.exists()
    headers = {"Authorization": f"Bearer {CONTROL_TOKEN}", "X-SmartSite-Camera-Id": str(uuid4())}
    assert (
        client.get(target.replace(str(doc["siteId"]), str(uuid4())), headers=headers).status_code
        == 404
    )
    assert not root.exists()
    result = client.get(target, headers=headers)
    assert result.status_code == 200
    assert result.json()["applySupported"] is True
    assert result.json()["sourceRevision"] == 0
    assert not root.exists()  # capability reads never reserve a slot or write state
    assert len(owners.drivers) == 1
    assert enroll(client, target.removesuffix("/capabilities"), headers).status_code == 200
    profiles = list(root.glob("*/operator-profile.json"))
    assert len(profiles) == 1
    derived = json.loads(profiles[0].read_text())
    assert derived["cameraId"] == headers["X-SmartSite-Camera-Id"]
    assert derived["cameraExternalId"] == "new-camera"
    runtime = json.loads(Path(derived["runtimeManifest"]).read_text())
    assert runtime["cameras"][0]["assignedConfiguration"] is True
    assert (
        runtime["modelSpec"]
        == json.loads(Path(str(doc["runtimeManifest"])).read_text())["modelSpec"]
    )
    assert len(owners.drivers) == 2


def test_pool_capacity_rebinding_duplicate_headers_and_legacy_missing_header(tmp_path):
    client, owners, _, doc, _ = configured(tmp_path)
    headers = {"Authorization": f"Bearer {CONTROL_TOKEN}"}
    base = f"/v1/source-control/{doc['siteId']}"
    assert (
        client.get(f"{base}/{doc['cameraExternalId']}/capabilities", headers=headers).status_code
        == 200
    )
    camera1 = str(uuid4())
    for external, camera in [("first", camera1), ("second", str(uuid4()))]:
        assert (
            client.get(
                f"{base}/{external}/capabilities",
                headers={**headers, "X-SmartSite-Camera-Id": camera},
            ).status_code
            == 200
        )
        assert (
            enroll(
                client, f"{base}/{external}", {**headers, "X-SmartSite-Camera-Id": camera}
            ).status_code
            == 200
        )
    assert (
        client.post(
            f"{base}/third/probe",
            headers={**headers, "X-SmartSite-Camera-Id": str(uuid4())},
            json={"kind": "WEBCAM", "deviceId": "usb0"},
        ).status_code
        == 409
    )
    assert (
        client.get(
            f"{base}/first/capabilities", headers={**headers, "X-SmartSite-Camera-Id": str(uuid4())}
        ).status_code
        == 409
    )
    assert (
        client.get(
            f"{base}/alias/capabilities", headers={**headers, "X-SmartSite-Camera-Id": camera1}
        ).status_code
        == 409
    )
    duplicate = [
        ("Authorization", f"Bearer {CONTROL_TOKEN}"),
        ("X-SmartSite-Camera-Id", camera1),
        ("X-SmartSite-Camera-Id", camera1),
    ]
    assert client.get(f"{base}/first/capabilities", headers=duplicate).status_code == 400
    assert len(owners.drivers) == 3


def test_configured_three_slot_pool_preserves_existing_cameras_and_rejects_fourth(tmp_path):
    path, doc, env = _operator_bundle(tmp_path)
    host = Path(str(doc["hostManifest"]))
    host_doc = json.loads(host.read_text())
    host_doc["scopes"] = [[doc["siteId"], "*"]]
    host.write_text(json.dumps(host_doc))
    doc["enrollmentPreviewPorts"] = [62037, 62038, 62039]
    path.write_text(json.dumps(doc))
    app, owners = _op().build_operator_app(path, env)
    client = TestClient(app)
    identities = [(f"camera-{i}", str(uuid4())) for i in range(3)]
    for external, camera in identities:
        response = enroll(
            client,
            f"/v1/source-control/{doc['siteId']}/{external}",
            {"Authorization": f"Bearer {CONTROL_TOKEN}", "X-SmartSite-Camera-Id": camera},
        )
        assert response.status_code == 200, response.text
    original_ports = dict(owners.ports)
    original_identities = dict(owners.identities)
    _, restored = _op().build_operator_app(path, env)
    assert restored.ports == original_ports
    assert restored.identities == original_identities
    response = enroll(
        client,
        f"/v1/source-control/{doc['siteId']}/fourth",
        {"Authorization": f"Bearer {CONTROL_TOKEN}", "X-SmartSite-Camera-Id": str(uuid4())},
    )
    assert response.status_code == 409
    assert owners.ports == original_ports
    assert owners.identities == original_identities
    root = Path(str(doc["stateDirectory"])) / "enrolled"
    assert len(list(root.iterdir())) == 3


def test_physical_enrollment_pool_is_bounded_to_sixteen_unique_ports(tmp_path):
    from pydantic import ValidationError

    path, doc, _ = _operator_bundle(tmp_path)
    doc["enrollmentPreviewPorts"] = list(range(62100, 62116))
    path.write_text(json.dumps(doc))
    assert len(_op().load_operator_profile(path).enrollment_preview_ports) == 16
    doc["enrollmentPreviewPorts"].append(62116)
    path.write_text(json.dumps(doc))
    with pytest.raises(ValidationError):
        _op().load_operator_profile(path)


@pytest.mark.anyio
async def test_dynamic_operator_real_child_lease_activation_stop_and_restart(tmp_path):
    import asyncio
    import os
    import sys
    from datetime import timedelta

    import httpx

    from smartsite_ai.ingestion.configuration_process_lease import ConfigurationProcessLease

    _, owners, profile_path, doc, env = configured(tmp_path)
    base = f"/v1/source-control/{doc['siteId']}"
    hdr = {"Authorization": f"Bearer {CONTROL_TOKEN}"}
    camera = str(uuid4())
    second = str(uuid4())
    first_headers = {**hdr, "X-SmartSite-Camera-Id": camera}
    second_headers = {**hdr, "X-SmartSite-Camera-Id": second}
    env.update(
        {
            name: os.environ[name]
            for name in (
                "SystemRoot",
                "SYSTEMROOT",
                "PATH",
                "Path",
                "LOCALAPPDATA",
                "APPDATA",
                "USERPROFILE",
            )
            if name in os.environ
        }
    )
    app, _ = _op().build_operator_app(profile_path, env)
    # Use this single owner pool for all requests, process waits and shutdown.
    owners = _
    child = Path(__file__).parent / "fixtures" / "source_control_synthetic_child.py"

    def generation():
        return {
            "workerGenerationId": str(uuid4()),
            "streamSessionId": str(uuid4()),
            "secret": "x" * 43,
            "expiresAt": (datetime.now(UTC) + timedelta(minutes=5))
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"),
        }

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            receipts = []
            for external, headers in [("first", first_headers), ("second", second_headers)]:
                tested = await client.post(
                    f"{base}/{external}/probe",
                    headers=headers,
                    json={"kind": "WEBCAM", "deviceId": "usb0"},
                )
                assert tested.status_code == 200, tested.text
                receipts.append(tested.json()["receiptId"])
                driver = owners.drivers[external]
                driver.command = (
                    str(Path(sys.executable)),
                    str(child.resolve()),
                    driver.command[4],
                )
            command = str(uuid4())
            prepare = await client.post(
                f"{base}/first/prepare",
                headers=first_headers,
                json={"commandId": command, "receiptId": receipts[0], "expectedRevision": 0},
            )
            assert prepare.status_code == 200, prepare.text
            assert prepare.json()["currentGenerationId"] is None
            owner = generation()
            started = await client.post(
                f"{base}/first/commit",
                headers=first_headers,
                json={"commandId": command, "generation": owner},
            )
            assert started.status_code == 200, started.text
            assert started.json()["state"] == "RUNNING"
            physical = ConfigurationProcessLease(
                owners.capture.lock_directory, owners.capture.resource_id
            )
            with pytest.raises(RuntimeError):
                physical.acquire()
            # A second scoped binding cannot probe while this physical resource is held.
            busy = await client.post(
                f"{base}/second/probe",
                headers=second_headers,
                json={"kind": "WEBCAM", "deviceId": "usb0"},
            )
            assert busy.status_code == 409
            second_command = str(uuid4())
            # Fail closed before prepare writes PREPARED or commit writes STARTING/generation.json.
            prepared2 = await client.post(
                f"{base}/second/prepare",
                headers=second_headers,
                json={"commandId": second_command, "receiptId": receipts[1], "expectedRevision": 0},
            )
            assert prepared2.status_code == 409
            assert prepared2.json() == {"code": "SOURCE_BUSY"}
            assert owners.drivers["first"].process.returncode is None
            # The gateway only forwards this already-bound source, preserving owner metadata.
            preview = await client.get(
                "/v1/realtime/configuration-image",
                params={"cameraExternalId": "first"},
                headers={
                    "Authorization": "Bearer " + env["SMARTSITE_AI_PREVIEW_SERVICE_TOKEN"],
                    "X-SmartSite-Camera-Id": camera,
                },
            )
            assert preview.status_code == 200, preview.text
            assert preview.headers["X-SmartSite-Worker-Generation"] == owner["workerGenerationId"]
            assert preview.json()["frame"]["sessionId"] == owner["streamSessionId"]
            assert preview.json()["frame"]["cameraExternalId"] == "first"
            retry = await client.post(
                f"{base}/first/commit",
                headers=first_headers,
                json={"commandId": command, "generation": owner},
            )
            assert retry.json() == started.json()
            driver = owners.drivers["first"]
            process = driver.process
            await owners.close()
            assert process.returncode == 0
            assert driver.process is None
            physical.acquire()
            physical.release()
            denied = await client.get(f"{base}/first/capabilities", headers=first_headers)
            assert denied.status_code == 503
        restored_app, restored = _op().build_operator_app(profile_path, env)
        assert restored.identities["first"] == camera
        assert restored.ports == owners.ports
        assert all(driver.process is None for driver in restored.drivers.values())
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=restored_app), base_url="http://test"
        ) as client:
            # Restart retains the encrypted old receipt/attribution, never adopts a process.
            uncertain = await client.post(
                f"{base}/first/commit",
                headers=first_headers,
                json={"commandId": command, "generation": owner},
            )
            assert uncertain.status_code == 409
        await restored.close()
    finally:
        await asyncio.wait_for(owners.close(), 3)


def test_invalid_mutations_default_off_and_restart_capacity_do_not_expand_state(tmp_path):
    client, owners, profile_path, doc, env = configured(tmp_path)
    base = f"/v1/source-control/{doc['siteId']}/new"
    headers = {"Authorization": f"Bearer {CONTROL_TOKEN}", "X-SmartSite-Camera-Id": str(uuid4())}
    root = Path(str(doc["stateDirectory"])) / "enrolled"
    for raw in [
        b"{",
        b"{}",
        b'{"kind":"WEBCAM","deviceId":"usb0","path":"/arbitrary"}',
        b'{"kind":"WEBCAM","kind":"WEBCAM","deviceId":"usb0"}',
    ]:
        assert (
            client.post(
                base + "/probe",
                headers={**headers, "Content-Type": "application/json"},
                content=raw,
            ).status_code
            == 400
        )
        assert not root.exists()
    assert (
        client.post(
            base + "/prepare",
            headers=headers,
            json={"commandId": str(uuid4()), "receiptId": str(uuid4()), "expectedRevision": 0},
        ).status_code
        == 409
    )
    assert not root.exists()
    assert enroll(client, base, headers).status_code == 200
    app, restored = _op().build_operator_app(profile_path, env)
    again = TestClient(app)
    assert len(restored.drivers) == 2
    assert restored.identities == owners.identities
    assert enroll(again, base, headers).status_code == 200
    assert len(restored.drivers) == 2
    assert len(list(root.iterdir())) == 1
    # Removing opt-in restores the original exact-camera-only app.
    original = json.loads(profile_path.read_text())
    original.pop("enrollmentPreviewPorts")
    profile_path.write_text(json.dumps(original))
    static, _ = _op().build_operator_app(profile_path, env)
    assert TestClient(static).get(base + "/capabilities", headers=headers).status_code == 404


@pytest.mark.anyio
async def test_enrolled_capture_child_binds_issued_session_with_real_capture_runtime(
    tmp_path, monkeypatch
):
    import asyncio
    from datetime import timedelta
    from uuid import UUID

    import httpx

    from smartsite_ai.ingestion.envelope import FrameEnvelope

    _, owners, _, doc, env = configured(tmp_path)
    camera = str(uuid4())
    owners.bind("capture-new", camera)
    derived = owners.drivers["capture-new"].command[4]
    generation = {
        "workerGenerationId": str(uuid4()),
        "streamSessionId": str(uuid4()),
        "secret": "x" * 43,
        "expiresAt": (datetime.now(UTC) + timedelta(minutes=5))
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z"),
    }
    env.update(
        SMARTSITE_AI_SOURCE_RUNTIME_SOURCE="0",
        SMARTSITE_AI_SOURCE_RUNTIME_GENERATION=json.dumps(generation),
    )
    op = _op()

    class SyntheticSource:
        def __init__(self, config):
            self.config = config
            self.source_id = config.stream_id
            self.is_connected = False
            self.sequence = -1
            self.session = uuid4()

        async def connect(self):
            self.is_connected = True

        async def close(self):
            self.is_connected = False

        async def read_frame(self):
            await asyncio.sleep(0.001)
            self.sequence += 1
            return FrameEnvelope(
                stream_id=self.source_id,
                session_id=self.session,
                camera_external_id=self.config.camera_external_id,
                captured_at=datetime.now(UTC),
                width=64,
                height=64,
                sequence_number=self.sequence,
                pixel_format="BGR24",
                payload=bytes([10, 20, 30] * (64 * 64)),
            )

    monkeypatch.setattr(op, "_opencv_source", SyntheticSource, raising=False)

    async def serve(config, *, runtime_factory, stop_requested):
        runtime = runtime_factory(config)
        await runtime.start()
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=runtime.app), base_url="http://capture"
            ) as client:
                for _ in range(100):
                    response = await client.get(
                        "/v1/realtime/configuration-image",
                        params={"cameraExternalId": "capture-new"},
                        headers={
                            "Authorization": "Bearer " + env["SMARTSITE_AI_PREVIEW_SERVICE_TOKEN"]
                        },
                    )
                    if response.status_code == 200:
                        break
                    await asyncio.sleep(0.01)
                assert response.status_code == 200, response.text
                assert UUID(response.json()["frame"]["sessionId"]) == UUID(
                    generation["streamSessionId"]
                )
                assert (
                    response.headers["X-SmartSite-Worker-Generation"]
                    == generation["workerGenerationId"]
                )
        finally:
            released = await runtime.stop()
        return {"nativeReleaseProved": released}

    monkeypatch.setattr(op, "serve_host", serve)
    assert await op.run_operator_child(Path(derived), env) == 0


@pytest.mark.anyio
async def test_assigned_resume_loader_uses_validated_new_generation_headers(tmp_path, monkeypatch):
    from datetime import timedelta

    import httpx
    from test_tracked_runtime_selection import document

    from smartsite_ai.source_resume_models import ResumeConfiguration, ResumeManifest

    _, owners, _, doc, _env = configured(tmp_path)
    camera = str(uuid4())
    owners.bind("resume-new", camera)
    driver = owners.drivers["resume-new"]
    _, bundle = document(tmp_path / "runtime")
    # Rebind the permitted synthetic canonical bundle to the new camera; hash is recomputed.
    from smartsite_ai.core.canonical_hash import compute_canonical_payload_hash
    from smartsite_ai.domain.policy_configuration_bundle import CameraPolicyConfigurationBundle

    value = bundle.model_dump(mode="json", by_alias=True)
    value["cameraId"] = camera
    value["cameraExternalId"] = "resume-new"
    value.pop("bundleSha256")
    value["bundleSha256"] = compute_canonical_payload_hash(value)
    bound = CameraPolicyConfigurationBundle.model_validate_json(json.dumps(value))
    requests = []
    original = __import__(
        "smartsite_ai.tools.source_operator", fromlist=["BackendConfigurationClient"]
    ).BackendConfigurationClient

    def transport(request):
        requests.append(request)
        return httpx.Response(
            200,
            json=bound.model_dump(mode="json", by_alias=True),
            headers={"ETag": '"sha256:' + bound.bundle_sha256 + '"'},
        )

    monkeypatch.setattr(
        _op(),
        "BackendConfigurationClient",
        lambda *args, **kwargs: original(*args, **kwargs, transport=httpx.MockTransport(transport)),
    )
    generation = {
        "workerGenerationId": str(uuid4()),
        "streamSessionId": str(uuid4()),
        "secret": "x" * 43,
        "expiresAt": (datetime.now(UTC) + timedelta(minutes=5))
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z"),
    }
    expected = ResumeManifest.model_validate(
        {
            "generationBinding": {
                "cameraId": camera,
                "workerGenerationId": generation["workerGenerationId"],
                "streamSessionId": generation["streamSessionId"],
            },
            "configuration": {
                "configurationVersion": bound.configuration_version,
                "viewRevision": bound.view_revision,
                "bundleSha256": bound.bundle_sha256,
            },
        }
    )
    result = await driver.resume_configuration_loader(expected, generation)
    assert isinstance(result, ResumeConfiguration)
    assert requests[0].url.path.endswith("/" + camera + "/configuration-bundle/v2")
    assert requests[0].headers["x-worker-site-id"] == doc["siteId"]
    assert requests[0].headers["x-worker-generation-id"] == generation["workerGenerationId"]
    assert requests[0].headers["x-worker-stream-session-id"] == generation["streamSessionId"]
    assert requests[0].headers["x-worker-generation-secret"] == generation["secret"]


@pytest.mark.anyio
async def test_shutdown_drains_inflight_mutating_call_before_returning(tmp_path):
    import asyncio

    import httpx
    from fastapi import FastAPI

    _, owners, profile_path, doc, env = configured(tmp_path)
    app, owners = _op().build_operator_app(profile_path, env)
    entered, released = asyncio.Event(), asyncio.Event()
    pending = FastAPI()
    base = f"/v1/source-control/{doc['siteId']}/{doc['cameraExternalId']}"

    @pending.post(base + "/commit")
    async def commit():
        entered.set()
        await released.wait()
        return {"state": "RUNNING"}

    owners.apps[doc["cameraExternalId"]] = pending
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        work = asyncio.create_task(
            client.post(
                base + "/commit",
                headers={"Authorization": f"Bearer {CONTROL_TOKEN}"},
                json={"commandId": str(uuid4()), "generation": {}},
            )
        )
        await entered.wait()
        closing = asyncio.create_task(owners.close())
        try:
            await asyncio.sleep(0)
            assert not closing.done()
        finally:
            released.set()
            await asyncio.gather(work, closing)
        assert owners.closed


@pytest.mark.anyio
async def test_global_site_scope_enrolls_two_sites_and_denies_rebind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from uuid import UUID

    import httpx
    from test_tracked_runtime_selection import document

    from smartsite_ai.core.canonical_hash import compute_canonical_payload_hash
    from smartsite_ai.domain.policy_configuration_bundle import CameraPolicyConfigurationBundle
    from smartsite_ai.runtime.manifest import load_manifest_bytes
    from smartsite_ai.runtime.source_control_child import bind_source_control_child_memory
    from smartsite_ai.source_control_models import SourcePolicy
    from smartsite_ai.source_resume_models import ResumeConfiguration, ResumeManifest

    shared_dir = tmp_path / "shared"
    shared_dir.mkdir()
    path, doc, env = _operator_bundle(
        shared_dir,
        host_scopes=[["*", "*"]],
        profile_overrides={
            "enrollmentPreviewPorts": [62037, 62038],
            "browserWorkerPreviewPorts": [62041, 62042],
        },
    )
    op = _op()
    app, owners = op.build_operator_app(path, env)
    site_a, site_b, site_c = str(uuid4()), str(uuid4()), str(uuid4())
    cam_a, cam_b, cam_c = str(uuid4()), str(uuid4()), str(uuid4())
    hdr_auth = {"Authorization": f"Bearer {CONTROL_TOKEN}"}
    enrolled_root = Path(str(doc["stateDirectory"])) / "enrolled"

    try:
        assert owners.global_site_scope is True
        template_ext = str(doc["cameraExternalId"])
        assert owners.sites[template_ext] == str(doc["siteId"]).lower()

        # Parent template child app runs with _single=True (no nested browser worker capacity).
        with TestClient(owners.apps[template_ext]) as single_client:
            nested = single_client.get(
                f"/v1/browser-workers/{site_a}/{cam_a}/{uuid4()}/status",
                headers={**hdr_auth, "X-SmartSite-Camera-Id": cam_a},
            )
            assert nested.status_code == 404

        with TestClient(app) as client:
            for bad_site in (site_a.upper(), "*", "not-a-site"):
                r_bad = client.get(
                    f"/v1/source-control/{bad_site}/new-cam/capabilities",
                    headers={**hdr_auth, "X-SmartSite-Camera-Id": cam_a},
                )
                assert r_bad.status_code == 404
            assert (
                client.get(
                    f"/v1/source-control/{site_a}/new-cam/capabilities",
                    headers=hdr_auth,
                ).status_code
                == 400
            )
            assert not enrolled_root.exists()

            for site_id, cam_id, ext in (
                (site_a, cam_a, "site-a-cam"),
                (site_b, cam_b, "site-b-cam"),
            ):
                cam_headers = {**hdr_auth, "X-SmartSite-Camera-Id": cam_id}
                caps = client.get(
                    f"/v1/source-control/{site_id}/{ext}/capabilities",
                    headers=cam_headers,
                )
                assert caps.status_code == 200
                assert caps.json()["applySupported"] is True
                assert caps.json()["configurationResumeSupported"] is True
                assert len(list(enrolled_root.iterdir())) == 0 if enrolled_root.exists() else True

            for site_id, cam_id, ext in (
                (site_a, cam_a, "site-a-cam"),
                (site_b, cam_b, "site-b-cam"),
            ):
                cam_headers = {**hdr_auth, "X-SmartSite-Camera-Id": cam_id}
                probed = client.post(
                    f"/v1/source-control/{site_id}/{ext}/probe",
                    headers=cam_headers,
                    json={"kind": "WEBCAM", "deviceId": "usb0"},
                )
                assert probed.status_code == 200

            assert owners.sites["site-a-cam"] == site_a
            assert owners.sites["site-b-cam"] == site_b

            # Derived child manifests bind requested Site while keeping template model/host intact
            template_runtime = json.loads(Path(str(doc["runtimeManifest"])).read_text())
            prof_b = json.loads(
                (enrolled_root / cam_b / "operator-profile.json").read_text(encoding="utf-8")
            )
            rt_b = json.loads((enrolled_root / cam_b / "runtime-manifest.json").read_text())
            assert prof_b["siteId"] == site_b
            assert prof_b["hostManifest"] == doc["hostManifest"]
            assert rt_b["cameras"][0]["trackedV17"]["siteId"] == site_b
            assert rt_b["cameras"][0]["assignedConfiguration"] is True
            assert rt_b["modelSpec"] == template_runtime["modelSpec"]

            # Assigned resume loader + child memory binding work for foreign enrolled Site B
            bundle_dir = tmp_path / "bundle-b"
            bundle_dir.mkdir()
            _, bundle = document(bundle_dir)
            raw_b = bundle.model_dump(mode="json", by_alias=True)
            raw_b["cameraId"] = cam_b
            raw_b["cameraExternalId"] = "site-b-cam"
            raw_b.pop("bundleSha256")
            raw_b["bundleSha256"] = compute_canonical_payload_hash(raw_b)
            bound_b = CameraPolicyConfigurationBundle.model_validate_json(json.dumps(raw_b))
            requests: list[httpx.Request] = []
            orig_client = __import__(
                "smartsite_ai.tools.source_operator", fromlist=["BackendConfigurationClient"]
            ).BackendConfigurationClient

            def _transport(request: httpx.Request) -> httpx.Response:
                requests.append(request)
                return httpx.Response(
                    200,
                    json=bound_b.model_dump(mode="json", by_alias=True),
                    headers={"ETag": f'"sha256:{bound_b.bundle_sha256}"'},
                )

            monkeypatch.setattr(
                op,
                "BackendConfigurationClient",
                lambda *a, **kw: orig_client(*a, **kw, transport=httpx.MockTransport(_transport)),
            )
            gen_b = {
                "workerGenerationId": str(uuid4()),
                "streamSessionId": str(uuid4()),
                "secret": "x" * 43,
                "expiresAt": (datetime.now(UTC) + timedelta(minutes=5))
                .isoformat(timespec="milliseconds")
                .replace("+00:00", "Z"),
            }
            expected_b = ResumeManifest.model_validate(
                {
                    "generationBinding": {
                        "cameraId": cam_b,
                        "workerGenerationId": gen_b["workerGenerationId"],
                        "streamSessionId": gen_b["streamSessionId"],
                    },
                    "configuration": {
                        "configurationVersion": bound_b.configuration_version,
                        "viewRevision": bound_b.view_revision,
                        "bundleSha256": bound_b.bundle_sha256,
                    },
                }
            )
            res = await owners.drivers["site-b-cam"].resume_configuration_loader(expected_b, gen_b)
            assert isinstance(res, ResumeConfiguration)
            assert requests[0].headers["x-worker-site-id"] == site_b

            child_manifest, _ = bind_source_control_child_memory(
                load_manifest_bytes(Path(prof_b["runtimeManifest"]).read_bytes()),
                policy=SourcePolicy(owners.host.webcams, owners.host.videos, owners.host.networks),
                scopes=set(owners.host.scopes),
                camera_id=UUID(cam_b),
                environ={
                    "SMARTSITE_AI_SOURCE_RUNTIME_SOURCE": "0",
                    "SMARTSITE_AI_SOURCE_RUNTIME_GENERATION": json.dumps(gen_b),
                },
                expected=expected_b,
            )
            assert child_manifest.cameras[0].tracked_v17.site_id == UUID(site_b)

            # Cross-site camera UUID/external rebinds and capacity exhaustion reject before state
            assert (
                client.post(
                    f"/v1/source-control/{site_b}/site-a-cam/probe",
                    headers={**hdr_auth, "X-SmartSite-Camera-Id": cam_a},
                    json={"kind": "WEBCAM", "deviceId": "usb0"},
                ).status_code
                == 409
            )
            assert (
                client.get(
                    f"/v1/source-control/{site_b}/site-a-cam/capabilities",
                    headers={**hdr_auth, "X-SmartSite-Camera-Id": cam_a},
                ).status_code
                == 409
            )
            assert (
                client.post(
                    f"/v1/source-control/{site_b}/rebound-uuid/probe",
                    headers={**hdr_auth, "X-SmartSite-Camera-Id": cam_a},
                    json={"kind": "WEBCAM", "deviceId": "usb0"},
                ).status_code
                == 409
            )
            assert (
                client.post(
                    f"/v1/source-control/{site_c}/site-c-cam/probe",
                    headers={**hdr_auth, "X-SmartSite-Camera-Id": cam_c},
                    json={"kind": "WEBCAM", "deviceId": "usb0"},
                ).status_code
                == 409
            )
            assert len(list(enrolled_root.iterdir())) == 2

        # Restart preserves exact Sites and blocks cross-site rebind
        app2, restored = op.build_operator_app(path, env)
        try:
            assert restored.sites["site-a-cam"] == site_a
            assert restored.sites["site-b-cam"] == site_b
            with TestClient(app2) as c2:
                assert (
                    c2.post(
                        f"/v1/source-control/{site_b}/site-a-cam/probe",
                        headers={**hdr_auth, "X-SmartSite-Camera-Id": cam_a},
                        json={"kind": "WEBCAM", "deviceId": "usb0"},
                    ).status_code
                    == 409
                )
        finally:
            await restored.close()

        # Revoking ["*", "*"] back to exact Site fails closed at startup for enrolled foreign Sites
        host_path = Path(str(doc["hostManifest"]))
        host_doc = json.loads(host_path.read_text(encoding="utf-8"))
        host_doc["scopes"] = [[doc["siteId"], "*"]]
        host_path.write_text(json.dumps(host_doc), encoding="utf-8")
        with pytest.raises(ValueError):
            op.build_operator_app(path, env)
    finally:
        await owners.close()

    # Exact-Site scope still denies foreign Sites with zero files
    exact_dir = tmp_path / "exact"
    exact_dir.mkdir()
    exact_path, exact_doc, exact_env = _operator_bundle(
        exact_dir,
        profile_overrides={"enrollmentPreviewPorts": [62039, 62040]},
    )
    e_host = Path(str(exact_doc["hostManifest"]))
    e_doc = json.loads(e_host.read_text(encoding="utf-8"))
    e_doc["scopes"] = [[exact_doc["siteId"], "*"]]
    e_host.write_text(json.dumps(e_doc), encoding="utf-8")
    exact_app, exact_owners = op.build_operator_app(exact_path, exact_env)
    try:
        foreign_site = str(uuid4())
        foreign_cam = str(uuid4())
        with TestClient(exact_app) as ec:
            assert (
                ec.post(
                    f"/v1/source-control/{foreign_site}/foreign-cam/probe",
                    headers={**hdr_auth, "X-SmartSite-Camera-Id": foreign_cam},
                    json={"kind": "WEBCAM", "deviceId": "usb0"},
                ).status_code
                == 404
            )
            assert not (Path(str(exact_doc["stateDirectory"])) / "enrolled").exists()
    finally:
        await exact_owners.close()


@pytest.mark.anyio
async def test_physical_and_browser_mutual_exclusion_before_allocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_browser_worker_control import FIXTURE_CHILD, _free_ports, _payload

    ports = _free_ports(4)
    browser_ports, enroll_ports = ports[:2], ports[2:]
    shared = tmp_path / "mutual"
    shared.mkdir()
    path, doc, env = _operator_bundle(
        shared,
        host_scopes=[["*", "*"]],
        profile_overrides={
            "enrollmentPreviewPorts": enroll_ports,
            "browserWorkerPreviewPorts": browser_ports,
        },
    )
    bw_mod = __import__("smartsite_ai.browser_worker_control", fromlist=["BROWSER_RUNTIME_TARGET"])
    monkeypatch.setattr(bw_mod, "BROWSER_RUNTIME_TARGET", (str(FIXTURE_CHILD),))

    op = _op()
    app, owners = op.build_operator_app(path, env)
    site_a = str(uuid4())
    cam_a, cam_b, cam_c = str(uuid4()), str(uuid4()), str(uuid4())
    gen_a, gen_b, gen_c = str(uuid4()), str(uuid4()), str(uuid4())
    hdr_auth = {"Authorization": f"Bearer {CONTROL_TOKEN}"}
    enrolled_root = Path(str(doc["stateDirectory"])) / "enrolled"
    workers_root = Path(str(doc["stateDirectory"])) / "browser-workers"

    try:
        with TestClient(app) as client:
            # 1. Start active browser worker for (site_a, cam_a, "cam-a")
            assert (
                client.post(
                    f"/v1/browser-workers/{site_a}/{cam_a}/{gen_a}/start",
                    headers={**hdr_auth, "X-SmartSite-Camera-Id": cam_a},
                    json=_payload(
                        site_id=site_a,
                        camera_id=cam_a,
                        generation_id=gen_a,
                        camera_external_id="cam-a",
                    ),
                ).status_code
                == 200
            )
            # Same-(site, camera, external) physical probe rejects 409 before enrollment
            phys_while_active = client.post(
                f"/v1/source-control/{site_a}/cam-a/probe",
                headers={**hdr_auth, "X-SmartSite-Camera-Id": cam_a},
                json={"kind": "WEBCAM", "deviceId": "usb0"},
            )
            assert phys_while_active.status_code == 409
            assert phys_while_active.json() == {"code": "CAMERA_BINDING_CONFLICT"}
            assert not (enrolled_root / cam_a).exists()
            assert len(owners.drivers) == 1

            # 2. Clean stop lifts conflict; same-(site, camera, external) physical probe succeeds
            assert (
                client.post(
                    f"/v1/browser-workers/{site_a}/{cam_a}/{gen_a}/stop",
                    headers={**hdr_auth, "X-SmartSite-Camera-Id": cam_a},
                    json={},
                ).status_code
                == 200
            )
            assert (
                client.post(
                    f"/v1/source-control/{site_a}/cam-a/probe",
                    headers={**hdr_auth, "X-SmartSite-Camera-Id": cam_a},
                    json={"kind": "WEBCAM", "deviceId": "usb0"},
                ).status_code
                == 200
            )
            assert (enrolled_root / cam_a).exists()

            # 3. Unresolved browser marker on cam_b blocks physical probe before allocation
            marker = bw_mod._UnresolvedOwnerMarker(
                siteId=site_a,
                cameraId=cam_b,
                generationId=gen_b,
                previewPort=browser_ports[0],
            )
            owners.browser_workers._unresolved_by_gen[gen_b] = marker
            owners.browser_workers._unresolved_by_camera.setdefault(cam_b, []).append(marker)
            owners.browser_workers._unresolved_ports.add(browser_ports[0])
            phys_while_unresolved = client.post(
                f"/v1/source-control/{site_a}/cam-b/probe",
                headers={**hdr_auth, "X-SmartSite-Camera-Id": cam_b},
                json={"kind": "WEBCAM", "deviceId": "usb0"},
            )
            assert phys_while_unresolved.status_code == 409
            assert phys_while_unresolved.json() == {"code": "CAMERA_BINDING_CONFLICT"}
            assert not (enrolled_root / cam_b).exists()

            # 4. Physical driver process!=None or _reconciliation_required=True blocks browser start
            assert (
                client.post(
                    f"/v1/source-control/{site_a}/cam-c/probe",
                    headers={**hdr_auth, "X-SmartSite-Camera-Id": cam_c},
                    json={"kind": "WEBCAM", "deviceId": "usb0"},
                ).status_code
                == 200
            )
            drv = owners.drivers["cam-c"]
            assert drv.current_source is None
            drv.process = type("_Proc", (), {"returncode": None})()
            try:
                bw_with_proc = client.post(
                    f"/v1/browser-workers/{site_a}/{cam_c}/{gen_c}/start",
                    headers={**hdr_auth, "X-SmartSite-Camera-Id": cam_c},
                    json=_payload(
                        site_id=site_a,
                        camera_id=cam_c,
                        generation_id=gen_c,
                        camera_external_id="cam-c",
                    ),
                )
                assert bw_with_proc.status_code == 409
                assert bw_with_proc.json() == {"code": "CAMERA_PHYSICAL_SOURCE_ACTIVE"}
                assert not (workers_root / cam_c).exists()
            finally:
                drv.process = None

            drv._reconciliation_required = True
            bw_reconcile = client.post(
                f"/v1/browser-workers/{site_a}/{cam_c}/{gen_c}/start",
                headers={**hdr_auth, "X-SmartSite-Camera-Id": cam_c},
                json=_payload(
                    site_id=site_a,
                    camera_id=cam_c,
                    generation_id=gen_c,
                    camera_external_id="cam-c",
                ),
            )
            assert bw_reconcile.status_code == 409
            assert bw_reconcile.json() == {"code": "CAMERA_PHYSICAL_SOURCE_ACTIVE"}
            assert not (workers_root / cam_c).exists()
    finally:
        await owners.close()


@pytest.mark.anyio
async def test_site_operator_media_proxy_optin_metadata_query_gates_and_forwarding(
    tmp_path: Path,
) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qsl, urlsplit

    import httpx

    from smartsite_ai import browser_worker_control as bw_mod

    path, doc, env = _operator_bundle(tmp_path)
    host_path = Path(str(doc["hostManifest"]))
    host_doc = json.loads(host_path.read_text(encoding="utf-8"))
    host_doc["scopes"] = [[doc["siteId"], "*"]]
    host_path.write_text(json.dumps(host_doc), encoding="utf-8")

    # Allocate dedicated loopback ports for physical spy server and browser worker spy server.
    phys_received: list[tuple[str, list[tuple[str, str]]]] = []
    phys_gen = str(uuid4())
    phys_wrong_gen = False
    preview_token = env["SMARTSITE_AI_PREVIEW_SERVICE_TOKEN"]

    class _PhysSpyHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args: object) -> None:
            pass

        def do_GET(self) -> None:
            if self.headers.get("Authorization") != f"Bearer {preview_token}":
                self.send_error(401)
                return
            parsed = urlsplit(self.path)
            query_items = parse_qsl(parsed.query, keep_blank_values=True)
            phys_received.append((parsed.path, query_items))
            emitted_gen = "00000000-0000-4000-8000-000000000888" if phys_wrong_gen else phys_gen
            if parsed.path == "/v1/realtime/video-stream":
                body = (json.dumps({"ok": True, "query": query_items}) + "\n").encode("utf-8")
                ctype = "application/x-ndjson"
            else:
                body = json.dumps({"ok": True, "query": query_items}).encode("utf-8")
                ctype = "application/json"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-SmartSite-Worker-Generation", emitted_gen)
            if parsed.path == "/v1/realtime/video-stream":
                self.send_header("X-Accel-Buffering", "no")
            else:
                self.send_header("X-Accel-Buffering", "yes")
            self.end_headers()
            self.wfile.write(body)

    import socket

    with (
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s1,
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s2,
    ):
        s1.bind(("127.0.0.1", 0))
        s2.bind(("127.0.0.1", 0))
        browser_port_1 = s1.getsockname()[1]
        browser_port_2 = s2.getsockname()[1]

    doc["enrollmentPreviewPorts"] = [62037, 62038]
    doc["browserWorkerPreviewPorts"] = [browser_port_1, browser_port_2]
    path.write_text(json.dumps(doc), encoding="utf-8")

    app, owners = _op().build_operator_app(path, env)
    external = str(doc["cameraExternalId"])
    camera_id = str(doc["cameraId"])
    other_camera_id = str(uuid4())

    phys_server = ThreadingHTTPServer(("127.0.0.1", 0), _PhysSpyHandler)
    phys_thread = threading.Thread(target=phys_server.serve_forever, daemon=True)
    phys_thread.start()

    browser_received: list[tuple[str, list[tuple[str, str]]]] = []
    browser_gen = str(uuid4())
    browser_cam = str(uuid4())
    browser_ext = "op-browser-optin-1"

    class _BrowserSpyHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args: object) -> None:
            pass

        def do_GET(self) -> None:
            if self.headers.get("Authorization") != f"Bearer {preview_token}":
                self.send_error(401)
                return
            parsed = urlsplit(self.path)
            query_items = parse_qsl(parsed.query, keep_blank_values=True)
            browser_received.append((parsed.path, query_items))
            body = (json.dumps({"ok": True, "query": query_items}) + "\n").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-SmartSite-Worker-Generation", browser_gen)
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            self.wfile.write(body)

    browser_server: ThreadingHTTPServer | None = None
    browser_thread: threading.Thread | None = None

    class _FakeProc:
        returncode = None

        def terminate(self) -> None:
            self.returncode = 0

        def kill(self) -> None:
            self.returncode = -9

        async def wait(self) -> int:
            self.returncode = 0
            return 0

    async def _phys_gen_id(_scope: object) -> str:
        return phys_gen

    owners.ports[external] = phys_server.server_port
    owners.drivers[external].process = _FakeProc()  # type: ignore[assignment]
    owners.drivers[external]._current_source = "0"
    owners.drivers[external].generation_id = _phys_gen_id  # type: ignore[method-assign]

    preview_headers = {
        "Authorization": f"Bearer {preview_token}",
        "X-SmartSite-Camera-Id": camera_id,
    }

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://operator"
        ) as client:
            # 1. Default omitted metadataVersion on physical path unchanged for all 3 endpoints
            for endpoint, expected_ct in (
                ("video-stream", "application/x-ndjson"),
                ("preview/latest", "application/json"),
                ("configuration-image", "application/json"),
            ):
                phys_received.clear()
                resp = await client.get(
                    f"/v1/realtime/{endpoint}?cameraExternalId={external}",
                    headers=preview_headers,
                )
                assert resp.status_code == 200
                assert resp.headers.get("x-smartsite-worker-generation") == phys_gen
                assert resp.headers.get("content-type", "").startswith(expected_ct)
                if endpoint == "video-stream":
                    assert resp.headers.get("x-accel-buffering") == "no"
                else:
                    assert "x-accel-buffering" not in resp.headers
                assert phys_received == [
                    (f"/v1/realtime/{endpoint}", [("cameraExternalId", external)])
                ]

            # 2. Opt-in metadataVersion=1 forwarded strictly on video-stream (either param order)
            for raw_qs in (
                f"cameraExternalId={external}&metadataVersion=1",
                f"metadataVersion=1&cameraExternalId={external}",
            ):
                phys_received.clear()
                resp = await client.get(
                    f"/v1/realtime/video-stream?{raw_qs}",
                    headers=preview_headers,
                )
                assert resp.status_code == 200
                assert resp.headers.get("x-smartsite-worker-generation") == phys_gen
                assert phys_received == [
                    (
                        "/v1/realtime/video-stream",
                        [("cameraExternalId", external), ("metadataVersion", "1")],
                    )
                ]

            # 3. Reject metadataVersion on preview/latest and configuration-image before upstream
            for endpoint in ("preview/latest", "configuration-image"):
                phys_received.clear()
                bad_op = await client.get(
                    f"/v1/realtime/{endpoint}?cameraExternalId={external}&metadataVersion=1",
                    headers=preview_headers,
                )
                assert bad_op.status_code == 400
                assert bad_op.json() == {"code": "INVALID_PREVIEW_QUERY"}
                assert phys_received == []

            # 4. Reject invalid values, whitespace, duplicates, unknown keys, missing/empty camera
            invalid_queries = (
                f"cameraExternalId={external}&metadataVersion=",
                f"cameraExternalId={external}&metadataVersion",
                f"cameraExternalId={external}&metadataVersion=0",
                f"cameraExternalId={external}&metadataVersion=2",
                f"cameraExternalId={external}&metadataVersion=1.0",
                f"cameraExternalId={external}&metadataVersion=%201",
                f"cameraExternalId={external}&metadataVersion=1%20",
                f"cameraExternalId={external}&metadataVersion=%091",
                f"cameraExternalId={external}&cameraExternalId={external}",
                f"cameraExternalId={external}&cameraExternalId=other-cam",
                f"cameraExternalId={external}&metadataVersion=1&metadataVersion=1",
                f"cameraExternalId={external}&metadataVersion=1&metadataVersion=2",
                f"cameraExternalId={external}&extra=1",
                f"cameraExternalId={external}&metadataVersion=1&extra=1",
                f"cameraExternalId={external}&metadataversion=1",
                "metadataVersion=1",
                "cameraExternalId=&metadataVersion=1",
                "",
            )
            for raw_qs in invalid_queries:
                phys_received.clear()
                url = (
                    f"/v1/realtime/video-stream?{raw_qs}" if raw_qs else "/v1/realtime/video-stream"
                )
                bad = await client.get(url, headers=preview_headers)
                assert bad.status_code == 400, f"expected 400 for {raw_qs!r}, got {bad.status_code}"
                assert bad.json() == {"code": "INVALID_PREVIEW_QUERY"}, (
                    f"unexpected error code for {raw_qs!r}: {bad.json()}"
                )
                assert phys_received == [], f"upstream contacted for invalid query {raw_qs!r}"

            # 5. Preserve auth, unknown op, camera binding header, unknown camera, generation fence
            phys_received.clear()
            assert (
                await client.get(
                    f"/v1/realtime/video-stream?cameraExternalId={external}&metadataVersion=1"
                )
            ).status_code == 401
            assert phys_received == []

            bad_op = await client.get(
                f"/v1/realtime/not-a-media-op?cameraExternalId={external}",
                headers=preview_headers,
            )
            assert bad_op.status_code == 400
            assert bad_op.json() == {"code": "INVALID_CAMERA_BINDING"}
            assert phys_received == []

            wrong_cam = await client.get(
                f"/v1/realtime/video-stream?cameraExternalId={external}&metadataVersion=1",
                headers={
                    "Authorization": f"Bearer {preview_token}",
                    "X-SmartSite-Camera-Id": other_camera_id,
                },
            )
            assert wrong_cam.status_code == 400
            assert wrong_cam.json() == {"code": "INVALID_CAMERA_BINDING"}
            assert phys_received == []

            unknown_cam = await client.get(
                "/v1/realtime/video-stream?cameraExternalId=missing-cam&metadataVersion=1",
                headers=preview_headers,
            )
            assert unknown_cam.status_code == 404
            assert phys_received == []

            phys_wrong_gen = True
            bad_gen = await client.get(
                f"/v1/realtime/video-stream?cameraExternalId={external}&metadataVersion=1",
                headers=preview_headers,
            )
            assert bad_gen.status_code == 503
            assert bad_gen.json() == {"code": "SOURCE_UNAVAILABLE"}
            phys_wrong_gen = False

            # 6. Combined site_source_operator -> proxy_browser_media forwarding & rejection
            assert owners.browser_workers is not None

            async def _stub_launcher(*_args: object, **_kwargs: object) -> _FakeProc:
                return _FakeProc()

            owners.browser_workers._launcher = _stub_launcher
            lease_id = str(uuid4())
            expires = (
                (datetime.now(UTC) + timedelta(seconds=120))
                .isoformat(timespec="milliseconds")
                .replace("+00:00", "Z")
            )
            start_bw = await client.post(
                f"/v1/browser-workers/{doc['siteId']}/{browser_cam}/{browser_gen}/start",
                headers={
                    "Authorization": f"Bearer {CONTROL_TOKEN}",
                    "X-SmartSite-Camera-Id": browser_cam,
                },
                json={
                    "cameraExternalId": browser_ext,
                    "reader": {
                        "siteId": doc["siteId"],
                        "cameraId": browser_cam,
                        "leaseId": lease_id,
                        "readerSecret": "r" * 43,
                    },
                    "generation": {
                        "workerGenerationId": browser_gen,
                        "streamSessionId": lease_id,
                        "secret": "g" * 43,
                        "expiresAt": expires,
                    },
                },
            )
            assert start_bw.status_code == 200
            active_bw = owners.browser_workers.active_preview_slot(browser_ext)
            assert active_bw is not None
            _, _, active_bw_port = active_bw
            browser_server = ThreadingHTTPServer(("127.0.0.1", active_bw_port), _BrowserSpyHandler)
            browser_thread = threading.Thread(target=browser_server.serve_forever, daemon=True)
            browser_thread.start()

            bw_headers = {
                "Authorization": f"Bearer {preview_token}",
                "X-SmartSite-Camera-Id": browser_cam,
            }
            bw_ok = await client.get(
                f"/v1/realtime/video-stream?cameraExternalId={browser_ext}&metadataVersion=1",
                headers=bw_headers,
            )
            assert bw_ok.status_code == 200
            assert bw_ok.headers.get("x-accel-buffering") == "no"
            assert bw_ok.headers.get("x-smartsite-worker-generation") == browser_gen
            assert browser_received == [
                (
                    "/v1/realtime/video-stream",
                    [("cameraExternalId", browser_ext), ("metadataVersion", "1")],
                )
            ]

            browser_received.clear()
            bw_bad = await client.get(
                f"/v1/realtime/preview/latest?cameraExternalId={browser_ext}&metadataVersion=1",
                headers=bw_headers,
            )
            assert bw_bad.status_code == 400
            assert bw_bad.json() == {"code": "INVALID_PREVIEW_QUERY"}
            assert browser_received == []
            assert isinstance(bw_mod.BROWSER_MEDIA_OPERATIONS, frozenset)
    finally:
        if browser_server is not None:
            browser_server.shutdown()
            browser_server.server_close()
        if browser_thread is not None:
            browser_thread.join(timeout=2)
        phys_server.shutdown()
        phys_server.server_close()
        phys_thread.join(timeout=2)
        await owners.close()
