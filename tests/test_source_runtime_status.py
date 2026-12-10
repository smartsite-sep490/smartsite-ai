"""Read-only liveness is exact-owner evidence, never a restart decision."""

import asyncio
import json
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr
from test_source_resume import CAMERA, OLD, SCOPE, setup

from smartsite_ai.source_activation import SourceActivationError
from smartsite_ai.source_control_api import source_control_router
from smartsite_ai.source_control_models import SourcePolicy
from smartsite_ai.source_process_driver import SourceProcessDriver
from smartsite_ai.source_runtime_models import RuntimeStatusRequest


def request():
    return RuntimeStatusRequest(
        expectedRevision=3,
        generationBinding={
            "cameraId": CAMERA,
            "workerGenerationId": OLD["workerGenerationId"],
            "streamSessionId": OLD["streamSessionId"],
        },
    )


def process_driver(tmp_path):
    async def ready(_generation):
        raise AssertionError("Status must not poll readiness")

    async def load(_manifest, _generation):
        raise AssertionError("Status must not load configuration")

    return SourceProcessDriver(
        scope=SCOPE,
        command=(str(Path(__import__("sys").executable)),),
        stop_file=tmp_path / "stop",
        generation_file=tmp_path / "generation.json",
        environment={},
        ready=ready,
        resume_camera_id=CAMERA,
        resume_manifest_supported=True,
        resume_configuration_loader=load,
    )


def test_driver_reports_exact_owned_exit_without_wait_or_mutation(tmp_path, monkeypatch):
    class Process:
        returncode = None

        async def wait(self):
            self.returncode = 0

    process = Process()

    async def spawn(*_args, **_kwargs):
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)

    async def run():
        driver = process_driver(tmp_path)
        assert (
            driver.runtime_state(SCOPE, "0", request().generationBinding)
            == "RECONCILIATION_REQUIRED"
        )
        await driver.start(SCOPE, "0", OLD)
        assert driver.runtime_state(SCOPE, "0", request().generationBinding) == "RUNNING"
        process.returncode = 7
        assert driver.runtime_state(SCOPE, "0", request().generationBinding) == "EXITED"
        assert driver.process is process
        for binding in [
            request().generationBinding.model_copy(update={"cameraId": str(uuid4())}),
            request().generationBinding.model_copy(update={"workerGenerationId": str(uuid4())}),
            request().generationBinding.model_copy(update={"streamSessionId": str(uuid4())}),
        ]:
            assert driver.runtime_state(SCOPE, "0", binding) == "RECONCILIATION_REQUIRED"
        assert (
            driver.runtime_state(("foreign", "camera"), "0", request().generationBinding)
            == "RECONCILIATION_REQUIRED"
        )
        assert (
            driver.runtime_state(SCOPE, "other-source", request().generationBinding)
            == "RECONCILIATION_REQUIRED"
        )
        driver.stop_file.write_text("stop")
        assert driver.runtime_state(SCOPE, "0", request().generationBinding) == "STOPPED"
        driver.stop_file.unlink()
        driver._reconciliation_required = True
        assert (
            driver.runtime_state(SCOPE, "0", request().generationBinding)
            == "RECONCILIATION_REQUIRED"
        )
        driver._reconciliation_required = False
        await driver.stop(SCOPE)
        assert driver.runtime_state(SCOPE, "0", request().generationBinding) == "STOPPED"
        assert driver.process is None

    asyncio.run(run())


def test_activator_status_checks_registry_pins_and_is_read_only(tmp_path):
    active, driver = setup(tmp_path)
    calls = []
    driver.runtime_state = lambda *args: calls.append(args) or "EXITED"
    before = active.registry.path.read_bytes()
    result = asyncio.run(active.runtime_status(SCOPE, request()))
    assert result == {
        "sourceRevision": 3,
        "generationBinding": request().generationBinding.model_dump(),
        "state": "EXITED",
        "resourcesReady": False,
        "resourceReason": "NOT_CONFIGURED",
        "admissionConfigured": False,
    }
    assert active.registry.path.read_bytes() == before
    assert len(calls) == 1
    assert OLD["secret"] not in json.dumps(result)
    for update in [
        {"expectedRevision": 4},
        {
            "generationBinding": request().generationBinding.model_copy(
                update={"workerGenerationId": str(uuid4())}
            )
        },
        {
            "generationBinding": request().generationBinding.model_copy(
                update={"streamSessionId": str(uuid4())}
            )
        },
    ]:
        with pytest.raises(SourceActivationError):
            asyncio.run(active.runtime_status(SCOPE, request().model_copy(update=update)))
    assert len(calls) == 1
    row = active.registry.read(SCOPE)
    row["state"] = "STOPPING"
    active.registry.write(SCOPE, row)
    assert (
        asyncio.run(active.runtime_status(SCOPE, request()))["state"] == "RECONCILIATION_REQUIRED"
    )
    assert len(calls) == 1


def test_status_api_auth_scope_strict_validation_and_redaction(tmp_path):
    active, driver = setup(tmp_path)
    driver.runtime_state = lambda *_args: "EXITED"

    async def probe(*_args):
        raise AssertionError("Status cannot open camera")

    app = FastAPI()
    app.include_router(
        source_control_router(
            host_id="edge",
            label="Edge",
            scopes={SCOPE},
            policy=SourcePolicy({}, {}, ()),
            service_token=SecretStr("a" * 48),
            probe=probe,
            activator=active,
        )
    )
    client = TestClient(app)
    url = f"/v1/source-control/{SCOPE[0]}/{SCOPE[1]}/runtime-status"
    headers = {"Authorization": "Bearer " + "a" * 48}
    payload = request().model_dump()
    assert client.post(url, json=payload).status_code == 401
    assert (
        client.post(url.replace("camera-a", "foreign"), headers=headers, json=payload).status_code
        == 404
    )
    for bad in [
        {**payload, "source": "secret"},
        {**payload, "expectedRevision": True},
        {**payload, "generationBinding": {}},
    ]:
        assert client.post(url, headers=headers, json=bad).status_code == 400
    result = client.post(url, headers=headers, json=payload)
    assert result.status_code == 200
    assert result.json()["state"] == "EXITED"
    assert result.headers["cache-control"] == "no-store"
    assert OLD["secret"] not in result.text
    assert (
        client.get(url.rsplit("/", 1)[0] + "/capabilities", headers=headers).json()[
            "runtimeStatusSupported"
        ]
        is True
    )
    driver.runtime_state = lambda *_args: (_ for _ in ()).throw(
        RuntimeError("rtsp://private:secret@host/stream")
    )
    result = client.post(url, headers=headers, json=payload)
    assert result.status_code == 503
    assert "private" not in result.text and "secret" not in result.text


def test_site_dispatch_keeps_status_bound_and_does_not_enroll_camera(tmp_path):
    from test_site_source_operator import configured
    from test_source_operator import CONTROL_TOKEN

    client, owners, _, doc, _ = configured(tmp_path)
    base = f"/v1/source-control/{doc['siteId']}/{doc['cameraExternalId']}"
    headers = {
        "Authorization": f"Bearer {CONTROL_TOKEN}",
        "X-SmartSite-Camera-Id": str(doc["cameraId"]),
    }
    payload = request().model_dump()
    payload["generationBinding"]["cameraId"] = str(doc["cameraId"])
    driver = owners.drivers[str(doc["cameraExternalId"])]
    driver.runtime_state = lambda *_args: "EXITED"
    active = owners.apps[str(doc["cameraExternalId"])].state.source_activator
    active.registry.write(
        (str(doc["siteId"]), str(doc["cameraExternalId"])),
        {
            "state": "RUNNING",
            "sourceKind": "LIVE",
            "sourceRevision": 3,
            "source": "0",
            "currentGenerationId": OLD["workerGenerationId"],
            "generation": OLD,
        },
    )
    before = active.registry.path.read_bytes()
    response = client.post(base + "/runtime-status", headers=headers, json=payload)
    assert response.status_code == 200
    assert response.json()["state"] == "EXITED"
    assert active.registry.path.read_bytes() == before
    assert (
        client.post(
            base + "/runtime-status",
            headers={**headers, "X-SmartSite-Camera-Id": str(uuid4())},
            json=payload,
        ).status_code
        == 409
    )
    count = len(owners.drivers)
    response = client.post(
        base.replace(str(doc["cameraExternalId"]), "unbound") + "/runtime-status",
        headers={**headers, "X-SmartSite-Camera-Id": str(uuid4())},
        json=payload,
    )
    assert response.status_code == 409
    assert len(owners.drivers) == count


def test_legacy_driver_does_not_advertise_or_answer_status(tmp_path):
    active, driver = setup(tmp_path)
    assert not active.supports_runtime_status(SCOPE)
    with pytest.raises(SourceActivationError, match="RUNTIME_STATUS_UNAVAILABLE"):
        asyncio.run(active.runtime_status(SCOPE, request()))
    assert driver.calls == []


def test_status_refuses_unknown_registry_and_invented_driver_states(tmp_path):
    active, driver = setup(tmp_path)
    driver.runtime_state = lambda *_args: "READY_TO_RESTART"
    with pytest.raises(SourceActivationError):
        asyncio.run(active.runtime_status(SCOPE, request()))
    row = active.registry.read(SCOPE)
    for changed in [
        {**row, "sourceKind": "REPLAY"},
        {**row, "currentGenerationId": str(uuid4())},
        {**row, "generation": {**OLD, "streamSessionId": str(uuid4())}},
        {**row, "sourceRevision": True},
    ]:
        active.registry.write(SCOPE, changed)
        with pytest.raises(SourceActivationError):
            asyncio.run(active.runtime_status(SCOPE, request()))


@pytest.mark.parametrize(
    "available,ready,reason",
    [(99, False, "MEMORY_LOW"), (100, True, "READY"), (None, False, "MEMORY_UNAVAILABLE")],
)
def test_exit_resource_admission_uses_reviewed_floor_without_allocating(
    tmp_path, available, ready, reason
):
    from smartsite_ai.runtime.memory_admission import probe_memory_admission
    from smartsite_ai.source_activation import SourceActivator

    active, driver = setup(tmp_path)
    driver.runtime_state = lambda *_args: "EXITED"
    checked = []

    def probe(minimum):
        checked.append(minimum)
        return probe_memory_admission(minimum, available_bytes=lambda: available)

    active = SourceActivator(
        active.registry, driver, minimum_available_memory_bytes=100, memory_probe=probe
    )
    status = asyncio.run(active.runtime_status(SCOPE, request()))
    assert status["resourcesReady"] is ready
    assert status["resourceReason"] == reason
    assert status["admissionConfigured"] is True
    assert checked == [100]
    driver.runtime_state = lambda *_args: "RUNNING"
    status = asyncio.run(active.runtime_status(SCOPE, request()))
    assert status["resourcesReady"] is False and status["resourceReason"] == "NOT_CHECKED"
    assert status["admissionConfigured"] is True
    assert checked == [100]


def test_operator_memory_floor_is_opt_in_inherited_and_strict(tmp_path):
    from test_site_source_operator import configured
    from test_source_operator import CONTROL_TOKEN

    from smartsite_ai.tools.source_operator import OperatorProfile

    client, owners, _, doc, _ = configured(tmp_path)
    assert owners.profile.minimum_available_memory_bytes is None
    headers = {"Authorization": f"Bearer {CONTROL_TOKEN}", "X-SmartSite-Camera-Id": str(uuid4())}
    owners.bind("new", headers["X-SmartSite-Camera-Id"])
    saved = list(owners.root.glob("*/operator-profile.json"))[0]
    assert "minimumAvailableMemoryBytes" not in json.loads(saved.read_text())
    owners.profile = owners.profile.model_copy(update={"minimum_available_memory_bytes": 100})
    configured_camera = str(uuid4())
    owners.bind("configured", configured_camera)
    configured_profile = owners.root / configured_camera / "operator-profile.json"
    assert json.loads(configured_profile.read_text())["minimumAvailableMemoryBytes"] == 100
    configured_app = owners.apps["configured"]
    assert configured_app.state.source_activator.minimum_available_memory_bytes == 100
    for invalid in [True, 0, -1, 1.0, 2**53]:
        with pytest.raises(ValueError):
            OperatorProfile.model_validate(
                {**owners.profile.model_dump(by_alias=True), "minimumAvailableMemoryBytes": invalid}
            )


@pytest.mark.parametrize(
    "state,available,permitted",
    [
        ("EXITED", 100, True),
        ("STOPPED", 100, False),
        ("RUNNING", 100, False),
        ("EXITED", 99, False),
    ],
)
def test_automatic_prepare_rechecks_exit_and_resources_under_same_guard(
    tmp_path, state, available, permitted
):
    from test_source_resume import request as resume_request

    from smartsite_ai.runtime.memory_admission import probe_memory_admission
    from smartsite_ai.source_activation import SourceActivator
    from smartsite_ai.source_resume_models import ResumePrepare

    active, driver = setup(tmp_path)
    observed_locks = []

    def runtime_state(*_args):
        observed_locks.append(active.lock.locked())
        return state

    driver.runtime_state = runtime_state
    active = SourceActivator(
        active.registry,
        driver,
        minimum_available_memory_bytes=100,
        memory_probe=lambda floor: probe_memory_admission(floor, available_bytes=lambda: available),
    )
    req = ResumePrepare.model_validate(
        {**resume_request().model_dump(), "expectedRuntimeState": "EXITED"}
    )
    before = active.registry.path.read_bytes()
    if permitted:
        assert asyncio.run(active.prepare_resume(SCOPE, req))["state"] == "PREPARED"
        assert driver.calls == ["stop"]
        # An already prepared command remains retryable even though its old child stopped.
        assert asyncio.run(active.prepare_resume(SCOPE, req))["state"] == "PREPARED"
        assert driver.calls == ["stop"]
    else:
        with pytest.raises(SourceActivationError):
            asyncio.run(active.prepare_resume(SCOPE, req))
        assert active.registry.path.read_bytes() == before
        assert driver.calls == []
    assert observed_locks and all(observed_locks)


def test_optional_exit_guard_does_not_change_existing_resume_hash_bytes():
    from test_source_resume import request as resume_request

    req = resume_request()
    assert "expectedRuntimeState" not in req.model_dump()
    assert "expectedRuntimeState" not in req.model_dump_json()


@pytest.mark.anyio
async def test_cancelled_status_wait_does_not_mutate_or_touch_driver(tmp_path):
    active, driver = setup(tmp_path)
    calls = []
    driver.runtime_state = lambda *_args: calls.append(True) or "EXITED"
    before = active.registry.path.read_bytes()
    async with active.lock:
        task = asyncio.create_task(active.runtime_status(SCOPE, request()))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not calls and active.registry.path.read_bytes() == before


@pytest.mark.parametrize("guard", [None, "RUNNING", "STOPPED", True])
def test_explicit_automatic_guard_cannot_be_null_or_another_state(guard):
    from test_source_resume import request as resume_request

    from smartsite_ai.source_resume_models import ResumePrepare

    with pytest.raises(ValueError):
        ResumePrepare.model_validate(
            {**resume_request().model_dump(), "expectedRuntimeState": guard}
        )


def test_real_owned_child_exit_is_observed_without_reaping_or_adoption(tmp_path):
    async def run():
        driver = process_driver(tmp_path)
        driver.command = (
            str(Path(__import__("sys").executable)),
            "-I",
            "-c",
            "raise SystemExit(7)",
        )
        await driver.start(SCOPE, "0", OLD)
        process = driver.process
        assert process is not None
        try:
            async with asyncio.timeout(5):
                await process.wait()
            assert driver.runtime_state(SCOPE, "0", request().generationBinding) == "EXITED"
            assert driver.process is process
            restarted = process_driver(tmp_path)
            assert (
                restarted.runtime_state(SCOPE, "0", request().generationBinding)
                == "RECONCILIATION_REQUIRED"
            )
        finally:
            await driver.stop(SCOPE)

    asyncio.run(run())
