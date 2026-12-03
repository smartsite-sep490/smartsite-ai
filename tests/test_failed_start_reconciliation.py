"""TDD tests for trusted failed-start reconciliation (exit, OS lease, exact generation)."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from uuid import uuid4

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr
from test_source_resume import Driver as LegacyResumeDriver
from test_stopped_owner_resume import (
    CAMERA_ID,
    CMD_3,
    CMD_NEW,
    CMD_OLD,
    CONFIG,
    GEN1,
    GEN2,
    GEN3,
    RESOURCE_ID,
    SCOPE,
    SESS1,
    SESS2,
    SESS3,
    _driver,
    _generation,
    _make_async_api,
    _prepare_request,
    _write_stop_aware_child,
)

from smartsite_ai.ingestion.configuration_process_lease import ConfigurationProcessLease
from smartsite_ai.source_activation import (
    SourceActivationError,
    SourceActivator,
    SourceRegistry,
)
from smartsite_ai.source_control_models import SourcePolicy
from smartsite_ai.source_process_driver import SourceProcessDriver
from smartsite_ai.source_resume_models import (
    ResumeBinding,
    ResumeConfiguration,
    ResumeManifest,
)

CMD_RECONCILED_APPLY = "78787878-7878-4787-8787-787878787878"
CMD_RECONCILED_RESUME = "89898989-8989-4898-8989-898989898989"


def _write_immediate_exit_child(script: Path, code: int = 1) -> None:
    script.write_text(f"raise SystemExit({code})\n", encoding="utf-8")


def _write_never_ready_running_child(script: Path, stop_file: Path) -> None:
    script.write_text(
        "import pathlib, time\n"
        f"stop_file = pathlib.Path({str(stop_file)!r})\n"
        "while not stop_file.exists():\n"
        "    time.sleep(0.02)\n",
        encoding="utf-8",
    )


def _seed_stuck_starting_resume(
    registry: SourceRegistry,
    generation_file: Path,
    *,
    source: str = "rtsp://192.168.1.43:554/stream1",
    source_revision: int = 1,
    prior_generation_id: str = GEN1,
    prior_session_id: str = SESS1,
    failed_generation_id: str = GEN2,
    failed_session_id: str = SESS2,
    command_id: str = CMD_NEW,
    include_gen_file: bool = True,
    gen_file_value: str | None = None,
) -> None:
    prior_req = _prepare_request(
        command_id=command_id,
        worker_generation_id=prior_generation_id,
        stream_session_id=prior_session_id,
        expected_revision=source_revision,
    )
    failed_gen = _generation(failed_generation_id, failed_session_id)
    manifest = ResumeManifest(
        generationBinding=ResumeBinding(
            cameraId=CAMERA_ID,
            workerGenerationId=failed_generation_id,
            streamSessionId=failed_session_id,
        ),
        configuration=CONFIG,
    )
    registry.write(
        SCOPE,
        {
            "state": "STARTING",
            "operation": "RESUME",
            "commandId": command_id,
            "requestHash": "e" * 64,
            "sourceRevision": source_revision,
            "sourceKind": "LIVE",
            "source": source,
            "currentGenerationId": prior_generation_id,
            "generation": failed_gen,
            "resumeRequest": prior_req.model_dump(),
            "resumeHistory": {command_id: prior_req.model_dump()},
            "resumeManifest": manifest.model_dump(),
        },
    )
    if include_gen_file:
        generation_file.write_text(
            json.dumps({"workerGenerationId": gen_file_value or failed_generation_id}),
            encoding="utf-8",
        )


def _seed_stuck_starting_apply(
    registry: SourceRegistry,
    generation_file: Path,
    *,
    source: str = "rtsp://192.168.1.43:554/stream1",
    source_revision: int = 1,
    prior_generation_id: str = GEN1,
    failed_generation_id: str = GEN2,
    failed_session_id: str = SESS2,
    command_id: str = CMD_NEW,
) -> None:
    registry.write(
        SCOPE,
        {
            "state": "STARTING",
            "commandId": command_id,
            "requestHash": "d" * 64,
            "sourceRevision": source_revision,
            "sourceKind": "LIVE",
            "source": source,
            "currentGenerationId": prior_generation_id,
            "generation": _generation(failed_generation_id, failed_session_id),
            "resumeHistory": {},
        },
    )
    generation_file.write_text(
        json.dumps({"workerGenerationId": failed_generation_id}),
        encoding="utf-8",
    )


@pytest.mark.anyio
async def test_failed_resume_start_in_process_reconciles_to_stopped_and_allows_retry(
    tmp_path: Path,
) -> None:
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()
    capture_child = tmp_path / "capture_child.py"
    failing_resume_child = tmp_path / "failing_resume.py"
    working_resume_child = tmp_path / "working_resume.py"
    marker = tmp_path / "marker.json"
    gen_file = tmp_path / "generation.json"
    stop_file = tmp_path / "STOP"
    _write_stop_aware_child(capture_child, marker, stop_file)
    _write_immediate_exit_child(failing_resume_child, code=42)
    _write_stop_aware_child(working_resume_child, marker, stop_file)

    async def ready(generation_id: str) -> bool:
        if not marker.exists():
            return False
        payload = json.loads(marker.read_text(encoding="utf-8"))
        return payload["generation"]["workerGenerationId"] == generation_id

    async def load(
        _manifest: ResumeManifest, _generation: Mapping[str, str]
    ) -> ResumeConfiguration:
        return CONFIG

    driver = SourceProcessDriver(
        scope=SCOPE,
        command=(str(Path(sys.executable)), "-I", str(capture_child)),
        resume_command=(str(Path(sys.executable)), "-I", str(failing_resume_child)),
        stop_file=stop_file,
        generation_file=gen_file,
        environment={},
        ready=ready,
        allow_unowned_start=True,
        resume_camera_id=CAMERA_ID,
        resume_manifest_supported=True,
        resume_configuration_loader=load,
        capture_lease_directory=lock_dir,
        capture_lease_resource_id=RESOURCE_ID,
    )
    registry = SourceRegistry(tmp_path / "registry.enc", SecretStr(Fernet.generate_key().decode()))
    activator = SourceActivator(registry, driver)

    try:
        receipt = str(uuid4())
        activator.remember(SCOPE, receipt, "rtsp://192.168.1.43:554/stream1", "LIVE")
        await activator.prepare(SCOPE, CMD_OLD, receipt, 0)
        running = await activator.commit(SCOPE, CMD_OLD, _generation(GEN1, SESS1))
        assert running["state"] == "RUNNING" and running["sourceRevision"] == 1

        req1 = _prepare_request(
            command_id=CMD_NEW,
            worker_generation_id=GEN1,
            stream_session_id=SESS1,
            expected_revision=1,
        )
        await activator.prepare_resume(SCOPE, req1)
        with pytest.raises(SourceActivationError, match="SOURCE_NOT_RUNNING"):
            await activator.commit_resume(SCOPE, CMD_NEW, _generation(GEN2, SESS2))

        # Truthful failed-start state: never fabricated RUNNING, process already exited.
        saved = registry.read(SCOPE)
        assert saved is not None and saved["state"] == "STARTING"
        status = await activator.resume_status(SCOPE, CMD_NEW)
        assert status["state"] == "STARTING" and "newGenerationBinding" not in status
        assert driver.process is not None and driver.process.returncode == 42

        # Direct /prepare-resume before explicit reconciliation still fails closed.
        req_unreconciled = _prepare_request(
            command_id=CMD_3,
            worker_generation_id=GEN2,
            stream_session_id=SESS2,
            expected_revision=1,
        )
        with pytest.raises(SourceActivationError, match="SOURCE_RECONCILIATION_REQUIRED"):
            await activator.prepare_resume(SCOPE, req_unreconciled)

        # Explicit trusted reconciliation proves exit + OS lease released + exact generation.
        client, headers, base = _make_async_api(activator)
        async with client:
            res = await client.post(
                f"{base}/reconcile-failed-start",
                headers=headers,
                json={"failedGenerationId": GEN2, "expectedRevision": 1},
            )
            assert res.status_code == 200
            body = res.json()
            assert body["state"] == "STOPPED"
            assert body["sourceRevision"] == 1
            assert body["currentGenerationId"] == GEN2
            assert driver.process is None

            # Resume status after reconciliation fails closed 409 (Backend schema only allows
            # PREPARED/RUNNING/STOPPING/STARTING, never STOPPED, and never fabricates RUNNING).
            status_after = await client.post(
                f"{base}/resume-status",
                headers=headers,
                json={"commandId": CMD_NEW},
            )
            assert status_after.status_code == 409
            assert status_after.json()["code"] == "SOURCE_RECONCILIATION_REQUIRED"

            # Swap in working resume child and retry monitoring cleanly on GEN2 -> GEN3.
            driver.resume_command = (str(Path(sys.executable)), "-I", str(working_resume_child))
            prep = await client.post(
                f"{base}/prepare-resume",
                headers=headers,
                json=req_unreconciled.model_dump(),
            )
            assert prep.status_code == 200
            assert prep.json()["state"] == "PREPARED"
            assert prep.json()["currentGenerationId"] == GEN2

            committed = await client.post(
                f"{base}/commit-resume",
                headers=headers,
                json={"commandId": CMD_3, "generation": _generation(GEN3, SESS3)},
            )
            assert committed.status_code == 200
            assert committed.json()["state"] == "RUNNING"
            assert committed.json()["currentGenerationId"] == GEN3
            assert committed.json()["sourceRevision"] == 1
    finally:
        await driver.stop(SCOPE)


@pytest.mark.anyio
async def test_post_restart_stuck_starting_resume_allows_direct_source_replacement_apply(
    tmp_path: Path,
) -> None:
    """Mirrors live Tapo: persisted STARTING/RESUME after operator restart + stream2 apply."""
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()
    child = tmp_path / "child.py"
    marker = tmp_path / "marker.json"
    gen_file = tmp_path / "generation.json"
    stop_file = tmp_path / "STOP"
    _write_stop_aware_child(child, marker, stop_file)

    registry = SourceRegistry(tmp_path / "registry.enc", SecretStr(Fernet.generate_key().decode()))
    _seed_stuck_starting_resume(registry, gen_file)

    driver = _driver(
        child_script=child,
        marker=marker,
        lock_dir=lock_dir,
        generation_file=gen_file,
        stop_file=stop_file,
    )
    activator = SourceActivator(registry, driver)
    try:
        receipt = str(uuid4())
        activator.remember(SCOPE, receipt, "rtsp://192.168.1.43:554/stream2", "LIVE")
        prepared = await activator.prepare(SCOPE, CMD_RECONCILED_APPLY, receipt, 1)
        assert prepared["state"] == "PREPARED"
        assert prepared["sourceRevision"] == 1
        # Must hand Backend the exact PG-current generation (GEN2), never superseded GEN1.
        assert prepared["currentGenerationId"] == GEN2

        running = await activator.commit(SCOPE, CMD_RECONCILED_APPLY, _generation(GEN3, SESS3))
        assert running["state"] == "RUNNING"
        assert running["sourceRevision"] == 2
        assert running["currentGenerationId"] == GEN3
    finally:
        await driver.stop(SCOPE)


@pytest.mark.anyio
async def test_failed_apply_start_reconciles_to_stopped_with_incremented_revision(
    tmp_path: Path,
) -> None:
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()
    child = tmp_path / "child.py"
    marker = tmp_path / "marker.json"
    gen_file = tmp_path / "generation.json"
    stop_file = tmp_path / "STOP"
    _write_stop_aware_child(child, marker, stop_file)

    registry = SourceRegistry(tmp_path / "registry.enc", SecretStr(Fernet.generate_key().decode()))
    _seed_stuck_starting_apply(registry, gen_file, source_revision=1)
    driver = _driver(
        child_script=child,
        marker=marker,
        lock_dir=lock_dir,
        generation_file=gen_file,
        stop_file=stop_file,
    )
    activator = SourceActivator(registry, driver)

    client, headers, base = _make_async_api(activator)
    async with client:
        # Direct prepare() on failed APPLY must fail closed so caller explicitly reconciles
        # and refreshes capabilities to the PG-committed physical_source_revision (2).
        direct_receipt = str(uuid4())
        activator.remember(SCOPE, direct_receipt, "rtsp://192.168.1.43:554/stream2", "LIVE")
        before_bytes = registry.path.read_bytes()
        with pytest.raises(SourceActivationError, match="SOURCE_RECONCILIATION_REQUIRED"):
            await activator.prepare(SCOPE, CMD_RECONCILED_APPLY, direct_receipt, 1)
        assert registry.path.read_bytes() == before_bytes

        res = await client.post(
            f"{base}/reconcile-failed-start",
            headers=headers,
            json={"failedGenerationId": GEN2, "expectedRevision": 1},
        )
        assert res.status_code == 200
        body = res.json()
        # Backend (1795824000002-PhysicalSourceAssignment) committed physical_source_revision=2.
        assert body["state"] == "STOPPED"
        assert body["sourceRevision"] == 2
        assert body["currentGenerationId"] == GEN2

        caps = await client.get(f"{base}/capabilities", headers=headers)
        assert caps.status_code == 200
        assert caps.json()["sourceRevision"] == 2

        # Replaying the reconciled APPLY commandId on prepare() fails closed (never returns
        # STOPPED to Backend sourceActivationStateSchema).
        row = registry.read(SCOPE)
        assert row is not None
        row["requestHash"] = hashlib.sha256(json.dumps([direct_receipt, 2]).encode()).hexdigest()
        registry.write(SCOPE, row)
        with pytest.raises(SourceActivationError, match="SOURCE_RECONCILIATION_REQUIRED"):
            await activator.prepare(SCOPE, CMD_NEW, direct_receipt, 2)

        # Fresh commandId with refreshed expectedRevision=2 proceeds cleanly to PREPARED.
        prepared = await activator.prepare(SCOPE, CMD_RECONCILED_APPLY, direct_receipt, 2)
        assert prepared["state"] == "PREPARED"
        assert prepared["sourceRevision"] == 2
        assert prepared["currentGenerationId"] == GEN2


@pytest.mark.anyio
async def test_reconciliation_fails_closed_when_child_still_running(tmp_path: Path) -> None:
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()
    running_child = tmp_path / "running_child.py"
    stop_file = tmp_path / "STOP"
    gen_file = tmp_path / "generation.json"
    _write_never_ready_running_child(running_child, stop_file)

    async def never_ready(_gid: str) -> bool:
        return False

    async def load(
        _manifest: ResumeManifest, _generation: Mapping[str, str]
    ) -> ResumeConfiguration:
        return CONFIG

    driver = SourceProcessDriver(
        scope=SCOPE,
        command=(str(Path(sys.executable)), "-I", str(running_child)),
        resume_command=(str(Path(sys.executable)), "-I", str(running_child)),
        stop_file=stop_file,
        generation_file=gen_file,
        environment={},
        ready=never_ready,
        allow_unowned_start=True,
        resume_camera_id=CAMERA_ID,
        resume_manifest_supported=True,
        resume_configuration_loader=load,
        capture_lease_directory=lock_dir,
        capture_lease_resource_id=RESOURCE_ID,
    )
    registry = SourceRegistry(tmp_path / "registry.enc", SecretStr(Fernet.generate_key().decode()))
    _seed_stuck_starting_resume(registry, gen_file)
    try:
        # Spawn a live process that has NOT exited yet.
        await driver._start(
            SCOPE,
            "rtsp://192.168.1.43:554/stream1",
            _generation(GEN2, SESS2),
        )
        assert driver.process is not None and driver.process.returncode is None
        before_bytes = registry.path.read_bytes()

        activator = SourceActivator(registry, driver)
        with pytest.raises(SourceActivationError, match="SOURCE_RECONCILIATION_REQUIRED"):
            await activator.reconcile_failed_start(
                SCOPE, failed_generation_id=GEN2, expected_revision=1
            )
        assert registry.path.read_bytes() == before_bytes
        assert driver.process is not None and driver.process.returncode is None

        receipt = str(uuid4())
        activator.remember(SCOPE, receipt, "rtsp://192.168.1.43:554/stream2", "LIVE")
        with pytest.raises(SourceActivationError, match="SOURCE_RECONCILIATION_REQUIRED"):
            await activator.prepare(SCOPE, CMD_RECONCILED_APPLY, receipt, 1)
        assert registry.path.read_bytes() == before_bytes
    finally:
        await driver.stop(SCOPE)


@pytest.mark.parametrize(
    "case",
    [
        "held_os_lease",
        "reconciliation_latched",
        "missing_gen_file",
        "corrupt_gen_file",
        "symlink_gen_file",
        "mismatched_gen_file",
        "wrong_failed_generation_arg",
        "wrong_expected_revision",
        "not_starting_state",
        "replay_source_kind",
    ],
)
@pytest.mark.anyio
async def test_reconciliation_negative_proofs_fail_closed_without_mutating_registry(
    tmp_path: Path, case: str
) -> None:
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()
    child = tmp_path / "child.py"
    marker = tmp_path / "marker.json"
    gen_file = tmp_path / "generation.json"
    stop_file = tmp_path / "STOP"
    _write_stop_aware_child(child, marker, stop_file)

    registry = SourceRegistry(tmp_path / "registry.enc", SecretStr(Fernet.generate_key().decode()))
    _seed_stuck_starting_resume(
        registry,
        gen_file,
        include_gen_file=(case != "missing_gen_file"),
        gen_file_value=(GEN1 if case == "mismatched_gen_file" else GEN2),
    )

    if case == "not_starting_state":
        row = registry.read(SCOPE)
        assert row is not None
        row["state"] = "STOPPING"
        registry.write(SCOPE, row)
    elif case == "replay_source_kind":
        row = registry.read(SCOPE)
        assert row is not None
        row["sourceKind"] = "REPLAY"
        registry.write(SCOPE, row)
    elif case == "corrupt_gen_file":
        gen_file.write_bytes(b"{corrupt")
    elif case == "symlink_gen_file":
        gen_file.unlink()
        target = tmp_path / "target.json"
        target.write_text(json.dumps({"workerGenerationId": GEN2}), encoding="utf-8")
        try:
            gen_file.symlink_to(target)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"Symlink creation unavailable: {exc}")

    driver = _driver(
        child_script=child,
        marker=marker,
        lock_dir=lock_dir,
        generation_file=gen_file,
        stop_file=stop_file,
    )
    if case == "reconciliation_latched":
        driver._reconciliation_required = True

    held_lease = ConfigurationProcessLease(lock_dir, RESOURCE_ID)
    if case == "held_os_lease":
        held_lease.acquire()
    try:
        before_bytes = registry.path.read_bytes()
        activator = SourceActivator(registry, driver)
        client, headers, base = _make_async_api(activator)
        async with client:
            res = await client.post(
                f"{base}/reconcile-failed-start",
                headers=headers,
                json={
                    "failedGenerationId": GEN1 if case == "wrong_failed_generation_arg" else GEN2,
                    "expectedRevision": 2 if case == "wrong_expected_revision" else 1,
                },
            )
        assert res.status_code == 409
        assert res.json()["code"] == "SOURCE_RECONCILIATION_REQUIRED"
        assert registry.path.read_bytes() == before_bytes

        # Direct prepare() must also fail closed on held lease / bad generation / latch.
        if case in {
            "held_os_lease",
            "reconciliation_latched",
            "missing_gen_file",
            "corrupt_gen_file",
            "symlink_gen_file",
            "mismatched_gen_file",
            "not_starting_state",
            "replay_source_kind",
        }:
            receipt = str(uuid4())
            activator.remember(SCOPE, receipt, "rtsp://192.168.1.43:554/stream2", "LIVE")
            with pytest.raises(SourceActivationError, match="SOURCE_RECONCILIATION_REQUIRED"):
                await activator.prepare(SCOPE, CMD_RECONCILED_APPLY, receipt, 1)
            assert registry.path.read_bytes() == before_bytes
    finally:
        held_lease.release()


@pytest.mark.anyio
async def test_legacy_driver_without_capture_lease_cannot_reconcile_failed_start(
    tmp_path: Path,
) -> None:
    registry = SourceRegistry(tmp_path / "registry.enc", SecretStr(Fernet.generate_key().decode()))
    gen_file = tmp_path / "generation.json"
    _seed_stuck_starting_resume(registry, gen_file)
    before_bytes = registry.path.read_bytes()

    legacy = LegacyResumeDriver()
    activator = SourceActivator(registry, legacy)
    with pytest.raises(SourceActivationError, match="SOURCE_RECONCILIATION_REQUIRED"):
        await activator.reconcile_failed_start(
            SCOPE, failed_generation_id=GEN2, expected_revision=1
        )
    assert registry.path.read_bytes() == before_bytes


@pytest.mark.anyio
async def test_reconcile_endpoint_requires_auth_and_rejects_malformed_body(tmp_path: Path) -> None:
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()
    child = tmp_path / "child.py"
    marker = tmp_path / "marker.json"
    gen_file = tmp_path / "generation.json"
    stop_file = tmp_path / "STOP"
    _write_stop_aware_child(child, marker, stop_file)

    registry = SourceRegistry(tmp_path / "registry.enc", SecretStr(Fernet.generate_key().decode()))
    _seed_stuck_starting_resume(registry, gen_file)
    driver = _driver(
        child_script=child,
        marker=marker,
        lock_dir=lock_dir,
        generation_file=gen_file,
        stop_file=stop_file,
    )
    activator = SourceActivator(registry, driver)
    client, headers, base = _make_async_api(activator)
    async with client:
        unauth = await client.post(
            f"{base}/reconcile-failed-start",
            json={"failedGenerationId": GEN2, "expectedRevision": 1},
        )
        assert unauth.status_code == 401

        bad_extra = await client.post(
            f"{base}/reconcile-failed-start",
            headers=headers,
            json={"failedGenerationId": GEN2, "expectedRevision": 1, "extra": True},
        )
        assert bad_extra.status_code == 400

        bad_uuid = await client.post(
            f"{base}/reconcile-failed-start",
            headers=headers,
            json={"failedGenerationId": "not-a-uuid", "expectedRevision": 1},
        )
        assert bad_uuid.status_code == 400

        noncanonical_uuid = await client.post(
            f"{base}/reconcile-failed-start",
            headers=headers,
            json={"failedGenerationId": CAMERA_ID.upper(), "expectedRevision": 1},
        )
        assert noncanonical_uuid.status_code == 400

        dup_key = await client.post(
            f"{base}/reconcile-failed-start",
            headers={**headers, "Content-Type": "application/json"},
            content=(
                f'{{"failedGenerationId":"{GEN1}","failedGenerationId":"{GEN2}",'
                '"expectedRevision":1}'
            ),
        )
        assert dup_key.status_code == 400


@pytest.mark.anyio
async def test_second_reconcile_fails_closed_without_double_incrementing_apply_revision(
    tmp_path: Path,
) -> None:
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()
    child = tmp_path / "child.py"
    marker = tmp_path / "marker.json"
    gen_file = tmp_path / "generation.json"
    stop_file = tmp_path / "STOP"
    _write_stop_aware_child(child, marker, stop_file)

    registry = SourceRegistry(tmp_path / "registry.enc", SecretStr(Fernet.generate_key().decode()))
    _seed_stuck_starting_apply(registry, gen_file, source_revision=1)
    driver = _driver(
        child_script=child,
        marker=marker,
        lock_dir=lock_dir,
        generation_file=gen_file,
        stop_file=stop_file,
    )
    activator = SourceActivator(registry, driver)
    first = await activator.reconcile_failed_start(
        SCOPE, failed_generation_id=GEN2, expected_revision=1
    )
    assert first["state"] == "STOPPED" and first["sourceRevision"] == 2
    after_first = registry.path.read_bytes()

    with pytest.raises(SourceActivationError, match="SOURCE_RECONCILIATION_REQUIRED"):
        await activator.reconcile_failed_start(
            SCOPE, failed_generation_id=GEN2, expected_revision=2
        )
    assert registry.path.read_bytes() == after_first
    saved = registry.read(SCOPE)
    assert saved is not None and saved["sourceRevision"] == 2


def test_site_source_operator_accepts_and_validates_reconcile_failed_start_command() -> None:
    from smartsite_ai.tools.site_source_operator import _POST, _command

    assert "reconcile-failed-start" in _POST
    policy = SourcePolicy({}, {}, ())
    _command(
        "reconcile-failed-start",
        json.dumps({"failedGenerationId": GEN2, "expectedRevision": 1}).encode("utf-8"),
        policy,
    )
    for bad in (
        {"failedGenerationId": GEN2},
        {"failedGenerationId": GEN2, "expectedRevision": True},
        {"failedGenerationId": GEN2, "expectedRevision": -1},
        {"failedGenerationId": "bad", "expectedRevision": 1},
        {"failedGenerationId": CAMERA_ID.upper(), "expectedRevision": 1},
        {"failedGenerationId": GEN2, "expectedRevision": 1, "extra": 1},
    ):
        with pytest.raises(ValueError):
            _command("reconcile-failed-start", json.dumps(bad).encode("utf-8"), policy)


@pytest.mark.anyio
async def test_browser_worker_conflict_blocks_reconcile_failed_start_on_single_and_site_operators(
    tmp_path: Path,
) -> None:
    import httpx
    from test_source_operator import CONTROL_TOKEN, _operator_bundle

    from smartsite_ai import browser_worker_control as bw_mod
    from smartsite_ai.tools import site_source_operator as site_op
    from smartsite_ai.tools import source_operator as single_op

    # 1. Single-camera operator middleware blocks /reconcile-failed-start with 409.
    single_dir = tmp_path / "single"
    single_dir.mkdir()
    profile_path, doc, env = _operator_bundle(single_dir)
    single_host_path = Path(str(doc["hostManifest"]))
    single_host_doc = json.loads(single_host_path.read_text(encoding="utf-8"))
    single_host_doc["scopes"] = [[doc["siteId"], "*"]]
    single_host_path.write_text(json.dumps(single_host_doc), encoding="utf-8")
    doc["browserWorkerPreviewPorts"] = [62191]
    profile_path.write_text(json.dumps(doc), encoding="utf-8")
    app, _driver_obj = single_op.build_operator_app(profile_path, env)
    site_id = str(doc["siteId"])
    camera_id = str(doc["cameraId"])
    camera_ext = str(doc["cameraExternalId"])
    reg_path = Path(str(doc["stateDirectory"])) / "source-registry.enc"
    reg = SourceRegistry(reg_path, SecretStr(env["SMARTSITE_AI_SOURCE_REGISTRY_KEY"]))
    gen_path = Path(str(doc["stateDirectory"])) / "worker-generation.json"
    _seed_stuck_starting_resume(reg, gen_path)
    before_single = reg_path.read_bytes()
    marker = bw_mod._UnresolvedOwnerMarker(
        siteId=site_id,
        cameraId=camera_id,
        generationId=str(uuid4()),
        previewPort=62191,
    )
    app.state.browser_workers._unresolved_by_gen[marker.generation_id] = marker
    app.state.browser_workers._unresolved_by_camera.setdefault(camera_id, []).append(marker)
    app.state.browser_workers._unresolved_ports.add(62191)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://host"
        ) as client:
            res = await client.post(
                f"/v1/source-control/{site_id}/{camera_ext}/reconcile-failed-start",
                headers={"Authorization": f"Bearer {CONTROL_TOKEN}"},
                json={"failedGenerationId": GEN2, "expectedRevision": 1},
            )
            assert res.status_code == 409
            assert res.json() == {"code": "CAMERA_BINDING_CONFLICT"}
            assert reg_path.read_bytes() == before_single
    finally:
        await app.state.browser_workers.close()

    # 2. Multi-camera site operator blocks /reconcile-failed-start with 409 on conflict.
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    s_profile, s_doc, s_env = _operator_bundle(site_dir)
    host_path = Path(str(s_doc["hostManifest"]))
    host_doc = json.loads(host_path.read_text(encoding="utf-8"))
    host_doc["scopes"] = [[s_doc["siteId"], "*"]]
    host_path.write_text(json.dumps(host_doc), encoding="utf-8")
    s_doc["enrollmentPreviewPorts"] = [62192, 62193]
    s_doc["browserWorkerPreviewPorts"] = [62194]
    s_profile.write_text(json.dumps(s_doc), encoding="utf-8")
    s_app, owners = site_op.build_site_operator_app(s_profile, s_env)
    s_site = str(s_doc["siteId"])
    s_cam = str(uuid4())
    s_marker = bw_mod._UnresolvedOwnerMarker(
        siteId=s_site,
        cameraId=s_cam,
        generationId=str(uuid4()),
        previewPort=62194,
    )
    assert owners.browser_workers is not None
    owners.browser_workers._unresolved_by_gen[s_marker.generation_id] = s_marker
    owners.browser_workers._unresolved_by_camera.setdefault(s_cam, []).append(s_marker)
    owners.browser_workers._unresolved_ports.add(62194)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=s_app), base_url="http://host"
        ) as client:
            res = await client.post(
                f"/v1/source-control/{s_site}/enrolled-cam/reconcile-failed-start",
                headers={
                    "Authorization": f"Bearer {CONTROL_TOKEN}",
                    "X-SmartSite-Camera-Id": s_cam,
                },
                json={"failedGenerationId": GEN2, "expectedRevision": 1},
            )
            assert res.status_code == 409
            assert res.json() == {"code": "CAMERA_BINDING_CONFLICT"}
    finally:
        await owners.close()
