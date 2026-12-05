import asyncio
import hashlib
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr
from test_source_resume import CAMERA, OLD, SCOPE, Driver, request

from smartsite_ai.source_activation import SourceActivationError, SourceActivator, SourceRegistry


class RestoredDriver(Driver):
    def __init__(self):
        super().__init__()
        self.owned = False
        self.released = True
        self.persisted = OLD["workerGenerationId"]
        self.checks = 0

    def supports_stopped_owner_resume(self, scope):
        return scope == SCOPE

    def can_resume_stopped_owner(self, scope, source, binding):
        return not self.owned and source == "0" and binding.cameraId == CAMERA

    async def generation_id(self, scope):
        return self.persisted

    async def verify_unowned_capture_released(self, scope, *, source=None):
        self.checks += 1
        if not self.released:
            raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")


def setup(tmp_path):
    now = datetime.now(UTC)
    req = request().model_copy(
        update={
            "generationBinding": request().generationBinding.model_copy(
                update={"workerGenerationId": str(uuid4()), "streamSessionId": str(uuid4())}
            )
        }
    )
    archive = tmp_path / "archive-manifest.json"
    archive.write_bytes(b'{"synthetic":true}')
    proof = {
        "schemaVersion": 1,
        "preparedAt": now.isoformat(),
        "expiresAt": (now + timedelta(seconds=120)).isoformat(),
        "commandId": req.commandId,
        "requestSha256": hashlib.sha256(req.model_dump_json().encode()).hexdigest(),
        "siteId": SCOPE[0],
        "cameraExternalId": SCOPE[1],
        "sourceSha256": hashlib.sha256(b"0").hexdigest(),
        "oldGenerationBinding": {
            "cameraId": CAMERA,
            "workerGenerationId": OLD["workerGenerationId"],
            "streamSessionId": OLD["streamSessionId"],
        },
        "restoredGenerationBinding": req.generationBinding.model_dump(),
        "configuration": req.configuration.model_dump(),
        "archiveSha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "archiveManifestPath": str(archive),
        "databaseProofSha256": "b" * 64,
    }
    row = {
        "state": "PREPARED",
        "operation": "RESUME",
        "commandId": req.commandId,
        "sourceKind": "LIVE",
        "source": "0",
        "sourceRevision": req.expectedRevision,
        "currentGenerationId": req.generationBinding.workerGenerationId,
        "generation": OLD.copy(),
        "resumeRequest": req.model_dump(),
        "resumeHistory": {req.commandId: req.model_dump()},
        "requestHash": proof["requestSha256"],
        "restoreRecovery": proof,
    }
    registry = SourceRegistry(tmp_path / "state.enc", SecretStr(Fernet.generate_key().decode()))
    registry.write(SCOPE, row)
    driver = RestoredDriver()
    return SourceActivator(registry, driver, clock=lambda: now), driver, req, row


def test_offline_proof_prepares_exact_restored_owner_without_old_database_secret(tmp_path):
    async def run():
        active, driver, req, row = setup(tmp_path)
        result = await active.prepare_resume(SCOPE, req)
        assert result["state"] == "PREPARED"
        assert result["currentGenerationId"] == req.generationBinding.workerGenerationId
        assert driver.checks == 1 and not driver.calls
        assert active.registry.read(SCOPE)["generation"] == OLD
        assert "restoreRecovery" not in result
        assert (await active.resume_status(SCOPE, req.commandId))[
            "generationBinding"
        ] == req.generationBinding.model_dump()

    asyncio.run(run())


@pytest.mark.parametrize(
    "change",
    [
        "expired",
        "future",
        "source",
        "oldSession",
        "persisted",
        "lease",
        "archive",
        "configuration",
        "command",
        "missing",
    ],
)
def test_restore_proof_rejects_stale_or_changed_local_evidence(tmp_path, change):
    async def run():
        active, driver, req, row = setup(tmp_path)
        proof = row["restoreRecovery"]
        if change == "expired":
            proof["expiresAt"] = (active.clock() - timedelta(seconds=1)).isoformat()
        elif change == "future":
            proof["preparedAt"] = (active.clock() + timedelta(seconds=1)).isoformat()
        elif change == "source":
            row["source"] = "1"
        elif change == "oldSession":
            proof["oldGenerationBinding"]["streamSessionId"] = str(uuid4())
        elif change == "persisted":
            driver.persisted = str(uuid4())
        elif change == "lease":
            driver.released = False
        elif change == "archive":
            proof["archiveSha256"] = "c" * 64
        elif change == "configuration":
            proof["configuration"]["viewRevision"] += 1
        elif change == "command":
            proof["commandId"] = str(uuid4())
        elif change == "missing":
            row.pop("restoreRecovery")
        active.registry.write(SCOPE, row)
        with pytest.raises(SourceActivationError):
            await active.prepare_resume(SCOPE, req)
        assert not driver.calls

    asyncio.run(run())


def test_restore_commit_rechecks_capture_release_before_start(tmp_path):
    async def run():
        active, driver, req, _ = setup(tmp_path)
        await active.prepare_resume(SCOPE, req)
        driver.released = False
        new = {**OLD, "workerGenerationId": str(uuid4()), "streamSessionId": str(uuid4())}
        with pytest.raises(SourceActivationError):
            await active.commit_resume(SCOPE, req.commandId, new)
        assert not driver.calls

    asyncio.run(run())


def test_consumed_restore_proof_allows_later_normal_resume(tmp_path):
    async def run():
        active, driver, req, _ = setup(tmp_path)
        new = {**OLD, "workerGenerationId": str(uuid4()), "streamSessionId": str(uuid4())}
        result = await active.commit_resume(SCOPE, req.commandId, new)
        assert result["state"] == "RUNNING"
        assert driver.checks == 1
        row = active.registry.read(SCOPE)
        assert "restoreRecovery" not in row
        assert (
            row["completedRestoreRecovery"]["oldGenerationBinding"]["workerGenerationId"]
            == OLD["workerGenerationId"]
        )
        assert await active.prepare_resume(SCOPE, req) == result
        next_request = req.model_copy(
            update={
                "commandId": str(uuid4()),
                "generationBinding": req.generationBinding.model_copy(
                    update={
                        "workerGenerationId": new["workerGenerationId"],
                        "streamSessionId": new["streamSessionId"],
                    }
                ),
            }
        )
        assert (await active.prepare_resume(SCOPE, next_request))["state"] == "PREPARED"
        next_generation = {
            **new,
            "workerGenerationId": str(uuid4()),
            "streamSessionId": str(uuid4()),
        }
        assert (await active.commit_resume(SCOPE, next_request.commandId, next_generation))[
            "state"
        ] == "RUNNING"

    asyncio.run(run())


@pytest.mark.parametrize("change", ["extra", "scope", "restored", "timestamp", "oldBinding", "ttl"])
def test_restore_marker_strictly_rejects_malformed_or_cross_scope_attestation(tmp_path, change):
    async def run():
        active, driver, req, row = setup(tmp_path)
        proof = row["restoreRecovery"]
        if change == "extra":
            proof["allowRecovery"] = True
        elif change == "scope":
            proof["siteId"] = str(uuid4())
        elif change == "restored":
            proof["restoredGenerationBinding"]["streamSessionId"] = str(uuid4())
        elif change == "timestamp":
            proof["preparedAt"] = "invalid"
        elif change == "oldBinding":
            proof["oldGenerationBinding"] = None
        elif change == "ttl":
            proof["expiresAt"] = (active.clock() + timedelta(seconds=121)).isoformat()
        active.registry.write(SCOPE, row)
        with pytest.raises(SourceActivationError):
            await active.prepare_resume(SCOPE, req)
        assert driver.checks == 0 and not driver.calls

    asyncio.run(run())


def test_http_resume_input_cannot_supply_offline_proof(tmp_path):
    from pydantic import ValidationError

    from smartsite_ai.source_resume_models import ResumePrepare

    _, _, req, row = setup(tmp_path)
    with pytest.raises(ValidationError):
        ResumePrepare.model_validate(
            {**req.model_dump(), "restoreRecovery": row["restoreRecovery"]}
        )


class FailedRestoreDriver(RestoredDriver):
    def __init__(self):
        super().__init__()
        self.fail_start = True
        self.allow_reconcile = True

    async def start_resume(self, scope, source, generation, manifest):
        await super().start_resume(scope, source, generation, manifest)
        self.persisted = generation["workerGenerationId"]
        self.running = not self.fail_start

    def supports_failed_start_reconciliation(self, scope):
        return scope == SCOPE

    async def reconcile_failed_start(self, scope, failed_generation_id, *, source=None):
        if not self.allow_reconcile or failed_generation_id != self.persisted:
            raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
        self.calls.append(("reconcile", failed_generation_id))
        self.owned = False
        self.running = False


def test_failed_restore_start_reconciles_then_allows_fresh_ordinary_resume(tmp_path):
    async def run():
        active, _, req, original = setup(tmp_path)
        driver = FailedRestoreDriver()
        active.driver = driver
        failed = {**OLD, "workerGenerationId": str(uuid4()), "streamSessionId": str(uuid4())}
        with pytest.raises(SourceActivationError, match="SOURCE_NOT_RUNNING"):
            await active.commit_resume(SCOPE, req.commandId, failed)
        assert active.registry.read(SCOPE)["state"] == "STARTING"
        reconciled = await active.reconcile_failed_start(
            SCOPE,
            failed_generation_id=failed["workerGenerationId"],
            expected_revision=req.expectedRevision,
        )
        assert reconciled["state"] == "STOPPED"
        row = active.registry.read(SCOPE)
        assert "restoreRecovery" not in row
        assert "completedRestoreRecovery" not in row
        assert row["failedRestoreRecovery"]["outcome"] == "FAILED_START_RECONCILED"
        assert row["failedRestoreRecovery"]["failedGenerationId"] == failed["workerGenerationId"]
        assert row["failedRestoreRecovery"]["proof"] == original["restoreRecovery"]
        assert row["resumeHistory"][req.commandId] == req.model_dump()
        next_req = req.model_copy(
            update={
                "commandId": str(uuid4()),
                "generationBinding": req.generationBinding.model_copy(
                    update={
                        "workerGenerationId": failed["workerGenerationId"],
                        "streamSessionId": failed["streamSessionId"],
                    }
                ),
            }
        )
        driver.fail_start = False
        await active.prepare_resume(SCOPE, next_req)
        fresh = {**OLD, "workerGenerationId": str(uuid4()), "streamSessionId": str(uuid4())}
        assert (await active.commit_resume(SCOPE, next_req.commandId, fresh))["state"] == "RUNNING"

    asyncio.run(run())


def test_denied_failed_restore_reconciliation_keeps_active_proof(tmp_path):
    async def run():
        active, _, req, original = setup(tmp_path)
        driver = FailedRestoreDriver()
        active.driver = driver
        failed = {**OLD, "workerGenerationId": str(uuid4()), "streamSessionId": str(uuid4())}
        with pytest.raises(SourceActivationError, match="SOURCE_NOT_RUNNING"):
            await active.commit_resume(SCOPE, req.commandId, failed)
        driver.allow_reconcile = False
        with pytest.raises(SourceActivationError):
            await active.reconcile_failed_start(
                SCOPE,
                failed_generation_id=failed["workerGenerationId"],
                expected_revision=req.expectedRevision,
            )
        row = active.registry.read(SCOPE)
        assert row["state"] == "STARTING"
        assert row["restoreRecovery"] == original["restoreRecovery"]
        assert "failedRestoreRecovery" not in row

    asyncio.run(run())


@pytest.mark.parametrize("reused", ["generation", "session"])
@pytest.mark.parametrize("uppercase", [False, True])
def test_restore_commit_rejects_reuse_of_actual_prior_host_identity(tmp_path, reused, uppercase):
    async def run():
        active, driver, req, before = setup(tmp_path)
        new = {**OLD, "workerGenerationId": str(uuid4()), "streamSessionId": str(uuid4())}
        if reused == "generation":
            value = OLD["workerGenerationId"]
            new["workerGenerationId"] = value.upper() if uppercase else value
        else:
            value = OLD["streamSessionId"]
            new["streamSessionId"] = value.upper() if uppercase else value
        with pytest.raises(SourceActivationError):
            await active.commit_resume(SCOPE, req.commandId, new)
        assert active.registry.read(SCOPE) == before
        assert not driver.calls

    asyncio.run(run())
