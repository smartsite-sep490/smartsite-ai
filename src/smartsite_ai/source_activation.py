"""Explicit generation-bound source changes; no process or storage IO on import."""

import asyncio
import hashlib
import json
import os
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Protocol, runtime_checkable
from uuid import UUID, uuid4

from cryptography.fernet import Fernet, InvalidToken
from pydantic import SecretStr

from smartsite_ai.runtime.memory_admission import ResourceAdmission, probe_memory_admission
from smartsite_ai.source_resume_models import (
    CaptureOnly,
    CaptureReceipt,
    ResumeBinding,
    ResumeManifest,
    ResumePrepare,
    saved_resume,
)
from smartsite_ai.source_runtime_models import RuntimeState, RuntimeStatusRequest

Scope = tuple[str, str]


class SourceActivationError(ValueError):
    def __init__(self, reason: str = "SOURCE_ACTIVATION_CONFLICT") -> None:
        super().__init__(reason)


class SourceDriver(Protocol):
    def supports(self, scope: Scope) -> bool: ...
    async def generation_id(self, scope: Scope) -> str | None: ...
    async def stop(self, scope: Scope) -> None: ...
    async def start(self, scope: Scope, source: str, generation: Mapping[str, str]) -> None: ...
    async def is_running(self, scope: Scope, generation_id: str) -> bool: ...


@runtime_checkable
class RenewalDriver(Protocol):
    def owns_prepared_renewal(self, scope: Scope, source: str, request: ResumePrepare) -> bool: ...

    async def prepare_renewal(self, scope: Scope, request: ResumePrepare) -> None: ...


@runtime_checkable
class ResumeDriver(Protocol):
    def supports_resume(self, scope: Scope) -> bool: ...
    def owns_resume(self, scope: Scope, source: str, binding: ResumeBinding) -> bool: ...
    async def start_resume(
        self, scope: Scope, source: str, generation: Mapping[str, str], manifest: ResumeManifest
    ) -> None: ...


@runtime_checkable
class RuntimeStatusDriver(Protocol):
    """Opt-in, nonblocking liveness for an exactly attributed physical child."""

    def runtime_state(self, scope: Scope, source: str, binding: ResumeBinding) -> RuntimeState: ...


@runtime_checkable
class StoppedOwnerResumeDriver(Protocol):
    """Opt-in interface verifying unowned stopped-owner recovery against an OS capture lease."""

    def supports_stopped_owner_resume(self, scope: Scope) -> bool: ...
    def can_resume_stopped_owner(
        self, scope: Scope, source: str, binding: ResumeBinding
    ) -> bool: ...
    async def verify_unowned_capture_released(
        self, scope: Scope, *, source: str | None = None
    ) -> None: ...


@runtime_checkable
class FailedStartReconciliationDriver(Protocol):
    """Opt-in interface proving process exit, OS capture lease release, and exact generation."""

    def supports_failed_start_reconciliation(self, scope: Scope) -> bool: ...
    async def reconcile_failed_start(
        self, scope: Scope, failed_generation_id: str, *, source: str | None = None
    ) -> None: ...


class SourceRegistry:
    """One coordinator owns this encrypted file; no cross-process writer sharing."""

    def __init__(self, path: Path, key: SecretStr) -> None:
        self.path = path
        self.cipher = Fernet(key.get_secret_value().encode("ascii"))

    def _read(self) -> dict[str, dict[str, object]]:
        try:
            if self.path.is_symlink():
                raise SourceActivationError("SOURCE_STORAGE_UNAVAILABLE")
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return {}
        if len(raw) > 1_000_000:
            raise SourceActivationError("SOURCE_STORAGE_UNAVAILABLE")
        try:
            value = json.loads(self.cipher.decrypt(raw))
            if not isinstance(value, dict) or any(not isinstance(v, dict) for v in value.values()):
                raise ValueError()
            return value
        except (InvalidToken, ValueError, TypeError):
            raise SourceActivationError("SOURCE_STORAGE_UNAVAILABLE") from None

    @staticmethod
    def _key(scope: Scope) -> str:
        return json.dumps(scope, separators=(",", ":"))

    def read(self, scope: Scope) -> dict[str, object] | None:
        return self._read().get(self._key(scope))

    def write(self, scope: Scope, value: dict[str, object]) -> None:
        state = self._read()
        state[self._key(scope)] = value
        encrypted = self.cipher.encrypt(json.dumps(state, separators=(",", ":")).encode())
        if len(encrypted) > 1_000_000:
            raise SourceActivationError("SOURCE_STORAGE_UNAVAILABLE")
        temporary = self.path.with_name(self.path.name + "." + str(uuid4()) + ".tmp")
        try:
            with temporary.open("xb") as output:
                output.write(encrypted)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)


class SourceActivator:
    def __init__(
        self,
        registry: SourceRegistry,
        driver: SourceDriver,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        minimum_available_memory_bytes: int | None = None,
        memory_probe: Callable[[int | None], ResourceAdmission] = probe_memory_admission,
        validate_capture: Callable[[str], None] | None = None,
    ) -> None:
        if minimum_available_memory_bytes is not None and (
            type(minimum_available_memory_bytes) is not int
            or not 1 <= minimum_available_memory_bytes < 2**53
        ):
            raise ValueError("Memory admission requires a reviewed positive byte threshold")
        self.minimum_available_memory_bytes = minimum_available_memory_bytes
        self.memory_probe = memory_probe
        self.validate_capture = validate_capture
        self.registry = registry
        self.driver = driver
        self.clock = clock
        self.lock = asyncio.Lock()
        self.receipts: dict[str, tuple[Scope, str, str, datetime]] = {}

    def _read_registry_safely(self, scope: Scope) -> dict[str, object] | None:
        try:
            return self.registry.read(scope)
        except SourceActivationError:
            return None

    def candidate_source(
        self, scope: Scope, operation: str, payload: Mapping[str, object]
    ) -> str | None:
        """Return the target source for a mutating command when state transition is eligible."""
        row = self._read_registry_safely(scope)
        command = payload.get("commandId")
        if not isinstance(command, str):
            return None
        if operation == "prepare":
            receipt = payload.get("receiptId")
            expected_revision = payload.get("expectedRevision")
            if not isinstance(receipt, str) or type(expected_revision) is not int:
                return None
            if row:
                try:
                    history = self._resume_history(row)
                except (SourceActivationError, ValueError, TypeError):
                    return None
                if command in history or row.get("commandId") == command:
                    return None
                state = row.get("state")
                if state == "STARTING" and row.get("operation") == "RESUME":
                    try:
                        _, revision = self._failed_start_details(row)
                    except SourceActivationError:
                        return None
                elif state in {"RUNNING", "STOPPED", "CAPTURE_EXITED"}:
                    revision = row.get("sourceRevision", 0)
                else:
                    return None
            else:
                revision = 0
            if revision != expected_revision:
                return None
            tested = self.receipts.get(receipt)
            if not tested or tested[0] != scope or tested[3] <= self.clock() or tested[2] != "LIVE":
                return None
            return tested[1]
        if not row or not isinstance(row.get("source"), str) or not row["source"]:
            return None
        if operation == "commit":
            if (
                row.get("commandId") != command
                or row.get("operation") == "RESUME"
                or row.get("state") != "PREPARED"
            ):
                return None
            return str(row["source"])
        if operation == "prepare-resume":
            try:
                history = self._resume_history(row)
            except (SourceActivationError, ValueError, TypeError):
                return None
            if command in history or row.get("commandId") == command:
                return None
            binding = payload.get("generationBinding")
            worker_generation_id = (
                binding.get("workerGenerationId") if isinstance(binding, Mapping) else None
            )
            reconciled_resume = (
                row.get("state") == "STOPPED"
                and row.get("operation") == "RESUME"
                and row.get("reconciledFailedGenerationId") == worker_generation_id
            )
            if (
                (row.get("state") not in {"RUNNING", "CAPTURE_EXITED"} and not reconciled_resume)
                or row.get("sourceKind") != "LIVE"
                or type(row.get("sourceRevision")) is not int
                or row.get("sourceRevision") != payload.get("expectedRevision")
            ):
                return None
            return str(row["source"])
        if operation == "commit-resume":
            if (
                row.get("commandId") != command
                or row.get("operation") != "RESUME"
                or row.get("state") != "PREPARED"
            ):
                return None
            return str(row["source"])
        return None

    def remember(self, scope: Scope, receipt: str, source: str, kind: str) -> None:
        now = self.clock()
        self.receipts = {k: v for k, v in self.receipts.items() if v[3] > now}
        if kind not in {"LIVE", "REPLAY"} or len(self.receipts) >= 128:
            raise SourceActivationError()
        UUID(receipt)
        self.receipts[receipt] = (scope, source, kind, now + timedelta(seconds=60))

    @staticmethod
    def _public(row: dict[str, object]) -> dict[str, object]:
        return {
            k: row[k]
            for k in ("state", "commandId", "sourceRevision", "sourceKind", "currentGenerationId")
            if k in row
        }

    @staticmethod
    def _failed_start_details(row: dict[str, object]) -> tuple[str, int]:
        source = row.get("source")
        revision = row.get("sourceRevision")
        generation = row.get("generation")
        if (
            row.get("state") != "STARTING"
            or row.get("sourceKind") != "LIVE"
            or not isinstance(source, str)
            or not source
            or type(revision) is not int
            or revision < 0
            or not isinstance(generation, dict)
        ):
            raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
        raw_generation_id = generation.get("workerGenerationId")
        raw_session_id = generation.get("streamSessionId")
        if not isinstance(raw_generation_id, str) or not isinstance(raw_session_id, str):
            raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
        try:
            failed_generation_id = str(UUID(raw_generation_id))
            failed_session_id = str(UUID(raw_session_id))
        except ValueError:
            raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED") from None
        if failed_generation_id != raw_generation_id or failed_session_id != raw_session_id:
            raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
        if row.get("operation") == "RESUME":
            try:
                manifest = saved_resume.validate_python(row["resumeManifest"])
            except (KeyError, ValueError):
                raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED") from None
            if (
                manifest.generationBinding.workerGenerationId != failed_generation_id
                or manifest.generationBinding.streamSessionId != failed_session_id
            ):
                raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
            return failed_generation_id, revision
        return failed_generation_id, revision + 1

    async def _reconcile_failed_start_locked(
        self,
        scope: Scope,
        row: dict[str, object],
        *,
        expected_generation_id: str | None = None,
        expected_pre_revision: int | None = None,
    ) -> dict[str, object]:
        if not isinstance(
            self.driver, FailedStartReconciliationDriver
        ) or not self.driver.supports_failed_start_reconciliation(scope):
            raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
        failed_generation_id, reconciled_revision = self._failed_start_details(row)
        if expected_generation_id is not None and failed_generation_id != expected_generation_id:
            raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
        if expected_pre_revision is not None and row.get("sourceRevision") != expected_pre_revision:
            raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
        await self.driver.reconcile_failed_start(
            scope, failed_generation_id, source=str(row["source"])
        )
        reconciled = dict(row)
        reconciled.update(
            state="STOPPED",
            sourceRevision=reconciled_revision,
            currentGenerationId=failed_generation_id,
            reconciledFailedGenerationId=failed_generation_id,
        )
        if "restoreRecovery" in reconciled:
            reconciled["failedRestoreRecovery"] = {
                "outcome": "FAILED_START_RECONCILED",
                "failedGenerationId": failed_generation_id,
                "reconciledAt": self.clock().isoformat(),
                "proof": reconciled.pop("restoreRecovery"),
            }
        self.registry.write(scope, reconciled)
        return reconciled

    async def reconcile_failed_start(
        self, scope: Scope, *, failed_generation_id: str, expected_revision: int
    ) -> dict[str, object]:
        if (
            not isinstance(failed_generation_id, str)
            or type(expected_revision) is not int
            or not 0 <= expected_revision < 2**53
        ):
            raise SourceActivationError()
        try:
            normalized_generation_id = str(UUID(failed_generation_id))
        except ValueError:
            raise SourceActivationError() from None
        if normalized_generation_id != failed_generation_id:
            raise SourceActivationError()
        async with self.lock:
            row = self.registry.read(scope)
            if not row:
                raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
            reconciled = await self._reconcile_failed_start_locked(
                scope,
                row,
                expected_generation_id=normalized_generation_id,
                expected_pre_revision=expected_revision,
            )
            return self._public(reconciled)

    async def prepare(
        self, scope: Scope, command: str, receipt: str, expected_revision: int
    ) -> dict[str, object]:
        UUID(command)
        async with self.lock:
            if not self.driver.supports(scope) or type(expected_revision) is not int:
                raise SourceActivationError()
            fingerprint = hashlib.sha256(
                json.dumps([receipt, expected_revision]).encode()
            ).hexdigest()
            old = self.registry.read(scope)
            history = self._resume_history(old) if old else {}
            if command in history:
                raise SourceActivationError("SOURCE_RESUME_SUPERSEDED")
            if old and old.get("commandId") == command:
                if old.get("requestHash") != fingerprint:
                    raise SourceActivationError()
                if old.get("state") not in {"PREPARED", "RUNNING"}:
                    raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
                if old.get("state") == "RUNNING" and not await self.driver.is_running(
                    scope, str(old["currentGenerationId"])
                ):
                    raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
                return self._public(old)
            if old and old.get("state") == "STARTING":
                if (
                    old.get("operation") != "RESUME"
                    or not isinstance(self.driver, FailedStartReconciliationDriver)
                    or not self.driver.supports_failed_start_reconciliation(scope)
                ):
                    raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
                failed_generation_id, reconciled_revision = self._failed_start_details(old)
                tested = self.receipts.get(receipt)
                if (
                    reconciled_revision != expected_revision
                    or not tested
                    or tested[0] != scope
                    or tested[3] <= self.clock()
                ):
                    raise SourceActivationError()
                if tested[2] != "LIVE":
                    # The tracked operational pipeline must not relabel replay as live.
                    raise SourceActivationError("REPLAY_ACTIVATION_UNAVAILABLE")
                old = await self._reconcile_failed_start_locked(
                    scope, old, expected_generation_id=failed_generation_id
                )
            elif old and old.get("state") not in {"RUNNING", "STOPPED", "CAPTURE_EXITED"}:
                raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
            revision = old.get("sourceRevision", 0) if old else 0
            tested = self.receipts.get(receipt)
            if (
                revision != expected_revision
                or not tested
                or tested[0] != scope
                or tested[3] <= self.clock()
            ):
                raise SourceActivationError()
            if tested[2] != "LIVE":
                # The tracked operational pipeline must not relabel replay as live.
                raise SourceActivationError("REPLAY_ACTIVATION_UNAVAILABLE")
            generation = await self.driver.generation_id(scope)
            if generation is None:
                if old is not None or revision != 0:
                    raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
            else:
                UUID(generation)
            row = {
                "state": "STOPPING",
                "commandId": command,
                "requestHash": fingerprint,
                "sourceRevision": revision,
                "sourceKind": tested[2],
                "source": tested[1],
                "currentGenerationId": generation,
                "resumeHistory": history,
            }
            self.registry.write(scope, row)
            # Persist uncertainty before side effects; cancellation requires reconciliation.
            await self.driver.stop(scope)
            row["state"] = "PREPARED"
            self.registry.write(scope, row)
            self.receipts.pop(receipt, None)
            return self._public(row)

    async def commit(
        self, scope: Scope, command: str, generation: Mapping[str, str]
    ) -> dict[str, object]:
        async with self.lock:
            row = self.registry.read(scope)
            if not row or row.get("commandId") != command or row.get("operation") == "RESUME":
                raise SourceActivationError()
            if row["state"] == "RUNNING":
                if row.get("currentGenerationId") != generation.get("workerGenerationId"):
                    raise SourceActivationError()
                if not await self.driver.is_running(scope, generation["workerGenerationId"]):
                    raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
                return self._public(row)
            if row["state"] != "PREPARED" or set(generation) != {
                "workerGenerationId",
                "streamSessionId",
                "secret",
                "expiresAt",
            }:
                raise SourceActivationError()
            UUID(generation["workerGenerationId"])
            UUID(generation["streamSessionId"])
            expiry = datetime.fromisoformat(generation["expiresAt"])
            if (
                expiry.tzinfo is None
                or expiry <= self.clock()
                or generation["workerGenerationId"] == row["currentGenerationId"]
                or not 32 <= len(generation["secret"]) <= 4096
            ):
                raise SourceActivationError()
            row.update(state="STARTING", generation=dict(generation))
            self.registry.write(scope, row)
            await self.driver.start(scope, str(row["source"]), generation)
            if not await self.driver.is_running(scope, generation["workerGenerationId"]):
                raise SourceActivationError("SOURCE_NOT_RUNNING")
            row.update(
                state="RUNNING",
                sourceRevision=int(row["sourceRevision"]) + 1,
                currentGenerationId=generation["workerGenerationId"],
            )
            row.pop("resumeHistory", None)
            self.registry.write(scope, row)
            return self._public(row)

    def supports_resume(self, scope: Scope) -> bool:
        return isinstance(self.driver, ResumeDriver) and self.driver.supports_resume(scope)

    def _resume_driver(self, scope: Scope) -> ResumeDriver:
        if not isinstance(self.driver, ResumeDriver) or not self.driver.supports_resume(scope):
            raise SourceActivationError("CONFIGURATION_RESUME_UNAVAILABLE")
        return self.driver

    def _owns_running_resume(self, scope: Scope, row: dict[str, object]) -> bool:
        manifest = saved_resume.validate_python(row["resumeManifest"])
        return self._resume_driver(scope).owns_resume(
            scope, str(row["source"]), manifest.generationBinding
        )

    @staticmethod
    def _resume_history(row: dict[str, object]) -> dict[str, object]:
        saved = row.get("resumeHistory", {})
        if not isinstance(saved, dict):
            raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
        history = dict(saved)
        # Support the prior single-command encrypted registry without discarding its command.
        if row.get("operation") == "RESUME":
            request = ResumePrepare.model_validate(row["resumeRequest"])
            history.setdefault(request.commandId, request.model_dump())
        return history

    def supports_runtime_status(self, scope: Scope) -> bool:
        return self.supports_resume(scope) and isinstance(self.driver, RuntimeStatusDriver)

    async def runtime_status(
        self, scope: Scope, request: RuntimeStatusRequest
    ) -> dict[str, object]:
        request = RuntimeStatusRequest.model_validate(request.model_dump())
        async with self.lock:
            return self._runtime_status_locked(scope, request)

    def _runtime_status_locked(
        self, scope: Scope, request: RuntimeStatusRequest
    ) -> dict[str, object]:
        if not self.supports_runtime_status(scope):
            raise SourceActivationError("RUNTIME_STATUS_UNAVAILABLE")
        row = self.registry.read(scope)
        binding = request.generationBinding
        generation = row.get("generation") if row else None
        if (
            not row
            or row.get("sourceKind") != "LIVE"
            or type(row.get("sourceRevision")) is not int
            or row["sourceRevision"] != request.expectedRevision
            or row.get("currentGenerationId") != binding.workerGenerationId
            or not isinstance(generation, dict)
            or generation.get("workerGenerationId") != binding.workerGenerationId
            or generation.get("streamSessionId") != binding.streamSessionId
            or not isinstance(row.get("source"), str)
            or not row["source"]
        ):
            raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
        state: RuntimeState = "RECONCILIATION_REQUIRED"
        if row.get("state") in {"RUNNING", "CAPTURE_EXITED"} or (
            row.get("state") == "STOPPED"
            and row.get("operation") == "RESUME"
            and row.get("reconciledFailedGenerationId") == binding.workerGenerationId
            and self._is_capture_receipt(row, binding)
        ):
            assert isinstance(self.driver, RuntimeStatusDriver)
            state = self.driver.runtime_state(scope, row["source"], binding)
            if row.get("state") != "RUNNING" and state != "EXITED":
                state = "RECONCILIATION_REQUIRED"
            if state not in {"RUNNING", "EXITED", "STOPPED", "RECONCILIATION_REQUIRED"}:
                raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
        result: dict[str, object] = {
            "sourceRevision": request.expectedRevision,
            "generationBinding": binding.model_dump(),
            "state": state,
            "resourcesReady": False,
            "resourceReason": "NOT_CHECKED",
            "admissionConfigured": self.minimum_available_memory_bytes is not None,
        }
        if state == "EXITED":
            admission = self.memory_probe(self.minimum_available_memory_bytes)
            result.update(resourcesReady=admission.ready, resourceReason=admission.reason)
        return result

    async def resume_status(self, scope: Scope, command: str) -> dict[str, object]:
        command = str(UUID(command))
        async with self.lock:
            self._resume_driver(scope)
            row = self.registry.read(scope)
            if not row:
                raise SourceActivationError("SOURCE_RESUME_NOT_FOUND")
            if row.get("operation") != "RESUME" and row.get("state") != "RUNNING":
                raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
            history = self._resume_history(row)
            if command not in history:
                raise SourceActivationError("SOURCE_RESUME_NOT_FOUND")
            if row.get("commandId") != command or row.get("operation") != "RESUME":
                raise SourceActivationError("SOURCE_RESUME_SUPERSEDED")
            request = ResumePrepare.model_validate(history[command])
            if request.expectedRevision != row.get("sourceRevision"):
                raise SourceActivationError("SOURCE_RESUME_SUPERSEDED")
            if row["state"] not in {"PREPARED", "RUNNING", "STOPPING", "STARTING"}:
                raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
            result: dict[str, object] = {
                "commandId": command,
                "sourceRevision": request.expectedRevision,
                "sourceKind": "LIVE",
                "state": row["state"],
                "generationBinding": request.generationBinding.model_dump(),
                "configuration": request.configuration.model_dump(),
            }
            if row["state"] == "RUNNING":
                if not self._owns_running_resume(scope, row) or not await self.driver.is_running(
                    scope, str(row["currentGenerationId"])
                ):
                    raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
                result["newGenerationBinding"] = saved_resume.validate_python(
                    row["resumeManifest"]
                ).generationBinding.model_dump()
            return result

    async def _verify_stopped_owner(
        self,
        driver: ResumeDriver,
        scope: Scope,
        source: object,
        binding: ResumeBinding,
    ) -> None:
        if (
            not isinstance(source, str)
            or not source
            or not isinstance(driver, StoppedOwnerResumeDriver)
            or not driver.supports_stopped_owner_resume(scope)
            or not driver.can_resume_stopped_owner(scope, source, binding)
        ):
            raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
        persisted_generation = await self.driver.generation_id(scope)
        if not isinstance(persisted_generation, str) or persisted_generation != (
            binding.workerGenerationId
        ):
            raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
        await driver.verify_unowned_capture_released(scope, source=source)

    async def _verify_restore_recovery(
        self, scope: Scope, row: dict[str, object], request: ResumePrepare
    ) -> ResumeBinding:
        # Only the privileged offline writer can create this encrypted registry attestation.
        try:
            proof = row.get("restoreRecovery")
            keys = {
                "schemaVersion",
                "preparedAt",
                "expiresAt",
                "commandId",
                "requestSha256",
                "siteId",
                "cameraExternalId",
                "sourceSha256",
                "oldGenerationBinding",
                "restoredGenerationBinding",
                "configuration",
                "archiveSha256",
                "archiveManifestPath",
                "databaseProofSha256",
            }
            if not isinstance(proof, dict) or set(proof) != keys:
                raise ValueError()
            source = row.get("source")
            prior = row.get("generation")
            old = ResumeBinding.model_validate(proof["oldGenerationBinding"])
            restored = ResumeBinding.model_validate(proof["restoredGenerationBinding"])
            prepared = datetime.fromisoformat(proof["preparedAt"])
            expires = datetime.fromisoformat(proof["expiresAt"])
            fingerprint = hashlib.sha256(request.model_dump_json().encode()).hexdigest()
            if (
                type(proof["schemaVersion"]) is not int
                or proof["schemaVersion"] != 1
                or row.get("state") != "PREPARED"
                or row.get("operation") != "RESUME"
                or row.get("commandId") != request.commandId
                or proof["commandId"] != request.commandId
                or proof["requestSha256"] != fingerprint
                or row.get("requestHash") != fingerprint
                or proof["siteId"] != scope[0]
                or proof["cameraExternalId"] != scope[1]
                or not isinstance(source, str)
                or not source
                or proof["sourceSha256"] != hashlib.sha256(source.encode()).hexdigest()
                or row.get("sourceKind") != "LIVE"
                or type(row.get("sourceRevision")) is not int
                or row["sourceRevision"] != request.expectedRevision
                or restored != request.generationBinding
                or old.cameraId != restored.cameraId
                or old.workerGenerationId == restored.workerGenerationId
                or old.streamSessionId == restored.streamSessionId
                or row.get("currentGenerationId") != restored.workerGenerationId
                or not isinstance(prior, dict)
                or prior.get("workerGenerationId") != old.workerGenerationId
                or prior.get("streamSessionId") != old.streamSessionId
                or proof["configuration"] != request.configuration.model_dump()
                or prepared.utcoffset() != timedelta(0)
                or expires.utcoffset() != timedelta(0)
                or not prepared <= self.clock() < expires
                or not timedelta(0) < expires - prepared <= timedelta(seconds=120)
            ):
                raise ValueError()
            for name in ("archiveSha256", "databaseProofSha256"):
                digest = proof[name]
                if (
                    not isinstance(digest, str)
                    or len(digest) != 64
                    or any(c not in "0123456789abcdef" for c in digest)
                ):
                    raise ValueError()
            archive = Path(proof["archiveManifestPath"])
            if not archive.is_absolute() or archive.resolve(strict=True) != archive.absolute():
                raise ValueError()
            if any(part.is_symlink() or part.is_junction() for part in (archive, *archive.parents)):
                raise ValueError()
            with archive.open("rb") as saved:
                raw = saved.read(1_000_001)
            if len(raw) > 1_000_000 or hashlib.sha256(raw).hexdigest() != proof["archiveSha256"]:
                raise ValueError()
            driver = self._resume_driver(scope)
            if (
                not isinstance(driver, StoppedOwnerResumeDriver)
                or not driver.supports_stopped_owner_resume(scope)
                or not driver.can_resume_stopped_owner(scope, source, old)
                or await self.driver.generation_id(scope) != old.workerGenerationId
                or await self.driver.is_running(scope, old.workerGenerationId)
            ):
                raise ValueError()
            await driver.verify_unowned_capture_released(scope, source=source)
            return old
        except (ValueError, TypeError, KeyError, OSError):
            raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED") from None

    @staticmethod
    def _is_capture_receipt(row: dict[str, object], binding: ResumeBinding) -> bool:
        try:
            receipt = saved_resume.validate_python(row.get("resumeManifest"))
        except ValueError:
            return False
        return isinstance(receipt, CaptureReceipt) and receipt.generationBinding == binding

    async def prepare_resume(self, scope: Scope, request: ResumePrepare) -> dict[str, object]:
        # Revalidate even callers using model_copy/model_construct; freeze before awaiting.
        request = ResumePrepare.model_validate(request.model_dump())
        fingerprint = hashlib.sha256(request.model_dump_json().encode()).hexdigest()
        async with self.lock:
            driver = self._resume_driver(scope)
            row = self.registry.read(scope)
            history = self._resume_history(row) if row else {}
            if request.commandId in history and row.get("commandId") != request.commandId:
                raise SourceActivationError("SOURCE_RESUME_SUPERSEDED")
            binding = request.generationBinding
            if row and row.get("commandId") == request.commandId:
                if row.get("operation") != "RESUME" or row.get("requestHash") != fingerprint:
                    raise SourceActivationError()
                if row.get("state") not in {"PREPARED", "RUNNING"}:
                    raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
                if row["state"] == "RUNNING":
                    if not self._owns_running_resume(
                        scope, row
                    ) or not await self.driver.is_running(scope, str(row["currentGenerationId"])):
                        raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
                    return self._public(row)
                if "restoreRecovery" in row:
                    await self._verify_restore_recovery(scope, row, request)
                    return self._public(row)
                source = row.get("source")
                if (
                    request.purpose == "LEASE_RENEWAL"
                    and isinstance(source, str)
                    and isinstance(driver, RenewalDriver)
                    and driver.owns_prepared_renewal(scope, source, request)
                ):
                    return self._public(row)
                if (
                    (not isinstance(source, str) or not driver.owns_resume(scope, source, binding))
                    and isinstance(driver, StoppedOwnerResumeDriver)
                    and driver.supports_stopped_owner_resume(scope)
                ):
                    prior = row.get("generation")
                    if (
                        row.get("sourceKind") != "LIVE"
                        or type(row.get("sourceRevision")) is not int
                        or row.get("sourceRevision") != request.expectedRevision
                        or row.get("currentGenerationId") != binding.workerGenerationId
                        or not isinstance(prior, dict)
                        or prior.get("workerGenerationId") != binding.workerGenerationId
                        or prior.get("streamSessionId") != binding.streamSessionId
                    ):
                        raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
                    await self._verify_stopped_owner(driver, scope, source, binding)
                return self._public(row)
            if request.expectedRuntimeState is not None:
                # Never replace an inference owner with capture-only on missing policy data.
                if isinstance(request.configuration, CaptureOnly) and row:
                    if row.get("operation") == "RESUME" and not self._is_capture_receipt(
                        row, binding
                    ):
                        raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
                    if self.validate_capture:
                        try:
                            self.validate_capture(str(row.get("source", "")))
                        except ValueError:
                            raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED") from None
                status = self._runtime_status_locked(
                    scope,
                    RuntimeStatusRequest(
                        expectedRevision=request.expectedRevision,
                        generationBinding=request.generationBinding,
                    ),
                )
                if status["state"] != request.expectedRuntimeState:
                    raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
                if request.expectedRuntimeState == "RUNNING":
                    if (
                        self.minimum_available_memory_bytes is None
                        or not self.memory_probe(self.minimum_available_memory_bytes).ready
                    ):
                        raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
                elif status["resourcesReady"] is not True:
                    raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
            prior = row.get("generation") if row else None
            reconciled_resume = (
                row is not None
                and row.get("state") == "STOPPED"
                and row.get("operation") == "RESUME"
                and row.get("reconciledFailedGenerationId") == binding.workerGenerationId
            )
            if (
                not row
                or (
                    row.get("state") != "RUNNING"
                    and not reconciled_resume
                    and not (
                        row.get("state") == "CAPTURE_EXITED"
                        and request.expectedRuntimeState == "EXITED"
                        and self._is_capture_receipt(row, binding)
                    )
                )
                or row.get("sourceKind") != "LIVE"
                or type(row.get("sourceRevision")) is not int
                or row.get("sourceRevision") != request.expectedRevision
                or row.get("currentGenerationId") != binding.workerGenerationId
                or not isinstance(prior, dict)
                or prior.get("workerGenerationId") != binding.workerGenerationId
                or prior.get("streamSessionId") != binding.streamSessionId
                or not isinstance(row.get("source"), str)
            ):
                raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
            if request.expectedRuntimeState == "RUNNING":
                try:
                    expiry = datetime.fromisoformat(prior["expiresAt"])
                    valid = expiry.tzinfo is not None and expiry > self.clock()
                except (KeyError, TypeError, ValueError):
                    valid = False
                if not valid or not driver.owns_resume(scope, row["source"], binding):
                    raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
            elif not driver.owns_resume(scope, row["source"], binding):
                await self._verify_stopped_owner(driver, scope, row["source"], binding)
            row.pop("reconciledFailedGenerationId", None)
            row.update(
                state="STOPPING",
                operation="RESUME",
                commandId=request.commandId,
                requestHash=fingerprint,
                resumeRequest=request.model_dump(),
                resumeHistory={**history, request.commandId: request.model_dump()},
            )
            self.registry.write(scope, row)
            if request.purpose == "LEASE_RENEWAL" and isinstance(driver, RenewalDriver):
                await driver.prepare_renewal(scope, request)
            else:
                await self.driver.stop(scope)
            row["state"] = "PREPARED"
            self.registry.write(scope, row)
            return self._public(row)

    async def commit_resume(
        self, scope: Scope, command: str, generation: Mapping[str, str]
    ) -> dict[str, object]:
        command = str(UUID(command))
        generation = dict(generation)
        async with self.lock:
            driver = self._resume_driver(scope)
            row = self.registry.read(scope)
            if not row or row.get("commandId") != command or row.get("operation") != "RESUME":
                raise SourceActivationError()
            if row["state"] == "RUNNING":
                if row.get("generation") != generation:
                    raise SourceActivationError()
                if not self._owns_running_resume(scope, row) or not await self.driver.is_running(
                    scope, generation["workerGenerationId"]
                ):
                    raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
                return self._public(row)
            if (
                row["state"] != "PREPARED"
                or set(generation)
                != {"workerGenerationId", "streamSessionId", "secret", "expiresAt"}
                or any(not isinstance(value, str) for value in generation.values())
            ):
                raise SourceActivationError()
            request = ResumePrepare.model_validate(row["resumeRequest"])
            binding = ResumeBinding(
                cameraId=request.generationBinding.cameraId,
                workerGenerationId=generation["workerGenerationId"],
                streamSessionId=generation["streamSessionId"],
            )
            if "restoreRecovery" in row:
                old = await self._verify_restore_recovery(scope, row, request)
                if (
                    binding.workerGenerationId == old.workerGenerationId
                    or binding.streamSessionId == old.streamSessionId
                ):
                    raise SourceActivationError("SOURCE_RECONCILIATION_REQUIRED")
            expiry = datetime.fromisoformat(generation["expiresAt"])
            if (
                expiry.tzinfo is None
                or expiry <= self.clock()
                or binding.workerGenerationId == request.generationBinding.workerGenerationId
                or binding.streamSessionId == request.generationBinding.streamSessionId
                or not 32 <= len(generation["secret"]) <= 4096
            ):
                raise SourceActivationError()
            manifest = (
                CaptureReceipt(generationBinding=binding, configuration=request.configuration)
                if isinstance(request.configuration, CaptureOnly)
                else ResumeManifest(generationBinding=binding, configuration=request.configuration)
            )
            row.update(
                state="STARTING", generation=generation, resumeManifest=manifest.model_dump()
            )
            self.registry.write(scope, row)
            if isinstance(manifest, CaptureReceipt):
                await self.driver.start(scope, str(row["source"]), generation)
                ready = False
                try:
                    ready = await self.driver.is_running(scope, binding.workerGenerationId)
                finally:
                    if not ready and driver.owns_resume(scope, str(row["source"]), binding):
                        assert isinstance(self.driver, RuntimeStatusDriver)
                        state = self.driver.runtime_state(scope, str(row["source"]), binding)
                        if state == "EXITED":
                            # Never report a failed replacement as RUNNING. Keep the
                            # new owner visible to the bounded supervisor for retry.
                            row.update(
                                state="CAPTURE_EXITED",
                                currentGenerationId=binding.workerGenerationId,
                            )
                            self.registry.write(scope, row)
                        elif state == "RUNNING":
                            await self.driver.stop(scope)
            else:
                await driver.start_resume(scope, str(row["source"]), generation, manifest)
                ready = await self.driver.is_running(scope, binding.workerGenerationId)
            if not ready:
                raise SourceActivationError("SOURCE_NOT_RUNNING")
            if "restoreRecovery" in row:
                row["completedRestoreRecovery"] = row.pop("restoreRecovery")
            row.update(state="RUNNING", currentGenerationId=binding.workerGenerationId)
            self.registry.write(scope, row)
            return self._public(row)
