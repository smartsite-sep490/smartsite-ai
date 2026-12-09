"""Deterministic contract, transport, poller, and lifecycle tests for safety face drain."""

from __future__ import annotations

import asyncio
import gzip
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx
import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from smartsite_ai.browser_worker_control import BrowserWorkerHostManager
from smartsite_ai.config import Settings
from smartsite_ai.core.region_configuration_store import RegionConfigurationStore
from smartsite_ai.domain.event_delivery_context import EventDeliveryContext
from smartsite_ai.domain.safety_face_drain import (
    SAFETY_FACE_DRAIN_ENDPOINT_PATH,
    SafetyFaceDrainRequest,
    SafetyFaceDrainResponse,
)
from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.integrations.backend_client import (
    BackendClient,
    BoundDeliveryCredentialUnavailable,
    SafetyFaceDrainHttpError,
    SafetyFaceDrainTransportError,
)
from smartsite_ai.integrations.backend_configuration_client import (
    ConfigurationBundleResult,
)
from smartsite_ai.integrations.configuration_poller import CameraConfigurationPoller
from smartsite_ai.integrations.outbox import OutboxCounts
from smartsite_ai.integrations.safety_face_job_poller import (
    SafetyFaceDrainClaim,
    SafetyFaceJobPoller,
    build_live_claim_provider,
)
from smartsite_ai.integrations.worker_generation import (
    GenerationBoundSource,
    WorkerGenerationCredential,
)
from smartsite_ai.processing_worker import ProcessingWorkerResult
from smartsite_ai.runtime.supervisor import (
    CameraSession,
    RuntimePlan,
    execute_runtime,
)
from smartsite_ai.tools.run_source_control import HostManifest
from smartsite_ai.tools.source_operator import build_operator_app

SITE_ID = "11111111-1111-4111-8111-111111111111"
CAMERA_ID = "22222222-2222-4222-8222-222222222222"
OTHER_CAMERA_ID = "22222222-2222-4222-8222-222222222229"
GEN_ID = "33333333-3333-4333-8333-333333333333"
SESSION_ID = "44444444-4444-4444-8444-444444444444"
RECEIPT_ID = "55555555-5555-4555-8555-555555555555"
BUNDLE_SHA = "a" * 64
GEN_SECRET = "synthetic_gen_secret_0123456789abcdefghijkl"
SERVICE_TOKEN = "synthetic-backend-service-token-0123456789"

# Canonical draft schemas (matching smartsite contracts/schemas/v1/safety-face-worker-drain.json
# and worker-event-delivery-context.json prior to final post-merge vendoring).
_DELIVERY_CONTEXT_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://smartsite.local/contracts/v1/worker-event-delivery-context.json",
    "title": "WorkerEventDeliveryContext",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "schemaVersion",
        "cameraId",
        "workerGenerationId",
        "streamSessionId",
        "configurationVersion",
        "bundleSha256",
        "viewRevision",
        "receiptCommandId",
        "sourceKind",
    ],
    "properties": {
        "schemaVersion": {"const": "1.0.0"},
        "cameraId": {"$ref": "#/$defs/uuid"},
        "workerGenerationId": {"$ref": "#/$defs/uuid"},
        "streamSessionId": {"$ref": "#/$defs/uuid"},
        "configurationVersion": {"type": "integer", "minimum": 1, "maximum": 9007199254740991},
        "bundleSha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "viewRevision": {"type": "integer", "minimum": 1, "maximum": 9007199254740991},
        "receiptCommandId": {"$ref": "#/$defs/uuid"},
        "sourceKind": {"enum": ["LIVE", "REPLAY"]},
    },
    "$defs": {
        "uuid": {
            "type": "string",
            "pattern": "^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$",
        }
    },
}

_SAFETY_FACE_DRAIN_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://smartsite.local/contracts/v1/safety-face-worker-drain.json",
    "title": "SafetyFaceWorkerDrain",
    "$defs": {
        "request": {
            "type": "object",
            "additionalProperties": False,
            "required": ["schemaVersion", "siteId", "context"],
            "properties": {
                "schemaVersion": {"const": "1.0.0"},
                "siteId": {"type": "string", "format": "uuid"},
                "context": {
                    "allOf": [
                        {"$ref": "worker-event-delivery-context.json"},
                        {"properties": {"sourceKind": {"const": "LIVE"}}},
                    ]
                },
            },
        },
        "response": {
            "type": "object",
            "additionalProperties": False,
            "required": ["schemaVersion", "state", "processed"],
            "properties": {
                "schemaVersion": {"const": "1.0.0"},
                "state": {"enum": ["DISABLED", "IDLE", "BUSY", "PROCESSED"]},
                "processed": {"type": "integer", "minimum": 0, "maximum": 1},
            },
            "allOf": [
                {
                    "if": {"properties": {"state": {"const": "PROCESSED"}}},
                    "then": {"properties": {"processed": {"const": 1}}},
                    "else": {"properties": {"processed": {"const": 0}}},
                }
            ],
        },
    },
    "$ref": "#/$defs/request",
}


def _schema_registry() -> Registry:
    return Registry().with_resources(
        [
            (
                _DELIVERY_CONTEXT_SCHEMA["$id"],
                Resource.from_contents(_DELIVERY_CONTEXT_SCHEMA),
            ),
            (
                _SAFETY_FACE_DRAIN_SCHEMA["$id"],
                Resource.from_contents(_SAFETY_FACE_DRAIN_SCHEMA),
            ),
        ]
    )


def _format_utc_ms(value: datetime) -> str:
    utc = value.astimezone(UTC)
    return utc.strftime("%Y-%m-%dT%H:%M:%S.") + f"{utc.microsecond // 1000:03d}Z"


def _credential(
    *,
    camera_id: str = CAMERA_ID,
    expires_delta: timedelta = timedelta(minutes=5),
) -> WorkerGenerationCredential:
    now = datetime.now(UTC)
    return WorkerGenerationCredential.model_validate(
        {
            "schemaVersion": "1.0.0",
            "cameraId": camera_id,
            "workerGenerationId": GEN_ID,
            "streamSessionId": SESSION_ID,
            "expiresAt": _format_utc_ms(now + expires_delta),
            "secret": GEN_SECRET,
        }
    )


def _context(*, source_kind: str = "LIVE", camera_id: str = CAMERA_ID) -> EventDeliveryContext:
    return EventDeliveryContext.model_validate(
        {
            "schemaVersion": "1.0.0",
            "cameraId": camera_id,
            "workerGenerationId": GEN_ID,
            "streamSessionId": SESSION_ID,
            "configurationVersion": 3,
            "bundleSha256": BUNDLE_SHA,
            "viewRevision": 2,
            "receiptCommandId": RECEIPT_ID,
            "sourceKind": source_kind,
        }
    )


def test_settings_auto_face_job_drain_defaults_false_and_parses_explicit_startup_flag(monkeypatch):
    monkeypatch.delenv("SMARTSITE_AI_AUTO_FACE_JOB_DRAIN", raising=False)
    assert Settings(_env_file=None).auto_face_job_drain is False

    monkeypatch.setenv("SMARTSITE_AI_AUTO_FACE_JOB_DRAIN", "true")
    assert Settings(_env_file=None).auto_face_job_drain is True


def test_drain_request_and_response_conform_to_canonical_draft_schema():
    registry = _schema_registry()
    req_validator = Draft202012Validator(_SAFETY_FACE_DRAIN_SCHEMA, registry=registry)
    resp_validator = Draft202012Validator(
        {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$ref": f"{_SAFETY_FACE_DRAIN_SCHEMA['$id']}#/$defs/response",
        },
        registry=registry,
    )

    request_model = SafetyFaceDrainRequest(
        schemaVersion="1.0.0",
        siteId=SITE_ID,
        context=_context(source_kind="LIVE"),
    )
    wire = request_model.to_wire_dict()
    assert set(wire) == {"schemaVersion", "siteId", "context"}
    assert "limit" not in wire
    req_validator.validate(wire)

    # REPLAY context MUST be rejected by both Pydantic and draft JSON Schema
    with pytest.raises(ValueError, match="LIVE"):
        SafetyFaceDrainRequest(
            schemaVersion="1.0.0",
            siteId=SITE_ID,
            context=_context(source_kind="REPLAY"),
        )
    replay_wire = {**wire, "context": {**wire["context"], "sourceKind": "REPLAY"}}
    assert not req_validator.is_valid(replay_wire)

    # Extra field (like limit) MUST be rejected
    with pytest.raises(ValueError):
        SafetyFaceDrainRequest.model_validate({**wire, "limit": 1})

    # All 4 canonical response states pass both Pydantic and JSON Schema
    for state, processed in (
        ("DISABLED", 0),
        ("IDLE", 0),
        ("BUSY", 0),
        ("PROCESSED", 1),
    ):
        payload = {"schemaVersion": "1.0.0", "state": state, "processed": processed}
        resp_validator.validate(payload)
        parsed = SafetyFaceDrainResponse.model_validate(payload)
        assert parsed.state == state
        assert parsed.processed == processed

    # Mismatched processed/state or leaked worker/biometric fields MUST fail closed
    for bad_payload in (
        {"schemaVersion": "1.0.0", "state": "PROCESSED", "processed": 0},
        {"schemaVersion": "1.0.0", "state": "IDLE", "processed": 1},
        {"schemaVersion": "1.0.0", "state": "BUSY", "processed": 1},
        {"schemaVersion": "1.0.0", "state": "DISABLED", "processed": 1},
        {"schemaVersion": "1.0.0", "state": "PROCESSED", "processed": True},
        {"schemaVersion": "1.0.0", "state": "IDLE", "processed": False},
        {
            "schemaVersion": "1.0.0",
            "state": "PROCESSED",
            "processed": 1,
            "worker": {"id": SITE_ID, "displayName": "Leaked"},
        },
    ):
        with pytest.raises(ValueError):
            SafetyFaceDrainResponse.model_validate(bad_payload)


@pytest.mark.anyio
async def test_backend_client_drain_safety_face_jobs_exact_wire_and_headers():
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={"schemaVersion": "1.0.0", "state": "PROCESSED", "processed": 1},
            headers={"content-type": "application/json"},
        )

    cred = _credential()
    ctx = _context(source_kind="LIVE")
    async with BackendClient(
        "https://api.smartsite.example/api/v1/integrations/ai/events",
        SERVICE_TOKEN,
        transport=httpx.MockTransport(handler),
        max_retries=0,
    ) as client:
        response = await client.drain_safety_face_jobs(
            site_id=SITE_ID,
            credential=cred,
            context=ctx,
        )

    assert response == SafetyFaceDrainResponse(
        schemaVersion="1.0.0", state="PROCESSED", processed=1
    )
    assert len(captured) == 1
    req = captured[0]
    assert req.method == "POST"
    assert req.url.path == SAFETY_FACE_DRAIN_ENDPOINT_PATH
    assert req.url.path == "/api/v1/integrations/ai/safety-face/jobs/drain"
    assert req.url.query == b""
    assert req.headers["authorization"] == f"Bearer {SERVICE_TOKEN}"
    assert req.headers["x-worker-generation-secret"] == GEN_SECRET
    assert "x-smartsite-worker-generation-secret" not in req.headers
    assert req.headers["content-type"] == "application/json"
    assert req.headers["accept-encoding"] == "identity"
    body = json.loads(req.content.decode("utf-8"))
    assert body == {
        "schemaVersion": "1.0.0",
        "siteId": SITE_ID,
        "context": ctx.model_dump(mode="json", by_alias=True),
    }


@pytest.mark.anyio
@pytest.mark.parametrize(
    "case",
    [
        "redirect",
        "non-json",
        "gzip-encoding",
        "duplicate-json",
        "oversized",
        "extra-worker-field",
        "mismatched-processed",
    ],
)
async def test_backend_client_drain_rejects_invalid_responses_and_redacts_secrets(case: str):
    cred = _credential()
    ctx = _context(source_kind="LIVE")

    def handler(_request: httpx.Request) -> httpx.Response:
        if case == "redirect":
            return httpx.Response(307, headers={"location": "https://evil.example/drain"})
        if case == "non-json":
            return httpx.Response(200, content=b"{}", headers={"content-type": "text/plain"})
        if case == "gzip-encoding":
            return httpx.Response(
                200,
                content=gzip.compress(b'{"schemaVersion":"1.0.0","state":"IDLE","processed":0}'),
                headers={"content-type": "application/json", "content-encoding": "gzip"},
            )
        if case == "duplicate-json":
            return httpx.Response(
                200,
                content=b'{"schemaVersion":"1.0.0","state":"IDLE","state":"IDLE","processed":0}',
                headers={"content-type": "application/json"},
            )
        if case == "oversized":
            return httpx.Response(
                200,
                content=b" " * 5000,
                headers={"content-type": "application/json"},
            )
        if case == "extra-worker-field":
            return httpx.Response(
                200,
                json={
                    "schemaVersion": "1.0.0",
                    "state": "PROCESSED",
                    "processed": 1,
                    "worker": {"displayName": "Sensitive"},
                },
            )
        return httpx.Response(
            200,
            json={"schemaVersion": "1.0.0", "state": "IDLE", "processed": 1},
        )

    async with BackendClient(
        "https://api.smartsite.example",
        SERVICE_TOKEN,
        transport=httpx.MockTransport(handler),
        max_retries=0,
    ) as client:
        with pytest.raises(ValueError) as exc_info:
            await client.drain_safety_face_jobs(site_id=SITE_ID, credential=cred, context=ctx)

    msg = str(exc_info.value)
    assert SERVICE_TOKEN not in msg
    assert GEN_SECRET not in msg


@pytest.mark.anyio
async def test_backend_client_drain_rejects_mismatched_credential_and_redacts_transport_errors():
    cred = _credential(camera_id=OTHER_CAMERA_ID)
    ctx = _context(camera_id=CAMERA_ID)

    def fail_transport(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"failed with {SERVICE_TOKEN} and {GEN_SECRET}")

    async with BackendClient(
        "https://api.smartsite.example",
        SERVICE_TOKEN,
        transport=httpx.MockTransport(fail_transport),
        max_retries=0,
    ) as client:
        with pytest.raises(BoundDeliveryCredentialUnavailable):
            await client.drain_safety_face_jobs(
                site_id=SITE_ID,
                credential=None,  # type: ignore[arg-type]
                context=ctx,
            )
        with pytest.raises(ValueError, match="generation"):
            await client.drain_safety_face_jobs(site_id=SITE_ID, credential=cred, context=ctx)
        with pytest.raises(SafetyFaceDrainTransportError) as transport_exc:
            await client.drain_safety_face_jobs(
                site_id=SITE_ID,
                credential=_credential(camera_id=CAMERA_ID),
                context=ctx,
            )
    assert SERVICE_TOKEN not in str(transport_exc.value)
    assert GEN_SECRET not in str(transport_exc.value)


@pytest.mark.anyio
async def test_poller_cadence_disabled_backoff_60s_and_auth_401_403_terminal():
    sleeps: list[float] = []
    calls = 0

    class _FakeDrainClient:
        def __init__(self, outcomes: list[SafetyFaceDrainResponse | Exception]) -> None:
            self._outcomes = list(outcomes)

        async def drain_safety_face_jobs(
            self,
            *,
            site_id: str,
            credential: WorkerGenerationCredential,
            context: EventDeliveryContext,
        ) -> SafetyFaceDrainResponse:
            nonlocal calls
            calls += 1
            outcome = self._outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    claim = SafetyFaceDrainClaim(site_id=SITE_ID, credential=_credential(), context=_context())
    stop_event = asyncio.Event()

    async def fake_wait(event: asyncio.Event, timeout: float) -> None:
        sleeps.append(timeout)
        if len(sleeps) >= 4:
            event.set()

    poller = SafetyFaceJobPoller(
        client=_FakeDrainClient(
            [
                SafetyFaceDrainResponse(schemaVersion="1.0.0", state="PROCESSED", processed=1),
                SafetyFaceDrainResponse(schemaVersion="1.0.0", state="IDLE", processed=0),
                SafetyFaceDrainResponse(schemaVersion="1.0.0", state="BUSY", processed=0),
                SafetyFaceDrainResponse(schemaVersion="1.0.0", state="DISABLED", processed=0),
            ]
        ),
        claim_provider=lambda: asyncio.sleep(0, result=claim),
        poll_interval_seconds=2.0,
        disabled_backoff_seconds=60.0,
        jitter_func=lambda delay: delay,
        wait_func=fake_wait,
    )
    await poller.run(stop_event)
    assert calls == 4
    assert sleeps == [2.0, 2.0, 2.0, 60.0]

    # 401 and 403 MUST stop poller terminally until runtime renewed (no retry loop!)
    for status_code in (401, 403):
        calls = 0
        auth_sleeps: list[float] = []

        async def record_wait(
            _event: asyncio.Event,
            timeout: float,
            *,
            sink: list[float] = auth_sleeps,
        ) -> None:
            sink.append(timeout)

        auth_poller = SafetyFaceJobPoller(
            client=_FakeDrainClient([SafetyFaceDrainHttpError(status_code=status_code)]),
            claim_provider=lambda: asyncio.sleep(0, result=claim),
            poll_interval_seconds=2.0,
            disabled_backoff_seconds=60.0,
            jitter_func=lambda delay: delay,
            wait_func=record_wait,
        )
        await auth_poller.run(asyncio.Event())
        assert calls == 1
        assert auth_sleeps == []
        assert auth_poller.terminal_auth_status == status_code


@pytest.mark.anyio
async def test_poller_skips_http_when_no_active_context_or_replay_and_cancels_immediately():
    http_calls = 0
    in_flight_started = asyncio.Event()
    in_flight_cancelled = False

    class _CountingClient:
        async def drain_safety_face_jobs(
            self,
            *,
            site_id: str,
            credential: WorkerGenerationCredential,
            context: EventDeliveryContext,
        ) -> SafetyFaceDrainResponse:
            nonlocal http_calls, in_flight_cancelled
            http_calls += 1
            in_flight_started.set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                in_flight_cancelled = True
                raise
            return SafetyFaceDrainResponse(schemaVersion="1.0.0", state="IDLE", processed=0)

    # 1. No active context -> 0 HTTP calls
    sleeps: list[float] = []
    stop_none = asyncio.Event()

    async def wait_once(event: asyncio.Event, timeout: float) -> None:
        sleeps.append(timeout)
        event.set()

    poller_no_ctx = SafetyFaceJobPoller(
        client=_CountingClient(),
        claim_provider=lambda: asyncio.sleep(0, result=None),
        poll_interval_seconds=2.0,
        jitter_func=lambda delay: delay,
        wait_func=wait_once,
    )
    await poller_no_ctx.run(stop_none)
    assert http_calls == 0
    assert sleeps == [2.0]

    # 2. REPLAY context defensively skipped -> 0 HTTP calls
    sleeps.clear()
    stop_replay = asyncio.Event()
    replay_claim = SafetyFaceDrainClaim(
        site_id=SITE_ID,
        credential=_credential(),
        context=_context(source_kind="REPLAY"),
    )
    poller_replay = SafetyFaceJobPoller(
        client=_CountingClient(),
        claim_provider=lambda: asyncio.sleep(0, result=replay_claim),
        poll_interval_seconds=2.0,
        jitter_func=lambda delay: delay,
        wait_func=wait_once,
    )
    await poller_replay.run(stop_replay)
    assert http_calls == 0

    # 3. Immediate cancellation during in-flight HTTP call
    live_claim = SafetyFaceDrainClaim(
        site_id=SITE_ID,
        credential=_credential(),
        context=_context(source_kind="LIVE"),
    )
    poller_cancel = SafetyFaceJobPoller(
        client=_CountingClient(),
        claim_provider=lambda: asyncio.sleep(0, result=live_claim),
        poll_interval_seconds=2.0,
        jitter_func=lambda delay: delay,
    )
    task = asyncio.create_task(poller_cancel.run(asyncio.Event()))
    await asyncio.wait_for(in_flight_started.wait(), timeout=2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=1.0)
    assert in_flight_cancelled is True


@pytest.mark.anyio
async def test_execute_runtime_isolates_auxiliary_poller_failure_and_skips_in_check_mode():
    aux_started = asyncio.Event()
    aux_stopped = asyncio.Event()
    camera_finished = asyncio.Event()

    class _FailingAuxPoller:
        async def run(self, stop_event: asyncio.Event) -> None:
            aux_started.set()
            raise RuntimeError("transient face poller failure must not stop cameras")

    class _WaitingAuxPoller:
        async def run(self, stop_event: asyncio.Event) -> None:
            aux_started.set()
            try:
                await stop_event.wait()
            finally:
                aux_stopped.set()

    class _FakeWorker:
        async def run(self) -> ProcessingWorkerResult:
            await asyncio.wait_for(aux_started.wait(), timeout=2.0)
            camera_finished.set()
            return ProcessingWorkerResult(
                frames_processed=3,
                events_enqueued=1,
                outbox=OutboxCounts(pending=0, delivered=1, terminal=0),
            )

    class _StopPoller:
        async def run(self, stop_event: asyncio.Event) -> None:
            await stop_event.wait()

    class _FakeDetector:
        pass

    async def _no_preflight():
        return None

    async def _open_model():
        return _FakeDetector()

    async def _close_model():
        return None

    # 1. Failing auxiliary poller NEVER cancels or fails camera session
    plan_fail_aux = RuntimePlan(
        preflight=_no_preflight,
        open_model=_open_model,
        close_model=_close_model,
        build_sessions=lambda _detector: (
            CameraSession(
                stream_id="cam-1",
                camera_external_id="CAM-1",
                worker=_FakeWorker(),
                poller=_StopPoller(),
            ),
        ),
        build_auxiliary_pollers=lambda: (_FailingAuxPoller(),),
    )
    report = await execute_runtime(plan_fail_aux)
    assert camera_finished.is_set()
    assert len(report.cameras) == 1
    assert report.cameras[0].status == "completed"
    assert report.model_closed is True

    # 2. Check mode NEVER starts auxiliary poller
    aux_called = False

    def _forbidden_aux():
        nonlocal aux_called
        aux_called = True
        return (_WaitingAuxPoller(),)

    plan_check = RuntimePlan(
        preflight=_no_preflight,
        open_model=_open_model,
        close_model=_close_model,
        build_sessions=lambda _detector: (),
        build_auxiliary_pollers=_forbidden_aux,
    )
    check_report = await execute_runtime(plan_check, check_cameras=(("cam-1", "CAM-1"),))
    assert aux_called is False
    assert check_report.cameras[0].status == "configuration_checked"

    # 3. Auxiliary poller stops immediately when camera session finishes
    aux_started.clear()
    aux_stopped.clear()
    plan_clean = RuntimePlan(
        preflight=_no_preflight,
        open_model=_open_model,
        close_model=_close_model,
        build_sessions=lambda _detector: (
            CameraSession(
                stream_id="cam-1",
                camera_external_id="CAM-1",
                worker=_FakeWorker(),
                poller=_StopPoller(),
            ),
        ),
        build_auxiliary_pollers=lambda: (_WaitingAuxPoller(),),
    )
    clean_report = await execute_runtime(plan_clean)
    assert clean_report.cameras[0].status == "completed"
    assert aux_stopped.is_set()


@pytest.mark.anyio
async def test_configuration_poller_snapshot_live_delivery_context_requires_ready_confirmed_ack():
    from test_tracked_policy_pipeline import policy_bundle

    bundle = policy_bundle(outside=True)
    camera_uuid = UUID(bundle.camera_id)

    class _FakeConfigClient:
        async def fetch_bundle(
            self,
            camera_id: UUID,
            *,
            expected_camera_external_id: str,
            etag: str | None = None,
        ) -> ConfigurationBundleResult:
            assert camera_id == camera_uuid
            assert expected_camera_external_id == bundle.camera_external_id
            return ConfigurationBundleResult(bundle, '"v2"')

        async def acknowledge_configuration(
            self,
            camera_id: UUID,
            *,
            generation_secret: object,
            acknowledgement: object,
        ) -> None:
            return None

    class _FakeRawSource:
        def __init__(self) -> None:
            self.is_connected = False
            self._frame_sent = False

        @property
        def source_id(self) -> str:
            return "fake-live-src"

        async def connect(self) -> None:
            self.is_connected = True

        async def read_frame(self) -> FrameEnvelope | None:
            if not self.is_connected or self._frame_sent:
                return None
            self._frame_sent = True
            return FrameEnvelope(
                stream_id="cam-1",
                session_id=UUID("99999999-9999-4999-8999-999999999999"),
                camera_external_id=bundle.camera_external_id,
                captured_at=datetime.now(UTC),
                width=2,
                height=2,
                sequence_number=0,
                payload=b"\x00" * 12,
            )

        async def close(self) -> None:
            self.is_connected = False

    now = 100.0
    wall_now = datetime.now(UTC)
    store = RegionConfigurationStore(allow_policy_v2=True)
    poller = CameraConfigurationPoller(
        client=_FakeConfigClient(),  # type: ignore[arg-type]
        store=store,
        camera_id=camera_uuid,
        camera_external_id=bundle.camera_external_id,
        poll_interval_seconds=5.0,
        stale_after_seconds=60.0,
        monotonic_clock=lambda: now,
        require_bundle=True,
    )
    await poller.refresh()
    # Before bound source / ACK -> returns None
    assert await poller.snapshot_live_delivery_context() is None

    cred = _credential(camera_id=bundle.camera_id)
    bound_source = GenerationBoundSource(
        _FakeRawSource(),  # type: ignore[arg-type]
        cred,
        clock=lambda: wall_now,
    )
    poller.enable_generation_ack(bound_source)
    # Before connect/read_frame -> not ready -> None
    assert await poller.snapshot_live_delivery_context() is None

    await bound_source.connect()
    # Connected but no first frame yet -> still not ready -> None
    assert await poller.snapshot_live_delivery_context() is None

    frame = await bound_source.read_frame()
    assert frame is not None
    await poller.acknowledge_loaded()
    ctx = await poller.snapshot_live_delivery_context()
    assert ctx is not None
    assert ctx.source_kind == "LIVE"
    assert ctx.camera_id == bundle.camera_id
    assert ctx.worker_generation_id == GEN_ID
    assert ctx.stream_session_id == SESSION_ID
    assert ctx.bundle_sha256 == bundle.bundle_sha256

    # Expired generation credential -> fails closed to None without raising
    wall_now = datetime.now(UTC) + timedelta(minutes=10)
    assert await poller.snapshot_live_delivery_context() is None

    # Restore valid wall clock, advance monotonic clock past stale window -> fails closed to None
    wall_now = datetime.now(UTC)
    assert await poller.snapshot_live_delivery_context() is not None
    now = 200.0
    assert await poller.snapshot_live_delivery_context() is None


def test_parent_launchers_whitelist_auto_face_job_drain_flag_when_configured(tmp_path: Path):
    from test_browser_worker_control import _configure as browser_configure
    from test_source_operator import _operator_bundle

    from smartsite_ai.tools.source_operator import load_operator_profile

    # BrowserWorkerHostManager omits flag by default and forwards explicit opt-in
    default_profile_path, default_profile_doc, default_env = browser_configure(
        tmp_path / "browser-default",
        browser_ports=[62101],
    )
    default_manager = BrowserWorkerHostManager(
        profile=load_operator_profile(default_profile_path),
        host=HostManifest.model_validate_json(
            Path(str(default_profile_doc["hostManifest"])).read_bytes()
        ),
        environ=default_env,
        has_active_physical_camera=lambda _camera_id: False,
        has_physical_binding_conflict=lambda _site, _cam, _ext: False,
    )
    assert "SMARTSITE_AI_AUTO_FACE_JOB_DRAIN" not in default_manager._child_env

    opt_in_profile_path, opt_in_profile_doc, opt_in_env = browser_configure(
        tmp_path / "browser-opt-in",
        browser_ports=[62102],
        extra_env={"SMARTSITE_AI_AUTO_FACE_JOB_DRAIN": "true"},
    )
    opt_in_manager = BrowserWorkerHostManager(
        profile=load_operator_profile(opt_in_profile_path),
        host=HostManifest.model_validate_json(
            Path(str(opt_in_profile_doc["hostManifest"])).read_bytes()
        ),
        environ=opt_in_env,
        has_active_physical_camera=lambda _camera_id: False,
        has_physical_binding_conflict=lambda _site, _cam, _ext: False,
    )
    assert opt_in_manager._child_env.get("SMARTSITE_AI_AUTO_FACE_JOB_DRAIN") == "true"

    # Physical source_operator omits flag by default and forwards explicit opt-in
    phys_default_dir = tmp_path / "phys-default"
    phys_default_dir.mkdir()
    phys_profile_path, _phys_doc, phys_env = _operator_bundle(phys_default_dir)
    _default_app, default_driver = build_operator_app(phys_profile_path, phys_env, _single=True)
    assert "SMARTSITE_AI_AUTO_FACE_JOB_DRAIN" not in default_driver.environment

    phys_opt_dir = tmp_path / "phys-opt-in"
    phys_opt_dir.mkdir()
    phys_opt_profile_path, _phys_opt_doc, phys_opt_env = _operator_bundle(phys_opt_dir)
    phys_opt_env["SMARTSITE_AI_AUTO_FACE_JOB_DRAIN"] = "true"
    _opt_app, opt_driver = build_operator_app(phys_opt_profile_path, phys_opt_env, _single=True)
    assert opt_driver.environment.get("SMARTSITE_AI_AUTO_FACE_JOB_DRAIN") == "true"


@pytest.mark.anyio
async def test_poller_transient_exponential_backoff_retry_after_and_recovery():
    sleeps: list[float] = []
    claim = SafetyFaceDrainClaim(site_id=SITE_ID, credential=_credential(), context=_context())

    class _SequenceClient:
        def __init__(self, outcomes: list[SafetyFaceDrainResponse | Exception]) -> None:
            self._outcomes = list(outcomes)

        async def drain_safety_face_jobs(
            self,
            *,
            site_id: str,
            credential: WorkerGenerationCredential,
            context: EventDeliveryContext,
        ) -> SafetyFaceDrainResponse:
            outcome = self._outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    stop_event = asyncio.Event()

    async def fake_wait(event: asyncio.Event, timeout: float) -> None:
        sleeps.append(timeout)
        if len(sleeps) >= 6:
            event.set()

    poller = SafetyFaceJobPoller(
        client=_SequenceClient(
            [
                SafetyFaceDrainHttpError(status_code=503),
                SafetyFaceDrainTransportError("transient disconnect"),
                SafetyFaceDrainHttpError(status_code=429, retry_after_seconds=12.0),
                SafetyFaceDrainHttpError(status_code=502),
                SafetyFaceDrainResponse(schemaVersion="1.0.0", state="IDLE", processed=0),
                SafetyFaceDrainHttpError(status_code=404),
            ]
        ),
        claim_provider=lambda: asyncio.sleep(0, result=claim),
        poll_interval_seconds=2.0,
        disabled_backoff_seconds=60.0,
        max_transient_backoff_seconds=10.0,
        jitter_func=lambda delay: delay,
        wait_func=fake_wait,
    )
    await poller.run(stop_event)
    # 503 -> 2s, transport -> 4s, 429 Retry-After=12s -> 12s, 502 -> capped 10s,
    # IDLE -> resets to 2s, 404 -> disabled backoff 60s
    assert sleeps == [2.0, 4.0, 12.0, 10.0, 2.0, 60.0]


@pytest.mark.anyio
async def test_build_live_claim_provider_rejects_replay_and_rotates_active_live_plans():
    from types import SimpleNamespace

    class _StaticPoller:
        def __init__(self, ctx: EventDeliveryContext | None) -> None:
            self._ctx = ctx

        async def snapshot_live_delivery_context(self) -> EventDeliveryContext | None:
            return self._ctx

    def _plan(
        *, is_live: bool, camera_id: str, ctx: EventDeliveryContext | None, expired: bool = False
    ):
        cred = _credential(
            camera_id=camera_id,
            expires_delta=timedelta(seconds=-5) if expired else timedelta(minutes=5),
        )
        return SimpleNamespace(
            bound=SimpleNamespace(
                source_config=SimpleNamespace(is_live=is_live),
                entry=SimpleNamespace(tracked_v17=SimpleNamespace(site_id=UUID(SITE_ID))),
            ),
            poller=_StaticPoller(ctx),
            generation=cred,
        )

    # REPLAY-only runtime -> no claim provider created
    assert (
        build_live_claim_provider([_plan(is_live=False, camera_id=CAMERA_ID, ctx=_context())])
        is None
    )

    # Expired credential or missing context skipped; active LIVE camera selected
    provider = build_live_claim_provider(
        [
            _plan(
                is_live=True, camera_id=CAMERA_ID, ctx=_context(camera_id=CAMERA_ID), expired=True
            ),
            _plan(is_live=True, camera_id=OTHER_CAMERA_ID, ctx=_context(camera_id=OTHER_CAMERA_ID)),
        ]
    )
    assert provider is not None
    claim = await provider()
    assert claim is not None
    assert claim.site_id == SITE_ID
    assert claim.context.camera_id == OTHER_CAMERA_ID
    assert claim.context.source_kind == "LIVE"


@pytest.mark.anyio
async def test_run_manifest_wires_single_auxiliary_poller_only_when_opt_in_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from types import SimpleNamespace

    from pydantic import SecretStr
    from test_tracked_runtime_selection import document

    from smartsite_ai.runtime.supervisor import RuntimeReport
    from smartsite_ai.tools import run_camera_runtime

    runtime_doc, bundle = document(tmp_path)
    manifest_path = tmp_path / "runtime-manifest.json"
    manifest_path.write_text(json.dumps(runtime_doc), encoding="utf-8")

    closed_clients: list[object] = []

    class _FakeDrainBackendClient:
        async def aclose(self) -> None:
            closed_clients.append(self)

    class _FakePoller:
        async def snapshot_live_delivery_context(self) -> EventDeliveryContext | None:
            return _context(camera_id=bundle.camera_id)

    observed_poller_counts: list[int] = []

    async def _fake_preflight(bound, **_kwargs):
        prepared = (
            SimpleNamespace(
                bound=bound.cameras[0],
                poller=_FakePoller(),
                generation=_credential(camera_id=bundle.camera_id),
            ),
        )
        return None, prepared

    async def _fake_close_config_clients(_plans):
        return None

    async def _fake_execute_runtime(plan: RuntimePlan, **_kwargs) -> RuntimeReport:
        await plan.preflight()
        assert plan.build_auxiliary_pollers is not None
        pollers = plan.build_auxiliary_pollers()
        observed_poller_counts.append(len(pollers))
        if pollers:
            assert isinstance(pollers[0], SafetyFaceJobPoller)
        return RuntimeReport(cameras=(), model_loaded=False, model_closed=True)

    monkeypatch.setattr(run_camera_runtime, "preflight_manifest", _fake_preflight)
    monkeypatch.setattr(
        run_camera_runtime, "close_configuration_clients", _fake_close_config_clients
    )
    monkeypatch.setattr(run_camera_runtime, "execute_runtime", _fake_execute_runtime)
    monkeypatch.setattr(
        run_camera_runtime.BackendClient,
        "from_settings",
        classmethod(lambda cls, _settings, **_kw: _FakeDrainBackendClient()),
    )

    # Default auto_face_job_drain=False -> 0 auxiliary pollers, 0 drain clients created
    default_settings = Settings(
        _env_file=None,
        backend_ingestion_url="https://api.smartsite.example/api/v1/integrations/ai/events",
        backend_service_token=SecretStr(SERVICE_TOKEN),
    )
    assert default_settings.auto_face_job_drain is False
    await run_camera_runtime.run_manifest(manifest_path, settings=default_settings)
    assert observed_poller_counts == [0]
    assert closed_clients == []

    # Explicit opt-in auto_face_job_drain=True -> exactly 1 SafetyFaceJobPoller & client closed
    opt_in_settings = Settings(
        _env_file=None,
        backend_ingestion_url="https://api.smartsite.example/api/v1/integrations/ai/events",
        backend_service_token=SecretStr(SERVICE_TOKEN),
        auto_face_job_drain=True,
    )
    await run_camera_runtime.run_manifest(manifest_path, settings=opt_in_settings)
    assert observed_poller_counts == [0, 1]
    assert len(closed_clients) == 1
