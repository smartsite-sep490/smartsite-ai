import asyncio
import copy
import gzip
import json
import sqlite3
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from test_browser_worker_control import _configure as browser_configure
from test_source_operator import _op, _operator_bundle
from test_tracked_outbox import NOW, _indexed_tracked_frame, enqueue, frame_parts
from test_tracked_runtime_selection import document
from test_tracked_transport import packet

from smartsite_ai.browser_worker_control import BrowserWorkerHostManager
from smartsite_ai.config import Settings
from smartsite_ai.core.canonical_hash import compute_canonical_payload_hash
from smartsite_ai.integrations.backend_client import (
    BackendClient,
    BoundDeliveryCredentialUnavailable,
)
from smartsite_ai.integrations.backend_configuration_client import BackendConfigurationClient
from smartsite_ai.integrations.outbox import OutboxDispatcher, SqliteEventOutbox
from smartsite_ai.runtime.assembly import (
    assemble_sessions,
    close_configuration_clients,
    preflight_manifest,
)
from smartsite_ai.runtime.manifest import CameraRuntimeError, bind_manifest, parse_manifest
from smartsite_ai.tools.run_source_control import HostManifest


def _process_path(credential, frame_id: str) -> str:
    return (
        f"/api/v1/integrations/ai/cameras/{credential.camera_id}"
        f"/generations/{credential.worker_generation_id}"
        f"/sessions/{credential.stream_session_id}"
        f"/tracked-frames/{frame_id}/process"
    )


def _result_path(credential, frame_id: str) -> str:
    return (
        f"/api/v1/integrations/ai/cameras/{credential.camera_id}"
        f"/generations/{credential.worker_generation_id}"
        f"/sessions/{credential.stream_session_id}"
        f"/tracked-frames/{frame_id}/result"
    )


@pytest.mark.anyio
async def test_request_tracked_frame_progress_posts_empty_body_no_query_and_auth_headers():
    event, _, credential, _, _, _ = packet()
    frame_id = event["framePartition"]["frameId"]
    captured = []

    def backend(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"kind": "SEALED"})

    async with BackendClient(
        "https://backend.example/api/v1/integrations/ai/events",
        "synthetic-service-token",
        transport=httpx.MockTransport(backend),
    ) as client:
        progressed = await client.request_tracked_frame_progress(credential, frame_id)

    assert progressed is True
    assert len(captured) == 1
    req = captured[0]
    assert req.method == "POST"
    assert req.url.path == _process_path(credential, frame_id)
    assert req.url.query == b""
    assert req.content == b""
    assert req.headers["authorization"] == "Bearer synthetic-service-token"
    assert req.headers["x-worker-generation-secret"] == credential.secret.get_secret_value()
    assert req.headers["accept-encoding"] == "identity"
    assert "content-type" not in req.headers


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("status", "headers", "content", "expected"),
    [
        (200, {"content-type": "application/json"}, b'{"kind":"PENDING_PARTS"}', True),
        (202, {"content-type": "application/json; charset=utf-8"}, b"{}", True),
        (204, {}, b"", True),
        (404, {}, b"", False),
        (405, {}, b"", False),
    ],
)
async def test_request_tracked_frame_progress_status_and_backward_compat(
    status, headers, content, expected
):
    event, _, credential, _, _, _ = packet()
    frame_id = event["framePartition"]["frameId"]

    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(status, content=content, headers=headers)
        ),
    ) as client:
        result = await client.request_tracked_frame_progress(credential, frame_id)
    assert result is expected


@pytest.mark.anyio
@pytest.mark.parametrize(
    "case",
    [
        "redirect",
        "non-json-ct",
        "bad-encoding",
        "non-object",
        "duplicate-json",
        "oversized",
        "204-non-empty",
    ],
)
async def test_request_tracked_frame_progress_rejects_malformed_or_unexpected_responses(case):
    event, _, credential, _, _, _ = packet()
    frame_id = event["framePartition"]["frameId"]
    service_token = "synthetic-service-token-secret"
    gen_secret = credential.secret.get_secret_value()

    def make_response() -> httpx.Response:
        if case == "redirect":
            return httpx.Response(307, headers={"location": "https://other.example/steal"})
        if case == "non-json-ct":
            return httpx.Response(200, content=b"{}", headers={"content-type": "text/plain"})
        if case == "bad-encoding":
            return httpx.Response(
                200,
                content=gzip.compress(b"{}"),
                headers={"content-type": "application/json", "content-encoding": "gzip"},
            )
        if case == "non-object":
            return httpx.Response(200, content=b"[]", headers={"content-type": "application/json"})
        if case == "duplicate-json":
            return httpx.Response(
                200,
                content=b'{"kind":"SEALED","kind":"SEALED"}',
                headers={"content-type": "application/json"},
            )
        if case == "oversized":
            return httpx.Response(
                200,
                content=b" " * 65_537,
                headers={"content-type": "application/json"},
            )
        return httpx.Response(204, content=b"unexpected")

    async with BackendClient(
        "https://backend.example",
        service_token,
        transport=httpx.MockTransport(lambda _: make_response()),
    ) as client:
        with pytest.raises(ValueError) as exc_info:
            await client.request_tracked_frame_progress(credential, frame_id)

    message = str(exc_info.value)
    assert service_token not in message
    assert gen_secret not in message


@pytest.mark.anyio
@pytest.mark.parametrize("status", [400, 401, 403, 409, 429, 500, 503])
async def test_request_tracked_frame_progress_propagates_http_errors(status):
    event, _, credential, _, _, _ = packet()
    frame_id = event["framePartition"]["frameId"]

    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=httpx.MockTransport(lambda _: httpx.Response(status)),
    ) as client:
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            await client.request_tracked_frame_progress(credential, frame_id)
    assert exc_info.value.response.status_code == status


@pytest.mark.anyio
async def test_request_tracked_frame_progress_validates_inputs_before_network():
    event, _, credential, _, _, _ = packet()
    frame_id = event["framePartition"]["frameId"]

    def fail_transport(_):
        pytest.fail("Invalid frameId or credential must not reach network")

    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=httpx.MockTransport(fail_transport),
    ) as client:
        with pytest.raises(ValueError):
            await client.request_tracked_frame_progress(credential, "not-a-uuid")
        with pytest.raises(BoundDeliveryCredentialUnavailable):
            await client.request_tracked_frame_progress(object(), frame_id)  # type: ignore[arg-type]


@pytest.mark.anyio
async def test_opt_in_dispatcher_orders_process_after_all_raw_receipts_and_before_get_result(
    tmp_path,
):
    parts, context, credential, refs = frame_parts()
    frame_id = parts[0]["framePartition"]["frameId"]
    outbox = SqliteEventOutbox(
        tmp_path / "opt_in.sqlite",
        clock=lambda: NOW,
        tracked_initial_result_delay=timedelta(0),
    )
    await enqueue(outbox, parts, refs)
    calls: list[tuple[str, str]] = []

    def backend(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path == "/api/v1/integrations/ai/tracked-parts":
            event = json.loads(request.content)["event"]
            digest = compute_canonical_payload_hash(event)
            return httpx.Response(
                200,
                json={
                    "kind": "RAW_STORED",
                    "eventId": event["eventId"],
                    "payloadHash": digest,
                    "bindingHash": context.binding_hash(digest),
                },
            )
        if request.url.path == _process_path(credential, frame_id):
            assert request.method == "POST"
            assert request.content == b""
            assert request.url.query == b""
            return httpx.Response(200, json={"kind": "SEALED"})
        if request.url.path == _result_path(credential, frame_id):
            assert request.method == "GET"
            return httpx.Response(
                200, json={"kind": "ADMITTED_TRACKED_FRAME", **refs.model_dump(by_alias=True)}
            )
        pytest.fail(f"Unexpected request path: {request.url.path}")

    async with BackendClient(
        "https://backend.example", "synthetic-service", transport=httpx.MockTransport(backend)
    ) as client:
        dispatcher = OutboxDispatcher(
            outbox,
            client,
            generation_credential=credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
        )
        await dispatcher.drain_once(limit=2)

    assert calls == [
        ("POST", "/api/v1/integrations/ai/tracked-parts"),
        ("POST", "/api/v1/integrations/ai/tracked-parts"),
        ("POST", _process_path(credential, frame_id)),
        ("GET", _result_path(credential, frame_id)),
    ]
    head = await outbox.read_tracked_predecessor(refs.scope_sha256, refs.sequence_number)
    assert head is not None
    assert head.subject_references() == refs.subject_references()
    assert not await outbox.has_pending_tracked_frame(credential)


@pytest.mark.anyio
async def test_default_off_never_calls_process_endpoint(tmp_path):
    parts, context, credential, refs = frame_parts()
    outbox = SqliteEventOutbox(tmp_path / "default_off.sqlite", clock=lambda: NOW)
    await enqueue(outbox, parts, refs)
    calls: list[tuple[str, str]] = []

    def backend(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path.endswith("/process"):
            pytest.fail("/process must NOT be called when request_tracked_frame_progress is False")
        if request.method == "POST":
            event = json.loads(request.content)["event"]
            digest = compute_canonical_payload_hash(event)
            return httpx.Response(
                200,
                json={
                    "kind": "RAW_STORED",
                    "eventId": event["eventId"],
                    "payloadHash": digest,
                    "bindingHash": context.binding_hash(digest),
                },
            )
        return httpx.Response(
            200, json={"kind": "ADMITTED_TRACKED_FRAME", **refs.model_dump(by_alias=True)}
        )

    async with BackendClient(
        "https://backend.example", "synthetic-service", transport=httpx.MockTransport(backend)
    ) as client:
        dispatcher = OutboxDispatcher(
            outbox, client, generation_credential=credential, tracked_batch_limit=2
        )
        await dispatcher.drain_once(limit=2)

    assert [path for _, path in calls] == [
        "/api/v1/integrations/ai/tracked-parts",
        "/api/v1/integrations/ai/tracked-parts",
        _result_path(credential, parts[0]["framePartition"]["frameId"]),
    ]


@pytest.mark.anyio
async def test_incomplete_raw_receipts_never_trigger_process_post(tmp_path):
    parts, context, credential, refs = frame_parts()
    outbox = SqliteEventOutbox(
        tmp_path / "incomplete.sqlite",
        clock=lambda: NOW,
        tracked_initial_result_delay=timedelta(0),
    )
    await enqueue(outbox, parts, refs)
    calls: list[str] = []

    def backend(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path.endswith("/process"):
            pytest.fail("/process must NOT be called before all raw parts have receipts")
        event = json.loads(request.content)["event"]
        if event["framePartition"]["partIndex"] == 1:
            return httpx.Response(503)
        digest = compute_canonical_payload_hash(event)
        return httpx.Response(
            200,
            json={
                "kind": "RAW_STORED",
                "eventId": event["eventId"],
                "payloadHash": digest,
                "bindingHash": context.binding_hash(digest),
            },
        )

    async with BackendClient(
        "https://backend.example", "synthetic-service", transport=httpx.MockTransport(backend)
    ) as client:
        dispatcher = OutboxDispatcher(
            outbox,
            client,
            generation_credential=credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
        )
        await dispatcher.drain_once(limit=2)

    assert calls == [
        "/api/v1/integrations/ai/tracked-parts",
        "/api/v1/integrations/ai/tracked-parts",
    ]
    assert await outbox.has_pending_tracked_frame(credential)
    assert await outbox.read_tracked_predecessor(refs.scope_sha256, refs.sequence_number) is None


@pytest.mark.anyio
async def test_get_result_require_match_is_sole_advance_even_if_process_returns_seal_shape(
    tmp_path,
):
    parts, context, credential, refs = frame_parts()
    frame_id = parts[0]["framePartition"]["frameId"]
    now = NOW
    outbox = SqliteEventOutbox(
        tmp_path / "sole_advance.sqlite",
        clock=lambda: now,
        tracked_initial_result_delay=timedelta(0),
    )
    await enqueue(outbox, parts, refs)
    admit_get = False

    def backend(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/integrations/ai/tracked-parts":
            event = json.loads(request.content)["event"]
            digest = compute_canonical_payload_hash(event)
            return httpx.Response(
                200,
                json={
                    "kind": "RAW_STORED",
                    "eventId": event["eventId"],
                    "payloadHash": digest,
                    "bindingHash": context.binding_hash(digest),
                },
            )
        if request.url.path == _process_path(credential, frame_id):
            # Even if POST /process returns an ADMITTED_TRACKED_FRAME payload,
            # GET /result + require_match must remain the sole state advance.
            return httpx.Response(
                200, json={"kind": "ADMITTED_TRACKED_FRAME", **refs.model_dump(by_alias=True)}
            )
        assert request.url.path == _result_path(credential, frame_id)
        if not admit_get:
            return httpx.Response(404)
        wrong_result = copy.deepcopy(refs.model_dump(by_alias=True))
        if admit_get == "mismatch":
            wrong_result["scopeSha256"] = "0" * 64
            return httpx.Response(200, json={"kind": "ADMITTED_TRACKED_FRAME", **wrong_result})
        return httpx.Response(
            200, json={"kind": "ADMITTED_TRACKED_FRAME", **refs.model_dump(by_alias=True)}
        )

    async with BackendClient(
        "https://backend.example", "synthetic-service", transport=httpx.MockTransport(backend)
    ) as client:
        dispatcher = OutboxDispatcher(
            outbox,
            client,
            generation_credential=credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
        )
        await dispatcher.drain_once(limit=2)
        assert (
            await outbox.read_tracked_predecessor(refs.scope_sha256, refs.sequence_number) is None
        )
        assert await outbox.has_pending_tracked_frame(credential)

        admit_get = "mismatch"
        now = NOW + timedelta(milliseconds=260)
        with pytest.raises(ValueError):
            await dispatcher.drain_once(limit=2)
        assert (
            await outbox.read_tracked_predecessor(refs.scope_sha256, refs.sequence_number) is None
        )
        assert await outbox.has_pending_tracked_frame(credential)

        admit_get = True
        now = NOW + timedelta(milliseconds=520)
        await dispatcher.drain_once(limit=2)

    head = await outbox.read_tracked_predecessor(refs.scope_sha256, refs.sequence_number)
    assert head is not None
    assert not await outbox.has_pending_tracked_frame(credential)


@pytest.mark.anyio
@pytest.mark.parametrize("process_status", [404, 405])
async def test_opt_in_falls_through_to_get_result_when_process_missing_on_backend(
    tmp_path, process_status
):
    parts, context, credential, refs = frame_parts()
    frame_id = parts[0]["framePartition"]["frameId"]
    outbox = SqliteEventOutbox(
        tmp_path / "fallback.sqlite",
        clock=lambda: NOW,
        tracked_initial_result_delay=timedelta(0),
    )
    await enqueue(outbox, parts, refs)
    calls: list[tuple[str, str]] = []

    def backend(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path == "/api/v1/integrations/ai/tracked-parts":
            event = json.loads(request.content)["event"]
            digest = compute_canonical_payload_hash(event)
            return httpx.Response(
                200,
                json={
                    "kind": "RAW_STORED",
                    "eventId": event["eventId"],
                    "payloadHash": digest,
                    "bindingHash": context.binding_hash(digest),
                },
            )
        if request.url.path == _process_path(credential, frame_id):
            return httpx.Response(process_status)
        return httpx.Response(
            200, json={"kind": "ADMITTED_TRACKED_FRAME", **refs.model_dump(by_alias=True)}
        )

    async with BackendClient(
        "https://backend.example", "synthetic-service", transport=httpx.MockTransport(backend)
    ) as client:
        dispatcher = OutboxDispatcher(
            outbox,
            client,
            generation_credential=credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
        )
        await dispatcher.drain_once(limit=2)

    assert calls[-2:] == [
        ("POST", _process_path(credential, frame_id)),
        ("GET", _result_path(credential, frame_id)),
    ]
    assert (
        await outbox.read_tracked_predecessor(refs.scope_sha256, refs.sequence_number) is not None
    )


@pytest.mark.anyio
async def test_transient_process_failure_skips_get_retains_pending_and_retries_cleanly(tmp_path):
    parts, context, credential, refs = frame_parts()
    frame_id = parts[0]["framePartition"]["frameId"]
    now = NOW
    outbox = SqliteEventOutbox(
        tmp_path / "transient.sqlite",
        clock=lambda: now,
        tracked_initial_result_delay=timedelta(0),
    )
    await enqueue(outbox, parts, refs)
    calls: list[tuple[str, str]] = []
    process_attempt = 0

    def backend(request: httpx.Request) -> httpx.Response:
        nonlocal process_attempt
        calls.append((request.method, request.url.path))
        if request.url.path == "/api/v1/integrations/ai/tracked-parts":
            event = json.loads(request.content)["event"]
            digest = compute_canonical_payload_hash(event)
            return httpx.Response(
                200,
                json={
                    "kind": "RAW_STORED",
                    "eventId": event["eventId"],
                    "payloadHash": digest,
                    "bindingHash": context.binding_hash(digest),
                },
            )
        if request.url.path == _process_path(credential, frame_id):
            process_attempt += 1
            if process_attempt == 1:
                return httpx.Response(503)
            if process_attempt == 2:
                raise httpx.ConnectError("transient network failure", request=request)
            if process_attempt == 3:
                return httpx.Response(429, headers={"Retry-After": "2"})
            return httpx.Response(200, json={"kind": "SEALED"})
        return httpx.Response(
            200, json={"kind": "ADMITTED_TRACKED_FRAME", **refs.model_dump(by_alias=True)}
        )

    async with BackendClient(
        "https://backend.example", "synthetic-service", transport=httpx.MockTransport(backend)
    ) as client:
        dispatcher = OutboxDispatcher(
            outbox,
            client,
            generation_credential=credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
        )
        # Tick 1: raw parts stored, /process fails 503 -> no GET yet.
        await dispatcher.drain_once(limit=2)
        assert not any(method == "GET" for method, _ in calls)
        assert await outbox.has_pending_tracked_frame(credential)

        # Tick 2: ConnectError on /process -> still no GET.
        await dispatcher.drain_once(limit=2)
        assert not any(method == "GET" for method, _ in calls)

        # Tick 3: 429 Retry-After: 2 -> backoff blocks calls until +2s.
        await dispatcher.drain_once(limit=2)
        call_count_after_429 = len(calls)
        now = NOW + timedelta(seconds=1)
        await dispatcher.drain_once(limit=2)
        assert len(calls) == call_count_after_429

        # Tick 4 after backoff -> /process 200 then GET 200 resolves head.
        now = NOW + timedelta(seconds=2)
        await dispatcher.drain_once(limit=2)

    assert calls[-2:] == [
        ("POST", _process_path(credential, frame_id)),
        ("GET", _result_path(credential, frame_id)),
    ]
    assert not await outbox.has_pending_tracked_frame(credential)
    assert (
        await outbox.read_tracked_predecessor(refs.scope_sha256, refs.sequence_number) is not None
    )


@pytest.mark.anyio
@pytest.mark.parametrize("status", [401, 403, 409])
async def test_non_retryable_process_status_raises_instead_of_being_swallowed(tmp_path, status):
    parts, context, credential, refs = frame_parts()
    frame_id = parts[0]["framePartition"]["frameId"]
    outbox = SqliteEventOutbox(
        tmp_path / f"err_{status}.sqlite",
        clock=lambda: NOW,
        tracked_initial_result_delay=timedelta(0),
    )
    await enqueue(outbox, parts, refs)

    def backend(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/integrations/ai/tracked-parts":
            event = json.loads(request.content)["event"]
            digest = compute_canonical_payload_hash(event)
            return httpx.Response(
                200,
                json={
                    "kind": "RAW_STORED",
                    "eventId": event["eventId"],
                    "payloadHash": digest,
                    "bindingHash": context.binding_hash(digest),
                },
            )
        if request.url.path == _process_path(credential, frame_id):
            return httpx.Response(status)
        pytest.fail("GET must not run when /process fails")

    async with BackendClient(
        "https://backend.example", "synthetic-service", transport=httpx.MockTransport(backend)
    ) as client:
        dispatcher = OutboxDispatcher(
            outbox,
            client,
            generation_credential=credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
        )
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            await dispatcher.drain_once(limit=2)
    assert exc_info.value.response.status_code == status


def test_settings_tracked_frame_request_progress_defaults_false_and_reads_env(monkeypatch):
    monkeypatch.delenv("SMARTSITE_AI_TRACKED_FRAME_REQUEST_PROGRESS", raising=False)
    assert Settings(_env_file=None).tracked_frame_request_progress is False

    monkeypatch.setenv("SMARTSITE_AI_TRACKED_FRAME_REQUEST_PROGRESS", "true")
    assert Settings(_env_file=None).tracked_frame_request_progress is True


@pytest.mark.anyio
@pytest.mark.parametrize("enabled,combined", [(False, False), (True, False), (True, True)])
async def test_assemble_sessions_wires_request_tracked_frame_progress(tmp_path, enabled, combined):
    value, bundle = document(tmp_path)
    bound = bind_manifest(parse_manifest(value), {})

    def v2():
        return BackendConfigurationClient(
            "https://backend.example",
            "synthetic-service",
            policy_v2=True,
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200,
                    json=bundle.model_dump(mode="json", by_alias=True),
                    headers={"ETag": f'"sha256:{bundle.bundle_sha256}"'},
                )
            ),
        )

    failed, plans = await preflight_manifest(
        bound,
        configuration_client_factory=lambda: pytest.fail("No legacy configuration"),
        policy_v2_client_factory=v2,
    )
    assert failed is None
    backends = []

    def backend():
        client = BackendClient("https://backend.example", "synthetic-service")
        backends.append(client)
        return client

    try:
        sessions = assemble_sessions(
            plans,
            detector=SimpleNamespace(),
            source_factory=lambda _: SimpleNamespace(),
            backend_client_factory=backend,
            evidence_max_bytes=1_048_576,
            delivery_interval_seconds=0.05,
            request_tracked_frame_progress=enabled,
            combined_tracked_frame_delivery=combined,
        )
        worker = sessions[0].worker
        assert worker._dispatcher._request_tracked_frame_progress is enabled
        assert worker._dispatcher._combined_tracked_delivery is combined
        expected_delay = timedelta(0) if enabled else timedelta(milliseconds=100)
        assert worker._outbox._tracked_initial_result_delay == expected_delay
    finally:
        await close_configuration_clients(plans)
        for client in backends:
            await client.aclose()


def test_operator_and_browser_child_env_allowlists_forward_request_progress(tmp_path: Path):
    op = _op()
    op_dir = tmp_path / "op"
    op_dir.mkdir()
    profile_path, _doc, op_env = _operator_bundle(op_dir)
    _app, driver = op.build_operator_app(
        profile_path,
        {
            **op_env,
            "SMARTSITE_AI_TRACKED_FRAME_REQUEST_PROGRESS": "true",
            "SMARTSITE_AI_TRACKED_FRAME_COMBINED_DELIVERY": "true",
        },
    )
    assert driver.environment["SMARTSITE_AI_TRACKED_FRAME_REQUEST_PROGRESS"] == "true"
    assert driver.environment["SMARTSITE_AI_TRACKED_FRAME_COMBINED_DELIVERY"] == "true"

    browser_dir = tmp_path / "browser"
    profile_path_b, _doc_b, b_env = browser_configure(
        browser_dir,
        browser_ports=[62041],
        extra_env={
            "SMARTSITE_AI_TRACKED_FRAME_REQUEST_PROGRESS": "true",
            "SMARTSITE_AI_TRACKED_FRAME_COMBINED_DELIVERY": "true",
        },
    )
    b_profile = op.load_operator_profile(profile_path_b)
    b_host = HostManifest.model_validate_json(b_profile.host_manifest.read_text(encoding="utf-8"))
    manager = BrowserWorkerHostManager(profile=b_profile, host=b_host, environ=b_env)
    assert manager._child_env["SMARTSITE_AI_TRACKED_FRAME_REQUEST_PROGRESS"] == "true"
    assert manager._child_env["SMARTSITE_AI_TRACKED_FRAME_COMBINED_DELIVERY"] == "true"


@pytest.mark.anyio
async def test_request_progress_rejects_non_bool_arguments(tmp_path):
    _, _, credential, refs = frame_parts()
    outbox = SqliteEventOutbox(tmp_path / "bools.sqlite", clock=lambda: NOW)

    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={})),
    ) as client:
        with pytest.raises(ValueError):
            await outbox.reconcile_tracked_frames(
                client,
                credential,
                limit=1,
                request_progress="true",  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError):
            OutboxDispatcher(
                outbox,
                client,
                generation_credential=credential,
                tracked_batch_limit=1,
                request_tracked_frame_progress=1,  # type: ignore[arg-type]
            )
    with pytest.raises(CameraRuntimeError):
        assemble_sessions(
            [],
            detector=SimpleNamespace(),
            source_factory=lambda _: SimpleNamespace(),
            backend_client_factory=lambda: SimpleNamespace(),
            evidence_max_bytes=1024,
            delivery_interval_seconds=0.1,
            request_tracked_frame_progress="true",  # type: ignore[arg-type]
        )
    assert refs.sequence_number


@pytest.mark.anyio
async def test_process_pending_response_respects_poll_cooldown_and_never_advances(tmp_path):
    parts, context, credential, refs = frame_parts()
    frame_id = parts[0]["framePartition"]["frameId"]
    now = NOW
    outbox = SqliteEventOutbox(
        tmp_path / "cooldown.sqlite",
        clock=lambda: now,
        tracked_initial_result_delay=timedelta(0),
    )
    await enqueue(outbox, parts, refs)
    calls: list[tuple[str, str]] = []
    sealed = False

    def backend(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path == "/api/v1/integrations/ai/tracked-parts":
            event = json.loads(request.content)["event"]
            digest = compute_canonical_payload_hash(event)
            return httpx.Response(
                200,
                json={
                    "kind": "RAW_STORED",
                    "eventId": event["eventId"],
                    "payloadHash": digest,
                    "bindingHash": context.binding_hash(digest),
                },
            )
        if request.url.path == _process_path(credential, frame_id):
            return httpx.Response(200, json={"kind": "SEALED" if sealed else "PENDING_PREDECESSOR"})
        if not sealed:
            return httpx.Response(404)
        return httpx.Response(
            200, json={"kind": "ADMITTED_TRACKED_FRAME", **refs.model_dump(by_alias=True)}
        )

    async with BackendClient(
        "https://backend.example", "synthetic-service", transport=httpx.MockTransport(backend)
    ) as client:
        dispatcher = OutboxDispatcher(
            outbox,
            client,
            generation_credential=credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
        )
        await dispatcher.drain_once(limit=2)
        assert len(calls) == 4

        now = NOW + timedelta(milliseconds=100)
        await dispatcher.drain_once(limit=2)
        assert len(calls) == 4

        sealed = True
        now = NOW + timedelta(milliseconds=260)
        await dispatcher.drain_once(limit=2)
        assert calls[-2:] == [
            ("POST", _process_path(credential, frame_id)),
            ("GET", _result_path(credential, frame_id)),
        ]
    assert not await outbox.has_pending_tracked_frame(credential)


def _admitted_raw_response(request: httpx.Request, context) -> httpx.Response:
    event = json.loads(request.content)["event"]
    digest = compute_canonical_payload_hash(event)
    return httpx.Response(
        200,
        json={
            "kind": "RAW_STORED",
            "eventId": event["eventId"],
            "payloadHash": digest,
            "bindingHash": context.binding_hash(digest),
        },
    )


def _count_unchecked_raw_stored(db_path: Path) -> int:
    with sqlite3.connect(db_path) as connection:
        return connection.execute(
            "SELECT count(*) FROM tracked_frame_pending WHERE raw_stored = 1 AND last_checked = 0"
        ).fetchone()[0]


@pytest.mark.anyio
async def test_opt_in_dispatcher_reconciles_each_frame_before_uploading_next_raw_frame(tmp_path):
    _, context, credential, _, _ = _indexed_tracked_frame(0)
    outbox = SqliteEventOutbox(
        tmp_path / "interleaved.sqlite",
        clock=lambda: NOW,
        tracked_initial_result_delay=timedelta(0),
    )
    frames = []
    refs_by_frame = {}
    for index in range(4):
        part, ctx, cred, refs, _ = _indexed_tracked_frame(
            index, base_credential=credential, base_context=context
        )
        await outbox.enqueue_tracked_parts(
            cred,
            ctx,
            (part,),
            expected_seal=refs,
            expires_at=NOW + timedelta(seconds=90),
            max_pending=16,
            max_bytes=1_000_000,
        )
        frame_id = part["framePartition"]["frameId"]
        frames.append((frame_id, refs))
        refs_by_frame[frame_id] = refs

    calls: list[tuple[str, str]] = []
    unchecked_at_raw_upload: list[int] = []

    def backend(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path == "/api/v1/integrations/ai/tracked-parts":
            unchecked_at_raw_upload.append(_count_unchecked_raw_stored(outbox.path))
            return _admitted_raw_response(request, context)
        for frame_id, refs in refs_by_frame.items():
            if request.url.path == _process_path(credential, frame_id):
                return httpx.Response(200, json={"kind": "SEALED"})
            if request.url.path == _result_path(credential, frame_id):
                return httpx.Response(
                    200, json={"kind": "ADMITTED_TRACKED_FRAME", **refs.model_dump(by_alias=True)}
                )
        pytest.fail(f"Unexpected request path: {request.url.path}")

    async with BackendClient(
        "https://backend.example", "synthetic-service", transport=httpx.MockTransport(backend)
    ) as client:
        dispatcher = OutboxDispatcher(
            outbox,
            client,
            generation_credential=credential,
            tracked_batch_limit=16,
            request_tracked_frame_progress=True,
        )
        await dispatcher.drain_once(limit=16)

    expected_calls = []
    for frame_id, _ in frames:
        expected_calls.extend(
            [
                ("POST", "/api/v1/integrations/ai/tracked-parts"),
                ("POST", _process_path(credential, frame_id)),
                ("GET", _result_path(credential, frame_id)),
            ]
        )
    assert calls == expected_calls
    assert unchecked_at_raw_upload == [0, 0, 0, 0]
    head = await outbox.read_tracked_predecessor(frames[-1][1].scope_sha256, "3")
    assert head is not None
    assert head.sequence_number == "3"
    assert not await outbox.has_pending_tracked_frame(credential)


@pytest.mark.anyio
async def test_opt_in_four_fps_producer_delayed_network_reconciles_without_capacity_exhaustion(
    tmp_path,
):
    _, context, credential, _, _ = _indexed_tracked_frame(0)
    clock_now = NOW
    outbox = SqliteEventOutbox(
        tmp_path / "four_fps.sqlite",
        clock=lambda: clock_now,
        tracked_initial_result_delay=timedelta(0),
    )
    total_frames = 8
    max_pending = 4
    refs_by_frame = {}
    frames_data = []
    for index in range(total_frames):
        part, ctx, cred, refs, _ = _indexed_tracked_frame(
            index, base_credential=credential, base_context=context
        )
        frames_data.append((part, ctx, cred, refs))
        refs_by_frame[part["framePartition"]["frameId"]] = refs

    # Pre-stage 3 frames (750ms at 4 FPS) leaving 1 free slot below maxPending=4.
    for index in range(3):
        part, ctx, cred, refs = frames_data[index]
        await outbox.enqueue_tracked_parts(
            cred,
            ctx,
            (part,),
            expected_seal=refs,
            expires_at=clock_now + timedelta(seconds=90),
            max_pending=max_pending,
            max_bytes=1_000_000,
        )
        clock_now = clock_now + timedelta(milliseconds=250)

    raw_uploaded = {index: asyncio.Event() for index in range(total_frames)}
    staged_next = {index: asyncio.Event() for index in range(3, total_frames)}
    unchecked_at_upload: list[int] = []

    class DelayedAsyncTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(0.01)
            if request.url.path == "/api/v1/integrations/ai/tracked-parts":
                unchecked_at_upload.append(_count_unchecked_raw_stored(outbox.path))
                event = json.loads(request.content)["event"]
                seq = int(event["framePartition"]["sequenceNumber"])
                raw_uploaded[seq].set()
                next_to_stage = seq + 3
                if next_to_stage in staged_next:
                    await asyncio.wait_for(staged_next[next_to_stage].wait(), timeout=2.0)
                return _admitted_raw_response(request, context)
            for frame_id, refs in refs_by_frame.items():
                if request.url.path == _process_path(credential, frame_id):
                    return httpx.Response(200, json={"kind": "SEALED"})
                if request.url.path == _result_path(credential, frame_id):
                    return httpx.Response(
                        200,
                        json={"kind": "ADMITTED_TRACKED_FRAME", **refs.model_dump(by_alias=True)},
                    )
            pytest.fail(f"Unexpected request path: {request.url.path}")

    async def produce_at_four_fps() -> None:
        nonlocal clock_now
        for index in range(3, total_frames):
            await asyncio.wait_for(raw_uploaded[index - 3].wait(), timeout=2.0)
            part, ctx, cred, refs = frames_data[index]
            try:
                await outbox.enqueue_tracked_parts(
                    cred,
                    ctx,
                    (part,),
                    expected_seal=refs,
                    expires_at=clock_now + timedelta(seconds=90),
                    max_pending=max_pending,
                    max_bytes=1_000_000,
                )
            finally:
                staged_next[index].set()
            clock_now = clock_now + timedelta(milliseconds=250)

    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=DelayedAsyncTransport(),
    ) as client:
        dispatcher = OutboxDispatcher(
            outbox,
            client,
            generation_credential=credential,
            tracked_batch_limit=16,
            request_tracked_frame_progress=True,
        )

        async def drain_until_clear() -> None:
            while await outbox.has_pending_tracked_frame(credential):
                await dispatcher.drain_once(limit=16)
                await asyncio.sleep(0.005)

        await asyncio.wait_for(
            asyncio.gather(produce_at_four_fps(), drain_until_clear()),
            timeout=5.0,
        )

    assert unchecked_at_upload == [0] * total_frames
    assert not await outbox.has_pending_tracked_frame(credential)
    head = await outbox.read_tracked_predecessor(frames_data[-1][3].scope_sha256, "7")
    assert head is not None
    assert head.sequence_number == "7"


@pytest.mark.anyio
async def test_opt_in_stops_on_unsealed_404_and_never_advances_without_seal(tmp_path):
    _, context, credential, _, _ = _indexed_tracked_frame(0)
    outbox = SqliteEventOutbox(
        tmp_path / "stop_404.sqlite",
        clock=lambda: NOW,
        tracked_initial_result_delay=timedelta(0),
    )
    frame_ids = []
    refs_list = []
    for index in range(3):
        part, ctx, cred, refs, _ = _indexed_tracked_frame(
            index, base_credential=credential, base_context=context
        )
        await outbox.enqueue_tracked_parts(
            cred,
            ctx,
            (part,),
            expected_seal=refs,
            expires_at=NOW + timedelta(seconds=90),
            max_pending=16,
            max_bytes=1_000_000,
        )
        frame_ids.append(part["framePartition"]["frameId"])
        refs_list.append(refs)

    calls: list[tuple[str, str]] = []

    def backend(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path == "/api/v1/integrations/ai/tracked-parts":
            return _admitted_raw_response(request, context)
        if request.url.path == _process_path(credential, frame_ids[0]):
            return httpx.Response(200, json={"kind": "SEALED"})
        if request.url.path == _result_path(credential, frame_ids[0]):
            return httpx.Response(
                200,
                json={"kind": "ADMITTED_TRACKED_FRAME", **refs_list[0].model_dump(by_alias=True)},
            )
        if request.url.path == _process_path(credential, frame_ids[1]):
            return httpx.Response(200, json={"kind": "SEALED"})
        if request.url.path == _result_path(credential, frame_ids[1]):
            return httpx.Response(404)
        pytest.fail(f"Unexpected request path (frame 2 must not be touched): {request.url.path}")

    async with BackendClient(
        "https://backend.example", "synthetic-service", transport=httpx.MockTransport(backend)
    ) as client:
        dispatcher = OutboxDispatcher(
            outbox,
            client,
            generation_credential=credential,
            tracked_batch_limit=16,
            request_tracked_frame_progress=True,
        )
        await dispatcher.drain_once(limit=16)

    assert calls == [
        ("POST", "/api/v1/integrations/ai/tracked-parts"),
        ("POST", _process_path(credential, frame_ids[0])),
        ("GET", _result_path(credential, frame_ids[0])),
        ("POST", "/api/v1/integrations/ai/tracked-parts"),
        ("POST", _process_path(credential, frame_ids[1])),
        ("GET", _result_path(credential, frame_ids[1])),
    ]
    assert len(await outbox.ready_tracked_parts(credential, limit=16)) == 1
    assert await outbox.read_tracked_predecessor(refs_list[0].scope_sha256, "0") is not None
    assert await outbox.read_tracked_predecessor(refs_list[1].scope_sha256, "1") is None


@pytest.mark.anyio
async def test_default_off_replay_preserves_batch_upload_before_reconcile_without_process(tmp_path):
    _, context, credential, _, _ = _indexed_tracked_frame(0)
    outbox = SqliteEventOutbox(
        tmp_path / "replay_default_off.sqlite",
        clock=lambda: NOW,
        tracked_initial_result_delay=timedelta(0),
    )
    frame_ids = []
    refs_by_frame = {}
    for index in range(3):
        part, ctx, cred, refs, _ = _indexed_tracked_frame(
            index, base_credential=credential, base_context=context
        )
        await outbox.enqueue_tracked_parts(
            cred,
            ctx,
            (part,),
            expected_seal=refs,
            expires_at=NOW + timedelta(seconds=90),
            max_pending=16,
            max_bytes=1_000_000,
        )
        frame_id = part["framePartition"]["frameId"]
        frame_ids.append(frame_id)
        refs_by_frame[frame_id] = refs

    calls: list[tuple[str, str]] = []

    def backend(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path.endswith("/process"):
            pytest.fail("/process must NOT be called when request_tracked_frame_progress is False")
        if request.url.path == "/api/v1/integrations/ai/tracked-parts":
            return _admitted_raw_response(request, context)
        for frame_id, refs in refs_by_frame.items():
            if request.url.path == _result_path(credential, frame_id):
                return httpx.Response(
                    200, json={"kind": "ADMITTED_TRACKED_FRAME", **refs.model_dump(by_alias=True)}
                )
        pytest.fail(f"Unexpected request path: {request.url.path}")

    async with BackendClient(
        "https://backend.example", "synthetic-service", transport=httpx.MockTransport(backend)
    ) as client:
        dispatcher = OutboxDispatcher(
            outbox,
            client,
            generation_credential=credential,
            tracked_batch_limit=16,
        )
        await dispatcher.drain_once(limit=16)

    assert calls == [
        ("POST", "/api/v1/integrations/ai/tracked-parts"),
        ("POST", "/api/v1/integrations/ai/tracked-parts"),
        ("POST", "/api/v1/integrations/ai/tracked-parts"),
        ("GET", _result_path(credential, frame_ids[0])),
        ("GET", _result_path(credential, frame_ids[1])),
        ("GET", _result_path(credential, frame_ids[2])),
    ]
    assert not await outbox.has_pending_tracked_frame(credential)
