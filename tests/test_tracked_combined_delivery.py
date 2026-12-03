import copy
import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from test_tracked_transport import packet

from smartsite_ai.config import Settings
from smartsite_ai.domain.tracked_frame_result import TrackedFrameReferences
from smartsite_ai.integrations.backend_client import BackendClient
from smartsite_ai.integrations.outbox import (
    OutboxDeliveryBlocked,
    OutboxDispatcher,
    SqliteEventOutbox,
)


def response_packet(status="SEALED"):
    event, context, credential, _, wire, receipt = packet()
    references = TrackedFrameReferences.model_validate(
        {
            "scopeSha256": "a" * 64,
            "sequenceNumber": event["framePartition"]["sequenceNumber"],
            "subjects": [
                {
                    "segmentId": event["continuity"]["subjects"][0]["segmentId"],
                    "eventId": event["eventId"].lower(),
                    "personObservationIndex": 0,
                }
            ],
            "retiredSegmentIds": [],
        }
    )
    frame = {"status": status}
    if status == "SEALED":
        frame["result"] = {
            "kind": "ADMITTED_TRACKED_FRAME",
            **references.model_dump(by_alias=True, mode="json"),
        }
    else:
        frame["reason"] = "SOURCE_GAP" if status == "PENDING" else "SOURCE_REVIEW_ONLY"
    response = {
        "schemaVersion": "1.0.0",
        "kind": "TRACKED_PART_DELIVERED",
        "receipt": receipt,
        "frame": frame,
    }
    return credential, wire, references, response


@pytest.mark.anyio
@pytest.mark.parametrize("status", ["SEALED", "PENDING", "REVIEW_ONLY"])
async def test_combined_delivery_uses_one_request_and_keeps_outcomes_distinct(status):
    credential, wire, references, response = response_packet(status)
    requests = []

    def backend(request):
        requests.append(request)
        assert request.method == "POST"
        assert request.url.path == "/api/v1/integrations/ai/tracked-parts/deliver"
        assert request.content == wire
        assert request.headers["x-worker-generation-secret"] == credential.secret.get_secret_value()
        return httpx.Response(200, json=response)

    async with BackendClient(
        "https://backend.example", "synthetic-service", transport=httpx.MockTransport(backend)
    ) as client:
        delivered = await client.deliver_tracked_part(credential, wire, references=references)
    assert len(requests) == 1
    assert delivered.receipt.event_id == response["receipt"]["eventId"]
    assert delivered.frame.status == status
    if status == "SEALED":
        assert delivered.frame.result.scope_sha256 == references.scope_sha256
    else:
        assert not hasattr(delivered.frame, "result")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "case",
    [
        "wrong-receipt",
        "wrong-scope",
        "wrong-sequence",
        "wrong-person",
        "unknown-field",
        "mixed-status",
        "duplicate-key",
        "redirect",
    ],
)
async def test_combined_delivery_rejects_mismatched_or_ambiguous_result(case):
    credential, wire, references, original = response_packet()
    response = copy.deepcopy(original)
    if case == "wrong-receipt":
        response["receipt"]["bindingHash"] = "0" * 64
    elif case == "wrong-scope":
        response["frame"]["result"]["scopeSha256"] = "0" * 64
    elif case == "wrong-sequence":
        response["frame"]["result"]["sequenceNumber"] = "999"
    elif case == "wrong-person":
        response["frame"]["result"]["subjects"][0]["personObservationIndex"] = 9
    elif case == "unknown-field":
        response["trusted"] = True
    elif case == "mixed-status":
        response["frame"]["status"] = "REVIEW_ONLY"
        response["frame"]["reason"] = "SOURCE_REVIEW_ONLY"
    body = json.dumps(response).encode()
    if case == "duplicate-key":
        body = body.replace(b'"status": "SEALED"', b'"status": "SEALED", "status": "PENDING"')

    def backend(request):
        return httpx.Response(
            302 if case == "redirect" else 200,
            content=body,
            headers={"content-type": "application/json", "location": "https://other.invalid"},
        )

    async with BackendClient(
        "https://backend.example", "synthetic-service", transport=httpx.MockTransport(backend)
    ) as client:
        with pytest.raises(ValueError):
            await client.deliver_tracked_part(credential, wire, references=references)


@pytest.mark.anyio
async def test_combined_dispatch_persists_matched_seal_without_process_or_result_roundtrip(
    tmp_path,
):
    credential, _, references, response = response_packet()
    event, context, *_ = packet()
    outbox = SqliteEventOutbox(tmp_path / "outbox.sqlite")
    await outbox.enqueue_tracked_parts(
        credential,
        context,
        (event,),
        expected_seal=references,
        expires_at=datetime.now(UTC) + timedelta(seconds=30),
        max_pending=4,
        max_bytes=1_048_576,
    )
    calls = []

    def backend(request):
        calls.append(request.url.path)
        assert request.url.path.endswith("/tracked-parts/deliver")
        return httpx.Response(200, json=response)

    async with BackendClient(
        "https://backend.example", "synthetic-service", transport=httpx.MockTransport(backend)
    ) as client:
        dispatcher = OutboxDispatcher(
            outbox,
            client,
            generation_credential=credential,
            tracked_batch_limit=4,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        await dispatcher.drain_once()
    assert len(calls) == 1
    assert not await outbox.has_pending_tracked_frame(credential)
    head = await outbox.read_tracked_predecessor(
        references.scope_sha256, references.sequence_number
    )
    assert head is not None and head.subject_references() == references.subject_references()


def test_combined_delivery_runtime_option_is_disabled_by_default_and_explicit(monkeypatch):
    monkeypatch.delenv("SMARTSITE_AI_TRACKED_FRAME_COMBINED_DELIVERY", raising=False)
    assert Settings(_env_file=None).tracked_frame_combined_delivery is False
    monkeypatch.setenv("SMARTSITE_AI_TRACKED_FRAME_COMBINED_DELIVERY", "true")
    assert Settings(_env_file=None).tracked_frame_combined_delivery is True


@pytest.mark.anyio
@pytest.mark.parametrize("failure", ["lost-response", "503", "bad-seal"])
async def test_combined_delivery_retry_keeps_original_bytes_and_no_premature_head(
    tmp_path, failure
):
    credential, _, references, response = response_packet()
    event, context, *_ = packet()
    outbox = SqliteEventOutbox(tmp_path / "retry.sqlite")
    await outbox.enqueue_tracked_parts(
        credential,
        context,
        (event,),
        expected_seal=references,
        expires_at=datetime.now(UTC) + timedelta(seconds=30),
        max_pending=4,
        max_bytes=1_048_576,
    )
    requests = []

    def backend(request):
        requests.append(request)
        assert request.url.path.endswith("/tracked-parts/deliver")
        if len(requests) == 1:
            if failure == "lost-response":
                raise httpx.ReadTimeout("synthetic dropped response", request=request)
            if failure == "503":
                return httpx.Response(503)
            wrong = copy.deepcopy(response)
            wrong["frame"]["result"]["scopeSha256"] = "0" * 64
            return httpx.Response(200, json=wrong)
        return httpx.Response(200, json=response)

    async with BackendClient(
        "https://backend.example", "synthetic-service", transport=httpx.MockTransport(backend)
    ) as client:
        dispatcher = OutboxDispatcher(
            outbox,
            client,
            generation_credential=credential,
            tracked_batch_limit=4,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        if failure == "bad-seal":
            with pytest.raises(ValueError):
                await dispatcher.drain_once()
        else:
            await dispatcher.drain_once()
        assert await outbox.has_pending_tracked_frame(credential)
        assert (
            await outbox.read_tracked_predecessor(
                references.scope_sha256, references.sequence_number
            )
            is None
        )
        await dispatcher.drain_once()
    assert len(requests) == 2 and requests[0].content == requests[1].content
    reopened = SqliteEventOutbox(tmp_path / "retry.sqlite")
    assert not await reopened.has_pending_tracked_frame(credential)
    assert (
        await reopened.read_tracked_predecessor(references.scope_sha256, references.sequence_number)
        is not None
    )


@pytest.mark.anyio
async def test_combined_review_only_stops_without_seal_or_busy_polling(tmp_path):
    credential, _, references, response = response_packet("REVIEW_ONLY")
    event, context, *_ = packet()
    outbox = SqliteEventOutbox(tmp_path / "review.sqlite")
    await outbox.enqueue_tracked_parts(
        credential,
        context,
        (event,),
        expected_seal=references,
        expires_at=datetime.now(UTC) + timedelta(seconds=30),
        max_pending=4,
        max_bytes=1_048_576,
    )
    calls = []

    def backend(request):
        calls.append(request.url.path)
        return httpx.Response(200, json=response)

    async with BackendClient(
        "https://backend.example", "synthetic-service", transport=httpx.MockTransport(backend)
    ) as client:
        dispatcher = OutboxDispatcher(
            outbox,
            client,
            generation_credential=credential,
            tracked_batch_limit=4,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        with pytest.raises(OutboxDeliveryBlocked):
            await dispatcher.drain_once()
    assert len(calls) == 1
    assert await outbox.has_pending_tracked_frame(credential)
    assert (
        await outbox.read_tracked_predecessor(references.scope_sha256, references.sequence_number)
        is None
    )
