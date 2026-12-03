import asyncio
import copy
import json
import sqlite3
from datetime import timedelta
from pathlib import Path

import httpx
import pytest
from test_tracked_frame_request_progress import NOW, frame_parts
from test_tracked_transport import packet

from smartsite_ai.core.canonical_hash import compute_canonical_payload_hash
from smartsite_ai.domain.tracked_frame_result import TrackedFrameReferences, TrackedFrameResult
from smartsite_ai.domain.tracked_raw_receipt import TrackedRawReceipt
from smartsite_ai.integrations.backend_client import BackendClient
from smartsite_ai.integrations.outbox import OutboxDispatcher, SqliteEventOutbox


def _receipt_for(part: dict, context) -> TrackedRawReceipt:
    digest = compute_canonical_payload_hash(part)
    return TrackedRawReceipt.model_validate(
        {
            "kind": "RAW_STORED",
            "eventId": part["eventId"].lower(),
            "payloadHash": digest,
            "bindingHash": context.binding_hash(digest),
        }
    )


def _seal_for(references: TrackedFrameReferences) -> TrackedFrameResult:
    return TrackedFrameResult.model_validate(
        {
            "kind": "ADMITTED_TRACKED_FRAME",
            **references.model_dump(by_alias=True, mode="json"),
        }
    )


def _deliver_response(receipt: TrackedRawReceipt, frame_payload: dict) -> dict:
    return {
        "schemaVersion": "1.0.0",
        "kind": "TRACKED_PART_DELIVERED",
        "receipt": receipt.model_dump(by_alias=True, mode="json"),
        "frame": frame_payload,
    }


def _pending_count_and_head_count(db_path: Path) -> tuple[int, int]:
    with sqlite3.connect(db_path) as connection:
        pending = connection.execute(
            "SELECT count(*) FROM tracked_frame_pending WHERE raw_stored = 0"
        ).fetchone()[0]
        heads = connection.execute("SELECT count(*) FROM tracked_frame_head").fetchone()[0]
    return pending, heads


@pytest.mark.anyio
async def test_combined_multipart_pending_then_sealed_commits_head_only_on_final_seal(tmp_path):
    parts, context, credential, refs = frame_parts()
    db_path = tmp_path / "multipart.sqlite"
    outbox = SqliteEventOutbox(db_path, clock=lambda: NOW)
    await outbox.enqueue_tracked_parts(
        credential,
        context,
        parts,
        expected_seal=refs,
        expires_at=NOW + timedelta(seconds=30),
        max_pending=4,
        max_bytes=1_048_576,
    )
    seal = _seal_for(refs).model_dump(by_alias=True, mode="json")
    calls: list[tuple[str, int]] = []
    part1_pre_seal_state: tuple[int, int] | None = None

    def backend(request: httpx.Request) -> httpx.Response:
        nonlocal part1_pre_seal_state
        assert request.url.path == "/api/v1/integrations/ai/tracked-parts/deliver"
        event = json.loads(request.content)["event"]
        part_index = event["framePartition"]["partIndex"]
        calls.append((request.url.path, part_index))
        receipt = _receipt_for(event, context)
        if part_index == 0:
            return httpx.Response(
                200,
                json=_deliver_response(
                    receipt,
                    {"status": "PENDING", "reason": "PENDING_PARTS"},
                ),
            )
        part1_pre_seal_state = _pending_count_and_head_count(db_path)
        return httpx.Response(
            200,
            json=_deliver_response(receipt, {"status": "SEALED", "result": seal}),
        )

    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=httpx.MockTransport(backend),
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

    assert calls == [
        ("/api/v1/integrations/ai/tracked-parts/deliver", 0),
        ("/api/v1/integrations/ai/tracked-parts/deliver", 1),
    ]
    # After part 0 (PENDING), part 1 saw the frame still unpromoted (raw_stored=0) and zero heads.
    assert part1_pre_seal_state == (1, 0)
    assert not await outbox.has_pending_tracked_frame(credential)
    assert not await outbox.ready_tracked_parts(credential, limit=4)

    reopened = SqliteEventOutbox(db_path, clock=lambda: NOW)
    assert not await reopened.has_pending_tracked_frame(credential)
    head = await reopened.read_tracked_predecessor(refs.scope_sha256, refs.sequence_number)
    assert head is not None
    assert head.sequence_number == refs.sequence_number
    assert head.subject_references() == refs.subject_references()


@pytest.mark.anyio
async def test_combined_multipart_all_pending_promotes_raw_and_reconciles(
    tmp_path,
):
    parts, context, credential, refs = frame_parts()
    frame_id = parts[0]["framePartition"]["frameId"]
    clock_now = NOW
    db_path = tmp_path / "multipart_pending.sqlite"
    outbox = SqliteEventOutbox(
        db_path,
        clock=lambda: clock_now,
        tracked_initial_result_delay=timedelta(0),
    )
    await outbox.enqueue_tracked_parts(
        credential,
        context,
        parts,
        expected_seal=refs,
        expires_at=NOW + timedelta(seconds=30),
        max_pending=4,
        max_bytes=1_048_576,
    )
    admit_result = False
    paths: list[str] = []

    def backend(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path == "/api/v1/integrations/ai/tracked-parts/deliver":
            event = json.loads(request.content)["event"]
            part_index = event["framePartition"]["partIndex"]
            reason = "PENDING_PARTS" if part_index == 0 else "EARLIER_PENDING"
            return httpx.Response(
                200,
                json=_deliver_response(
                    _receipt_for(event, context),
                    {"status": "PENDING", "reason": reason},
                ),
            )
        if request.url.path.endswith(f"/tracked-frames/{frame_id}/process"):
            return httpx.Response(
                200,
                json={"kind": "SEALED" if admit_result else "PENDING_PREDECESSOR"},
            )
        if request.url.path.endswith(f"/tracked-frames/{frame_id}/result"):
            if not admit_result:
                return httpx.Response(404)
            return httpx.Response(
                200,
                json=_seal_for(refs).model_dump(by_alias=True, mode="json"),
            )
        pytest.fail(f"Unexpected request path: {request.url.path}")

    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=httpx.MockTransport(backend),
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

        assert not await outbox.ready_tracked_parts(credential, limit=4)
        assert len(paths) == len(parts), (
            "Combined PENDING must not trigger immediate duplicate checks"
        )
        assert await outbox.has_pending_tracked_frame(credential)
        assert await outbox.read_tracked_predecessor(refs.scope_sha256, refs.sequence_number) is (
            None
        )

        admit_result = True
        clock_now = NOW + timedelta(milliseconds=300)
        await dispatcher.drain_once()

    deliver_calls = [p for p in paths if p.endswith("/tracked-parts/deliver")]
    assert len(deliver_calls) == 2
    assert not await outbox.has_pending_tracked_frame(credential)
    head = await outbox.read_tracked_predecessor(refs.scope_sha256, refs.sequence_number)
    assert head is not None
    assert head.subject_references() == refs.subject_references()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "mismatch",
    ["wrong-scope", "wrong-sequence", "wrong-subject-event", "wrong-retired"],
)
async def test_confirm_tracked_parts_stored_wrong_seal_rolls_back_preserving_pending_and_no_head(
    tmp_path,
    mismatch,
):
    parts, context, credential, refs = frame_parts()
    frame_id = parts[0]["framePartition"]["frameId"]
    db_path = tmp_path / "rollback.sqlite"
    outbox = SqliteEventOutbox(db_path, clock=lambda: NOW)
    await outbox.enqueue_tracked_parts(
        credential,
        context,
        parts,
        expected_seal=refs,
        expires_at=NOW + timedelta(seconds=30),
        max_pending=4,
        max_bytes=1_048_576,
    )
    receipts = tuple(_receipt_for(part, context) for part in parts)
    raw_seal = _seal_for(refs).model_dump(by_alias=True, mode="json")
    wrong_payload = copy.deepcopy(raw_seal)
    if mismatch == "wrong-scope":
        wrong_payload["scopeSha256"] = "f" * 64
    elif mismatch == "wrong-sequence":
        wrong_payload["sequenceNumber"] = "999"
    elif mismatch == "wrong-subject-event":
        wrong_payload["subjects"][0]["eventId"] = "99999999-9999-4999-8999-999999999998"
    else:
        wrong_payload["retiredSegmentIds"] = ["99999999-9999-4999-8999-999999999999"]
    wrong_seal = TrackedFrameResult.model_validate(wrong_payload)

    with pytest.raises(ValueError):
        await outbox.confirm_tracked_parts_stored(credential, frame_id, receipts, result=wrong_seal)

    reopened = SqliteEventOutbox(db_path, clock=lambda: NOW)
    assert await reopened.has_pending_tracked_frame(credential)
    ready = await reopened.ready_tracked_parts(credential, limit=4)
    assert len(ready) == 1 and ready[0][0] == frame_id
    assert await reopened.read_tracked_predecessor(refs.scope_sha256, refs.sequence_number) is None

    # The uncorrupted pending row remains recoverable once the genuine matched seal arrives.
    valid_seal = TrackedFrameResult.model_validate(raw_seal)
    assert await reopened.confirm_tracked_parts_stored(
        credential, frame_id, receipts, result=valid_seal
    )
    assert not await reopened.has_pending_tracked_frame(credential)
    head = await reopened.read_tracked_predecessor(refs.scope_sha256, refs.sequence_number)
    assert head is not None
    assert head.subject_references() == refs.subject_references()


@pytest.mark.anyio
async def test_confirm_tracked_parts_stored_rejects_non_result_object_without_mutating_outbox(
    tmp_path,
):
    event, context, credential, _, _, _ = packet()
    frame_id = event["framePartition"]["frameId"]
    refs = TrackedFrameReferences.model_validate(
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
    outbox = SqliteEventOutbox(tmp_path / "non_result.sqlite", clock=lambda: NOW)
    await outbox.enqueue_tracked_parts(
        credential,
        context,
        (event,),
        expected_seal=refs,
        expires_at=NOW + timedelta(seconds=30),
        max_pending=4,
        max_bytes=1_048_576,
    )
    receipt = _receipt_for(event, context)

    with pytest.raises(TypeError):
        await outbox.confirm_tracked_parts_stored(
            credential,
            frame_id,
            (receipt,),
            result=refs,  # type: ignore[arg-type]
        )

    assert len(await outbox.ready_tracked_parts(credential, limit=4)) == 1
    assert await outbox.read_tracked_predecessor(refs.scope_sha256, refs.sequence_number) is None


@pytest.mark.anyio
@pytest.mark.parametrize("scope_field", ["camera_id", "worker_generation_id", "stream_session_id"])
async def test_scoped_references_and_confirm_cannot_access_other_camera_generation_or_session(
    tmp_path,
    scope_field,
):
    parts, context, credential, refs = frame_parts()
    frame_id = parts[0]["framePartition"]["frameId"]
    outbox = SqliteEventOutbox(tmp_path / "scoped.sqlite", clock=lambda: NOW)
    await outbox.enqueue_tracked_parts(
        credential,
        context,
        parts,
        expected_seal=refs,
        expires_at=NOW + timedelta(seconds=30),
        max_pending=4,
        max_bytes=1_048_576,
    )
    foreign_credential = credential.model_copy(
        update={scope_field: "99999999-9999-4999-8999-999999999991"}
    )
    receipts = tuple(_receipt_for(part, context) for part in parts)
    valid_seal = _seal_for(refs)

    assert not await outbox.ready_tracked_delivery_items(foreign_credential, limit=4)
    assert (
        await outbox.confirm_tracked_parts_stored(
            foreign_credential, frame_id, receipts, result=valid_seal
        )
        is False
    )

    items = await outbox.ready_tracked_delivery_items(credential, limit=4)
    assert len(items) == 1 and items[0].references == refs
    ready = await outbox.ready_tracked_parts(credential, limit=4)
    assert len(ready) == 1 and ready[0][0] == frame_id
    assert await outbox.read_tracked_predecessor(refs.scope_sha256, refs.sequence_number) is None


@pytest.mark.anyio
async def test_head_does_not_regress_on_late_valid_seal_and_wakes_predecessor_waiter(tmp_path):
    base_event, context, credential, _, _, _ = packet()
    scope = "c" * 64

    def make_single_part(index: int):
        part = copy.deepcopy(base_event)
        part["eventId"] = f"00000000-0000-4000-8000-000000002{index:03x}"
        part["framePartition"]["frameId"] = f"00000000-0000-4000-8000-000000001{index:03x}"
        part["framePartition"]["sequenceNumber"] = str(index)
        part["continuity"]["subjects"][0]["segmentId"] = (
            f"00000000-0000-4000-8000-000000003{index:03x}"
        )
        refs = TrackedFrameReferences.model_validate(
            {
                "scopeSha256": scope,
                "sequenceNumber": str(index),
                "subjects": [
                    {
                        "segmentId": part["continuity"]["subjects"][0]["segmentId"],
                        "eventId": part["eventId"],
                        "personObservationIndex": 0,
                    }
                ],
                "retiredSegmentIds": [],
            }
        )
        return part, part["framePartition"]["frameId"], refs, _receipt_for(part, context)

    part1, frame_id1, refs1, receipt1 = make_single_part(1)
    part2, frame_id2, refs2, receipt2 = make_single_part(2)
    db_path = tmp_path / "no_regress.sqlite"
    outbox = SqliteEventOutbox(db_path, clock=lambda: NOW)
    for part, refs in ((part1, refs1), (part2, refs2)):
        await outbox.enqueue_tracked_parts(
            credential,
            context,
            (part,),
            expected_seal=refs,
            expires_at=NOW + timedelta(seconds=30),
            max_pending=4,
            max_bytes=1_048_576,
        )

    waiter = asyncio.create_task(
        outbox.await_tracked_predecessor(scope, "2", poll_interval_seconds=5.0, before_retry=None)
    )
    await asyncio.sleep(0)

    seal2 = _seal_for(refs2)
    assert await outbox.confirm_tracked_parts_stored(
        credential, frame_id2, (receipt2,), result=seal2
    )
    awaited = await asyncio.wait_for(waiter, timeout=1.0)
    assert awaited == seal2

    seal1 = _seal_for(refs1)
    assert await outbox.confirm_tracked_parts_stored(
        credential, frame_id1, (receipt1,), result=seal1
    )
    assert not await outbox.has_pending_tracked_frame(credential)

    reopened = SqliteEventOutbox(db_path, clock=lambda: NOW)
    head2 = await reopened.read_tracked_predecessor(scope, "2")
    assert head2 is not None
    assert head2.sequence_number == "2"
    assert head2.subject_references() == refs2.subject_references()
    assert await reopened.read_tracked_predecessor(scope, "1") is None


@pytest.mark.anyio
@pytest.mark.parametrize(
    "first,second,raises",
    [
        ("SEALED", "SEALED", None),
        ("SEALED", "PENDING", ValueError),
        ("PENDING", "REVIEW_ONLY", RuntimeError),
    ],
)
async def test_multipart_status_progression_never_accepts_a_regressed_seal(
    tmp_path, first, second, raises
):
    parts, context, credential, refs = frame_parts()
    outbox = SqliteEventOutbox(tmp_path / "progression.sqlite", clock=lambda: NOW)
    await outbox.enqueue_tracked_parts(
        credential,
        context,
        parts,
        expected_seal=refs,
        expires_at=NOW + timedelta(seconds=30),
        max_pending=4,
        max_bytes=1_048_576,
    )

    def backend(request):
        event = json.loads(request.content)["event"]
        status = first if event["framePartition"]["partIndex"] == 0 else second
        frame = {"status": status}
        if status == "SEALED":
            frame["result"] = _seal_for(refs).model_dump(by_alias=True, mode="json")
        else:
            frame["reason"] = "PENDING_PARTS" if status == "PENDING" else "SOURCE_REVIEW_ONLY"
        return httpx.Response(200, json=_deliver_response(_receipt_for(event, context), frame))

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
        if raises:
            with pytest.raises(raises):
                await dispatcher.drain_once()
        else:
            await dispatcher.drain_once()
    head = await outbox.read_tracked_predecessor(refs.scope_sha256, refs.sequence_number)
    assert (head is None) == (raises is not None)
    assert await outbox.has_pending_tracked_frame(credential) == (raises is not None)


@pytest.mark.anyio
async def test_expiry_after_scoped_snapshot_does_not_fall_back_to_legacy_transport(tmp_path):
    parts, context, credential, refs = frame_parts()
    clock_now = NOW

    class ExpiringOutbox(SqliteEventOutbox):
        async def ready_tracked_delivery_items(self, credential, *, limit):
            nonlocal clock_now
            items = await super().ready_tracked_delivery_items(credential, limit=limit)
            clock_now = NOW + timedelta(seconds=31)
            return items

    outbox = ExpiringOutbox(tmp_path / "expiry.sqlite", clock=lambda: clock_now)
    await outbox.enqueue_tracked_parts(
        credential,
        context,
        parts,
        expected_seal=refs,
        expires_at=NOW + timedelta(seconds=30),
        max_pending=4,
        max_bytes=1_048_576,
    )

    def backend(request):
        pytest.fail("An expired snapshot must not reach either transport")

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
        assert await dispatcher.drain_tracked_once(limit=4) == 0
    assert await outbox.read_tracked_predecessor(refs.scope_sha256, refs.sequence_number) is None
