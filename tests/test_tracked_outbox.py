import copy
import json
from datetime import UTC, datetime, timedelta
from uuid import UUID

import httpx
import pytest
from test_tracked_transport import packet

from smartsite_ai.core.canonical_hash import compute_canonical_payload_hash
from smartsite_ai.domain.tracked_frame_result import TrackedFrameReferences
from smartsite_ai.domain.tracked_observations import TrackedObservationEvent
from smartsite_ai.domain.tracked_raw_receipt import TrackedRawReceipt
from smartsite_ai.integrations.backend_client import BackendClient
from smartsite_ai.integrations.outbox import (
    OutboxConflict,
    OutboxDispatcher,
    SqliteEventOutbox,
    TrackedOutboxCapacityReached,
)

NOW = datetime(2026, 11, 17, tzinfo=UTC)


def frame_parts():
    event, context, credential, *_ = packet()
    first = copy.deepcopy(event)
    first["framePartition"]["partCount"] = 2
    second = copy.deepcopy(first)
    second["eventId"] = "00000000-0000-4000-8000-000000000099"
    second["framePartition"]["partIndex"] = 1
    second["observations"][0]["trackId"] = 1
    second["observations"][1]["trackId"] = 1
    second["continuity"]["subjects"][0]["segmentId"] = "00000000-0000-4000-8000-000000000098"
    refs = TrackedFrameReferences.model_validate(
        {
            "scopeSha256": "b" * 64,
            "sequenceNumber": first["framePartition"]["sequenceNumber"],
            "subjects": [
                {
                    "segmentId": item["continuity"]["subjects"][0]["segmentId"],
                    "eventId": item["eventId"],
                    "personObservationIndex": 0,
                }
                for item in (first, second)
            ],
            "retiredSegmentIds": [],
        }
    )
    return (first, second), context, credential, refs


async def enqueue(outbox, parts=None, refs=None, **options):
    defaults, context, credential, expected = frame_parts()
    await outbox.enqueue_tracked_parts(
        credential,
        context,
        defaults if parts is None else parts,
        expected_seal=expected if refs is None else refs,
        expires_at=NOW + timedelta(seconds=30),
        max_pending=2,
        max_bytes=options.get("max_bytes", 100_000),
    )


@pytest.mark.anyio
@pytest.mark.parametrize("expires_while_connecting", [False, True])
async def test_expired_frame_deadline_never_stages_a_pending_row(
    tmp_path, monkeypatch, expires_while_connecting
):
    deadline = NOW + timedelta(seconds=30)
    now = NOW if expires_while_connecting else deadline
    outbox = SqliteEventOutbox(tmp_path / "expiry.sqlite", clock=lambda: now)
    await outbox.initialize()
    if expires_while_connecting:
        connect = outbox._connect

        def connect_after_deadline():
            nonlocal now
            connection = connect()
            now = deadline
            return connection

        monkeypatch.setattr(outbox, "_connect", connect_after_deadline)

    with pytest.raises(TimeoutError, match="Tracked frame lookup deadline has expired"):
        await enqueue(outbox)
    _, _, credential, _ = frame_parts()
    assert not await outbox.has_pending_tracked_frame(credential)


@pytest.mark.anyio
async def test_delivery_exposes_an_immediately_admitted_frame_before_next_tick(tmp_path):
    _, context, credential, refs = frame_parts()
    outbox = SqliteEventOutbox(tmp_path / "outbox.sqlite", clock=lambda: NOW)
    await enqueue(outbox)
    methods = []

    def backend(request):
        methods.append(request.method)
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
        await dispatcher.drain_once()
        assert methods == ["POST", "POST", "GET"]
        head = await outbox.read_tracked_predecessor(refs.scope_sha256, refs.sequence_number)
        assert head is not None
        assert head.subject_references() == refs.subject_references()
        assert not await outbox.has_pending_tracked_frame(credential)

        await dispatcher.drain_once()
        assert methods == ["POST", "POST", "GET"]


@pytest.mark.anyio
async def test_tracked_outbox_restart_atomic_retry_and_admitted_head(tmp_path):
    now = NOW
    parts, context, credential, refs = frame_parts()
    path = tmp_path / "outbox.sqlite"
    outbox = SqliteEventOutbox(path, clock=lambda: now)
    await enqueue(outbox)
    await enqueue(outbox)
    reopened = SqliteEventOutbox(path, clock=lambda: now)
    ((frame_id, wires),) = await reopened.ready_tracked_parts(credential, limit=2)
    assert [json.loads(w)["event"] for w in wires] == list(parts)
    assert all(credential.secret.get_secret_value().encode() not in w for w in wires)
    assert not await reopened.ready()
    assert await reopened.read_tracked_predecessor(refs.scope_sha256, refs.sequence_number) is None
    other = credential.model_copy(update={"stream_session_id": parts[1]["eventId"]})
    assert not await reopened.ready_tracked_parts(other, limit=2)
    posted = []
    fail_second = True
    pending = True

    def backend(request):
        nonlocal fail_second
        if request.method == "POST":
            posted.append(request.content)
            if fail_second and request.content == wires[1]:
                fail_second = False
                return httpx.Response(503)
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
        assert request.method == "GET"
        if pending:
            return httpx.Response(404)
        return httpx.Response(
            200, json={"kind": "ADMITTED_TRACKED_FRAME", **refs.model_dump(by_alias=True)}
        )

    async with BackendClient(
        "https://backend.example", "synthetic-service", transport=httpx.MockTransport(backend)
    ) as client:
        dispatcher = OutboxDispatcher(reopened, client, generation_credential=credential)
        with pytest.raises(httpx.HTTPStatusError):
            await dispatcher.drain_tracked_once(limit=2)
        assert await reopened.ready_tracked_parts(credential, limit=2) == ((frame_id, wires),)
        assert await dispatcher.drain_tracked_once(limit=2) == 1
        assert posted == [*wires, *wires]
        assert not await reopened.ready_tracked_parts(credential, limit=2)
        assert (
            await reopened.read_tracked_predecessor(refs.scope_sha256, refs.sequence_number) is None
        )
        assert await reopened.reconcile_tracked_frames(client, credential, limit=2) == 0
        pending = False
        # Immediate re-check inside last_checked cooldown must skip re-polling 404 rows.
        assert await reopened.reconcile_tracked_frames(client, credential, limit=2) == 0
        now = NOW + timedelta(seconds=1)
        assert await reopened.reconcile_tracked_frames(client, credential, limit=2) == 1
    final = SqliteEventOutbox(path, clock=lambda: now)
    head = await final.read_tracked_predecessor(refs.scope_sha256, refs.sequence_number)
    assert head.subject_references() == refs.subject_references()
    assert not await final.has_pending_tracked_frame(credential)
    assert await final.read_tracked_predecessor(refs.scope_sha256, "99") is None


@pytest.mark.anyio
@pytest.mark.parametrize(
    "case",
    [
        "orphan",
        "different-profile",
        "different-captured-at",
        "different-dimensions",
        "different-camera",
        "duplicate-track",
        "duplicate-segment",
        "duplicate-retirement",
        "active-retirement",
        "duplicate-predecessor",
        "unknown-version",
        "wrong-session",
        "size",
    ],
)
async def test_invalid_parts_never_leave_partial_durable_work(tmp_path, case):
    parts, _, credential, _ = frame_parts()
    first, second = parts
    if case == "orphan":
        second["observations"][1]["trackId"] = 99
    elif case == "different-profile":
        second["continuity"]["profileSha256"] = "c" * 64
    elif case == "different-captured-at":
        second["capturedAt"] = "2026-11-01T00:00:01.000Z"
    elif case == "different-dimensions":
        second["frameDimensions"]["width"] = 640
    elif case == "different-camera":
        second["cameraExternalId"] = "another-camera"
    elif case == "duplicate-track":
        for item in second["observations"]:
            item["trackId"] = 0
    elif case == "duplicate-segment":
        second["continuity"]["subjects"][0]["segmentId"] = first["continuity"]["subjects"][0][
            "segmentId"
        ]
    elif case in {"duplicate-retirement", "active-retirement"}:
        retirement = {"segmentId": "00000000-0000-4000-8000-000000000088", "reason": "LOST_TRACK"}
        first["continuity"]["retiredSegments"] = [retirement]
        if case == "duplicate-retirement":
            second["continuity"]["retiredSegments"] = [{**retirement, "reason": "RECONNECT"}]
        else:
            retirement["segmentId"] = second["continuity"]["subjects"][0]["segmentId"]
    elif case == "duplicate-predecessor":
        for item in parts:
            item["continuity"]["subjects"][0]["link"] = {
                "kind": "CONTINUE",
                "previousEventId": "00000000-0000-4000-8000-000000000077",
                "previousPersonObservationIndex": 0,
            }
    elif case == "unknown-version":
        second["schemaVersion"] = "1.8.0"
    elif case == "wrong-session":
        second["streamSessionId"] = "00000000-0000-4000-8000-000000000077"
    outbox = SqliteEventOutbox(tmp_path / "outbox.sqlite", clock=lambda: NOW)
    with pytest.raises(ValueError):
        await enqueue(outbox, parts, max_bytes=1 if case == "size" else 100_000)
    assert not await outbox.ready_tracked_parts(credential, limit=2)
    assert not await outbox.has_pending_tracked_frame(credential)


@pytest.mark.anyio
async def test_same_frame_changed_bytes_conflict_without_overwriting(tmp_path):
    parts, _, credential, _ = frame_parts()
    outbox = SqliteEventOutbox(tmp_path / "outbox.sqlite", clock=lambda: NOW)
    await enqueue(outbox)
    before = await outbox.ready_tracked_parts(credential, limit=2)
    parts[1]["observations"][1]["status"] = "PRESENT"
    with pytest.raises(OutboxConflict):
        await enqueue(outbox, parts)
    assert await outbox.ready_tracked_parts(credential, limit=2) == before


@pytest.mark.anyio
async def test_receipt_binding_and_duplicate_receipts_never_promote_raw(tmp_path):
    _, context, credential, refs = frame_parts()
    outbox = SqliteEventOutbox(tmp_path / "outbox.sqlite", clock=lambda: NOW)
    await enqueue(outbox)
    ((frame_id, wires),) = await outbox.ready_tracked_parts(credential, limit=2)
    receipts = []
    for wire in wires:
        event = json.loads(wire)["event"]
        digest = compute_canonical_payload_hash(event)
        receipts.append(
            TrackedRawReceipt(
                kind="RAW_STORED",
                eventId=event["eventId"],
                payloadHash=digest,
                bindingHash=context.binding_hash(digest),
            )
        )
    wrong = receipts[1].model_copy(update={"binding_hash": "f" * 64})
    for invalid in ((receipts[0],), (receipts[0], receipts[0]), (receipts[0], wrong)):
        with pytest.raises(ValueError):
            await outbox.confirm_tracked_parts_stored(credential, frame_id, invalid)
        assert await outbox.ready_tracked_parts(credential, limit=2) == ((frame_id, wires),)
        assert (
            await outbox.read_tracked_predecessor(refs.scope_sha256, refs.sequence_number) is None
        )


@pytest.mark.anyio
async def test_expired_frame_remains_unresolved_without_becoming_a_predecessor(tmp_path):
    _, _, credential, refs = frame_parts()
    now = NOW
    outbox = SqliteEventOutbox(tmp_path / "outbox.sqlite", clock=lambda: now)
    await enqueue(outbox)
    assert await outbox.tracked_pending_remaining_seconds(credential) == 30
    now += timedelta(seconds=31)
    assert not await outbox.ready_tracked_parts(credential, limit=2)
    assert await outbox.has_pending_tracked_frame(credential)
    assert await outbox.tracked_pending_remaining_seconds(credential) == -1
    assert await outbox.read_tracked_predecessor(refs.scope_sha256, refs.sequence_number) is None


@pytest.mark.anyio
async def test_capacity_is_atomic_for_competing_connections(tmp_path):
    import asyncio

    parts, context, credential, refs = frame_parts()
    path = tmp_path / "outbox.sqlite"
    left = SqliteEventOutbox(path, clock=lambda: NOW)
    right = SqliteEventOutbox(path, clock=lambda: NOW)
    other = copy.deepcopy(parts)
    for part in other:
        part["framePartition"]["frameId"] = "00000000-0000-4000-8000-000000000066"

    async def stage(box, frame):
        await box.enqueue_tracked_parts(
            credential,
            context,
            frame,
            expected_seal=refs,
            expires_at=NOW + timedelta(seconds=30),
            max_pending=1,
            max_bytes=100_000,
        )

    outcomes = await asyncio.gather(stage(left, parts), stage(right, other), return_exceptions=True)
    assert sum(item is None for item in outcomes) == 1
    assert sum(isinstance(item, TrackedOutboxCapacityReached) for item in outcomes) == 1
    assert len(await left.ready_tracked_parts(credential, limit=2)) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("many", [False, True])
async def test_tracked_subtype_cannot_enter_the_legacy_outbox(tmp_path, many):
    event, *_ = packet()
    tracked = TrackedObservationEvent.model_validate(event)
    outbox = SqliteEventOutbox(tmp_path / "outbox.sqlite", clock=lambda: NOW)
    with pytest.raises(ValueError):
        if many:
            await outbox.enqueue_many((tracked,))
        else:
            await outbox.enqueue(tracked)
    assert not await outbox.ready()


@pytest.mark.anyio
async def test_large_subject_repeated_context_uses_first_original_person(tmp_path):
    parts, _, credential, refs = frame_parts()
    first, second = parts
    # Canonical packing repeats PERSON for disjoint region groups of a large subject.
    second["observations"] = copy.deepcopy(first["observations"][:1])
    second["continuity"]["subjects"] = copy.deepcopy(first["continuity"]["subjects"])
    refs = TrackedFrameReferences.model_validate(
        {
            **refs.model_dump(by_alias=True),
            "subjects": [refs.model_dump(by_alias=True)["subjects"][0]],
        }
    )
    outbox = SqliteEventOutbox(tmp_path / "outbox.sqlite", clock=lambda: NOW)
    await enqueue(outbox, parts, refs)
    assert len(await outbox.ready_tracked_parts(credential, limit=2)) == 1


@pytest.mark.anyio
async def test_uppercase_original_ids_keep_bytes_and_match_lowercase_backend_receipts(tmp_path):
    event, context, credential, *_ = packet()
    event["eventId"] = "AAAAAAAA-AAAA-4AAA-8AAA-AAAAAAAAAAAA"
    event["framePartition"]["frameId"] = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
    session = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
    context = context.model_copy(update={"stream_session_id": session})
    credential = credential.model_copy(update={"stream_session_id": session})
    event["streamSessionId"] = session.upper()
    refs = TrackedFrameReferences.model_validate(
        {
            "scopeSha256": "a" * 64,
            "sequenceNumber": "0",
            "retiredSegmentIds": [],
            "subjects": [
                {
                    "segmentId": event["continuity"]["subjects"][0]["segmentId"],
                    "eventId": event["eventId"].lower(),
                    "personObservationIndex": 0,
                }
            ],
        }
    )
    outbox = SqliteEventOutbox(tmp_path / "uppercase.sqlite", clock=lambda: NOW)
    await outbox.enqueue_tracked_parts(
        credential,
        context,
        (event,),
        expected_seal=refs,
        expires_at=NOW + timedelta(seconds=30),
        max_pending=1,
        max_bytes=100_000,
    )
    ((frame_id, (wire,)),) = await outbox.ready_tracked_parts(credential, limit=1)
    assert frame_id == event["framePartition"]["frameId"].lower()
    assert json.loads(wire)["event"] == event

    def backend(request):
        assert request.content == wire
        digest = compute_canonical_payload_hash(event)
        return httpx.Response(
            200,
            json={
                "kind": "RAW_STORED",
                "eventId": event["eventId"].lower(),
                "payloadHash": digest,
                "bindingHash": context.binding_hash(digest),
            },
        )

    async with BackendClient(
        "https://backend.example", "synthetic-service", transport=httpx.MockTransport(backend)
    ) as client:
        dispatcher = OutboxDispatcher(outbox, client, generation_credential=credential)
        assert await dispatcher.drain_tracked_once(limit=1) == 1
    assert not await outbox.ready_tracked_parts(credential, limit=1)
    assert await outbox.read_tracked_predecessor(refs.scope_sha256, "0") is None


@pytest.mark.anyio
async def test_case_variant_part_ids_are_one_identity_not_two_durable_events(tmp_path):
    parts, context, credential, _ = frame_parts()
    for part, event_id in zip(
        parts,
        ("AAAAAAAA-AAAA-4AAA-8AAA-AAAAAAAAAAAA", "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"),
        strict=True,
    ):
        part["eventId"] = event_id
        part["observations"] = []
        part["continuity"]["subjects"] = []
        part["continuity"]["coverage"] = {"status": "INCOMPLETE", "reason": "INFERENCE_ERROR"}
    outbox = SqliteEventOutbox(tmp_path / "duplicate.sqlite", clock=lambda: NOW)
    with pytest.raises(ValueError, match="original frame"):
        await outbox.enqueue_tracked_parts(
            credential,
            context,
            parts,
            expected_seal=None,
            expires_at=NOW + timedelta(seconds=30),
            max_pending=1,
            max_bytes=100_000,
        )
    assert not await outbox.has_pending_tracked_frame(credential)


def _indexed_tracked_frame(
    index: int, *, base_credential=None, base_context=None, scope_sha256: str = "b" * 64
):
    event, context, credential, *_ = packet()
    if base_context is not None:
        context = base_context
        event["streamSessionId"] = context.stream_session_id
    if base_credential is not None:
        credential = base_credential
    part = copy.deepcopy(event)
    part["eventId"] = f"00000000-0000-4000-8000-000000002{index:03x}"
    part["framePartition"]["frameId"] = f"00000000-0000-4000-8000-000000001{index:03x}"
    part["framePartition"]["partCount"] = 1
    part["framePartition"]["partIndex"] = 0
    part["framePartition"]["sequenceNumber"] = str(index)
    part["continuity"]["subjects"][0]["segmentId"] = f"00000000-0000-4000-8000-000000003{index:03x}"
    refs = TrackedFrameReferences.model_validate(
        {
            "scopeSha256": scope_sha256,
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
    envelope = {
        "schemaVersion": "1.0.0",
        "event": part,
        "context": context.model_dump(by_alias=True),
    }
    wire = json.dumps(envelope, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    return part, context, credential, refs, wire


async def _enqueue_many(outbox, count: int, *, expires_at: datetime, credential=None, context=None):
    staged = []
    for index in range(count):
        part, ctx, cred, refs, _ = _indexed_tracked_frame(
            index, base_credential=credential, base_context=context
        )
        await outbox.enqueue_tracked_parts(
            cred,
            ctx,
            (part,),
            expected_seal=refs,
            expires_at=expires_at,
            max_pending=max(count, 16),
            max_bytes=1_000_000,
        )
        raw_pairs = await outbox.ready_tracked_parts(cred, limit=count)
        expected_wire = next(
            wire_bytes[0]
            for frame_id, wire_bytes in raw_pairs
            if frame_id == part["framePartition"]["frameId"]
        )
        staged.append((part, ctx, cred, refs, expected_wire))
    return staged


@pytest.mark.anyio
async def test_tracked_result_poll_respects_last_checked_cooldown_across_enqueue_wakes(tmp_path):
    # First isolate last_checked filtering with a single pending frame woken 10x inside < 0.5s.
    now = NOW
    single_outbox = SqliteEventOutbox(tmp_path / "single.sqlite", clock=lambda: now)
    part0, ctx0, cred0, refs0, _ = _indexed_tracked_frame(0)
    await single_outbox.enqueue_tracked_parts(
        cred0,
        ctx0,
        (part0,),
        expected_seal=refs0,
        expires_at=NOW + timedelta(seconds=60),
        max_pending=16,
        max_bytes=1_000_000,
    )
    single_gets: list[datetime] = []
    single_admit = False

    def single_backend(request):
        if request.method == "POST":
            event = json.loads(request.content)["event"]
            digest = compute_canonical_payload_hash(event)
            return httpx.Response(
                200,
                json={
                    "kind": "RAW_STORED",
                    "eventId": event["eventId"],
                    "payloadHash": digest,
                    "bindingHash": ctx0.binding_hash(digest),
                },
            )
        single_gets.append(now)
        if not single_admit:
            return httpx.Response(404)
        return httpx.Response(
            200, json={"kind": "ADMITTED_TRACKED_FRAME", **refs0.model_dump(by_alias=True)}
        )

    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=httpx.MockTransport(single_backend),
    ) as client:
        single_disp = OutboxDispatcher(
            single_outbox, client, generation_credential=cred0, tracked_batch_limit=16
        )
        for tick in range(10):
            now = NOW + timedelta(milliseconds=20 * tick)
            await single_disp.drain_once(limit=16)
        assert single_gets == [NOW]

        # Backward clock jump safety: SQLite threshold still recovers even before cooldown expires.
        now = NOW - timedelta(seconds=5)
        assert (
            len(
                single_outbox._ready_tracked_frames_sync(
                    (cred0.camera_id, cred0.worker_generation_id, cred0.stream_session_id),
                    now.timestamp(),
                    16,
                )
            )
            == 1
        )

        now = NOW + timedelta(milliseconds=260)
        single_admit = True
        await single_disp.drain_once(limit=16)
    assert len(single_gets) == 2
    assert not await single_outbox.has_pending_tracked_frame(cred0)

    # Next simulate a 16-frame 20fps enqueue/wake burst across 0..0.95s while results return 404.
    now = NOW
    outbox = SqliteEventOutbox(tmp_path / "storm.sqlite", clock=lambda: now)
    staged = await _enqueue_many(outbox, 16, expires_at=NOW + timedelta(seconds=60))
    credential = staged[0][2]
    refs_by_frame = {part["framePartition"]["frameId"]: refs for part, _, _, refs, _ in staged}
    context = staged[0][1]
    events_by_id = {part["eventId"]: part for part, *_ in staged}

    admit = False
    get_timestamps: list[tuple[datetime, str]] = []
    post_count = 0

    def backend(request):
        nonlocal post_count
        if request.method == "POST":
            post_count += 1
            event = json.loads(request.content)["event"]
            assert event["eventId"] in events_by_id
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
        frame_id = request.url.path.split("/")[-2]
        get_timestamps.append((now, frame_id))
        if not admit:
            return httpx.Response(404)
        refs = refs_by_frame[frame_id]
        return httpx.Response(
            200,
            json={"kind": "ADMITTED_TRACKED_FRAME", **refs.model_dump(by_alias=True)},
        )

    async with BackendClient(
        "https://backend.example", "synthetic-service", transport=httpx.MockTransport(backend)
    ) as client:
        dispatcher = OutboxDispatcher(
            outbox, client, generation_credential=credential, tracked_batch_limit=16
        )
        # Simulate 20fps enqueue/wake ticks across the first 0.95s while results return 404.
        for tick in range(20):
            now = NOW + timedelta(milliseconds=50 * tick)
            await dispatcher.drain_once(limit=16)

        assert post_count == 16
        assert len(get_timestamps) <= 8
        polled_counts_in_first_second = {}
        for _, frame_id in get_timestamps:
            polled_counts_in_first_second[frame_id] = (
                polled_counts_in_first_second.get(frame_id, 0) + 1
            )
        assert all(count == 1 for count in polled_counts_in_first_second.values())

        # Once cooldown expires and Backend admits results, subsequent ticks clear all 16.
        admit = True
        for sec in (1, 2, 3):
            now = NOW + timedelta(seconds=sec, milliseconds=50)
            await dispatcher.drain_once(limit=16)

    assert not await outbox.has_pending_tracked_frame(credential)


@pytest.mark.anyio
async def test_tracked_result_poll_rate_is_capped_per_source_and_preserves_other_sources(tmp_path):
    now = NOW
    outbox = SqliteEventOutbox(tmp_path / "budget.sqlite", clock=lambda: now)
    staged_a = await _enqueue_many(outbox, 16, expires_at=NOW + timedelta(seconds=60))
    cred_a = staged_a[0][2]
    ctx_a = staged_a[0][1]
    refs_a = {part["framePartition"]["frameId"]: refs for part, _, _, refs, _ in staged_a}

    ctx_b = ctx_a.model_copy(
        update={
            "worker_generation_id": "44444444-4444-4444-8444-444444444444",
            "stream_session_id": "55555555-5555-4555-8555-555555555555",
        }
    )
    cred_b = cred_a.model_copy(
        update={
            "worker_generation_id": ctx_b.worker_generation_id,
            "stream_session_id": ctx_b.stream_session_id,
        }
    )
    part_b, _, _, refs_b, _ = _indexed_tracked_frame(
        99, base_credential=cred_b, base_context=ctx_b, scope_sha256="c" * 64
    )
    await outbox.enqueue_tracked_parts(
        cred_b,
        ctx_b,
        (part_b,),
        expected_seal=refs_b,
        expires_at=NOW + timedelta(seconds=60),
        max_pending=16,
        max_bytes=1_000_000,
    )

    gets_by_source: dict[str, list[datetime]] = {
        cred_a.worker_generation_id: [],
        cred_b.worker_generation_id: [],
    }
    admit = False

    def backend(request):
        if request.method == "POST":
            envelope = json.loads(request.content)
            event = envelope["event"]
            ctx = (
                ctx_a
                if envelope["context"]["workerGenerationId"] == cred_a.worker_generation_id
                else ctx_b
            )
            digest = compute_canonical_payload_hash(event)
            return httpx.Response(
                200,
                json={
                    "kind": "RAW_STORED",
                    "eventId": event["eventId"],
                    "payloadHash": digest,
                    "bindingHash": ctx.binding_hash(digest),
                },
            )
        segments = request.url.path.split("/")
        gen_id = segments[segments.index("generations") + 1]
        frame_id = segments[-2]
        gets_by_source[gen_id].append(now)
        if not admit:
            return httpx.Response(404)
        refs = refs_a[frame_id] if gen_id == cred_a.worker_generation_id else refs_b
        return httpx.Response(
            200,
            json={"kind": "ADMITTED_TRACKED_FRAME", **refs.model_dump(by_alias=True)},
        )

    async with BackendClient(
        "https://backend.example", "synthetic-service", transport=httpx.MockTransport(backend)
    ) as client:
        disp_a = OutboxDispatcher(
            outbox, client, generation_credential=cred_a, tracked_batch_limit=16
        )
        disp_b = OutboxDispatcher(
            outbox, client, generation_credential=cred_b, tracked_batch_limit=16
        )
        await disp_a.drain_tracked_once(limit=16)
        await disp_b.drain_tracked_once(limit=16)

        # Even repeated reconcile calls in the same 1s window never exceed 8 GETs/sec for source A.
        for ms in (0, 200, 400, 600):
            now = NOW + timedelta(milliseconds=ms)
            await outbox.reconcile_tracked_frames(client, cred_a, limit=16)
        assert len(gets_by_source[cred_a.worker_generation_id]) <= 8

        # Source B still has its own independent per-source budget inside the same second.
        await outbox.reconcile_tracked_frames(client, cred_b, limit=16)
        assert len(gets_by_source[cred_b.worker_generation_id]) == 1

        # Advancing across seconds drains all remaining frames of source A within <= 8/sec/window.
        admit = True
        for sec in (1, 2, 3):
            now = NOW + timedelta(seconds=sec, milliseconds=50)
            await disp_a.drain_once(limit=16)
            await disp_b.drain_once(limit=16)

    for ts_index, ts in enumerate(gets_by_source[cred_a.worker_generation_id]):
        window_count = sum(
            1
            for other in gets_by_source[cred_a.worker_generation_id][ts_index:]
            if (other - ts).total_seconds() < 1.0
        )
        assert window_count <= 8

    assert not await outbox.has_pending_tracked_frame(cred_a)
    assert not await outbox.has_pending_tracked_frame(cred_b)
    head = await outbox.read_tracked_predecessor("b" * 64, "15")
    assert head is not None


@pytest.mark.anyio
async def test_tracked_delivery_honors_429_retry_after_headers_and_preserves_bytes_and_session(
    tmp_path,
):
    now = NOW
    db_path = tmp_path / "retry_after.sqlite"
    outbox = SqliteEventOutbox(db_path, clock=lambda: now)
    part0, context, credential, refs0, wire0 = _indexed_tracked_frame(0)
    await outbox.claim_worker_session(
        UUID(credential.camera_id),
        UUID(credential.worker_generation_id),
        UUID(credential.stream_session_id),
    )
    await outbox.enqueue_tracked_parts(
        credential,
        context,
        (part0,),
        expected_seal=refs0,
        expires_at=NOW + timedelta(seconds=60),
        max_pending=4,
        max_bytes=100_000,
    )
    ((_, (stored_wire0,)),) = await outbox.ready_tracked_parts(credential, limit=1)

    requests: list[tuple[str, bytes]] = []
    mode = "429_post_seconds"

    def backend(request):
        requests.append((request.method, bytes(request.content)))
        if mode == "429_post_seconds":
            return httpx.Response(429, headers={"Retry-After": "5"})
        if request.method == "POST":
            assert request.content == stored_wire0 or request.content == stored_wire1
            envelope = json.loads(request.content)
            event = envelope["event"]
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
        if mode == "429_get_http_date":
            date_header = (now + timedelta(seconds=4)).strftime("%a, %d %b %Y %H:%M:%S GMT")
            return httpx.Response(429, headers={"Retry-After": date_header})
        if mode == "429_get_invalid":
            return httpx.Response(429, headers={"Retry-After": "not-a-delay"})
        if mode == "429_get_clamped":
            return httpx.Response(429, headers={"Retry-After": "999"})
        frame_id = request.url.path.split("/")[-2]
        refs = refs0 if frame_id == part0["framePartition"]["frameId"] else refs1
        return httpx.Response(
            200, json={"kind": "ADMITTED_TRACKED_FRAME", **refs.model_dump(by_alias=True)}
        )

    async with BackendClient(
        "https://backend.example", "synthetic-service", transport=httpx.MockTransport(backend)
    ) as client:
        dispatcher = OutboxDispatcher(
            outbox,
            client,
            retry_base=timedelta(seconds=2),
            retry_max=timedelta(seconds=10),
            generation_credential=credential,
            tracked_batch_limit=4,
        )
        # 1. Numeric Retry-After: 5 on POST pauses tracked cycle strictly for [0, 5).
        await dispatcher.drain_once(limit=4)
        assert len(requests) == 1
        for sec in (1, 3, 4):
            now = NOW + timedelta(seconds=sec)
            await dispatcher.drain_once(limit=4)
        assert len(requests) == 1

        now = NOW + timedelta(seconds=5)
        # After cooldown ends, switch to 429 HTTP-date on GET -> POST raw bytes still exact!
        mode = "429_get_http_date"
        await dispatcher.drain_once(limit=4)
        assert requests[-2] == ("POST", stored_wire0)
        assert requests[-1][0] == "GET"
        count_after_http_date = len(requests)

        now = NOW + timedelta(seconds=8, milliseconds=900)
        await dispatcher.drain_once(limit=4)
        assert len(requests) == count_after_http_date

        # Enqueue second frame for recovery test; invalid Retry-After falls back to retry_base=2s.
        part1, _, _, refs1, _ = _indexed_tracked_frame(1)
        await outbox.enqueue_tracked_parts(
            credential,
            context,
            (part1,),
            expected_seal=refs1,
            expires_at=NOW + timedelta(seconds=60),
            max_pending=4,
            max_bytes=100_000,
        )
        ready_map = dict(await outbox.ready_tracked_parts(credential, limit=4))
        stored_wire1 = ready_map[part1["framePartition"]["frameId"]][0]

        now = NOW + timedelta(seconds=9)
        mode = "429_get_invalid"
        await dispatcher.drain_once(limit=4)
        assert requests[-1][0] == "GET"
        count_after_invalid = len(requests)

        now = NOW + timedelta(seconds=10, milliseconds=900)
        await dispatcher.drain_once(limit=4)
        assert len(requests) == count_after_invalid

        # Huge Retry-After=999 clamps to retry_max=10s.
        now = NOW + timedelta(seconds=11)
        mode = "429_get_clamped"
        await dispatcher.drain_once(limit=4)
        count_after_clamped = len(requests)

        now = NOW + timedelta(seconds=20, milliseconds=900)
        await dispatcher.drain_once(limit=4)
        assert len(requests) == count_after_clamped

        # Once cooldown passes and backend succeeds, both frames complete with preserved session.
        now = NOW + timedelta(seconds=21)
        mode = "admit"
        await dispatcher.drain_once(limit=4)

    assert not await outbox.has_pending_tracked_frame(credential)
    with outbox._connect() as connection:
        claims = connection.execute(
            "SELECT generation_id, session_id, camera_id FROM worker_session_claim"
        ).fetchall()
    assert len(claims) == 1
    assert tuple(claims[0]) == (
        credential.worker_generation_id,
        credential.stream_session_id,
        credential.camera_id,
    )


@pytest.mark.anyio
async def test_tracked_delivery_sustains_8fps_within_8_get_per_second_budget(tmp_path):
    now = NOW
    outbox = SqliteEventOutbox(tmp_path / "sustained_8fps.sqlite", clock=lambda: now)
    sample_part, context, credential, _, _ = _indexed_tracked_frame(0)
    await outbox.claim_worker_session(
        UUID(credential.camera_id),
        UUID(credential.worker_generation_id),
        UUID(credential.stream_session_id),
    )

    refs_by_frame = {}
    post_times: list[datetime] = []
    get_times: list[datetime] = []

    def backend(request):
        if request.method == "POST":
            post_times.append(now)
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
        get_times.append(now)
        frame_id = request.url.path.split("/")[-2]
        refs = refs_by_frame[frame_id]
        return httpx.Response(
            200, json={"kind": "ADMITTED_TRACKED_FRAME", **refs.model_dump(by_alias=True)}
        )

    async with BackendClient(
        "https://backend.example", "synthetic-service", transport=httpx.MockTransport(backend)
    ) as client:
        dispatcher = OutboxDispatcher(
            outbox, client, generation_credential=credential, tracked_batch_limit=16
        )
        # Steady 8 analysis fps over 3 seconds (125ms step => 24 frames, 480 POST/min <= 600/min).
        for idx in range(24):
            now = NOW + timedelta(milliseconds=125 * idx)
            part, _, _, refs, _ = _indexed_tracked_frame(
                idx, base_credential=credential, base_context=context
            )
            refs_by_frame[part["framePartition"]["frameId"]] = refs
            await outbox.enqueue_tracked_parts(
                credential,
                context,
                (part,),
                expected_seal=refs,
                expires_at=now + timedelta(seconds=30),
                max_pending=16,
                max_bytes=1_000_000,
            )
            await dispatcher.drain_once(limit=16)

        now = NOW + timedelta(seconds=4)
        await dispatcher.drain_once(limit=16)

    assert len(post_times) == 24
    assert len(get_times) == 24
    for bucket in (post_times, get_times):
        for i, ts in enumerate(bucket):
            assert sum(1 for other in bucket[i:] if (other - ts).total_seconds() < 1.0) <= 8
    assert not await outbox.has_pending_tracked_frame(credential)
    head = await outbox.read_tracked_predecessor("b" * 64, "23")
    assert head is not None
    assert head.sequence_number == "23"


@pytest.mark.anyio
async def test_tracked_initial_result_delay_constructor_validation(tmp_path):
    default_outbox = SqliteEventOutbox(tmp_path / "default.sqlite")
    assert default_outbox is not None

    zero_delay = SqliteEventOutbox(
        tmp_path / "zero.sqlite", tracked_initial_result_delay=timedelta(0)
    )
    assert zero_delay is not None

    boundary_delay = SqliteEventOutbox(
        tmp_path / "boundary.sqlite", tracked_initial_result_delay=timedelta(milliseconds=250)
    )
    assert boundary_delay is not None

    with pytest.raises(ValueError):
        SqliteEventOutbox(
            tmp_path / "neg.sqlite", tracked_initial_result_delay=timedelta(milliseconds=-1)
        )

    with pytest.raises(ValueError):
        SqliteEventOutbox(
            tmp_path / "gt_default_poll.sqlite",
            tracked_initial_result_delay=timedelta(milliseconds=251),
        )

    with pytest.raises(ValueError):
        SqliteEventOutbox(
            tmp_path / "gt_custom_poll.sqlite",
            tracked_result_poll_interval=timedelta(milliseconds=100),
            tracked_initial_result_delay=timedelta(milliseconds=101),
        )

    for invalid in (True, False, 0, 0.1, "0.1", None):
        with pytest.raises((TypeError, ValueError)):
            SqliteEventOutbox(tmp_path / "bad_type.sqlite", tracked_initial_result_delay=invalid)  # type: ignore[arg-type]


@pytest.mark.anyio
async def test_tracked_initial_delay_defers_first_get_keeps_404_cooldown_and_dup_confirm(
    tmp_path,
):
    now = NOW
    parts, context, credential, refs = frame_parts()
    frame_id = parts[0]["framePartition"]["frameId"]
    outbox = SqliteEventOutbox(
        tmp_path / "initial_delay.sqlite",
        clock=lambda: now,
        tracked_initial_result_delay=timedelta(milliseconds=100),
    )
    await enqueue(outbox, parts, refs)

    methods: list[tuple[datetime, str]] = []
    receipts: list[TrackedRawReceipt] = []
    admit = False

    def backend(request):
        methods.append((now, request.method))
        if request.method == "POST":
            event = json.loads(request.content)["event"]
            digest = compute_canonical_payload_hash(event)
            payload = {
                "kind": "RAW_STORED",
                "eventId": event["eventId"],
                "payloadHash": digest,
                "bindingHash": context.binding_hash(digest),
            }
            receipts.append(TrackedRawReceipt.model_validate(payload))
            return httpx.Response(200, json=payload)
        if not admit:
            return httpx.Response(404)
        return httpx.Response(
            200, json={"kind": "ADMITTED_TRACKED_FRAME", **refs.model_dump(by_alias=True)}
        )

    async with BackendClient(
        "https://backend.example", "synthetic-service", transport=httpx.MockTransport(backend)
    ) as client:
        dispatcher = OutboxDispatcher(
            outbox, client, generation_credential=credential, tracked_batch_limit=4
        )
        await dispatcher.drain_once(limit=4)
        assert methods == [(NOW, "POST"), (NOW, "POST")]
        assert len(receipts) == 2
        assert await outbox.has_pending_tracked_frame(credential)
        assert (
            await outbox.read_tracked_predecessor(refs.scope_sha256, refs.sequence_number) is None
        )

        now = NOW + timedelta(milliseconds=50)
        await dispatcher.drain_once(limit=4)
        assert [ts for ts, method in methods if method == "GET"] == []

        # Duplicate raw confirmation before first lookup must not postpone the 100ms schedule.
        now = NOW + timedelta(milliseconds=60)
        await outbox.confirm_tracked_parts_stored(credential, frame_id, tuple(receipts))

        now = NOW + timedelta(milliseconds=99)
        await dispatcher.drain_once(limit=4)
        assert [ts for ts, method in methods if method == "GET"] == []

        # Eligible at exactly +100ms; real 404 retains pending state and starts 250ms cooldown.
        now = NOW + timedelta(milliseconds=100)
        await dispatcher.drain_once(limit=4)
        assert [ts for ts, method in methods if method == "GET"] == [
            NOW + timedelta(milliseconds=100)
        ]
        assert await outbox.has_pending_tracked_frame(credential)
        assert (
            await outbox.read_tracked_predecessor(refs.scope_sha256, refs.sequence_number) is None
        )

        # Duplicate confirmation after a real 404 must not reset or alter the 250ms cooldown.
        now = NOW + timedelta(milliseconds=150)
        await outbox.confirm_tracked_parts_stored(credential, frame_id, tuple(receipts))

        now = NOW + timedelta(milliseconds=250)
        await dispatcher.drain_once(limit=4)
        now = NOW + timedelta(milliseconds=349)
        await dispatcher.drain_once(limit=4)
        assert [ts for ts, method in methods if method == "GET"] == [
            NOW + timedelta(milliseconds=100)
        ]

        # At 100ms + 250ms = 350ms, second lookup executes and seals the frame.
        admit = True
        now = NOW + timedelta(milliseconds=350)
        await dispatcher.drain_once(limit=4)

    assert [ts for ts, method in methods if method == "GET"] == [
        NOW + timedelta(milliseconds=100),
        NOW + timedelta(milliseconds=350),
    ]
    head = await outbox.read_tracked_predecessor(refs.scope_sha256, refs.sequence_number)
    assert head is not None
    assert head.subject_references() == refs.subject_references()
    assert not await outbox.has_pending_tracked_frame(credential)


@pytest.mark.anyio
async def test_tracked_initial_delay_keeps_8_get_cap_reference_rows_and_rollback(
    tmp_path,
):
    # 1. Per-source 8 GET/sec cap holds with 100ms initial delay across burst traffic.
    now = NOW
    outbox = SqliteEventOutbox(
        tmp_path / "budget_delay.sqlite",
        clock=lambda: now,
        tracked_initial_result_delay=timedelta(milliseconds=100),
    )
    staged = await _enqueue_many(outbox, 16, expires_at=NOW + timedelta(seconds=60))
    credential = staged[0][2]
    context = staged[0][1]
    refs_by_frame = {part["framePartition"]["frameId"]: refs for part, _, _, refs, _ in staged}

    admit = False
    get_timestamps: list[datetime] = []
    post_count = 0

    def backend(request):
        nonlocal post_count
        if request.method == "POST":
            post_count += 1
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
        get_timestamps.append(now)
        if not admit:
            return httpx.Response(404)
        frame_id = request.url.path.split("/")[-2]
        refs = refs_by_frame[frame_id]
        return httpx.Response(
            200, json={"kind": "ADMITTED_TRACKED_FRAME", **refs.model_dump(by_alias=True)}
        )

    async with BackendClient(
        "https://backend.example", "synthetic-service", transport=httpx.MockTransport(backend)
    ) as client:
        dispatcher = OutboxDispatcher(
            outbox, client, generation_credential=credential, tracked_batch_limit=16
        )
        await dispatcher.drain_once(limit=16)
        assert post_count == 16
        assert get_timestamps == []

        now = NOW + timedelta(milliseconds=99)
        await dispatcher.drain_once(limit=16)
        assert get_timestamps == []

        for ms in (100, 200, 400, 600):
            now = NOW + timedelta(milliseconds=ms)
            await outbox.reconcile_tracked_frames(client, credential, limit=16)
        assert len(get_timestamps) == 8

        admit = True
        for sec in (1, 2, 3):
            now = NOW + timedelta(seconds=sec, milliseconds=100)
            await dispatcher.drain_once(limit=16)

    for idx, ts in enumerate(get_timestamps):
        assert sum(1 for other in get_timestamps[idx:] if (other - ts).total_seconds() < 1.0) <= 8
    assert not await outbox.has_pending_tracked_frame(credential)

    # 2. Direct reference-only rows (delivery_json IS NULL) poll immediately without delay.
    now = NOW
    ref_outbox = SqliteEventOutbox(
        tmp_path / "reference_only.sqlite",
        clock=lambda: now,
        tracked_initial_result_delay=timedelta(milliseconds=100),
    )
    part_ref, _, cred_ref, refs_ref, _ = _indexed_tracked_frame(50)
    await ref_outbox._stage_tracked(
        cred_ref,
        part_ref["framePartition"]["frameId"],
        refs_ref.model_dump_json(by_alias=True),
        expires_at=NOW + timedelta(seconds=60),
        max_pending=4,
    )
    ref_gets: list[datetime] = []

    def ref_backend(request):
        assert request.method == "GET"
        ref_gets.append(now)
        return httpx.Response(
            200, json={"kind": "ADMITTED_TRACKED_FRAME", **refs_ref.model_dump(by_alias=True)}
        )

    async with BackendClient(
        "https://backend.example", "synthetic-service", transport=httpx.MockTransport(ref_backend)
    ) as ref_client:
        assert await ref_outbox.reconcile_tracked_frames(ref_client, cred_ref, limit=4) == 1
    assert ref_gets == [NOW]
    assert not await ref_outbox.has_pending_tracked_frame(cred_ref)

    # 3. Backward clock rollback recovers deferred initial lookup immediately without getting stuck.
    now = NOW
    rollback_outbox = SqliteEventOutbox(
        tmp_path / "rollback.sqlite",
        clock=lambda: now,
        tracked_initial_result_delay=timedelta(milliseconds=100),
    )
    part_rb, ctx_rb, cred_rb, refs_rb, _ = _indexed_tracked_frame(51)
    await rollback_outbox.enqueue_tracked_parts(
        cred_rb,
        ctx_rb,
        (part_rb,),
        expected_seal=refs_rb,
        expires_at=NOW + timedelta(seconds=60),
        max_pending=4,
        max_bytes=100_000,
    )
    rb_gets: list[datetime] = []

    def rollback_backend(request):
        if request.method == "POST":
            event = json.loads(request.content)["event"]
            digest = compute_canonical_payload_hash(event)
            return httpx.Response(
                200,
                json={
                    "kind": "RAW_STORED",
                    "eventId": event["eventId"],
                    "payloadHash": digest,
                    "bindingHash": ctx_rb.binding_hash(digest),
                },
            )
        rb_gets.append(now)
        return httpx.Response(
            200, json={"kind": "ADMITTED_TRACKED_FRAME", **refs_rb.model_dump(by_alias=True)}
        )

    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=httpx.MockTransport(rollback_backend),
    ) as rb_client:
        rb_disp = OutboxDispatcher(
            rollback_outbox, rb_client, generation_credential=cred_rb, tracked_batch_limit=4
        )
        await rb_disp.drain_once(limit=4)
        assert rb_gets == []

        now = NOW - timedelta(seconds=5)
        await rb_disp.drain_once(limit=4)
        assert rb_gets == [NOW - timedelta(seconds=5)]
    assert not await rollback_outbox.has_pending_tracked_frame(cred_rb)
