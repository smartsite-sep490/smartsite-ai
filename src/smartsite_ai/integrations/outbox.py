"""Crash-tolerant SQLite outbox for Backend observation delivery."""

from __future__ import annotations

import asyncio
import json
import math
import sqlite3
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from enum import StrEnum
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx

from smartsite_ai.core.canonical_hash import compute_canonical_payload_hash
from smartsite_ai.domain.event_delivery_context import EventDeliveryContext
from smartsite_ai.domain.observations import TechnicalObservationEvent, validate_uuid_str
from smartsite_ai.domain.tracked_frame_result import TrackedFrameReferences, TrackedFrameResult
from smartsite_ai.domain.tracked_observations import validate_tracked_wire_event
from smartsite_ai.domain.tracked_raw_receipt import TrackedRawReceipt
from smartsite_ai.integrations.backend_client import (
    BackendClient,
    BoundDeliveryCredentialUnavailable,
    TrackedFrameRecoveryRequired,
)
from smartsite_ai.integrations.worker_generation import WorkerGenerationCredential


class OutboxState(StrEnum):
    PENDING = "PENDING"
    DELIVERED = "DELIVERED"
    TERMINAL = "TERMINAL"


class OutboxEnqueueOutcome(StrEnum):
    ENQUEUED = "ENQUEUED"
    IDEMPOTENT = "IDEMPOTENT"


class OutboxConflict(ValueError):
    """One event ID was reused with different canonical event content."""


class TrackedOutboxCapacityReached(OutboxConflict):
    """All tracked frame slots for this source are awaiting delivery or confirmation."""


class OutboxDeliveryBlocked(RuntimeError):
    """Delivery cannot proceed until an operator fixes Backend integration."""


@dataclass(frozen=True, slots=True)
class PendingOutboxEvent:
    event: TechnicalObservationEvent
    payload_hash: str
    attempt_count: int
    delivery_context: EventDeliveryContext | None = None


@dataclass(frozen=True, slots=True)
class TrackedDeliveryItem:
    frame_id: str
    parts: tuple[bytes, ...]
    references: TrackedFrameReferences | None
    expires_at: datetime


@dataclass(frozen=True, slots=True)
class OutboxCounts:
    pending: int
    delivered: int
    terminal: int


def _utc_now() -> datetime:
    return datetime.now(UTC)


DEFAULT_TRACKED_RESULT_POLL_INTERVAL_SECONDS = 0.25
DEFAULT_TRACKED_RESULT_MAX_QUERIES_PER_SECOND = 8
TRACKED_RESULT_RATE_WINDOW_SECONDS = 1.0


def _require_aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("outbox clock must return a timezone-aware datetime")
    return value.astimezone(UTC)


def _parse_retry_after_seconds(
    headers: httpx.Headers,
    *,
    now: float,
    default_seconds: float,
    max_seconds: float,
) -> float:
    """Parse HTTP Retry-After delta-seconds or HTTP-date, clamped cleanly to max_seconds."""
    raw = headers.get("retry-after")
    if raw is None:
        return min(default_seconds, max_seconds)
    raw = raw.strip()
    if not raw:
        return min(default_seconds, max_seconds)
    try:
        delay = float(raw)
    except ValueError:
        try:
            target = parsedate_to_datetime(raw)
        except (TypeError, ValueError, OverflowError):
            return min(default_seconds, max_seconds)
        if target.tzinfo is None:
            target = target.replace(tzinfo=UTC)
        delta = target.astimezone(UTC).timestamp() - now
        return min(max(0.0, delta), max_seconds)
    if not math.isfinite(delay) or delay < 0:
        return min(default_seconds, max_seconds)
    return min(delay, max_seconds)


class SqliteEventOutbox:
    """Persist events before delivery and retain their terminal outcome.

    SQLite operations run in a worker thread and are serialized by an asyncio
    lock. A successful Backend response may be followed by a process crash
    before ``mark_delivered`` commits; the event then remains pending and is
    safely retried with the same event ID.
    """

    def __init__(
        self,
        path: Path,
        *,
        clock: Callable[[], datetime] = _utc_now,
        tracked_result_poll_interval: timedelta = timedelta(
            seconds=DEFAULT_TRACKED_RESULT_POLL_INTERVAL_SECONDS
        ),
        tracked_result_max_queries_per_second: int = DEFAULT_TRACKED_RESULT_MAX_QUERIES_PER_SECOND,
        tracked_initial_result_delay: timedelta = timedelta(0),
    ) -> None:
        if not path.is_absolute():
            raise ValueError("outbox path must be absolute")
        if path.exists() and path.is_dir():
            raise ValueError("outbox path must identify a SQLite file")
        if not path.parent.is_dir():
            raise ValueError("outbox parent directory must already exist")
        if not isinstance(
            tracked_result_poll_interval, timedelta
        ) or tracked_result_poll_interval <= timedelta(0):
            raise ValueError("tracked_result_poll_interval must be positive")
        if (
            not isinstance(tracked_initial_result_delay, timedelta)
            or tracked_initial_result_delay < timedelta(0)
            or tracked_initial_result_delay > tracked_result_poll_interval
        ):
            raise ValueError("tracked_initial_result_delay must be between zero and poll interval")
        if (
            type(tracked_result_max_queries_per_second) is not int
            or not 1
            <= tracked_result_max_queries_per_second
            <= DEFAULT_TRACKED_RESULT_MAX_QUERIES_PER_SECOND
        ):
            raise ValueError(
                "tracked_result_max_queries_per_second must be between 1 and "
                f"{DEFAULT_TRACKED_RESULT_MAX_QUERIES_PER_SECOND}"
            )
        self._path = path
        self._clock = clock
        self._tracked_result_poll_interval = tracked_result_poll_interval
        self._tracked_initial_result_delay = tracked_initial_result_delay
        self._tracked_result_max_queries_per_second = tracked_result_max_queries_per_second
        self._tracked_result_query_times: dict[tuple[str, str, str], deque[float]] = {}
        self._lock = asyncio.Lock()
        self._tracked_head_changed = asyncio.Event()
        self._initialized = False

    @property
    def path(self) -> Path:
        return self._path

    async def initialize(self) -> None:
        async with self._lock:
            if self._initialized:
                return
            await asyncio.to_thread(self._initialize_sync)
            self._initialized = True

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._path, timeout=5.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        return connection

    def _initialize_sync(self) -> None:
        # Concurrent fresh processes can race while enabling WAL before busy_timeout applies.
        for attempt in range(4):
            try:
                self._initialize_once_sync()
                return
            except sqlite3.OperationalError as error:
                if attempt == 3 or getattr(error, "sqlite_errorcode", None) not in (
                    sqlite3.SQLITE_BUSY,
                    sqlite3.SQLITE_LOCKED,
                ):
                    raise
                time.sleep(0.01 * 2**attempt)

    def _initialize_once_sync(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA synchronous = FULL")
            connection.execute("BEGIN IMMEDIATE")
            create_claims = """CREATE TABLE IF NOT EXISTS worker_session_claim (
                generation_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                camera_id TEXT NOT NULL,
                claimed_at REAL NOT NULL,
                browser_capture INTEGER NOT NULL DEFAULT 0 CHECK(browser_capture IN (0, 1))
            ) STRICT"""
            connection.execute(create_claims)
            if not any(
                row["name"] == "browser_capture"
                for row in connection.execute("PRAGMA table_info(worker_session_claim)")
            ):
                connection.execute(
                    "ALTER TABLE worker_session_claim RENAME TO legacy_worker_session_claim"
                )
                connection.execute(create_claims)
                # Older rows do not record provenance; keep their session single-use.
                connection.execute(
                    """INSERT INTO worker_session_claim
                       (generation_id, session_id, camera_id, claimed_at)
                       SELECT generation_id, session_id, camera_id, claimed_at
                       FROM legacy_worker_session_claim"""
                )
                connection.execute("DROP TABLE legacy_worker_session_claim")
            connection.execute(
                "CREATE INDEX IF NOT EXISTS worker_session_claim_session_idx "
                "ON worker_session_claim(session_id)"
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS observation_outbox (
                    event_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    payload_hash TEXT NOT NULL CHECK(length(payload_hash) = 64),
                    state TEXT NOT NULL CHECK(state IN ('PENDING', 'DELIVERED', 'TERMINAL')),
                    attempt_count INTEGER NOT NULL DEFAULT 0 CHECK(attempt_count >= 0),
                    next_attempt_at REAL NOT NULL,
                    last_error_class TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    delivered_at REAL
                ) STRICT
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS observation_outbox_ready_idx
                ON observation_outbox(state, next_attempt_at, created_at)
                """
            )
            columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(observation_outbox)")
            }
            if "delivery_context_json" not in columns:
                connection.execute(
                    "ALTER TABLE observation_outbox ADD COLUMN delivery_context_json TEXT"
                )
            if "delivery_context_hash" not in columns:
                connection.execute(
                    "ALTER TABLE observation_outbox ADD COLUMN delivery_context_hash TEXT "
                    "CHECK(delivery_context_hash IS NULL OR length(delivery_context_hash)=64)"
                )

            connection.execute(
                """CREATE TABLE IF NOT EXISTS tracked_frame_head (
                    scope_sha256 TEXT PRIMARY KEY,
                    frame_id TEXT NOT NULL,
                    result_json TEXT NOT NULL
                ) STRICT"""
            )

            connection.execute(
                """CREATE TABLE IF NOT EXISTS tracked_frame_pending (
                    camera_id TEXT NOT NULL,
                    generation_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    frame_id TEXT NOT NULL,
                    references_json TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    last_checked REAL NOT NULL DEFAULT 0,
                    PRIMARY KEY (camera_id, generation_id, session_id, frame_id)
                ) STRICT"""
            )

            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(tracked_frame_pending)")
            }
            if "delivery_json" not in columns:
                connection.execute(
                    "ALTER TABLE tracked_frame_pending ADD COLUMN delivery_json TEXT"
                )

            if "raw_stored" not in columns:
                connection.execute(
                    "ALTER TABLE tracked_frame_pending ADD COLUMN raw_stored INTEGER"
                    " NOT NULL DEFAULT 0 CHECK(raw_stored IN (0, 1))"
                )

    async def enqueue_tracked_parts(
        self,
        credential: WorkerGenerationCredential,
        context: EventDeliveryContext,
        parts: tuple[dict[str, Any], ...],
        *,
        expected_seal: TrackedFrameReferences | None,
        expires_at: datetime,
        max_pending: int,
        max_bytes: int,
    ) -> None:
        """Atomically retain draft wire bytes and their optional expected seal."""
        context = EventDeliveryContext.model_validate_json(context.model_dump_json(by_alias=True))
        if (
            context.camera_id != credential.camera_id
            or context.worker_generation_id != credential.worker_generation_id
            or context.stream_session_id != credential.stream_session_id
        ):
            raise ValueError("Tracked frame context does not match the worker credential")
        if not 1 <= len(parts) <= 1024:
            raise ValueError("Tracked frame must contain a bounded complete set of parts")
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("Tracked frame size limit must be positive")

        # Validate every original dictionary without rewriting its serialized values.
        for part in parts:
            validate_tracked_wire_event(part)
        if expected_seal is not None:
            expected_seal = TrackedFrameReferences.model_validate_json(
                expected_seal.model_dump_json(by_alias=True)
            )
        version = parts[0]["schemaVersion"]
        partition = parts[0]["framePartition"]
        frame_id = validate_uuid_str(partition["frameId"], "frameId")
        sequence = partition["sequenceNumber"]
        coverage = parts[0]["continuity"]["coverage"]
        if (
            coverage["status"] not in ("COMPLETE", "INCOMPLETE")
            or (expected_seal is None) != (coverage["status"] == "INCOMPLETE")
            or (expected_seal is not None and expected_seal.sequence_number != sequence)
        ):
            raise ValueError("Tracked frame coverage and expected seal do not match")

        subjects: dict[str, tuple[str, int]] = {}
        retired: set[str] = set()
        tracks: dict[int, str] = {}
        subject_contexts: dict[str, str] = {}
        predecessors: dict[tuple[str, int], str] = {}
        retirement_reasons: dict[str, str] = {}
        regions: set[tuple[int, str, int | None]] = set()
        frame_sha: str | None = None
        event_ids: set[str] = set()
        wire = []
        total_bytes = 0
        for index, part in enumerate(parts):
            event_id = validate_uuid_str(part["eventId"], "eventId").lower()
            if (
                version not in ("1.5.0", "1.6.0", "1.7.0", "1.8.0")
                or part["schemaVersion"] != version
                or part["streamSessionId"].lower() != context.stream_session_id
                or event_id in event_ids
                or part["framePartition"]
                != {
                    "frameId": frame_id,
                    "sequenceNumber": sequence,
                    "partIndex": index,
                    "partCount": len(parts),
                }
                or part["continuity"]["coverage"] != coverage
                or any(
                    part[field] != parts[0][field]
                    for field in ("cameraExternalId", "capturedAt", "frameDimensions")
                )
                or part["continuity"]["profileSha256"] != parts[0]["continuity"]["profileSha256"]
            ):
                raise ValueError("Tracked frame parts do not match their original frame or session")
            event_ids.add(event_id)
            part_regions = {
                (
                    item["trackId"],
                    str(item.get("regionId", "CAMERA")).lower(),
                    item.get("geometryVersion"),
                )
                for item in part["observations"]
                if item["type"] in ("PPE", "ZONE_ENTRY")
            }
            if regions.intersection(part_regions):
                raise ValueError("Original region findings occur in multiple parts")
            regions.update(part_regions)
            for item in part["evidence"]:
                if item["kind"] == "FRAME":
                    if frame_sha is not None and frame_sha != item["sha256"]:
                        raise ValueError("Original frame images disagree across parts")
                    frame_sha = item["sha256"]
            for claim in part["continuity"]["subjects"]:
                person_index = claim["personObservationIndex"]
                observations = part["observations"]
                if (
                    not 0 <= person_index < len(observations)
                    or observations[person_index]["type"] != "PERSON"
                ):
                    raise ValueError("Tracked frame claim must reference an original PERSON")
                segment_id = claim["segmentId"]
                track_id = observations[person_index]["trackId"]
                track_context = sorted(
                    compute_canonical_payload_hash(item)
                    for item in observations
                    if item["trackId"] == track_id
                    and item["type"] in ("PERSON", "IDENTITY_CANDIDATE")
                )
                subject_context = compute_canonical_payload_hash(
                    {"trackContext": track_context, "link": claim["link"]}
                )
                if (track_id in tracks and tracks[track_id] != segment_id) or (
                    segment_id in subject_contexts
                    and subject_contexts[segment_id] != subject_context
                ):
                    raise ValueError("Repeated subject has inconsistent original context")
                tracks[track_id] = segment_id
                subject_contexts[segment_id] = subject_context
                # Large subjects may span region groups. Backend selects the first PERSON.
                subjects.setdefault(segment_id, (event_id, person_index))
                if claim["link"]["kind"] == "CONTINUE":
                    prior = (
                        claim["link"]["previousEventId"],
                        claim["link"]["previousPersonObservationIndex"],
                    )
                    if prior in predecessors and predecessors[prior] != segment_id:
                        raise ValueError("Original predecessor is shared across parts")
                    predecessors[prior] = segment_id
            for item in part["continuity"]["retiredSegments"]:
                if (
                    item["segmentId"] in retirement_reasons
                    and retirement_reasons[item["segmentId"]] != item["reason"]
                ):
                    raise ValueError("Repeated retirement has inconsistent reason")
                retirement_reasons[item["segmentId"]] = item["reason"]
                retired.add(item["segmentId"])

            body = json.dumps(
                {
                    "schemaVersion": "1.0.0",
                    "context": context.model_dump(by_alias=True),
                    "event": part,
                },
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
            if len(body.encode("utf-8")) > 1024 * 1024:
                raise ValueError("Tracked part exceeds Backend wire size limit")
            total_bytes += len(body.encode("utf-8"))
            if total_bytes > max_bytes:
                raise ValueError("Tracked frame exceeds its wire size limit")
            wire.append(body)

        if retired.intersection(subjects) or any(prior[0] in event_ids for prior in predecessors):
            raise ValueError("Tracked frame cannot retire an active subject or reference itself")
        if expected_seal is None:
            if subjects or retired:
                raise ValueError("Incomplete tracked frame cannot expect a seal")
            references_json = "null"
        else:
            expected_seal.require_match(expected_seal.scope_sha256, sequence, subjects, retired)
            references_json = expected_seal.model_dump_json(by_alias=True)

        await self._stage_tracked(
            credential,
            frame_id,
            references_json,
            expires_at=expires_at,
            max_pending=max_pending,
            delivery_json=json.dumps(wire, ensure_ascii=False),
        )

    async def ready_tracked_parts(
        self, credential: WorkerGenerationCredential, *, limit: int
    ) -> tuple[tuple[str, tuple[bytes, ...]], ...]:
        """Return original envelope bytes only to their camera, generation and session."""
        items = await self.ready_tracked_delivery_items(credential, limit=limit)
        return tuple((item.frame_id, item.parts) for item in items)

    async def ready_tracked_delivery_items(
        self, credential: WorkerGenerationCredential, *, limit: int
    ) -> tuple[TrackedDeliveryItem, ...]:
        """Read payload, expected seal and expiry in one scoped SQLite snapshot."""
        now = _require_aware_utc(self._clock())
        credential.ensure_current(now)
        if type(limit) is not int or limit < 1:
            raise ValueError("Tracked frame lookup limit must be a positive integer")
        await self.initialize()
        async with self._lock:
            return await asyncio.to_thread(
                self._ready_tracked_delivery_items_sync, credential, now.timestamp(), limit
            )

    def _ready_tracked_delivery_items_sync(
        self, credential: WorkerGenerationCredential, now: float, limit: int
    ) -> tuple[TrackedDeliveryItem, ...]:
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT frame_id, delivery_json, references_json, expires_at
                FROM tracked_frame_pending
                WHERE camera_id = ? AND generation_id = ? AND session_id = ?
                  AND expires_at > ? AND delivery_json IS NOT NULL AND raw_stored = 0
                ORDER BY rowid LIMIT ?""",
                (
                    credential.camera_id,
                    credential.worker_generation_id,
                    credential.stream_session_id,
                    now,
                    limit,
                ),
            ).fetchall()
        return tuple(
            TrackedDeliveryItem(
                frame_id=row["frame_id"],
                parts=tuple(body.encode("utf-8") for body in json.loads(row["delivery_json"])),
                references=TrackedFrameReferences.model_validate_json(row["references_json"])
                if row["references_json"] != "null"
                else None,
                expires_at=datetime.fromtimestamp(row["expires_at"], UTC),
            )
            for row in rows
        )

    async def confirm_tracked_parts_stored(
        self,
        credential: WorkerGenerationCredential,
        frame_id: str,
        receipts: tuple[TrackedRawReceipt, ...],
        *,
        result: TrackedFrameResult | None = None,
        checked_now: bool = False,
    ) -> bool:
        """Promote only a full set of receipts obtained through authenticated transport."""
        credential.ensure_current(_require_aware_utc(self._clock()))
        if type(checked_now) is not bool:
            raise ValueError("checked_now must be a boolean")
        frame_id = validate_uuid_str(frame_id, "frameId")
        await self.initialize()
        async with self._lock:
            confirmed = await asyncio.to_thread(
                self._confirm_tracked_parts_stored_sync,
                credential,
                frame_id,
                receipts,
                result,
                checked_now,
            )
            if confirmed and result is not None:
                changed = self._tracked_head_changed
                self._tracked_head_changed = asyncio.Event()
                changed.set()
            return confirmed

    def _confirm_tracked_parts_stored_sync(
        self,
        credential: WorkerGenerationCredential,
        frame_id: str,
        receipts: tuple[TrackedRawReceipt, ...],
        result: TrackedFrameResult | None = None,
        checked_now: bool = False,
    ) -> bool:
        key = (
            credential.camera_id,
            credential.worker_generation_id,
            credential.stream_session_id,
            frame_id,
        )
        where = """WHERE camera_id = ? AND generation_id = ? AND session_id = ?
            AND frame_id = ? AND expires_at > ? AND delivery_json IS NOT NULL"""
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            now = _require_aware_utc(self._clock()).timestamp()
            row = connection.execute(
                "SELECT delivery_json, raw_stored, last_checked, references_json "
                "FROM tracked_frame_pending " + where,
                (*key, now),
            ).fetchone()
            if row is None:
                return False

            bodies = json.loads(row["delivery_json"])
            by_id = {receipt.event_id: receipt for receipt in receipts}
            if len(receipts) != len(bodies) or len(by_id) != len(receipts):
                raise ValueError("A distinct raw receipt is required for each tracked part")
            for body in bodies:
                envelope = json.loads(body)
                event = envelope["event"]
                event_id = event["eventId"].lower()
                receipt = by_id.get(event_id)
                if receipt is None:
                    raise ValueError("Tracked part is missing its original raw receipt")
                payload_hash = compute_canonical_payload_hash(event)
                context = EventDeliveryContext.model_validate(envelope["context"])
                receipt.require_match(event_id, payload_hash, context.binding_hash(payload_hash))

            if result is not None:
                if not isinstance(result, TrackedFrameResult):
                    raise TypeError("A validated tracked seal is required")
                references = TrackedFrameReferences.model_validate_json(row["references_json"])
                result.require_match(
                    references.scope_sha256,
                    references.sequence_number,
                    references.subject_references(),
                    set(references.retired_segment_ids),
                )
                self._retain_tracked_frame(connection, frame_id, result)
                deleted = connection.execute(
                    "DELETE FROM tracked_frame_pending " + where, (*key, now)
                )
                return deleted.rowcount == 1

            now = _require_aware_utc(self._clock()).timestamp()
            last_checked = row["last_checked"]
            if checked_now:
                last_checked = now
            elif (
                not row["raw_stored"]
                and last_checked == 0
                and self._tracked_initial_result_delay > timedelta(0)
            ):
                # Let asynchronous admission run before spending the first GET budget slot.
                # Reuse the existing eligibility clock; duplicate receipts never reschedule it.
                last_checked = (
                    now
                    - (
                        self._tracked_result_poll_interval - self._tracked_initial_result_delay
                    ).total_seconds()
                )
            updated = connection.execute(
                "UPDATE tracked_frame_pending SET raw_stored = 1, last_checked = ? " + where,
                (last_checked, *key, now),
            )
            return updated.rowcount == 1

    async def _stage_tracked(
        self,
        credential: WorkerGenerationCredential,
        frame_id: str,
        references_json: str,
        *,
        expires_at: datetime,
        max_pending: int,
        delivery_json: str | None = None,
    ) -> None:
        expiry = _require_aware_utc(expires_at)
        if expiry > datetime.fromisoformat(credential.expires_at):
            raise ValueError("Tracked frame lookup deadline is outside the credential lease")
        if type(max_pending) is not int or max_pending < 1:
            raise ValueError("Tracked frame capacity must be a positive integer")
        await self.initialize()
        async with self._lock:
            await asyncio.to_thread(
                self._stage_tracked_frame_sync,
                credential,
                frame_id,
                references_json,
                expiry.timestamp(),
                max_pending,
                delivery_json,
            )

    def _stage_tracked_frame_sync(
        self,
        credential: WorkerGenerationCredential,
        frame_id: str,
        references_json: str,
        expiry: float,
        max_pending: int,
        delivery_json: str | None,
    ) -> None:
        source = (
            credential.camera_id,
            credential.worker_generation_id,
            credential.stream_session_id,
        )
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            # Opening the database or waiting for its write lock can consume the remaining lease.
            current = _require_aware_utc(self._clock())
            credential.ensure_current(current)
            now = current.timestamp()
            if expiry <= now:
                raise TimeoutError("Tracked frame lookup deadline has expired")
            row = connection.execute(
                """SELECT references_json, expires_at, delivery_json FROM tracked_frame_pending
                WHERE camera_id = ? AND generation_id = ? AND session_id = ? AND frame_id = ?""",
                (*source, frame_id),
            ).fetchone()
            if row is not None:
                if tuple(row) != (references_json, expiry, delivery_json):
                    raise OutboxConflict("Tracked frame lookup was staged with different content")
                return
            count = connection.execute(
                """SELECT count(*) FROM tracked_frame_pending
                WHERE camera_id = ? AND generation_id = ? AND session_id = ?
                  AND expires_at > ? AND (raw_stored = 0 OR references_json <> 'null')""",
                (*source, now),
            ).fetchone()[0]
            if count >= max_pending:
                raise TrackedOutboxCapacityReached("Tracked frame lookup capacity reached")
            connection.execute(
                """INSERT INTO tracked_frame_pending
                (camera_id, generation_id, session_id, frame_id,
                  references_json, expires_at, delivery_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (*source, frame_id, references_json, expiry, delivery_json),
            )

    async def has_pending_tracked_frame(
        self, credential: WorkerGenerationCredential, *, stored_only: bool = False
    ) -> bool:
        """Include expired unresolved work so source completion cannot look successful."""
        await self.initialize()
        async with self._lock:
            return await asyncio.to_thread(
                self._has_pending_tracked_frame_sync, credential, stored_only
            )

    async def tracked_pending_remaining_seconds(
        self, credential: WorkerGenerationCredential
    ) -> float | None:
        """Earliest unresolved frame's original lease, including an expired lease."""
        await self.initialize()
        async with self._lock:
            expiry = await asyncio.to_thread(self._tracked_pending_expiry_sync, credential)
        if expiry is None:
            return None
        return expiry - _require_aware_utc(self._clock()).timestamp()

    async def pending_predecessor_seconds(
        self, credential: WorkerGenerationCredential, scope: str, sequence: str
    ) -> float | None:
        """Remaining original lease for this exact unresolved observation."""

        def lookup() -> float | None:
            with self._connect() as connection:
                row = connection.execute(
                    """SELECT min(expires_at) FROM tracked_frame_pending
                    WHERE camera_id = ? AND generation_id = ? AND session_id = ?
                      AND json_extract(references_json, '$.scopeSha256') = ?
                      AND json_extract(references_json, '$.sequenceNumber') = ?""",
                    (
                        credential.camera_id,
                        credential.worker_generation_id,
                        credential.stream_session_id,
                        scope,
                        sequence,
                    ),
                ).fetchone()
                return row[0] if row[0] is None else float(row[0])

        await self.initialize()
        async with self._lock:
            expiry = await asyncio.to_thread(lookup)
        return None if expiry is None else expiry - _require_aware_utc(self._clock()).timestamp()

    def _tracked_pending_expiry_sync(self, credential: WorkerGenerationCredential) -> float | None:
        with self._connect() as connection:
            row = connection.execute(
                """SELECT min(expires_at) FROM tracked_frame_pending
                WHERE camera_id = ? AND generation_id = ? AND session_id = ?
                  AND (raw_stored = 0 OR references_json <> 'null')""",
                (
                    credential.camera_id,
                    credential.worker_generation_id,
                    credential.stream_session_id,
                ),
            ).fetchone()
        return row[0]

    def _has_pending_tracked_frame_sync(
        self, credential: WorkerGenerationCredential, stored_only: bool = False
    ) -> bool:
        with self._connect() as connection:
            return (
                connection.execute(
                    """SELECT 1 FROM tracked_frame_pending
                WHERE camera_id = ? AND generation_id = ? AND session_id = ?
                  AND (raw_stored = 0 OR references_json <> 'null')
                  AND (? = 0 OR raw_stored = 1) LIMIT 1""",
                    (
                        credential.camera_id,
                        credential.worker_generation_id,
                        credential.stream_session_id,
                        int(stored_only),
                    ),
                ).fetchone()
                is not None
            )

    def _prune_tracked_poll_window(
        self, source: tuple[str, str, str], now: float
    ) -> deque[float] | None:
        bucket = self._tracked_result_query_times.get(source)
        if bucket is None:
            return None
        window_start = now - TRACKED_RESULT_RATE_WINDOW_SECONDS
        while bucket and (bucket[0] <= window_start or bucket[0] > now):
            bucket.popleft()
        if not bucket:
            del self._tracked_result_query_times[source]
            return None
        return bucket

    def _available_tracked_poll_budget(self, source: tuple[str, str, str], now: float) -> int:
        bucket = self._prune_tracked_poll_window(source, now)
        used = 0 if bucket is None else len(bucket)
        return max(0, self._tracked_result_max_queries_per_second - used)

    def _reserve_tracked_poll_slot(self, source: tuple[str, str, str], now: float) -> bool:
        bucket = self._prune_tracked_poll_window(source, now)
        if bucket is not None and len(bucket) >= self._tracked_result_max_queries_per_second:
            return False
        if bucket is None:
            bucket = deque()
            self._tracked_result_query_times[source] = bucket
        bucket.append(now)
        return True

    async def reconcile_tracked_frames(
        self,
        client: BackendClient,
        credential: WorkerGenerationCredential,
        *,
        limit: int,
        request_progress: bool = False,
    ) -> int:
        """Recheck a bounded batch with the original source credentials after restart."""
        if type(request_progress) is not bool:
            raise ValueError("request_progress must be a boolean")
        now = _require_aware_utc(self._clock())
        credential.ensure_current(now)
        if type(limit) is not int or limit < 1:
            raise ValueError("Tracked frame lookup limit must be a positive integer")
        source = (
            credential.camera_id,
            credential.worker_generation_id,
            credential.stream_session_id,
        )
        await self.initialize()
        async with self._lock:
            now_ts = _require_aware_utc(self._clock()).timestamp()
            budget = self._available_tracked_poll_budget(source, now_ts)
            if budget <= 0:
                return 0
            rows = await asyncio.to_thread(
                self._ready_tracked_frames_sync, source, now_ts, min(limit, budget)
            )
        resolved = 0
        for row in rows:
            now = _require_aware_utc(self._clock())
            credential.ensure_current(now)
            now_ts = now.timestamp()
            if now_ts >= row["expires_at"]:
                continue
            references = TrackedFrameReferences.model_validate_json(row["references_json"])
            async with self._lock:
                if not self._reserve_tracked_poll_slot(source, now_ts):
                    break
            if request_progress:
                try:
                    await client.request_tracked_frame_progress(credential, row["frame_id"])
                except TrackedFrameRecoveryRequired:
                    raise OutboxDeliveryBlocked("Tracked frame requires source recovery") from None
            result = await client.read_tracked_frame_result(
                credential,
                row["frame_id"],
                scope_sha256=references.scope_sha256,
                sequence_number=references.sequence_number,
                subjects=references.subject_references(),
                retired_segment_ids=set(references.retired_segment_ids),
            )
            async with self._lock:
                finished = await asyncio.to_thread(
                    self._finish_tracked_lookup_sync, source, row, result
                )
                if finished:
                    changed = self._tracked_head_changed
                    self._tracked_head_changed = asyncio.Event()
                    changed.set()
                    resolved += finished
        return resolved

    def _ready_tracked_frames_sync(
        self, source: tuple[str, str, str], now: float, limit: int
    ) -> list[sqlite3.Row]:
        cutoff = now - self._tracked_result_poll_interval.total_seconds()
        with self._connect() as connection:
            return connection.execute(
                """SELECT frame_id, references_json, expires_at FROM tracked_frame_pending
                WHERE camera_id = ? AND generation_id = ? AND session_id = ? AND expires_at > ?
                  AND (delivery_json IS NULL OR raw_stored = 1) AND references_json <> 'null'
                  AND (last_checked = 0 OR last_checked <= ? OR last_checked > ?)
                ORDER BY last_checked, rowid LIMIT ?""",
                (*source, now, cutoff, now, limit),
            ).fetchall()

    def _finish_tracked_lookup_sync(
        self,
        source: tuple[str, str, str],
        row: sqlite3.Row,
        result: TrackedFrameResult | None,
    ) -> int:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            now = _require_aware_utc(self._clock()).timestamp()
            key = (*source, row["frame_id"], row["references_json"], row["expires_at"], now)
            where = """WHERE camera_id = ? AND generation_id = ? AND session_id = ?
                AND frame_id = ? AND references_json = ? AND expires_at = ? AND expires_at > ?"""
            if result is None:
                connection.execute(
                    "UPDATE tracked_frame_pending SET last_checked = ? " + where, (now, *key)
                )
                return 0
            deleted = connection.execute("DELETE FROM tracked_frame_pending " + where, key)
            if deleted.rowcount != 1:
                return 0
            self._retain_tracked_frame(connection, row["frame_id"], result)
            return 1

    @staticmethod
    def _retain_tracked_frame(
        connection: sqlite3.Connection, frame_id: str, result: TrackedFrameResult
    ) -> bool:
        row = connection.execute(
            "SELECT frame_id, result_json FROM tracked_frame_head WHERE scope_sha256 = ?",
            (result.scope_sha256,),
        ).fetchone()
        if row is not None:
            previous = TrackedFrameResult.model_validate_json(row["result_json"])
            sequence = int(result.sequence_number)
            previous_sequence = int(previous.sequence_number)
            if sequence < previous_sequence:
                return False
            if sequence == previous_sequence:
                if frame_id != row["frame_id"] or result != previous:
                    raise OutboxConflict("Different tracked seal at the same scope and sequence")
                return True

        connection.execute(
            """INSERT INTO tracked_frame_head (scope_sha256, frame_id, result_json)
            VALUES (?, ?, ?)
            ON CONFLICT (scope_sha256) DO UPDATE SET
                frame_id = excluded.frame_id, result_json = excluded.result_json""",
            (result.scope_sha256, frame_id, result.model_dump_json(by_alias=True)),
        )
        return True

    async def read_tracked_predecessor(
        self, scope_sha256: str, expected_sequence_number: str
    ) -> TrackedFrameResult | None:
        """Read only the latest seal and only for the producer's exact prior sequence."""
        await self.initialize()
        async with self._lock:
            return await asyncio.to_thread(
                self._read_tracked_predecessor_sync, scope_sha256, expected_sequence_number
            )

    async def await_tracked_predecessor(
        self,
        scope_sha256: str,
        expected_sequence_number: str,
        *,
        poll_interval_seconds: float,
        before_retry: Callable[[], Awaitable[None]] | None,
    ) -> TrackedFrameResult:
        """Wake on local receipts and still poll for a seal committed by another process."""
        while True:
            changed = self._tracked_head_changed
            predecessor = await self.read_tracked_predecessor(
                scope_sha256, expected_sequence_number
            )
            if predecessor is not None:
                return predecessor
            if before_retry is not None:
                await before_retry()
            try:
                await asyncio.wait_for(changed.wait(), timeout=poll_interval_seconds)
            except TimeoutError:
                continue

    def _read_tracked_predecessor_sync(
        self, scope_sha256: str, expected_sequence_number: str
    ) -> TrackedFrameResult | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT result_json FROM tracked_frame_head WHERE scope_sha256 = ?",
                (scope_sha256,),
            ).fetchone()
        if row is None:
            return None
        result = TrackedFrameResult.model_validate_json(row["result_json"])
        if (
            result.scope_sha256 != scope_sha256
            or result.sequence_number != expected_sequence_number
        ):
            return None
        return result

    async def claim_worker_session(
        self,
        camera_id: UUID,
        generation_id: UUID,
        session_id: UUID,
        *,
        browser_capture: bool = False,
    ) -> None:
        """Consume once before source opening, including failed startup attempts."""
        if not all(isinstance(value, UUID) for value in (camera_id, generation_id, session_id)):
            raise ValueError("Worker session claim requires UUID identities")
        await self.initialize()
        now = _require_aware_utc(self._clock()).timestamp()
        async with self._lock:
            await asyncio.to_thread(
                self._claim_worker_session_sync,
                str(camera_id),
                str(generation_id),
                str(session_id),
                now,
                browser_capture,
            )

    def _claim_worker_session_sync(
        self, camera_id: str, generation_id: str, session_id: str, now: float, browser_capture: bool
    ) -> None:
        try:
            with self._connect() as connection:
                result = connection.execute(
                    """INSERT INTO worker_session_claim
                       (generation_id, session_id, camera_id, claimed_at, browser_capture)
                       SELECT ?, ?, ?, ?, ?
                       WHERE NOT EXISTS (
                         SELECT 1 FROM worker_session_claim
                         WHERE session_id = ?
                           AND (? = 0 OR browser_capture = 0 OR camera_id <> ?)
                       )""",
                    (
                        generation_id,
                        session_id,
                        camera_id,
                        now,
                        browser_capture,
                        session_id,
                        browser_capture,
                        camera_id,
                    ),
                )
                if result.rowcount != 1:
                    raise RuntimeError("Worker generation or session is already consumed")
        except sqlite3.IntegrityError:
            raise RuntimeError("Worker generation or session is already consumed") from None

    async def enqueue(
        self,
        event: TechnicalObservationEvent,
        *,
        delivery_context: EventDeliveryContext | None = None,
    ) -> OutboxEnqueueOutcome:
        TechnicalObservationEvent.model_validate(event.to_wire_dict())
        context_json = self._context_json((event,), delivery_context)
        await self.initialize()
        payload = event.to_wire_dict()
        payload_hash = event.compute_payload_hash()
        payload_json = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        now = _require_aware_utc(self._clock()).timestamp()
        async with self._lock:
            if context_json is not None:
                return await asyncio.to_thread(
                    self._enqueue_sync,
                    event.event_id,
                    payload_json,
                    payload_hash,
                    now,
                    context_json,
                )
            return await asyncio.to_thread(
                self._enqueue_sync,
                event.event_id,
                payload_json,
                payload_hash,
                now,
            )

    def _enqueue_sync(
        self,
        event_id: str,
        payload_json: str,
        payload_hash: str,
        now: float,
        context_json: str | None = None,
    ) -> OutboxEnqueueOutcome:
        return self._enqueue_many_sync(
            ((event_id, payload_json, payload_hash),), now, context_json
        )[0]

    async def enqueue_many(
        self,
        events: tuple[TechnicalObservationEvent, ...],
        *,
        delivery_context: EventDeliveryContext | None = None,
    ) -> tuple[OutboxEnqueueOutcome, ...]:
        """Durably commit every part of a frame, or none of its new parts."""
        for event in events:
            TechnicalObservationEvent.model_validate(event.to_wire_dict())
        context_json = self._context_json(events, delivery_context)
        await self.initialize()
        rows = tuple(
            (
                event.event_id,
                json.dumps(
                    event.to_wire_dict(), ensure_ascii=False, allow_nan=False, separators=(",", ":")
                ),
                event.compute_payload_hash(),
            )
            for event in events
        )
        now = _require_aware_utc(self._clock()).timestamp()
        async with self._lock:
            if context_json is not None:
                return await asyncio.to_thread(self._enqueue_many_sync, rows, now, context_json)
            return await asyncio.to_thread(self._enqueue_many_sync, rows, now)

    @staticmethod
    def _context_json(
        events: tuple[TechnicalObservationEvent, ...], context: EventDeliveryContext | None
    ) -> str | None:
        if context is None:
            return None
        # Revalidate model_construct-created instances before persisting metadata.
        context = EventDeliveryContext.model_validate_json(context.model_dump_json(by_alias=True))
        if any(event.stream_session_id != context.stream_session_id for event in events):
            raise ValueError("delivery context session does not match event")
        return context.model_dump_json(by_alias=True)

    def _enqueue_many_sync(
        self, rows: tuple[tuple[str, str, str], ...], now: float, context_json: str | None = None
    ) -> tuple[OutboxEnqueueOutcome, ...]:
        outcomes: list[OutboxEnqueueOutcome] = []
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            for event_id, payload_json, payload_hash in rows:
                context_hash = (
                    None
                    if context_json is None
                    else EventDeliveryContext.model_validate_json(context_json).binding_hash(
                        payload_hash
                    )
                )
                existing = connection.execute(
                    "SELECT payload_hash,delivery_context_json,delivery_context_hash "
                    "FROM observation_outbox WHERE event_id = ?",
                    (event_id,),
                ).fetchone()
                if existing is not None:
                    if (
                        existing["payload_hash"] != payload_hash
                        or existing["delivery_context_json"] != context_json
                        or existing["delivery_context_hash"] != context_hash
                    ):
                        raise OutboxConflict(
                            "outbox event ID already exists with different canonical content"
                        )
                    outcomes.append(OutboxEnqueueOutcome.IDEMPOTENT)
                    continue
                connection.execute(
                    """
                    INSERT INTO observation_outbox (
                        event_id, payload_json, payload_hash, state,
                        attempt_count, next_attempt_at, created_at, updated_at,
                        delivery_context_json,delivery_context_hash
                    ) VALUES (?, ?, ?, 'PENDING', 0, ?, ?, ?, ?, ?)
                    """,
                    (
                        event_id,
                        payload_json,
                        payload_hash,
                        now,
                        now,
                        now,
                        context_json,
                        context_hash,
                    ),
                )
                outcomes.append(OutboxEnqueueOutcome.ENQUEUED)
        return tuple(outcomes)

    async def ready(self, *, limit: int = 32) -> tuple[PendingOutboxEvent, ...]:
        if limit < 1 or limit > 1024:
            raise ValueError("outbox ready limit must be between 1 and 1024")
        await self.initialize()
        now = _require_aware_utc(self._clock()).timestamp()
        async with self._lock:
            rows = await asyncio.to_thread(self._ready_sync, now, limit)
        pending: list[PendingOutboxEvent] = []
        for row in rows:
            try:
                event = TechnicalObservationEvent.model_validate_json(row["payload_json"])
            except Exception as exc:
                raise RuntimeError("outbox contains an invalid observation event") from exc
            if event.event_id != row["event_id"]:
                raise RuntimeError("outbox observation identity does not match stored event ID")
            if event.compute_payload_hash() != row["payload_hash"]:
                raise RuntimeError("outbox observation payload hash mismatch")
            context = None
            if row["delivery_context_json"] is not None or row["delivery_context_hash"] is not None:
                try:
                    context = EventDeliveryContext.model_validate_json(row["delivery_context_json"])
                    if (
                        context.binding_hash(row["payload_hash"]) != row["delivery_context_hash"]
                        or context.stream_session_id != event.stream_session_id
                    ):
                        raise ValueError("Invalid binding")
                except (ValueError, TypeError):
                    raise RuntimeError("outbox delivery context is invalid or corrupted") from None
            pending.append(
                PendingOutboxEvent(
                    event=event,
                    payload_hash=row["payload_hash"],
                    attempt_count=row["attempt_count"],
                    delivery_context=context,
                )
            )
        return tuple(pending)

    def _ready_sync(self, now: float, limit: int) -> list[sqlite3.Row]:
        with self._connect() as connection:
            return list(
                connection.execute(
                    """
                    SELECT event_id, payload_json, payload_hash, attempt_count,
                      delivery_context_json, delivery_context_hash
                    FROM observation_outbox
                    WHERE state = 'PENDING' AND next_attempt_at <= ?
                    ORDER BY created_at, event_id
                    LIMIT ?
                    """,
                    (now, limit),
                ).fetchall()
            )

    async def mark_delivered(self, event_id: str, payload_hash: str) -> None:
        await self._transition(event_id, payload_hash, OutboxState.DELIVERED, None, None)

    async def mark_terminal(
        self,
        event_id: str,
        payload_hash: str,
        error_class: str,
    ) -> None:
        await self._transition(event_id, payload_hash, OutboxState.TERMINAL, None, error_class)

    async def reschedule(
        self,
        event_id: str,
        payload_hash: str,
        *,
        delay: timedelta,
        error_class: str,
    ) -> None:
        if delay < timedelta(0):
            raise ValueError("outbox retry delay must not be negative")
        next_attempt = _require_aware_utc(self._clock()) + delay
        await self._transition(
            event_id,
            payload_hash,
            OutboxState.PENDING,
            next_attempt.timestamp(),
            error_class,
        )

    async def _transition(
        self,
        event_id: str,
        payload_hash: str,
        state: OutboxState,
        next_attempt_at: float | None,
        error_class: str | None,
    ) -> None:
        if error_class is not None and (not error_class or len(error_class) > 128):
            raise ValueError("outbox error class must contain 1 to 128 characters")
        await self.initialize()
        now = _require_aware_utc(self._clock()).timestamp()
        async with self._lock:
            await asyncio.to_thread(
                self._transition_sync,
                event_id,
                payload_hash,
                state,
                next_attempt_at,
                error_class,
                now,
            )

    def _transition_sync(
        self,
        event_id: str,
        payload_hash: str,
        state: OutboxState,
        next_attempt_at: float | None,
        error_class: str | None,
        now: float,
    ) -> None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT payload_hash, state, next_attempt_at
                FROM observation_outbox
                WHERE event_id = ?
                """,
                (event_id,),
            ).fetchone()
            if row is None:
                raise KeyError("outbox event does not exist")
            if row["payload_hash"] != payload_hash:
                raise OutboxConflict("outbox transition payload hash does not match stored content")
            if row["state"] == OutboxState.DELIVERED:
                if state == OutboxState.DELIVERED:
                    return
                raise RuntimeError("delivered outbox event cannot transition again")
            if row["state"] == OutboxState.TERMINAL:
                if state == OutboxState.TERMINAL:
                    return
                raise RuntimeError("terminal outbox event cannot transition again")

            delivered_at = now if state == OutboxState.DELIVERED else None
            effective_next_attempt = (
                next_attempt_at if next_attempt_at is not None else row["next_attempt_at"]
            )
            connection.execute(
                """
                UPDATE observation_outbox
                SET state = ?,
                    attempt_count = attempt_count + 1,
                    next_attempt_at = ?,
                    last_error_class = ?,
                    updated_at = ?,
                    delivered_at = ?
                WHERE event_id = ?
                """,
                (
                    state.value,
                    effective_next_attempt,
                    error_class,
                    now,
                    delivered_at,
                    event_id,
                ),
            )

    async def counts(self) -> OutboxCounts:
        await self.initialize()
        async with self._lock:
            values = await asyncio.to_thread(self._counts_sync)
        return OutboxCounts(
            pending=values.get(OutboxState.PENDING, 0),
            delivered=values.get(OutboxState.DELIVERED, 0),
            terminal=values.get(OutboxState.TERMINAL, 0),
        )

    def _counts_sync(self) -> dict[OutboxState, int]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT state, COUNT(*) AS count FROM observation_outbox GROUP BY state"
            ).fetchall()
        return {OutboxState(row["state"]): row["count"] for row in rows}


class OutboxDispatcher:
    """Deliver ready events with bounded per-request retries and durable rescheduling."""

    def __init__(
        self,
        outbox: SqliteEventOutbox,
        backend: BackendClient,
        *,
        retry_base: timedelta = timedelta(seconds=1),
        retry_max: timedelta = timedelta(minutes=5),
        generation_credential: WorkerGenerationCredential | None = None,
        tracked_batch_limit: int | None = None,
        tracked_evidence_upload: Callable[[WorkerGenerationCredential, bytes], Awaitable[None]]
        | None = None,
        request_tracked_frame_progress: bool = False,
        combined_tracked_delivery: bool = False,
    ) -> None:
        if retry_base <= timedelta(0):
            raise ValueError("dispatcher retry_base must be positive")
        if retry_max < retry_base:
            raise ValueError("dispatcher retry_max must be at least retry_base")
        if type(request_tracked_frame_progress) is not bool:
            raise ValueError("request_tracked_frame_progress must be a boolean")
        if type(combined_tracked_delivery) is not bool or (
            combined_tracked_delivery and not request_tracked_frame_progress
        ):
            raise ValueError("Combined delivery requires explicit request-driven progress")
        if tracked_batch_limit is not None:
            if type(tracked_batch_limit) is not int or tracked_batch_limit < 1:
                raise ValueError("tracked batch limit must be a positive integer")
            if generation_credential is None:
                raise ValueError("scheduled tracked delivery requires the original credential")
        self._tracked_batch_limit = tracked_batch_limit
        self._outbox = outbox
        self._backend = backend
        self._retry_base = retry_base
        self._retry_max = retry_max
        self._generation_credential = generation_credential
        self._tracked_evidence_upload = tracked_evidence_upload
        self._request_tracked_frame_progress = request_tracked_frame_progress
        self._combined_tracked_delivery = combined_tracked_delivery
        self._tracked_backoff_until: float | None = None
        self._tracked_cycle_active = False
        self._tracked_cycle_done = asyncio.Event()
        self._tracked_cycle_done.set()
        self._last_tracked_cycle_worked = True

    async def drain_tracked_once(self, *, limit: int) -> int:
        """Send one bounded batch. A failed part leaves the full frame retryable."""
        credential = self._generation_credential
        if credential is None:
            raise OutboxDeliveryBlocked("Tracked delivery requires the original credential")

        stored = 0
        for item in await self._outbox.ready_tracked_delivery_items(credential, limit=limit):
            frame_id, parts, references = item.frame_id, item.parts, item.references
            receipts = []
            result = None
            expired = False
            for part in parts:
                credential.ensure_current(_require_aware_utc(self._outbox._clock()))
                if _require_aware_utc(self._outbox._clock()) >= item.expires_at:
                    expired = True
                    break
                if self._tracked_evidence_upload is not None:
                    await self._tracked_evidence_upload(credential, part)
                    if _require_aware_utc(self._outbox._clock()) >= item.expires_at:
                        expired = True
                        break
                if self._combined_tracked_delivery and references is not None:
                    delivered = await self._backend.deliver_tracked_part(
                        credential, part, references=references
                    )
                    receipts.append(delivered.receipt)
                    if delivered.frame.status == "SEALED":
                        if result is not None and result != delivered.frame.result:
                            raise ValueError("Contradictory tracked frame seals")
                        result = delivered.frame.result
                    elif delivered.frame.status == "REVIEW_ONLY":
                        raise OutboxDeliveryBlocked("Tracked frame requires source recovery")
                    elif result is not None:
                        raise ValueError("Tracked frame outcome regressed after a seal")
                else:
                    receipts.append(await self._backend.post_tracked_part(credential, part))
            if expired:
                continue
            if await self._outbox.confirm_tracked_parts_stored(
                credential,
                frame_id,
                tuple(receipts),
                result=result,
                checked_now=self._combined_tracked_delivery and references is not None,
            ):
                stored += 1
        return stored

    async def _run_tracked_cycle(self, limit: int) -> None:
        # Capture-side confirmation and periodic delivery share one producer.
        if self._request_tracked_frame_progress and self._tracked_cycle_active:
            while self._tracked_cycle_active:
                await self._tracked_cycle_done.wait()
            credential = self._generation_credential
            if (
                self._last_tracked_cycle_worked
                or credential is None
                or not await self._outbox.has_pending_tracked_frame(credential)
                or self._tracked_cycle_active
            ):
                return
        self._tracked_cycle_active = True
        self._tracked_cycle_done.clear()
        worked = True
        try:
            worked = await self._run_tracked_cycle_once(limit)
        finally:
            self._last_tracked_cycle_worked = worked
            self._tracked_cycle_active = False
            self._tracked_cycle_done.set()

    async def _run_tracked_cycle_once(self, limit: int) -> bool:
        credential = self._generation_credential
        if credential is None:
            raise OutboxDeliveryBlocked("Tracked delivery requires the original credential")
        now = _require_aware_utc(self._outbox._clock()).timestamp()
        if self._tracked_backoff_until is not None:
            max_delay = self._retry_max.total_seconds()
            if self._tracked_backoff_until - now > max_delay:
                self._tracked_backoff_until = now + max_delay
            if now < self._tracked_backoff_until:
                return True
            self._tracked_backoff_until = None
        try:
            # Resolve previously stored frames even if a later raw send fails.
            resolved = await self._outbox.reconcile_tracked_frames(
                self._backend,
                credential,
                limit=limit,
                request_progress=self._request_tracked_frame_progress,
            )
            if (
                self._request_tracked_frame_progress
                and await self._outbox.has_pending_tracked_frame(credential, stored_only=True)
            ):
                return True
            batches = limit if self._request_tracked_frame_progress else 1
            drained = 0
            for _ in range(batches):
                batch_limit = 1 if self._request_tracked_frame_progress else limit
                stored = await self.drain_tracked_once(limit=batch_limit)
                if not stored:
                    break
                drained += stored
                # A ready seal can unblock the next frame without another delivery tick.
                resolved += await self._outbox.reconcile_tracked_frames(
                    self._backend,
                    credential,
                    limit=limit,
                    request_progress=self._request_tracked_frame_progress,
                )
                if (
                    self._request_tracked_frame_progress
                    and await self._outbox.has_pending_tracked_frame(credential, stored_only=True)
                ):
                    return True
            return (resolved + drained) > 0
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            if status == 429:
                retry_now = _require_aware_utc(self._outbox._clock()).timestamp()
                delay = _parse_retry_after_seconds(
                    error.response.headers,
                    now=retry_now,
                    default_seconds=self._retry_base.total_seconds(),
                    max_seconds=self._retry_max.total_seconds(),
                )
                self._tracked_backoff_until = retry_now + delay
                return True
            if status not in (408, 429) and not 500 <= status < 600:
                raise
            return True
        except (httpx.TransportError, TimeoutError):
            # The next supervised tick retries the original durable bytes.
            return True

    async def drain_once(self, *, limit: int = 32) -> int:
        if self._tracked_batch_limit is not None:
            await self._run_tracked_cycle(min(limit, self._tracked_batch_limit))

        processed = 0
        for pending in await self._outbox.ready(limit=limit):
            if pending.delivery_context is not None and self._generation_credential is None:
                await self._reschedule(pending, "BoundTransportUnavailable")
                raise OutboxDeliveryBlocked(
                    "Original delivery context requires authenticated bound transport"
                )
            try:
                if pending.delivery_context is None:
                    await self._backend.post_event(pending.event)
                else:
                    await self._backend.post_bound_event(
                        pending.event, pending.delivery_context, self._generation_credential
                    )
            except BoundDeliveryCredentialUnavailable:
                await self._reschedule(pending, "OriginalCredentialUnavailable")
                raise OutboxDeliveryBlocked(
                    "Original generation credential is unavailable"
                ) from None
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status in (400, 409, 413, 415, 422):
                    await self._outbox.mark_terminal(
                        pending.event.event_id,
                        pending.payload_hash,
                        f"HTTP_{status}",
                    )
                elif 400 <= status < 500 and status not in (408, 429):
                    # Authentication, authorization, route and other integration
                    # failures are operator-fixable. Preserve the event, then fail
                    # the supervised delivery loop so capture cannot keep producing
                    # an unbounded backlog with broken credentials/configuration.
                    await self._reschedule(pending, f"HTTP_{status}")
                    raise OutboxDeliveryBlocked(
                        f"Backend integration rejected outbox delivery with HTTP {status}"
                    ) from None
                else:
                    await self._reschedule(pending, f"HTTP_{status}")
            except (httpx.TransportError, TimeoutError) as exc:
                await self._reschedule(pending, type(exc).__name__)
            except ValueError:
                # A malformed 2xx acknowledgement is ambiguous: the Backend may
                # already have committed the event. Retry the same idempotent event
                # instead of losing it or inventing a new event ID.
                await self._reschedule(pending, "BackendResponseError")
            else:
                await self._outbox.mark_delivered(
                    pending.event.event_id,
                    pending.payload_hash,
                )
            processed += 1
        return processed

    async def _reschedule(self, pending: PendingOutboxEvent, error_class: str) -> None:
        multiplier = 2 ** min(pending.attempt_count, 30)
        delay_seconds = min(
            self._retry_base.total_seconds() * multiplier,
            self._retry_max.total_seconds(),
        )
        await self._outbox.reschedule(
            pending.event.event_id,
            pending.payload_hash,
            delay=timedelta(seconds=delay_seconds),
            error_class=error_class,
        )


__all__ = [
    "OutboxDeliveryBlocked",
    "OutboxConflict",
    "OutboxCounts",
    "OutboxDispatcher",
    "OutboxEnqueueOutcome",
    "OutboxState",
    "PendingOutboxEvent",
    "SqliteEventOutbox",
]
