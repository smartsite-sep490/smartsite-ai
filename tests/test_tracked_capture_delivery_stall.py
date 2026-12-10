"""Offline regressions for bounded tracked LIVE capture during delayed Backend confirmation."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from email.parser import BytesParser
from email.policy import default as email_policy
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import FastAPI
from pydantic import SecretStr
from test_mf05_mf06_bundle_policy import PPE_REGION_ID, detection, scene_batch
from test_tracked_policy_pipeline import policy_bundle
from test_tracked_transport import packet

from smartsite_ai.camera_media_api import camera_media_router
from smartsite_ai.core.canonical_hash import compute_canonical_payload_hash
from smartsite_ai.core.region_configuration_store import RegionConfigurationStore
from smartsite_ai.domain.policy_configuration_bundle import CameraPolicyConfigurationBundle
from smartsite_ai.domain.tracked_observations import TrackedScopeTransitionRequired
from smartsite_ai.evidence.local_publisher import LocalEvidencePublisher
from smartsite_ai.ingestion.browser_uplink import (
    BROWSER_PUSH_MAX_FUTURE_SKEW_SECONDS,
    BrowserPushFrameError,
    BrowserPushFrameSource,
    BrowserUplinkFrameSource,
    HybridBrowserFrameSource,
    encode_browser_push_binary_frame,
)
from smartsite_ai.ingestion.config import StreamConfig
from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.ingestion.queue import PreviewFrameQueue
from smartsite_ai.ingestion.status import StreamState
from smartsite_ai.ingestion.worker import StreamWorker
from smartsite_ai.integrations.backend_client import BackendClient
from smartsite_ai.integrations.frame_evidence_upload import TrackedFrameEvidenceUploader
from smartsite_ai.integrations.outbox import (
    OutboxDeliveryBlocked,
    OutboxDispatcher,
    SqliteEventOutbox,
)
from smartsite_ai.pipelines import Mf05Mf06Pipeline, PpePipeline, RestrictedZonePipeline
from smartsite_ai.pipelines.analysis_frame import AnalysisFrame
from smartsite_ai.processing_worker import HeadlessCameraProcessingWorker, TrackedCapturePolicy
from smartsite_ai.runtime.analysis_preview import AnalysisPreviewObserver
from smartsite_ai.runtime.assembly import CameraPlan, assemble_sessions
from smartsite_ai.runtime.manifest import BoundCamera, CameraManifestEntry
from smartsite_ai.runtime.media_preview import CameraPreviewObserver
from smartsite_ai.tracking import IoUPersonTracker
from smartsite_ai.tracking.continuity import FrameContinuityPolicy

SITE_ID = "00000000-0000-4000-8000-000000000077"
PREVIEW_SECRET = SecretStr("stall-regression-preview-token-0123456789abcdef")


def _tiny_jpeg_bytes(width: int = 64, height: int = 48) -> bytes:
    from io import BytesIO

    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", (width, height), color=(32, 64, 96)).save(buf, format="JPEG")
    return buf.getvalue()


def _parse_multipart(request: httpx.Request) -> dict[str, bytes]:
    raw_headers = f"Content-Type: {request.headers['content-type']}\r\nMIME-Version: 1.0\r\n\r\n"
    message = BytesParser(policy=email_policy).parsebytes(
        raw_headers.encode("ascii") + request.content
    )
    parts: dict[str, bytes] = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if isinstance(name, str):
            payload = part.get_payload(decode=True)
            assert isinstance(payload, bytes)
            parts[name] = payload
    return parts


_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=UTC)
_ISO_INSTANT_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d{1,9}))?(Z|[+-]\d{2}:\d{2})$"
)


def _parse_captured_at_ns(raw: str) -> int:
    """Parse an RFC 3339 timestamp into exact UTC epoch nanoseconds without float drift."""
    match = _ISO_INSTANT_RE.fullmatch(raw)
    if match is None:
        raise ValueError(f"Unsupported capturedAt format: {raw!r}")
    base, frac, tz = match.groups()
    whole = datetime.fromisoformat(f"{base}{tz}").astimezone(UTC)
    delta = whole - _EPOCH_UTC
    whole_seconds = delta.days * 86_400 + delta.seconds
    frac_ns = int((frac or "").ljust(9, "0"))
    return whole_seconds * 1_000_000_000 + frac_ns


@dataclass(slots=True)
class _SegmentHead:
    segment_id: str
    scope_sha256: str
    state: Literal["ACTIVE", "RETIRED"]
    event_id: str | None
    person_observation_index: int | None
    sequence_number: int | None
    captured_at_ns: int | None


@dataclass(frozen=True, slots=True)
class _PredecessorRecord:
    segment_id: str
    scope_sha256: str
    sequence_number: int
    frame_id: str


@dataclass(frozen=True, slots=True)
class _StoredEventRecord:
    payload_hash: str
    context_hash: str
    binding_hash: str
    scope_sha256: str
    frame_id: str
    sequence_number: int
    part_index: int
    part_count: int


@dataclass(slots=True)
class _StoredFrame:
    frame_id: str
    event_id: str
    order_index: int
    sequence_number: int
    captured_at_ns: int
    event: dict
    receipt: dict
    pending_until: datetime
    state: Literal["PENDING_PARTS", "PENDING_PREDECESSOR", "SEALED", "REVIEW_ONLY"]
    reason: str | None = None
    seal: dict | None = None
    source_gap_recorded: bool = False


class _StrictContinuityBackend:
    """Bounded offline Backend model for single-part tracked continuity and admission tests.

    Faithfully models Backend's single-part storage/admission protocol from
    tracked-head-plan.ts, tracked-frame-storage.ts, tracked-frame-parts.ts,
    tracked-frame-admission.ts, tracked-frame-delivery.service.ts, and
    tracked-frame-result.controller.ts:
    - Explicitly rejects unsupported multi-part frames (partCount != 1 or partIndex != 0).
    - Enforces 409 CONFLICT on storage idempotency mismatches, frame/sequence collisions,
      sealed-frame mutations, and intra-frame subject/retirement overlap.
    - Separates global watermark/64-frame PENDING_PREDECESSOR (SOURCE_GAP), EARLIER_PENDING,
      and LATE_SOURCE_SEQUENCE from per-segment 2000ms REVIEW_ONLY (CAPTURE_GAP_EXCEEDED),
      CAPTURE_REWIND, persistent ACTIVE/RETIRED/tombstone segments, and predecessor forks.
    - Models exact /process wire responses (TRACKED_FRAME_CHECKED / REVIEW_ONLY / 404),
      ascending pending recovery, and pendingUntil expiry (PREDECESSOR_EXPIRED / PARTS_EXPIRED).
    """

    def __init__(
        self,
        *,
        scope_sha256: str,
        context,
        delay_frame_index: int | None = 1,
        delay_seconds: float = 3.0,
        max_source_sequence_gap: int = 64,
        max_capture_gap_ms: int = 2000,
        pending_ttl_seconds: float = 90.0,
        clock: Callable[[], datetime] | None = None,
        force_review_only_index: int | None = None,
        never_seal_index: int | None = None,
    ) -> None:
        self._scope = scope_sha256
        self._context = context
        self._delay_frame_index = delay_frame_index
        self._delay_seconds = delay_seconds
        self._max_seq_gap = max_source_sequence_gap
        self._max_capture_gap_ms = max_capture_gap_ms
        self._pending_ttl_seconds = pending_ttl_seconds
        self._clock = clock or (lambda: datetime.now(UTC))
        self._force_review_only_index = force_review_only_index
        self._never_seal_index = never_seal_index

        self.delivered_events: list[dict] = []
        self.sealed_events: list[dict] = []
        self.source_gap_events: list[dict] = []
        self.review_only_events: list[tuple[dict, str]] = []
        self.conflict_responses = 0
        self.process_calls = 0
        self.evidence_uploads = 0
        self.delay_started = asyncio.Event()
        self.delay_finished = asyncio.Event()
        self.first_deliver_received = asyncio.Event()

        self._stored_events: dict[str, _StoredEventRecord] = {}
        self._frames: dict[str, _StoredFrame] = {}
        self._seq_to_frame_id: dict[int, str] = {}
        self._watermark_seq: int | None = None
        self._segments: dict[str, _SegmentHead] = {}
        self._predecessors: dict[tuple[str, int], _PredecessorRecord] = {}

    def _conflict(self) -> httpx.Response:
        self.conflict_responses += 1
        return httpx.Response(
            409,
            json={"code": "CONFLICT", "message": "Tracked raw storage is unavailable"},
        )

    def _terminalize(self, frame: _StoredFrame, reason: str) -> tuple[str, str]:
        frame.state = "REVIEW_ONLY"
        frame.reason = reason
        self.review_only_events.append((frame.event, reason))
        return ("REVIEW_ONLY", reason)

    def _validate_single_part_invariants(self, event: dict, event_id: str) -> bool:
        """Subset of inspectTrackedFrameParts invariants for single-part frames."""
        continuity = event["continuity"]
        observations = event["observations"]
        retired_reasons: dict[str, str] = {}
        for item in continuity.get("retiredSegments", []):
            seg_id = item["segmentId"].lower()
            if seg_id in retired_reasons and retired_reasons[seg_id] != item["reason"]:
                return False
            retired_reasons.setdefault(seg_id, item["reason"])

        seen_subjects: set[str] = set()
        seen_tracks: dict[int, str] = {}
        seen_predecessors: dict[tuple[str, int], str] = {}
        for claim in continuity["subjects"]:
            seg_id = claim["segmentId"].lower()
            if seg_id in seen_subjects or seg_id in retired_reasons:
                return False
            seen_subjects.add(seg_id)
            obs_idx = claim["personObservationIndex"]
            if not (0 <= obs_idx < len(observations)):
                return False
            track_id = observations[obs_idx]["trackId"]
            if track_id in seen_tracks and seen_tracks[track_id] != seg_id:
                return False
            seen_tracks[track_id] = seg_id
            link = claim["link"]
            if link["kind"] == "CONTINUE":
                prev_event = link["previousEventId"].lower()
                prev_key = (prev_event, link["previousPersonObservationIndex"])
                if prev_event == event_id:
                    return False
                if prev_key in seen_predecessors and seen_predecessors[prev_key] != seg_id:
                    return False
                seen_predecessors[prev_key] = seg_id
        return True

    def _admit(self, frame: _StoredFrame) -> tuple[str, dict | str]:
        """Pure-then-commit admission mirroring tracked-frame-admission and tracked-head-plan."""
        if frame.state == "SEALED":
            assert frame.seal is not None
            return ("SEALED", frame.seal)
        if frame.state == "REVIEW_ONLY":
            assert frame.reason is not None
            return ("REVIEW_ONLY", frame.reason)

        now = self._clock()
        if now >= frame.pending_until:
            reason = (
                "PREDECESSOR_EXPIRED" if frame.state == "PENDING_PREDECESSOR" else "PARTS_EXPIRED"
            )
            return self._terminalize(frame, reason)

        if self._never_seal_index is not None and frame.order_index == self._never_seal_index:
            frame.state = "PENDING_PREDECESSOR"
            frame.reason = "EARLIER_PENDING"
            return ("PENDING_PREDECESSOR", "EARLIER_PENDING")

        seq = frame.sequence_number
        if self._watermark_seq is not None and seq <= self._watermark_seq:
            return self._terminalize(frame, "LATE_SOURCE_SEQUENCE")

        earlier_pending = any(
            other.frame_id != frame.frame_id
            and other.state in ("PENDING_PARTS", "PENDING_PREDECESSOR")
            and other.sequence_number < seq
            for other in self._frames.values()
        )
        if earlier_pending:
            frame.state = "PENDING_PREDECESSOR"
            frame.reason = "EARLIER_PENDING"
            return ("PENDING_PREDECESSOR", "EARLIER_PENDING")

        if self._watermark_seq is not None and seq - self._watermark_seq > self._max_seq_gap:
            frame.state = "PENDING_PREDECESSOR"
            frame.reason = "SOURCE_GAP"
            if not frame.source_gap_recorded:
                frame.source_gap_recorded = True
                self.source_gap_events.append(frame.event)
            return ("PENDING_PREDECESSOR", "SOURCE_GAP")

        continuity = frame.event["continuity"]
        planned_subjects: list[tuple[str, dict]] = []
        for claim in continuity["subjects"]:
            seg_id = claim["segmentId"].lower()
            head = self._segments.get(seg_id)
            if head is not None and head.scope_sha256 != self._scope:
                return self._terminalize(frame, "SEGMENT_SCOPE_CONFLICT")
            if head is not None and head.state == "RETIRED":
                return self._terminalize(frame, "SEGMENT_RETIRED")
            link = claim["link"]
            if link["kind"] == "START":
                if head is not None:
                    return self._terminalize(frame, "SEGMENT_ALREADY_EXISTS")
                planned_subjects.append(("START", claim))
                continue

            prev_event = link["previousEventId"].lower()
            prev_obs = link["previousPersonObservationIndex"]
            exact = (
                head is not None
                and head.event_id == prev_event
                and head.person_observation_index == prev_obs
            )
            if not exact:
                prior = self._predecessors.get((prev_event, prev_obs))
                if prior is None:
                    frame.state = "PENDING_PREDECESSOR"
                    frame.reason = "MISSING_PREDECESSOR"
                    return ("PENDING_PREDECESSOR", "MISSING_PREDECESSOR")
                if (
                    prior.segment_id != seg_id
                    or prior.scope_sha256 != self._scope
                    or prior.sequence_number >= seq
                ):
                    return self._terminalize(frame, "INVALID_PREDECESSOR")
                prior_frame = self._frames[prior.frame_id]
                if prior_frame.state == "REVIEW_ONLY":
                    return self._terminalize(frame, "PREDECESSOR_REJECTED")
                if prior_frame.state in ("PENDING_PARTS", "PENDING_PREDECESSOR") and (
                    head is None
                    or (
                        head.sequence_number is not None
                        and prior.sequence_number > head.sequence_number
                    )
                ):
                    frame.state = "PENDING_PREDECESSOR"
                    frame.reason = "MISSING_PREDECESSOR"
                    return ("PENDING_PREDECESSOR", "MISSING_PREDECESSOR")
                return self._terminalize(
                    frame, "PREDECESSOR_FORK" if head is not None else "HEAD_UNAVAILABLE"
                )

            assert head is not None
            if head.sequence_number is None or head.captured_at_ns is None:
                return self._terminalize(frame, "HEAD_UNAVAILABLE")
            if head.sequence_number >= seq:
                return self._terminalize(frame, "LATE_SOURCE_SEQUENCE")
            if frame.captured_at_ns < head.captured_at_ns:
                return self._terminalize(frame, "CAPTURE_REWIND")
            if frame.captured_at_ns - head.captured_at_ns > self._max_capture_gap_ms * 1_000_000:
                return self._terminalize(frame, "CAPTURE_GAP_EXCEEDED")
            planned_subjects.append(("CONTINUE", claim))

        planned_retirements: list[tuple[str, bool]] = []
        seen_retire_ids: set[str] = set()
        for retired in continuity.get("retiredSegments", []):
            seg_id = retired["segmentId"].lower()
            if seg_id in seen_retire_ids:
                continue
            seen_retire_ids.add(seg_id)
            head = self._segments.get(seg_id)
            if head is not None and head.scope_sha256 != self._scope:
                return self._terminalize(frame, "SEGMENT_SCOPE_CONFLICT")
            if head is not None and head.state == "RETIRED":
                continue
            if head is not None and head.captured_at_ns is None:
                return self._terminalize(frame, "HEAD_UNAVAILABLE")
            if head is not None and frame.captured_at_ns < head.captured_at_ns:
                return self._terminalize(frame, "CAPTURE_REWIND")
            planned_retirements.append((retired["segmentId"], head is None))

        # Plan is READY: commit seal, watermark, active heads, and retirements/tombstones.
        subjects_out = [
            {
                "segmentId": claim["segmentId"],
                "eventId": frame.event["eventId"],
                "personObservationIndex": claim["personObservationIndex"],
            }
            for _kind, claim in planned_subjects
        ]
        retired_ids = [seg_id for seg_id, _tombstone in planned_retirements]
        seal = {
            "kind": "ADMITTED_TRACKED_FRAME",
            "scopeSha256": self._scope,
            "sequenceNumber": frame.event["framePartition"]["sequenceNumber"],
            "subjects": subjects_out,
            "retiredSegmentIds": retired_ids,
        }
        self._watermark_seq = seq
        for _kind, claim in planned_subjects:
            seg_id = claim["segmentId"].lower()
            self._segments[seg_id] = _SegmentHead(
                segment_id=seg_id,
                scope_sha256=self._scope,
                state="ACTIVE",
                event_id=frame.event_id,
                person_observation_index=claim["personObservationIndex"],
                sequence_number=seq,
                captured_at_ns=frame.captured_at_ns,
            )
        for seg_raw, tombstone in planned_retirements:
            seg_id = seg_raw.lower()
            if tombstone:
                self._segments[seg_id] = _SegmentHead(
                    segment_id=seg_id,
                    scope_sha256=self._scope,
                    state="RETIRED",
                    event_id=None,
                    person_observation_index=None,
                    sequence_number=None,
                    captured_at_ns=None,
                )
            else:
                self._segments[seg_id].state = "RETIRED"

        frame.state = "SEALED"
        frame.reason = None
        frame.seal = seal
        self.sealed_events.append(frame.event)
        return ("SEALED", seal)

    def _recover_pending(self) -> None:
        """Re-evaluate pending frames in ascending (sequenceNumber, eventId) order."""
        candidates = sorted(
            (
                frame
                for frame in self._frames.values()
                if frame.state in ("PENDING_PARTS", "PENDING_PREDECESSOR")
            ),
            key=lambda item: (item.sequence_number, item.event_id),
        )
        for candidate in candidates:
            self._admit(candidate)

    async def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/tracked-parts/evidence"):
            self.evidence_uploads += 1
            parts = _parse_multipart(request)
            original = json.loads(parts["event"].decode("utf-8"))
            digest = compute_canonical_payload_hash(original)
            sha = hashlib.sha256(parts["frame"]).hexdigest()
            return httpx.Response(
                200,
                json={
                    "schemaVersion": "1.0.0",
                    "kind": "EVIDENCE_STORED",
                    "eventId": original["eventId"],
                    "payloadHash": digest,
                    "bindingHash": self._context.binding_hash(digest),
                    "sha256": sha,
                },
            )

        if request.method == "POST" and request.url.path.endswith("/process"):
            if request.url.query or request.content:
                return httpx.Response(
                    400, json={"code": "INVALID_REQUEST", "message": "Unexpected body or query"}
                )
            frame_id = request.url.path.rsplit("/", 2)[-2].lower()
            frame = self._frames.get(frame_id)
            if frame is None:
                return httpx.Response(404, json={"code": "NOT_FOUND"})
            self.process_calls += 1
            kind, _payload = self._admit(frame)
            if kind in ("PENDING_PARTS", "PENDING_PREDECESSOR"):
                self._recover_pending()
            if kind == "REVIEW_ONLY":
                return httpx.Response(
                    200,
                    json={"kind": "TRACKED_FRAME_CHECKED", "frame": {"status": "REVIEW_ONLY"}},
                )
            return httpx.Response(200, json={"kind": "TRACKED_FRAME_CHECKED"})

        if request.method == "GET" and request.url.path.endswith("/result"):
            frame_id = request.url.path.rsplit("/", 2)[-2].lower()
            frame = self._frames.get(frame_id)
            if frame is None or frame.state != "SEALED" or frame.seal is None:
                return httpx.Response(404, json={"code": "NOT_READY"})
            return httpx.Response(200, json=frame.seal)

        assert request.url.path.endswith("/tracked-parts/deliver")
        envelope = json.loads(request.content)
        original = envelope["event"]
        envelope_context = envelope["context"]
        partition = original["framePartition"]
        part_index = partition["partIndex"]
        part_count = partition["partCount"]
        if (
            type(part_index) is not int
            or type(part_count) is not int
            or part_index != 0
            or part_count != 1
        ):
            raise AssertionError(
                "Bounded stall backend fake only models single-part frames "
                f"(got partIndex={part_index!r}, partCount={part_count!r})"
            )

        event_id = original["eventId"].lower()
        frame_id = partition["frameId"].lower()
        seq = int(partition["sequenceNumber"])
        captured_at_ns = _parse_captured_at_ns(original["capturedAt"])
        digest = compute_canonical_payload_hash(original)
        context_hash = compute_canonical_payload_hash(envelope_context)
        binding_hash = self._context.binding_hash(digest)
        receipt = {
            "kind": "RAW_STORED",
            "eventId": original["eventId"],
            "payloadHash": digest,
            "bindingHash": binding_hash,
        }

        existing_event = self._stored_events.get(event_id)
        if existing_event is not None:
            expected_record = _StoredEventRecord(
                payload_hash=digest,
                context_hash=context_hash,
                binding_hash=binding_hash,
                scope_sha256=self._scope,
                frame_id=frame_id,
                sequence_number=seq,
                part_index=part_index,
                part_count=part_count,
            )
            if existing_event != expected_record:
                return self._conflict()
            frame = self._frames[frame_id]
        else:
            if frame_id in self._frames or seq in self._seq_to_frame_id:
                return self._conflict()
            if not self._validate_single_part_invariants(original, event_id):
                return self._conflict()

            order_index = len(self._frames) + 1
            now = self._clock()
            pending_until = now + timedelta(seconds=self._pending_ttl_seconds)
            initial_reason: str | None = None
            if original["continuity"]["coverage"]["status"] != "COMPLETE":
                initial_reason = "INCOMPLETE_COVERAGE"
            elif (
                self._force_review_only_index is not None
                and order_index == self._force_review_only_index
            ):
                initial_reason = "SOURCE_REVIEW_ONLY"
            elif self._watermark_seq is not None and seq <= self._watermark_seq:
                initial_reason = "LATE_SOURCE_SEQUENCE"

            frame = _StoredFrame(
                frame_id=frame_id,
                event_id=event_id,
                order_index=order_index,
                sequence_number=seq,
                captured_at_ns=captured_at_ns,
                event=original,
                receipt=receipt,
                pending_until=pending_until,
                state="REVIEW_ONLY" if initial_reason is not None else "PENDING_PARTS",
                reason=initial_reason,
            )
            if initial_reason is not None:
                self.review_only_events.append((original, initial_reason))

            self._stored_events[event_id] = _StoredEventRecord(
                payload_hash=digest,
                context_hash=context_hash,
                binding_hash=binding_hash,
                scope_sha256=self._scope,
                frame_id=frame_id,
                sequence_number=seq,
                part_index=part_index,
                part_count=part_count,
            )
            self._frames[frame_id] = frame
            self._seq_to_frame_id[seq] = frame_id
            for claim in original["continuity"]["subjects"]:
                self._predecessors[(event_id, claim["personObservationIndex"])] = (
                    _PredecessorRecord(
                        segment_id=claim["segmentId"].lower(),
                        scope_sha256=self._scope,
                        sequence_number=seq,
                        frame_id=frame_id,
                    )
                )
            self.delivered_events.append(original)

        self.first_deliver_received.set()

        if (
            self._delay_frame_index is not None
            and frame.order_index == self._delay_frame_index
            and self._delay_seconds > 0
        ):
            self.delay_started.set()
            await asyncio.sleep(self._delay_seconds)
            self.delay_finished.set()

        kind, payload = self._admit(frame)
        if kind == "PENDING_PREDECESSOR":
            self._recover_pending()
            kind, payload = self._admit(frame)

        if kind == "SEALED":
            frame_out: dict = {"status": "SEALED", "result": payload}
        elif kind == "REVIEW_ONLY":
            frame_out = {"status": "REVIEW_ONLY", "reason": payload}
        else:
            frame_out = {"status": "PENDING", "reason": payload}
        return httpx.Response(
            200,
            json={
                "schemaVersion": "1.0.0",
                "kind": "TRACKED_PART_DELIVERED",
                "receipt": frame.receipt,
                "frame": frame_out,
            },
        )


class _FastPersonMissingDetector:
    def __init__(self, template, *, delay_seconds: float = 0.005) -> None:
        self._template = template
        self._delay = delay_seconds
        self.detected_sequences: list[int] = []

    async def detect(self, source: FrameEnvelope):
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        self.detected_sequences.append(source.sequence_number)
        return self._template.model_copy(
            update={
                "stream_id": source.stream_id,
                "session_id": source.session_id,
                "camera_external_id": source.camera_external_id,
                "sequence_number": source.sequence_number,
                "captured_at": source.captured_at,
                "frame_width": source.width,
                "frame_height": source.height,
                "detections": (
                    self._template.detections[0],
                    detection("no-hardhat", (0.40, 0.22, 0.48, 0.30)),
                ),
            }
        )


async def _push_browser_frames(
    push_source: BrowserPushFrameSource,
    *,
    lease_id: UUID,
    stop_event: asyncio.Event,
    interval_seconds: float = 0.04,
    start_seq: int = 3927,
    clock: Callable[[], datetime] | None = None,
    max_frames: int | None = None,
) -> list[int]:
    """Drive a realistic browser latest-only push source (~25fps by default)."""
    wall_clock = clock or (lambda: datetime.now(UTC))
    jpeg = _tiny_jpeg_bytes(64, 48)
    pushed: list[int] = []
    seq = start_seq
    last_captured_at: datetime | None = None
    started = time.monotonic()
    while (
        not stop_event.is_set()
        and push_source.is_connected
        and (max_frames is None or len(pushed) < max_frames)
    ):
        now_utc = wall_clock()
        captured_at = (
            now_utc
            if last_captured_at is None
            else max(now_utc, last_captured_at + timedelta(milliseconds=1))
        )
        payload = encode_browser_push_binary_frame(
            lease_id=lease_id,
            sequence=seq,
            captured_at=captured_at.isoformat().replace("+00:00", "Z"),
            width=64,
            height=48,
            jpeg_bytes=jpeg,
        )
        try:
            await push_source.push_payload(payload)
        except Exception:
            break
        last_captured_at = captured_at
        pushed.append(seq)
        seq += 1
        if max_frames is not None and len(pushed) >= max_frames:
            break
        target = started + len(pushed) * interval_seconds
        delay = target - time.monotonic()
        if delay > 0:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop_event.wait(), timeout=delay)
    return pushed


async def _tracked_fixture(tmp_path: Path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    bundle = policy_bundle(outside=True)
    store = RegionConfigurationStore(allow_policy_v2=True)
    await store.apply_bundle(bundle)
    template = scene_batch()
    _, old_ctx, old_cred, *_ = packet()
    context = old_ctx.model_copy(
        update={
            "camera_id": bundle.camera_id,
            "stream_session_id": str(template.session_id),
            "configuration_version": bundle.configuration_version,
            "view_revision": bundle.view_revision,
            "bundle_sha256": bundle.bundle_sha256,
            "source_kind": "LIVE",
        }
    )
    credential = old_cred.model_copy(
        update={
            "camera_id": bundle.camera_id,
            "stream_session_id": str(template.session_id),
            "expires_at": (datetime.now(UTC) + timedelta(minutes=10)).strftime(
                "%Y-%m-%dT%H:%M:%S.%f"
            )[:-3]
            + "Z",
        }
    )
    scope = compute_canonical_payload_hash(
        {
            **context.model_dump(by_alias=True, exclude={"schema_version", "receipt_command_id"}),
            "siteId": SITE_ID,
            "profileSha256": "b" * 64,
        }
    )
    outbox = SqliteEventOutbox(
        tmp_path / "outbox.sqlite",
        tracked_initial_result_delay=timedelta(0),
    )
    publisher = LocalEvidencePublisher(root_dir=tmp_path, bind_content_hash=True)
    return SimpleNamespace(
        bundle=bundle,
        store=store,
        template=template,
        context=context,
        credential=credential,
        scope=scope,
        outbox=outbox,
        publisher=publisher,
    )


@pytest.mark.anyio
@pytest.mark.parametrize("detect_ahead", [False, True])
async def test_delayed_3s_backend_confirmation_preserves_browser_continuity_and_fresh_preview(
    tmp_path: Path,
    detect_ahead: bool,
) -> None:
    """Reproduce the deployed 3s confirmation delay on a ~25fps browser latest-only source.

    Before the fix, confirm_tracked_before_capture=True blocks _capture_frames for the
    full 3.0s confirmation, causing the next captured frame to jump >64 source frames and
    >2000ms (FRAME_DISCONTINUITY -> Backend SOURCE_GAP -> indefinite stall) and causing
    /v1/realtime/preview/latest to return 503.
    """
    fix = await _tracked_fixture(tmp_path)
    continuity = FrameContinuityPolicy(
        max_source_sequence_gap=64, max_capture_gap=timedelta(milliseconds=2000)
    )
    push_source = BrowserPushFrameSource(
        stream_id=fix.template.stream_id,
        camera_external_id=fix.bundle.camera_external_id,
        session_id=fix.template.session_id,
        read_timeout_seconds=5.0,
    )
    preview_queue = PreviewFrameQueue()
    stream = StreamWorker(
        StreamConfig(
            stream_id=fix.template.stream_id,
            camera_external_id=fix.bundle.camera_external_id,
            source_url="browser://lease",
            is_live=True,
            max_queue_size=1,
            max_consecutive_failures=1,
        ),
        source=push_source,
        preview_frames=preview_queue,
        browser_uplink_session_id=fix.template.session_id,
    )

    async def current_bundle(_: AnalysisFrame) -> bool:
        return (await fix.store.get_bundle(fix.bundle.camera_external_id)) is fix.bundle

    analysis_observer = AnalysisPreviewObserver(
        fix.bundle.camera_external_id, current=current_bundle
    )
    raw_observer = CameraPreviewObserver(
        fix.bundle.camera_external_id,
        preview_queue,
        source_kind="LIVE",
        is_streaming=lambda: stream.snapshot().state == StreamState.STREAMING,
        analysis=analysis_observer,
    )
    app = FastAPI()
    app.include_router(
        camera_media_router({fix.bundle.camera_external_id: raw_observer}, PREVIEW_SECRET)
    )

    backend = _StrictContinuityBackend(
        scope_sha256=fix.scope,
        context=fix.context,
        delay_frame_index=1,
        delay_seconds=3.0,
    )
    detector = _FastPersonMissingDetector(fix.template, delay_seconds=0.005)
    tracked_pipeline = Mf05Mf06Pipeline(
        tracker=IoUPersonTracker(continuity_policy=continuity),
        ppe=PpePipeline(),
        zones=RestrictedZonePipeline(continuity_policy=continuity),
        ppe_region_id=PPE_REGION_ID,
        tracked_v17=True,
    )
    stop_push = asyncio.Event()
    analysis_samples: list[tuple[int, str | None, str | None]] = []

    async with (
        BackendClient(
            "https://backend.example",
            "synthetic-service",
            transport=httpx.MockTransport(backend.handle),
        ) as backend_client,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://preview.test",
            headers={"Authorization": f"Bearer {PREVIEW_SECRET.get_secret_value()}"},
        ) as preview_client,
    ):
        dispatcher = OutboxDispatcher(
            fix.outbox,
            backend_client,
            generation_credential=fix.credential,
            tracked_batch_limit=4,
            tracked_evidence_upload=TrackedFrameEvidenceUploader(backend_client, tmp_path),
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=detector,
            pipeline=tracked_pipeline,
            ppe_region_id=fix.bundle.regions[0].region_id,
            configurations=fix.store,
            outbox=fix.outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=0.05,
            evidence_publisher=fix.publisher,
            delivery_context_provider=lambda _b, _f, _k: asyncio.sleep(0, result=fix.context),
            tracked_capture=TrackedCapturePolicy(
                credential=fix.credential,
                site_id=SITE_ID,
                profile_sha256="b" * 64,
                pending_seconds=30.0,
                predecessor_wait_seconds=10.0,
                max_pending=4,
                max_bytes=500_000,
                continuity_policy=continuity,
            ),
            confirm_tracked_before_capture=True,
            tracked_detect_ahead=detect_ahead,
            analysis_observer=analysis_observer.offer,
        )

        await raw_observer.start()
        worker_task = asyncio.create_task(worker.run())
        # Wait briefly until StreamWorker connects push_source before pushing frames.
        connect_deadline = time.monotonic() + 2.0
        while not push_source.is_connected and time.monotonic() < connect_deadline:
            await asyncio.sleep(0.01)
        assert push_source.is_connected
        push_source.mark_ws_connected()
        push_task = asyncio.create_task(
            _push_browser_frames(
                push_source,
                lease_id=fix.template.session_id,
                stop_event=stop_push,
                interval_seconds=0.04,
                start_seq=3927,
            )
        )
        try:
            await asyncio.wait_for(backend.delay_started.wait(), timeout=2.0)
            # Sample preview every 250ms across the 3.0s Backend stall and post-recovery.
            sample_deadline = time.monotonic() + 4.2
            while time.monotonic() < sample_deadline:
                resp = await preview_client.get(
                    f"/v1/realtime/preview/latest?cameraExternalId={fix.bundle.camera_external_id}"
                )
                if resp.status_code == 200:
                    frame = resp.json()["frame"]
                    analysis_samples.append((200, frame["sequenceNumber"], frame["capturedAt"]))
                else:
                    analysis_samples.append((resp.status_code, None, None))
                await asyncio.sleep(0.25)
            await asyncio.wait_for(backend.delay_finished.wait(), timeout=3.0)
            # Allow recovery frames to deliver and seal cleanly.
            recovery_deadline = time.monotonic() + 2.0
            while len(backend.sealed_events) < 5 and time.monotonic() < recovery_deadline:
                await asyncio.sleep(0.05)
        finally:
            stop_push.set()
            await asyncio.gather(push_task, return_exceptions=True)
            await stream.stop()
            result = await asyncio.wait_for(worker_task, timeout=6.0)
            if not await raw_observer.stop():
                await raw_observer.wait_for_release()

    assert backend.source_gap_events == [], (
        f"Delayed confirmation triggered SOURCE_GAP on Backend: {backend.source_gap_events}"
    )
    assert len(backend.sealed_events) == result.frames_processed >= 5
    sealed_seqs = [int(ev["framePartition"]["sequenceNumber"]) for ev in backend.sealed_events]
    sealed_times = [datetime.fromisoformat(ev["capturedAt"]) for ev in backend.sealed_events]
    assert sealed_seqs == sorted(set(sealed_seqs))
    assert all(b - a <= 64 for a, b in zip(sealed_seqs, sealed_seqs[1:], strict=False)), (
        f"Sequence gap exceeded 64 frames: {sealed_seqs}"
    )
    assert all(
        (b - a).total_seconds() * 1000.0 <= 2000.0
        for a, b in zip(sealed_times, sealed_times[1:], strict=False)
    ), "Capture gap exceeded 2000ms"

    # Every subject stays on the exact same continuous segment (no FRAME_DISCONTINUITY).
    segment_ids = {ev["continuity"]["subjects"][0]["segmentId"] for ev in backend.sealed_events}
    assert len(segment_ids) == 1
    assert all(ev["continuity"]["retiredSegments"] == [] for ev in backend.sealed_events)
    assert not await fix.outbox.has_pending_tracked_frame(fix.credential)

    # Preview stayed fresh (no 503 after initial frame appeared).
    first_200 = next(i for i, (code, _, _) in enumerate(analysis_samples) if code == 200)
    post_warmup_503 = [code for code, _, _ in analysis_samples[first_200:] if code == 503]
    assert post_warmup_503 == [], f"Analyzed preview stalled to 503: {analysis_samples}"


@pytest.mark.anyio
async def test_assembled_runtime_with_request_progress_and_detect_ahead_survives_3s_delay(
    tmp_path: Path,
) -> None:
    """Verify full assemble_sessions wiring (request_progress + combined + detect_ahead)."""
    fix = await _tracked_fixture(tmp_path)
    cred_path = tmp_path / "generation.json"
    cred_path.write_text(fix.credential.model_dump_json(by_alias=True), encoding="utf-8")
    ev_dir = tmp_path / "evidence"
    ev_dir.mkdir()
    entry = CameraManifestEntry.model_validate(
        {
            "streamId": fix.template.stream_id,
            "cameraId": fix.bundle.camera_id,
            "cameraExternalId": fix.bundle.camera_external_id,
            "ppeRegionId": fix.bundle.regions[0].region_id,
            "source": {"kind": "browser"},
            "live": True,
            "outbox": str(tmp_path / "assembled.sqlite"),
            "generationCredentialFile": str(cred_path),
            "evidenceDir": str(ev_dir),
            "trackedV17": {
                "siteId": SITE_ID,
                "profileSha256": "b" * 64,
                "pendingSeconds": 30.0,
                "predecessorWaitSeconds": 10.0,
                "maxPending": 4,
                "maxBytes": 500_000,
                "wireVersion": "1.7.0",
            },
            "sampledContinuity": {
                "maxSourceSequenceGap": 64,
                "maxCaptureGapMs": 2000,
            },
        }
    )
    bound_cam = BoundCamera(
        entry=entry,
        source="browser://lease",
        source_config=StreamConfig(
            stream_id=fix.template.stream_id,
            camera_external_id=fix.bundle.camera_external_id,
            source_url="browser://lease",
            is_live=True,
            max_queue_size=1,
            max_consecutive_failures=1,
        ),
        outbox=tmp_path / "assembled.sqlite",
        evidence_dir=ev_dir,
    )
    poller = SimpleNamespace(
        enable_generation_ack=lambda _src: None,
        ensure_fresh=lambda: None,
        snapshot_delivery_context=lambda _b, _f, _k: asyncio.sleep(0, result=fix.context),
    )
    plan = CameraPlan(
        bound=bound_cam,
        store=fix.store,
        poller=poller,  # type: ignore[arg-type]
        configuration_client=SimpleNamespace(),  # type: ignore[arg-type]
        generation=fix.credential,
    )
    push_source = BrowserPushFrameSource(
        stream_id=fix.template.stream_id,
        camera_external_id=fix.bundle.camera_external_id,
        session_id=fix.template.session_id,
        read_timeout_seconds=5.0,
    )
    fallback_source = BrowserUplinkFrameSource.from_frame_reader(
        lambda _after: asyncio.sleep(0, result=None),
        stream_id=fix.template.stream_id,
        camera_external_id=fix.bundle.camera_external_id,
        session_id=fix.template.session_id,
    )
    hybrid_source = HybridBrowserFrameSource(
        push_source=push_source,
        fallback_source=fallback_source,
        read_timeout_seconds=5.0,
    )
    backend = _StrictContinuityBackend(
        scope_sha256=fix.scope,
        context=fix.context,
        delay_frame_index=1,
        delay_seconds=3.0,
    )
    created_clients: list[BackendClient] = []

    def client_factory() -> BackendClient:
        client = BackendClient(
            "https://backend.example",
            "synthetic-service",
            transport=httpx.MockTransport(backend.handle),
        )
        created_clients.append(client)
        return client

    sessions = assemble_sessions(
        (plan,),
        _FastPersonMissingDetector(fix.template, delay_seconds=0.005),
        backend_client_factory=client_factory,
        source_factory=lambda _cfg: hybrid_source,
        evidence_max_bytes=1_048_576,
        delivery_interval_seconds=0.05,
        request_tracked_frame_progress=True,
        combined_tracked_frame_delivery=True,
        tracked_frame_detect_ahead=True,
    )
    worker = sessions[0].worker
    stop_push = asyncio.Event()
    worker_task = asyncio.create_task(worker.run())
    push_task: asyncio.Task[list[int]] | None = None
    try:
        connect_deadline = time.monotonic() + 2.0
        while not push_source.is_connected and time.monotonic() < connect_deadline:
            await asyncio.sleep(0.01)
        assert push_source.is_connected
        push_source.mark_ws_connected()
        push_task = asyncio.create_task(
            _push_browser_frames(
                push_source,
                lease_id=fix.template.session_id,
                stop_event=stop_push,
                interval_seconds=0.04,
                start_seq=100,
            )
        )
        await asyncio.wait_for(backend.delay_finished.wait(), timeout=6.0)
        deadline = time.monotonic() + 2.5
        while len(backend.sealed_events) < 5 and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
    finally:
        stop_push.set()
        if push_task is not None:
            await asyncio.gather(push_task, return_exceptions=True)
        await worker._stream.stop()
        result = await asyncio.wait_for(worker_task, timeout=6.0)
        for client in created_clients:
            await client.aclose()

    assert backend.source_gap_events == []
    assert backend.review_only_events == []
    assert backend.conflict_responses == 0
    assert len(backend.sealed_events) == result.frames_processed >= 5
    sealed_seqs = [int(ev["framePartition"]["sequenceNumber"]) for ev in backend.sealed_events]
    assert all(b - a <= 64 for a, b in zip(sealed_seqs, sealed_seqs[1:], strict=False))


@pytest.mark.anyio
async def test_policy_scope_change_during_delayed_spillover_fails_closed_and_rolls_back(
    tmp_path: Path,
) -> None:
    """Changed policy bundle during delayed spillover stops without committing under new scope."""
    fix = await _tracked_fixture(tmp_path)
    data = fix.bundle.model_dump(mode="json", by_alias=True)
    data.pop("bundleSha256")
    data["configurationVersion"] = fix.bundle.configuration_version + 1
    for region in data["regions"]:
        region["policyRevision"] = region["policyRevision"] + 1
    next_bundle = CameraPolicyConfigurationBundle.from_wire_bytes(
        json.dumps({**data, "bundleSha256": compute_canonical_payload_hash(data)}).encode("utf-8")
    )

    continuity = FrameContinuityPolicy(
        max_source_sequence_gap=64, max_capture_gap=timedelta(milliseconds=2000)
    )
    push_source = BrowserPushFrameSource(
        stream_id=fix.template.stream_id,
        camera_external_id=fix.bundle.camera_external_id,
        session_id=fix.template.session_id,
        read_timeout_seconds=5.0,
    )
    stream = StreamWorker(
        StreamConfig(
            stream_id=fix.template.stream_id,
            camera_external_id=fix.bundle.camera_external_id,
            source_url="browser://lease",
            is_live=True,
            max_queue_size=1,
            max_consecutive_failures=1,
        ),
        source=push_source,
        browser_uplink_session_id=fix.template.session_id,
    )
    backend = _StrictContinuityBackend(
        scope_sha256=fix.scope,
        context=fix.context,
        delay_frame_index=1,
        delay_seconds=3.0,
    )
    tracker = IoUPersonTracker(continuity_policy=continuity)
    zones = RestrictedZonePipeline(continuity_policy=continuity)
    pipe = Mf05Mf06Pipeline(
        tracker=tracker,
        ppe=PpePipeline(),
        zones=zones,
        ppe_region_id=PPE_REGION_ID,
        tracked_v17=True,
    )
    stop_push = asyncio.Event()

    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=httpx.MockTransport(backend.handle),
    ) as client:
        dispatcher = OutboxDispatcher(
            fix.outbox,
            client,
            generation_credential=fix.credential,
            tracked_batch_limit=4,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=_FastPersonMissingDetector(fix.template, delay_seconds=0.005),
            pipeline=pipe,
            ppe_region_id=fix.bundle.regions[0].region_id,
            configurations=fix.store,
            outbox=fix.outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=0.03,
            delivery_context_provider=lambda _b, _f, _k: asyncio.sleep(0, result=fix.context),
            tracked_capture=TrackedCapturePolicy(
                credential=fix.credential,
                site_id=SITE_ID,
                profile_sha256="b" * 64,
                pending_seconds=30.0,
                predecessor_wait_seconds=10.0,
                max_pending=4,
                max_bytes=500_000,
                continuity_policy=continuity,
            ),
            confirm_tracked_before_capture=True,
        )
        worker_task = asyncio.create_task(worker.run())
        while not push_source.is_connected:
            await asyncio.sleep(0.01)
        push_source.mark_ws_connected()
        push_task = asyncio.create_task(
            _push_browser_frames(
                push_source,
                lease_id=fix.template.session_id,
                stop_event=stop_push,
                interval_seconds=0.04,
                start_seq=1,
            )
        )
        try:
            deadline = time.monotonic() + 3.0
            while len(worker._live_staged_entries) < 1 and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            assert len(worker._live_staged_entries) >= 1
            await fix.store.apply_bundle(next_bundle)
            with pytest.raises(TrackedScopeTransitionRequired):
                await asyncio.wait_for(worker_task, timeout=3.0)
        finally:
            stop_push.set()
            await asyncio.gather(push_task, return_exceptions=True)

    first_seq = int(backend.delivered_events[0]["framePartition"]["sequenceNumber"])
    assert len(backend.delivered_events) == 1
    assert worker._last_tracked_sequence == first_seq
    assert tracker._last_sequence == first_seq
    assert zones._last_sequence == first_seq
    assert worker._active_snapshot is fix.bundle


@pytest.mark.anyio
async def test_high_fps_burst_bridges_before_64_frame_sequence_limit(tmp_path: Path) -> None:
    """Even when 64+ source frames arrive in <1s, sequence bridging keeps gaps <=64."""
    fix = await _tracked_fixture(tmp_path)
    continuity = FrameContinuityPolicy(
        max_source_sequence_gap=64, max_capture_gap=timedelta(milliseconds=2000)
    )
    push_source = BrowserPushFrameSource(
        stream_id=fix.template.stream_id,
        camera_external_id=fix.bundle.camera_external_id,
        session_id=fix.template.session_id,
        read_timeout_seconds=5.0,
    )
    stream = StreamWorker(
        StreamConfig(
            stream_id=fix.template.stream_id,
            camera_external_id=fix.bundle.camera_external_id,
            source_url="browser://lease",
            is_live=True,
            max_queue_size=1,
            max_consecutive_failures=1,
        ),
        source=push_source,
        browser_uplink_session_id=fix.template.session_id,
    )
    backend = _StrictContinuityBackend(
        scope_sha256=fix.scope,
        context=fix.context,
        delay_frame_index=1,
        delay_seconds=1.1,
    )
    stop_push = asyncio.Event()

    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=httpx.MockTransport(backend.handle),
    ) as client:
        dispatcher = OutboxDispatcher(
            fix.outbox,
            client,
            generation_credential=fix.credential,
            tracked_batch_limit=4,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=_FastPersonMissingDetector(fix.template, delay_seconds=0.002),
            pipeline=Mf05Mf06Pipeline(
                tracker=IoUPersonTracker(continuity_policy=continuity),
                ppe=PpePipeline(),
                zones=RestrictedZonePipeline(continuity_policy=continuity),
                ppe_region_id=PPE_REGION_ID,
                tracked_v17=True,
            ),
            ppe_region_id=fix.bundle.regions[0].region_id,
            configurations=fix.store,
            outbox=fix.outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=0.02,
            delivery_context_provider=lambda _b, _f, _k: asyncio.sleep(0, result=fix.context),
            tracked_capture=TrackedCapturePolicy(
                credential=fix.credential,
                site_id=SITE_ID,
                profile_sha256="b" * 64,
                pending_seconds=30.0,
                predecessor_wait_seconds=10.0,
                max_pending=4,
                max_bytes=500_000,
                continuity_policy=continuity,
            ),
            confirm_tracked_before_capture=True,
        )
        worker_task = asyncio.create_task(worker.run())
        connect_deadline = time.monotonic() + 2.0
        while not push_source.is_connected and time.monotonic() < connect_deadline:
            await asyncio.sleep(0.01)
        push_source.mark_ws_connected()
        # ~90fps burst -> ~100 frames during the 1.1s delay (>64 frames inside 0.7s).
        push_task = asyncio.create_task(
            _push_browser_frames(
                push_source,
                lease_id=fix.template.session_id,
                stop_event=stop_push,
                interval_seconds=0.011,
                start_seq=1,
            )
        )
        try:
            await asyncio.wait_for(backend.delay_finished.wait(), timeout=4.0)
            deadline = time.monotonic() + 2.0
            while len(backend.sealed_events) < 4 and time.monotonic() < deadline:
                await asyncio.sleep(0.03)
        finally:
            stop_push.set()
            await asyncio.gather(push_task, return_exceptions=True)
            await stream.stop()
            result = await asyncio.wait_for(worker_task, timeout=5.0)

    assert backend.source_gap_events == []
    assert len(backend.sealed_events) == result.frames_processed >= 4
    sealed_seqs = [int(ev["framePartition"]["sequenceNumber"]) for ev in backend.sealed_events]
    assert sealed_seqs[-1] - sealed_seqs[0] > 64
    assert all(b - a <= 64 for a, b in zip(sealed_seqs, sealed_seqs[1:], strict=False))


@pytest.mark.anyio
async def test_spillover_review_only_and_predecessor_timeout_rollback_and_keep_queue_bounded(
    tmp_path: Path,
) -> None:
    """Failure paths during delayed spillover fail closed, bound queue, and roll back cleanly."""
    # Case 1: REVIEW_ONLY during delayed spillover fails closed and rolls back uncommitted frames.
    fix1 = await _tracked_fixture(tmp_path / "review_only")
    continuity = FrameContinuityPolicy(
        max_source_sequence_gap=64, max_capture_gap=timedelta(milliseconds=2000)
    )
    push1 = BrowserPushFrameSource(
        stream_id=fix1.template.stream_id,
        camera_external_id=fix1.bundle.camera_external_id,
        session_id=fix1.template.session_id,
        read_timeout_seconds=5.0,
    )
    stream1 = StreamWorker(
        StreamConfig(
            stream_id=fix1.template.stream_id,
            camera_external_id=fix1.bundle.camera_external_id,
            source_url="browser://lease",
            is_live=True,
            max_queue_size=1,
            max_consecutive_failures=1,
        ),
        source=push1,
        browser_uplink_session_id=fix1.template.session_id,
    )
    backend1 = _StrictContinuityBackend(
        scope_sha256=fix1.scope,
        context=fix1.context,
        delay_frame_index=1,
        delay_seconds=1.3,
        force_review_only_index=1,
    )
    tracker1 = IoUPersonTracker(continuity_policy=continuity)
    zones1 = RestrictedZonePipeline(continuity_policy=continuity)
    pipe1 = Mf05Mf06Pipeline(
        tracker=tracker1,
        ppe=PpePipeline(),
        zones=zones1,
        ppe_region_id=PPE_REGION_ID,
        tracked_v17=True,
    )
    stop_push1 = asyncio.Event()

    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=httpx.MockTransport(backend1.handle),
    ) as client1:
        dispatcher1 = OutboxDispatcher(
            fix1.outbox,
            client1,
            generation_credential=fix1.credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        worker1 = HeadlessCameraProcessingWorker(
            stream=stream1,
            detector=_FastPersonMissingDetector(fix1.template, delay_seconds=0.005),
            pipeline=pipe1,
            ppe_region_id=fix1.bundle.regions[0].region_id,
            configurations=fix1.store,
            outbox=fix1.outbox,
            dispatcher=dispatcher1,
            delivery_interval_seconds=0.02,
            delivery_context_provider=lambda _b, _f, _k: asyncio.sleep(0, result=fix1.context),
            tracked_capture=TrackedCapturePolicy(
                credential=fix1.credential,
                site_id=SITE_ID,
                profile_sha256="b" * 64,
                pending_seconds=10.0,
                predecessor_wait_seconds=5.0,
                max_pending=2,
                max_bytes=500_000,
                continuity_policy=continuity,
            ),
            confirm_tracked_before_capture=True,
        )
        task1 = asyncio.create_task(worker1.run())
        while not push1.is_connected:
            await asyncio.sleep(0.01)
        push1.mark_ws_connected()
        push_task1 = asyncio.create_task(
            _push_browser_frames(
                push1,
                lease_id=fix1.template.session_id,
                stop_event=stop_push1,
                interval_seconds=0.04,
                start_seq=1,
            )
        )
        try:
            with pytest.raises(OutboxDeliveryBlocked, match="source recovery"):
                await asyncio.wait_for(task1, timeout=4.0)
        finally:
            stop_push1.set()
            await asyncio.gather(push_task1, return_exceptions=True)

    # Frame 1 was the only durably committed SQLite frame; bridged Frame 2 rolled back cleanly.
    first_seq = int(backend1.delivered_events[0]["framePartition"]["sequenceNumber"])
    assert worker1._last_tracked_sequence == first_seq
    assert tracker1._last_sequence == first_seq
    assert zones1._last_sequence == first_seq
    assert await fix1.outbox.has_pending_tracked_frame(fix1.credential)
    assert await fix1.outbox.read_tracked_predecessor(fix1.scope, str(first_seq)) is None

    # Case 2: Unsealed frame past predecessor_wait_seconds fails closed with bounded backlog.
    fix2 = await _tracked_fixture(tmp_path / "unsealed_timeout")
    push2 = BrowserPushFrameSource(
        stream_id=fix2.template.stream_id,
        camera_external_id=fix2.bundle.camera_external_id,
        session_id=fix2.template.session_id,
        read_timeout_seconds=5.0,
    )
    stream2 = StreamWorker(
        StreamConfig(
            stream_id=fix2.template.stream_id,
            camera_external_id=fix2.bundle.camera_external_id,
            source_url="browser://lease",
            is_live=True,
            max_queue_size=1,
            max_consecutive_failures=1,
        ),
        source=push2,
        browser_uplink_session_id=fix2.template.session_id,
    )
    backend2 = _StrictContinuityBackend(
        scope_sha256=fix2.scope,
        context=fix2.context,
        delay_frame_index=None,
        never_seal_index=1,
    )
    tracker2 = IoUPersonTracker(continuity_policy=continuity)
    zones2 = RestrictedZonePipeline(continuity_policy=continuity)
    pipe2 = Mf05Mf06Pipeline(
        tracker=tracker2,
        ppe=PpePipeline(),
        zones=zones2,
        ppe_region_id=PPE_REGION_ID,
        tracked_v17=True,
    )
    stop_push2 = asyncio.Event()
    max_observed_entries = 0

    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=httpx.MockTransport(backend2.handle),
    ) as client2:
        dispatcher2 = OutboxDispatcher(
            fix2.outbox,
            client2,
            generation_credential=fix2.credential,
            tracked_batch_limit=2,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        worker2 = HeadlessCameraProcessingWorker(
            stream=stream2,
            detector=_FastPersonMissingDetector(fix2.template, delay_seconds=0.005),
            pipeline=pipe2,
            ppe_region_id=fix2.bundle.regions[0].region_id,
            configurations=fix2.store,
            outbox=fix2.outbox,
            dispatcher=dispatcher2,
            delivery_interval_seconds=0.02,
            delivery_context_provider=lambda _b, _f, _k: asyncio.sleep(0, result=fix2.context),
            tracked_capture=TrackedCapturePolicy(
                credential=fix2.credential,
                site_id=SITE_ID,
                profile_sha256="b" * 64,
                pending_seconds=10.0,
                predecessor_wait_seconds=1.2,
                max_pending=2,
                max_bytes=500_000,
                continuity_policy=continuity,
            ),
            confirm_tracked_before_capture=True,
        )
        task2 = asyncio.create_task(worker2.run())
        while not push2.is_connected:
            await asyncio.sleep(0.01)
        push2.mark_ws_connected()
        push_task2 = asyncio.create_task(
            _push_browser_frames(
                push2,
                lease_id=fix2.template.session_id,
                stop_event=stop_push2,
                interval_seconds=0.04,
                start_seq=1,
            )
        )
        try:
            while not task2.done():
                max_observed_entries = max(max_observed_entries, len(worker2._live_staged_entries))
                await asyncio.sleep(0.02)
            with pytest.raises(TimeoutError, match="predecessor"):
                await task2
        finally:
            stop_push2.set()
            await asyncio.gather(push_task2, return_exceptions=True)

    # Queue capacity is bounded by max_pending=2 (+1 active staging entry = at most 3).
    assert max_observed_entries <= 3
    first_seq2 = int(backend2.delivered_events[0]["framePartition"]["sequenceNumber"])
    assert worker2._last_tracked_sequence == first_seq2
    assert tracker2._last_sequence == first_seq2
    assert zones2._last_sequence == first_seq2
    assert await fix2.outbox.has_pending_tracked_frame(fix2.credential)


@pytest.mark.anyio
async def test_cancellation_during_delayed_spillover_replays_cleanly_from_reopened_outbox(
    tmp_path: Path,
) -> None:
    """External cancellation mid-stall rolls back uncommitted bridges and keeps SQLite recovery."""
    fix = await _tracked_fixture(tmp_path)
    continuity = FrameContinuityPolicy(
        max_source_sequence_gap=64, max_capture_gap=timedelta(milliseconds=2000)
    )
    push_source = BrowserPushFrameSource(
        stream_id=fix.template.stream_id,
        camera_external_id=fix.bundle.camera_external_id,
        session_id=fix.template.session_id,
        read_timeout_seconds=5.0,
    )
    stream = StreamWorker(
        StreamConfig(
            stream_id=fix.template.stream_id,
            camera_external_id=fix.bundle.camera_external_id,
            source_url="browser://lease",
            is_live=True,
            max_queue_size=1,
            max_consecutive_failures=1,
        ),
        source=push_source,
        browser_uplink_session_id=fix.template.session_id,
    )
    backend = _StrictContinuityBackend(
        scope_sha256=fix.scope,
        context=fix.context,
        delay_frame_index=1,
        delay_seconds=3.0,
    )
    tracker = IoUPersonTracker(continuity_policy=continuity)
    zones = RestrictedZonePipeline(continuity_policy=continuity)
    pipe = Mf05Mf06Pipeline(
        tracker=tracker,
        ppe=PpePipeline(),
        zones=zones,
        ppe_region_id=PPE_REGION_ID,
        tracked_v17=True,
    )
    stop_push = asyncio.Event()

    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=httpx.MockTransport(backend.handle),
    ) as client:
        dispatcher = OutboxDispatcher(
            fix.outbox,
            client,
            generation_credential=fix.credential,
            tracked_batch_limit=4,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=_FastPersonMissingDetector(fix.template, delay_seconds=0.005),
            pipeline=pipe,
            ppe_region_id=fix.bundle.regions[0].region_id,
            configurations=fix.store,
            outbox=fix.outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=0.05,
            delivery_context_provider=lambda _b, _f, _k: asyncio.sleep(0, result=fix.context),
            tracked_capture=TrackedCapturePolicy(
                credential=fix.credential,
                site_id=SITE_ID,
                profile_sha256="b" * 64,
                pending_seconds=30.0,
                predecessor_wait_seconds=10.0,
                max_pending=4,
                max_bytes=500_000,
                continuity_policy=continuity,
            ),
            confirm_tracked_before_capture=True,
        )
        worker_task = asyncio.create_task(worker.run())
        while not push_source.is_connected:
            await asyncio.sleep(0.01)
        push_source.mark_ws_connected()
        push_task = asyncio.create_task(
            _push_browser_frames(
                push_source,
                lease_id=fix.template.session_id,
                stop_event=stop_push,
                interval_seconds=0.04,
                start_seq=1,
            )
        )
        try:
            # Wait until at least one bridged frame is queued behind delayed Frame 1.
            deadline = time.monotonic() + 3.0
            while len(worker._live_staged_entries) < 1 and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            assert len(worker._live_staged_entries) >= 1
            worker_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(worker_task, timeout=2.0)
        finally:
            stop_push.set()
            await asyncio.gather(push_task, return_exceptions=True)

    first_seq = int(backend.delivered_events[0]["framePartition"]["sequenceNumber"])
    assert worker._last_tracked_sequence == first_seq
    assert tracker._last_sequence == first_seq
    assert zones._last_sequence == first_seq

    # Reopen SQLite outbox after restart: exact Frame 1 replays idempotently on the SAME backend.
    reopened = SqliteEventOutbox(fix.outbox.path, tracked_initial_result_delay=timedelta(0))
    pending_items = await reopened.ready_tracked_delivery_items(fix.credential, limit=10)
    assert len(pending_items) == 1
    backend._delay_frame_index = None
    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=httpx.MockTransport(backend.handle),
    ) as restart_client:
        restart_dispatcher = OutboxDispatcher(
            reopened,
            restart_client,
            generation_credential=fix.credential,
            tracked_batch_limit=4,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        await restart_dispatcher.drain_once()

    assert not await reopened.has_pending_tracked_frame(fix.credential)
    head = await reopened.read_tracked_predecessor(fix.scope, str(first_seq))
    assert head is not None and head.sequence_number == str(first_seq)
    assert len(backend.sealed_events) == 1
    assert len(backend.delivered_events) == 1
    assert backend.conflict_responses == 0
    assert backend.review_only_events == []
    assert backend.sealed_events[0]["eventId"] == backend.delivered_events[0]["eventId"]


@pytest.mark.anyio
async def test_unconfirmed_mode_high_fps_paced_staging_prevents_queue_fill_stall(
    tmp_path: Path,
) -> None:
    """Even with confirm_tracked_before_capture=False, a 25fps stream survives a 3s delay."""
    fix = await _tracked_fixture(tmp_path)
    continuity = FrameContinuityPolicy(
        max_source_sequence_gap=64, max_capture_gap=timedelta(milliseconds=2000)
    )
    push_source = BrowserPushFrameSource(
        stream_id=fix.template.stream_id,
        camera_external_id=fix.bundle.camera_external_id,
        session_id=fix.template.session_id,
        read_timeout_seconds=5.0,
    )
    stream = StreamWorker(
        StreamConfig(
            stream_id=fix.template.stream_id,
            camera_external_id=fix.bundle.camera_external_id,
            source_url="browser://lease",
            is_live=True,
            max_queue_size=1,
            max_consecutive_failures=1,
        ),
        source=push_source,
        browser_uplink_session_id=fix.template.session_id,
    )
    backend = _StrictContinuityBackend(
        scope_sha256=fix.scope,
        context=fix.context,
        delay_frame_index=1,
        delay_seconds=3.0,
    )
    stop_push = asyncio.Event()

    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=httpx.MockTransport(backend.handle),
    ) as client:
        dispatcher = OutboxDispatcher(
            fix.outbox,
            client,
            generation_credential=fix.credential,
            tracked_batch_limit=4,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=_FastPersonMissingDetector(fix.template, delay_seconds=0.005),
            pipeline=Mf05Mf06Pipeline(
                tracker=IoUPersonTracker(continuity_policy=continuity),
                ppe=PpePipeline(),
                zones=RestrictedZonePipeline(continuity_policy=continuity),
                ppe_region_id=PPE_REGION_ID,
                tracked_v17=True,
            ),
            ppe_region_id=fix.bundle.regions[0].region_id,
            configurations=fix.store,
            outbox=fix.outbox,
            dispatcher=dispatcher,
            delivery_interval_seconds=0.05,
            delivery_context_provider=lambda _b, _f, _k: asyncio.sleep(0, result=fix.context),
            tracked_capture=TrackedCapturePolicy(
                credential=fix.credential,
                site_id=SITE_ID,
                profile_sha256="b" * 64,
                pending_seconds=30.0,
                predecessor_wait_seconds=10.0,
                max_pending=4,
                max_bytes=500_000,
                continuity_policy=continuity,
            ),
            confirm_tracked_before_capture=False,
        )
        worker_task = asyncio.create_task(worker.run())
        while not push_source.is_connected:
            await asyncio.sleep(0.01)
        push_source.mark_ws_connected()
        push_task = asyncio.create_task(
            _push_browser_frames(
                push_source,
                lease_id=fix.template.session_id,
                stop_event=stop_push,
                interval_seconds=0.04,
                start_seq=500,
            )
        )
        try:
            await asyncio.wait_for(backend.delay_finished.wait(), timeout=5.0)
            deadline = time.monotonic() + 2.5
            while len(backend.sealed_events) < 5 and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
        finally:
            stop_push.set()
            await asyncio.gather(push_task, return_exceptions=True)
            await stream.stop()
            result = await asyncio.wait_for(worker_task, timeout=6.0)

    assert backend.source_gap_events == []
    assert backend.review_only_events == []
    assert backend.conflict_responses == 0
    assert len(backend.sealed_events) == result.frames_processed >= 5
    sealed_seqs = [int(ev["framePartition"]["sequenceNumber"]) for ev in backend.sealed_events]
    assert all(b - a <= 64 for a, b in zip(sealed_seqs, sealed_seqs[1:], strict=False))


def _wire_tracked_event(
    fix,
    *,
    seq: int,
    captured_at: str,
    subjects: list[dict],
    retired_segments: list[dict] | None = None,
    event_id: str | None = None,
    frame_id: str | None = None,
    part_index: int = 0,
    part_count: int = 1,
    coverage_status: str = "COMPLETE",
) -> dict:
    """Build a minimal canonical tracked wire payload for protocol boundary tests."""
    observations = [
        {
            "type": "PERSON",
            "trackId": idx + 1,
            "boundingBox": {"x1": 0.1, "y1": 0.1, "x2": 0.3, "y2": 0.8},
            "confidence": 0.95,
        }
        for idx in range(max(1, len(subjects)))
    ]
    return {
        "schemaVersion": "1.7.0",
        "eventId": event_id or str(uuid4()),
        "cameraExternalId": fix.bundle.camera_external_id,
        "streamSessionId": str(fix.template.session_id),
        "capturedAt": captured_at,
        "frameDimensions": {"width": 64, "height": 48},
        "framePartition": {
            "frameId": frame_id or str(uuid4()),
            "sequenceNumber": str(seq),
            "partIndex": part_index,
            "partCount": part_count,
        },
        "continuity": {
            "profileSha256": "b" * 64,
            "coverage": {"status": coverage_status},
            "subjects": subjects,
            "retiredSegments": retired_segments or [],
        },
        "observations": observations,
        "evidence": [],
    }


def _deliver_request(event: dict, context_wire: dict) -> httpx.Request:
    return httpx.Request(
        "POST",
        "https://backend.example/api/v1/integrations/ai/tracked-parts/deliver",
        json={"schemaVersion": "1.0.0", "event": event, "context": context_wire},
    )


def _process_request(fix, frame_id: str) -> httpx.Request:
    return httpx.Request(
        "POST",
        (
            "https://backend.example/api/v1/integrations/ai/cameras/"
            f"{fix.credential.camera_id}/generations/{fix.credential.worker_generation_id}"
            f"/sessions/{fix.credential.stream_session_id}/tracked-frames/{frame_id}/process"
        ),
    )


def _result_request(fix, frame_id: str) -> httpx.Request:
    return httpx.Request(
        "GET",
        (
            "https://backend.example/api/v1/integrations/ai/cameras/"
            f"{fix.credential.camera_id}/generations/{fix.credential.worker_generation_id}"
            f"/sessions/{fix.credential.stream_session_id}/tracked-frames/{frame_id}/result"
        ),
    )


@pytest.mark.anyio
async def test_fake_backend_protocol_boundaries_distinguish_gap_rewind_conflicts_and_recovery(
    tmp_path: Path,
) -> None:
    """Verify the bounded fake mirrors Backend head-plan, storage 409, and /process semantics."""
    fix = await _tracked_fixture(tmp_path)
    context_wire = fix.context.model_dump(mode="json", by_alias=True)
    now = [datetime(2026, 12, 6, 12, 0, 0, tzinfo=UTC)]
    backend = _StrictContinuityBackend(
        scope_sha256=fix.scope,
        context=fix.context,
        delay_frame_index=None,
        pending_ttl_seconds=10.0,
        clock=lambda: now[0],
    )

    # 1. Explicit rejection of unsupported multi-part frames (cannot silently seal).
    multipart = _wire_tracked_event(
        fix,
        seq=1,
        captured_at="2026-12-06T12:00:00.000Z",
        subjects=[],
        part_index=0,
        part_count=2,
    )
    with pytest.raises(AssertionError, match="single-part"):
        await backend.handle(_deliver_request(multipart, context_wire))

    # 2. Seal Frame 10 with Segment A START + tombstone retirement of unseen Segment T.
    seg_a = str(uuid4())
    seg_tombstone = str(uuid4())
    ev10 = _wire_tracked_event(
        fix,
        seq=10,
        captured_at="2026-12-06T12:00:00.000Z",
        subjects=[{"segmentId": seg_a, "personObservationIndex": 0, "link": {"kind": "START"}}],
        retired_segments=[{"segmentId": seg_tombstone, "reason": "LOST_TRACK"}],
    )
    res10 = await backend.handle(_deliver_request(ev10, context_wire))
    assert res10.status_code == 200
    assert res10.json()["frame"]["status"] == "SEALED"
    assert res10.json()["frame"]["result"]["retiredSegmentIds"] == [seg_tombstone]

    # 3. Idempotent exact retry returns 200 SEALED; mutated payload/same-seq/sealed-frame -> 409.
    res10_dup = await backend.handle(_deliver_request(ev10, context_wire))
    assert res10_dup.status_code == 200
    assert res10_dup.json()["frame"]["status"] == "SEALED"

    ev10_mutated = json.loads(json.dumps(ev10))
    ev10_mutated["capturedAt"] = "2026-12-06T12:00:00.100Z"
    assert (await backend.handle(_deliver_request(ev10_mutated, context_wire))).status_code == 409

    ev10_same_seq = _wire_tracked_event(
        fix, seq=10, captured_at="2026-12-06T12:00:00.200Z", subjects=[]
    )
    assert (await backend.handle(_deliver_request(ev10_same_seq, context_wire))).status_code == 409

    ev10_same_frame = _wire_tracked_event(
        fix,
        seq=11,
        captured_at="2026-12-06T12:00:00.200Z",
        subjects=[],
        frame_id=ev10["framePartition"]["frameId"],
    )
    assert (
        await backend.handle(_deliver_request(ev10_same_frame, context_wire))
    ).status_code == 409

    # Subject and retirement overlap in same frame -> 409.
    ev_overlap = _wire_tracked_event(
        fix,
        seq=11,
        captured_at="2026-12-06T12:00:00.300Z",
        subjects=[{"segmentId": seg_a, "personObservationIndex": 0, "link": {"kind": "START"}}],
        retired_segments=[{"segmentId": seg_a, "reason": "LOST_TRACK"}],
    )
    assert (await backend.handle(_deliver_request(ev_overlap, context_wire))).status_code == 409

    # 4. Watermark check: seq <= watermark (seq=9) -> REVIEW_ONLY (LATE_SOURCE_SEQUENCE).
    ev9 = _wire_tracked_event(fix, seq=9, captured_at="2026-12-06T11:59:59.500Z", subjects=[])
    res9 = await backend.handle(_deliver_request(ev9, context_wire))
    assert res9.json()["frame"] == {"status": "REVIEW_ONLY", "reason": "LATE_SOURCE_SEQUENCE"}

    # 5. Per-segment 2000ms check across an intermediate frame:
    # Frame 11 (t=+1.5s) omits Segment A and starts Segment B -> SEALED.
    seg_b = str(uuid4())
    ev11 = _wire_tracked_event(
        fix,
        seq=11,
        captured_at="2026-12-06T12:00:01.500Z",
        subjects=[{"segmentId": seg_b, "personObservationIndex": 0, "link": {"kind": "START"}}],
    )
    assert (await backend.handle(_deliver_request(ev11, context_wire))).json()["frame"][
        "status"
    ] == "SEALED"

    # Frame 12 (t=+2.5s, only 1.0s after Frame 11, but 2.5s after Segment A's head!) tries to
    # CONTINUE Segment A -> MUST be terminal REVIEW_ONLY (CAPTURE_GAP_EXCEEDED), NOT PENDING.
    ev12_stale_a = _wire_tracked_event(
        fix,
        seq=12,
        captured_at="2026-12-06T12:00:02.500Z",
        subjects=[
            {
                "segmentId": seg_a,
                "personObservationIndex": 0,
                "link": {
                    "kind": "CONTINUE",
                    "previousEventId": ev10["eventId"],
                    "previousPersonObservationIndex": 0,
                },
            }
        ],
    )
    res12 = await backend.handle(_deliver_request(ev12_stale_a, context_wire))
    assert res12.json()["frame"] == {"status": "REVIEW_ONLY", "reason": "CAPTURE_GAP_EXCEEDED"}

    # Frame 13 tries to CONTINUE from rejected Frame 12 -> PREDECESSOR_REJECTED.
    ev13_rej = _wire_tracked_event(
        fix,
        seq=13,
        captured_at="2026-12-06T12:00:02.600Z",
        subjects=[
            {
                "segmentId": seg_a,
                "personObservationIndex": 0,
                "link": {
                    "kind": "CONTINUE",
                    "previousEventId": ev12_stale_a["eventId"],
                    "previousPersonObservationIndex": 0,
                },
            }
        ],
    )
    assert (await backend.handle(_deliver_request(ev13_rej, context_wire))).json()["frame"] == {
        "status": "REVIEW_ONLY",
        "reason": "PREDECESSOR_REJECTED",
    }

    # 6. Duplicate START on active Segment B -> ALREADY_EXISTS; tombstone -> SEGMENT_RETIRED.
    ev14_dup_start = _wire_tracked_event(
        fix,
        seq=14,
        captured_at="2026-12-06T12:00:02.700Z",
        subjects=[{"segmentId": seg_b, "personObservationIndex": 0, "link": {"kind": "START"}}],
    )
    assert (await backend.handle(_deliver_request(ev14_dup_start, context_wire))).json()[
        "frame"
    ] == {"status": "REVIEW_ONLY", "reason": "SEGMENT_ALREADY_EXISTS"}

    ev15_tomb = _wire_tracked_event(
        fix,
        seq=15,
        captured_at="2026-12-06T12:00:02.800Z",
        subjects=[
            {"segmentId": seg_tombstone, "personObservationIndex": 0, "link": {"kind": "START"}}
        ],
    )
    assert (await backend.handle(_deliver_request(ev15_tomb, context_wire))).json()["frame"] == {
        "status": "REVIEW_ONLY",
        "reason": "SEGMENT_RETIRED",
    }

    # 7. CAPTURE_REWIND on CONTINUE and on retiredSegments -> REVIEW_ONLY (CAPTURE_REWIND).
    ev16_rewind_cont = _wire_tracked_event(
        fix,
        seq=16,
        captured_at="2026-12-06T12:00:01.000Z",
        subjects=[
            {
                "segmentId": seg_b,
                "personObservationIndex": 0,
                "link": {
                    "kind": "CONTINUE",
                    "previousEventId": ev11["eventId"],
                    "previousPersonObservationIndex": 0,
                },
            }
        ],
    )
    assert (await backend.handle(_deliver_request(ev16_rewind_cont, context_wire))).json()[
        "frame"
    ] == {"status": "REVIEW_ONLY", "reason": "CAPTURE_REWIND"}

    ev17_rewind_ret = _wire_tracked_event(
        fix,
        seq=17,
        captured_at="2026-12-06T12:00:01.000Z",
        subjects=[],
        retired_segments=[{"segmentId": seg_b, "reason": "LOST_TRACK"}],
    )
    assert (await backend.handle(_deliver_request(ev17_rewind_ret, context_wire))).json()[
        "frame"
    ] == {"status": "REVIEW_ONLY", "reason": "CAPTURE_REWIND"}

    # 8. >2000ms gap within <=64 frames using retirement + fresh START (no CONTINUE) -> SEALED!
    seg_c = str(uuid4())
    ev18_disc = _wire_tracked_event(
        fix,
        seq=18,
        captured_at="2026-12-06T12:00:06.000Z",
        subjects=[{"segmentId": seg_c, "personObservationIndex": 0, "link": {"kind": "START"}}],
        retired_segments=[
            {"segmentId": seg_a, "reason": "FRAME_DISCONTINUITY"},
            {"segmentId": seg_b, "reason": "FRAME_DISCONTINUITY"},
        ],
    )
    res18 = await backend.handle(_deliver_request(ev18_disc, context_wire))
    assert res18.json()["frame"]["status"] == "SEALED"
    assert set(res18.json()["frame"]["result"]["retiredSegmentIds"]) == {seg_a, seg_b}

    # Touching retired Segment A afterward -> SEGMENT_RETIRED.
    ev19_retired = _wire_tracked_event(
        fix,
        seq=19,
        captured_at="2026-12-06T12:00:06.500Z",
        subjects=[{"segmentId": seg_a, "personObservationIndex": 0, "link": {"kind": "START"}}],
    )
    assert (await backend.handle(_deliver_request(ev19_retired, context_wire))).json()["frame"] == {
        "status": "REVIEW_ONLY",
        "reason": "SEGMENT_RETIRED",
    }

    # 9. Global >64-frame jump (18 -> 83, +65) -> PENDING (SOURCE_GAP), even without CONTINUE.
    ev83_gap = _wire_tracked_event(
        fix,
        seq=83,
        captured_at="2026-12-06T12:00:06.800Z",
        subjects=[],
        retired_segments=[{"segmentId": seg_c, "reason": "FRAME_DISCONTINUITY"}],
    )
    res83 = await backend.handle(_deliver_request(ev83_gap, context_wire))
    assert res83.json()["frame"] == {"status": "PENDING", "reason": "SOURCE_GAP"}

    # 10. EARLIER_PENDING + /process ascending recovery + 404 unknown + pendingUntil expiry.
    # Frame 84 arrives while Frame 83 is PENDING -> EARLIER_PENDING (cannot leapfrog!).
    ev84 = _wire_tracked_event(fix, seq=84, captured_at="2026-12-06T12:00:07.000Z", subjects=[])
    res84 = await backend.handle(_deliver_request(ev84, context_wire))
    assert res84.json()["frame"] == {"status": "PENDING", "reason": "EARLIER_PENDING"}

    # Unknown frameId on /process -> 404.
    assert (await backend.handle(_process_request(fix, str(uuid4())))).status_code == 404

    # /process on pending Frame 83 returns exact wire kind TRACKED_FRAME_CHECKED.
    proc83 = await backend.handle(_process_request(fix, ev83_gap["framePartition"]["frameId"]))
    assert proc83.status_code == 200
    assert proc83.json() == {"kind": "TRACKED_FRAME_CHECKED"}

    # Fill the gap with Frame 50 (<=64 from watermark 18): Frame 50 seals; then /process on
    # Frame 84 recovers Frame 83 and Frame 84 in ascending sequence order!
    ev50 = _wire_tracked_event(
        fix,
        seq=50,
        captured_at="2026-12-06T12:00:06.600Z",
        subjects=[
            {
                "segmentId": seg_c,
                "personObservationIndex": 0,
                "link": {
                    "kind": "CONTINUE",
                    "previousEventId": ev18_disc["eventId"],
                    "previousPersonObservationIndex": 0,
                },
            }
        ],
    )
    assert (await backend.handle(_deliver_request(ev50, context_wire))).json()["frame"][
        "status"
    ] == "SEALED"

    # PREDECESSOR_FORK: Frame 51 tries to CONTINUE Segment C from stale Frame 18 instead of 50.
    ev51_fork = _wire_tracked_event(
        fix,
        seq=51,
        captured_at="2026-12-06T12:00:06.650Z",
        subjects=[
            {
                "segmentId": seg_c,
                "personObservationIndex": 0,
                "link": {
                    "kind": "CONTINUE",
                    "previousEventId": ev18_disc["eventId"],
                    "previousPersonObservationIndex": 0,
                },
            }
        ],
    )
    assert (await backend.handle(_deliver_request(ev51_fork, context_wire))).json()["frame"] == {
        "status": "REVIEW_ONLY",
        "reason": "PREDECESSOR_FORK",
    }

    proc84 = await backend.handle(_process_request(fix, ev84["framePartition"]["frameId"]))
    assert proc84.status_code == 200
    assert proc84.json() == {"kind": "TRACKED_FRAME_CHECKED"}
    assert (
        await backend.handle(_result_request(fix, ev83_gap["framePartition"]["frameId"]))
    ).status_code == 200
    assert (
        await backend.handle(_result_request(fix, ev84["framePartition"]["frameId"]))
    ).status_code == 200

    # Pending expiry: hold Frame 200 (>64 from 84), advance clock past pending_ttl_seconds,
    # /process must return exact REVIEW_ONLY wire payload (PREDECESSOR_EXPIRED).
    ev200 = _wire_tracked_event(fix, seq=200, captured_at="2026-12-06T12:00:08.000Z", subjects=[])
    assert (await backend.handle(_deliver_request(ev200, context_wire))).json()["frame"] == {
        "status": "PENDING",
        "reason": "SOURCE_GAP",
    }
    now[0] = now[0] + timedelta(seconds=11.0)
    proc200 = await backend.handle(_process_request(fix, ev200["framePartition"]["frameId"]))
    assert proc200.status_code == 200
    assert proc200.json() == {
        "kind": "TRACKED_FRAME_CHECKED",
        "frame": {"status": "REVIEW_ONLY"},
    }
    assert backend.review_only_events[-1][1] == "PREDECESSOR_EXPIRED"


@pytest.mark.anyio
async def test_worker_handles_process_pending_expiry_and_genuine_2000ms_discontinuity(
    tmp_path: Path,
) -> None:
    """Verify worker fail-closes on /process pendingUntil expiry and seals genuine >2s pause."""
    continuity = FrameContinuityPolicy(
        max_source_sequence_gap=64, max_capture_gap=timedelta(milliseconds=2000)
    )

    # Case A: Backend pendingUntil expires while Frame 1 is held pending -> /process returns
    # TRACKED_FRAME_CHECKED + REVIEW_ONLY -> worker immediately fails closed & rolls back bridges.
    fix_exp = await _tracked_fixture(tmp_path / "process_expiry")
    push_exp = BrowserPushFrameSource(
        stream_id=fix_exp.template.stream_id,
        camera_external_id=fix_exp.bundle.camera_external_id,
        session_id=fix_exp.template.session_id,
        read_timeout_seconds=5.0,
    )
    stream_exp = StreamWorker(
        StreamConfig(
            stream_id=fix_exp.template.stream_id,
            camera_external_id=fix_exp.bundle.camera_external_id,
            source_url="browser://lease",
            is_live=True,
            max_queue_size=1,
            max_consecutive_failures=1,
        ),
        source=push_exp,
        browser_uplink_session_id=fix_exp.template.session_id,
    )
    backend_exp = _StrictContinuityBackend(
        scope_sha256=fix_exp.scope,
        context=fix_exp.context,
        delay_frame_index=None,
        never_seal_index=1,
        pending_ttl_seconds=1.1,
    )
    tracker_exp = IoUPersonTracker(continuity_policy=continuity)
    zones_exp = RestrictedZonePipeline(continuity_policy=continuity)
    stop_exp = asyncio.Event()
    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=httpx.MockTransport(backend_exp.handle),
    ) as client_exp:
        dispatcher_exp = OutboxDispatcher(
            fix_exp.outbox,
            client_exp,
            generation_credential=fix_exp.credential,
            tracked_batch_limit=4,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        worker_exp = HeadlessCameraProcessingWorker(
            stream=stream_exp,
            detector=_FastPersonMissingDetector(fix_exp.template, delay_seconds=0.005),
            pipeline=Mf05Mf06Pipeline(
                tracker=tracker_exp,
                ppe=PpePipeline(),
                zones=zones_exp,
                ppe_region_id=PPE_REGION_ID,
                tracked_v17=True,
            ),
            ppe_region_id=fix_exp.bundle.regions[0].region_id,
            configurations=fix_exp.store,
            outbox=fix_exp.outbox,
            dispatcher=dispatcher_exp,
            delivery_interval_seconds=0.05,
            delivery_context_provider=lambda _b, _f, _k: asyncio.sleep(0, result=fix_exp.context),
            tracked_capture=TrackedCapturePolicy(
                credential=fix_exp.credential,
                site_id=SITE_ID,
                profile_sha256="b" * 64,
                pending_seconds=30.0,
                predecessor_wait_seconds=10.0,
                max_pending=4,
                max_bytes=500_000,
                continuity_policy=continuity,
            ),
            confirm_tracked_before_capture=True,
        )
        task_exp = asyncio.create_task(worker_exp.run())
        while not push_exp.is_connected:
            await asyncio.sleep(0.01)
        push_exp.mark_ws_connected()
        push_task_exp = asyncio.create_task(
            _push_browser_frames(
                push_exp,
                lease_id=fix_exp.template.session_id,
                stop_event=stop_exp,
                interval_seconds=0.04,
                start_seq=1,
            )
        )
        try:
            with pytest.raises(OutboxDeliveryBlocked, match="source recovery"):
                await asyncio.wait_for(task_exp, timeout=4.0)
        finally:
            stop_exp.set()
            await asyncio.gather(push_task_exp, return_exceptions=True)

    assert backend_exp.process_calls >= 1
    assert any(reason == "PREDECESSOR_EXPIRED" for _ev, reason in backend_exp.review_only_events)
    first_seq_exp = int(backend_exp.delivered_events[0]["framePartition"]["sequenceNumber"])
    assert worker_exp._last_tracked_sequence == first_seq_exp
    assert tracker_exp._last_sequence == first_seq_exp
    assert zones_exp._last_sequence == first_seq_exp

    # Case B: Genuine external source freeze >2000ms within <=64 frames: worker retires old
    # segment with FRAME_DISCONTINUITY + starts new segment (no illegal CONTINUE); Backend seals.
    fix_disc = await _tracked_fixture(tmp_path / "genuine_discontinuity")
    t0 = datetime(2026, 12, 6, 12, 10, 0, tzinfo=UTC)
    push_now = [t0]
    push_disc = BrowserPushFrameSource(
        stream_id=fix_disc.template.stream_id,
        camera_external_id=fix_disc.bundle.camera_external_id,
        session_id=fix_disc.template.session_id,
        clock=lambda: push_now[0],
        read_timeout_seconds=5.0,
    )
    stream_disc = StreamWorker(
        StreamConfig(
            stream_id=fix_disc.template.stream_id,
            camera_external_id=fix_disc.bundle.camera_external_id,
            source_url="browser://lease",
            is_live=True,
            max_queue_size=1,
            max_consecutive_failures=1,
        ),
        source=push_disc,
        browser_uplink_session_id=fix_disc.template.session_id,
    )
    backend_disc = _StrictContinuityBackend(
        scope_sha256=fix_disc.scope,
        context=fix_disc.context,
        delay_frame_index=None,
    )
    jpeg = _tiny_jpeg_bytes()
    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=httpx.MockTransport(backend_disc.handle),
    ) as client_disc:
        dispatcher_disc = OutboxDispatcher(
            fix_disc.outbox,
            client_disc,
            generation_credential=fix_disc.credential,
            tracked_batch_limit=4,
            request_tracked_frame_progress=True,
            combined_tracked_delivery=True,
        )
        worker_disc = HeadlessCameraProcessingWorker(
            stream=stream_disc,
            detector=_FastPersonMissingDetector(fix_disc.template, delay_seconds=0.002),
            pipeline=Mf05Mf06Pipeline(
                tracker=IoUPersonTracker(continuity_policy=continuity),
                ppe=PpePipeline(),
                zones=RestrictedZonePipeline(continuity_policy=continuity),
                ppe_region_id=PPE_REGION_ID,
                tracked_v17=True,
            ),
            ppe_region_id=fix_disc.bundle.regions[0].region_id,
            configurations=fix_disc.store,
            outbox=fix_disc.outbox,
            dispatcher=dispatcher_disc,
            delivery_interval_seconds=0.03,
            delivery_context_provider=lambda _b, _f, _k: asyncio.sleep(0, result=fix_disc.context),
            tracked_capture=TrackedCapturePolicy(
                credential=fix_disc.credential,
                site_id=SITE_ID,
                profile_sha256="b" * 64,
                pending_seconds=30.0,
                predecessor_wait_seconds=10.0,
                max_pending=4,
                max_bytes=500_000,
                continuity_policy=continuity,
            ),
            confirm_tracked_before_capture=True,
        )
        task_disc = asyncio.create_task(worker_disc.run())
        while not push_disc.is_connected:
            await asyncio.sleep(0.01)
        push_disc.mark_ws_connected()
        # Frames 1-2 normal (100ms apart), then external 2.3s freeze before Frames 3-4!
        schedule_frames = [
            (1, t0),
            (2, t0 + timedelta(milliseconds=100)),
            (3, t0 + timedelta(milliseconds=2400)),
            (4, t0 + timedelta(milliseconds=2500)),
        ]
        for seq_num, ts in schedule_frames:
            push_now[0] = ts
            await push_disc.push_payload(
                encode_browser_push_binary_frame(
                    lease_id=fix_disc.template.session_id,
                    sequence=seq_num,
                    captured_at=ts.isoformat().replace("+00:00", "Z"),
                    width=64,
                    height=48,
                    jpeg_bytes=jpeg,
                )
            )
            deadline = time.monotonic() + 2.0
            while len(backend_disc.sealed_events) < seq_num and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
        await stream_disc.stop()
        result_disc = await asyncio.wait_for(task_disc, timeout=5.0)

    assert result_disc.frames_processed == 4
    assert len(backend_disc.sealed_events) == 4
    assert backend_disc.source_gap_events == []
    assert backend_disc.review_only_events == []
    assert backend_disc.conflict_responses == 0
    seg_before = backend_disc.sealed_events[0]["continuity"]["subjects"][0]["segmentId"]
    assert backend_disc.sealed_events[1]["continuity"]["subjects"][0]["segmentId"] == seg_before
    # Frame 3 (>2000ms, <=64 frames) must retire seg_before with FRAME_DISCONTINUITY and START new.
    ev3 = backend_disc.sealed_events[2]
    assert ev3["continuity"]["retiredSegments"] == [
        {"segmentId": seg_before, "reason": "FRAME_DISCONTINUITY"}
    ]
    seg_after = ev3["continuity"]["subjects"][0]["segmentId"]
    assert seg_after != seg_before
    assert ev3["continuity"]["subjects"][0]["link"] == {
        "kind": "START",
        "reason": "FRAME_DISCONTINUITY",
    }
    assert backend_disc.sealed_events[3]["continuity"]["subjects"][0]["segmentId"] == seg_after
    assert backend_disc.sealed_events[3]["continuity"]["subjects"][0]["link"]["kind"] == "CONTINUE"


@pytest.mark.anyio
async def test_fake_browser_producer_timestamps_strictly_increase_on_repeated_wall_clock() -> None:
    """Fake burst producer keeps strict 1ms monotonicity even when Windows clock ticks repeat."""
    t0 = datetime(2026, 12, 10, 6, 0, 0, tzinfo=UTC)
    wall_samples = [
        t0,
        t0,
        t0,
        t0 + timedelta(milliseconds=10),
        t0 + timedelta(milliseconds=10),
        t0 + timedelta(milliseconds=25),
    ]
    current_wall = [wall_samples[0]]
    accepted_frames: list[FrameEnvelope] = []
    session_id = uuid4()

    class _RecordingPushSource(BrowserPushFrameSource):
        async def push_payload(self, payload: bytes) -> FrameEnvelope:
            frame = await super().push_payload(payload)
            accepted_frames.append(frame)
            if len(accepted_frames) < len(wall_samples):
                current_wall[0] = wall_samples[len(accepted_frames)]
            return frame

    push_source = _RecordingPushSource(
        stream_id="stall-clock-test",
        camera_external_id="CAM-CLOCK-1",
        session_id=session_id,
        clock=lambda: current_wall[0],
        read_timeout_seconds=5.0,
    )
    await push_source.connect()
    push_source.mark_ws_connected()
    pushed = await _push_browser_frames(
        push_source,
        lease_id=session_id,
        stop_event=asyncio.Event(),
        interval_seconds=0.0,
        start_seq=1,
        clock=lambda: current_wall[0],
        max_frames=len(wall_samples),
    )

    assert pushed == [1, 2, 3, 4, 5, 6]
    captured_times = [frame.captured_at for frame in accepted_frames]
    assert captured_times == [
        t0,
        t0 + timedelta(milliseconds=1),
        t0 + timedelta(milliseconds=2),
        t0 + timedelta(milliseconds=10),
        t0 + timedelta(milliseconds=11),
        t0 + timedelta(milliseconds=25),
    ]
    assert all(b > a for a, b in zip(captured_times, captured_times[1:], strict=False))
    for frame, wall in zip(accepted_frames, wall_samples, strict=True):
        assert (frame.captured_at - wall).total_seconds() <= BROWSER_PUSH_MAX_FUTURE_SKEW_SECONDS

    # Preserve BrowserPushFrameSource future-skew fail-closed bound without loosening.
    too_far_future = t0 + timedelta(seconds=BROWSER_PUSH_MAX_FUTURE_SKEW_SECONDS, milliseconds=50)
    with pytest.raises(BrowserPushFrameError) as exc_info:
        await push_source.push_payload(
            encode_browser_push_binary_frame(
                lease_id=session_id,
                sequence=7,
                captured_at=too_far_future.isoformat().replace("+00:00", "Z"),
                width=64,
                height=48,
                jpeg_bytes=_tiny_jpeg_bytes(64, 48),
            )
        )
    assert exc_info.value.code == "FRAME_STALE"


def test_duplicate_captured_at_triggers_frame_discontinuity_contract() -> None:
    """Preserve fail-closed FRAME_DISCONTINUITY when two consecutive frames share captured_at."""
    continuity = FrameContinuityPolicy(
        max_source_sequence_gap=64, max_capture_gap=timedelta(milliseconds=2000)
    )
    bundle = policy_bundle(outside=True)
    template = scene_batch()
    pipeline = Mf05Mf06Pipeline(
        tracker=IoUPersonTracker(continuity_policy=continuity),
        ppe=PpePipeline(),
        zones=RestrictedZonePipeline(continuity_policy=continuity),
        ppe_region_id=PPE_REGION_ID,
        tracked_v17=True,
    )
    t0 = datetime(2026, 12, 10, 6, 0, 0, tzinfo=UTC)
    schedule_ts = [
        (1, t0),
        (2, t0 + timedelta(milliseconds=40)),
        (3, t0 + timedelta(milliseconds=40)),
        (4, t0 + timedelta(milliseconds=80)),
    ]
    batches = []
    frames = []
    for seq_num, ts in schedule_ts:
        batch_item = template.model_copy(
            update={
                "sequence_number": seq_num,
                "captured_at": ts,
                "detections": (
                    template.detections[0],
                    detection("no-hardhat", (0.40, 0.22, 0.48, 0.30)),
                ),
            }
        )
        batches.append(batch_item)
        frames.append(
            pipeline.observe_frame(batch_item, region_configuration=bundle, event_id=str(uuid4()))
        )

    assert continuity.allows(batches[0], batches[1]) is True
    assert continuity.allows(batches[1], batches[2]) is False
    seg_before = frames[0].subject_segments[0].segment_id
    assert frames[1].subject_segments[0].segment_id == seg_before
    assert [(r.segment_id, r.reason) for r in frames[2].retired_segments] == [
        (seg_before, "FRAME_DISCONTINUITY")
    ]
    seg_after = frames[2].subject_segments[0].segment_id
    assert seg_after != seg_before
    assert frames[3].subject_segments[0].segment_id == seg_after
