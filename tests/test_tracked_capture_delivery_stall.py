"""Offline regressions for bounded tracked LIVE capture during delayed Backend confirmation."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import time
from datetime import UTC, datetime, timedelta
from email.parser import BytesParser
from email.policy import default as email_policy
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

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


class _StrictContinuityBackend:
    """Offline Backend model enforcing 64-frame / 2000ms gap and exact CONTINUE predecessors.

    Mirrors the deployed Backend failure mode: if a frame arrives >64 source frames or
    >2000ms after the sealed head, Backend holds it in PENDING (SOURCE_GAP) indefinitely
    (returning 404 on /result) instead of sealing it.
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
        force_review_only_index: int | None = None,
        never_seal_index: int | None = None,
    ) -> None:
        self._scope = scope_sha256
        self._context = context
        self._delay_frame_index = delay_frame_index
        self._delay_seconds = delay_seconds
        self._max_seq_gap = max_source_sequence_gap
        self._max_capture_gap_ms = max_capture_gap_ms
        self._force_review_only_index = force_review_only_index
        self._never_seal_index = never_seal_index

        self.delivered_events: list[dict] = []
        self.sealed_events: list[dict] = []
        self.source_gap_events: list[dict] = []
        self.evidence_uploads = 0
        self.delay_started = asyncio.Event()
        self.delay_finished = asyncio.Event()
        self.first_deliver_received = asyncio.Event()

        self._seen_event_ids: dict[str, bytes] = {}
        self._frame_order: dict[str, int] = {}
        self._head_seq: int | None = None
        self._head_captured_at: datetime | None = None
        self._head_subjects: dict[str, tuple[str, int]] = {}
        self._seals: dict[str, dict] = {}
        self._pending_reason: dict[str, str] = {}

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

        if request.url.path.endswith("/process"):
            frame_id = request.url.path.rsplit("/", 2)[-2]
            if frame_id in self._seals:
                return httpx.Response(200, json={"kind": "SEALED"})
            reason = self._pending_reason.get(frame_id)
            if reason == "REVIEW_ONLY":
                return httpx.Response(
                    200,
                    json={"kind": "TRACKED_FRAME_CHECKED", "frame": {"status": "REVIEW_ONLY"}},
                )
            return httpx.Response(200, json={"kind": "PENDING_PREDECESSOR"})

        if request.method == "GET" and request.url.path.endswith("/result"):
            frame_id = request.url.path.rsplit("/", 2)[-2]
            seal = self._seals.get(frame_id)
            if seal is None:
                return httpx.Response(404, json={"code": "NOT_READY"})
            return httpx.Response(200, json=seal)

        assert request.url.path.endswith("/tracked-parts/deliver")
        original = json.loads(request.content)["event"]
        event_id = original["eventId"]
        if event_id in self._seen_event_ids:
            assert self._seen_event_ids[event_id] == request.content, (
                "Idempotent retry must carry identical wire bytes"
            )
        else:
            self._seen_event_ids[event_id] = request.content

        partition = original["framePartition"]
        frame_id = partition["frameId"]
        seq = int(partition["sequenceNumber"])
        captured_at = datetime.fromisoformat(original["capturedAt"])
        digest = compute_canonical_payload_hash(original)
        receipt = {
            "kind": "RAW_STORED",
            "eventId": event_id,
            "payloadHash": digest,
            "bindingHash": self._context.binding_hash(digest),
        }

        if frame_id not in self._frame_order:
            self._frame_order[frame_id] = len(self._frame_order) + 1
            self.delivered_events.append(original)
        idx = self._frame_order[frame_id]
        self.first_deliver_received.set()

        if self._delay_frame_index is not None and idx == self._delay_frame_index:
            self.delay_started.set()
            await asyncio.sleep(self._delay_seconds)
            self.delay_finished.set()

        if self._force_review_only_index is not None and idx == self._force_review_only_index:
            self._pending_reason[frame_id] = "REVIEW_ONLY"
            return httpx.Response(
                200,
                json={
                    "schemaVersion": "1.0.0",
                    "kind": "TRACKED_PART_DELIVERED",
                    "receipt": receipt,
                    "frame": {"status": "REVIEW_ONLY", "reason": "SOURCE_REVIEW_ONLY"},
                },
            )

        if self._never_seal_index is not None and idx == self._never_seal_index:
            self._pending_reason[frame_id] = "EARLIER_PENDING"
            return httpx.Response(
                200,
                json={
                    "schemaVersion": "1.0.0",
                    "kind": "TRACKED_PART_DELIVERED",
                    "receipt": receipt,
                    "frame": {"status": "PENDING", "reason": "EARLIER_PENDING"},
                },
            )

        if frame_id in self._seals:
            return httpx.Response(
                200,
                json={
                    "schemaVersion": "1.0.0",
                    "kind": "TRACKED_PART_DELIVERED",
                    "receipt": receipt,
                    "frame": {"status": "SEALED", "result": self._seals[frame_id]},
                },
            )

        # Enforce Backend's immutable sampled continuity ceiling (64 frames / 2000ms).
        if self._head_seq is not None and self._head_captured_at is not None:
            seq_gap = seq - self._head_seq
            time_gap_ms = (captured_at - self._head_captured_at).total_seconds() * 1000.0
            if seq_gap > self._max_seq_gap or time_gap_ms > self._max_capture_gap_ms:
                self.source_gap_events.append(original)
                self._pending_reason[frame_id] = "SOURCE_GAP"
                return httpx.Response(
                    200,
                    json={
                        "schemaVersion": "1.0.0",
                        "kind": "TRACKED_PART_DELIVERED",
                        "receipt": receipt,
                        "frame": {"status": "PENDING", "reason": "SOURCE_GAP"},
                    },
                )

        # Validate every CONTINUE link against the exact previously sealed head.
        for claim in original["continuity"]["subjects"]:
            link = claim["link"]
            if link["kind"] == "CONTINUE":
                prior = self._head_subjects.get(claim["segmentId"])
                expected = (link["previousEventId"], link["previousPersonObservationIndex"])
                assert prior == expected, (
                    f"Predecessor corruption on seq {seq}: got {expected}, head has {prior}"
                )

        subjects = [
            {
                "segmentId": item["segmentId"],
                "eventId": event_id,
                "personObservationIndex": item["personObservationIndex"],
            }
            for item in original["continuity"]["subjects"]
        ]
        retired_ids = [
            item["segmentId"] for item in original["continuity"].get("retiredSegments", [])
        ]
        seal = {
            "kind": "ADMITTED_TRACKED_FRAME",
            "scopeSha256": self._scope,
            "sequenceNumber": partition["sequenceNumber"],
            "subjects": subjects,
            "retiredSegmentIds": retired_ids,
        }
        self._seals[frame_id] = seal
        self._head_seq = seq
        self._head_captured_at = captured_at
        self._head_subjects = {
            item["segmentId"]: (item["eventId"], item["personObservationIndex"])
            for item in subjects
        }
        self.sealed_events.append(original)
        return httpx.Response(
            200,
            json={
                "schemaVersion": "1.0.0",
                "kind": "TRACKED_PART_DELIVERED",
                "receipt": receipt,
                "frame": {"status": "SEALED", "result": seal},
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
) -> list[int]:
    """Drive a realistic browser latest-only push source (~25fps by default)."""
    jpeg = _tiny_jpeg_bytes(64, 48)
    pushed: list[int] = []
    seq = start_seq
    started = time.monotonic()
    while not stop_event.is_set() and push_source.is_connected:
        payload = encode_browser_push_binary_frame(
            lease_id=lease_id,
            sequence=seq,
            captured_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            width=64,
            height=48,
            jpeg_bytes=jpeg,
        )
        try:
            await push_source.push_payload(payload)
        except Exception:
            break
        pushed.append(seq)
        seq += 1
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

    # Reopen SQLite outbox after restart: exact Frame 1 replays and seals with zero duplicates.
    reopened = SqliteEventOutbox(fix.outbox.path, tracked_initial_result_delay=timedelta(0))
    pending_items = await reopened.ready_tracked_delivery_items(fix.credential, limit=10)
    assert len(pending_items) == 1
    backend_restart = _StrictContinuityBackend(
        scope_sha256=fix.scope,
        context=fix.context,
        delay_frame_index=None,
    )
    async with BackendClient(
        "https://backend.example",
        "synthetic-service",
        transport=httpx.MockTransport(backend_restart.handle),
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
    assert len(backend_restart.sealed_events) == 1
    assert backend_restart.sealed_events[0]["eventId"] == backend.delivered_events[0]["eventId"]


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
    assert len(backend.sealed_events) == result.frames_processed >= 5
    sealed_seqs = [int(ev["framePartition"]["sequenceNumber"]) for ev in backend.sealed_events]
    assert all(b - a <= 64 for a, b in zip(sealed_seqs, sealed_seqs[1:], strict=False))
