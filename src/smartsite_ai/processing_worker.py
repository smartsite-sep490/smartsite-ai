"""Headless one-camera MF05/MF06 processing worker."""

from __future__ import annotations

import asyncio
import logging
import random
from collections import deque
from collections.abc import Awaitable, Callable
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from math import isfinite
from typing import Literal, Protocol
from uuid import NAMESPACE_URL, UUID, uuid5

from smartsite_ai.core.region_configuration_store import CameraBundle, RegionConfigurationStore
from smartsite_ai.domain.configuration_bundle import CameraConfigurationBundle
from smartsite_ai.domain.event_delivery_context import EventDeliveryContext
from smartsite_ai.domain.mask_policy_configuration_bundle import MaskCameraPolicyConfigurationBundle
from smartsite_ai.domain.observations import TechnicalObservationEvent
from smartsite_ai.domain.policy_configuration_bundle import CameraPolicyConfigurationBundle
from smartsite_ai.domain.regions import CameraRegionConfiguration
from smartsite_ai.domain.tracked_observations import TrackedScopeTransitionRequired
from smartsite_ai.evidence.models import FrameBatchBindingError
from smartsite_ai.evidence.protocol import EvidencePublisherProtocol
from smartsite_ai.inference.models import DetectionBatch, NormalizedBoundingBox
from smartsite_ai.inference.protocol import DetectorProtocol, EyeLandmarkExtractorProtocol
from smartsite_ai.inference.yolo import DetectorUnavailableError
from smartsite_ai.inference.yunet_eye_landmarks import extract_goggles_eye_landmarks_async
from smartsite_ai.ingestion.browser_uplink import (
    BROWSER_PUSH_MAX_FUTURE_SKEW_SECONDS,
    BROWSER_PUSH_MAX_PAST_AGE_SECONDS,
)
from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.ingestion.queue import QueueClosedError
from smartsite_ai.ingestion.status import StreamState
from smartsite_ai.ingestion.worker import StreamWorker
from smartsite_ai.integrations.outbox import OutboxCounts, OutboxDispatcher, SqliteEventOutbox
from smartsite_ai.integrations.tracked_capture import stage_tracked_capture
from smartsite_ai.integrations.worker_generation import WorkerGenerationCredential
from smartsite_ai.pipelines.analysis_frame import AnalysisFrame
from smartsite_ai.pipelines.observation_frame import ObservationFrame
from smartsite_ai.pipelines.ppe_temporal import (
    TemporalPpeCandidateGate,
    events_for_delivery,
)
from smartsite_ai.tracking.continuity import FrameContinuityPolicy

_LOGGER = logging.getLogger(__name__)
_LIVE_STAGING_LIMIT = 4


async def _finish_cleanup[T](work: Awaitable[T]) -> T:
    """Drain owned cleanup despite repeated cancellation, then propagate cancellation."""
    cleanup = asyncio.ensure_future(work)
    interrupted = False
    while True:
        try:
            result = await asyncio.shield(cleanup)
            break
        except asyncio.CancelledError:
            if cleanup.cancelled():
                raise
            interrupted = True
    if interrupted:
        raise asyncio.CancelledError
    return result


async def _wait_for_any_event(events: tuple[asyncio.Event, ...], *, timeout: float) -> bool:
    """Wait until any event is set or timeout elapses, cancelling unfinished waiters."""
    if any(event.is_set() for event in events):
        return True
    if timeout <= 0.0:
        return False
    waiters = tuple(asyncio.create_task(event.wait()) for event in events)
    try:
        done, pending = await asyncio.wait(
            waiters, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
        )
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        return bool(done)
    except BaseException:
        for task in waiters:
            if not task.done():
                task.cancel()
        await _finish_cleanup(asyncio.gather(*waiters, return_exceptions=True))
        raise


@dataclass(frozen=True, slots=True)
class _WorkerStateSnapshot:
    restore_pipeline: Callable[[object], None] | None
    pipeline_state: object
    temporal_state: tuple[TemporalPpeCandidateGate, dict[tuple[str, int], TemporalPpeCandidateGate]]
    previous: tuple[object, ...]


@dataclass(slots=True)
class _LiveStagedEntry:
    pre_snapshot: _WorkerStateSnapshot | None
    committed: bool = False


@dataclass(frozen=True, slots=True)
class _DetectedFrame:
    frame: FrameEnvelope
    configuration: CameraRegionConfiguration | CameraBundle
    batch: DetectionBatch
    enqueued_monotonic: float | None
    captured_monotonic: float
    detect_seconds: float


_DEFAULT_DETECT_AHEAD_MAX_AGE_SECONDS = 0.25
_MAX_DETECT_AHEAD_AGE_SECONDS = 1.0


def validate_frame_batch_binding(frame: FrameEnvelope, batch: DetectionBatch) -> None:
    """Validate strict exact-frame binding between ingested frame and detection batch."""
    if (
        batch.stream_id != frame.stream_id
        or batch.camera_external_id != frame.camera_external_id
        or batch.session_id != frame.session_id
        or batch.sequence_number != frame.sequence_number
        or batch.captured_at != frame.captured_at
        or batch.frame_width != frame.width
        or batch.frame_height != frame.height
    ):
        raise FrameBatchBindingError(
            f"frame (stream={frame.stream_id}, camera={frame.camera_external_id}, "
            f"session={frame.session_id}, seq={frame.sequence_number}, "
            f"captured_at={frame.captured_at.isoformat()}, dims={frame.width}x{frame.height}) "
            f"does not match detection batch (stream={batch.stream_id}, "
            f"camera={batch.camera_external_id}, session={batch.session_id}, "
            f"seq={batch.sequence_number}, captured_at={batch.captured_at.isoformat()}, "
            f"dims={batch.frame_width}x{batch.frame_height})"
        )


class TechnicalPipelineProtocol(Protocol):
    def process(
        self,
        batch: DetectionBatch,
        *,
        region_configuration: CameraRegionConfiguration,
        event_id: str,
    ) -> TechnicalObservationEvent | None: ...


@dataclass(frozen=True, slots=True)
class ProcessingWorkerResult:
    frames_processed: int
    events_enqueued: int
    outbox: OutboxCounts


PROCESSING_FAILURE_REASONS = {
    "SOURCE_STREAM_ERROR": "camera stream terminated in an error state",
    "SOURCE_NO_PROCESSABLE_FRAME": "camera stream ended without a processable frame",
    "TRACKED_POLICY_REQUIRED": "PPE policy v2 requires tracked v1.7 capture",
    "TRACKED_CONTEXT_MISMATCH": "Tracked capture context is unavailable or changed",
}
PROCESSING_SOURCE_ERROR_REASONS = frozenset(
    {
        "authentication_failed",
        "timeout",
        "session_sequence_error",
        "frame_integrity_error",
        "read_error",
        "connection_error",
        "ingestion_error",
        "connection_closed_eof",
        "shutdown_timeout",
    }
)


class ProcessingWorkerSourceError(RuntimeError):
    """A fixed terminal reason separates capture failure from tracked-policy failure."""

    def __init__(
        self,
        reason_code: str,
        *,
        source_error_reason: str | None = None,
        frames_processed: int = 0,
        events_enqueued: int = 0,
    ) -> None:
        if reason_code not in PROCESSING_FAILURE_REASONS:
            raise ValueError("Invalid processing failure reason")
        if any(
            type(count) is not int or count < 0 for count in (frames_processed, events_enqueued)
        ):
            raise ValueError("Invalid processing work counts")
        self.reason_code = reason_code
        self.source_error_reason = (
            source_error_reason
            if reason_code == "SOURCE_STREAM_ERROR"
            and isinstance(source_error_reason, str)
            and source_error_reason in PROCESSING_SOURCE_ERROR_REASONS
            else None
        )
        self.frames_processed = frames_processed
        self.events_enqueued = events_enqueued
        super().__init__(PROCESSING_FAILURE_REASONS[reason_code])


@dataclass(frozen=True, slots=True)
class TrackedCapturePolicy:
    credential: WorkerGenerationCredential
    site_id: str
    profile_sha256: str
    pending_seconds: float
    predecessor_wait_seconds: float
    max_pending: int
    max_bytes: int
    continuity_policy: FrameContinuityPolicy | None = None

    def __post_init__(self) -> None:
        if self.continuity_policy is not None and not isinstance(
            self.continuity_policy, FrameContinuityPolicy
        ):
            raise ValueError("Invalid tracked continuity policy")
        if not (
            type(self.pending_seconds) in (int, float)
            and type(self.predecessor_wait_seconds) in (int, float)
            and isfinite(self.pending_seconds)
            and isfinite(self.predecessor_wait_seconds)
            and 0 < self.predecessor_wait_seconds < self.pending_seconds
            and type(self.max_pending) is int
            and self.max_pending > 0
            and type(self.max_bytes) is int
            and self.max_bytes > 0
        ):
            raise ValueError("Invalid tracked capture limits")


class HeadlessCameraProcessingWorker:
    """Own one explicit source-to-outbox lifecycle, independent of browser clients."""

    def __init__(
        self,
        *,
        stream: StreamWorker,
        detector: DetectorProtocol,
        pipeline: TechnicalPipelineProtocol,
        ppe_region_id: str,
        configurations: RegionConfigurationStore,
        outbox: SqliteEventOutbox,
        dispatcher: OutboxDispatcher,
        configuration_guard: Callable[[], None] | None = None,
        delivery_interval_seconds: float = 0.25,
        evidence_publisher: EvidencePublisherProtocol | None = None,
        partitioned_frame_delivery: bool = False,
        tracked_capture: TrackedCapturePolicy | None = None,
        confirm_tracked_before_capture: bool = False,
        tracked_detect_ahead: bool = False,
        tracked_detect_ahead_max_age_seconds: float = _DEFAULT_DETECT_AHEAD_MAX_AGE_SECONDS,
        analysis_observer: Callable[[AnalysisFrame], None] | None = None,
        experimental_object_preview: bool = False,
        delivery_context_provider: Callable[
            [CameraBundle, FrameEnvelope, Literal["LIVE", "REPLAY"]],
            Awaitable[EventDeliveryContext | None],
        ]
        | None = None,
        eye_landmark_extractor: EyeLandmarkExtractorProtocol | None = None,
    ) -> None:
        if delivery_interval_seconds <= 0:
            raise ValueError("delivery interval must be positive")
        if not ppe_region_id:
            raise ValueError("PPE region ID must not be empty")
        if tracked_capture is not None and (
            partitioned_frame_delivery or delivery_context_provider is None
        ):
            raise ValueError("Tracked capture requires bound context and its own delivery route")
        if tracked_capture is not None and not stream.config.is_live:
            raise ValueError("Tracked capture requires the Backend LIVE admission route")
        if type(confirm_tracked_before_capture) is not bool:
            raise ValueError("Tracked capture confirmation must be a boolean")
        if confirm_tracked_before_capture and tracked_capture is None:
            raise ValueError("Tracked capture confirmation requires a LIVE tracked source")
        if type(tracked_detect_ahead) is not bool:
            raise ValueError("Tracked detect-ahead scheduling must be a boolean")
        if tracked_detect_ahead and not confirm_tracked_before_capture:
            raise ValueError(
                "Tracked detect-ahead scheduling requires confirm_tracked_before_capture=True"
            )
        if (
            type(tracked_detect_ahead_max_age_seconds) not in (int, float)
            or not isfinite(tracked_detect_ahead_max_age_seconds)
            or not (0.0 < tracked_detect_ahead_max_age_seconds <= _MAX_DETECT_AHEAD_AGE_SECONDS)
        ):
            raise ValueError(
                "Tracked detect-ahead max age must be a finite number in (0, 1.0] seconds"
            )
        self._tracked_capture = tracked_capture
        self._confirm_tracked_before_capture = confirm_tracked_before_capture
        self._tracked_detect_ahead = tracked_detect_ahead
        self._tracked_detect_ahead_max_age_seconds = float(tracked_detect_ahead_max_age_seconds)
        self._stream = stream
        self._detector = detector
        self._analysis_observer = analysis_observer
        self._experimental_object_preview = experimental_object_preview
        self._pipeline = pipeline
        self._ppe_region_id = ppe_region_id.casefold()
        self._configurations = configurations
        self._outbox = outbox
        self._dispatcher = dispatcher
        self._configuration_guard = configuration_guard
        self._delivery_interval_seconds = delivery_interval_seconds
        self._evidence_publisher = evidence_publisher
        self._partitioned_frame_delivery = partitioned_frame_delivery
        self._delivery_context_provider = delivery_context_provider
        self._eye_landmark_extractor = eye_landmark_extractor
        self._eye_landmark_warned_errors: set[str] = set()
        self._last_frame_event_count = 0
        self._last_frame_detect_seconds = 0.0
        self._discard_frame = False
        self._live_staging_queue: asyncio.Queue[Callable[[], Awaitable[None]] | None] | None = None
        self._live_staged_event_count = 0
        self._live_staged_entries: deque[_LiveStagedEntry] = deque()
        self._live_staging_busy = False
        self._live_staging_progress = asyncio.Event()
        self._current_frame_snapshot: _WorkerStateSnapshot | None = None
        self._stop_delivery = asyncio.Event()
        self._delivery_wakeup = asyncio.Event()
        self._delivery_cycle_done = asyncio.Event()
        self._current_session_id: UUID | None = None
        self._current_ppe_geometry_version: int | None = None
        self._temporal_gate = self._new_temporal_gate()
        self._region_gates: dict[tuple[str, int], TemporalPpeCandidateGate] = {}
        self._last_tracked_sequence: int | None = None
        self._last_tracked_batch: DetectionBatch | None = None
        self._latest_durable_seq_by_session: dict[UUID, int] = {}
        self._active_snapshot: CameraRegionConfiguration | CameraBundle | None = None
        self._started = False

    def _notify_staging_progress(self) -> None:
        progress = self._live_staging_progress
        self._live_staging_progress = asyncio.Event()
        progress.set()

    def _continuity_bridge_policy(self) -> FrameContinuityPolicy | None:
        tracked = self._tracked_capture
        if (
            tracked is None
            or not self._stream.config.is_live
            or tracked.continuity_policy is None
            or tracked.continuity_policy.max_capture_gap is None
        ):
            return None
        return tracked.continuity_policy

    def _uses_live_staging(self) -> bool:
        if not self._stream.config.is_live or self._tracked_capture is None:
            return False
        return (
            not self._confirm_tracked_before_capture or self._continuity_bridge_policy() is not None
        )

    def _live_staging_idle(self) -> bool:
        queue = self._live_staging_queue
        return (
            not self._live_staging_busy
            and not self._live_staged_entries
            and (queue is None or queue.empty())
        )

    def _continuity_bridge_interval_seconds(self, policy: FrameContinuityPolicy) -> float:
        assert policy.max_capture_gap is not None
        max_gap = policy.max_capture_gap.total_seconds()
        last_detect = max(0.0, getattr(self, "_last_frame_detect_seconds", 0.0))
        floor_interval = min(0.05, max_gap * 0.25)
        return max(floor_interval, min(max_gap * 0.45, max_gap * 0.55 - last_detect))

    def _sequence_bridge_needed(
        self,
        session_id: UUID | None,
        last_sequence: int | None,
        policy: FrameContinuityPolicy,
    ) -> bool:
        if session_id is None or last_sequence is None:
            return False
        latest_fn = getattr(self._stream, "latest_ingested_sequence", None)
        if not callable(latest_fn):
            return False
        latest_seq = latest_fn(session_id)
        if type(latest_seq) is not int:
            return False
        return latest_seq - last_sequence >= max(1, policy.max_source_sequence_gap // 2)

    async def _stage_live_frames(
        self, queue: asyncio.Queue[Callable[[], Awaitable[None]] | None]
    ) -> None:
        while (stage := await queue.get()) is not None:
            self._live_staging_busy = True
            self._notify_staging_progress()
            try:
                await stage()
            finally:
                self._live_staging_busy = False
                self._notify_staging_progress()

    def _tracked_clock_now(self) -> datetime:
        clock_fn = getattr(self._outbox, "_clock", None)
        if callable(clock_fn):
            current = clock_fn()
            if isinstance(current, datetime):
                return current
        return datetime.now(UTC)

    def _validate_tracked_scope_unchanged(
        self, configuration: CameraRegionConfiguration | CameraBundle
    ) -> None:
        policy_bundles = (CameraPolicyConfigurationBundle, MaskCameraPolicyConfigurationBundle)
        all_bundles = (CameraConfigurationBundle, *policy_bundles)
        if (
            self._tracked_capture is not None
            and self._active_snapshot is not None
            and (
                not isinstance(configuration, all_bundles)
                or not isinstance(self._active_snapshot, all_bundles)
                or (
                    configuration.configuration_version,
                    configuration.bundle_sha256,
                    configuration.view_revision,
                )
                != (
                    self._active_snapshot.configuration_version,
                    self._active_snapshot.bundle_sha256,
                    self._active_snapshot.view_revision,
                )
            )
        ):
            raise TrackedScopeTransitionRequired(
                "Tracked source requires a trusted scope transition"
            )

    def latest_durable_sequence(self, session_id: UUID) -> int | None:
        """Latest sequence claimed by durable inference/detect-ahead for one stream session."""
        return self._latest_durable_seq_by_session.get(session_id)

    def _record_durable_sequence(self, frame: FrameEnvelope) -> None:
        session_id = getattr(frame, "session_id", None)
        sequence_number = getattr(frame, "sequence_number", None)
        if not isinstance(session_id, UUID) or type(sequence_number) is not int:
            return
        previous = self._latest_durable_seq_by_session.get(session_id)
        if previous is None or sequence_number > previous:
            self._latest_durable_seq_by_session[session_id] = sequence_number

    def _is_browser_uplink_stream(self) -> bool:
        return getattr(self._stream, "is_browser_uplink", False) is True

    async def _get_stream_frame_with_enqueued_monotonic(
        self,
    ) -> tuple[FrameEnvelope, float | None]:
        getter = getattr(self._stream, "get_frame_with_enqueued_monotonic", None)
        if callable(getter):
            frame, raw_ts = await getter()
            return frame, float(raw_ts) if type(raw_ts) in (int, float) else None
        frame = await self._stream.get_frame()
        return frame, None

    def _is_prefetched_frame_fresh(
        self,
        prefetched: _DetectedFrame,
        *,
        now_monotonic: float,
        now_wall: datetime,
    ) -> bool:
        if (
            self._current_session_id is not None
            and prefetched.frame.session_id != self._current_session_id
        ):
            return False
        wall_age = (now_wall - prefetched.frame.captured_at).total_seconds()
        if not isfinite(wall_age):
            return False
        if self._is_browser_uplink_stream():
            enqueued = prefetched.enqueued_monotonic
            if enqueued is None or not (
                isfinite(enqueued)
                and isfinite(prefetched.captured_monotonic)
                and isfinite(now_monotonic)
                and enqueued <= prefetched.captured_monotonic <= now_monotonic
            ):
                return False
            local_age = now_monotonic - enqueued
            return (
                0.0 <= local_age <= self._tracked_detect_ahead_max_age_seconds
                and -BROWSER_PUSH_MAX_FUTURE_SKEW_SECONDS
                <= wall_age
                < BROWSER_PUSH_MAX_PAST_AGE_SECONDS
            )
        prefetch_age = max(now_monotonic - prefetched.captured_monotonic, wall_age)
        return isfinite(prefetch_age) and prefetch_age <= self._tracked_detect_ahead_max_age_seconds

    async def _detect_ahead_one(
        self,
        *,
        start_delay_seconds: float = 0.0,
        wake_event: asyncio.Event | None = None,
    ) -> _DetectedFrame | None:
        """Pure 1-slot detect-ahead: fetch + detect only, never mutate pipeline or preview."""
        if start_delay_seconds > 0.0:
            # Delay prefetch start behind long deliveries so captured_at stays fresh,
            # while waking immediately if confirmation completes sooner than estimated.
            if wake_event is not None:
                with suppress(TimeoutError):
                    await asyncio.wait_for(wake_event.wait(), timeout=start_delay_seconds)
            else:
                await asyncio.sleep(start_delay_seconds)
        if self._configuration_guard is not None:
            self._configuration_guard()
        try:
            frame, enqueued_monotonic = await self._get_stream_frame_with_enqueued_monotonic()
        except QueueClosedError:
            return None
        captured_monotonic = asyncio.get_running_loop().time()
        if self._configuration_guard is not None:
            self._configuration_guard()
        configuration = await self._configurations.get_active_configuration(
            frame.camera_external_id
        )
        if configuration is None:
            raise RuntimeError("active camera region configuration became unavailable")
        self._validate_tracked_scope_unchanged(configuration)
        self._record_durable_sequence(frame)
        detect_started = asyncio.get_running_loop().time()
        batch = await self._detector.detect(frame)
        detect_seconds = asyncio.get_running_loop().time() - detect_started
        validate_frame_batch_binding(frame, batch)
        return _DetectedFrame(
            frame=frame,
            configuration=configuration,
            batch=batch,
            enqueued_monotonic=enqueued_monotonic,
            captured_monotonic=captured_monotonic,
            detect_seconds=detect_seconds,
        )

    async def _capture_frames(self) -> tuple[int, int]:
        frames_processed = 0
        events_enqueued = 0
        loop = asyncio.get_running_loop()
        detect_ahead_task: asyncio.Task[_DetectedFrame | None] | None = None
        confirm_done: asyncio.Event | None = None
        confirm_estimate_seconds: float | None = None
        prev_frame_enqueued = False
        detect_ahead_eligible = True
        bridge_policy = self._continuity_bridge_policy()
        last_tracked_captured_monotonic: float | None = None
        last_tracked_captured_clock: datetime | None = None
        last_tracked_session_id: UUID | None = None
        last_tracked_sequence: int | None = None
        detector_failures = 0

        async def wait_for_detector() -> None:
            nonlocal detector_failures
            detector_failures += 1
            if detector_failures == 1:
                _LOGGER.warning("live detector unavailable; keeping capture active")
            delay = min(4.0, 0.25 * 2 ** min(detector_failures - 1, 4))
            await asyncio.sleep(delay * random.uniform(0.8, 1.0))
            if self._tracked_capture is not None:
                self._tracked_capture.credential.ensure_current(self._tracked_clock_now())

        try:
            while True:
                if self._tracked_capture is not None and (
                    self._confirm_tracked_before_capture
                    or (bridge_policy is not None and not self._live_staging_idle())
                ):
                    confirm_started = loop.time()
                    confirmed = await self._wait_tracked_confirmation_for_capture(
                        self._tracked_capture.credential,
                        bridge_policy=bridge_policy,
                        last_captured_monotonic=last_tracked_captured_monotonic,
                        last_captured_clock=last_tracked_captured_clock,
                        last_session_id=last_tracked_session_id,
                        last_sequence=last_tracked_sequence,
                    )
                    if confirm_done is not None:
                        confirm_done.set()
                        confirm_done = None
                    if prev_frame_enqueued:
                        confirm_estimate_seconds = (
                            loop.time() - confirm_started if confirmed else None
                        )
                        prev_frame_enqueued = False

                prefetched: _DetectedFrame | None = None
                if detect_ahead_task is not None:
                    try:
                        prefetched = await detect_ahead_task
                    except DetectorUnavailableError:
                        if not self._stream.config.is_live:
                            raise
                        detect_ahead_task = None
                        await wait_for_detector()
                        continue
                    detect_ahead_task = None
                    if prefetched is None:
                        if self._live_staging_queue is not None:
                            await self._live_staging_queue.put(None)
                        return frames_processed, events_enqueued
                    now_monotonic = loop.time()
                    now_wall = self._tracked_clock_now()
                    if not self._is_prefetched_frame_fresh(
                        prefetched,
                        now_monotonic=now_monotonic,
                        now_wall=now_wall,
                    ):
                        # Total prefetch age (local queue + detect + confirm/scheduling) or
                        # capture freshness exceeded the advertised budget; discard before
                        # tracker/preview/outbox mutation and fall back to a fresh serialized frame.
                        prefetched = None

                if prefetched is not None:
                    frame_for_anchor = prefetched.frame
                    frame_captured_monotonic = prefetched.captured_monotonic
                    frame_captured_clock = prefetched.frame.captured_at
                    await self._process_frame(
                        prefetched.frame,
                        prefetched_detection=(prefetched.configuration, prefetched.batch),
                    )
                    self._last_frame_detect_seconds = getattr(prefetched, "detect_seconds", 0.0)
                else:
                    try:
                        frame = await self._stream.get_frame()
                    except QueueClosedError:
                        if self._live_staging_queue is not None:
                            await self._live_staging_queue.put(None)
                        return frames_processed, events_enqueued
                    frame_for_anchor = frame
                    frame_captured_monotonic = loop.time()
                    # Continuity is measured between source captures. A browser frame can
                    # already be old on arrival over WAN; do not grant it a fresh local
                    # bridge interval while its predecessor waits for Backend admission.
                    frame_captured_clock = frame.captured_at
                    try:
                        await self._process_frame(frame)
                    except DetectorUnavailableError:
                        if not self._stream.config.is_live or self._durably_committed:
                            raise
                        # _process_frame restored the pre-frame state. Never replay stale pixels.
                        await wait_for_detector()
                        continue

                if detector_failures and not self._discard_frame:
                    _LOGGER.info("live detector resumed after %d failures", detector_failures)
                    detector_failures = 0
                frame_sequence = getattr(frame_for_anchor, "sequence_number", None)
                if (
                    self._tracked_capture is not None
                    and not self._discard_frame
                    and type(frame_sequence) is int
                    and self._last_tracked_sequence == frame_sequence
                ):
                    last_tracked_captured_monotonic = frame_captured_monotonic
                    last_tracked_captured_clock = frame_captured_clock
                    last_tracked_session_id = getattr(frame_for_anchor, "session_id", None)
                    last_tracked_sequence = frame_sequence

                frames_processed += 1
                prev_frame_enqueued = bool(self._last_frame_enqueued)
                if self._last_frame_enqueued:
                    events_enqueued += self._last_frame_event_count
                    last_detect = getattr(self, "_last_frame_detect_seconds", 0.0)
                    max_age = self._tracked_detect_ahead_max_age_seconds
                    detect_ahead_eligible = last_detect <= max_age * 0.85
                    if (
                        self._tracked_detect_ahead
                        and self._tracked_capture is not None
                        and detect_ahead_task is None
                        and detect_ahead_eligible
                    ):
                        start_delay = 0.0
                        if confirm_estimate_seconds is not None:
                            lead_seconds = min(
                                max_age * 0.75,
                                max(last_detect * 1.25, last_detect + 0.02),
                            )
                            start_delay = max(0.0, confirm_estimate_seconds - lead_seconds)
                        confirm_done = asyncio.Event()
                        detect_ahead_task = asyncio.create_task(
                            self._detect_ahead_one(
                                start_delay_seconds=start_delay,
                                wake_event=confirm_done,
                            ),
                            name="detect-ahead-tracked-frame",
                        )
        finally:
            if detect_ahead_task is not None:
                if not detect_ahead_task.done():
                    detect_ahead_task.cancel()
                await _finish_cleanup(asyncio.gather(detect_ahead_task, return_exceptions=True))

    async def run(self) -> ProcessingWorkerResult:
        if self._started:
            raise RuntimeError("headless processing worker is single-use")
        self._started = True

        camera_external_id = self._stream.config.camera_external_id
        if await self._configurations.get(camera_external_id) is None:
            raise RuntimeError("camera region configuration must be loaded before worker start")

        await self._outbox.initialize()
        # Replay crash-surviving events before opening a new source session. A
        # transient failure remains durably scheduled and does not lose the event.
        await self._dispatcher.drain_once()
        delivery_task: asyncio.Task[None] | None = None
        staging_task: asyncio.Task[None] | None = None
        capture_task: asyncio.Task[tuple[int, int]] | None = None
        normal_source_completion = False
        try:
            await self._stream.start()
            delivery_task = asyncio.create_task(
                self._delivery_loop(),
                name=f"outbox-dispatch-{self._stream.config.stream_id}",
            )
            if self._uses_live_staging():
                assert self._tracked_capture is not None
                self._live_staging_queue = asyncio.Queue(
                    maxsize=min(_LIVE_STAGING_LIMIT, self._tracked_capture.max_pending)
                )
                staging_task = asyncio.create_task(
                    self._stage_live_frames(self._live_staging_queue), name="stage-live-frames"
                )
            capture_task = asyncio.create_task(self._capture_frames(), name="process-camera-frames")
            workers: set[asyncio.Task[tuple[int, int]] | asyncio.Task[None]] = {capture_task}
            if staging_task is not None:
                workers.add(staging_task)
            while workers:
                done, _pending = await asyncio.wait(
                    (*workers, delivery_task), return_when=asyncio.FIRST_COMPLETED
                )
                if delivery_task in done:
                    delivery_task.result()
                    raise RuntimeError("outbox delivery loop stopped unexpectedly")
                for worker in done:
                    worker.result()
                workers.difference_update(done)
                if staging_task is not None and staging_task in done and not capture_task.done():
                    raise RuntimeError("live staging loop stopped unexpectedly")
            frames_processed, events_enqueued = capture_task.result()
            events_enqueued += self._live_staged_event_count
            normal_source_completion = True
        finally:
            workers_to_stop = [task for task in (capture_task, staging_task) if task is not None]
            for task in workers_to_stop:
                if not task.done():
                    task.cancel()
            try:
                await _finish_cleanup(asyncio.gather(*workers_to_stop, return_exceptions=True))
            finally:
                self._restore_first_uncommitted_live_state()
                self._live_staging_queue = None
                self._stop_delivery.set()
                self._delivery_wakeup.set()
                try:
                    if not normal_source_completion and delivery_task is not None:
                        if not delivery_task.done():
                            # Events were persisted before dispatch, so cancelling an
                            # in-flight attempt is safe; restart replays the same IDs.
                            delivery_task.cancel()
                        await _finish_cleanup(asyncio.gather(delivery_task, return_exceptions=True))
                finally:
                    await _finish_cleanup(self._stream.stop())
            if normal_source_completion and delivery_task is not None:
                await delivery_task
                await self._dispatcher.drain_once()
                tracked = self._tracked_capture
                if tracked is not None:
                    await self._wait_tracked_confirmation(tracked.credential)

        source_status = self._stream.snapshot()
        if source_status.state is StreamState.ERROR:
            raise ProcessingWorkerSourceError(
                "SOURCE_STREAM_ERROR",
                source_error_reason=source_status.metrics.last_error,
                frames_processed=frames_processed,
                events_enqueued=events_enqueued,
            )
        if frames_processed == 0:
            raise ProcessingWorkerSourceError("SOURCE_NO_PROCESSABLE_FRAME")
        return ProcessingWorkerResult(
            frames_processed=frames_processed,
            events_enqueued=events_enqueued,
            outbox=await self._outbox.counts(),
        )

    async def _delivery_loop(self) -> None:
        while not self._stop_delivery.is_set():
            # Clear before scanning so a commit during dispatch schedules another pass.
            self._delivery_wakeup.clear()
            await self._dispatcher.drain_once()
            completed = self._delivery_cycle_done
            self._delivery_cycle_done = asyncio.Event()
            completed.set()
            if self._delivery_wakeup.is_set():
                continue
            try:
                await asyncio.wait_for(
                    self._delivery_wakeup.wait(),
                    timeout=self._delivery_interval_seconds,
                )
            except TimeoutError:
                continue

    async def _next_tracked_confirmation_seconds(
        self, credential: WorkerGenerationCredential
    ) -> float | None:
        remaining = await self._outbox.tracked_pending_remaining_seconds(credential)
        if remaining is None:
            return None
        if remaining <= 0:
            # The pending frame lease is capped by the generation credential. Report
            # that boundary distinctly so operators know a new generation is needed.
            credential.ensure_current(self._tracked_clock_now())
            raise TimeoutError("Timed out waiting for final tracked frame confirmation") from None
        return remaining

    async def _wait_tracked_confirmation(self, credential: WorkerGenerationCredential) -> None:
        while (remaining := await self._next_tracked_confirmation_seconds(credential)) is not None:
            try:
                async with asyncio.timeout(remaining) as timeout_context:
                    await self._dispatcher.drain_once()
            except TimeoutError:
                if not timeout_context.expired():
                    raise
                if await self._next_tracked_confirmation_seconds(credential) is None:
                    return
                continue
            if (remaining := await self._next_tracked_confirmation_seconds(credential)) is None:
                return
            await asyncio.sleep(min(self._delivery_interval_seconds, remaining))

    async def _wait_tracked_confirmation_for_capture(
        self,
        credential: WorkerGenerationCredential,
        *,
        bridge_policy: FrameContinuityPolicy | None,
        last_captured_monotonic: float | None,
        last_captured_clock: datetime | None,
        last_session_id: UUID | None,
        last_sequence: int | None,
    ) -> bool:
        """Wait for Backend confirmation while preventing continuity-breaking capture stalls.

        Returns True when all tracked frames are confirmed and staged work is idle, or False
        when the continuity bridge threshold elapsed and a bounded staging slot is available.
        Delivery stays owned by _delivery_loop so timing out the capture wait never cancels an
        in-flight Backend request.
        """
        if bridge_policy is None:
            await self._wait_tracked_confirmation(credential)
            return True

        loop = asyncio.get_running_loop()
        staging_queue = self._live_staging_queue
        bridge_interval = self._continuity_bridge_interval_seconds(bridge_policy)
        poll_step = min(self._delivery_interval_seconds, 0.05)

        while True:
            remaining = await self._next_tracked_confirmation_seconds(credential)
            if remaining is None and self._live_staging_idle():
                return True

            stream_queue = getattr(self._stream, "queue", None)
            if (
                getattr(stream_queue, "is_closed", False)
                and staging_queue is not None
                and not staging_queue.full()
            ):
                return False

            can_bridge = (
                last_captured_monotonic is not None
                and last_captured_clock is not None
                and staging_queue is not None
                and not staging_queue.full()
            )
            bridge_remaining: float | None = None
            if can_bridge:
                if self._sequence_bridge_needed(last_session_id, last_sequence, bridge_policy):
                    return False
                elapsed = max(
                    0.0,
                    loop.time() - last_captured_monotonic,
                    (self._tracked_clock_now() - last_captured_clock).total_seconds(),
                )
                bridge_remaining = bridge_interval - elapsed
                if bridge_remaining <= 0.0:
                    return False

            events: list[asyncio.Event] = [
                self._delivery_cycle_done,
                self._live_staging_progress,
            ]
            head_changed = getattr(self._outbox, "_tracked_head_changed", None)
            if isinstance(head_changed, asyncio.Event):
                events.append(head_changed)

            # Re-verify after capturing current event handles so a concurrent seal cannot be lost.
            remaining = await self._next_tracked_confirmation_seconds(credential)
            if remaining is None and self._live_staging_idle():
                return True

            timeout_candidates = [poll_step]
            if remaining is not None:
                timeout_candidates.append(remaining)
            if bridge_remaining is not None:
                timeout_candidates.append(bridge_remaining)
            wait_timeout = max(0.0, min(timeout_candidates))
            await _wait_for_any_event(tuple(events), timeout=wait_timeout)

    def _capture_state_snapshot(self) -> _WorkerStateSnapshot:
        checkpoint = getattr(self._pipeline, "checkpoint_derived_state", None)
        restore = getattr(self._pipeline, "restore_derived_state", None)
        if checkpoint is None or restore is None:
            checkpoint = getattr(self._pipeline, "checkpoint_temporal_state", None)
            restore = getattr(self._pipeline, "restore_temporal_state", None)
        pipeline_state = checkpoint() if checkpoint is not None and restore is not None else None
        return _WorkerStateSnapshot(
            restore_pipeline=restore if checkpoint is not None and restore is not None else None,
            pipeline_state=pipeline_state,
            temporal_state=deepcopy((self._temporal_gate, self._region_gates)),
            previous=(
                self._current_session_id,
                self._current_ppe_geometry_version,
                self._active_snapshot,
                self._last_tracked_sequence,
                self._last_tracked_batch,
            ),
        )

    def _restore_state_snapshot(self, snapshot: _WorkerStateSnapshot) -> None:
        if snapshot.restore_pipeline is not None:
            snapshot.restore_pipeline(snapshot.pipeline_state)
        self._temporal_gate, self._region_gates = snapshot.temporal_state
        (
            session_id,
            geometry_version,
            active_snapshot,
            last_sequence,
            last_batch,
        ) = snapshot.previous
        self._current_session_id = session_id  # type: ignore[assignment]
        self._current_ppe_geometry_version = geometry_version  # type: ignore[assignment]
        self._active_snapshot = active_snapshot  # type: ignore[assignment]
        self._last_tracked_sequence = last_sequence  # type: ignore[assignment]
        self._last_tracked_batch = last_batch  # type: ignore[assignment]

    def _restore_first_uncommitted_live_state(self) -> None:
        for entry in self._live_staged_entries:
            if not entry.committed and entry.pre_snapshot is not None:
                self._restore_state_snapshot(entry.pre_snapshot)
                break
        self._live_staged_entries.clear()

    async def _process_frame(
        self,
        frame: FrameEnvelope,
        *,
        prefetched_detection: tuple[CameraRegionConfiguration | CameraBundle, DetectionBatch]
        | None = None,
    ) -> None:
        snapshot = self._capture_state_snapshot()
        self._current_frame_snapshot = snapshot
        self._discard_frame = False
        self._durably_committed = False
        completed = False
        try:
            await self._process_frame_once(frame, prefetched_detection=prefetched_detection)
            completed = not self._discard_frame
        finally:
            self._current_frame_snapshot = None
            if not completed and not self._durably_committed:
                self._restore_state_snapshot(snapshot)

    def _new_temporal_gate(self) -> TemporalPpeCandidateGate:
        policy = (
            self._tracked_capture.continuity_policy if self._tracked_capture is not None else None
        )
        expiry = (
            max(timedelta(seconds=1), policy.max_capture_gap)
            if policy is not None and policy.max_capture_gap is not None
            else timedelta(seconds=1)
        )
        allow_mask = bool(getattr(self._pipeline, "allows_mask", False))
        return TemporalPpeCandidateGate(track_expiry=expiry, allow_mask=allow_mask)

    async def _process_frame_once(
        self,
        frame: FrameEnvelope,
        *,
        prefetched_detection: tuple[CameraRegionConfiguration | CameraBundle, DetectionBatch]
        | None = None,
    ) -> None:
        self._last_frame_enqueued = False
        self._last_frame_event_count = 0
        self._last_frame_detect_seconds = 0.0
        if self._configuration_guard is not None:
            self._configuration_guard()
        configuration = await self._configurations.get_active_configuration(
            frame.camera_external_id
        )
        if configuration is None:
            raise RuntimeError("active camera region configuration became unavailable")
        policy_bundles = (CameraPolicyConfigurationBundle, MaskCameraPolicyConfigurationBundle)
        all_bundles = (CameraConfigurationBundle, *policy_bundles)
        self._validate_tracked_scope_unchanged(configuration)
        self._record_durable_sequence(frame)
        delivery_context = None
        if self._delivery_context_provider is not None:
            if not isinstance(configuration, all_bundles):
                raise RuntimeError("Bound delivery requires an immutable configuration bundle")
            delivery_context = await self._delivery_context_provider(
                configuration, frame, "LIVE" if self._stream.config.is_live else "REPLAY"
            )
            if delivery_context is None:
                if not self._stream.config.is_live:
                    raise RuntimeError("Replay frame has no confirmed delivery context")
                self._discard_frame = True
                return
        ppe_region = next(
            (
                region
                for region in configuration.regions
                if region.region_id.casefold() == self._ppe_region_id
            ),
            None,
        )
        if ppe_region is None and not isinstance(configuration, all_bundles):
            raise RuntimeError("required PPE region is absent from active camera configuration")

        if prefetched_detection is not None:
            prefetched_configuration, batch = prefetched_detection
            if prefetched_configuration is not configuration:
                raise TrackedScopeTransitionRequired(
                    "Tracked source requires a trusted scope transition"
                )
        else:
            detect_started = asyncio.get_running_loop().time()
            batch = await self._detector.detect(frame)
            self._last_frame_detect_seconds = asyncio.get_running_loop().time() - detect_started
        validate_frame_batch_binding(frame, batch)
        if self._configuration_guard is not None:
            self._configuration_guard()
        if (
            self._stream.config.is_live
            and await self._configurations.get_active_configuration(frame.camera_external_id)
            is not configuration
        ):
            if self._tracked_capture is not None:
                raise TrackedScopeTransitionRequired(
                    "Tracked source requires a trusted scope transition"
                )
            return
        if self._tracked_capture is not None:
            self._tracked_capture.credential.ensure_current(self._tracked_clock_now())
        if (
            self._current_session_id != batch.session_id
            or self._active_snapshot is not configuration
        ):
            self._current_session_id = batch.session_id
            self._active_snapshot = configuration
            self._current_ppe_geometry_version = ppe_region.geometry_version if ppe_region else None
            self._temporal_gate = self._new_temporal_gate()
            self._last_tracked_sequence = None
            self._last_tracked_batch = None
            self._region_gates = {}

        observe = getattr(
            self._pipeline,
            "observe",
            self._pipeline.process if hasattr(self._pipeline, "process") else None,
        )
        if self._tracked_capture is not None:
            observe = getattr(self._pipeline, "observe_frame", None)
        if observe is None:
            raise TypeError("Pipeline must provide observe or process")
        tracker = getattr(self._pipeline, "_tracker", None)
        person_min_conf = getattr(tracker, "_new_track_confidence", None)
        confirmed_track_boxes: tuple[NormalizedBoundingBox, ...] = ()
        confirmed_track_iou = float(getattr(tracker, "_iou_threshold", 0.3))
        checkpoint_fn = getattr(tracker, "checkpoint_state", None)
        if self._eye_landmark_extractor is not None and callable(checkpoint_fn):
            tracker_state = checkpoint_fn()
            if (
                getattr(tracker_state, "source_key", None) == (batch.stream_id, batch.session_id)
                and getattr(tracker_state, "camera_external_id", None) == batch.camera_external_id
            ):
                confirmed_track_boxes = tuple(
                    track.detection.bounding_box
                    for track in getattr(tracker_state, "tracks", ())
                    if getattr(track, "confirmed", False)
                )
        face_landmarks = await extract_goggles_eye_landmarks_async(
            self._eye_landmark_extractor,
            frame,
            batch,
            person_min_confidence=person_min_conf,
            confirmed_track_boxes=confirmed_track_boxes,
            confirmed_track_iou_threshold=confirmed_track_iou,
            warned_error_ref=self._eye_landmark_warned_errors,
        )
        event_id = str(
            uuid5(
                NAMESPACE_URL,
                "smartsite-headless:"
                f"{batch.camera_external_id}:{batch.stream_id}:"
                f"{batch.session_id}:{batch.sequence_number}",
            )
        )
        if face_landmarks:
            event = observe(
                batch,
                region_configuration=configuration,
                event_id=event_id,
                face_landmarks_by_owner=face_landmarks,
            )
        else:
            event = observe(
                batch,
                region_configuration=configuration,
                event_id=event_id,
            )
        active_track_ids: tuple[int, ...] = ()
        ppe_observations = ()
        if event is not None:
            active_track_ids = tuple(
                observation.track_id
                for observation in event.observations
                if observation.type == "PERSON"
            )
            ppe_observations = tuple(
                observation for observation in event.observations if observation.type == "PPE"
            )

        if isinstance(configuration, policy_bundles):
            if (
                self._tracked_capture is None
                or not isinstance(event, ObservationFrame)
                or not event.requires_tracked_wire
            ):
                raise ProcessingWorkerSourceError("TRACKED_POLICY_REQUIRED")
            if self._last_tracked_sequence is not None and (
                not self._tracked_capture.continuity_policy.allows(self._last_tracked_batch, batch)
                if self._tracked_capture.continuity_policy is not None
                and self._last_tracked_batch is not None
                else batch.sequence_number != self._last_tracked_sequence + 1
            ):
                self._temporal_gate = self._new_temporal_gate()
            self._last_tracked_sequence = batch.sequence_number
            self._last_tracked_batch = batch
            confirmed_candidates = self._temporal_gate.update(
                stream_id=batch.stream_id,
                session_id=batch.session_id,
                observed_at=batch.captured_at,
                active_track_ids=active_track_ids,
                observations=ppe_observations,
                camera_configuration_version=configuration.configuration_version,
            )
        elif isinstance(configuration, CameraConfigurationBundle):
            confirmed_candidates = []
            for region in configuration.regions:
                key = (region.region_id, region.geometry_version)
                gate = self._region_gates.setdefault(key, TemporalPpeCandidateGate())
                confirmed_candidates.extend(
                    replace(
                        candidate,
                        region_id=region.region_id,
                        geometry_version=region.geometry_version,
                    )
                    for candidate in gate.update(
                        stream_id=batch.stream_id,
                        session_id=batch.session_id,
                        observed_at=batch.captured_at,
                        active_track_ids=active_track_ids,
                        observations=tuple(
                            obs
                            for obs in ppe_observations
                            if obs.region_id == region.region_id
                            and obs.geometry_version == region.geometry_version
                        ),
                    )
                )
        else:
            confirmed_candidates = self._temporal_gate.update(
                stream_id=batch.stream_id,
                session_id=batch.session_id,
                observed_at=batch.captured_at,
                active_track_ids=active_track_ids,
                observations=ppe_observations,
            )
        if self._analysis_observer is not None:
            try:
                # Preview shows retained confirmation, not only new delivery candidates.
                preview_gates = (
                    tuple(
                        self._region_gates[(region.region_id, region.geometry_version)]
                        for region in configuration.regions
                    )
                    if isinstance(configuration, CameraConfigurationBundle)
                    else (self._temporal_gate,)
                )
                confirmed_preview_items = frozenset(
                    item
                    for gate in preview_gates
                    for item in gate.confirmed_track_items(
                        stream_id=batch.stream_id,
                        session_id=batch.session_id,
                        active_track_ids=active_track_ids,
                    )
                )
                occupancy = getattr(self._pipeline, "occupied_zone_track_regions", None)
                occupied_zone_regions = (
                    occupancy(
                        stream_id=batch.stream_id,
                        session_id=batch.session_id,
                        active_track_ids=active_track_ids,
                    )
                    if occupancy is not None
                    else frozenset()
                )
                self._analysis_observer(
                    AnalysisFrame(
                        frame=frame,
                        observation=event,
                        configuration=configuration,
                        ppe_region_id=self._ppe_region_id,
                        confirmed_ppe_items=confirmed_preview_items,
                        occupied_zone_regions=frozenset(occupied_zone_regions),
                        zone_anchor=getattr(self._pipeline, "zone_anchor", "BOTTOM_CENTER"),
                        raw_detections=batch if self._experimental_object_preview else None,
                        enforce_ppe_spatial_guards=True,
                        person_min_confidence=person_min_conf,
                        face_landmarks_by_owner=tuple(face_landmarks.items()),
                    )
                )
            except Exception:
                # Preview cannot disable durable event delivery. A failed sink
                # is retired for this worker; only a safe diagnostic is logged.
                self._analysis_observer = None
                _LOGGER.warning("analysis preview observer failed; retired until runtime restart")
        tracked = self._tracked_capture
        if tracked is not None:
            is_mask_bundle = isinstance(configuration, MaskCameraPolicyConfigurationBundle)
            is_policy_bundle = isinstance(configuration, policy_bundles)
            if (
                not isinstance(event, ObservationFrame)
                or not isinstance(configuration, all_bundles)
                or event.requires_tracked_wire != is_policy_bundle
                or (is_policy_bundle and (event.tracked_wire_version == "1.8.0") != is_mask_bundle)
                or delivery_context is None
                or delivery_context.camera_id != configuration.camera_id
                or delivery_context.configuration_version != configuration.configuration_version
                or delivery_context.view_revision != configuration.view_revision
                or delivery_context.bundle_sha256 != configuration.bundle_sha256
                or delivery_context.source_kind
                != ("LIVE" if self._stream.config.is_live else "REPLAY")
            ):
                raise ProcessingWorkerSourceError("TRACKED_CONTEXT_MISMATCH")

            camera_external_id = frame.camera_external_id
            staging_queue = self._live_staging_queue
            defer_staging = staging_queue is not None and (
                not self._confirm_tracked_before_capture
                or not self._live_staging_idle()
                or await self._outbox.has_pending_tracked_frame(tracked.credential)
            )
            staged_entry = (
                _LiveStagedEntry(pre_snapshot=self._current_frame_snapshot)
                if defer_staging
                else None
            )
            # Retain pixels only for frames that can produce tracked evidence.
            evidence_publisher = self._evidence_publisher
            if not confirmed_candidates and not any(
                observation.type == "ZONE_ENTRY" for observation in event.observations
            ):
                evidence_publisher = None
            evidence_frame = frame if evidence_publisher is not None else None

            async def check_context() -> None:
                if self._configuration_guard is not None:
                    self._configuration_guard()
                if (
                    self._stream.config.is_live
                    and await self._configurations.get_active_configuration(camera_external_id)
                    is not configuration
                ):
                    raise TrackedScopeTransitionRequired(
                        "Tracked source requires a trusted scope transition"
                    )

            def on_staged(parts: int) -> None:
                self._delivery_wakeup.set()
                if defer_staging:
                    if staged_entry is not None:
                        staged_entry.committed = True
                        staged_entry.pre_snapshot = None
                        while self._live_staged_entries and self._live_staged_entries[0].committed:
                            self._live_staged_entries.popleft()
                    self._live_staged_event_count += parts
                    self._notify_staging_progress()
                    return
                self._durably_committed = True
                self._last_frame_enqueued = True
                self._last_frame_event_count = parts

            async def stage() -> None:
                if defer_staging:
                    # The queued observation may have waited across a configuration change.
                    await check_context()
                now = self._tracked_clock_now()
                credential_expiry = datetime.fromisoformat(tracked.credential.expires_at)
                tracked.credential.ensure_current(now)
                expires_at = min(
                    now + timedelta(seconds=tracked.pending_seconds),
                    credential_expiry,
                )
                await stage_tracked_capture(
                    self._outbox,
                    event,
                    delivery_context,
                    tracked.credential,
                    site_id=tracked.site_id,
                    profile_sha256=tracked.profile_sha256,
                    confirmed_ppe_candidates=confirmed_candidates,
                    expires_at=expires_at,
                    max_pending=tracked.max_pending,
                    max_bytes=tracked.max_bytes,
                    source_frame=evidence_frame,
                    evidence_publisher=evidence_publisher,
                    predecessor_wait_seconds=tracked.predecessor_wait_seconds,
                    allow_pending_wait=defer_staging,
                    poll_interval_seconds=self._delivery_interval_seconds,
                    before_enqueue=check_context,
                    on_staged=on_staged,
                    continuity_policy=tracked.continuity_policy,
                )

            if defer_staging:
                assert staging_queue is not None
                assert staged_entry is not None
                self._live_staged_entries.append(staged_entry)
                try:
                    await staging_queue.put(stage)
                except BaseException:
                    self._live_staged_entries.remove(staged_entry)
                    raise
            else:
                await stage()
            return

        if event is None:
            return
        delivery_events = events_for_delivery(
            event,
            confirmed_candidates,
            partition_sequence_number=frame.sequence_number
            if self._partitioned_frame_delivery
            else None,
        )
        prepared_events = []
        for delivery_event in delivery_events:
            event_to_enqueue = delivery_event
            if self._evidence_publisher is not None:
                try:
                    event_to_enqueue = await self._evidence_publisher.publish(
                        frame=frame,
                        event=delivery_event,
                    )
                except Exception as error:
                    _LOGGER.warning(
                        "evidence publication failed; continuing durable event delivery",
                        extra={
                            "event_id": delivery_event.event_id,
                            "stream_id": frame.stream_id,
                            "sequence_number": frame.sequence_number,
                            "exception_type": type(error).__name__,
                        },
                    )
                    event_to_enqueue = delivery_event
            prepared_events.append(event_to_enqueue)
        if not prepared_events:
            return
        if self._configuration_guard is not None:
            self._configuration_guard()
        if (
            self._stream.config.is_live
            and await self._configurations.get_active_configuration(frame.camera_external_id)
            is not configuration
        ):
            self._discard_frame = True
            return

        async def persist():
            if delivery_context is not None:
                await self._outbox.enqueue_many(
                    tuple(prepared_events), delivery_context=delivery_context
                )
                return
            if len(prepared_events) == 1:
                await self._outbox.enqueue(prepared_events[0])
            else:
                await self._outbox.enqueue_many(tuple(prepared_events))

        owned = asyncio.create_task(persist(), name="persist-observation-frame")
        cancellation = None
        while True:
            try:
                await asyncio.shield(owned)
                break
            except asyncio.CancelledError as error:
                if owned.cancelled():
                    raise
                cancellation = error
        self._durably_committed = True
        self._last_frame_enqueued = True
        self._last_frame_event_count = len(prepared_events)
        self._delivery_wakeup.set()
        if cancellation is not None:
            raise cancellation


__all__ = [
    "HeadlessCameraProcessingWorker",
    "ProcessingWorkerResult",
    "ProcessingWorkerSourceError",
    "TrackedCapturePolicy",
    "validate_frame_batch_binding",
]
