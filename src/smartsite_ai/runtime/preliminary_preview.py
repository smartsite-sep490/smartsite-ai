"""Bounded 1-slot stateless preliminary object preview worker."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Literal
from uuid import UUID

from smartsite_ai.core.region_configuration_store import CameraBundle
from smartsite_ai.domain.regions import CameraRegionConfiguration
from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.pipelines.analysis_frame import PreliminaryObjectFrame
from smartsite_ai.processing_worker import (
    _DEFAULT_DETECT_AHEAD_MAX_AGE_SECONDS,
    validate_frame_batch_binding,
)
from smartsite_ai.runtime.analysis_preview import AnalysisPreviewObserver
from smartsite_ai.runtime.inference_lane import PriorityDetectorLane
from smartsite_ai.runtime.supervisor import _finish_cleanup


class PreliminaryObjectPreviewWorker:
    """Run latest-frame preliminary object detections without delaying durable tracking."""

    def __init__(
        self,
        *,
        camera_external_id: str,
        ppe_region_id: str,
        lane: PriorityDetectorLane,
        analysis: AnalysisPreviewObserver,
        configuration_provider: Callable[
            [str], Awaitable[CameraRegionConfiguration | CameraBundle | None]
        ],
        owns_frame: Callable[[FrameEnvelope], bool],
        configuration_guard: Callable[[], None] | None = None,
        durable_sequence: Callable[[UUID], int | None] | None = None,
        person_min_confidence: float | None = None,
        person_nms_iou_threshold: float | None = 0.5,
        zone_anchor: Literal["BOTTOM_CENTER", "BOX_CENTER"] = "BOTTOM_CENTER",
        max_pre_detect_age_seconds: float = _DEFAULT_DETECT_AHEAD_MAX_AGE_SECONDS,
        max_post_detect_age_seconds: float = 2.0,
        stop_timeout: float = 2.0,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        if not camera_external_id or len(camera_external_id) > 128:
            raise ValueError("Preliminary preview camera identity is invalid")
        if not ppe_region_id:
            raise ValueError("Preliminary preview PPE region ID must not be empty")
        if person_min_confidence is not None and (
            isinstance(person_min_confidence, bool)
            or not isinstance(person_min_confidence, (int, float))
            or not math.isfinite(person_min_confidence)
            or not 0 < float(person_min_confidence) <= 1
        ):
            raise ValueError("person_min_confidence must be in (0, 1]")
        if person_nms_iou_threshold is not None and (
            isinstance(person_nms_iou_threshold, bool)
            or not isinstance(person_nms_iou_threshold, (int, float))
            or not math.isfinite(person_nms_iou_threshold)
            or not 0 < float(person_nms_iou_threshold) <= 1
        ):
            raise ValueError("person_nms_iou_threshold must be in (0, 1]")
        if zone_anchor not in ("BOTTOM_CENTER", "BOX_CENTER"):
            raise ValueError("Invalid Zone preview anchor")
        if max_pre_detect_age_seconds <= 0:
            raise ValueError("max_pre_detect_age_seconds must be positive")
        if max_post_detect_age_seconds <= 0:
            raise ValueError("max_post_detect_age_seconds must be positive")
        self.camera_external_id = camera_external_id
        self._ppe_region_id = ppe_region_id.casefold()
        self._lane = lane
        self._analysis = analysis
        self._configuration_provider = configuration_provider
        self._owns_frame = owns_frame
        self._configuration_guard = configuration_guard
        self._durable_sequence = durable_sequence
        self._person_min_confidence = (
            float(person_min_confidence) if person_min_confidence is not None else None
        )
        self._person_nms_iou_threshold = (
            float(person_nms_iou_threshold) if person_nms_iou_threshold is not None else None
        )
        self._zone_anchor: Literal["BOTTOM_CENTER", "BOX_CENTER"] = zone_anchor
        self._max_pre_detect_age_seconds = max_pre_detect_age_seconds
        self._max_post_detect_age_seconds = max_post_detect_age_seconds
        self._stop_timeout = stop_timeout
        self._clock = clock

        self._pending: FrameEnvelope | None = None
        self._in_flight: tuple[str, int] | None = None
        self._ready = asyncio.Event()
        self._stopping = False
        self._task: asyncio.Task[None] | None = None
        self.state: Literal["IDLE", "RUNNING", "STOPPING", "STOPPED", "FAILED"] = "IDLE"
        self.reason: str | None = None

        self.completed_previews = 0
        self.skipped_stale = 0
        self.skipped_config = 0
        self.skipped_ownership = 0
        self.skipped_durable_priority = 0
        self.skipped_sequence = 0
        self.failed_detects = 0

    def active_frame_identity(self) -> tuple[str, int] | None:
        """Return (session_id, sequence_number) of the in-flight or latest pending frame."""
        if self.state != "RUNNING" or self._stopping:
            return None
        if self._in_flight is not None:
            return self._in_flight
        if self._pending is not None:
            return (str(self._pending.session_id), self._pending.sequence_number)
        return None

    def offer(self, frame: FrameEnvelope) -> None:
        """Accept at most one latest frame for asynchronous preliminary detection."""
        if (
            self.state != "RUNNING"
            or self._stopping
            or frame.camera_external_id != self.camera_external_id
        ):
            return
        self._pending = frame
        self._ready.set()

    def _age_seconds(self, frame: FrameEnvelope) -> float:
        return (self._clock() - frame.captured_at).total_seconds()

    def _sequence_superseded(self, frame: FrameEnvelope) -> bool:
        durable_seq = (
            self._durable_sequence(frame.session_id) if self._durable_sequence is not None else None
        )
        if durable_seq is not None and frame.sequence_number <= durable_seq:
            return True
        known_seq = self._analysis.latest_known_sequence(frame.session_id)
        return known_seq is not None and frame.sequence_number <= known_seq

    def _config_guard_ok(self) -> bool:
        if self._configuration_guard is None:
            return True
        try:
            self._configuration_guard()
        except Exception:
            return False
        return True

    async def start(self) -> None:
        if self.state == "RUNNING":
            return
        if self.state != "IDLE":
            raise RuntimeError("Preliminary preview worker lifecycle has ended")
        self.state = "RUNNING"
        self._task = asyncio.create_task(self._run(), name="camera-preliminary-preview")

    async def _process_one(self, frame: FrameEnvelope) -> None:
        pre_age = self._age_seconds(frame)
        if pre_age < -1.0 or pre_age > self._max_pre_detect_age_seconds:
            self.skipped_stale += 1
            return
        if not self._owns_frame(frame):
            self.skipped_ownership += 1
            return
        if self._sequence_superseded(frame):
            self.skipped_sequence += 1
            return
        if self._lane.has_durable_demand():
            self.skipped_durable_priority += 1
            return
        if not self._config_guard_ok():
            self.skipped_config += 1
            return
        pinned_config = await self._configuration_provider(frame.camera_external_id)
        if pinned_config is None:
            self.skipped_config += 1
            return

        self._in_flight = (str(frame.session_id), frame.sequence_number)
        try:
            batch = await self._lane.try_detect_preliminary(frame)
        except Exception:
            self.failed_detects += 1
            return
        finally:
            self._in_flight = None
        if self._stopping:
            return
        if batch is None:
            self.skipped_durable_priority += 1
            return

        post_age = self._age_seconds(frame)
        if post_age < -1.0 or post_age >= self._max_post_detect_age_seconds:
            self.skipped_stale += 1
            return
        if not self._owns_frame(frame):
            self.skipped_ownership += 1
            return
        if not self._config_guard_ok():
            self.skipped_config += 1
            return
        current_config = await self._configuration_provider(frame.camera_external_id)
        if current_config is not pinned_config:
            self.skipped_config += 1
            return
        if self._sequence_superseded(frame):
            self.skipped_sequence += 1
            return

        try:
            validate_frame_batch_binding(frame, batch)
        except Exception:
            self.failed_detects += 1
            return

        self._analysis.offer_preliminary(
            PreliminaryObjectFrame(
                frame=frame,
                configuration=pinned_config,
                ppe_region_id=self._ppe_region_id,
                raw_detections=batch,
                zone_anchor=self._zone_anchor,
                person_min_confidence=self._person_min_confidence,
                person_nms_iou_threshold=self._person_nms_iou_threshold,
            )
        )
        self.completed_previews += 1

    async def _run(self) -> None:
        try:
            while not self._stopping:
                await self._ready.wait()
                self._ready.clear()
                frame, self._pending = self._pending, None
                if frame is None or self._stopping:
                    continue
                await self._process_one(frame)
        except asyncio.CancelledError:
            if not self._stopping:
                raise
        except Exception:
            self.state, self.reason = "FAILED", "preliminary_preview_failed"
        finally:
            self._pending = None
            self._in_flight = None
            if self.state != "FAILED":
                self.state = "STOPPED"

    async def stop(self) -> bool:
        self._stopping = True
        self._pending = None
        self._in_flight = None
        self._ready.set()
        if self._task is None:
            self.state = "STOPPED"
            return True
        if self.state == "RUNNING":
            self.state = "STOPPING"
        if not self._task.done():
            self._task.cancel()
        done, _ = await asyncio.wait({self._task}, timeout=self._stop_timeout)
        return bool(done)

    async def wait_for_release(self) -> None:
        if not self._stopping:
            raise RuntimeError("Stop must be requested before draining preliminary preview")
        if self._task is not None:
            task = self._task

            async def _drain() -> None:
                try:
                    await task
                except asyncio.CancelledError:
                    if not task.cancelled():
                        raise

            await _finish_cleanup(_drain())


__all__ = ["PreliminaryObjectPreviewWorker"]
