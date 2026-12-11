"""Bounded raw-pixel observer of an existing capture owner, independent of YOLO."""

from __future__ import annotations

import asyncio
import copy
import logging
import math
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal, TypedDict

from smartsite_ai.configuration_image import (
    ConfigurationImagePayload,
    SourceKind,
    configuration_payload,
    encode_configuration_image,
)
from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.ingestion.queue import PreviewFrameQueue, QueueClosedError
from smartsite_ai.runtime.analysis_preview import AnalysisPreviewObserver
from smartsite_ai.runtime.jpeg_preview import encode_bgr24_jpeg_data_url
from smartsite_ai.runtime.supervisor import _finish_cleanup

if TYPE_CHECKING:
    from smartsite_ai.runtime.preliminary_preview import PreliminaryObjectPreviewWorker

_LOGGER = logging.getLogger(__name__)


class CameraMediaFrame(TypedDict):
    type: Literal["media-frame"]
    mediaVersion: Literal[1]
    cameraExternalId: str
    sessionId: str
    sequenceNumber: str
    capturedAt: str
    width: int
    height: int
    imageDataUrl: str


def encode_media_frame(frame: FrameEnvelope) -> CameraMediaFrame:
    """Encode display pixels only; never attach detections from a different frame."""
    if frame.width * frame.height > 16_777_216:
        raise ValueError("Preview input exceeds pixel budget")
    data_url, out_width, out_height = encode_bgr24_jpeg_data_url(
        frame,
        max_side=640,
        qualities=(65, 45, 25),
        max_data_url_bytes=180_000,
        error_message="Preview JPEG exceeds byte budget",
    )
    return {
        "type": "media-frame",
        "mediaVersion": 1,
        "cameraExternalId": frame.camera_external_id,
        "sessionId": str(frame.session_id),
        "sequenceNumber": str(frame.sequence_number),
        "capturedAt": frame.captured_at_iso,
        "width": out_width,
        "height": out_height,
        "imageDataUrl": data_url,
    }


class CameraPreviewObserver:
    """One encoder with latest-frame backpressure; HTTP requests never start it."""

    def __init__(
        self,
        camera_external_id: str,
        frames: PreviewFrameQueue,
        *,
        source_kind: SourceKind,
        is_streaming: Callable[[], bool],
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        encoder: Callable[[FrameEnvelope], CameraMediaFrame] = encode_media_frame,
        stop_timeout: float = 2.0,
        analysis: AnalysisPreviewObserver | None = None,
        preliminary: PreliminaryObjectPreviewWorker | None = None,
        min_encode_interval_seconds: float = 1 / 30,
    ) -> None:
        if not camera_external_id or len(camera_external_id) > 128:
            raise ValueError("Preview camera identity is invalid")
        if source_kind not in ("LIVE", "REPLAY"):
            raise ValueError("Preview source kind must be explicit")
        if not math.isfinite(stop_timeout) or not 0 < stop_timeout <= 10:
            raise ValueError("Preview stop budget must be bounded")
        if (
            isinstance(min_encode_interval_seconds, bool)
            or not math.isfinite(min_encode_interval_seconds)
            or not 0.033 <= min_encode_interval_seconds <= 1.0
        ):
            raise ValueError("Preview encode interval must be bounded")
        self.camera_external_id = camera_external_id
        self.analysis = analysis
        self.preliminary = preliminary
        self.source_kind = source_kind
        self.state: Literal["IDLE", "RUNNING", "STOPPING", "STOPPED", "FAILED"] = "IDLE"
        self.reason: str | None = None
        self.encodes_completed = 0
        self._frames, self._is_streaming = frames, is_streaming
        self._clock, self._encoder, self._stop_timeout = clock, encoder, stop_timeout
        self._min_encode_interval = min_encode_interval_seconds
        self._task: asyncio.Task[None] | None = None
        self._stopping = False
        self._stop_event = asyncio.Event()
        self._latest: CameraMediaFrame | None = None
        self._latest_time: datetime | None = None
        self._configuration: ConfigurationImagePayload | None = None
        self._configuration_time: datetime | None = None
        self._configuration_revision = -1
        self._configuration_encoded_at: float | None = None
        self._configuration_encode_failed = False
        self._revision = -1
        self._recent_encoded: deque[tuple[datetime, CameraMediaFrame]] = deque(maxlen=16)
        self._subscribers: set[asyncio.Event] = set()

    def subscribe(self, event: asyncio.Event) -> None:
        self._subscribers.add(event)

    def unsubscribe(self, event: asyncio.Event) -> None:
        self._subscribers.discard(event)

    def _notify(self) -> None:
        for event in tuple(self._subscribers):
            event.set()

    def _fresh(self, captured: datetime) -> bool:
        return -1 <= (self._clock() - captured).total_seconds() < 2

    def latest(self) -> CameraMediaFrame | None:
        if (
            self.state != "RUNNING"
            or self._frames.is_closed
            or not self._is_streaming()
            or self._revision != self._frames.revision
            or self._latest_time is None
            or not self._fresh(self._latest_time)
        ):
            return None
        return copy.deepcopy(self._latest)

    def encoded_frame_for(self, session_id: str, sequence_number: int) -> CameraMediaFrame | None:
        """Return a bounded recently encoded raw frame for exact v2 raw+metadata pairing."""
        if (
            self.state != "RUNNING"
            or self._frames.is_closed
            or not self._is_streaming()
            or self._revision != self._frames.revision
        ):
            return None
        seq_str = str(sequence_number)
        for captured_at, payload in reversed(self._recent_encoded):
            if payload["sessionId"] == session_id and payload["sequenceNumber"] == seq_str:
                return copy.deepcopy(payload) if self._fresh(captured_at) else None
        return None

    async def start(self) -> None:
        if self.state == "RUNNING":
            return
        if self.state != "IDLE" or self._frames.is_closed:
            raise RuntimeError("Preview observer lifecycle has ended")
        self.state = "RUNNING"
        if self.analysis is not None:
            await self.analysis.start()
        if self.preliminary is not None:
            await self.preliminary.start()
        self._task = asyncio.create_task(self._run(), name="camera-preview-encoder")

    def configuration_image(self) -> ConfigurationImagePayload | None:
        frame = self.latest()
        if (
            frame is None
            or self._configuration is None
            or self._configuration_time is None
            or self._configuration_revision != self._frames.revision
            or not self._fresh(self._configuration_time)
            or self._configuration["frame"]["sessionId"] != frame["sessionId"]
        ):
            return None
        return copy.deepcopy(self._configuration)

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        try:
            while not self._stopping:
                frame = await self._frames.get()
                started = loop.time()
                revision = self._frames.revision
                if frame.camera_external_id != self.camera_external_id:
                    raise ValueError("Preview camera identity mismatch")
                if not self._fresh(frame.captured_at) or not self._is_streaming():
                    continue
                payload = await _finish_cleanup(asyncio.to_thread(self._encoder, frame))
                self.encodes_completed += 1
                configuration = None
                # Authoring retains native geometry without making the 640px video lane larger.
                if min(frame.width, frame.height) >= 64 and (
                    self._configuration_encoded_at is None
                    or loop.time() - self._configuration_encoded_at >= 0.5
                ):
                    self._configuration_encoded_at = loop.time()
                    try:
                        jpeg = await _finish_cleanup(
                            asyncio.to_thread(encode_configuration_image, frame)
                        )
                        configuration = configuration_payload(frame, self.source_kind, jpeg)
                        self._configuration_encode_failed = False
                    except Exception:
                        self._configuration = self._configuration_time = None
                        if not self._configuration_encode_failed:
                            _LOGGER.warning("configuration image encoding failed")
                        self._configuration_encode_failed = True
                if (
                    not self._stopping
                    and not self._frames.is_closed
                    and self._frames.revision == revision
                    and self._is_streaming()
                    and self._fresh(frame.captured_at)
                ):
                    encoded_copy = copy.deepcopy(payload)
                    prev_revision = self._revision
                    prev_session_id = (
                        self._latest["sessionId"] if self._latest is not None else None
                    )
                    self._latest = encoded_copy
                    self._latest_time, self._revision = frame.captured_at, revision
                    if configuration is not None:
                        self._configuration = configuration
                        self._configuration_time = frame.captured_at
                        self._configuration_revision = revision
                    if prev_revision != -1 and prev_revision != revision:
                        self._recent_encoded.clear()
                        if self.analysis is not None:
                            self.analysis.reset_stage_slots()
                    elif (
                        prev_session_id is not None and prev_session_id != encoded_copy["sessionId"]
                    ):
                        self._recent_encoded.clear()
                        if self.analysis is not None:
                            self.analysis.reset_stage_slots(keep_session_id=frame.session_id)
                    if self.analysis is not None:
                        self._recent_encoded.append((frame.captured_at, encoded_copy))
                    if self.preliminary is not None:
                        self.preliminary.offer(frame)
                    self._notify()
                # One encoder paced by a bounded minimum interval, independent of viewers.
                remaining = self._min_encode_interval - (loop.time() - started)
                if remaining > 0 and not self._stopping:
                    with suppress(TimeoutError):
                        await asyncio.wait_for(self._stop_event.wait(), timeout=remaining)
        except QueueClosedError:
            pass
        except asyncio.CancelledError:
            raise
        except Exception:
            self.state, self.reason = "FAILED", "preview_encoding_failed"
        finally:
            self._latest = self._latest_time = None
            self._configuration = self._configuration_time = None
            self._recent_encoded.clear()
            self._frames.close()
            if self.state != "FAILED":
                self.state = "STOPPED"
            self._notify()

    async def stop(self) -> bool:
        self._stopping = True
        self._stop_event.set()
        self._latest = self._latest_time = None
        self._configuration = self._configuration_time = None
        self._recent_encoded.clear()
        self._frames.close()
        self._notify()
        analysis_stopped = True
        preliminary_stopped = True
        if self.analysis is not None:
            analysis_stopped = await self.analysis.stop()
        if self.preliminary is not None:
            preliminary_stopped = await self.preliminary.stop()
        if self._task is None:
            self.state = "STOPPED"
            return analysis_stopped and preliminary_stopped
        if self.state == "RUNNING":
            self.state = "STOPPING"
        done, _ = await asyncio.wait({self._task}, timeout=self._stop_timeout)
        return bool(done) and analysis_stopped and preliminary_stopped

    async def wait_for_release(self) -> None:
        if not self._stopping:
            raise RuntimeError("Stop must be requested before draining preview")
        if self._task is not None:
            await _finish_cleanup(self._task)
        if self.analysis is not None:
            await self.analysis.wait_for_release()
        if self.preliminary is not None:
            await self.preliminary.wait_for_release()
