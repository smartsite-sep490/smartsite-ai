"""OpenCV-backed video source for camera and clip ingestion."""

import asyncio
import importlib
import math
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from time import monotonic
from typing import Any
from uuid import UUID, uuid4

from smartsite_ai.ingestion.config import StreamConfig
from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.ingestion.source import SourceConnectionError, SourceReadError

FAST_RTSP_OPTIONS = "rtsp_transport;tcp|analyzeduration;500000|probesize;32768"
CAP_PROP_POS_MSEC = 0
CAP_PROP_FPS = 5
DEFAULT_REPLAY_FPS = 30.0
_RTSP_OPEN_MS = 5000
_RTSP_READ_MS = 3000


class _CaptureReleaseError(SourceConnectionError):
    """Native release failed; cancellation cannot establish safe cleanup."""


async def _drain_native_call(
    pool: ThreadPoolExecutor | None,
    operation: Callable[..., Any],
    *args: Any,
    discard_on_cancel: Callable[[Any], Awaitable[None]] | None = None,
) -> Any:
    """Keep the caller's I/O lock until native work ends, even after cancellation."""
    task = asyncio.get_running_loop().run_in_executor(pool, operation, *args)
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
        except Exception:
            break  # Retrieve the native failure below without losing caller cancellation.
    try:
        result = task.result()
    except _CaptureReleaseError:
        raise
    except BaseException:
        if cancelled:
            raise asyncio.CancelledError from None
        raise
    if cancelled:
        if discard_on_cancel is not None:
            await discard_on_cancel(result)
        raise asyncio.CancelledError
    return result


class OpenCvFrameSource:
    """FrameSource implementation backed by ``cv2.VideoCapture``.

    OpenCV is imported lazily so importing this module never initializes camera,
    stream, model, or GPU runtime state.
    """

    def __init__(
        self,
        config: StreamConfig,
        *,
        monotonic_clock: Callable[[], float] = monotonic,
        sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
        live_read_attempts: int = 1,
        live_read_retry_delay: float = 0.1,
    ) -> None:
        if type(live_read_attempts) is not int or not 1 <= live_read_attempts <= 5:
            raise ValueError("live_read_attempts must be an integer in [1, 5]")
        if (
            type(live_read_retry_delay) not in (int, float)
            or not math.isfinite(live_read_retry_delay)
            or not 0 < live_read_retry_delay <= 1
        ):
            raise ValueError("live_read_retry_delay must be finite in (0, 1]")
        self.config = config
        self._live_read_attempts = live_read_attempts
        self._live_read_retry_delay = float(live_read_retry_delay)
        self._capture: Any | None = None
        self._release_error: str | None = None
        self._session_id: UUID | None = None
        self._session_start: datetime | None = None
        self._sequence_number = 0
        self._is_connected = False
        self._io_lock = asyncio.Lock()
        self._pool: ThreadPoolExecutor | None = None
        self._live_rtsp = config.is_live and config.get_raw_source_url().strip().lower().startswith(
            ("rtsp://", "rtsps://")
        )
        self._monotonic_clock = monotonic_clock
        self._sleeper = sleeper
        self._replay_wall_start: float | None = None
        self._replay_media_start_ms: float | None = None
        self._last_replay_media_ms: float | None = None
        self._last_raw_media_ms: float | None = None
        self._last_effective_media_ms: float | None = None
        self._fallback_frame_interval_ms = 1000.0 / DEFAULT_REPLAY_FPS

    @property
    def source_id(self) -> str:
        return self.config.stream_id

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    @staticmethod
    def _load_cv2() -> object:
        try:
            return importlib.import_module("cv2")
        except ModuleNotFoundError as exc:
            raise SourceConnectionError(
                "OpenCV runtime is unavailable for video source ingestion."
            ) from exc

    def _resolve_capture_source(self) -> int | str:
        raw_source = self.config.get_raw_source_url().strip()
        if raw_source.lower().startswith("browser://"):
            raise SourceConnectionError("Browser capture requires an assigned Backend frame reader")
        if raw_source.isdecimal():
            return int(raw_source)
        return raw_source

    def _open_capture(self, cv2: Any) -> Any:
        source = self._resolve_capture_source()
        try:
            # Cancelling a Python future cannot interrupt a blocked native read.
            # Set deadlines at open time on FFmpeg builds, leaving webcams alone.
            if (
                self._live_rtsp
                and hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC")
                and hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC")
                and hasattr(cv2, "CAP_FFMPEG")
                and (
                    not hasattr(cv2, "videoio_registry")
                    or cv2.videoio_registry.hasBackend(cv2.CAP_FFMPEG)
                )
            ):
                capture = cv2.VideoCapture(
                    source,
                    cv2.CAP_FFMPEG,
                    [
                        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                        _RTSP_OPEN_MS,
                        cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                        _RTSP_READ_MS,
                    ],
                )
            else:
                capture = cv2.VideoCapture(source)
        except Exception as exc:
            raise SourceConnectionError(
                f"OpenCV failed to create VideoCapture for {self.config.sanitized_source_url}: "
                f"{type(exc).__name__}"
            ) from exc

        try:
            is_opened = bool(capture.isOpened())
        except Exception as exc:
            self._release_capture(capture)
            raise SourceConnectionError(
                f"OpenCV failed to validate VideoCapture for {self.config.sanitized_source_url}: "
                f"{type(exc).__name__}"
            ) from exc

        if not is_opened:
            self._release_capture(capture)
            raise SourceConnectionError(
                f"OpenCV could not open video source {self.config.sanitized_source_url}"
            )

        return capture

    def _release_capture(self, capture: Any) -> None:
        try:
            release = getattr(capture, "release", None)
            if release is not None:
                release()
        except Exception as exc:
            # A failed release may be partial; never retry or reopen implicitly.
            self._release_error = f"OpenCV failed to release video source: {type(exc).__name__}"
            raise _CaptureReleaseError(self._release_error) from exc

    @staticmethod
    def _frame_interval_ms(capture: Any) -> float:
        """Return a bounded FPS-derived interval, falling back deterministically."""
        get_fn = getattr(capture, "get", None)
        if get_fn is None:
            return 1000.0 / DEFAULT_REPLAY_FPS
        try:
            fps = float(get_fn(CAP_PROP_FPS))
        except Exception:
            return 1000.0 / DEFAULT_REPLAY_FPS
        if not math.isfinite(fps) or fps < 0.1 or fps > 1000.0:
            return 1000.0 / DEFAULT_REPLAY_FPS
        return 1000.0 / fps

    def _frame_to_envelope(
        self,
        frame: Any,
        *,
        pos_msec: float | None = None,
    ) -> FrameEnvelope:
        shape = getattr(frame, "shape", None)
        dtype = getattr(frame, "dtype", None)
        if len(shape or ()) != 3:
            raise SourceReadError("OpenCV frame must be a height x width x 3 BGR image")

        height, width, channels = shape
        if channels != 3 or width <= 0 or height <= 0:
            raise SourceReadError("OpenCV frame must be a non-empty 3-channel BGR image")

        if str(dtype) != "uint8":
            raise SourceReadError("OpenCV frame must use uint8 BGR24 pixels")

        flags = getattr(frame, "flags", None)
        is_contiguous = getattr(flags, "c_contiguous", False)
        if not is_contiguous and hasattr(flags, "get"):
            is_contiguous = flags.get("C_CONTIGUOUS", False)

        if not is_contiguous:
            frame = frame.copy(order="C")

        payload = frame.tobytes()
        if self._session_id is None:
            raise SourceReadError("OpenCV source is missing an active session")

        if not self.config.is_live:
            if self._session_start is None:
                raise SourceReadError("Non-live OpenCV source is missing active session start")
            if pos_msec is None:
                raise SourceReadError("Non-live OpenCV source requires valid media timestamp")
            captured_at = self._session_start + timedelta(milliseconds=pos_msec)
        else:
            captured_at = datetime.now(UTC)

        envelope = FrameEnvelope(
            stream_id=self.config.stream_id,
            session_id=self._session_id,
            camera_external_id=self.config.camera_external_id,
            captured_at=captured_at,
            width=int(width),
            height=int(height),
            sequence_number=self._sequence_number,
            payload=payload,
        )
        self._sequence_number += 1
        return envelope

    async def connect(self) -> None:
        """Open the configured video source and start a fresh stream session."""
        async with self._io_lock:
            await self._close_locked()
            # Capture must keep advancing when inference saturates the default
            # executor. The I/O lock bounds each live lane to one native call.
            if self.config.is_live:
                self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-capture")
            try:
                await self._connect_locked()
            finally:
                if not self._is_connected:
                    self._release_pool()

    def _release_pool(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None

    async def _connect_locked(self) -> None:
        cv2 = await _drain_native_call(self._pool, self._load_cv2)
        capture = await _drain_native_call(
            self._pool, self._open_capture, cv2, discard_on_cancel=self._release_native_capture
        )
        try:
            fallback_frame_interval_ms = await _drain_native_call(
                self._pool, self._frame_interval_ms, capture
            )
            self._capture = capture
            self._session_id = uuid4()
            self._session_start = datetime.now(UTC)
            self._sequence_number = 0
            self._replay_wall_start = None
            self._replay_media_start_ms = None
            self._last_replay_media_ms = None
            self._last_raw_media_ms = None
            self._last_effective_media_ms = None
            self._fallback_frame_interval_ms = fallback_frame_interval_ms
            self._is_connected = True
            capture = None
        finally:
            if capture is not None:
                await self._release_native_capture(capture)

    async def read_frame(self) -> FrameEnvelope | None:
        """Read one decoded BGR24 frame from the connected source."""
        replay_deadline: float | None = None
        async with self._io_lock:
            if not self._is_connected or self._capture is None:
                raise SourceReadError("OpenCV source is not connected")

            # A transient empty LIVE read is not a reconnect. Keep the same
            # capture/session and assign a sequence only to an actual frame.
            attempts = self._live_read_attempts if self.config.is_live else 1
            deadline = self._monotonic_clock() + _RTSP_READ_MS / 1000 if self._live_rtsp else None
            for attempt in range(attempts):
                try:
                    ok, frame = await _drain_native_call(self._pool, self._capture.read)
                except Exception as exc:
                    raise SourceReadError(
                        f"OpenCV failed to read frame: {type(exc).__name__}"
                    ) from exc
                # FFmpeg can return buffered pixels even after a socket timeout.
                # Never timestamp those pixels as a fresh preview or AI frame.
                if deadline is not None and self._monotonic_clock() >= deadline:
                    return None
                if ok and frame is not None:
                    break
                # A full native timeout is a disconnect, not a transient empty frame.
                if attempt + 1 == attempts or (
                    deadline is not None and self._monotonic_clock() >= deadline
                ):
                    return None
                # Cancellable, bounded wait under the existing read/close lock.
                await self._sleeper(self._live_read_retry_delay)
                if deadline is not None and self._monotonic_clock() >= deadline:
                    return None

            pos_msec: float | None = None
            if not self.config.is_live:
                get_fn = getattr(self._capture, "get", None)
                if get_fn is None:
                    raise SourceReadError(
                        "OpenCV capture is missing 'get' method for media timestamps"
                    )
                try:
                    raw_pos = await _drain_native_call(self._pool, get_fn, CAP_PROP_POS_MSEC)
                except Exception as exc:
                    raise SourceReadError(
                        f"OpenCV failed to read media timestamp: {type(exc).__name__}"
                    ) from exc

                if raw_pos is None:
                    raise SourceReadError("OpenCV returned null media timestamp")

                try:
                    val = float(raw_pos)
                except (TypeError, ValueError) as exc:
                    raise SourceReadError(
                        f"OpenCV returned non-numeric media timestamp: {raw_pos!r}"
                    ) from exc

                if not math.isfinite(val) or val < 0.0:
                    raise SourceReadError(
                        f"OpenCV returned invalid media timestamp (finite and >= 0 required): {val}"
                    )
                if self._last_raw_media_ms is not None and val < self._last_raw_media_ms:
                    raise SourceReadError("Replay media timestamp moved backwards")
                if self._last_effective_media_ms is None:
                    pos_msec = val
                elif val == self._last_raw_media_ms:
                    # Some OpenCV/codec combinations repeatedly report 0 ms or
                    # coarse duplicate timestamps. Synthesize a deterministic
                    # frame interval so downstream temporal logic remains strict.
                    pos_msec = self._last_effective_media_ms + self._fallback_frame_interval_ms
                else:
                    pos_msec = max(val, self._last_effective_media_ms + 0.001)
                self._last_raw_media_ms = val
                self._last_effective_media_ms = pos_msec

                if self.config.pace_replay:
                    if self._replay_wall_start is None:
                        self._replay_wall_start = self._monotonic_clock()
                        self._replay_media_start_ms = pos_msec
                        self._last_replay_media_ms = pos_msec
                    if self._replay_media_start_ms is None:
                        raise SourceReadError("Replay pacing is missing its media-time origin")
                    if self._last_replay_media_ms is None:
                        raise SourceReadError(
                            "Replay pacing is missing its previous media timestamp"
                        )
                    media_step_ms = pos_msec - self._last_replay_media_ms
                    if media_step_ms > 10_000:
                        raise SourceReadError("Replay media timestamp gap exceeds 10 seconds")
                    self._last_replay_media_ms = pos_msec
                    media_elapsed = (pos_msec - self._replay_media_start_ms) / 1000.0
                    replay_deadline = self._replay_wall_start + media_elapsed

            envelope = self._frame_to_envelope(frame, pos_msec=pos_msec)

        while replay_deadline is not None:
            delay = replay_deadline - self._monotonic_clock()
            if delay <= 0:
                break
            await self._sleeper(min(delay, 1.0))
        return envelope

    async def close(self) -> None:
        """Release the source if it has been connected."""
        async with self._io_lock:
            await self._close_locked()

    async def _close_locked(self) -> None:
        if self._release_error is not None:
            raise _CaptureReleaseError(self._release_error)
        capture = self._capture
        self._capture = None
        self._is_connected = False
        self._replay_wall_start = None
        self._replay_media_start_ms = None
        self._last_replay_media_ms = None
        self._last_raw_media_ms = None
        self._last_effective_media_ms = None
        self._fallback_frame_interval_ms = 1000.0 / DEFAULT_REPLAY_FPS
        try:
            if capture is not None:
                await self._release_native_capture(capture)
        finally:
            self._release_pool()

    async def _release_native_capture(self, capture: Any) -> None:
        await _drain_native_call(self._pool, self._release_capture, capture)
