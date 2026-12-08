"""Decode browser-uplink frames already received from a trusted Backend transport."""

import asyncio
import base64
import json
import math
import struct
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import suppress
from datetime import UTC, datetime
from io import BytesIO
from typing import Literal
from uuid import UUID

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.ingestion.source import (
    SourceConnectionError,
    SourceIdleTimeoutError,
    SourceReadError,
    SourceTimeoutError,
    SourceTransientTransportError,
)

_JPEG_PREFIX = "data:image/jpeg;base64,"
_JPEG_SOI_MAGIC = b"\xff\xd8"
_MAX_INT63 = 9_223_372_036_854_775_807
_UUID_PATTERN = r"^[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}$"
_RFC3339_PATTERN = (
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]{1,6})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])$"
)

BROWSER_PUSH_MAX_ENVELOPE_BYTES = 131_584
BROWSER_PUSH_MIN_HEADER_BYTES = 2
BROWSER_PUSH_MAX_HEADER_BYTES = 1_024
BROWSER_PUSH_MAX_JPEG_BYTES = 130_000
BROWSER_PUSH_MAX_WIDTH = 640
BROWSER_PUSH_MAX_HEIGHT = 480
BROWSER_PUSH_MAX_PAST_AGE_SECONDS = 2.0
BROWSER_PUSH_MAX_FUTURE_SKEW_SECONDS = 1.0


class BrowserUplinkFrameSource:
    """Read decoded frames from a Backend packet stream scoped to one assigned lease."""

    def __init__(
        self,
        packets: Callable[[], AsyncGenerator[Mapping[str, object], None]],
        *,
        stream_id: str,
        camera_external_id: str,
        session_id: UUID,
    ) -> None:
        self._packets = packets
        self._stream_id = stream_id
        self._camera_external_id = camera_external_id
        self._session_id = session_id
        self._stream: AsyncGenerator[Mapping[str, object], None] | None = None
        self._revoked_stream: AsyncGenerator[Mapping[str, object], None] | None = None
        self._pending: asyncio.Task[FrameEnvelope | None] | None = None
        self._last_sequence = 0
        self._revoked = False

    @classmethod
    def from_frame_reader(
        cls,
        read_packet: Callable[[int], Awaitable[Mapping[str, object] | None]],
        *,
        stream_id: str,
        camera_external_id: str,
        session_id: UUID,
    ) -> "BrowserUplinkFrameSource":
        async def packets() -> AsyncGenerator[Mapping[str, object], None]:
            while True:
                try:
                    packet = await read_packet(source._last_sequence)
                except ValueError:
                    raise SourceReadError("Browser frame transport failed") from None
                if packet is not None:
                    yield packet
                else:
                    await asyncio.sleep(0.15)

        source = cls(
            packets,
            stream_id=stream_id,
            camera_external_id=camera_external_id,
            session_id=session_id,
        )
        return source

    @property
    def source_id(self) -> str:
        return self._stream_id

    @property
    def camera_external_id(self) -> str:
        return self._camera_external_id

    @property
    def assigned_session_id(self) -> UUID:
        return self._session_id

    @property
    def last_sequence(self) -> int:
        return self._last_sequence

    @property
    def is_connected(self) -> bool:
        return self._stream is not None and not self._revoked

    def advance_sequence_floor(self, sequence: int) -> None:
        if sequence > self._last_sequence:
            self._last_sequence = sequence

    def revoke(self) -> None:
        """Fail-closed permanent revocation: disconnect immediately and block future connects."""
        self._revoked = True
        if self._stream is not None:
            self._revoked_stream = self._stream
            self._stream = None
        if self._pending is not None and not self._pending.done():
            self._pending.cancel()

    async def connect(self) -> None:
        if self._revoked:
            raise SourceConnectionError("browser uplink source has been revoked")
        if self._stream is not None or self._pending is not None:
            raise SourceConnectionError("browser uplink source is already connected")
        self._stream = self._packets()

    async def read_frame(self) -> FrameEnvelope | None:
        if self._revoked:
            return None
        stream = self._stream
        if stream is None or self._pending is not None:
            raise SourceReadError("browser uplink source cannot start a read")
        pending = asyncio.create_task(self._next_frame(stream))
        self._pending = pending
        try:
            frame = await pending
            if self._revoked or self._stream is not stream or frame is None:
                return None
            if frame.sequence_number <= self._last_sequence:
                raise SourceReadError("Browser frame sequence did not advance")
            self._last_sequence = frame.sequence_number
            return frame
        except asyncio.CancelledError:
            if not pending.done():
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
            caller = asyncio.current_task()
            if (
                (self._revoked or self._stream is not stream)
                and caller is not None
                and not caller.cancelling()
            ):
                return None
            raise
        finally:
            self._pending = None

    async def _next_frame(
        self, stream: AsyncGenerator[Mapping[str, object], None]
    ) -> FrameEnvelope | None:
        try:
            async with asyncio.timeout(2):
                packet = await anext(stream)
        except StopAsyncIteration:
            return None
        except TimeoutError:
            raise SourceTimeoutError("browser uplink did not supply a frame in time") from None
        return await asyncio.to_thread(
            decode_browser_uplink_frame,
            packet,
            stream_id=self._stream_id,
            camera_external_id=self._camera_external_id,
            session_id=self._session_id,
        )

    async def close(self) -> None:
        stream = self._stream or self._revoked_stream
        self._stream = None
        self._revoked_stream = None
        if self._pending is not None:
            self._pending.cancel()
            await asyncio.gather(self._pending, return_exceptions=True)
        if stream is not None:
            await stream.aclose()


class _MediaPacket(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    type: Literal["media-frame"]
    media_version: int = Field(ge=1, le=1, alias="mediaVersion")
    camera_external_id: str = Field(min_length=1, max_length=128, alias="cameraExternalId")
    session_id: str = Field(
        pattern=r"^[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}$",
        alias="sessionId",
    )
    sequence_number: str = Field(pattern=r"^[1-9][0-9]{0,18}$", alias="sequenceNumber")
    captured_at: str = Field(
        pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
        r"(?:\.[0-9]{1,6})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])$",
        alias="capturedAt",
    )
    width: int = Field(ge=1, le=640)
    height: int = Field(ge=1, le=640)
    image_data_url: str = Field(max_length=180_000, alias="imageDataUrl")


def decode_browser_uplink_frame(
    value: Mapping[str, object],
    *,
    stream_id: str,
    camera_external_id: str,
    session_id: UUID,
) -> FrameEnvelope:
    """Validate the scoped JPEG envelope and preserve unmodified capture lineage."""
    try:
        packet = _MediaPacket.model_validate(value)
        if (
            packet.camera_external_id != camera_external_id
            or UUID(packet.session_id) != session_id
            or not packet.image_data_url.startswith(_JPEG_PREFIX)
        ):
            raise ValueError("wrong source or encoding")
        sequence_number = int(packet.sequence_number)
        if sequence_number > 9_223_372_036_854_775_807:
            raise ValueError("sequence out of range")
        captured_at = datetime.fromisoformat(packet.captured_at)
        jpeg = base64.b64decode(packet.image_data_url[len(_JPEG_PREFIX) :], validate=True)
        with Image.open(BytesIO(jpeg), formats=("JPEG",)) as image:
            if image.size != (packet.width, packet.height):
                raise ValueError("declared dimensions do not match JPEG")
            payload = image.convert("RGB").tobytes("raw", "BGR")
        return FrameEnvelope(
            stream_id=stream_id,
            session_id=session_id,
            camera_external_id=camera_external_id,
            captured_at=captured_at,
            width=packet.width,
            height=packet.height,
            sequence_number=sequence_number,
            payload=payload,
        )
    except (ValueError, OSError, Image.DecompressionBombError):
        raise SourceReadError("invalid browser uplink frame") from None


class BrowserPushFrameError(SourceReadError):
    """Fail-closed validation error carrying a deterministic wire error code."""

    def __init__(self, code: str, message: str = "invalid browser push frame") -> None:
        super().__init__(message)
        self.code = code


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


class _PushBinaryHeader(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    v: int = Field(ge=1, le=1)
    lease_id: str = Field(pattern=_UUID_PATTERN, alias="leaseId")
    sequence: int = Field(ge=1, le=_MAX_INT63)
    captured_at: str = Field(pattern=_RFC3339_PATTERN, alias="capturedAt")
    width: int = Field(ge=1, le=BROWSER_PUSH_MAX_WIDTH)
    height: int = Field(ge=1, le=BROWSER_PUSH_MAX_HEIGHT)
    content_type: Literal["image/jpeg"] = Field(alias="contentType")


def encode_browser_push_binary_frame(
    *,
    lease_id: UUID | str,
    sequence: int,
    captured_at: str,
    width: int,
    height: int,
    jpeg_bytes: bytes,
) -> bytes:
    """Pack a locked binary push frame (uint32_be headerLen + UTF-8 JSON header + raw JPEG)."""
    header_bytes = json.dumps(
        {
            "v": 1,
            "leaseId": str(lease_id),
            "sequence": sequence,
            "capturedAt": captured_at,
            "width": width,
            "height": height,
            "contentType": "image/jpeg",
        },
        separators=(",", ":"),
    ).encode("utf-8")
    return struct.pack(">I", len(header_bytes)) + header_bytes + jpeg_bytes


def _is_fresh_push_timestamp(captured_at: datetime, now: datetime) -> bool:
    age = (now - captured_at).total_seconds()
    return -BROWSER_PUSH_MAX_FUTURE_SKEW_SECONDS <= age < BROWSER_PUSH_MAX_PAST_AGE_SECONDS


def decode_browser_push_payload(
    payload: bytes,
    *,
    stream_id: str,
    camera_external_id: str,
    session_id: UUID,
    now: datetime,
) -> FrameEnvelope:
    """Validate the locked binary push frame envelope and decode packed BGR24 pixels."""
    if not isinstance(payload, bytes):
        raise BrowserPushFrameError("UNSUPPORTED_FRAME_TYPE", "binary WS frame required")
    if len(payload) > BROWSER_PUSH_MAX_ENVELOPE_BYTES:
        raise BrowserPushFrameError("FRAME_TOO_LARGE", "binary push frame exceeds 131,584 bytes")
    if len(payload) < 4 + BROWSER_PUSH_MIN_HEADER_BYTES + 1:
        raise BrowserPushFrameError("INVALID_FRAME", "binary push frame truncated")

    header_len = struct.unpack(">I", payload[:4])[0]
    if (
        not BROWSER_PUSH_MIN_HEADER_BYTES <= header_len <= BROWSER_PUSH_MAX_HEADER_BYTES
        or 4 + header_len >= len(payload)
    ):
        raise BrowserPushFrameError("INVALID_FRAME", "invalid binary push header length")

    header_bytes = payload[4 : 4 + header_len]
    if header_bytes.startswith(b"\xef\xbb\xbf"):
        raise BrowserPushFrameError("INVALID_FRAME", "UTF-8 BOM rejected")

    try:
        header_obj = json.loads(header_bytes.decode("utf-8"), object_pairs_hook=_unique_json_object)
        if not isinstance(header_obj, dict):
            raise ValueError("header must be a JSON object")
        header = _PushBinaryHeader.model_validate(header_obj)
    except (ValueError, UnicodeDecodeError):
        raise BrowserPushFrameError("INVALID_FRAME", "malformed binary push header") from None

    jpeg = payload[4 + header_len :]
    if len(jpeg) > BROWSER_PUSH_MAX_JPEG_BYTES:
        raise BrowserPushFrameError("FRAME_TOO_LARGE", "JPEG payload exceeds 130,000 bytes")
    if len(jpeg) < 2 or not jpeg.startswith(_JPEG_SOI_MAGIC):
        raise BrowserPushFrameError("INVALID_FRAME", "invalid JPEG SOI marker")

    if UUID(header.lease_id) != session_id:
        raise BrowserPushFrameError("LEASE_MISMATCH", "browser push frame leaseId mismatch")

    try:
        captured_at = datetime.fromisoformat(header.captured_at)
    except ValueError:
        raise BrowserPushFrameError("INVALID_FRAME", "invalid capturedAt timestamp") from None

    if not _is_fresh_push_timestamp(captured_at, now):
        raise BrowserPushFrameError("FRAME_STALE", "stale or future frame timestamp")

    try:
        with Image.open(BytesIO(jpeg), formats=("JPEG",)) as image:
            if image.size != (header.width, header.height):
                raise ValueError("declared dimensions do not match JPEG")
            bgr_payload = image.convert("RGB").tobytes("raw", "BGR")
    except (ValueError, OSError, Image.DecompressionBombError):
        raise BrowserPushFrameError("INVALID_FRAME", "invalid JPEG image or dimensions") from None

    return FrameEnvelope(
        stream_id=stream_id,
        session_id=session_id,
        camera_external_id=camera_external_id,
        captured_at=captured_at,
        width=header.width,
        height=header.height,
        sequence_number=header.sequence,
        payload=bgr_payload,
    )


class BrowserPushFrameSource:
    """Bounded 1-slot latest-frame push source for continuous authenticated WS ingest."""

    def __init__(
        self,
        *,
        stream_id: str,
        camera_external_id: str,
        session_id: UUID,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        read_timeout_seconds: float = 2.0,
    ) -> None:
        if not stream_id or not camera_external_id or len(camera_external_id) > 128:
            raise ValueError("invalid browser push source identity")
        if not math.isfinite(read_timeout_seconds) or not 0 < read_timeout_seconds <= 30.0:
            raise ValueError("invalid browser push read timeout")
        self._stream_id = stream_id
        self._camera_external_id = camera_external_id
        self._session_id = session_id
        self._clock = clock
        self._read_timeout = read_timeout_seconds
        self._connected = False
        self._closed = False
        self._revoked = False
        self._latest: FrameEnvelope | None = None
        self._available = asyncio.Event()
        self._closed_event = asyncio.Event()
        self._ws_client_connected = False
        self._ws_connected_event = asyncio.Event()
        self._ws_streaming_event = asyncio.Event()
        self._ws_connection_epoch = 0
        self._ws_frame_consumed = False
        self._ws_disconnected_event = asyncio.Event()
        self._ws_disconnected_event.set()
        self._push_lock = asyncio.Lock()
        self._pending_read: asyncio.Task[FrameEnvelope | None] | None = None
        self._last_pushed_sequence = 0
        self._last_read_sequence = 0
        self._accepted_count = 0
        self._dropped_count = 0

    @property
    def source_id(self) -> str:
        return self._stream_id

    @property
    def camera_external_id(self) -> str:
        return self._camera_external_id

    @property
    def assigned_session_id(self) -> UUID:
        return self._session_id

    @property
    def read_timeout_seconds(self) -> float:
        return self._read_timeout

    @property
    def is_connected(self) -> bool:
        return self._connected and not self._closed and not self._revoked

    @property
    def has_active_ws_client(self) -> bool:
        return self._ws_client_connected and self.is_connected

    @property
    def has_streaming_ws_client(self) -> bool:
        return self.has_active_ws_client and self._ws_streaming_event.is_set()

    @property
    def accepted_count(self) -> int:
        return self._accepted_count

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    @property
    def last_accepted_sequence(self) -> int:
        return self._last_pushed_sequence

    def mark_ws_connected(self) -> None:
        if self._revoked:
            return
        if not self._ws_client_connected:
            self._ws_connection_epoch += 1
            self._ws_frame_consumed = False
            self.clear()
            self._ws_streaming_event.clear()
        self._ws_client_connected = True
        self._ws_disconnected_event.clear()
        self._ws_connected_event.set()

    def mark_ws_disconnected(self) -> None:
        self._ws_connection_epoch += 1
        self._ws_frame_consumed = False
        self._ws_client_connected = False
        self.clear()
        self._ws_streaming_event.clear()
        self._ws_connected_event.clear()
        self._ws_disconnected_event.set()

    async def wait_ws_connected(self) -> None:
        await self._ws_connected_event.wait()

    async def wait_ws_streaming(self) -> None:
        await self._ws_streaming_event.wait()

    async def wait_ws_disconnected(self) -> None:
        await self._ws_disconnected_event.wait()

    def advance_sequence_floor(self, sequence: int) -> None:
        if sequence > self._last_pushed_sequence:
            self._last_pushed_sequence = sequence
        if sequence > self._last_read_sequence:
            self._last_read_sequence = sequence
        if self._latest is not None and self._latest.sequence_number <= sequence:
            self._latest = None
            self._available.clear()
            if not self._ws_frame_consumed:
                self._ws_streaming_event.clear()

    async def connect(self) -> None:
        if self._connected or self._pending_read is not None:
            raise SourceConnectionError("browser push source is already connected")
        if self._revoked:
            raise SourceConnectionError("browser push source has been revoked")
        self._closed = False
        self._closed_event.clear()
        self._connected = True

    def clear(self) -> None:
        """Immediately wipe any buffered frame pixels without closing the source."""
        self._latest = None
        self._available.clear()

    def revoke(self) -> None:
        """Fail-closed revocation: wipe buffered pixels and unblock any waiting reader."""
        self._revoked = True
        self._closed = True
        self._connected = False
        self._latest = None
        self._available.clear()
        self.mark_ws_disconnected()
        self._closed_event.set()

    async def push_payload(self, payload: bytes) -> FrameEnvelope:
        """Validate, decode, and store latest frame (1-in-flight, drop-old overwrite)."""
        if not self._connected or self._closed or self._revoked:
            raise BrowserPushFrameError("GENERATION_REVOKED", "browser push source is closed")
        if not isinstance(payload, bytes):
            raise BrowserPushFrameError("UNSUPPORTED_FRAME_TYPE", "binary WS frame required")
        async with self._push_lock:
            if not self._connected or self._closed or self._revoked:
                raise BrowserPushFrameError("GENERATION_REVOKED", "browser push source is closed")
            connection_epoch = self._ws_connection_epoch
            frame = await asyncio.to_thread(
                decode_browser_push_payload,
                payload,
                stream_id=self._stream_id,
                camera_external_id=self._camera_external_id,
                session_id=self._session_id,
                now=self._clock(),
            )
            if not self._connected or self._closed or self._revoked:
                raise BrowserPushFrameError(
                    "GENERATION_REVOKED", "browser push source closed during decode"
                )
            if connection_epoch != self._ws_connection_epoch:
                raise BrowserPushFrameError(
                    "GENERATION_REVOKED", "browser WS connection changed during decode"
                )
            if not _is_fresh_push_timestamp(frame.captured_at, self._clock()):
                raise BrowserPushFrameError(
                    "FRAME_STALE", "browser push frame expired during decode"
                )
            if frame.sequence_number <= self._last_pushed_sequence:
                raise BrowserPushFrameError(
                    "NON_MONOTONIC_SEQUENCE", "browser push frame sequence did not advance"
                )
            self._last_pushed_sequence = frame.sequence_number
            self._accepted_count += 1
            if self._latest is not None:
                self._dropped_count += 1
            self._latest = frame
            self._available.set()
            if self.has_active_ws_client:
                self._ws_streaming_event.set()
            return frame

    async def read_frame(self) -> FrameEnvelope | None:
        if self._closed or self._revoked:
            return None
        if not self._connected or self._pending_read is not None:
            raise SourceReadError("browser push source cannot start a read")
        pending = asyncio.create_task(self._wait_next_fresh_frame())
        self._pending_read = pending
        try:
            frame = await pending
            if self._closed or self._revoked or frame is None:
                return None
            if frame.sequence_number <= self._last_read_sequence:
                raise SourceReadError("browser push frame sequence did not advance")
            self._last_read_sequence = frame.sequence_number
            if self.has_active_ws_client:
                self._ws_frame_consumed = True
            return frame
        except asyncio.CancelledError:
            if not pending.done():
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
            caller = asyncio.current_task()
            if (self._closed or self._revoked) and caller is not None and not caller.cancelling():
                return None
            raise
        finally:
            self._pending_read = None

    async def _wait_next_fresh_frame(self) -> FrameEnvelope | None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._read_timeout
        while True:
            if self._closed or self._revoked:
                return None
            if self._latest is not None:
                frame = self._latest
                self._latest = None
                self._available.clear()
                if _is_fresh_push_timestamp(frame.captured_at, self._clock()):
                    return frame
                continue
            remaining = deadline - loop.time()
            if remaining <= 0:
                if self.has_active_ws_client:
                    raise SourceIdleTimeoutError(
                        "browser push ingest did not supply a frame in time"
                    )
                raise SourceTimeoutError("browser push ingest did not supply a frame in time")
            avail_task = asyncio.create_task(self._available.wait())
            close_task = asyncio.create_task(self._closed_event.wait())
            try:
                done, pending = await asyncio.wait(
                    (avail_task, close_task),
                    timeout=remaining,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                if not done:
                    if self.has_active_ws_client:
                        raise SourceIdleTimeoutError(
                            "browser push ingest did not supply a frame in time"
                        )
                    raise SourceTimeoutError("browser push ingest did not supply a frame in time")
                if close_task in done:
                    return None
            except BaseException:
                for task in (avail_task, close_task):
                    if not task.done():
                        task.cancel()
                with suppress(Exception):
                    await asyncio.gather(avail_task, close_task, return_exceptions=True)
                raise

    async def close(self) -> None:
        # StreamWorker may transiently reconnect while the transport socket remains open.
        self._ws_connection_epoch += 1
        self._ws_frame_consumed = False
        self._ws_streaming_event.clear()
        self._closed = True
        self._connected = False
        self._latest = None
        self._available.clear()
        self._closed_event.set()
        pending = self._pending_read
        if pending is not None:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)


_SWITCH_TRANSPORT = object()


class HybridBrowserFrameSource(BrowserUplinkFrameSource):
    """Prefer authenticated WS push frames with zero HTTP polling; fall back to HTTP pull."""

    def __init__(
        self,
        *,
        push_source: BrowserPushFrameSource,
        fallback_source: BrowserUplinkFrameSource,
        read_timeout_seconds: float | None = None,
    ) -> None:
        if (
            push_source.source_id != fallback_source.source_id
            or push_source.camera_external_id != fallback_source.camera_external_id
            or push_source.assigned_session_id != fallback_source.assigned_session_id
        ):
            raise ValueError("Hybrid browser sources must share stream, camera, and lease identity")
        timeout = (
            push_source.read_timeout_seconds
            if read_timeout_seconds is None
            else read_timeout_seconds
        )
        if not math.isfinite(timeout) or not 0 < timeout <= 30.0:
            raise ValueError("invalid hybrid browser read timeout")
        self._push = push_source
        self._fallback = fallback_source
        self._stream_id = push_source.source_id
        self._camera_external_id = push_source.camera_external_id
        self._session_id = push_source.assigned_session_id
        self._read_timeout = timeout
        self._connected = False
        self._closed = False
        self._revoked = False
        self._closed_event = asyncio.Event()
        self._pending_read: asyncio.Task[FrameEnvelope | None] | None = None
        self._last_sequence = max(
            push_source.last_accepted_sequence,
            fallback_source.last_sequence,
        )

    @property
    def source_id(self) -> str:
        return self._stream_id

    @property
    def camera_external_id(self) -> str:
        return self._camera_external_id

    @property
    def assigned_session_id(self) -> UUID:
        return self._session_id

    @property
    def last_sequence(self) -> int:
        return self._last_sequence

    @property
    def is_connected(self) -> bool:
        return (
            self._connected and not self._closed and not self._revoked and self._push.is_connected
        )

    @property
    def has_active_ws_client(self) -> bool:
        return self._push.has_active_ws_client

    @property
    def push_source(self) -> BrowserPushFrameSource:
        return self._push

    @property
    def fallback_source(self) -> BrowserUplinkFrameSource:
        return self._fallback

    async def connect(self) -> None:
        if self._revoked:
            raise SourceConnectionError("hybrid browser source has been revoked")
        if self._connected or self._pending_read is not None:
            raise SourceConnectionError("hybrid browser source is already connected")
        self._closed = False
        self._closed_event.clear()
        if not self._push.is_connected:
            await self._push.connect()
        self._connected = True

    def revoke(self) -> None:
        """Fail-closed permanent revocation of both WS push and HTTP fallback sources."""
        self._revoked = True
        self._closed = True
        self._connected = False
        self._push.revoke()
        self._fallback.revoke()
        self._closed_event.set()

    async def read_frame(self) -> FrameEnvelope | None:
        if self._closed or self._revoked:
            return None
        if not self._connected or self._pending_read is not None:
            raise SourceReadError("hybrid browser source cannot start a read")
        pending = asyncio.create_task(self._read_next_frame())
        self._pending_read = pending
        try:
            frame = await pending
            if self._closed or self._revoked or frame is None:
                return None
            if frame.sequence_number <= self._last_sequence:
                raise SourceReadError("Browser frame sequence did not advance")
            self._last_sequence = frame.sequence_number
            self._push.advance_sequence_floor(frame.sequence_number)
            self._fallback.advance_sequence_floor(frame.sequence_number)
            return frame
        except asyncio.CancelledError:
            if not pending.done():
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
            caller = asyncio.current_task()
            if (self._closed or self._revoked) and caller is not None and not caller.cancelling():
                return None
            raise
        finally:
            self._pending_read = None

    async def _wait_retry_or_ws(self, delay: float) -> bool:
        if delay <= 0:
            return self._push.has_streaming_ws_client
        ws_task = asyncio.create_task(self._push.wait_ws_streaming())
        close_task = asyncio.create_task(self._closed_event.wait())
        try:
            done, pending = await asyncio.wait(
                (ws_task, close_task),
                timeout=delay,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            return (
                ws_task in done
                and self._push.has_streaming_ws_client
                and not self._closed
                and not self._revoked
            )
        except BaseException:
            for task in (ws_task, close_task):
                if not task.done():
                    task.cancel()
            with suppress(Exception):
                await asyncio.gather(ws_task, close_task, return_exceptions=True)
            raise

    async def _read_next_frame(self) -> FrameEnvelope | None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._read_timeout
        initial_retry_delay = min(0.25, max(0.02, self._read_timeout / 4.0))
        fallback_retry_delay = initial_retry_delay
        last_transport_error: SourceTransientTransportError | None = None
        switches = 0
        while True:
            if self._closed or self._revoked or not self._push.is_connected:
                return None
            remaining = deadline - loop.time()
            if remaining <= 0:
                if last_transport_error is not None:
                    raise SourceTransientTransportError(
                        str(last_transport_error),
                        keep_connected=True,
                        wait_ready=self._push.wait_ws_streaming,
                    )
                if self._push.has_streaming_ws_client:
                    raise SourceIdleTimeoutError(
                        "hybrid browser source did not supply a frame in time"
                    )
                raise SourceTimeoutError(
                    "hybrid browser source did not supply a frame in time",
                    keep_connected=True,
                    wait_ready=self._push.wait_ws_streaming,
                )
            if self._push.has_streaming_ws_client:
                if self._fallback.is_connected:
                    await self._fallback.close()
                outcome = await self._read_from_push_until_disconnect(remaining)
            else:
                self._fallback.advance_sequence_floor(self._last_sequence)
                if not self._fallback.is_connected:
                    await self._fallback.connect()
                try:
                    outcome = await self._read_from_fallback_until_ws(remaining)
                except SourceTransientTransportError as exc:
                    last_transport_error = exc
                    if self._closed or self._revoked:
                        return None
                    if self._push.has_streaming_ws_client:
                        outcome = _SWITCH_TRANSPORT
                    else:
                        remaining = deadline - loop.time()
                        if remaining <= 0:
                            raise SourceTransientTransportError(
                                str(exc),
                                keep_connected=True,
                                wait_ready=self._push.wait_ws_streaming,
                            ) from None
                        sleep_delay = min(fallback_retry_delay, remaining)
                        waited_for_ws = await self._wait_retry_or_ws(sleep_delay)
                        if self._closed or self._revoked:
                            return None
                        if waited_for_ws or self._push.has_streaming_ws_client:
                            outcome = _SWITCH_TRANSPORT
                        elif sleep_delay >= remaining or deadline - loop.time() <= 0:
                            raise SourceTransientTransportError(
                                str(exc),
                                keep_connected=True,
                                wait_ready=self._push.wait_ws_streaming,
                            ) from None
                        else:
                            fallback_retry_delay = min(fallback_retry_delay * 2.0, 1.0)
                            continue
                except SourceTimeoutError as exc:
                    if self._closed or self._revoked:
                        return None
                    if self._push.has_streaming_ws_client:
                        outcome = _SWITCH_TRANSPORT
                    elif last_transport_error is not None:
                        raise SourceTransientTransportError(
                            str(last_transport_error),
                            keep_connected=True,
                            wait_ready=self._push.wait_ws_streaming,
                        ) from None
                    else:
                        raise SourceTimeoutError(
                            str(exc),
                            keep_connected=True,
                            wait_ready=self._push.wait_ws_streaming,
                        ) from None
            if outcome is _SWITCH_TRANSPORT:
                last_transport_error = None
                fallback_retry_delay = initial_retry_delay
                if switches < 2:
                    switches += 1
                    deadline = loop.time() + self._read_timeout
                continue
            return outcome

    async def _read_from_push_until_disconnect(
        self, remaining: float
    ) -> FrameEnvelope | None | object:
        push_task = asyncio.create_task(self._push.read_frame())
        disconnect_task = asyncio.create_task(self._push.wait_ws_disconnected())
        close_task = asyncio.create_task(self._closed_event.wait())
        try:
            done, pending = await asyncio.wait(
                (push_task, disconnect_task, close_task),
                timeout=remaining,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            if not done:
                if self._closed or self._revoked:
                    return None
                if self._push.has_streaming_ws_client:
                    raise SourceIdleTimeoutError(
                        "browser push ingest did not supply a frame in time"
                    )
                raise SourceTimeoutError(
                    "browser push ingest did not supply a frame in time",
                    keep_connected=True,
                    wait_ready=self._push.wait_ws_streaming,
                )
            if close_task in done or self._closed or self._revoked:
                return None
            if push_task in done:
                try:
                    frame = push_task.result()
                except SourceIdleTimeoutError:
                    raise
                except SourceTimeoutError as exc:
                    if self._closed or self._revoked:
                        return None
                    if disconnect_task in done or not self._push.has_streaming_ws_client:
                        return _SWITCH_TRANSPORT
                    raise SourceIdleTimeoutError(str(exc)) from None
                if frame is not None:
                    return frame
            if disconnect_task in done and not self._closed and not self._revoked:
                return _SWITCH_TRANSPORT
            return None
        except BaseException:
            for task in (push_task, disconnect_task, close_task):
                if not task.done():
                    task.cancel()
            with suppress(Exception):
                await asyncio.gather(push_task, disconnect_task, close_task, return_exceptions=True)
            raise

    async def _read_from_fallback_until_ws(self, remaining: float) -> FrameEnvelope | None | object:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + remaining
        fallback_task = asyncio.create_task(self._fallback.read_frame())
        ws_task = asyncio.create_task(self._push.wait_ws_streaming())
        close_task = asyncio.create_task(self._closed_event.wait())
        try:
            while True:
                done, pending = await asyncio.wait(
                    (fallback_task, ws_task, close_task),
                    timeout=max(0.0, deadline - loop.time()),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if (
                    ws_task in done
                    and not self._push.has_streaming_ws_client
                    and fallback_task not in done
                    and close_task not in done
                    and not self._closed
                    and not self._revoked
                ):
                    # A same-tick disconnect can clear readiness after waking the waiter.
                    # Keep the in-flight HTTP read rather than canceling usable pixels.
                    ws_task = asyncio.create_task(self._push.wait_ws_streaming())
                    continue
                break
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            if not done:
                if self._fallback.is_connected:
                    await self._fallback.close()
                raise SourceTimeoutError(
                    "browser uplink did not supply a frame in time",
                    keep_connected=True,
                    wait_ready=self._push.wait_ws_streaming,
                )
            if close_task in done or self._closed or self._revoked:
                return None
            if ws_task in done and self._push.has_streaming_ws_client:
                if self._fallback.is_connected:
                    await self._fallback.close()
                return _SWITCH_TRANSPORT
            try:
                frame = fallback_task.result()
            except (SourceReadError, SourceTimeoutError):
                if self._fallback.is_connected:
                    await self._fallback.close()
                if self._closed or self._revoked:
                    return None
                if self._push.has_streaming_ws_client:
                    return _SWITCH_TRANSPORT
                raise
            if frame is None:
                if self._fallback.is_connected:
                    await self._fallback.close()
                if self._push.has_streaming_ws_client:
                    return _SWITCH_TRANSPORT
                return None
            return frame
        except BaseException:
            for task in (fallback_task, ws_task, close_task):
                if not task.done():
                    task.cancel()
            with suppress(Exception):
                await asyncio.gather(fallback_task, ws_task, close_task, return_exceptions=True)
            raise

    async def close(self) -> None:
        self._closed = True
        self._connected = False
        self._closed_event.set()
        pending = self._pending_read
        try:
            if pending is not None:
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
        finally:
            try:
                await self._push.close()
            finally:
                await self._fallback.close()
