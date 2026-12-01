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
    SourceReadError,
    SourceTimeoutError,
)

_JPEG_PREFIX = "data:image/jpeg;base64,"
_JPEG_SOI_MAGIC = b"\xff\xd8\xff"
_MAX_INT63 = 9_223_372_036_854_775_807
_UUID_PATTERN = r"^[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}$"
_RFC3339_PATTERN = (
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]{1,6})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])$"
)

BROWSER_PUSH_MAX_JPEG_BYTES = 130_000
BROWSER_PUSH_MAX_ENVELOPE_BYTES = 160_000
BROWSER_PUSH_MAX_HEADER_BYTES = 4_096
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
        self._pending: asyncio.Task[FrameEnvelope | None] | None = None
        self._last_sequence = 0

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
    def assigned_session_id(self) -> UUID:
        return self._session_id

    @property
    def is_connected(self) -> bool:
        return self._stream is not None

    async def connect(self) -> None:
        if self._stream is not None or self._pending is not None:
            raise SourceConnectionError("browser uplink source is already connected")
        self._stream = self._packets()

    async def read_frame(self) -> FrameEnvelope | None:
        stream = self._stream
        if stream is None or self._pending is not None:
            raise SourceReadError("browser uplink source cannot start a read")
        pending = asyncio.create_task(self._next_frame(stream))
        self._pending = pending
        try:
            frame = await pending
            if self._stream is not stream or frame is None:
                return None
            if frame.sequence_number <= self._last_sequence:
                raise SourceReadError("Browser frame sequence did not advance")
            self._last_sequence = frame.sequence_number
            return frame
        except asyncio.CancelledError:
            caller = asyncio.current_task()
            if self._stream is not stream and caller is not None and not caller.cancelling():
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
        stream = self._stream
        self._stream = None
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


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


class _PushBinaryHeader(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    type: Literal["browser-push-frame"]
    version: int = Field(ge=1, le=1)
    camera_external_id: str = Field(min_length=1, max_length=128, alias="cameraExternalId")
    lease_id: str = Field(pattern=_UUID_PATTERN, alias="leaseId")
    sequence: int = Field(ge=1, le=_MAX_INT63)
    captured_at: str = Field(pattern=_RFC3339_PATTERN, alias="capturedAt")
    width: int = Field(ge=1, le=640)
    height: int = Field(ge=1, le=640)
    byte_length: int = Field(ge=3, le=BROWSER_PUSH_MAX_JPEG_BYTES, alias="byteLength")


def encode_browser_push_binary_frame(
    *,
    camera_external_id: str,
    lease_id: UUID | str,
    sequence: int,
    captured_at: str,
    width: int,
    height: int,
    jpeg_bytes: bytes,
) -> bytes:
    """Pack a bounded binary push frame (4-byte header len + UTF-8 JSON header + raw JPEG)."""
    header_bytes = json.dumps(
        {
            "type": "browser-push-frame",
            "version": 1,
            "cameraExternalId": camera_external_id,
            "leaseId": str(lease_id),
            "sequence": sequence,
            "capturedAt": captured_at,
            "width": width,
            "height": height,
            "byteLength": len(jpeg_bytes),
        },
        separators=(",", ":"),
    ).encode("utf-8")
    return struct.pack(">I", len(header_bytes)) + header_bytes + jpeg_bytes


def _is_fresh_push_timestamp(captured_at: datetime, now: datetime) -> bool:
    age = (now - captured_at).total_seconds()
    return -BROWSER_PUSH_MAX_FUTURE_SKEW_SECONDS <= age < BROWSER_PUSH_MAX_PAST_AGE_SECONDS


def decode_browser_push_payload(
    payload: bytes | str,
    *,
    stream_id: str,
    camera_external_id: str,
    session_id: UUID,
    now: datetime,
) -> FrameEnvelope:
    """Validate a bounded binary or JSON push frame and decode packed BGR24 pixels."""
    try:
        if isinstance(payload, bytes):
            if len(payload) < 7 or len(payload) > BROWSER_PUSH_MAX_ENVELOPE_BYTES:
                raise ValueError("envelope byte length out of bounds")
            header_len = struct.unpack(">I", payload[:4])[0]
            if (
                header_len == 0
                or header_len > BROWSER_PUSH_MAX_HEADER_BYTES
                or 4 + header_len >= len(payload)
            ):
                raise ValueError("invalid binary frame header length")
            header_bytes = payload[4 : 4 + header_len]
            if header_bytes.startswith(b"\xef\xbb\xbf"):
                raise ValueError("BOM rejected")
            header_obj = json.loads(
                header_bytes.decode("utf-8"), object_pairs_hook=_unique_json_object
            )
            header = _PushBinaryHeader.model_validate(header_obj)
            jpeg = payload[4 + header_len :]
            if len(jpeg) != header.byte_length:
                raise ValueError("declared byteLength mismatch")
            actual_external = header.camera_external_id
            actual_session = header.lease_id
            sequence_number = header.sequence
            captured_at_raw = header.captured_at
            width = header.width
            height = header.height
        elif isinstance(payload, str):
            if payload.startswith("\ufeff"):
                raise ValueError("BOM rejected")
            encoded_text = payload.encode("utf-8")
            if len(encoded_text) == 0 or len(encoded_text) > BROWSER_PUSH_MAX_ENVELOPE_BYTES:
                raise ValueError("envelope byte length out of bounds")
            data = json.loads(payload, object_pairs_hook=_unique_json_object)
            packet = _MediaPacket.model_validate(data)
            if not packet.image_data_url.startswith(_JPEG_PREFIX):
                raise ValueError("invalid image data URL")
            jpeg = base64.b64decode(packet.image_data_url[len(_JPEG_PREFIX) :], validate=True)
            actual_external = packet.camera_external_id
            actual_session = packet.session_id
            sequence_number = int(packet.sequence_number)
            captured_at_raw = packet.captured_at
            width = packet.width
            height = packet.height
        else:
            raise ValueError("unsupported payload type")

        if (
            actual_external != camera_external_id
            or UUID(actual_session) != session_id
            or not 1 <= sequence_number <= _MAX_INT63
            or len(jpeg) < 3
            or len(jpeg) > BROWSER_PUSH_MAX_JPEG_BYTES
            or not jpeg.startswith(_JPEG_SOI_MAGIC)
        ):
            raise ValueError("invalid scope, sequence, or JPEG bounds")

        captured_at = datetime.fromisoformat(captured_at_raw)
        if not _is_fresh_push_timestamp(captured_at, now):
            raise ValueError("stale or future frame timestamp")

        with Image.open(BytesIO(jpeg), formats=("JPEG",)) as image:
            if image.size != (width, height):
                raise ValueError("declared dimensions do not match JPEG")
            bgr_payload = image.convert("RGB").tobytes("raw", "BGR")

        return FrameEnvelope(
            stream_id=stream_id,
            session_id=session_id,
            camera_external_id=camera_external_id,
            captured_at=captured_at,
            width=width,
            height=height,
            sequence_number=sequence_number,
            payload=bgr_payload,
        )
    except (
        ValueError,
        OSError,
        UnicodeDecodeError,
        struct.error,
        Image.DecompressionBombError,
    ):
        raise SourceReadError("invalid browser push frame") from None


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
    def assigned_session_id(self) -> UUID:
        return self._session_id

    @property
    def is_connected(self) -> bool:
        return self._connected and not self._closed and not self._revoked

    @property
    def accepted_count(self) -> int:
        return self._accepted_count

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    @property
    def last_accepted_sequence(self) -> int:
        return self._last_pushed_sequence

    async def connect(self) -> None:
        if self._connected or self._pending_read is not None:
            raise SourceConnectionError("browser push source is already connected")
        if self._closed or self._revoked:
            raise SourceConnectionError("browser push source has been closed")
        self._connected = True

    def clear(self) -> None:
        """Immediately wipe any buffered frame pixels without closing the source."""
        self._latest = None
        self._available.clear()

    def revoke(self) -> None:
        """Fail-closed revocation: wipe buffered pixels and unblock any waiting reader."""
        self._revoked = True
        self._connected = False
        self._latest = None
        self._available.clear()
        self._closed_event.set()

    async def push_payload(self, payload: bytes | str) -> FrameEnvelope:
        """Validate, decode, and store latest frame (1-in-flight, drop-old overwrite)."""
        if self._closed or self._revoked:
            raise SourceReadError("browser push source is closed")
        async with self._push_lock:
            if self._closed or self._revoked:
                raise SourceReadError("browser push source is closed")
            frame = await asyncio.to_thread(
                decode_browser_push_payload,
                payload,
                stream_id=self._stream_id,
                camera_external_id=self._camera_external_id,
                session_id=self._session_id,
                now=self._clock(),
            )
            if self._closed or self._revoked:
                raise SourceReadError("browser push source closed during decode")
            if not _is_fresh_push_timestamp(frame.captured_at, self._clock()):
                raise SourceReadError("browser push frame expired during decode")
            if frame.sequence_number <= self._last_pushed_sequence:
                raise SourceReadError("browser push frame sequence did not advance")
            self._last_pushed_sequence = frame.sequence_number
            self._accepted_count += 1
            if self._latest is not None:
                self._dropped_count += 1
            self._latest = frame
            self._available.set()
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
            return frame
        except asyncio.CancelledError:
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
        self._closed = True
        self._connected = False
        self._latest = None
        self._available.clear()
        self._closed_event.set()
        pending = self._pending_read
        if pending is not None:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
