"""Server-only authenticated WebSocket push ingest router for browser camera workers."""

from __future__ import annotations

import asyncio
import json
import math
import re
import secrets
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import SecretStr

from smartsite_ai.ingestion.browser_uplink import (
    BROWSER_PUSH_MAX_ENVELOPE_BYTES,
    BrowserPushFrameError,
    BrowserPushFrameSource,
)

BROWSER_PUSH_RECOMMENDED_INTERVAL_MS = 67
_LOWER_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


@dataclass(frozen=True, slots=True)
class BrowserPushIngestBinding:
    """Immutable per-camera generation/lease binding for authenticated WS push ingest."""

    camera_id: str
    camera_external_id: str
    generation_id: str
    lease_id: str
    source: BrowserPushFrameSource
    is_current: Callable[[], bool] | None = None

    def __post_init__(self) -> None:
        for field_value in (self.camera_id, self.generation_id, self.lease_id):
            if _LOWER_UUID_RE.fullmatch(field_value) is None:
                raise ValueError("Ingest binding UUID fields must be lowercase canonical UUIDs")
        if (
            not self.camera_external_id
            or not self.camera_external_id.strip()
            or len(self.camera_external_id) > 128
            or not self.camera_external_id.isprintable()
        ):
            raise ValueError("Invalid ingest cameraExternalId")
        if str(self.source.assigned_session_id).lower() != self.lease_id:
            raise ValueError("Ingest source session_id must match lease_id")


def _single_header(websocket: WebSocket, name: str) -> str | None:
    values = websocket.headers.getlist(name)
    if len(values) != 1:
        return None
    return values[0]


def extract_browser_ingest_headers(websocket: WebSocket) -> tuple[str, str, str, str] | None:
    """Strictly parse required binding headers and reject any query parameters fail-closed."""
    if websocket.query_params:
        return None
    camera_id = _single_header(websocket, "x-smartsite-camera-id")
    generation_id = _single_header(websocket, "x-smartsite-worker-generation")
    lease_id = _single_header(websocket, "x-smartsite-browser-lease-id")
    camera_external_id = _single_header(websocket, "x-smartsite-camera-external-id")
    if (
        camera_id is None
        or generation_id is None
        or lease_id is None
        or camera_external_id is None
        or _LOWER_UUID_RE.fullmatch(camera_id) is None
        or _LOWER_UUID_RE.fullmatch(generation_id) is None
        or _LOWER_UUID_RE.fullmatch(lease_id) is None
        or not camera_external_id.strip()
        or len(camera_external_id) > 128
        or not camera_external_id.isprintable()
    ):
        return None
    return camera_id, generation_id, lease_id, camera_external_id


def format_browser_ingest_ack(sequence: int, now: datetime) -> str:
    """Build exact JSON text ack payload for strict 1-in-flight backpressure."""
    received_at = now.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    return json.dumps(
        {
            "type": "ack",
            "v": 1,
            "sequence": sequence,
            "receivedAt": received_at,
            "recommendedIntervalMs": BROWSER_PUSH_RECOMMENDED_INTERVAL_MS,
        },
        separators=(",", ":"),
    )


def format_browser_ingest_error(code: str) -> str:
    """Build exact fail-closed JSON text error payload emitted before closing WS."""
    return json.dumps({"type": "error", "v": 1, "code": code}, separators=(",", ":"))


def browser_push_ingest_router(
    bindings: Mapping[str, BrowserPushIngestBinding],
    service_token: SecretStr,
    *,
    max_message_bytes: int = BROWSER_PUSH_MAX_ENVELOPE_BYTES,
    idle_timeout_seconds: float = 10.0,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> APIRouter:
    """Build server-only /v1/realtime/browser-ingest WebSocket router (fail-closed per frame)."""
    token = service_token.get_secret_value()
    if not 32 <= len(token) <= 4096 or not token.isascii() or any(c.isspace() for c in token):
        raise ValueError("A bounded server-only ingest token is required")
    if not 1 <= max_message_bytes <= BROWSER_PUSH_MAX_ENVELOPE_BYTES:
        raise ValueError("Browser ingest max_message_bytes must be bounded")
    if not math.isfinite(idle_timeout_seconds) or not 0 < idle_timeout_seconds <= 60.0:
        raise ValueError("Browser ingest idle_timeout_seconds must be bounded")

    expected_auth = ("Bearer " + token).encode("ascii")
    active_cameras: set[str] = set()
    router = APIRouter()

    def _binding_still_valid(camera_external_id: str, binding: BrowserPushIngestBinding) -> bool:
        if bindings.get(camera_external_id) is not binding:
            return False
        if not binding.source.is_connected:
            return False
        return binding.is_current is None or bool(binding.is_current())

    @router.websocket("/v1/realtime/browser-ingest")
    async def browser_ingest(websocket: WebSocket) -> None:
        auth = _single_header(websocket, "authorization")
        if auth is None or not secrets.compare_digest(auth.encode("utf-8"), expected_auth):
            await websocket.close(code=1008)
            return

        parsed_headers = extract_browser_ingest_headers(websocket)
        if parsed_headers is None:
            await websocket.close(code=1008)
            return
        camera_id, generation_id, lease_id, camera_external_id = parsed_headers

        binding = bindings.get(camera_external_id)
        if (
            binding is None
            or binding.camera_external_id != camera_external_id
            or binding.camera_id != camera_id
            or binding.generation_id != generation_id
            or binding.lease_id != lease_id
            or not _binding_still_valid(camera_external_id, binding)
            or camera_external_id in active_cameras
        ):
            await websocket.close(code=1008)
            return

        active_cameras.add(camera_external_id)
        close_code: int | None = None
        error_code: str | None = None
        ws_marked = False
        try:
            await websocket.accept(
                headers=[(b"x-smartsite-worker-generation", binding.generation_id.encode("ascii"))]
            )
            binding.source.mark_ws_connected()
            ws_marked = True
            while True:
                # Re-verify live authority before every frame (zero permission timer cache).
                if not _binding_still_valid(camera_external_id, binding):
                    error_code = "GENERATION_REVOKED"
                    close_code = 1008
                    break
                try:
                    async with asyncio.timeout(idle_timeout_seconds):
                        message = await websocket.receive()
                except TimeoutError:
                    error_code = "INGEST_IDLE_TIMEOUT"
                    close_code = 1001
                    break
                except WebSocketDisconnect:
                    break

                if message.get("type") == "websocket.disconnect":
                    break

                # Reject text frames and non-binary payloads fail-closed.
                raw_bytes = message.get("bytes")
                if raw_bytes is None or message.get("text") is not None:
                    error_code = "UNSUPPORTED_FRAME_TYPE"
                    close_code = 1008
                    break

                if len(raw_bytes) == 0:
                    error_code = "INVALID_FRAME"
                    close_code = 1008
                    break
                if len(raw_bytes) > max_message_bytes:
                    error_code = "FRAME_TOO_LARGE"
                    close_code = 1009
                    break

                # Re-verify live authority immediately after receive before decode.
                if not _binding_still_valid(camera_external_id, binding):
                    error_code = "GENERATION_REVOKED"
                    close_code = 1008
                    break

                try:
                    frame = await binding.source.push_payload(raw_bytes)
                except BrowserPushFrameError as exc:
                    error_code = exc.code
                    close_code = 1009 if exc.code == "FRAME_TOO_LARGE" else 1008
                    break

                # Re-verify live authority immediately after decode so revoked pixels never remain.
                if not _binding_still_valid(camera_external_id, binding):
                    binding.source.clear()
                    error_code = "GENERATION_REVOKED"
                    close_code = 1008
                    break

                await websocket.send_text(format_browser_ingest_ack(frame.sequence_number, clock()))
        finally:
            binding.source.clear()
            if ws_marked:
                binding.source.mark_ws_disconnected()
            active_cameras.discard(camera_external_id)
            if error_code is not None:
                with suppress(Exception):
                    await websocket.send_text(format_browser_ingest_error(error_code))
            if close_code is not None:
                with suppress(Exception):
                    await websocket.close(code=close_code)

    return router
