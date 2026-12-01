"""Server-only authenticated WebSocket push ingest router for browser camera workers."""

from __future__ import annotations

import asyncio
import math
import re
import secrets
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import SecretStr
from starlette.datastructures import QueryParams

from smartsite_ai.ingestion.browser_uplink import (
    BROWSER_PUSH_MAX_ENVELOPE_BYTES,
    BrowserPushFrameSource,
)
from smartsite_ai.ingestion.source import SourceReadError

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


def parse_browser_ingest_query(query_params: QueryParams) -> tuple[str, str] | None:
    """Strictly parse (cameraExternalId, leaseId) with zero duplicate or extra query keys."""
    camera: str | None = None
    lease_id: str | None = None
    seen_keys: set[str] = set()
    for key, value in query_params.multi_items():
        if key in seen_keys:
            return None
        seen_keys.add(key)
        if key == "cameraExternalId":
            if not value or len(value) > 128 or not value.isprintable():
                return None
            camera = value
        elif key == "leaseId":
            if _LOWER_UUID_RE.fullmatch(value) is None:
                return None
            lease_id = value
        else:
            return None
    if camera is None or lease_id is None:
        return None
    return camera, lease_id


def _single_header(websocket: WebSocket, name: str) -> str | None:
    values = websocket.headers.getlist(name)
    if len(values) != 1:
        return None
    return values[0]


def browser_push_ingest_router(
    bindings: Mapping[str, BrowserPushIngestBinding],
    service_token: SecretStr,
    *,
    max_message_bytes: int = BROWSER_PUSH_MAX_ENVELOPE_BYTES,
    idle_timeout_seconds: float = 10.0,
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

        parsed_query = parse_browser_ingest_query(websocket.query_params)
        if parsed_query is None:
            await websocket.close(code=1008)
            return
        camera_external_id, lease_id = parsed_query

        camera_id = _single_header(websocket, "x-smartsite-camera-id")
        generation_id = _single_header(websocket, "x-smartsite-worker-generation")
        if (
            camera_id is None
            or generation_id is None
            or _LOWER_UUID_RE.fullmatch(camera_id) is None
            or _LOWER_UUID_RE.fullmatch(generation_id) is None
        ):
            await websocket.close(code=1008)
            return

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
        try:
            await websocket.accept(
                headers=[(b"x-smartsite-worker-generation", binding.generation_id.encode("ascii"))]
            )
            while True:
                # Re-verify live authority before every frame (zero permission timer cache).
                if not _binding_still_valid(camera_external_id, binding):
                    close_code = 1008
                    break
                try:
                    async with asyncio.timeout(idle_timeout_seconds):
                        message = await websocket.receive()
                except TimeoutError:
                    close_code = 1001
                    break
                except WebSocketDisconnect:
                    break

                if message.get("type") == "websocket.disconnect":
                    break

                raw_bytes = message.get("bytes")
                raw_text = message.get("text")
                payload: bytes | str | None = raw_bytes if raw_bytes is not None else raw_text
                if payload is None:
                    close_code = 1008
                    break

                payload_size = (
                    len(payload) if isinstance(payload, bytes) else len(payload.encode("utf-8"))
                )
                if payload_size == 0:
                    close_code = 1008
                    break
                if payload_size > max_message_bytes:
                    close_code = 1009
                    break

                # Re-verify live authority immediately after receive before decode.
                if not _binding_still_valid(camera_external_id, binding):
                    close_code = 1008
                    break

                try:
                    await binding.source.push_payload(payload)
                except SourceReadError:
                    close_code = 1008
                    break

                # Re-verify live authority immediately after decode so revoked pixels never remain.
                if not _binding_still_valid(camera_external_id, binding):
                    binding.source.clear()
                    close_code = 1008
                    break
        finally:
            binding.source.clear()
            active_cameras.discard(camera_external_id)
            if close_code is not None:
                with suppress(Exception):
                    await websocket.close(code=close_code)

    return router
