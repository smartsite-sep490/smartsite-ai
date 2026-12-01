"""Authenticated observer-only NDJSON media surface consumed through the Backend."""

import asyncio
import json
import math
import secrets
from collections.abc import AsyncIterator, Mapping
from contextlib import suppress
from typing import Annotated, Never
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import SecretStr
from starlette.types import Message, Receive, Scope, Send

from smartsite_ai.runtime.analysis_preview import MAX_OVERLAY_METADATA_BYTES
from smartsite_ai.runtime.media_preview import CameraPreviewObserver

_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "X-Accel-Buffering": "no",
}


class _DeadlineStreamingResponse(StreamingResponse):
    """Bound the ASGI send itself, with at most 50ms for a final empty body."""

    def __init__(self, content: AsyncIterator[bytes], duration: float) -> None:
        super().__init__(content, media_type="application/x-ndjson", headers=_HEADERS)
        self._duration = duration

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        headers_sent = False
        body_finished = False

        async def send_and_record(message: Message) -> None:
            nonlocal headers_sent, body_finished
            await send(message)
            if message["type"] == "http.response.start":
                headers_sent = True
            elif message["type"] == "http.response.body" and not message.get("more_body", False):
                body_finished = True

        try:
            async with asyncio.timeout(self._duration):
                await super().__call__(scope, receive, send_and_record)
        except TimeoutError:
            if not headers_sent or body_finished:
                return
            # A stalled viewer must release its dependency slot, not keep the
            # camera observer or other viewers alive indefinitely.
            with suppress(TimeoutError, OSError):
                async with asyncio.timeout(0.05):
                    await send({"type": "http.response.body", "body": b"", "more_body": False})


def camera_media_router(
    observers: Mapping[str, CameraPreviewObserver],
    service_token: SecretStr,
    *,
    max_stream_seconds: float = 600,
    worker_generation_ids: Mapping[str, str] | None = None,
) -> APIRouter:
    token = service_token.get_secret_value()
    if not 32 <= len(token) <= 4096 or not token.isascii() or any(c.isspace() for c in token):
        raise ValueError("A bounded server-only preview token is required")
    if not math.isfinite(max_stream_seconds) or not 0 < max_stream_seconds <= 600:
        raise ValueError("Preview stream duration must be bounded")
    generations: dict[str, str] = {}
    if worker_generation_ids is not None:
        if not isinstance(worker_generation_ids, Mapping) or len(worker_generation_ids) > 128:
            raise ValueError("Invalid camera generation bindings")
        for camera, generation in worker_generation_ids.items():
            if (
                not isinstance(camera, str)
                or not camera.strip()
                or len(camera) > 128
                or not camera.isprintable()
                or not isinstance(generation, str)
            ):
                raise ValueError("Invalid camera generation binding")
            generations[camera] = str(UUID(generation))
    expected = ("Bearer " + token).encode("ascii")
    active: dict[str, int] = {}
    router = APIRouter()

    def fail(status: int, code: str) -> Never:
        headers = {**_HEADERS}
        if status == 401:
            headers["WWW-Authenticate"] = "Bearer"
        raise HTTPException(status, detail={"code": code}, headers=headers)

    async def resolve(request: Request) -> CameraPreviewObserver:
        authorization = request.headers.getlist("authorization")
        if len(authorization) != 1 or not secrets.compare_digest(
            authorization[0].encode(), expected
        ):
            fail(401, "UNAUTHENTICATED")
        query = request.query_params.multi_items()
        if len(query) != 1 or query[0][0] != "cameraExternalId" or not query[0][1]:
            fail(400, "INVALID_PREVIEW_QUERY")
        camera = query[0][1]
        observer = observers.get(camera)
        if observer is None or observer.camera_external_id != camera:
            fail(404, "CAMERA_NOT_FOUND")
        return observer

    async def resolve_video_stream(
        request: Request,
    ) -> tuple[CameraPreviewObserver, int | None]:
        authorization = request.headers.getlist("authorization")
        if len(authorization) != 1 or not secrets.compare_digest(
            authorization[0].encode(), expected
        ):
            fail(401, "UNAUTHENTICATED")
        query = request.query_params.multi_items()
        camera: str | None = None
        metadata_version: int | None = None
        seen_keys: set[str] = set()
        for key, value in query:
            if key in seen_keys:
                fail(400, "INVALID_PREVIEW_QUERY")
            seen_keys.add(key)
            if key == "cameraExternalId":
                if not value:
                    fail(400, "INVALID_PREVIEW_QUERY")
                camera = value
            elif key == "metadataVersion":
                if value != "1":
                    fail(400, "INVALID_PREVIEW_QUERY")
                metadata_version = 1
            else:
                fail(400, "INVALID_PREVIEW_QUERY")
        if camera is None:
            fail(400, "INVALID_PREVIEW_QUERY")
        observer = observers.get(camera)
        if observer is None or observer.camera_external_id != camera:
            fail(404, "CAMERA_NOT_FOUND")
        if metadata_version == 1 and observer.source_kind != "LIVE":
            fail(400, "OVERLAY_METADATA_REQUIRES_LIVE")
        return observer, metadata_version

    async def reserve(
        request: Request,
    ) -> AsyncIterator[tuple[CameraPreviewObserver, int | None]]:
        observer, metadata_version = await resolve_video_stream(request)
        camera = observer.camera_external_id
        if active.get(camera, 0) >= 2 or sum(active.values()) >= 4:
            fail(429, "PREVIEW_VIEWER_LIMIT")
        active[camera] = active.get(camera, 0) + 1
        try:
            yield observer, metadata_version
        finally:
            remaining = active[camera] - 1
            if remaining:
                active[camera] = remaining
            else:
                del active[camera]

    @router.get("/v1/realtime/configuration-image", include_in_schema=False)
    async def configuration_image(
        observer: Annotated[CameraPreviewObserver, Depends(resolve)],
    ) -> JSONResponse:
        payload = observer.configuration_image()
        if payload is None:
            fail(503, "CONFIGURATION_IMAGE_UNAVAILABLE")
        headers = dict(_HEADERS)
        if observer.camera_external_id in generations:
            headers["X-SmartSite-Worker-Generation"] = generations[observer.camera_external_id]
        return JSONResponse(payload, headers=headers)

    @router.get("/v1/realtime/preview/latest", include_in_schema=False)
    async def analysis_preview(
        observer: Annotated[CameraPreviewObserver, Depends(resolve)],
    ) -> JSONResponse:
        frame = await observer.analysis.latest() if observer.analysis is not None else None
        if frame is None:
            fail(503, "ANALYZED_PREVIEW_UNAVAILABLE")
        headers = dict(_HEADERS)
        if observer.camera_external_id in generations:
            headers["X-SmartSite-Worker-Generation"] = generations[observer.camera_external_id]
        return JSONResponse({"sourceKind": observer.source_kind, "frame": frame}, headers=headers)

    @router.get("/v1/realtime/video-stream", include_in_schema=False)
    async def video_stream(
        reserved: Annotated[tuple[CameraPreviewObserver, int | None], Depends(reserve)],
    ) -> StreamingResponse:
        observer, metadata_version = reserved
        if observer.latest() is None:
            fail(503, "CAMERA_PREVIEW_UNAVAILABLE")

        async def frames() -> AsyncIterator[bytes]:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + max_stream_seconds
            previous_media: tuple[str, str] | None = None
            active_session: str | None = None
            last_media_seq = -1
            last_metadata_seq = -1
            wakeup = asyncio.Event()
            analysis = observer.analysis if metadata_version == 1 else None
            observer.subscribe(wakeup)
            if analysis is not None:
                analysis.subscribe(wakeup)
            try:
                while (remaining := deadline - loop.time()) > 0:
                    wakeup.clear()
                    if observers.get(observer.camera_external_id) is not observer:
                        return
                    frame = observer.latest()
                    if frame is None:
                        return
                    media_session = frame["sessionId"]
                    media_seq_str = frame["sequenceNumber"]
                    media_seq = int(media_seq_str)
                    identity = media_session, media_seq_str
                    if identity != previous_media:
                        yield (json.dumps(frame, separators=(",", ":")) + "\n").encode("ascii")
                        if media_session != active_session:
                            active_session = media_session
                            last_metadata_seq = -1
                        last_media_seq = media_seq
                        previous_media = identity
                    if (
                        metadata_version == 1
                        and analysis is not None
                        and active_session is not None
                    ):
                        metadata = await analysis.latest_metadata(
                            expected_session_id=active_session,
                            after_sequence=last_metadata_seq,
                            max_sequence=last_media_seq,
                        )
                        if (
                            metadata is not None
                            and metadata.get("type") == "overlay-metadata"
                            and metadata.get("overlayVersion") == 1
                            and metadata.get("sourceKind") == "LIVE"
                            and metadata.get("cameraExternalId") == observer.camera_external_id
                            and metadata.get("sessionId") == active_session
                        ):
                            meta_seq = int(metadata["sequenceNumber"])
                            if last_metadata_seq < meta_seq <= last_media_seq:
                                line = (
                                    json.dumps(metadata, separators=(",", ":"), ensure_ascii=False)
                                    + "\n"
                                ).encode("utf-8")
                                if (
                                    len(line) - 1 <= MAX_OVERLAY_METADATA_BYTES
                                    and observers.get(observer.camera_external_id) is observer
                                    and observer.latest() is not None
                                ):
                                    yield line
                                    last_metadata_seq = meta_seq
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        return
                    with suppress(TimeoutError):
                        await asyncio.wait_for(wakeup.wait(), timeout=min(0.05, remaining))
            finally:
                observer.unsubscribe(wakeup)
                if analysis is not None:
                    analysis.unsubscribe(wakeup)

        response = _DeadlineStreamingResponse(frames(), max_stream_seconds)
        if observer.camera_external_id in generations:
            response.headers["X-SmartSite-Worker-Generation"] = generations[
                observer.camera_external_id
            ]
        return response

    return router
