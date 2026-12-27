"""Authenticated observer-only NDJSON media surface consumed through the Backend."""

import asyncio
import json
import logging
import math
import secrets
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import suppress
from datetime import datetime, timedelta
from typing import Annotated, Any, Never
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import SecretStr
from starlette.types import Message, Receive, Scope, Send

from smartsite_ai.runtime.analysis_preview import MAX_OVERLAY_METADATA_BYTES
from smartsite_ai.runtime.media_preview import CameraPreviewObserver

_LOGGER = logging.getLogger(__name__)
_OVERLAY_BUDGET_SECONDS = 0.025
_OPENING_PREVIEW_LEAD = timedelta(milliseconds=250)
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
    allow_overlay_v2: bool = False,
    video_only: bool = False,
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
                allowed_versions = ("1", "2") if allow_overlay_v2 else ("1",)
                if value not in allowed_versions:
                    fail(400, "INVALID_PREVIEW_QUERY")
                metadata_version = int(value)
            else:
                fail(400, "INVALID_PREVIEW_QUERY")
        if camera is None:
            fail(400, "INVALID_PREVIEW_QUERY")
        observer = observers.get(camera)
        if observer is None or observer.camera_external_id != camera:
            fail(404, "CAMERA_NOT_FOUND")
        if metadata_version in (1, 2) and observer.source_kind != "LIVE":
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

    if not video_only:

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
            return JSONResponse(
                {"sourceKind": observer.source_kind, "frame": frame}, headers=headers
            )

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
            last_media_captured_at: datetime | None = None
            last_metadata_seq = -1
            last_tracked_seq = -1
            last_tracked_captured_at: datetime | None = None
            last_prelim_seq = -1
            last_prelim_captured_at: datetime | None = None
            sent_raw_by_seq: dict[int, str] = {}
            sent_raw_order: deque[int] = deque()
            wakeup = asyncio.Event()
            analysis = observer.analysis if metadata_version in (1, 2) else None
            observer.subscribe(wakeup)
            if analysis is not None:
                analysis.subscribe(wakeup)

            def reset_v2_session(new_session: str) -> None:
                nonlocal active_session, last_media_seq, last_media_captured_at
                nonlocal last_tracked_seq, last_tracked_captured_at
                nonlocal last_prelim_seq, last_prelim_captured_at
                active_session = new_session
                last_media_seq = -1
                last_media_captured_at = None
                last_tracked_seq = -1
                last_tracked_captured_at = None
                last_prelim_seq = -1
                last_prelim_captured_at = None
                sent_raw_by_seq.clear()
                sent_raw_order.clear()

            def session_still_current(session_id: str | None) -> bool:
                # A send or an awaited analysis lookup can span a source handoff.
                if session_id is None or observers.get(observer.camera_external_id) is not observer:
                    return False
                current = observer.latest()
                return current is not None and current["sessionId"] == session_id

            def prepare_media_v2(media_payload: dict[str, Any]) -> bytes | None:
                nonlocal last_media_seq, last_media_captured_at, previous_media
                m_session = str(media_payload["sessionId"])
                m_seq_str = str(media_payload["sequenceNumber"])
                m_seq = int(m_seq_str)
                m_cap = datetime.fromisoformat(str(media_payload["capturedAt"]))
                if m_session != active_session:
                    reset_v2_session(m_session)
                if m_seq <= last_media_seq or (
                    last_media_captured_at is not None and m_cap < last_media_captured_at
                ):
                    return None
                line = (json.dumps(media_payload, separators=(",", ":")) + "\n").encode("ascii")
                last_media_seq = m_seq
                last_media_captured_at = m_cap
                previous_media = (m_session, m_seq_str)
                if m_seq not in sent_raw_by_seq:
                    sent_raw_order.append(m_seq)
                    if len(sent_raw_order) > 128:
                        sent_raw_by_seq.pop(sent_raw_order.popleft(), None)
                sent_raw_by_seq[m_seq] = str(media_payload["capturedAt"])
                return line

            def valid_v2_metadata_envelope(
                metadata: dict[str, Any] | None, *, expected_stage: str
            ) -> bool:
                return (
                    metadata is not None
                    and metadata.get("type") == "overlay-metadata"
                    and metadata.get("overlayVersion") == 2
                    and metadata.get("overlayStage") == expected_stage
                    and metadata.get("sourceKind") == "LIVE"
                    and metadata.get("cameraExternalId") == observer.camera_external_id
                    and metadata.get("sessionId") == active_session
                    # Reject late results before a timestamp mismatch can
                    # invalidate the replacement session's shared cache.
                    and session_still_current(active_session)
                )

            lookup_warned = False

            async def optional_metadata[**P](
                lookup: Callable[P, Awaitable[dict[str, Any] | None]],
                /,
                *args: P.args,
                **kwargs: P.kwargs,
            ) -> dict[str, Any] | None:
                nonlocal lookup_warned
                if loop.time() >= overlay_deadline:
                    return None
                try:
                    async with asyncio.timeout_at(overlay_deadline):
                        return await lookup(*args, **kwargs)
                except (MemoryError, RuntimeError, OSError) as exc:
                    if not lookup_warned:
                        _LOGGER.warning(
                            "Overlay unavailable, continuing video camera=%s reason=%s",
                            observer.camera_external_id,
                            type(exc).__name__,
                        )
                        lookup_warned = True
                    return None

            async def next_tracked_v2() -> bytes | None:
                nonlocal last_tracked_seq, last_tracked_captured_at
                if analysis is None or active_session is None:
                    return None
                tracked_meta = await optional_metadata(
                    analysis.latest_tracked_metadata_v2,
                    expected_session_id=active_session,
                    after_sequence=last_tracked_seq,
                    max_sequence=last_media_seq,
                    min_captured_at=last_tracked_captured_at,
                )
                if not valid_v2_metadata_envelope(tracked_meta, expected_stage="TRACKED_ANALYSIS"):
                    return None
                assert tracked_meta is not None
                tracked_seq = int(tracked_meta["sequenceNumber"])
                tracked_cap_raw = tracked_meta.get("capturedAt")
                tracked_cap = datetime.fromisoformat(str(tracked_cap_raw))
                if (
                    tracked_seq in sent_raw_by_seq
                    and sent_raw_by_seq[tracked_seq] != tracked_cap_raw
                ):
                    analysis.invalidate_tracked_stage()
                    return None
                if last_media_captured_at is not None and tracked_cap > last_media_captured_at:
                    return None
                if not (last_tracked_seq < tracked_seq <= last_media_seq) or (
                    last_tracked_captured_at is not None and tracked_cap < last_tracked_captured_at
                ):
                    return None
                if sent_raw_by_seq.get(tracked_seq) != tracked_cap_raw:
                    # Raw never sent on this stream (or evicted) and newer raw already emitted:
                    # suppress unpaired tracked metadata without invalidating the shared slot.
                    last_tracked_seq = tracked_seq
                    return None
                tracked_line = (
                    json.dumps(tracked_meta, separators=(",", ":"), ensure_ascii=False) + "\n"
                ).encode("utf-8")
                if len(tracked_line) - 1 <= MAX_OVERLAY_METADATA_BYTES:
                    last_tracked_seq = tracked_seq
                    last_tracked_captured_at = tracked_cap
                    return tracked_line
                return None

            async def next_prelim_v2() -> bytes | None:
                nonlocal last_prelim_seq, last_prelim_captured_at
                if analysis is None or active_session is None:
                    return None
                min_prelim_after = max(last_prelim_seq, last_tracked_seq)
                prelim_meta = await optional_metadata(
                    analysis.latest_preliminary_metadata_v2,
                    expected_session_id=active_session,
                    after_sequence=min_prelim_after,
                    max_sequence=last_media_seq,
                    min_captured_at=last_prelim_captured_at,
                )
                if not valid_v2_metadata_envelope(
                    prelim_meta, expected_stage="PRELIMINARY_OBJECT_PREVIEW"
                ):
                    return None
                assert prelim_meta is not None
                prelim_seq = int(prelim_meta["sequenceNumber"])
                prelim_cap = datetime.fromisoformat(str(prelim_meta["capturedAt"]))
                if last_media_captured_at is not None and prelim_cap > last_media_captured_at:
                    return None
                if not (min_prelim_after < prelim_seq <= last_media_seq) or (
                    last_prelim_captured_at is not None and prelim_cap < last_prelim_captured_at
                ):
                    return None
                if sent_raw_by_seq.get(prelim_seq) != prelim_meta.get("capturedAt"):
                    # Raw never sent and newer raw already emitted:
                    # drop misaligned preliminary to avoid wrong overlay.
                    last_prelim_seq = prelim_seq
                    return None
                prelim_line = (
                    json.dumps(prelim_meta, separators=(",", ":"), ensure_ascii=False) + "\n"
                ).encode("utf-8")
                if len(prelim_line) - 1 <= MAX_OVERLAY_METADATA_BYTES:
                    last_prelim_seq = prelim_seq
                    last_prelim_captured_at = prelim_cap
                    return prelim_line
                return None

            try:
                while (remaining := deadline - loop.time()) > 0:
                    # Buffered, tracked and preliminary lookups share one budget per poll.
                    overlay_deadline = min(deadline, loop.time() + _OVERLAY_BUDGET_SECONDS)
                    wakeup.clear()
                    if observers.get(observer.camera_external_id) is not observer:
                        return
                    frame = observer.latest()
                    if frame is None:
                        if observer.switching_session():
                            # Never replay prior pixels or end an active stream just
                            # because the replacement JPEG is still being encoded.
                            with suppress(TimeoutError):
                                await asyncio.wait_for(wakeup.wait(), timeout=min(0.05, remaining))
                            continue
                        return
                    media_session = frame["sessionId"]
                    media_seq_str = frame["sequenceNumber"]
                    media_seq = int(media_seq_str)
                    identity = media_session, media_seq_str
                    if metadata_version == 2 and analysis is not None:
                        # Before jumping to a newer raw frame, flush bounded recently-encoded
                        # paired raw frames AND any ready metadata at that sequence first.
                        eff_last_seq = -1 if media_session != active_session else last_media_seq
                        target_seqs: set[int] = set()
                        pending_tracked_id = analysis.pending_tracked_identity()
                        if (
                            pending_tracked_id is not None
                            and pending_tracked_id[0] == media_session
                        ):
                            target_seqs.add(pending_tracked_id[1])
                        pending_id = analysis.pending_preliminary_identity()
                        if pending_id is not None and pending_id[0] == media_session:
                            target_seqs.add(pending_id[1])
                        if observer.preliminary is not None:
                            active_id = observer.preliminary.active_frame_identity()
                            if active_id is not None and active_id[0] == media_session:
                                target_seqs.add(active_id[1])
                        for target_seq in sorted(target_seqs):
                            if eff_last_seq < target_seq < media_seq and (
                                media_session != active_session or target_seq not in sent_raw_by_seq
                            ):
                                if observers.get(observer.camera_external_id) is not observer:
                                    return
                                paired_raw = observer.encoded_frame_for(media_session, target_seq)
                                if paired_raw is not None:
                                    # Avoid starting a new viewer behind a historical object
                                    # preview. A tracked person always retains its exact JPEG.
                                    if (
                                        eff_last_seq == -1
                                        and pending_tracked_id is None
                                        and datetime.fromisoformat(frame["capturedAt"])
                                        - datetime.fromisoformat(paired_raw["capturedAt"])
                                        > _OPENING_PREVIEW_LEAD
                                    ):
                                        continue
                                    paired_line = prepare_media_v2(paired_raw)
                                    if paired_line is not None:
                                        yield paired_line
                                        if active_session is not None and (
                                            pending_tracked_id == (media_session, target_seq)
                                            or pending_id == (media_session, target_seq)
                                        ):
                                            tracked_line = await next_tracked_v2()
                                            if tracked_line is not None:
                                                yield tracked_line
                                            if pending_id == (media_session, target_seq):
                                                prelim_line = await next_prelim_v2()
                                                if prelim_line is not None:
                                                    yield prelim_line
                        if not session_still_current(media_session):
                            continue
                        if identity != previous_media:
                            raw_line = prepare_media_v2(frame)
                            if raw_line is not None:
                                yield raw_line
                        if active_session is not None:
                            # Stage 1: TRACKED_ANALYSIS frontier (never starved by prelim).
                            tracked_line = await next_tracked_v2()
                            if tracked_line is not None:
                                yield tracked_line

                            # Stage 2: PRELIMINARY_OBJECT_PREVIEW on its own frontier, never
                            # downgrading tracked and requiring exact sent raw frame pairing.
                            prelim_line = await next_prelim_v2()
                            if prelim_line is not None:
                                yield prelim_line
                    else:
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
                            metadata = await optional_metadata(
                                analysis.latest_metadata,
                                expected_session_id=active_session,
                                after_sequence=last_metadata_seq,
                                max_sequence=last_media_seq,
                            )
                            if (
                                metadata is not None
                                and "overlayStage" not in metadata
                                and metadata.get("type") == "overlay-metadata"
                                and metadata.get("overlayVersion") == 1
                                and metadata.get("sourceKind") == "LIVE"
                                and metadata.get("cameraExternalId") == observer.camera_external_id
                                and metadata.get("sessionId") == active_session
                                and session_still_current(active_session)
                            ):
                                meta_seq = int(metadata["sequenceNumber"])
                                if last_metadata_seq < meta_seq <= last_media_seq:
                                    line = (
                                        json.dumps(
                                            metadata, separators=(",", ":"), ensure_ascii=False
                                        )
                                        + "\n"
                                    ).encode("utf-8")
                                    if len(line) - 1 <= MAX_OVERLAY_METADATA_BYTES:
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
