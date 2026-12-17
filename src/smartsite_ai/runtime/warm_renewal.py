"""Private per-child handoff. Keep only capture and warmed inference resources."""

import asyncio
import hashlib
import json
import os
from collections.abc import Awaitable, Callable
from contextlib import suppress
from datetime import UTC, datetime
from uuid import uuid4

from smartsite_ai.inference.protocol import DetectorProtocol
from smartsite_ai.ingestion.config import StreamConfig
from smartsite_ai.ingestion.opencv_source import OpenCvFrameSource
from smartsite_ai.integrations.worker_generation import WorkerGenerationCredential
from smartsite_ai.runtime.media_host import RenewalPreview
from smartsite_ai.source_resume_models import ResumeBinding, ResumeManifest


class RetainedCapture(OpenCvFrameSource):
    draining = False
    _discard: asyncio.Task[None] | None = None

    async def _discard_unassigned(self) -> None:
        while self.is_connected:
            if await super().read_frame() is None:
                raise RuntimeError("RTSP ended during handoff")

    async def _finish_discard(self) -> None:
        task, self._discard = self._discard, None
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    async def connect(self) -> None:
        if self._discard is None:
            await super().connect()
            return
        await self._finish_discard()
        # No native read from the previous generation is still in flight.
        self._session_id = uuid4()
        self._session_start = datetime.now(UTC)
        self._sequence_number = 0
        self.draining = False

    async def close(self) -> None:
        if self.draining and self.is_connected:
            if self._discard is None:
                self._discard = asyncio.create_task(self._discard_unassigned())
            return
        await self.release()

    async def release(self) -> None:
        try:
            await self._finish_discard()
        finally:
            await super().close()


class WarmResources:
    def __init__(self) -> None:
        self.preview = RenewalPreview()
        self.detector: DetectorProtocol | None = None
        self.release_model: Callable[[], Awaitable[None]] | None = None
        self.capture: RetainedCapture | None = None
        self.digest: bytes | None = None

    def check_manifest(self, data: bytes) -> None:
        digest = hashlib.sha256(data).digest()
        if self.digest is not None and self.digest != digest:
            raise ValueError("Runtime manifest changed during renewal")
        self.digest = digest

    def source(self, config: StreamConfig) -> RetainedCapture:
        if self.capture is None:
            self.capture = RetainedCapture(config, live_read_attempts=3)
        elif self.capture.config != config:
            raise ValueError("Source changed during renewal")
        return self.capture

    async def release(self) -> None:
        try:
            if self.capture is not None:
                await self.capture.release()
        finally:
            try:
                if self.release_model is not None:
                    await self.release_model()
            finally:
                await self.preview.close()


def next_binding(current: ResumeManifest, packet: bytes) -> ResumeManifest:
    value = json.loads(packet)
    if not isinstance(value, dict) or set(value) != {
        "workerGenerationId",
        "streamSessionId",
        "secret",
        "expiresAt",
    }:
        raise ValueError("Invalid renewal")
    old = current.generationBinding
    credential = WorkerGenerationCredential.model_validate(
        {"schemaVersion": "1.0.0", "cameraId": old.cameraId, **value}
    )
    credential.ensure_current(datetime.now(UTC))
    if (
        credential.worker_generation_id == old.workerGenerationId
        or credential.stream_session_id == old.streamSessionId
    ):
        raise ValueError("Stale renewal")
    return ResumeManifest(
        configuration=current.configuration,
        generationBinding=ResumeBinding(
            cameraId=old.cameraId,
            workerGenerationId=credential.worker_generation_id,
            streamSessionId=credential.stream_session_id,
        ),
    )


async def _read_packet() -> bytes:
    # Do not hold the Windows CRT stdin lock while model loaders spawn
    # helpers. Peek first; there is exactly one reader on this private pipe.
    import ctypes
    import msvcrt
    from ctypes import wintypes

    handle = wintypes.HANDLE(msvcrt.get_osfhandle(0))
    peek = ctypes.WinDLL("kernel32", use_last_error=True).PeekNamedPipe
    available = wintypes.DWORD()
    data = bytearray()
    while len(data) <= 4096:
        if not peek(handle, None, 0, None, ctypes.byref(available), None):
            raise OSError("Operator pipe closed")
        if not available.value:
            await asyncio.sleep(0.02)
            continue
        chunk = os.read(0, min(available.value, 4097))
        if not chunk:
            break
        data.extend(chunk)
        if data.endswith(b"\n") and len(data) <= 4097:
            return bytes(data[:-1])
    raise ValueError("Invalid operator packet")


async def run_renewable(
    expected: ResumeManifest,
    run: Callable[[WarmResources], Awaitable[int]],
) -> int:
    resources = WarmResources()
    try:
        while True:
            task = asyncio.ensure_future(run(resources))
            prepare = asyncio.create_task(_read_packet())
            try:
                await asyncio.wait((task, prepare), return_when=asyncio.FIRST_COMPLETED)
                if task.done():
                    return task.result()
                if prepare.result() != b"prepare" or resources.capture is None:
                    raise ValueError("Invalid renewal request")
                resources.preview.detach()
                resources.capture.draining = True
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                if not task.cancelled():
                    return task.result()
            finally:
                prepare.cancel()
                task.cancel()
                await asyncio.gather(task, prepare, return_exceptions=True)
            os.write(1, b"drained\n")
            packet = await asyncio.wait_for(_read_packet(), timeout=45)
            expected = next_binding(expected, packet)
            os.environ["SMARTSITE_AI_SOURCE_RUNTIME_GENERATION"] = packet.decode("ascii")
            os.environ["SMARTSITE_AI_SOURCE_RUNTIME_EXPECTED_CONFIGURATION"] = (
                expected.model_dump_json()
            )
    finally:
        await resources.release()
