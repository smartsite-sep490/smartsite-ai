"""Explicit HTTP host alongside the existing supervised camera runtime."""

import asyncio
import ipaddress
import os
import secrets
import socket
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress

import uvicorn
from fastapi import FastAPI
from pydantic import SecretStr
from starlette.responses import JSONResponse
from starlette.types import Receive, Scope, Send

from smartsite_ai.browser_push_ingest_api import (
    BrowserPushIngestBinding,
    browser_push_ingest_router,
)
from smartsite_ai.camera_media_api import camera_media_router
from smartsite_ai.runtime.manifest import CameraRuntimeError
from smartsite_ai.runtime.media_preview import CameraPreviewObserver
from smartsite_ai.runtime.supervisor import (
    RuntimePlan,
    RuntimeReport,
    _finish_cleanup,
    execute_runtime,
)


class _MediaServer(uvicorn.Server):
    @contextmanager
    def capture_signals(self) -> Iterator[None]:
        # The explicit runtime/asyncio runner owns process signals and cleanup.
        yield


class RenewalPreview:
    """One loopback listener. Each generation still gets a separate immutable router."""

    def __init__(self) -> None:
        self.app: FastAPI | None = None
        self.server: _MediaServer | None = None
        self.task: asyncio.Task[None] | None = None
        self.listener: socket.socket | None = None
        self.ready = asyncio.Event()
        self.analysis_ready = asyncio.Event()
        self._waiting = 0
        self._authorization = b""

    def detach(self) -> None:
        self.ready.clear()
        self.analysis_ready.clear()
        self.app = None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await send({"type": "websocket.close", "code": 1008})
            return
        ready = (
            self.analysis_ready if scope["path"] == "/v1/realtime/preview/latest" else self.ready
        )
        if not ready.is_set():
            headers = [value for key, value in scope["headers"] if key.lower() == b"authorization"]
            if len(headers) != 1 or not secrets.compare_digest(headers[0], self._authorization):
                await JSONResponse({"code": "UNAUTHENTICATED"}, 401)(scope, receive, send)
                return
            if self._waiting < 16:
                self._waiting += 1
                try:
                    with suppress(TimeoutError):
                        await asyncio.wait_for(ready.wait(), 1.5)
                finally:
                    self._waiting -= 1
        app = self.app
        if app is None or not ready.is_set():
            await JSONResponse({"code": "PREVIEW_UNAVAILABLE"}, 503)(scope, receive, send)
            return
        await app(scope, receive, send)

    async def close(self) -> None:
        self.detach()
        self.ready.set()
        self.analysis_ready.set()
        if self.server is not None:
            self.server.should_exit = True
        try:
            if self.task is not None:
                await _finish_cleanup(self.task)
        finally:
            if self.listener is not None:
                self.listener.close()


async def run_with_camera_preview(
    plan: RuntimePlan,
    observers: dict[str, CameraPreviewObserver],
    service_token: SecretStr,
    *,
    host: str,
    port: int,
    on_bound: Callable[[int], None] | None = None,
    worker_generation_ids: Mapping[str, str] | None = None,
    browser_push_bindings: Mapping[str, BrowserPushIngestBinding] | None = None,
    allow_overlay_v2: bool = False,
    renewal: RenewalPreview | None = None,
) -> RuntimeReport:
    address = ipaddress.ip_address(host)
    if type(port) is not int or not 0 <= port <= 65535:
        raise CameraRuntimeError("Preview bind port is invalid")
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    app.include_router(
        camera_media_router(
            observers,
            service_token,
            worker_generation_ids=worker_generation_ids,
            allow_overlay_v2=allow_overlay_v2,
        )
    )
    if browser_push_bindings is not None:
        app.include_router(browser_push_ingest_router(browser_push_bindings, service_token))
    if renewal is not None:
        if (
            not address.is_loopback
            or browser_push_bindings is not None
            or not worker_generation_ids
            or len(worker_generation_ids) != 1
        ):
            raise CameraRuntimeError("Warm preview requires one local physical camera")
        authorization = b"Bearer " + service_token.get_secret_value().encode()
        if renewal.task is not None:
            if not secrets.compare_digest(authorization, renewal._authorization):
                raise CameraRuntimeError("Preview credentials changed")
            worker = asyncio.create_task(execute_runtime(plan))
            camera = next(iter(worker_generation_ids))
            try:
                while not worker.done() and not renewal.task.done():
                    observer = observers.get(camera)
                    if observer is not None:
                        if (
                            not renewal.ready.is_set()
                            and observer.configuration_image() is not None
                        ):
                            renewal.app = app
                            renewal.ready.set()
                        if (
                            renewal.ready.is_set()
                            and observer.analysis is not None
                            and await observer.analysis.latest() is not None
                        ):
                            renewal.analysis_ready.set()
                            break
                    await asyncio.sleep(0.01)
                done, _ = await asyncio.wait(
                    (worker, renewal.task), return_when=asyncio.FIRST_COMPLETED
                )
                if renewal.task in done:
                    raise CameraRuntimeError("Preview listener stopped")
                return worker.result()
            finally:
                renewal.detach()
                worker.cancel()
                await _finish_cleanup(asyncio.gather(worker, return_exceptions=True))
        renewal._authorization = authorization
        renewal.app = app
        renewal.ready.set()
        renewal.analysis_ready.set()
    listener = socket.socket(
        socket.AF_INET6 if address.version == 6 else socket.AF_INET, socket.SOCK_STREAM
    )
    server: _MediaServer | None = None
    server_task: asyncio.Task[None] | None = None
    runtime_task: asyncio.Task[RuntimeReport] | None = None
    try:
        try:
            if os.name == "posix":
                # Permit restart after closed connections without sharing an active listener.
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((str(address), port))
            listener.setblocking(False)
        except OSError:
            raise CameraRuntimeError("Preview bind is unavailable") from None
        config_kwargs: dict[str, object] = {}
        if browser_push_bindings is not None:
            config_kwargs["ws_max_size"] = 262_144
        server = _MediaServer(
            uvicorn.Config(
                app if renewal is None else renewal,
                host=str(address),
                port=port,
                log_level="error",
                access_log=False,
                lifespan="off",
                timeout_graceful_shutdown=1,
                **config_kwargs,
            )
        )
        server_task = asyncio.create_task(
            server.serve(sockets=[listener]), name="camera-preview-http"
        )
        async with asyncio.timeout(2):
            while not server.started:
                if server_task.done():
                    await server_task
                    raise CameraRuntimeError("Preview host stopped before startup")
                await asyncio.sleep(0.01)
        if renewal is not None:
            renewal.server = server
            renewal.task = server_task
            renewal.listener = listener
        if on_bound is not None:
            on_bound(listener.getsockname()[1])
        runtime_task = asyncio.create_task(execute_runtime(plan), name="camera-runtime")
        done, _ = await asyncio.wait(
            {server_task, runtime_task}, return_when=asyncio.FIRST_COMPLETED
        )
        if server_task in done:
            server_task.result()
            if not runtime_task.done():
                raise CameraRuntimeError("Preview host stopped during camera operation")
        return runtime_task.result()
    finally:
        if browser_push_bindings is not None:
            for binding in browser_push_bindings.values():
                binding.source.revoke()
        retained = renewal is not None and renewal.task is not None
        if renewal is not None:
            renewal.detach()
        if server is not None and not retained:
            server.should_exit = True
        try:
            if runtime_task is not None:
                if not runtime_task.done():
                    runtime_task.cancel()
                await _finish_cleanup(asyncio.gather(runtime_task, return_exceptions=True))
        finally:
            try:
                if server_task is not None and not retained:
                    # A stalled startup never reaches the loop that observes should_exit.
                    # Drain its cancellation without masking the original timeout.
                    if server is not None and not server.started and not server_task.done():
                        server_task.cancel()
                        await _finish_cleanup(asyncio.gather(server_task, return_exceptions=True))
                    else:
                        await _finish_cleanup(server_task)
            finally:
                if not retained:
                    listener.close()
