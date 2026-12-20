"""Opt-in bounded Site enrollment from authenticated Backend camera bindings."""

import asyncio
import json
import os
import re
import secrets
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from itertools import islice
from pathlib import Path
from uuid import UUID, uuid4

import httpx
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import SecretStr

from smartsite_ai.browser_worker_control import (
    BrowserWorkerHostManager,
    browser_worker_router,
    parse_realtime_media_query,
    proxy_browser_ingest,
    proxy_browser_media,
)
from smartsite_ai.ingestion.configuration_process_lease import ConfigurationProcessLease
from smartsite_ai.source_activation import SourceActivator
from smartsite_ai.source_control_api import _ClientGone, _connected_probe
from smartsite_ai.source_control_models import (
    SourceDraft,
    SourcePolicy,
    resolve_physical_resource_id,
)
from smartsite_ai.source_process_driver import SourceProcessDriver
from smartsite_ai.source_resume_models import ResumePrepare
from smartsite_ai.source_runtime_models import RuntimeStatusRequest
from smartsite_ai.tools.run_source_control import (
    build_source_control_app,
    has_global_site_scope,
    scope_allows_site_wildcard,
)
from smartsite_ai.tools.source_operator import (
    _load_bindings,
    _local_path,
    _read_document,
    _secret,
    _unique_object,
    build_operator_app,
    load_operator_profile,
)
from smartsite_ai.training.dataset_integrity import is_link_like

_HEADER = "x-smartsite-camera-id"
_POST = {
    "probe",
    "prepare",
    "commit",
    "resume-status",
    "runtime-status",
    "prepare-resume",
    "commit-resume",
    "reconcile-failed-start",
}
_MEDIA = {"configuration-image", "video-stream", "preview/latest"}
_LOWER_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def _write_private(path: Path, value: dict[str, object]) -> None:
    raw = json.dumps(value, separators=(",", ":")).encode()
    if path.exists():
        if _read_document(path, 65_536) != raw:
            raise ValueError("Enrolled template changed; operator reconciliation required")
        return
    temporary = path.with_name("." + path.name + "." + uuid4().hex)
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as output:
            output.write(raw)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _directory(path: Path) -> Path:
    if not path.exists():
        path.mkdir(mode=0o700)
    if is_link_like(path):
        raise ValueError("Private enrollment directory required")
    return _local_path(path, directory=True)


class SiteSourceOperators:
    """Own one existing operator and a bounded pool of private enrolled operators.

    A restart restores attribution only, never adopts a process or a listening port.
    Persisted slots are not recycled automatically while ownership may be uncertain.
    """

    def __init__(
        self,
        profile_path: Path,
        environ: Mapping[str, str],
        *,
        supervisor_directory: Path | None = None,
        stall_timeout: int = 0,
    ) -> None:
        self.supervisor_directory = supervisor_directory
        self.stall_timeout = stall_timeout
        self.profile = load_operator_profile(profile_path)
        self.environ = dict(environ)
        self.host, self.capture, _assigned_configuration, _mask_policy, _negotiate_policy = (
            _load_bindings(self.profile, environ)
        )
        self.site = str(self.profile.site_id).lower()
        self.global_site_scope = has_global_site_scope(self.host.scopes)
        if not scope_allows_site_wildcard(self.host.scopes, self.site):
            raise ValueError("Site enrollment requires an explicit Site wildcard")
        self.token = _secret(environ, "SMARTSITE_AI_SOURCE_CONTROL_TOKEN")
        self.preview_token = _secret(environ, "SMARTSITE_AI_PREVIEW_SERVICE_TOKEN")
        self.root = self.profile.state_directory / "enrolled"
        app, driver = build_operator_app(
            profile_path,
            environ,
            _single=True,
            supervisor_directory=supervisor_directory,
            stall_timeout=stall_timeout,
        )
        assert isinstance(driver, SourceProcessDriver)
        driver.base_lease_owner_known = self.owns_base_capture_lease
        self.apps = {self.profile.camera_external_id: app}
        self.drivers = {self.profile.camera_external_id: driver}
        self.identities = {self.profile.camera_external_id: str(self.profile.camera_id).lower()}
        self.sites = {self.profile.camera_external_id: self.site}
        self.ports = {self.profile.camera_external_id: self.profile.preview_port}
        self.closed = False
        self.operations = asyncio.Lock()
        self.browser_workers: BrowserWorkerHostManager | None = None
        if self.root.exists():
            _directory(self.root)
            entries = list(
                islice(self.root.iterdir(), len(self.profile.enrollment_preview_ports) + 1)
            )
            if len(entries) > len(self.profile.enrollment_preview_ports):
                raise ValueError("Enrollment capacity exceeded")
            for entry in entries:
                _directory(entry)
                camera = entry.name
                if _LOWER_UUID_RE.fullmatch(camera) is None:
                    raise ValueError("Enrolled camera attribution changed")
                saved = load_operator_profile(entry / "operator-profile.json")
                saved_site = str(saved.site_id).lower()
                if not self.allows_site(saved_site):
                    raise ValueError("Persisted enrolled camera Site is not authorized")
                if (
                    str(saved.camera_id).lower() != camera
                    or saved.preview_port not in self.profile.enrollment_preview_ports
                ):
                    raise ValueError("Enrolled camera attribution changed")
                self.bind(saved.camera_external_id, camera, saved.preview_port, site=saved_site)
        self.browser_workers = (
            BrowserWorkerHostManager(
                profile=self.profile,
                host=self.host,
                environ=self.environ,
                has_active_physical_camera=self._has_active_physical_camera,
                has_physical_binding_conflict=self._has_physical_binding_conflict,
            )
            if self.profile.browser_worker_preview_ports
            else None
        )
        if self.browser_workers is not None:
            for external, camera in self.identities.items():
                if self.browser_workers.has_camera_site_conflict(
                    self.sites[external], camera, external
                ):
                    raise ValueError("Conflicting physical and browser worker Site attribution")

    def allows_site(self, site_id: str) -> bool:
        if _LOWER_UUID_RE.fullmatch(site_id) is None:
            return False
        if self.global_site_scope:
            return True
        return site_id == self.site and (self.site, "*") in self.host.scopes

    def owns_base_capture_lease(self) -> bool:
        return any(
            driver.active_lease_resource_id() == self.capture.resource_id
            for driver in self.drivers.values()
        )

    def _has_active_physical_camera(self, camera_id: str) -> bool:
        return any(
            self.identities.get(external) == camera_id
            and (
                driver.current_source is not None
                or driver.process is not None
                or driver._reconciliation_required
            )
            for external, driver in self.drivers.items()
        )

    def _has_physical_binding_conflict(
        self, site_id: str, camera_id: str, camera_external_id: str
    ) -> bool:
        if camera_external_id in self.identities and (
            self.identities[camera_external_id] != camera_id
            or self.sites[camera_external_id] != site_id
        ):
            return True
        return any(
            cam == camera_id and (ext != camera_external_id or self.sites[ext] != site_id)
            for ext, cam in self.identities.items()
        )

    def bind(
        self, external: str, camera: str, port: int | None = None, *, site: str | None = None
    ) -> None:
        if self.closed:
            raise ValueError("Operator stopped")
        target_site = self.site if site is None else site
        if not self.allows_site(target_site) or _LOWER_UUID_RE.fullmatch(camera) is None:
            raise ValueError("Invalid camera binding")
        if external in self.identities:
            if self.identities[external] != camera or self.sites[external] != target_site:
                raise ValueError("Camera binding changed")
            return
        if camera in self.identities.values():
            raise ValueError("Camera UUID already bound")
        if self.browser_workers is not None and (
            self.browser_workers.has_camera_site_conflict(target_site, camera, external)
            or self.browser_workers.has_active_or_unresolved_camera(camera, external)
        ):
            raise ValueError("Camera binding conflicts with browser worker attribution")
        available = [
            p for p in self.profile.enrollment_preview_ports if p not in self.ports.values()
        ]
        selected = port if port is not None else next(iter(available), None)
        if selected not in available:
            raise ValueError("Enrollment capacity exceeded")
        # Validate parent templates before creating any per-camera enrollment directory.
        capture = json.loads(_read_document(self.profile.capture_manifest, 16_384))
        runtime = json.loads(_read_document(self.profile.runtime_manifest, 65_536))
        root = _directory(self.root)
        directory = _directory(root / camera)
        evidence = _directory(directory / "evidence")
        capture.update(cameraExternalId=external, streamId="configuration-" + camera, port=selected)
        # Child runtimes retain the base capture lockDirectory/resourceId in manifests and
        # derive canonical per-physical-source OS leases from the selected live source.
        camera_doc = runtime["cameras"][0]
        tracked_v17 = dict(camera_doc["trackedV17"])
        tracked_v17["siteId"] = target_site
        camera_doc.update(
            cameraId=camera,
            cameraExternalId=external,
            streamId="camera-" + camera,
            assignedConfiguration=True,
            trackedV17=tracked_v17,
            outbox=str(directory / "outbox.sqlite"),
            evidenceDir=str(evidence),
            generationCredentialFile=str(directory / "credential.json"),
        )
        profile = self.profile.model_dump(mode="json", by_alias=True)
        profile.pop("enrollmentPreviewPorts", None)
        profile.pop("browserWorkerPreviewPorts", None)
        profile.pop("browserWorkerGenerationMaxLifetimeSeconds", None)
        if profile.get("minimumAvailableMemoryBytes") is None:
            profile.pop("minimumAvailableMemoryBytes", None)
        profile.update(
            siteId=target_site,
            cameraId=camera,
            cameraExternalId=external,
            captureManifest=str(directory / "capture-manifest.json"),
            runtimeManifest=str(directory / "runtime-manifest.json"),
            stateDirectory=str(directory),
            previewPort=selected,
        )
        _write_private(directory / "capture-manifest.json", capture)
        _write_private(directory / "runtime-manifest.json", runtime)
        _write_private(directory / "operator-profile.json", profile)
        app, driver = build_operator_app(
            directory / "operator-profile.json",
            self.environ,
            _single=True,
            supervisor_directory=self.supervisor_directory,
            stall_timeout=self.stall_timeout,
        )
        assert isinstance(driver, SourceProcessDriver)
        driver.base_lease_owner_known = self.owns_base_capture_lease
        self.apps[external], self.drivers[external] = app, driver
        self.identities[external] = camera
        self.sites[external] = target_site
        self.ports[external] = selected

    async def close(self) -> None:
        self.closed = True
        async with self.operations:
            coros = [
                driver.stop(driver.scope)
                for driver in self.drivers.values()
                if driver.process is not None
            ]
            if self.browser_workers is not None:
                coros.append(self.browser_workers.close())
            outcomes = await asyncio.gather(*coros, return_exceptions=True)
            for outcome in outcomes:
                if isinstance(outcome, BaseException):
                    raise outcome


def _authorized(request: Request, token: SecretStr) -> bool:
    values = request.headers.getlist("authorization")
    return len(values) == 1 and secrets.compare_digest(
        values[0].encode(), ("Bearer " + token.get_secret_value()).encode()
    )


def _error(status: int, code: str) -> JSONResponse:
    return JSONResponse({"code": code}, status_code=status, headers={"Cache-Control": "no-store"})


def _driver_owns_resource(driver: SourceProcessDriver | None, resource_id: UUID) -> bool:
    return (
        driver is not None
        and driver.current_source is not None
        and driver.active_lease_resource_id() == resource_id
    )


def _command(
    operation: str, raw: bytes, policy: SourcePolicy
) -> tuple[str | None, dict[str, object]]:
    value = json.loads(raw, object_pairs_hook=_unique_object)
    if not isinstance(value, dict):
        raise ValueError()
    if operation == "probe":
        return policy.resolve(SourceDraft.model_validate_json(raw)), value
    elif operation == "runtime-status":
        RuntimeStatusRequest.model_validate_json(raw)
    elif operation == "prepare-resume":
        ResumePrepare.model_validate_json(raw)
    elif operation == "reconcile-failed-start":
        if (
            set(value) != {"failedGenerationId", "expectedRevision"}
            or not isinstance(value["failedGenerationId"], str)
            or type(value["expectedRevision"]) is not int
            or not 0 <= value["expectedRevision"] < 2**53
            or str(UUID(value["failedGenerationId"])) != value["failedGenerationId"]
        ):
            raise ValueError()
    else:
        fields = {"commandId"}
        if operation == "prepare":
            fields |= {"receiptId", "expectedRevision"}
        elif operation in {"commit", "commit-resume"}:
            fields |= {"generation"}
        if set(value) != fields:
            raise ValueError()
        if not isinstance(value["commandId"], str):
            raise ValueError()
        UUID(value["commandId"])
        if operation == "prepare":
            if not isinstance(value["receiptId"], str):
                raise ValueError()
            UUID(value["receiptId"])
            if (
                type(value["expectedRevision"]) is not int
                or not 0 <= value["expectedRevision"] < 2**53
            ):
                raise ValueError()
        if "generation" in fields and not isinstance(value["generation"], dict):
            raise ValueError()
    return None, value


def build_site_operator_app(
    profile_path: Path,
    environ: Mapping[str, str],
    *,
    supervisor_directory: Path | None = None,
    stall_timeout: int = 0,
) -> tuple[FastAPI, SiteSourceOperators]:
    from smartsite_ai.config import preview_object_overlay_v2_enabled

    allow_overlay_v2 = preview_object_overlay_v2_enabled(environ)
    owners = SiteSourceOperators(
        profile_path,
        environ,
        supervisor_directory=supervisor_directory,
        stall_timeout=stall_timeout,
    )
    policy = owners.host.source_policy()
    observer = build_source_control_app(owners.host, owners.token)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await owners.close()

    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None, lifespan=lifespan)
    if owners.browser_workers is not None:
        app.include_router(
            browser_worker_router(owners.browser_workers, owners.token, include_media_route=False)
        )
        app.state.browser_workers = owners.browser_workers

    @app.api_route("/v1/source-control/{site}/{external}/{operation}", methods=["GET", "POST"])
    async def control(request: Request, site: str, external: str, operation: str) -> Response:
        if not _authorized(request, owners.token):
            return _error(401, "UNAUTHENTICATED")
        if (
            not owners.allows_site(site)
            or external == "*"
            or not external.strip()
            or not external.isprintable()
            or len(external) > 128
        ):
            return _error(404, "SOURCE_SCOPE_NOT_FOUND")
        if (request.method == "GET" and operation != "capabilities") or (
            request.method == "POST" and operation not in _POST
        ):
            return _error(404, "SOURCE_SCOPE_NOT_FOUND")
        values = request.headers.getlist(_HEADER)
        if len(values) > 1:
            return _error(400, "INVALID_CAMERA_BINDING")
        if not values and site == owners.site and external == owners.profile.camera_external_id:
            camera = str(owners.profile.camera_id).lower()
        else:
            if len(values) != 1 or _LOWER_UUID_RE.fullmatch(values[0]) is None:
                return _error(400, "INVALID_CAMERA_BINDING")
            camera = values[0]
        if (
            (
                external in owners.identities
                and (owners.identities[external] != camera or owners.sites[external] != site)
            )
            or any(ext != external and cam == camera for ext, cam in owners.identities.items())
            or (
                owners.browser_workers is not None
                and owners.browser_workers.has_camera_site_conflict(site, camera, external)
            )
        ):
            return _error(409, "CAMERA_BINDING_CONFLICT")
        if owners.closed:
            return _error(503, "SOURCE_HOST_STOPPED")
        raw = b""
        resolved_source: str | None = None
        payload: dict[str, object] = {}
        if request.method == "POST":
            try:
                if request.headers.get("content-type", "").split(";")[0] != "application/json":
                    raise ValueError()
                data = bytearray()
                async with asyncio.timeout(3):
                    async for chunk in request.stream():
                        data.extend(chunk)
                        if len(data) > 12_000:
                            raise ValueError()
                raw = bytes(data)
                resolved_source, payload = _command(operation, raw, policy)
            except (ValueError, TypeError, KeyError):
                return _error(400, "INVALID_SOURCE_COMMAND")
            except TimeoutError:
                return _error(408, "SOURCE_BODY_TIMEOUT")
        if (
            request.method == "POST"
            and owners.browser_workers is not None
            and owners.browser_workers.has_active_or_unresolved_camera(camera, external)
        ):
            return _error(409, "CAMERA_BINDING_CONFLICT")

        def _conflicts_with_other_driver(resource_id: UUID) -> bool:
            return any(
                other.active_lease_resource_id() == resource_id
                for key, other in owners.drivers.items()
                if key != external
            )

        def _legacy_base_lease_blocked(resource_id: UUID) -> bool:
            if resource_id == owners.capture.resource_id or owners.owns_base_capture_lease():
                return False
            base_lease = ConfigurationProcessLease(
                owners.capture.lock_directory, owners.capture.resource_id
            )
            try:
                base_lease.acquire()
            except RuntimeError:
                return True
            finally:
                base_lease.release()
            return False

        probe_resource_id: UUID | None = None
        lease: ConfigurationProcessLease | None = None

        def _reserve_lease_check(resource_id: UUID, *, hold: bool) -> bool:
            nonlocal lease
            if _conflicts_with_other_driver(resource_id) or _legacy_base_lease_blocked(resource_id):
                return False
            if lease is not None or _driver_owns_resource(
                owners.drivers.get(external), resource_id
            ):
                return True
            candidate_lease = ConfigurationProcessLease(owners.capture.lock_directory, resource_id)
            try:
                candidate_lease.acquire()
            except RuntimeError:
                return False
            if hold:
                lease = candidate_lease
            else:
                candidate_lease.release()
            return True

        if operation == "probe":
            assert resolved_source is not None
            try:
                probe_resource_id = resolve_physical_resource_id(
                    resolved_source, owners.capture.resource_id
                )
            except ValueError:
                return _error(400, "INVALID_SOURCE_COMMAND")
            if not _reserve_lease_check(probe_resource_id, hold=True):
                return _error(409, "SOURCE_BUSY")

        try:

            async def dispatch(target: FastAPI) -> dict[str, object]:
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=target), base_url="http://operator"
                ) as client:
                    result = await client.request(
                        request.method,
                        request.url.path,
                        headers={
                            "Authorization": "Bearer " + owners.token.get_secret_value(),
                            "Content-Type": "application/json",
                        },
                        content=raw,
                    )
                return {"status": result.status_code, "payload": result.json()}

            async def guarded_dispatch() -> dict[str, object]:
                async with owners.operations:
                    if owners.closed:
                        return {"status": 503, "payload": {"code": "SOURCE_HOST_STOPPED"}}
                    if (
                        request.method == "POST"
                        and owners.browser_workers is not None
                        and owners.browser_workers.has_active_or_unresolved_camera(camera, external)
                    ):
                        return {"status": 409, "payload": {"code": "CAMERA_BINDING_CONFLICT"}}
                    target_resource_id = probe_resource_id
                    if operation in {"prepare", "commit", "prepare-resume", "commit-resume"}:
                        bound_app = owners.apps.get(external)
                        activator = (
                            getattr(bound_app.state, "source_activator", None)
                            if bound_app is not None
                            else None
                        )
                        if isinstance(activator, SourceActivator):
                            candidate = activator.candidate_source(
                                (site, external), operation, payload
                            )
                            if candidate is not None:
                                try:
                                    target_resource_id = resolve_physical_resource_id(
                                        candidate, owners.capture.resource_id
                                    )
                                except ValueError:
                                    return {
                                        "status": 400,
                                        "payload": {"code": "INVALID_SOURCE_COMMAND"},
                                    }
                    if target_resource_id is not None and not _reserve_lease_check(
                        target_resource_id, hold=operation == "probe"
                    ):
                        return {"status": 409, "payload": {"code": "SOURCE_BUSY"}}
                    if external not in owners.apps and request.method == "POST":
                        if operation != "probe":
                            return {"status": 409, "payload": {"code": "CAMERA_UNBOUND"}}
                        try:
                            owners.bind(external, camera, site=site)
                        except (ValueError, OSError):
                            return {
                                "status": 409,
                                "payload": {"code": "CAMERA_BINDING_UNAVAILABLE"},
                            }
                    unbound_get = request.method == "GET" and external not in owners.apps
                    target = owners.apps.get(external, observer)
                    dispatched = await dispatch(target)
                    dispatched_payload = dispatched.get("payload")
                    if unbound_get and isinstance(dispatched_payload, dict):
                        dispatched_payload.update(
                            applySupported=len(owners.apps)
                            <= len(owners.profile.enrollment_preview_ports),
                            configurationResumeSupported=True,
                        )
                    return dispatched

            try:
                if operation == "runtime-status":
                    # Read-only. SourceActivator serializes this with mutations on
                    # this camera. A probe on another camera must not block it.
                    target = owners.apps.get(external)

                    def binding_current() -> bool:
                        return (
                            target is not None
                            and owners.apps.get(external) is target
                            and owners.identities.get(external) == camera
                            and owners.sites.get(external) == site
                            and not (
                                owners.browser_workers is not None
                                and (
                                    owners.browser_workers.has_camera_site_conflict(
                                        site, camera, external
                                    )
                                    or owners.browser_workers.has_active_or_unresolved_camera(
                                        camera, external
                                    )
                                )
                            )
                        )

                    if owners.closed:
                        return _error(503, "SOURCE_HOST_STOPPED")
                    if target is None:
                        return _error(409, "CAMERA_UNBOUND")
                    if not binding_current():
                        return _error(409, "CAMERA_BINDING_CONFLICT")
                    async with asyncio.timeout(5):
                        result = await dispatch(target)
                    if owners.closed:
                        return _error(503, "SOURCE_HOST_STOPPED")
                    if not binding_current():
                        return _error(409, "CAMERA_BINDING_CONFLICT")
                else:
                    result = (
                        await _connected_probe(request, guarded_dispatch())
                        if operation == "probe"
                        else await guarded_dispatch()
                    )
            except TimeoutError:
                if operation == "runtime-status":
                    return _error(504, "SOURCE_STATUS_TIMEOUT")
                raise
            except _ClientGone:
                return _error(499, "SOURCE_TEST_CANCELLED")
            value = result["payload"]
            status = result["status"]
            if not isinstance(value, dict) or type(status) is not int:
                return _error(503, "SOURCE_UNAVAILABLE")
            return JSONResponse(value, status_code=status, headers={"Cache-Control": "no-store"})
        finally:
            if lease is not None:
                lease.release()

    @app.websocket("/v1/realtime/browser-ingest")
    async def browser_ingest(websocket: WebSocket) -> None:
        if owners.browser_workers is None or owners.closed:
            await websocket.close(code=1008)
            return
        await proxy_browser_ingest(owners.browser_workers, owners.preview_token, websocket)

    @app.get("/v1/realtime/{operation:path}")
    async def media(request: Request, operation: str) -> Response:
        if not _authorized(request, owners.preview_token):
            return _error(401, "UNAUTHENTICATED")
        if operation not in _MEDIA:
            return _error(400, "INVALID_CAMERA_BINDING")
        parsed = parse_realtime_media_query(operation, request, allow_overlay_v2=allow_overlay_v2)
        if parsed is None:
            return _error(400, "INVALID_PREVIEW_QUERY")
        external, upstream_params = parsed
        if owners.browser_workers is not None and not owners.closed:
            proxied = await proxy_browser_media(
                owners.browser_workers,
                owners.preview_token,
                request,
                operation,
                allow_overlay_v2=allow_overlay_v2,
            )
            if proxied is not None:
                return proxied
        if external not in owners.apps or owners.closed:
            return _error(404, "SOURCE_SCOPE_NOT_FOUND")
        bindings = request.headers.getlist(_HEADER)
        if bindings and (len(bindings) != 1 or bindings[0] != owners.identities[external]):
            return _error(400, "INVALID_CAMERA_BINDING")
        driver = owners.drivers[external]
        if driver.current_source is None:
            return _error(503, "SOURCE_UNAVAILABLE")
        client = httpx.AsyncClient(timeout=15, follow_redirects=False, trust_env=False)
        try:
            upstream = await client.send(
                client.build_request(
                    "GET",
                    f"http://127.0.0.1:{owners.ports[external]}/v1/realtime/{operation}",
                    params=upstream_params,
                    headers={"Authorization": "Bearer " + owners.preview_token.get_secret_value()},
                ),
                stream=True,
            )
        except (httpx.HTTPError, TimeoutError):
            await client.aclose()
            return _error(503, "SOURCE_UNAVAILABLE")

        if upstream.status_code == 200 and upstream.headers.get(
            "X-SmartSite-Worker-Generation"
        ) != await driver.generation_id(driver.scope):
            await upstream.aclose()
            await client.aclose()
            return _error(503, "SOURCE_UNAVAILABLE")

        async def chunks() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream.aiter_bytes():
                    yield chunk
            finally:
                await upstream.aclose()
                await client.aclose()

        forwarded_headers: dict[str, str] = {}
        for key, value in upstream.headers.items():
            lower = key.lower()
            if lower in {"content-type", "cache-control", "x-smartsite-worker-generation"}:
                forwarded_headers[key] = value
            elif lower == "x-accel-buffering" and value.strip().lower() == "no":
                forwarded_headers["X-Accel-Buffering"] = "no"
        return StreamingResponse(
            chunks(),
            status_code=upstream.status_code,
            headers=forwarded_headers,
        )

    return app, owners
