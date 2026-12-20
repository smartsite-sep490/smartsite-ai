"""Explicit single-camera operator composition; imports never start camera work."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import secrets
import signal
import sys
from collections.abc import Mapping
from contextlib import nullcontext, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from smartsite_ai.browser_worker_control import (
    BrowserWorkerHostManager,
    browser_worker_router,
)
from smartsite_ai.config import preview_object_overlay_v2_enabled
from smartsite_ai.configuration_runtime import ConfigurationCaptureRuntime, _opencv_source
from smartsite_ai.ingestion.configuration_process_lease import ConfigurationProcessLease
from smartsite_ai.ingestion.opencv_source import FAST_RTSP_OPTIONS
from smartsite_ai.integrations.backend_configuration_client import (
    BackendConfigurationClient,
    ConfigurationBundleResult,
)
from smartsite_ai.integrations.worker_generation import (
    GenerationBoundSource,
    WorkerGenerationCredential,
)
from smartsite_ai.processing_worker import (
    PROCESSING_FAILURE_REASONS,
    PROCESSING_SOURCE_ERROR_REASONS,
)
from smartsite_ai.runtime.manifest import load_manifest_bytes
from smartsite_ai.runtime.source_control_child import _require_live_source
from smartsite_ai.runtime.supervisor import _finish_cleanup
from smartsite_ai.runtime.warm_renewal import WarmResources, run_renewable
from smartsite_ai.source_activation import SourceActivator, SourceRegistry
from smartsite_ai.source_control_api import ProbeFrame
from smartsite_ai.source_control_models import resolve_physical_resource_id
from smartsite_ai.source_process_driver import SourceProcessDriver
from smartsite_ai.source_resume_models import ResumeConfiguration, ResumeManifest
from smartsite_ai.tools.configuration_host_config import HostConfiguration, load_host_configuration
from smartsite_ai.tools.run_camera_runtime import run_manifest
from smartsite_ai.tools.run_configuration_capture import _watch_stop_file, serve_host
from smartsite_ai.tools.run_source_control import (
    ActiveSource,
    HostManifest,
    build_source_control_app,
    scope_allows_camera,
)
from smartsite_ai.training.dataset_integrity import DatasetIntegrityError, is_link_like

if TYPE_CHECKING:
    from smartsite_ai.tools.site_source_operator import SiteSourceOperators


class OperatorProfile(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, hide_input_in_errors=True)
    schema_version: Literal["1.0.0"] = Field(alias="schemaVersion")
    site_id: UUID = Field(alias="siteId")
    camera_id: UUID = Field(alias="cameraId")
    camera_external_id: str = Field(alias="cameraExternalId", min_length=1, max_length=128)
    host_manifest: Path = Field(alias="hostManifest")
    capture_manifest: Path = Field(alias="captureManifest")
    runtime_manifest: Path = Field(alias="runtimeManifest")
    state_directory: Path = Field(alias="stateDirectory")
    preview_port: int = Field(alias="previewPort", ge=1, le=65535)

    minimum_available_memory_bytes: int | None = Field(
        default=None, alias="minimumAvailableMemoryBytes", ge=1, le=2**53 - 1
    )

    enrollment_preview_ports: tuple[Annotated[int, Field(ge=1, le=65535)], ...] = Field(
        default=(), alias="enrollmentPreviewPorts", max_length=16
    )
    browser_worker_preview_ports: tuple[Annotated[int, Field(ge=1, le=65535)], ...] = Field(
        default=(), alias="browserWorkerPreviewPorts", max_length=2
    )
    browser_worker_generation_max_lifetime_seconds: int = Field(
        default=300, alias="browserWorkerGenerationMaxLifetimeSeconds", ge=300, le=28_800
    )

    @field_validator("camera_external_id")
    @classmethod
    def printable_camera(cls, value: str) -> str:
        if not value.strip() or not value.isprintable():
            raise ValueError("Invalid camera external identifier")
        return value


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate operator configuration field")
    return result


def _local_path(path: Path, *, directory: bool = False) -> Path:
    if (
        not path.is_absolute()
        or str(path).startswith("\\\\")
        or path.resolve(strict=True) != path
        or any(parent.is_symlink() for parent in (path, *path.parents))
        or (not path.is_dir() if directory else not path.is_file())
    ):
        raise ValueError("Fixed existing local operator paths are required")
    return path


def _read_document(path: Path, maximum: int) -> bytes:
    _local_path(path)
    with path.open("rb") as stream:
        raw = stream.read(maximum + 1)
    if len(raw) > maximum:
        raise ValueError("Operator configuration exceeds byte budget")
    json.loads(raw, object_pairs_hook=_unique_object)
    return raw


def load_operator_profile(path: Path) -> OperatorProfile:
    profile = OperatorProfile.model_validate_json(_read_document(path, 16_384))
    all_preview_ports = (
        profile.preview_port,
        *profile.enrollment_preview_ports,
        *profile.browser_worker_preview_ports,
    )
    if len(set(all_preview_ports)) != len(all_preview_ports):
        raise ValueError(
            "All operator, enrollment and browser worker preview ports must be distinct"
        )
    for linked in (profile.host_manifest, profile.capture_manifest, profile.runtime_manifest):
        _local_path(linked)
    _local_path(profile.state_directory, directory=True)
    return profile


async def probe_owned_image(
    origin: str,
    token: SecretStr,
    camera_external_id: str,
    generation_id: str,
    *,
    client: httpx.AsyncClient | None = None,
) -> bool:
    """Observe a fresh exact owner; never open a source or adopt a listening process."""
    address = urlsplit(origin)
    if (
        address.scheme != "http"
        or address.hostname not in {"127.0.0.1", "::1"}
        or not address.port
        or address.username is not None
        or address.password is not None
        or address.path not in {"", "/"}
        or address.query
        or address.fragment
    ):
        raise ValueError("Operator preview must be a fixed loopback origin")
    expected = str(UUID(generation_id))
    owned = client is None
    transport = client or httpx.AsyncClient(timeout=3, follow_redirects=False, trust_env=False)
    try:
        async with (
            asyncio.timeout(4),
            transport.stream(
                "GET",
                origin.rstrip("/") + "/v1/realtime/configuration-image",
                params={"cameraExternalId": camera_external_id},
                headers={"Authorization": "Bearer " + token.get_secret_value()},
                follow_redirects=False,
                timeout=3,
            ) as response,
        ):
            if (
                response.status_code != 200
                or response.headers.get("X-SmartSite-Worker-Generation") != expected
                or response.headers.get("content-type", "").split(";")[0] != "application/json"
            ):
                return False
            raw = bytearray()
            async for part in response.aiter_bytes():
                raw.extend(part)
                if len(raw) > 400_000:
                    return False
        value = json.loads(raw, object_pairs_hook=_unique_object)
        frame = value["frame"]
        checked = ProbeFrame.model_validate_json(
            json.dumps(
                {key: frame[key] for key in ("width", "height", "capturedAt", "imageDataUrl")}
            )
        )
        age = (datetime.now(UTC) - checked.capturedAt).total_seconds()
        return (
            value.get("schemaVersion") == 1
            and value.get("purpose") == "REGION_CONFIGURATION"
            and value.get("sourceKind") == "LIVE"
            and frame.get("cameraExternalId") == camera_external_id
            and checked.width * checked.height <= 8_000_000
            and -1 <= age <= 2
        )
    except (httpx.HTTPError, TimeoutError, ValueError, TypeError, KeyError):
        return False
    finally:
        if owned:
            await transport.aclose()


def _secret(environ: Mapping[str, str], name: str) -> SecretStr:
    value = environ[name]
    if not 32 <= len(value) <= 4096 or not value.isascii() or any(c.isspace() for c in value):
        raise ValueError("Operator server credential is unavailable or invalid")
    return SecretStr(value)


def _load_bindings(
    profile: OperatorProfile, environ: Mapping[str, str], *, selected: bool = False
) -> tuple[HostManifest, HostConfiguration, bool, bool, bool]:
    scope = (str(profile.site_id), profile.camera_external_id)
    host = HostManifest.model_validate_json(_read_document(profile.host_manifest, 65_536))
    capture_document = json.loads(_read_document(profile.capture_manifest, 16_384))
    if (
        capture_document.get("sourceEnv") != "SMARTSITE_AI_SOURCE_RUNTIME_SOURCE"
        or capture_document.get("tokenEnv") != "SMARTSITE_AI_PREVIEW_SERVICE_TOKEN"
    ):
        raise ValueError("Capture must use the fixed operator environment bindings")
    # Validate capture configuration without opening a device or needing a selected source yet.
    capture = load_host_configuration(
        profile.capture_manifest,
        environ if selected else {**environ, "SMARTSITE_AI_SOURCE_RUNTIME_SOURCE": "0"},
        controlled_stop=True,
    )
    runtime = load_manifest_bytes(_read_document(profile.runtime_manifest, 65_536))
    if len(runtime.cameras) != 1:
        raise ValueError("Operator must bind exactly one tracked LIVE camera")
    camera = runtime.cameras[0]
    if (
        not scope_allows_camera(host.scopes, scope[0], scope[1])
        or capture.stream.camera_external_id != profile.camera_external_id
        or capture.source_kind != "LIVE"
        or capture.port != profile.preview_port
        or camera.camera_id != profile.camera_id
        or camera.camera_external_id != profile.camera_external_id
        or not camera.live
        or camera.tracked_v17 is None
        or camera.tracked_v17.site_id != profile.site_id
    ):
        raise ValueError("Operator manifests disagree on Camera, Site, source or preview scope")
    return (
        host,
        capture,
        camera.assigned_configuration,
        camera.tracked_v17.wire_version == "1.8.0",
        runtime.mask_tracking_profile_sha256 is not None,
    )


def build_operator_app(
    profile_path: Path,
    environ: Mapping[str, str],
    *,
    _single: bool = False,
    supervisor_directory: Path | None = None,
    stall_timeout: int = 0,
) -> tuple[FastAPI, SourceProcessDriver | SiteSourceOperators]:
    """Compose owned control only. User commands explicitly start capture/inference later."""
    allow_overlay_v2 = preview_object_overlay_v2_enabled(environ)
    profile = load_operator_profile(profile_path)
    if profile.enrollment_preview_ports and not _single:
        from smartsite_ai.tools.site_source_operator import build_site_operator_app

        return build_site_operator_app(
            profile_path,
            environ,
            supervisor_directory=supervisor_directory,
            stall_timeout=stall_timeout,
        )
    scope = (str(profile.site_id), profile.camera_external_id)
    control_token = _secret(environ, "SMARTSITE_AI_SOURCE_CONTROL_TOKEN")
    preview_token = _secret(environ, "SMARTSITE_AI_PREVIEW_SERVICE_TOKEN")
    backend_token = _secret(environ, "SMARTSITE_AI_BACKEND_SERVICE_TOKEN")
    registry_key = _secret(environ, "SMARTSITE_AI_SOURCE_REGISTRY_KEY")
    backend_url = environ["SMARTSITE_AI_BACKEND_INGESTION_URL"]
    # Constructor validates the canonical URL without creating an HTTP client or socket.
    host, capture, assigned_configuration, mask_policy, negotiate_policy = _load_bindings(
        profile, environ
    )
    policy_options = {"negotiate_policy": True} if negotiate_policy else {}
    BackendConfigurationClient(
        backend_url, backend_token, policy_v2=True, policy_v21=mask_policy, **policy_options
    )
    origin = f"http://127.0.0.1:{profile.preview_port}"

    async def ready(generation_id: str) -> bool:
        return await probe_owned_image(
            origin, preview_token, profile.camera_external_id, generation_id
        )

    async def load_configuration(
        expected: ResumeManifest, generation: Mapping[str, str]
    ) -> ResumeConfiguration:
        client = BackendConfigurationClient(
            backend_url, backend_token, policy_v2=True, policy_v21=mask_policy, **policy_options
        )
        try:
            if assigned_configuration:
                credential = WorkerGenerationCredential.model_validate(
                    {"schemaVersion": "1.0.0", "cameraId": str(profile.camera_id), **generation}
                )
                client.bind_assigned_configuration(profile.site_id, credential)
            fetched = await client.fetch_bundle(
                profile.camera_id, expected_camera_external_id=profile.camera_external_id
            )
            if not isinstance(fetched, ConfigurationBundleResult):
                raise ValueError("Accepted camera configuration is unavailable")
            return ResumeConfiguration(
                configurationVersion=fetched.bundle.configuration_version,
                viewRevision=fetched.bundle.view_revision,
                bundleSha256=fetched.bundle.bundle_sha256,
            )
        finally:
            await client.aclose()

    forwarded = {
        name: value
        for name, value in environ.items()
        if name
        in {
            "PATH",
            "Path",
            "SystemRoot",
            "SYSTEMROOT",
            "WINDIR",
            "TEMP",
            "TMP",
            "USERPROFILE",
            "APPDATA",
            "LOCALAPPDATA",
            "SMARTSITE_AI_PREVIEW_SERVICE_TOKEN",
            "SMARTSITE_AI_BACKEND_SERVICE_TOKEN",
            "SMARTSITE_AI_BACKEND_INGESTION_URL",
            "SMARTSITE_AI_REALTIME_DEVICE",
            "SMARTSITE_AI_TRACKED_FRAME_REQUEST_PROGRESS",
            "SMARTSITE_AI_TRACKED_FRAME_COMBINED_DELIVERY",
            "SMARTSITE_AI_TRACKED_FRAME_DETECT_AHEAD",
            "SMARTSITE_AI_PREVIEW_OBJECT_OVERLAY_V2",
            "SMARTSITE_AI_AUTO_FACE_JOB_DRAIN",
        }
    }
    # Fixed opt-in preset only. Do not forward arbitrary FFmpeg protocol options.
    if environ.get("SMARTSITE_AI_FAST_RTSP_PROBE") == "1":
        forwarded["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = FAST_RTSP_OPTIONS
    command = (
        str(Path(sys.executable)),
        "-m",
        "smartsite_ai.tools.source_operator",
        "--profile",
        str(profile_path),
        "--child",
    )
    resume_command = command
    if supervisor_directory is not None and stall_timeout:
        if not 60 <= stall_timeout <= 3600:
            raise ValueError("Invalid prediction stall timeout")
        resume_command = (*command, "--prediction-stall-seconds", str(stall_timeout))
        # Enrolled cameras use separate child profiles, but maintenance belongs
        # to the root operator that owns the private supervision epoch.
        forwarded["SMARTSITE_SUPERVISOR_STATE"] = str(supervisor_directory.parent)
    driver = SourceProcessDriver(
        scope=scope,
        command=command,
        resume_command=resume_command,
        warm_renewal=os.name == "nt",
        stop_file=profile.state_directory / "STOP",
        supervisor_directory=supervisor_directory,
        generation_file=profile.state_directory / "generation.json",
        environment=forwarded,
        ready=ready,
        allow_unowned_start=True,
        resume_camera_id=str(profile.camera_id),
        resume_manifest_supported=True,
        resume_configuration_loader=load_configuration,
        capture_lease_directory=capture.lock_directory,
        capture_lease_resource_id=capture.resource_id,
    )
    registry = SourceRegistry(profile.state_directory / "source-registry.enc", registry_key)
    # Only the configured operator camera is served even if its host policy covers more Sites.
    scoped_host = host.model_copy(
        update={
            "scopes": [scope],
            "active_sources": [
                ActiveSource(
                    site_id=scope[0],
                    camera_external_id=scope[1],
                    source=SecretStr("0"),
                    preview_origin=origin,
                )
            ],
        }
    )
    activator = SourceActivator(
        registry,
        driver,
        validate_capture=lambda source: _require_live_source(source, scoped_host.source_policy()),
        minimum_available_memory_bytes=profile.minimum_available_memory_bytes,
    )
    app = build_source_control_app(
        scoped_host,
        control_token,
        activator=activator,
        owned_source=lambda requested: driver.current_source if requested == scope else None,
        preview_service_token=preview_token,
    )
    app.state.source_activator = activator
    if not _single and profile.browser_worker_preview_ports:
        from collections.abc import AsyncIterator
        from contextlib import asynccontextmanager

        physical_site = str(profile.site_id).lower()
        physical_camera = str(profile.camera_id).lower()
        physical_external = profile.camera_external_id

        def _has_physical_binding_conflict(
            site_id: str, camera_id: str, camera_external_id: str
        ) -> bool:
            if camera_external_id == physical_external and (
                camera_id != physical_camera or site_id != physical_site
            ):
                return True
            return camera_id == physical_camera and (
                camera_external_id != physical_external or site_id != physical_site
            )

        browser_workers = BrowserWorkerHostManager(
            profile=profile,
            host=host,
            environ=environ,
            has_active_physical_camera=lambda cid: (
                cid == physical_camera
                and (
                    driver.current_source is not None
                    or driver.process is not None
                    or driver._reconciliation_required
                )
            ),
            has_physical_binding_conflict=_has_physical_binding_conflict,
        )
        if browser_workers.has_camera_site_conflict(
            physical_site, physical_camera, physical_external
        ):
            raise ValueError("Conflicting physical and browser worker Site attribution")
        expected_control = ("Bearer " + control_token.get_secret_value()).encode("ascii")
        control_prefix = f"/v1/source-control/{physical_site}/{physical_external}/"
        physical_post_ops = frozenset(
            {
                "probe",
                "prepare",
                "commit",
                "resume-status",
                "runtime-status",
                "prepare-resume",
                "commit-resume",
                "reconcile-failed-start",
            }
        )

        @app.middleware("http")
        async def _reject_active_browser_worker_for_physical(
            request: Request, call_next
        ) -> Response:
            if request.method == "POST" and request.url.path.startswith(control_prefix):
                operation = request.url.path[len(control_prefix) :]
                if operation in physical_post_ops:
                    auth = request.headers.getlist("authorization")
                    if (
                        len(auth) == 1
                        and secrets.compare_digest(auth[0].encode("utf-8"), expected_control)
                        and browser_workers.has_active_or_unresolved_camera(
                            physical_camera, physical_external
                        )
                    ):
                        return JSONResponse(
                            {"code": "CAMERA_BINDING_CONFLICT"},
                            status_code=409,
                            headers={
                                "Cache-Control": "no-store",
                                "X-Content-Type-Options": "nosniff",
                            },
                        )
            return await call_next(request)

        app.include_router(
            browser_worker_router(
                browser_workers,
                control_token,
                preview_token=preview_token,
                include_media_route=True,
                allow_overlay_v2=allow_overlay_v2,
            )
        )
        app.state.browser_workers = browser_workers
        prior_lifespan = app.router.lifespan_context

        @asynccontextmanager
        async def _operator_lifespan(target_app: FastAPI) -> AsyncIterator[None]:
            async with prior_lifespan(target_app):
                try:
                    yield
                finally:
                    await browser_workers.close()

        app.router.lifespan_context = _operator_lifespan
    return app, driver


_OUTCOME_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_OUTCOME_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_OUTCOME_STATUSES = frozenset({"completed", "failed", "not_started"})


def _sanitize_runtime_outcome(
    payload: Mapping[str, object], *, expected_camera_external_id: str | None = None
) -> dict[str, object] | None:
    cameras = payload.get("cameras")
    if isinstance(cameras, list) and len(cameras) <= 3:
        sanitized_cameras: list[dict[str, object]] = []
        for entry in cameras:
            if not isinstance(entry, Mapping):
                return None
            status = entry.get("status")
            if not isinstance(status, str) or status not in _OUTCOME_STATUSES:
                return None
            item: dict[str, object] = {"status": status}
            stream_id = entry.get("streamId")
            if isinstance(stream_id, str) and _OUTCOME_ID_RE.fullmatch(stream_id):
                item["streamId"] = stream_id
            camera_external_id = entry.get("cameraExternalId")
            if (
                isinstance(camera_external_id, str)
                and _OUTCOME_ID_RE.fullmatch(camera_external_id)
                and (
                    expected_camera_external_id is None
                    or camera_external_id == expected_camera_external_id
                )
            ):
                item["cameraExternalId"] = camera_external_id
            for count_key in ("framesProcessed", "eventsEnqueued"):
                val = entry.get(count_key)
                if type(val) is int and val >= 0:
                    item[count_key] = val
            outbox = entry.get("outbox")
            if isinstance(outbox, Mapping):
                clean_outbox = {
                    key: outbox[key]
                    for key in ("pending", "delivered", "terminal")
                    if type(outbox.get(key)) is int and outbox[key] >= 0
                }
                if len(clean_outbox) == 3:
                    item["outbox"] = clean_outbox
            error_class = entry.get("errorClass")
            if isinstance(error_class, str) and _OUTCOME_IDENT_RE.fullmatch(error_class):
                item["errorClass"] = error_class
            reason_code = entry.get("reasonCode")
            if (
                error_class == "ProcessingWorkerSourceError"
                and isinstance(reason_code, str)
                and reason_code in PROCESSING_FAILURE_REASONS
            ):
                item["reasonCode"] = reason_code
            source_error_reason = entry.get("sourceErrorReason")
            if (
                error_class == "ProcessingWorkerSourceError"
                and reason_code == "SOURCE_STREAM_ERROR"
                and isinstance(source_error_reason, str)
                and source_error_reason in PROCESSING_SOURCE_ERROR_REASONS
            ):
                item["sourceErrorReason"] = source_error_reason
            sanitized_cameras.append(item)
        result: dict[str, object] = {"cameras": sanitized_cameras}
        for flag in ("modelLoaded", "modelClosed"):
            val = payload.get(flag)
            if type(val) is bool:
                result[flag] = val
        return result
    error_class = payload.get("errorClass")
    if error_class is None:
        error_class = payload.get("error")
    if isinstance(error_class, str) and _OUTCOME_IDENT_RE.fullmatch(error_class):
        return {"errorClass": error_class}
    return None


def _validate_runtime_outcome_path(path: Path) -> Path:
    if (
        not path.is_absolute()
        or str(path).startswith("\\\\")
        or not path.parent.is_dir()
        or path.parent.resolve(strict=True) != path.parent
        or path.is_symlink()
    ):
        raise ValueError("Invalid runtime outcome path")
    try:
        link_detected = any(is_link_like(parent) for parent in path.parents) or (
            os.path.lexists(path) and (is_link_like(path) or path.is_dir())
        )
    except DatasetIntegrityError as error:
        raise ValueError("Invalid runtime outcome path") from error
    if link_detected:
        raise ValueError("Invalid runtime outcome path")
    return path


def _write_runtime_outcome(
    path: Path, payload: Mapping[str, object], *, expected_camera_external_id: str | None = None
) -> None:
    _validate_runtime_outcome_path(path)
    sanitized = _sanitize_runtime_outcome(
        payload, expected_camera_external_id=expected_camera_external_id
    )
    if sanitized is None:
        return
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex[:12]}.tmp")
    data = (json.dumps(sanitized, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")
    fd: int | None = None
    created = False
    try:
        fd = os.open(
            tmp,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_BINARY", 0),
            0o600,
        )
        created = True
        written = 0
        while written < len(data):
            written += os.write(fd, data[written:])
        os.close(fd)
        fd = None
        os.replace(tmp, path)
    except BaseException:
        if fd is not None:
            with suppress(OSError):
                os.close(fd)
        if created:
            with suppress(OSError):
                tmp.unlink(missing_ok=True)
        raise


async def run_operator_child(profile_path: Path, environ: Mapping[str, str] | None = None) -> int:
    """Own capture first, then inference only for an accepted exact resume binding."""
    values = dict(os.environ if environ is None else environ)
    profile = load_operator_profile(profile_path)
    host, capture, _assigned_configuration, mask_policy, negotiate_policy = _load_bindings(
        profile, values, selected=True
    )
    source = values["SMARTSITE_AI_SOURCE_RUNTIME_SOURCE"]
    if not source or len(source) > 4096:
        raise ValueError("Invalid selected source")
    _require_live_source(source, host.source_policy())
    effective_resource_id = resolve_physical_resource_id(source, capture.resource_id)
    raw = values["SMARTSITE_AI_SOURCE_RUNTIME_GENERATION"]
    if len(raw.encode("utf-8")) > 4096:
        raise ValueError("Invalid generation binding")
    generation = json.loads(raw, object_pairs_hook=_unique_object)
    if not isinstance(generation, dict) or set(generation) != {
        "workerGenerationId",
        "streamSessionId",
        "secret",
        "expiresAt",
    }:
        raise ValueError("Invalid generation binding")
    credential = WorkerGenerationCredential.model_validate(
        {"schemaVersion": "1.0.0", "cameraId": str(profile.camera_id), **generation}
    )
    credential.ensure_current(datetime.now(UTC))
    raw_resume = values.get("SMARTSITE_AI_SOURCE_RUNTIME_EXPECTED_CONFIGURATION")
    if raw_resume is not None:
        if len(raw_resume.encode("utf-8")) > 12_000:
            raise ValueError("Invalid accepted configuration binding")
        expected = ResumeManifest.model_validate_json(raw_resume)
        if (
            expected.generationBinding.cameraId != str(profile.camera_id)
            or expected.generationBinding.workerGenerationId != credential.worker_generation_id
            or expected.generationBinding.streamSessionId != credential.stream_session_id
        ):
            raise ValueError("Accepted configuration generation changed")
        BackendConfigurationClient(
            values.get("SMARTSITE_AI_BACKEND_INGESTION_URL"),
            _secret(values, "SMARTSITE_AI_BACKEND_SERVICE_TOKEN"),
            policy_v2=True,
            policy_v21=mask_policy,
            **({"negotiate_policy": True} if negotiate_policy else {}),
        )
    stop_file = profile.state_directory / "STOP"
    if stop_file.is_symlink() or stop_file.exists():
        raise ValueError("A fresh owned stop path is required")
    outcome_path = (
        _validate_runtime_outcome_path(profile.state_directory / "runtime-outcome.json")
        if raw_resume is not None
        else None
    )
    outcome_recorded = False

    def record_outcome(payload: Mapping[str, object]) -> None:
        nonlocal outcome_recorded
        assert outcome_path is not None
        _write_runtime_outcome(
            outcome_path,
            payload,
            expected_camera_external_id=profile.camera_external_id,
        )
        outcome_recorded = True

    requested = asyncio.Event()
    loop = asyncio.get_running_loop()
    previous = {}
    watcher = None
    lease = None
    runtime_task = None
    release_proved = False
    try:
        for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
            number = getattr(signal, name, None)
            if number is not None:
                previous[number] = signal.signal(
                    number, lambda _number, _frame: loop.call_soon_threadsafe(requested.set)
                )
        if raw_resume is not None:
            lease = ConfigurationProcessLease(capture.lock_directory, effective_resource_id)
            lease.acquire()
            assert outcome_path is not None
            with suppress(OSError):
                outcome_path.unlink(missing_ok=True)
        watcher = asyncio.create_task(_watch_stop_file(stop_file, requested))
        if raw_resume is None:
            runtime = load_manifest_bytes(_read_document(profile.runtime_manifest, 65_536))
            capture_options = {}
            if runtime.cameras[0].assigned_configuration:
                capture_options["live_video"] = True
                capture_options["source_factory"] = lambda stream: GenerationBoundSource(
                    _opencv_source(stream), credential
                )
            result = await serve_host(
                capture,
                runtime_factory=lambda config: ConfigurationCaptureRuntime(
                    stream=config.stream,
                    source_kind=config.source_kind,
                    resource_id=effective_resource_id,
                    lock_directory=config.lock_directory,
                    service_token=config.token,
                    worker_generation_id=credential.worker_generation_id,
                    **capture_options,
                ),
                stop_requested=requested,
            )
            return 0 if result.get("nativeReleaseProved") is True else 1
        # This is a dedicated child process, not a shared HTTP request handler.
        # Bind only reviewed source-control variables for the existing CLI adapter.
        keys = (
            "SMARTSITE_AI_SOURCE_RUNTIME_SOURCE",
            "SMARTSITE_AI_SOURCE_RUNTIME_GENERATION",
            "SMARTSITE_AI_SOURCE_RUNTIME_EXPECTED_CONFIGURATION",
            "SMARTSITE_AI_BACKEND_INGESTION_URL",
            "SMARTSITE_AI_BACKEND_SERVICE_TOKEN",
            "SMARTSITE_AI_PREVIEW_SERVICE_TOKEN",
            "SMARTSITE_AI_REALTIME_DEVICE",
            "SMARTSITE_AI_TRACKED_FRAME_REQUEST_PROGRESS",
            "SMARTSITE_AI_TRACKED_FRAME_COMBINED_DELIVERY",
            "SMARTSITE_AI_TRACKED_FRAME_DETECT_AHEAD",
            "SMARTSITE_AI_PREVIEW_OBJECT_OVERLAY_V2",
            "SMARTSITE_AI_AUTO_FACE_JOB_DRAIN",
            "SMARTSITE_AI_HOST",
        )
        prior = {name: os.environ.get(name) for name in keys}
        try:
            for name in keys:
                if name in values:
                    os.environ[name] = values[name]
                else:
                    os.environ.pop(name, None)
            os.environ["SMARTSITE_AI_HOST"] = "127.0.0.1"

            async def run_once(warm: WarmResources | None = None) -> int:
                return await run_manifest(
                    profile.runtime_manifest,
                    expected_camera_id=profile.camera_id,
                    preview_port=profile.preview_port,
                    require_resume_manifest=True,
                    source_control_profile=profile.host_manifest,
                    report_callback=record_outcome,
                    **({"warm": warm} if warm is not None else {}),
                )

            if values.get("SMARTSITE_AI_WARM_RENEWAL") == "1":
                runtime_task = asyncio.create_task(run_renewable(expected, run_once))
            else:
                runtime_task = asyncio.create_task(run_once())
            stopped = asyncio.create_task(requested.wait())
            try:
                done, _ = await asyncio.wait(
                    {runtime_task, stopped}, return_when=asyncio.FIRST_COMPLETED
                )
                if runtime_task in done:
                    code = runtime_task.result()
                    release_proved = code == 0
                    return code
                runtime_task.cancel()
                await _finish_cleanup(asyncio.gather(runtime_task, return_exceptions=True))
                if not runtime_task.cancelled():
                    code = runtime_task.result()
                    release_proved = code == 0
                    return code
                release_proved = True
                return 0
            finally:
                stopped.cancel()
                with suppress(asyncio.CancelledError):
                    await stopped
                if not runtime_task.done():
                    runtime_task.cancel()
                    await _finish_cleanup(asyncio.gather(runtime_task, return_exceptions=True))
        finally:
            for name, value in prior.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
    except Exception as exc:
        if outcome_path is not None and not outcome_recorded:
            with suppress(Exception):
                _write_runtime_outcome(
                    outcome_path,
                    {"errorClass": type(exc).__name__},
                    expected_camera_external_id=profile.camera_external_id,
                )
        raise
    finally:
        try:
            if watcher is not None:
                watcher.cancel()
                with suppress(asyncio.CancelledError):
                    await watcher
        finally:
            try:
                if lease is not None and release_proved:
                    lease.release()
            finally:
                for number, handler in previous.items():
                    signal.signal(number, handler)


async def _serve_operator(
    server: uvicorn.Server,
    driver: SourceProcessDriver | SiteSourceOperators,
    *,
    watchdog: tuple[Path, int] | None = None,
) -> None:
    from smartsite_ai.tools.operator_watchdog import watch_serving_loop

    try:
        with watch_serving_loop(server, *watchdog) if watchdog else nullcontext():
            await server.serve()
    finally:
        if isinstance(driver, SourceProcessDriver):
            browser_workers = getattr(
                getattr(server.config.app, "state", None), "browser_workers", None
            )
            try:
                if driver.process is not None:
                    await driver.stop(driver.scope)
            finally:
                if browser_workers is not None:
                    await _finish_cleanup(browser_workers.close())
        else:
            await _finish_cleanup(driver.close())


def main(
    argv: list[str] | None = None,
    *,
    supervisor_directory: Path | None = None,
    stall_timeout: int = 0,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--port", type=int, default=62035)
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--prediction-stall-seconds", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    control_lease = None
    try:
        if args.prediction_stall_seconds:
            from smartsite_ai.tools.operator_watchdog import watch_predictions

            if not args.child or not 60 <= args.prediction_stall_seconds <= 3600:
                raise ValueError("Invalid prediction watchdog scope")
            state = Path(os.environ["SMARTSITE_SUPERVISOR_STATE"])
            with watch_predictions(args.prediction_stall_seconds, state=state):
                return asyncio.run(run_operator_child(args.profile))
        if args.child:
            return asyncio.run(run_operator_child(args.profile))
        if not 1 <= args.port <= 65535:
            raise ValueError("Invalid control port")
        profile = load_operator_profile(args.profile)
        from smartsite_ai.operator_lifecycle_lease import operator_lifecycle_lease

        control_lease = operator_lifecycle_lease(profile.state_directory)
        control_lease.acquire()
        if supervisor_directory is None:
            app, driver = build_operator_app(args.profile, os.environ)
        else:
            app, driver = build_operator_app(
                args.profile,
                os.environ,
                supervisor_directory=supervisor_directory,
                stall_timeout=stall_timeout,
            )
        if args.port in (
            profile.preview_port,
            *profile.enrollment_preview_ports,
            *profile.browser_worker_preview_ports,
        ):
            raise ValueError("Control and preview must use distinct ports")
        server = uvicorn.Server(
            uvicorn.Config(
                app,
                host="127.0.0.1",
                port=args.port,
                log_level="error",
                access_log=False,
            )
        )
        if supervisor_directory is not None and stall_timeout:
            asyncio.run(
                _serve_operator(server, driver, watchdog=(profile.state_directory, stall_timeout))
            )
        else:
            asyncio.run(_serve_operator(server, driver))
        return 0
    except (Exception, KeyboardInterrupt):
        print(json.dumps({"state": "SOURCE_OPERATOR_FAILED", "code": "OPERATOR_UNAVAILABLE"}))
        return 1
    finally:
        if control_lease is not None:
            control_lease.release()


if __name__ == "__main__":
    raise SystemExit(main())
