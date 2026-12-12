"""Private operator host control for backend-assigned browser worker processes."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import secrets
import stat
import subprocess
import sys
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Protocol
from urllib.parse import urlsplit
from uuid import UUID

import anyio
import httpx
import websockets
from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator
from websockets.exceptions import ConnectionClosed, InvalidStatus, WebSocketException

from smartsite_ai.browser_push_ingest_api import (
    extract_browser_ingest_headers,
    format_browser_ingest_error,
)
from smartsite_ai.domain.configuration_bundle import _validate_utc_millisecond_timestamp
from smartsite_ai.ingestion.browser_uplink import BROWSER_PUSH_MAX_ENVELOPE_BYTES
from smartsite_ai.integrations.backend_configuration_client import BackendConfigurationClient
from smartsite_ai.integrations.worker_generation import WorkerGenerationCredential
from smartsite_ai.runtime.browser_reader_assignment import BrowserReaderAssignment
from smartsite_ai.runtime.manifest import load_manifest_bytes, parse_manifest
from smartsite_ai.tools.run_source_control import GLOBAL_SITE_SCOPE, HostManifest
from smartsite_ai.training.dataset_integrity import DatasetIntegrityError, is_link_like

_LOGGER = logging.getLogger(__name__)
BROWSER_RUNTIME_TARGET: tuple[str, ...] = ("-m", "smartsite_ai.tools.run_camera_runtime")
BROWSER_MEDIA_OPERATIONS = frozenset({"configuration-image", "video-stream", "preview/latest"})
MAX_BROWSER_WORKER_CAPACITY = 2
MAX_GENERATION_TTL = timedelta(minutes=5)
STOPPED_TOMBSTONE_TTL = MAX_GENERATION_TTL
MAX_STOPPED_TOMBSTONES = 256
MAX_CAMERA_ATTRIBUTIONS = 256
_MAX_REQUEST_BYTES = 12_000
_MAX_TOMBSTONE_FILE_BYTES = 131_072
_MAX_ATTRIBUTION_FILE_BYTES = 65_536
_TOMBSTONES_FILENAME = "stopped-tombstones.json"
_TOMBSTONES_TMP_RE = re.compile(r"^\.stopped-tombstones\.json\.\d+\.[0-9a-f]{12}\.tmp$")
_ATTRIBUTIONS_FILENAME = "camera-attributions.json"
_ATTRIBUTIONS_TMP_RE = re.compile(r"^\.camera-attributions\.json\.\d+\.[0-9a-f]{12}\.tmp$")

_LOWER_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_SECRET_RE = re.compile(r"^[A-Za-z0-9_-]{43}$")
_SAFE_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
}
_SAFE_CHILD_OS_ENV = frozenset(
    {
        "PATH",
        "Path",
        "SystemRoot",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "TEMP",
        "TMP",
        "USERPROFILE",
        "APPDATA",
        "LOCALAPPDATA",
        "HOME",
        "LANG",
        "LC_ALL",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "PYTHONDONTWRITEBYTECODE",
    }
)


class BrowserWorkerProfileView(Protocol):
    site_id: UUID
    runtime_manifest: Path
    state_directory: Path
    browser_worker_preview_ports: tuple[int, ...]


class BrowserChildProcess(Protocol):
    @property
    def returncode(self) -> int | None: ...
    def terminate(self) -> None: ...
    def kill(self) -> None: ...
    async def wait(self) -> int: ...


BrowserWorkerLauncher = Callable[..., Any]


class BrowserWorkerError(Exception):
    def __init__(self, status: int, code: str) -> None:
        super().__init__(code)
        self.status = status
        self.code = code


def _json_error(status: int, code: str) -> JSONResponse:
    headers = dict(_SAFE_HEADERS)
    if status == 401:
        headers["WWW-Authenticate"] = "Bearer"
    return JSONResponse({"code": code}, status_code=status, headers=headers)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field")
        result[key] = value
    return result


def _require_secret(value: str | None) -> SecretStr:
    if (
        not isinstance(value, str)
        or not 32 <= len(value) <= 4096
        or not value.isascii()
        or any(c.isspace() for c in value)
    ):
        raise ValueError("Browser worker service credential is unavailable or invalid")
    return SecretStr(value)


def _is_lower_uuid(value: str) -> str:
    if not isinstance(value, str) or _LOWER_UUID_RE.fullmatch(value) is None:
        raise ValueError("Canonical lowercase UUID is required")
    return value


def _floor_utc_ms(value: datetime) -> datetime:
    utc = value.astimezone(UTC)
    return utc.replace(microsecond=(utc.microsecond // 1000) * 1000)


def _ceil_utc_ms(value: datetime) -> datetime:
    utc = value.astimezone(UTC)
    rem = utc.microsecond % 1000
    base = utc.replace(microsecond=(utc.microsecond // 1000) * 1000)
    return base if rem == 0 else base + timedelta(milliseconds=1)


def _format_utc_ms(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _parse_utc_ms(value: str) -> datetime:
    checked = _validate_utc_millisecond_timestamp(value)
    return datetime.fromisoformat(f"{checked[:-1]}+00:00")


class BrowserWorkerReaderInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)

    site_id: str = Field(alias="siteId")
    camera_id: str = Field(alias="cameraId")
    lease_id: str = Field(alias="leaseId")
    reader_secret: SecretStr = Field(alias="readerSecret")

    @field_validator("site_id", "camera_id", "lease_id")
    @classmethod
    def check_uuid(cls, value: str) -> str:
        return _is_lower_uuid(value)

    @field_validator("reader_secret")
    @classmethod
    def check_reader_secret(cls, value: SecretStr) -> SecretStr:
        if _SECRET_RE.fullmatch(value.get_secret_value()) is None:
            raise ValueError("Invalid reader secret")
        return value


class BrowserWorkerGenerationInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)

    worker_generation_id: str = Field(alias="workerGenerationId")
    stream_session_id: str = Field(alias="streamSessionId")
    secret: SecretStr
    expires_at: str = Field(alias="expiresAt")

    @field_validator("worker_generation_id", "stream_session_id")
    @classmethod
    def check_uuid(cls, value: str) -> str:
        return _is_lower_uuid(value)

    @field_validator("secret")
    @classmethod
    def check_secret(cls, value: SecretStr) -> SecretStr:
        if _SECRET_RE.fullmatch(value.get_secret_value()) is None:
            raise ValueError("Invalid generation secret")
        return value

    @field_validator("expires_at")
    @classmethod
    def check_expires_at(cls, value: str) -> str:
        return _validate_utc_millisecond_timestamp(value)


class BrowserWorkerStartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)

    camera_external_id: str = Field(alias="cameraExternalId", min_length=1, max_length=128)
    reader: BrowserWorkerReaderInput
    generation: BrowserWorkerGenerationInput

    @field_validator("camera_external_id")
    @classmethod
    def check_external_id(cls, value: str) -> str:
        if not value.strip() or not value.isprintable():
            raise ValueError("Invalid cameraExternalId")
        return value


class BrowserWorkerStateReply(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    state: Literal["RUNNING", "STOPPED"]
    generation_id: str = Field(alias="generationId")


class _UnresolvedOwnerMarker(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    site_id: str = Field(alias="siteId")
    camera_id: str = Field(alias="cameraId")
    generation_id: str = Field(alias="generationId")
    preview_port: int = Field(alias="previewPort", ge=1, le=65535)

    @field_validator("site_id", "camera_id", "generation_id")
    @classmethod
    def check_uuid(cls, value: str) -> str:
        return _is_lower_uuid(value)


class _StoppedTombstone(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    site_id: str = Field(alias="siteId")
    camera_id: str = Field(alias="cameraId")
    generation_id: str = Field(alias="generationId")
    stopped_at: str = Field(alias="stoppedAt")
    retain_until: str = Field(alias="retainUntil")

    @field_validator("site_id", "camera_id", "generation_id")
    @classmethod
    def check_uuid(cls, value: str) -> str:
        return _is_lower_uuid(value)

    @field_validator("stopped_at", "retain_until")
    @classmethod
    def check_timestamp(cls, value: str) -> str:
        return _validate_utc_millisecond_timestamp(value)


class _StoppedTombstoneStore(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    schema_version: Literal["1.0.0"] = Field(alias="schemaVersion")
    tombstones: dict[str, _StoppedTombstone]


class _CameraAttribution(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    site_id: str = Field(alias="siteId")
    camera_id: str = Field(alias="cameraId")

    @field_validator("site_id", "camera_id")
    @classmethod
    def check_uuid(cls, value: str) -> str:
        return _is_lower_uuid(value)


class _CameraAttributionStore(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    schema_version: Literal["1.0.0"] = Field(alias="schemaVersion")
    cameras: dict[str, _CameraAttribution]


@dataclass(frozen=True, slots=True)
class _TombstoneRecord:
    site_id: str
    camera_id: str
    generation_id: str
    stopped_at: str
    retain_until: str
    retain_until_dt: datetime


class _BrowserWorkerSlot:
    def __init__(
        self,
        *,
        site_id: str,
        camera_id: str,
        camera_external_id: str,
        generation_id: str,
        lease_id: str,
        request_sha256: str,
        expires_at: datetime,
        preview_port: int,
        process: BrowserChildProcess,
        owner_file: Path,
        secret_files: tuple[Path, ...],
    ) -> None:
        self.site_id = site_id
        self.camera_id = camera_id
        self.camera_external_id = camera_external_id
        self.generation_id = generation_id
        self.lease_id = lease_id
        self.request_sha256 = request_sha256
        self.expires_at = expires_at
        self.preview_port = preview_port
        self.process = process
        self.owner_file = owner_file
        self.secret_files = secret_files
        self.stopping = False
        self.uncertain = False
        self.stop_task: asyncio.Task[bool] | None = None
        self.watchdog_task: asyncio.Task[None] | None = None
        self.ingest_active = False
        self.ingest_cancel_event = asyncio.Event()


def _ensure_private_directory(path: Path) -> Path:
    if not path.is_absolute() or str(path).startswith("\\\\"):
        raise BrowserWorkerError(500, "BROWSER_WORKER_STORAGE_UNAVAILABLE")
    try:
        for ancestor in reversed(path.parents):
            if ancestor.exists() and is_link_like(ancestor):
                raise BrowserWorkerError(500, "BROWSER_WORKER_STORAGE_UNAVAILABLE")
        if not path.exists():
            path.mkdir(mode=0o700)
        if is_link_like(path):
            raise BrowserWorkerError(500, "BROWSER_WORKER_STORAGE_UNAVAILABLE")
        resolved = path.resolve(strict=True)
        norm = (lambda p: str(p).lower()) if os.name == "nt" else str
        if norm(resolved) != norm(path) or not resolved.is_dir():
            raise BrowserWorkerError(500, "BROWSER_WORKER_STORAGE_UNAVAILABLE")
        if os.name != "nt":
            meta = resolved.lstat()
            if meta.st_mode & 0o077 or meta.st_uid != os.getuid():
                raise BrowserWorkerError(500, "BROWSER_WORKER_STORAGE_UNAVAILABLE")
        return resolved
    except (OSError, DatasetIntegrityError):
        raise BrowserWorkerError(500, "BROWSER_WORKER_STORAGE_UNAVAILABLE") from None


def _write_private_json_bytes(path: Path, raw: bytes) -> None:
    parent = _ensure_private_directory(path.parent)
    target = parent / path.name
    try:
        if os.path.lexists(target) and (is_link_like(target) or target.is_dir()):
            raise BrowserWorkerError(500, "BROWSER_WORKER_STORAGE_UNAVAILABLE")
    except (OSError, DatasetIntegrityError):
        raise BrowserWorkerError(500, "BROWSER_WORKER_STORAGE_UNAVAILABLE") from None
    tmp = parent / f".{target.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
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
        while written < len(raw):
            count = os.write(fd, raw[written:])
            if count <= 0:
                raise OSError("Incomplete private write")
            written += count
        os.fsync(fd)
        os.close(fd)
        fd = None
        if os.name != "nt":
            meta = tmp.lstat()
            if not stat.S_ISREG(meta.st_mode) or meta.st_mode & 0o077 or meta.st_uid != os.getuid():
                raise BrowserWorkerError(500, "BROWSER_WORKER_STORAGE_UNAVAILABLE")
        os.replace(tmp, target)
    except BrowserWorkerError:
        raise
    except OSError:
        raise BrowserWorkerError(500, "BROWSER_WORKER_STORAGE_UNAVAILABLE") from None
    finally:
        if fd is not None:
            with suppress(OSError):
                os.close(fd)
        if created:
            with suppress(OSError):
                tmp.unlink(missing_ok=True)


def _unlink_files(files: tuple[Path, ...]) -> None:
    for file in files:
        with suppress(OSError):
            if os.path.lexists(file) and not is_link_like(file) and not file.is_dir():
                file.unlink(missing_ok=True)


async def _default_launcher(*args: str, env: Mapping[str, str], cwd: Path) -> BrowserChildProcess:
    return await asyncio.create_subprocess_exec(
        *args,
        cwd=str(cwd),
        env={**env, "SMARTSITE_BROWSER_CHILD_DIAGNOSTICS": "1"},
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
        creationflags=int(getattr(subprocess, "CREATE_NO_WINDOW", 0)),
    )


class BrowserWorkerHostManager:
    """Own backend-assigned browser worker slots without DB access or PID adoption."""

    def __init__(
        self,
        *,
        profile: BrowserWorkerProfileView,
        host: HostManifest,
        environ: Mapping[str, str],
        has_active_physical_camera: Callable[[str], bool] | None = None,
        has_physical_binding_conflict: Callable[[str, str, str], bool] | None = None,
        launcher: BrowserWorkerLauncher | None = None,
        clock: Callable[[], datetime] | None = None,
        stop_timeout_seconds: float = 5.0,
        kill_timeout_seconds: float = 2.0,
    ) -> None:
        ports = tuple(profile.browser_worker_preview_ports)
        if (
            not 1 <= len(ports) <= MAX_BROWSER_WORKER_CAPACITY
            or len(set(ports)) != len(ports)
            or any(not 1 <= p <= 65535 for p in ports)
        ):
            raise ValueError("Invalid browserWorkerPreviewPorts pool configuration")
        lifetime = getattr(profile, "browser_worker_generation_max_lifetime_seconds", 300)
        if type(lifetime) is not int or not 300 <= lifetime <= 28_800:
            raise ValueError("Invalid browser worker generation lifetime budget")
        self._max_generation_ttl = timedelta(seconds=lifetime)
        self._site_id = str(profile.site_id).lower()
        normalized_scopes: set[tuple[str, str]] = set()
        for raw_site, raw_ext in host.scopes:
            if raw_site == "*":
                if raw_ext != "*":
                    raise ValueError("Global wildcard scope must be exactly ['*', '*']")
                normalized_scopes.add(GLOBAL_SITE_SCOPE)
            else:
                normalized_scopes.add((str(UUID(raw_site)).lower(), raw_ext))
        self._scopes = normalized_scopes
        self._global_site_scope = GLOBAL_SITE_SCOPE in self._scopes
        if not self._global_site_scope and (self._site_id, "*") not in self._scopes:
            raise ValueError("Browser worker host requires an explicit Site wildcard scope")

        backend_url = environ.get("SMARTSITE_AI_BACKEND_INGESTION_URL")
        backend_token = _require_secret(environ.get("SMARTSITE_AI_BACKEND_SERVICE_TOKEN"))
        BackendConfigurationClient(backend_url, backend_token, policy_v2=True)
        self._preview_token = _require_secret(environ.get("SMARTSITE_AI_PREVIEW_SERVICE_TOKEN"))
        assert backend_url is not None

        template = load_manifest_bytes(profile.runtime_manifest.read_bytes())
        if (
            len(template.cameras) != 1
            or not template.cameras[0].live
            or template.cameras[0].tracked_v17 is None
            or str(template.cameras[0].tracked_v17.site_id).lower() != self._site_id
        ):
            raise ValueError("Reviewed runtime template must bind one tracked LIVE camera")
        self._template_doc = template.model_dump(mode="json", by_alias=True)

        child_env: dict[str, str] = {}
        for key in _SAFE_CHILD_OS_ENV:
            if key in environ:
                child_env[key] = environ[key]
        child_env["SMARTSITE_AI_BACKEND_INGESTION_URL"] = backend_url
        child_env["SMARTSITE_AI_BACKEND_SERVICE_TOKEN"] = backend_token.get_secret_value()
        child_env["SMARTSITE_AI_PREVIEW_SERVICE_TOKEN"] = self._preview_token.get_secret_value()
        child_env["SMARTSITE_AI_HOST"] = "127.0.0.1"
        for optional in (
            "SMARTSITE_AI_REALTIME_DEVICE",
            "SMARTSITE_AI_TRACKED_FRAME_REQUEST_PROGRESS",
            "SMARTSITE_AI_TRACKED_FRAME_COMBINED_DELIVERY",
            "SMARTSITE_AI_TRACKED_FRAME_DETECT_AHEAD",
            "SMARTSITE_AI_PREVIEW_OBJECT_OVERLAY_V2",
            "SMARTSITE_AI_AUTO_FACE_JOB_DRAIN",
            "EVIDENCE_LOCAL_ROOT",
        ):
            if optional in environ:
                child_env[optional] = environ[optional]
        self._child_env = child_env
        self._working_dir = profile.runtime_manifest.resolve(strict=True).parent
        self._root = _ensure_private_directory(profile.state_directory / "browser-workers")
        self._preview_ports = ports
        self._has_physical = has_active_physical_camera or (lambda _cid: False)
        self._has_physical_binding_conflict = has_physical_binding_conflict or (
            lambda _sid, _cid, _ext: False
        )
        self._launcher = launcher or _default_launcher
        self._clock = clock or (lambda: datetime.now(UTC))
        self._stop_timeout = stop_timeout_seconds
        self._kill_timeout = kill_timeout_seconds
        self._lock = asyncio.Lock()
        self._slots: dict[str, _BrowserWorkerSlot] = {}
        self._unresolved_by_camera: dict[str, list[_UnresolvedOwnerMarker]] = {}
        self._unresolved_by_gen: dict[str, _UnresolvedOwnerMarker] = {}
        self._unresolved_ports: set[int] = set()
        self._tombstones_path = self._root / _TOMBSTONES_FILENAME
        self._stopped_tombstones: dict[str, _TombstoneRecord] = {}
        self._attributions_path = self._root / _ATTRIBUTIONS_FILENAME
        self._camera_sites: dict[str, str] = {}
        self._closed = False
        self._load_unresolved_and_scrub_secrets()

    @staticmethod
    def _read_private_json_doc(path: Path, max_bytes: int) -> object:
        if is_link_like(path) or not path.is_file():
            raise ValueError()
        norm = (lambda p: str(p).lower()) if os.name == "nt" else str
        if norm(path.resolve(strict=True)) != norm(path):
            raise ValueError()
        descriptor = os.open(
            path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        )
        with os.fdopen(descriptor, "rb") as handle:
            meta = os.fstat(handle.fileno())
            if (
                not stat.S_ISREG(meta.st_mode)
                or meta.st_size > max_bytes
                or meta.st_nlink != 1
                or (os.name != "nt" and (meta.st_mode & 0o077 or meta.st_uid != os.getuid()))
            ):
                raise ValueError()
            raw = handle.read(max_bytes + 1)
            if len(raw) > max_bytes:
                raise ValueError()
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)

    def _read_stopped_tombstones(self, path: Path) -> dict[str, _TombstoneRecord]:
        try:
            doc = self._read_private_json_doc(path, _MAX_TOMBSTONE_FILE_BYTES)
            store = _StoppedTombstoneStore.model_validate(doc)
            if len(store.tombstones) > MAX_STOPPED_TOMBSTONES:
                raise ValueError()
            now = self._clock()
            loaded: dict[str, _TombstoneRecord] = {}
            for key, entry in store.tombstones.items():
                if key != entry.generation_id:
                    raise ValueError()
                stopped_dt = _parse_utc_ms(entry.stopped_at)
                retain_dt = _parse_utc_ms(entry.retain_until)
                if retain_dt < stopped_dt:
                    raise ValueError()
                if retain_dt > now:
                    loaded[key] = _TombstoneRecord(
                        site_id=entry.site_id,
                        camera_id=entry.camera_id,
                        generation_id=entry.generation_id,
                        stopped_at=entry.stopped_at,
                        retain_until=entry.retain_until,
                        retain_until_dt=retain_dt,
                    )
            return loaded
        except (OSError, DatasetIntegrityError, ValueError, UnicodeDecodeError):
            raise ValueError(
                "Invalid browser worker stopped tombstones; operator reconciliation required"
            ) from None

    def _read_camera_attributions(self, path: Path) -> dict[str, str]:
        try:
            doc = self._read_private_json_doc(path, _MAX_ATTRIBUTION_FILE_BYTES)
            store = _CameraAttributionStore.model_validate(doc)
            if len(store.cameras) > MAX_CAMERA_ATTRIBUTIONS:
                raise ValueError()
            loaded: dict[str, str] = {}
            for key, entry in store.cameras.items():
                if key != entry.camera_id:
                    raise ValueError()
                loaded[entry.camera_id] = entry.site_id
            return loaded
        except (OSError, DatasetIntegrityError, ValueError, UnicodeDecodeError):
            raise ValueError(
                "Invalid browser worker camera attributions; operator reconciliation required"
            ) from None

    def _read_owner_marker(self, path: Path, *, expected_camera_id: str) -> _UnresolvedOwnerMarker:
        try:
            doc = self._read_private_json_doc(path, 4096)
            marker = _UnresolvedOwnerMarker.model_validate(doc)
            if (
                marker.camera_id != expected_camera_id
                or path.name != f"{marker.generation_id}-owner.json"
            ):
                raise ValueError()
            return marker
        except (OSError, DatasetIntegrityError, ValueError, UnicodeDecodeError):
            raise ValueError(
                "Invalid browser worker ownership marker; operator reconciliation required"
            ) from None

    def _load_unresolved_and_scrub_secrets(self) -> None:
        if not self._root.exists():
            return
        try:
            entries = list(self._root.iterdir())
        except OSError:
            raise ValueError(
                "Browser worker state directory is unavailable; operator reconciliation required"
            ) from None
        loaded_markers: list[_UnresolvedOwnerMarker] = []
        for entry in entries:
            if entry.name == _TOMBSTONES_FILENAME:
                self._stopped_tombstones = self._read_stopped_tombstones(entry)
                continue
            if entry.name == _ATTRIBUTIONS_FILENAME:
                self._camera_sites = self._read_camera_attributions(entry)
                continue
            if (
                _TOMBSTONES_TMP_RE.fullmatch(entry.name) is not None
                or _ATTRIBUTIONS_TMP_RE.fullmatch(entry.name) is not None
            ):
                with suppress(OSError, DatasetIntegrityError):
                    if not is_link_like(entry) and not entry.is_dir():
                        entry.unlink(missing_ok=True)
                continue
            try:
                if (
                    is_link_like(entry)
                    or not entry.is_dir()
                    or _LOWER_UUID_RE.fullmatch(entry.name) is None
                ):
                    raise ValueError()
                dir_items = list(entry.iterdir())
            except (OSError, DatasetIntegrityError, ValueError):
                raise ValueError(
                    "Invalid browser worker directory; operator reconciliation required"
                ) from None
            for item in dir_items:
                if item.name.endswith(("-generation.json", "-reader.json", "-manifest.json")):
                    _unlink_files((item,))
                elif item.name.endswith("-owner.json"):
                    loaded_markers.append(
                        self._read_owner_marker(item, expected_camera_id=entry.name)
                    )

        for marker in loaded_markers:
            if not self._site_allowed(marker.site_id):
                raise ValueError(
                    "Persisted browser worker ownership marker Site is not authorized; "
                    "operator reconciliation required"
                )
            if (
                marker.generation_id in self._unresolved_by_gen
                or marker.preview_port in self._unresolved_ports
            ):
                raise ValueError(
                    "Conflicting browser worker ownership markers; operator reconciliation required"
                )
            prior_site = self._camera_sites.get(marker.camera_id)
            if prior_site is not None and prior_site != marker.site_id:
                raise ValueError(
                    "Conflicting browser worker camera attribution; "
                    "operator reconciliation required"
                )
            self._camera_sites[marker.camera_id] = marker.site_id
            self._unresolved_by_gen[marker.generation_id] = marker
            self._unresolved_by_camera.setdefault(marker.camera_id, []).append(marker)
            self._unresolved_ports.add(marker.preview_port)

    def _persist_camera_attributions_locked(self, camera_sites: Mapping[str, str]) -> None:
        doc = {
            "schemaVersion": "1.0.0",
            "cameras": {
                cam_id: {"siteId": site_id, "cameraId": cam_id}
                for cam_id, site_id in sorted(camera_sites.items())
            },
        }
        raw = (json.dumps(doc, separators=(",", ":")) + "\n").encode("utf-8")
        if len(raw) > _MAX_ATTRIBUTION_FILE_BYTES:
            raise BrowserWorkerError(503, "BROWSER_WORKER_UNCONFIRMED")
        _write_private_json_bytes(self._attributions_path, raw)

    def _persist_tombstones_locked(self, tombstones: Mapping[str, _TombstoneRecord]) -> None:
        doc = {
            "schemaVersion": "1.0.0",
            "tombstones": {
                gid: {
                    "siteId": rec.site_id,
                    "cameraId": rec.camera_id,
                    "generationId": rec.generation_id,
                    "stoppedAt": rec.stopped_at,
                    "retainUntil": rec.retain_until,
                }
                for gid, rec in sorted(tombstones.items())
            },
        }
        raw = (json.dumps(doc, separators=(",", ":")) + "\n").encode("utf-8")
        if len(raw) > _MAX_TOMBSTONE_FILE_BYTES:
            raise BrowserWorkerError(503, "BROWSER_WORKER_UNCONFIRMED")
        _write_private_json_bytes(self._tombstones_path, raw)

    def _is_tombstoned_locked(self, generation_id: str) -> bool:
        record = self._stopped_tombstones.get(generation_id)
        if record is None:
            return False
        if record.retain_until_dt <= self._clock():
            del self._stopped_tombstones[generation_id]
            return False
        return True

    def _record_stopped_tombstone_locked(
        self,
        *,
        site_id: str,
        camera_id: str,
        generation_id: str,
        min_retain_until: datetime | None = None,
    ) -> None:
        now = self._clock()
        pruned = {
            gid: rec for gid, rec in self._stopped_tombstones.items() if rec.retain_until_dt > now
        }
        target_retain = now + self._max_generation_ttl
        if min_retain_until is not None and min_retain_until > target_retain:
            target_retain = min_retain_until
        target_retain = _ceil_utc_ms(target_retain)

        if generation_id in pruned:
            existing = pruned[generation_id]
            if existing.site_id != site_id or existing.camera_id != camera_id:
                raise BrowserWorkerError(409, "BROWSER_WORKER_CONFLICT")
            if existing.retain_until_dt >= target_retain:
                self._stopped_tombstones = pruned
                return
            pruned[generation_id] = _TombstoneRecord(
                site_id=existing.site_id,
                camera_id=existing.camera_id,
                generation_id=generation_id,
                stopped_at=existing.stopped_at,
                retain_until=_format_utc_ms(target_retain),
                retain_until_dt=target_retain,
            )
        else:
            if len(pruned) >= MAX_STOPPED_TOMBSTONES:
                raise BrowserWorkerError(503, "BROWSER_WORKER_UNCONFIRMED")
            stopped_dt = _floor_utc_ms(now)
            pruned[generation_id] = _TombstoneRecord(
                site_id=site_id,
                camera_id=camera_id,
                generation_id=generation_id,
                stopped_at=_format_utc_ms(stopped_dt),
                retain_until=_format_utc_ms(target_retain),
                retain_until_dt=target_retain,
            )

        try:
            self._persist_tombstones_locked(pruned)
        except BrowserWorkerError:
            raise BrowserWorkerError(503, "BROWSER_WORKER_UNCONFIRMED") from None
        self._stopped_tombstones = pruned

    def _site_allowed(self, site_id: str) -> bool:
        if _LOWER_UUID_RE.fullmatch(site_id) is None:
            return False
        if self._global_site_scope:
            return True
        return site_id == self._site_id and (site_id, "*") in self._scopes

    def _assert_scope(self, site_id: str) -> None:
        if not self._site_allowed(site_id):
            raise BrowserWorkerError(404, "BROWSER_WORKER_SCOPE_NOT_FOUND")

    def has_camera_site_conflict(
        self, site_id: str, camera_id: str, camera_external_id: str
    ) -> bool:
        prior_site = self._camera_sites.get(camera_id)
        if prior_site is not None and prior_site != site_id:
            return True
        for slot in self._slots.values():
            if slot.camera_id == camera_id and (
                slot.site_id != site_id or slot.camera_external_id != camera_external_id
            ):
                return True
            if slot.camera_external_id == camera_external_id and (
                slot.site_id != site_id or slot.camera_id != camera_id
            ):
                return True
        return any(
            marker.camera_id == camera_id and marker.site_id != site_id
            for marker in self._unresolved_by_gen.values()
        )

    def has_active_or_unresolved_camera(
        self, camera_id: str, camera_external_id: str | None = None
    ) -> bool:
        if camera_id in self._slots or camera_id in self._unresolved_by_camera:
            return True
        if camera_external_id is not None:
            return any(
                slot.camera_external_id == camera_external_id for slot in self._slots.values()
            )
        return False

    def _derive_manifest_bytes(
        self,
        *,
        site_id: str,
        camera_id: str,
        camera_external_id: str,
        outbox_path: Path,
        evidence_dir: Path,
        generation_file: Path,
    ) -> bytes:
        doc = json.loads(json.dumps(self._template_doc))
        camera = dict(doc["cameras"][0])
        tracked_v17 = dict(camera["trackedV17"])
        tracked_v17["siteId"] = site_id
        camera["trackedV17"] = tracked_v17
        camera["streamId"] = f"browser-{camera_id}"
        camera["cameraId"] = camera_id
        camera["cameraExternalId"] = camera_external_id
        camera["source"] = {"kind": "browser"}
        camera["live"] = True
        camera["assignedConfiguration"] = True
        camera["partitionedFrameDelivery"] = False
        camera["generationBoundEventDelivery"] = False
        camera["outbox"] = str(outbox_path)
        camera["evidenceDir"] = str(evidence_dir)
        camera["generationCredentialFile"] = str(generation_file)
        doc["cameras"] = [camera]
        validated = parse_manifest(doc)
        return (validated.model_dump_json(by_alias=True) + "\n").encode("utf-8")

    def _log_lifecycle(
        self,
        event: Literal["browser_worker_reaped_dead", "browser_worker_stop_initiated"],
        slot: _BrowserWorkerSlot,
        *,
        trigger: str,
    ) -> None:
        with suppress(Exception):
            rc = slot.process.returncode
            payload: dict[str, str | int | None] = {
                "event": event,
                "timestamp": _format_utc_ms(self._clock()),
                "cameraId": slot.camera_id,
                "generationId": slot.generation_id,
                "trigger": trigger,
                "returncode": rc if isinstance(rc, int) and not isinstance(rc, bool) else None,
            }
            _LOGGER.warning("%s", json.dumps(payload, separators=(",", ":")), extra=payload)

    def _reap_dead_locked(self) -> None:
        dead = [
            cam_id
            for cam_id, slot in self._slots.items()
            if not slot.stopping and not slot.uncertain and slot.process.returncode is not None
        ]
        for cam_id in dead:
            slot = self._slots[cam_id]
            self._log_lifecycle("browser_worker_reaped_dead", slot, trigger="reap_dead")
            slot.ingest_cancel_event.set()
            if slot.watchdog_task is not None and slot.watchdog_task is not asyncio.current_task():
                slot.watchdog_task.cancel()
            _unlink_files(slot.secret_files)
            try:
                self._record_stopped_tombstone_locked(
                    site_id=slot.site_id,
                    camera_id=slot.camera_id,
                    generation_id=slot.generation_id,
                    min_retain_until=slot.expires_at,
                )
            except BrowserWorkerError:
                slot.uncertain = True
                continue
            _unlink_files((slot.owner_file,))
            del self._slots[cam_id]

    async def _terminate_and_release(
        self, slot: _BrowserWorkerSlot, *, cancel_watchdog: bool
    ) -> bool:
        if cancel_watchdog and slot.watchdog_task is not None:
            current = asyncio.current_task()
            if slot.watchdog_task is not current and not slot.watchdog_task.done():
                slot.watchdog_task.cancel()
                with suppress(asyncio.CancelledError):
                    await slot.watchdog_task
        clean = False
        try:
            proc = slot.process
            if proc.returncode is None:
                with suppress(ProcessLookupError):
                    proc.terminate()
                try:
                    async with asyncio.timeout(self._stop_timeout):
                        await proc.wait()
                except TimeoutError:
                    with suppress(ProcessLookupError):
                        proc.kill()
                    try:
                        async with asyncio.timeout(self._kill_timeout):
                            await proc.wait()
                    except TimeoutError:
                        clean = False
            clean = proc.returncode is not None
        except Exception:
            clean = False
        async with self._lock:
            slot.stopping = False
            slot.stop_task = None
            if clean:
                _unlink_files(slot.secret_files)
                try:
                    self._record_stopped_tombstone_locked(
                        site_id=slot.site_id,
                        camera_id=slot.camera_id,
                        generation_id=slot.generation_id,
                        min_retain_until=slot.expires_at,
                    )
                except BrowserWorkerError:
                    slot.uncertain = True
                    return False
                _unlink_files((slot.owner_file,))
                if self._slots.get(slot.camera_id) is slot:
                    del self._slots[slot.camera_id]
                return True
            slot.uncertain = True
            return False

    async def _begin_stop(
        self, slot: _BrowserWorkerSlot, *, cancel_watchdog: bool, trigger: str
    ) -> asyncio.Task[bool]:
        slot.stopping = True
        slot.ingest_cancel_event.set()
        if slot.stop_task is None:
            self._log_lifecycle("browser_worker_stop_initiated", slot, trigger=trigger)
            slot.stop_task = asyncio.create_task(
                self._terminate_and_release(slot, cancel_watchdog=cancel_watchdog)
            )
        return slot.stop_task

    async def _watchdog(self, slot: _BrowserWorkerSlot) -> None:
        try:
            delay_seconds = max(0.0, (slot.expires_at - self._clock()).total_seconds())
            proc_wait = asyncio.create_task(slot.process.wait())
            try:
                done, _ = await asyncio.wait(
                    {proc_wait}, timeout=delay_seconds, return_when=asyncio.FIRST_COMPLETED
                )
                child_exited = proc_wait in done
                if not child_exited:
                    proc_wait.cancel()
                    with suppress(asyncio.CancelledError):
                        await proc_wait
            except asyncio.CancelledError:
                proc_wait.cancel()
                with suppress(asyncio.CancelledError):
                    await proc_wait
                raise
            stop_task: asyncio.Task[bool] | None = None
            async with self._lock:
                if self._slots.get(slot.camera_id) is not slot or slot.uncertain:
                    return
                if slot.stopping:
                    stop_task = slot.stop_task
                else:
                    trigger = (
                        "watchdog_child_exit" if child_exited else "watchdog_generation_expired"
                    )
                    stop_task = await self._begin_stop(slot, cancel_watchdog=False, trigger=trigger)
            if stop_task is not None:
                await stop_task
        except asyncio.CancelledError:
            raise

    def _assert_site_attribution_locked(
        self, site_id: str, camera_id: str, generation_id: str
    ) -> None:
        prior_site = self._camera_sites.get(camera_id)
        if prior_site is not None and prior_site != site_id:
            raise BrowserWorkerError(409, "BROWSER_WORKER_CONFLICT")
        existing = self._slots.get(camera_id)
        if existing is not None and existing.site_id != site_id:
            raise BrowserWorkerError(409, "BROWSER_WORKER_CONFLICT")
        marked = self._unresolved_by_gen.get(generation_id)
        if marked is not None and (marked.site_id != site_id or marked.camera_id != camera_id):
            raise BrowserWorkerError(409, "BROWSER_WORKER_CONFLICT")
        if any(m.site_id != site_id for m in self._unresolved_by_camera.get(camera_id, ())):
            raise BrowserWorkerError(409, "BROWSER_WORKER_CONFLICT")

    async def start(
        self, site_id: str, camera_id: str, generation_id: str, body: BrowserWorkerStartRequest
    ) -> BrowserWorkerStateReply:
        self._assert_scope(site_id)
        if (
            body.reader.site_id != site_id
            or body.reader.camera_id != camera_id
            or body.generation.worker_generation_id != generation_id
            or body.reader.lease_id != body.generation.stream_session_id
        ):
            raise BrowserWorkerError(400, "INVALID_BROWSER_WORKER_COMMAND")

        now = self._clock()
        expiry_dt = datetime.fromisoformat(f"{body.generation.expires_at[:-1]}+00:00")
        if expiry_dt <= now or expiry_dt > now + self._max_generation_ttl:
            raise BrowserWorkerError(400, "INVALID_BROWSER_WORKER_COMMAND")

        gen_payload: dict[str, Any] = {
            "schemaVersion": "1.0.0",
            "cameraId": camera_id,
            "workerGenerationId": body.generation.worker_generation_id,
            "streamSessionId": body.generation.stream_session_id,
            "secret": body.generation.secret.get_secret_value(),
            "expiresAt": body.generation.expires_at,
        }
        reader_payload: dict[str, Any] = {
            "siteId": body.reader.site_id,
            "cameraId": body.reader.camera_id,
            "leaseId": body.reader.lease_id,
            "readerSecret": body.reader.reader_secret.get_secret_value(),
        }
        try:
            WorkerGenerationCredential.model_validate(gen_payload).ensure_current(now)
            BrowserReaderAssignment.model_validate(reader_payload)
        except (ValueError, RuntimeError):
            raise BrowserWorkerError(400, "INVALID_BROWSER_WORKER_COMMAND") from None

        fingerprint = hashlib.sha256(
            json.dumps(
                {
                    "cameraExternalId": body.camera_external_id,
                    "reader": reader_payload,
                    "generation": gen_payload,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

        async with self._lock:
            self._reap_dead_locked()
            if self._closed:
                raise BrowserWorkerError(503, "BROWSER_WORKER_UNAVAILABLE")
            self._assert_site_attribution_locked(site_id, camera_id, generation_id)
            if self._has_physical_binding_conflict(site_id, camera_id, body.camera_external_id):
                raise BrowserWorkerError(409, "BROWSER_WORKER_CONFLICT")
            if generation_id in self._unresolved_by_gen or camera_id in self._unresolved_by_camera:
                raise BrowserWorkerError(503, "BROWSER_WORKER_UNCONFIRMED")
            if self._is_tombstoned_locked(generation_id):
                raise BrowserWorkerError(409, "BROWSER_WORKER_GENERATION_RETIRED")
            now = self._clock()
            expired_task: asyncio.Task[bool] | None = None
            existing = self._slots.get(camera_id)
            if (
                existing is not None
                and not existing.uncertain
                and (existing.stopping or now >= existing.expires_at)
            ):
                if existing.generation_id == generation_id:
                    if existing.stopping and existing.stop_task is not None:
                        raise BrowserWorkerError(409, "BROWSER_WORKER_CONFLICT")
                else:
                    expired_task = await self._begin_stop(
                        existing, cancel_watchdog=True, trigger="start_replace_expired"
                    )
            if expired_task is None:
                return await self._start_locked(
                    site_id=site_id,
                    camera_id=camera_id,
                    camera_external_id=body.camera_external_id,
                    generation_id=generation_id,
                    fingerprint=fingerprint,
                    expiry_dt=expiry_dt,
                    gen_payload=gen_payload,
                    reader_payload=reader_payload,
                )

        ok = await expired_task
        if not ok:
            raise BrowserWorkerError(409, "BROWSER_WORKER_CONFLICT")
        now_after = self._clock()
        if expiry_dt <= now_after or expiry_dt > now_after + self._max_generation_ttl:
            raise BrowserWorkerError(400, "INVALID_BROWSER_WORKER_COMMAND")
        async with self._lock:
            self._reap_dead_locked()
            return await self._start_locked(
                site_id=site_id,
                camera_id=camera_id,
                camera_external_id=body.camera_external_id,
                generation_id=generation_id,
                fingerprint=fingerprint,
                expiry_dt=expiry_dt,
                gen_payload=gen_payload,
                reader_payload=reader_payload,
            )

    async def _start_locked(
        self,
        *,
        site_id: str,
        camera_id: str,
        camera_external_id: str,
        generation_id: str,
        fingerprint: str,
        expiry_dt: datetime,
        gen_payload: Mapping[str, Any],
        reader_payload: Mapping[str, Any],
    ) -> BrowserWorkerStateReply:
        if self._closed:
            raise BrowserWorkerError(503, "BROWSER_WORKER_UNAVAILABLE")
        self._assert_site_attribution_locked(site_id, camera_id, generation_id)
        if self._has_physical_binding_conflict(site_id, camera_id, camera_external_id):
            raise BrowserWorkerError(409, "BROWSER_WORKER_CONFLICT")
        if generation_id in self._unresolved_by_gen or camera_id in self._unresolved_by_camera:
            raise BrowserWorkerError(503, "BROWSER_WORKER_UNCONFIRMED")
        if self._is_tombstoned_locked(generation_id):
            raise BrowserWorkerError(409, "BROWSER_WORKER_GENERATION_RETIRED")
        if self._has_physical(camera_id):
            raise BrowserWorkerError(409, "CAMERA_PHYSICAL_SOURCE_ACTIVE")

        existing = self._slots.get(camera_id)
        if existing is not None:
            if existing.generation_id == generation_id:
                if existing.uncertain:
                    raise BrowserWorkerError(503, "BROWSER_WORKER_STOP_UNCERTAIN")
                if (
                    existing.stopping
                    or existing.request_sha256 != fingerprint
                    or existing.process.returncode is not None
                ):
                    raise BrowserWorkerError(409, "BROWSER_WORKER_CONFLICT")
                return BrowserWorkerStateReply(state="RUNNING", generationId=generation_id)
            raise BrowserWorkerError(409, "BROWSER_WORKER_CONFLICT")

        if any(s.generation_id == generation_id for s in self._slots.values()):
            raise BrowserWorkerError(409, "BROWSER_WORKER_CONFLICT")
        if any(s.camera_external_id == camera_external_id for s in self._slots.values()):
            raise BrowserWorkerError(409, "BROWSER_WORKER_CONFLICT")

        used_ports = {s.preview_port for s in self._slots.values()} | self._unresolved_ports
        available_port = next((p for p in self._preview_ports if p not in used_ports), None)
        total_slots = len(self._slots) + len(self._unresolved_by_gen)
        if available_port is None or total_slots >= len(self._preview_ports):
            raise BrowserWorkerError(503, "BROWSER_WORKER_CAPACITY_EXCEEDED")
        if (
            camera_id not in self._camera_sites
            and len(self._camera_sites) >= MAX_CAMERA_ATTRIBUTIONS
        ):
            raise BrowserWorkerError(503, "BROWSER_WORKER_CAPACITY_EXCEEDED")

        cam_dir = _ensure_private_directory(self._root / camera_id)
        evidence_dir = _ensure_private_directory(cam_dir / "evidence")
        outbox_path = cam_dir / "outbox.sqlite"
        generation_file = cam_dir / f"{generation_id}-generation.json"
        reader_file = cam_dir / f"{generation_id}-reader.json"
        manifest_file = cam_dir / f"{generation_id}-manifest.json"
        owner_file = cam_dir / f"{generation_id}-owner.json"
        secret_files = (generation_file, reader_file, manifest_file)

        manifest_bytes = self._derive_manifest_bytes(
            site_id=site_id,
            camera_id=camera_id,
            camera_external_id=camera_external_id,
            outbox_path=outbox_path,
            evidence_dir=evidence_dir,
            generation_file=generation_file,
        )
        owner_bytes = (
            json.dumps(
                {
                    "siteId": site_id,
                    "cameraId": camera_id,
                    "generationId": generation_id,
                    "previewPort": available_port,
                },
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
        gen_bytes = (json.dumps(gen_payload, separators=(",", ":")) + "\n").encode("utf-8")
        reader_bytes = (json.dumps(reader_payload, separators=(",", ":")) + "\n").encode("utf-8")

        added_attribution = False
        prior_sites = dict(self._camera_sites)
        launch_attempted = False
        confirmed_exited = False
        try:
            if camera_id not in self._camera_sites:
                next_sites = {**self._camera_sites, camera_id: site_id}
                self._persist_camera_attributions_locked(next_sites)
                self._camera_sites = next_sites
                added_attribution = True
            _write_private_json_bytes(owner_file, owner_bytes)
            _write_private_json_bytes(manifest_file, manifest_bytes)
            _write_private_json_bytes(generation_file, gen_bytes)
            _write_private_json_bytes(reader_file, reader_bytes)
            cmd = (
                sys.executable,
                "-I",
                "-B",
                *BROWSER_RUNTIME_TARGET,
                "--manifest",
                str(manifest_file),
                "--generation-credential-file",
                str(generation_file),
                "--browser-reader-assignment-file",
                str(reader_file),
                "--expected-camera-id",
                camera_id,
                "--expected-outbox",
                str(outbox_path),
                "--preview-port",
                str(available_port),
            )
            launch_attempted = True
            proc = await self._launcher(*cmd, env=self._child_env, cwd=self._working_dir)
            if proc.returncode is not None:
                confirmed_exited = True
                raise RuntimeError("Browser worker exited on startup")
        except BaseException as exc:
            if launch_attempted and not confirmed_exited:
                # A cancelled or throwing launcher may leave an unknown child process alive:
                # scrub plaintext secrets while retaining the durable owner marker and RAM fence.
                _unlink_files(secret_files)
                marker = _UnresolvedOwnerMarker(
                    siteId=site_id,
                    cameraId=camera_id,
                    generationId=generation_id,
                    previewPort=available_port,
                )
                self._unresolved_by_gen[generation_id] = marker
                self._unresolved_by_camera.setdefault(camera_id, []).append(marker)
                self._unresolved_ports.add(available_port)
            else:
                _unlink_files((owner_file, *secret_files))
                if added_attribution:
                    self._camera_sites = prior_sites
                    with suppress(BrowserWorkerError):
                        self._persist_camera_attributions_locked(prior_sites)
            if isinstance(exc, Exception):
                raise BrowserWorkerError(500, "BROWSER_WORKER_START_FAILED") from None
            raise

        slot = _BrowserWorkerSlot(
            site_id=site_id,
            camera_id=camera_id,
            camera_external_id=camera_external_id,
            generation_id=generation_id,
            lease_id=str(reader_payload["leaseId"]),
            request_sha256=fingerprint,
            expires_at=expiry_dt,
            preview_port=available_port,
            process=proc,
            owner_file=owner_file,
            secret_files=secret_files,
        )
        slot.watchdog_task = asyncio.create_task(self._watchdog(slot))
        self._slots[camera_id] = slot
        return BrowserWorkerStateReply(state="RUNNING", generationId=generation_id)

    async def stop(
        self, site_id: str, camera_id: str, generation_id: str
    ) -> BrowserWorkerStateReply:
        self._assert_scope(site_id)
        async with self._lock:
            if self._closed:
                raise BrowserWorkerError(503, "BROWSER_WORKER_UNAVAILABLE")
            self._reap_dead_locked()
            self._assert_site_attribution_locked(site_id, camera_id, generation_id)
            if generation_id in self._unresolved_by_gen:
                raise BrowserWorkerError(503, "BROWSER_WORKER_UNCONFIRMED")
            if any(
                s.generation_id == generation_id
                and (s.camera_id != camera_id or s.site_id != site_id)
                for s in self._slots.values()
            ):
                raise BrowserWorkerError(409, "BROWSER_WORKER_CONFLICT")
            slot = self._slots.get(camera_id)
            if slot is None or slot.generation_id != generation_id:
                self._record_stopped_tombstone_locked(
                    site_id=site_id, camera_id=camera_id, generation_id=generation_id
                )
                return BrowserWorkerStateReply(state="STOPPED", generationId=generation_id)
            if slot.uncertain:
                raise BrowserWorkerError(503, "BROWSER_WORKER_UNCONFIRMED")
            task = await self._begin_stop(slot, cancel_watchdog=True, trigger="explicit_stop")
        ok = await task
        if not ok:
            raise BrowserWorkerError(503, "BROWSER_WORKER_UNCONFIRMED")
        return BrowserWorkerStateReply(state="STOPPED", generationId=generation_id)

    async def status(
        self, site_id: str, camera_id: str, generation_id: str
    ) -> BrowserWorkerStateReply:
        self._assert_scope(site_id)
        stop_task: asyncio.Task[bool] | None = None
        async with self._lock:
            if self._closed:
                raise BrowserWorkerError(503, "BROWSER_WORKER_UNAVAILABLE")
            self._reap_dead_locked()
            self._assert_site_attribution_locked(site_id, camera_id, generation_id)
            if generation_id in self._unresolved_by_gen:
                raise BrowserWorkerError(503, "BROWSER_WORKER_UNCONFIRMED")
            if any(
                s.generation_id == generation_id
                and (s.camera_id != camera_id or s.site_id != site_id)
                for s in self._slots.values()
            ):
                raise BrowserWorkerError(409, "BROWSER_WORKER_CONFLICT")
            tombstone = self._stopped_tombstones.get(generation_id)
            if (
                tombstone is not None
                and tombstone.retain_until_dt > self._clock()
                and (tombstone.camera_id != camera_id or tombstone.site_id != site_id)
            ):
                raise BrowserWorkerError(409, "BROWSER_WORKER_CONFLICT")
            slot = self._slots.get(camera_id)
            if slot is None or slot.generation_id != generation_id:
                return BrowserWorkerStateReply(state="STOPPED", generationId=generation_id)
            if slot.uncertain:
                raise BrowserWorkerError(503, "BROWSER_WORKER_UNCONFIRMED")
            if slot.stopping:
                stop_task = slot.stop_task
            elif (
                exited := slot.process.returncode is not None
            ) or self._clock() >= slot.expires_at:
                trigger = "status_child_exit" if exited else "status_generation_expired"
                stop_task = await self._begin_stop(slot, cancel_watchdog=True, trigger=trigger)
            else:
                return BrowserWorkerStateReply(state="RUNNING", generationId=generation_id)
        if stop_task is None or not await stop_task:
            raise BrowserWorkerError(503, "BROWSER_WORKER_UNCONFIRMED")
        return BrowserWorkerStateReply(state="STOPPED", generationId=generation_id)

    def active_preview_slot(self, camera_external_id: str) -> tuple[str, str, int] | None:
        if self._closed:
            return None
        now = self._clock()
        for slot in self._slots.values():
            if (
                slot.camera_external_id == camera_external_id
                and not slot.stopping
                and not slot.uncertain
                and slot.process.returncode is None
                and now < slot.expires_at
            ):
                return slot.camera_id, slot.generation_id, slot.preview_port
        return None

    def active_ingest_slot(
        self,
        *,
        camera_id: str,
        camera_external_id: str,
        generation_id: str,
        lease_id: str,
    ) -> _BrowserWorkerSlot | None:
        if self._closed:
            return None
        slot = self._slots.get(camera_id)
        if (
            slot is None
            or slot.camera_external_id != camera_external_id
            or slot.generation_id != generation_id
            or slot.lease_id != lease_id
            or slot.stopping
            or slot.uncertain
            or slot.process.returncode is not None
            or self._clock() >= slot.expires_at
        ):
            return None
        return slot

    async def close(self) -> None:
        uncertain_present = False
        async with self._lock:
            self._closed = True
            tasks: list[asyncio.Task[bool]] = []
            for slot in list(self._slots.values()):
                if slot.uncertain:
                    uncertain_present = True
                    continue
                tasks.append(
                    await self._begin_stop(slot, cancel_watchdog=True, trigger="manager_close")
                )
        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    raise result
                if result is not True:
                    uncertain_present = True
        if uncertain_present:
            raise BrowserWorkerError(503, "BROWSER_WORKER_UNCONFIRMED")


def parse_realtime_media_query(
    operation: str, request: Request, *, allow_overlay_v2: bool = False
) -> tuple[str, dict[str, str]] | None:
    """Validate realtime media proxy query parameters fail-closed."""
    if operation not in BROWSER_MEDIA_OPERATIONS:
        return None
    camera: str | None = None
    metadata_version: str | None = None
    seen_keys: set[str] = set()
    allowed_versions = ("1", "2") if allow_overlay_v2 else ("1",)
    for key, value in request.query_params.multi_items():
        if key in seen_keys:
            return None
        seen_keys.add(key)
        if key == "cameraExternalId":
            if not value:
                return None
            camera = value
        elif key == "metadataVersion":
            if operation != "video-stream" or value not in allowed_versions:
                return None
            metadata_version = value
        else:
            return None
    if camera is None:
        return None
    params = {"cameraExternalId": camera}
    if metadata_version is not None:
        params["metadataVersion"] = metadata_version
    return camera, params


_MEDIA_PROXY_CLOSE_TIMEOUT_SECONDS = 5.0


def _log_media_proxy_disconnect(
    *,
    camera_id: str,
    generation_id: str,
    operation: str,
    error_type: str,
) -> None:
    """Emit a sanitized structured warning when an active media stream disconnects."""
    with suppress(Exception):
        payload: dict[str, str] = {
            "event": "browser_media_proxy_upstream_disconnected",
            "timestamp": _format_utc_ms(datetime.now(UTC)),
            "cameraId": camera_id,
            "generationId": generation_id,
            "operation": operation,
            "errorType": error_type,
        }
        _LOGGER.warning("%s", json.dumps(payload, separators=(",", ":")), extra=payload)


async def _close_media_proxy_resources(
    upstream: httpx.Response,
    client: httpx.AsyncClient,
) -> None:
    """Drain upstream and HTTP client closes despite AnyIO or raw asyncio task cancellation.

    Imports `anyio` directly (already locked via FastAPI/Starlette; no dependency change) to
    shield against AnyIO CancelScope cancellation while awaiting a single owned cleanup Task
    under `asyncio.shield` against repeated raw `Task.cancel()` calls. Per-resource
    `asyncio.wait_for` bounds are cooperative async timeouts, not native blocking preemption.
    """
    timeout = _MEDIA_PROXY_CLOSE_TIMEOUT_SECONDS

    async def _drain() -> None:
        try:
            with suppress(TimeoutError):
                await asyncio.wait_for(upstream.aclose(), timeout=timeout)
        finally:
            with suppress(TimeoutError):
                await asyncio.wait_for(client.aclose(), timeout=timeout)

    cleanup = asyncio.create_task(_drain())
    interrupted = False
    try:
        with anyio.CancelScope(shield=True):
            while True:
                try:
                    await asyncio.shield(cleanup)
                    break
                except asyncio.CancelledError:
                    if cleanup.cancelled():
                        raise
                    interrupted = True
    finally:
        if cleanup.done():
            if not cleanup.cancelled():
                cleanup.exception()
        else:
            cleanup.cancel()
    if interrupted:
        raise asyncio.CancelledError


async def proxy_browser_media(
    manager: BrowserWorkerHostManager,
    preview_token: SecretStr,
    request: Request,
    operation: str,
    *,
    allow_overlay_v2: bool = False,
) -> Response | None:
    """Proxy analyzed/raw realtime media to an active owned browser worker port."""
    if operation not in BROWSER_MEDIA_OPERATIONS:
        return _json_error(400, "INVALID_CAMERA_BINDING")
    parsed = parse_realtime_media_query(operation, request, allow_overlay_v2=allow_overlay_v2)
    if parsed is None:
        return _json_error(400, "INVALID_PREVIEW_QUERY")
    external, upstream_params = parsed
    active = manager.active_preview_slot(external)
    if active is None:
        return None
    camera_id, generation_id, preview_port = active
    bindings = request.headers.getlist("x-smartsite-camera-id")
    if bindings and (len(bindings) != 1 or bindings[0] != camera_id):
        return _json_error(400, "INVALID_CAMERA_BINDING")

    url = urlsplit(f"http://127.0.0.1:{preview_port}/v1/realtime/{operation}").geturl()
    client = httpx.AsyncClient(timeout=15, follow_redirects=False, trust_env=False)
    try:
        upstream = await client.send(
            client.build_request(
                "GET",
                url,
                params=upstream_params,
                headers={"Authorization": "Bearer " + preview_token.get_secret_value()},
            ),
            stream=True,
        )
    except (httpx.HTTPError, TimeoutError):
        await client.aclose()
        return _json_error(503, "SOURCE_UNAVAILABLE")

    if upstream.status_code != 200:
        status = upstream.status_code if upstream.status_code in {404, 429, 503} else 503
        await upstream.aclose()
        await client.aclose()
        return _json_error(status, "SOURCE_UNAVAILABLE")

    if upstream.headers.get("X-SmartSite-Worker-Generation") != generation_id:
        await upstream.aclose()
        await client.aclose()
        return _json_error(503, "SOURCE_UNAVAILABLE")

    async def chunks() -> AsyncIterator[bytes]:
        try:
            async for chunk in upstream.aiter_bytes():
                yield chunk
        except (httpx.TransportError, TimeoutError) as exc:
            _log_media_proxy_disconnect(
                camera_id=camera_id,
                generation_id=generation_id,
                operation=operation,
                error_type=type(exc).__name__,
            )
            return
        finally:
            await _close_media_proxy_resources(upstream, client)

    forwarded_headers = {
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
    }
    for key, value in upstream.headers.items():
        lower = key.lower()
        if lower == "content-type":
            forwarded_headers["Content-Type"] = value
        elif lower == "cache-control":
            forwarded_headers["Cache-Control"] = value
        elif lower == "x-smartsite-worker-generation":
            forwarded_headers["X-SmartSite-Worker-Generation"] = value
        elif lower == "x-accel-buffering" and value.strip().lower() == "no":
            forwarded_headers["X-Accel-Buffering"] = "no"
    return StreamingResponse(chunks(), status_code=200, headers=forwarded_headers)


def _single_ws_header(websocket: WebSocket, name: str) -> str | None:
    values = websocket.headers.getlist(name)
    if len(values) != 1:
        return None
    return values[0]


async def proxy_browser_ingest(
    manager: BrowserWorkerHostManager,
    preview_token: SecretStr,
    websocket: WebSocket,
) -> None:
    """Bidirectional authenticated WSS relay between Backend and assigned child worker."""
    expected_auth = ("Bearer " + preview_token.get_secret_value()).encode("ascii")
    auth = _single_ws_header(websocket, "authorization")
    if auth is None or not secrets.compare_digest(auth.encode("utf-8"), expected_auth):
        await websocket.close(code=1008)
        return

    parsed_headers = extract_browser_ingest_headers(websocket)
    if parsed_headers is None:
        await websocket.close(code=1008)
        return
    camera_id, generation_id, lease_id, external = parsed_headers

    slot = manager.active_ingest_slot(
        camera_id=camera_id,
        camera_external_id=external,
        generation_id=generation_id,
        lease_id=lease_id,
    )
    if slot is None or slot.ingest_active:
        await websocket.close(code=1008)
        return

    def _slot_is_live() -> bool:
        return (
            manager.active_ingest_slot(
                camera_id=camera_id,
                camera_external_id=external,
                generation_id=generation_id,
                lease_id=lease_id,
            )
            is slot
        )

    slot.ingest_active = True
    upstream: Any | None = None
    accepted = False
    close_code: int | None = None
    error_code: str | None = None
    try:
        upstream_uri = f"ws://127.0.0.1:{slot.preview_port}/v1/realtime/browser-ingest"
        try:
            upstream = await websockets.connect(
                upstream_uri,
                additional_headers={
                    "Authorization": "Bearer " + preview_token.get_secret_value(),
                    "X-SmartSite-Camera-Id": camera_id,
                    "X-SmartSite-Worker-Generation": generation_id,
                    "X-SmartSite-Browser-Lease-Id": lease_id,
                    "X-SmartSite-Camera-External-Id": external,
                },
                proxy=None,
                compression=None,
                max_size=BROWSER_PUSH_MAX_ENVELOPE_BYTES,
                max_queue=2,
                open_timeout=3,
                close_timeout=1,
            )
        except (InvalidStatus, WebSocketException, OSError, TimeoutError):
            await websocket.close(code=1008)
            return

        upstream_headers = getattr(getattr(upstream, "response", None), "headers", None)
        if (
            upstream_headers is None
            or upstream_headers.get("x-smartsite-worker-generation") != generation_id
            or not _slot_is_live()
        ):
            await websocket.close(code=1008)
            return

        await websocket.accept(
            headers=[(b"x-smartsite-worker-generation", generation_id.encode("ascii"))]
        )
        accepted = True

        async def _client_to_child() -> None:
            nonlocal close_code, error_code
            while True:
                # Live fail-closed authority check before every frame (zero timer cache).
                if not _slot_is_live():
                    error_code = "GENERATION_REVOKED"
                    close_code = 1008
                    return
                try:
                    message = await websocket.receive()
                except WebSocketDisconnect:
                    return
                if message.get("type") == "websocket.disconnect":
                    return
                if not _slot_is_live():
                    error_code = "GENERATION_REVOKED"
                    close_code = 1008
                    return
                raw_bytes = message.get("bytes")
                if raw_bytes is None or message.get("text") is not None:
                    error_code = "UNSUPPORTED_FRAME_TYPE"
                    close_code = 1008
                    return
                if len(raw_bytes) == 0:
                    error_code = "INVALID_FRAME"
                    close_code = 1008
                    return
                if len(raw_bytes) > BROWSER_PUSH_MAX_ENVELOPE_BYTES:
                    error_code = "FRAME_TOO_LARGE"
                    close_code = 1009
                    return
                try:
                    await upstream.send(raw_bytes)
                except (ConnectionClosed, WebSocketException, OSError):
                    return

        async def _child_to_client() -> None:
            nonlocal close_code, error_code
            try:
                async for msg in upstream:
                    if not isinstance(msg, str) or len(msg.encode("utf-8")) > 4_096:
                        error_code = "INVALID_FRAME"
                        close_code = 1008
                        return
                    if not _slot_is_live():
                        error_code = "GENERATION_REVOKED"
                        close_code = 1008
                        return
                    await websocket.send_text(msg)
            except (ConnectionClosed, WebSocketException, WebSocketDisconnect, OSError):
                pass
            child_code = getattr(upstream, "close_code", None)
            if close_code is None:
                close_code = child_code if isinstance(child_code, int) else 1008

        client_task = asyncio.create_task(_client_to_child())
        child_task = asyncio.create_task(_child_to_client())
        cancel_task = asyncio.create_task(slot.ingest_cancel_event.wait())
        try:
            done, _ = await asyncio.wait(
                (client_task, child_task, cancel_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel_task in done:
                error_code = "GENERATION_REVOKED"
                close_code = 1008
            elif client_task in done and child_task not in done and error_code is None:
                # Allow child_task a tiny window to flush any error JSON sent right before close.
                with suppress(TimeoutError):
                    await asyncio.wait_for(asyncio.shield(child_task), timeout=0.1)
        finally:
            for task in (client_task, child_task, cancel_task):
                if not task.done():
                    task.cancel()
            with suppress(Exception):
                await asyncio.gather(client_task, child_task, cancel_task, return_exceptions=True)
    finally:
        if upstream is not None:
            with suppress(Exception):
                await upstream.close(code=close_code or 1000)
        slot.ingest_active = False
        if accepted:
            if error_code is not None:
                with suppress(Exception):
                    await websocket.send_text(format_browser_ingest_error(error_code))
            if close_code is not None:
                with suppress(Exception):
                    await websocket.close(code=close_code)


async def _read_bounded_json(request: Request) -> object:
    content_types = request.headers.getlist("content-type")
    if len(content_types) != 1 or content_types[0].split(";", 1)[0].strip() != "application/json":
        raise BrowserWorkerError(400, "INVALID_BROWSER_WORKER_COMMAND")
    raw = bytearray()
    try:
        async with asyncio.timeout(3):
            async for chunk in request.stream():
                raw.extend(chunk)
                if len(raw) > _MAX_REQUEST_BYTES:
                    raise BrowserWorkerError(413, "BROWSER_WORKER_REQUEST_TOO_LARGE")
    except TimeoutError:
        raise BrowserWorkerError(408, "BROWSER_WORKER_BODY_TIMEOUT") from None
    try:
        return json.loads(bytes(raw), object_pairs_hook=_unique_object)
    except (ValueError, UnicodeDecodeError):
        raise BrowserWorkerError(400, "INVALID_BROWSER_WORKER_COMMAND") from None


def browser_worker_router(
    manager: BrowserWorkerHostManager,
    service_token: SecretStr,
    *,
    preview_token: SecretStr | None = None,
    include_media_route: bool = False,
    allow_overlay_v2: bool = False,
) -> APIRouter:
    token = _require_secret(service_token.get_secret_value()).get_secret_value()
    expected = ("Bearer " + token).encode("ascii")
    checked_preview = (
        _require_secret(preview_token.get_secret_value()) if preview_token is not None else None
    )
    router = APIRouter()

    def authorize_control(
        request: Request, site_id: str, camera_id: str, generation_id: str
    ) -> None:
        auth = request.headers.getlist("authorization")
        if len(auth) != 1 or not secrets.compare_digest(auth[0].encode("utf-8"), expected):
            raise BrowserWorkerError(401, "UNAUTHENTICATED")
        if request.query_params:
            raise BrowserWorkerError(400, "INVALID_BROWSER_WORKER_REQUEST")
        cam_headers = request.headers.getlist("x-smartsite-camera-id")
        if len(cam_headers) != 1 or _LOWER_UUID_RE.fullmatch(cam_headers[0]) is None:
            raise BrowserWorkerError(400, "INVALID_CAMERA_BINDING")
        for path_id in (site_id, camera_id, generation_id):
            if _LOWER_UUID_RE.fullmatch(path_id) is None:
                raise BrowserWorkerError(400, "INVALID_BROWSER_WORKER_REQUEST")
        if cam_headers[0] != camera_id:
            raise BrowserWorkerError(400, "INVALID_CAMERA_BINDING")

    @router.post(
        "/v1/browser-workers/{site_id}/{camera_id}/{generation_id}/start",
        include_in_schema=False,
    )
    async def start_worker(
        request: Request, site_id: str, camera_id: str, generation_id: str
    ) -> JSONResponse:
        try:
            authorize_control(request, site_id, camera_id, generation_id)
            raw_json = await _read_bounded_json(request)
            try:
                body = BrowserWorkerStartRequest.model_validate(raw_json)
            except ValidationError:
                raise BrowserWorkerError(400, "INVALID_BROWSER_WORKER_COMMAND") from None
            reply = await manager.start(site_id, camera_id, generation_id, body)
            return JSONResponse(
                reply.model_dump(by_alias=True), status_code=200, headers=_SAFE_HEADERS
            )
        except BrowserWorkerError as exc:
            return _json_error(exc.status, exc.code)
        except Exception:
            return _json_error(500, "BROWSER_WORKER_START_FAILED")

    @router.post(
        "/v1/browser-workers/{site_id}/{camera_id}/{generation_id}/stop",
        include_in_schema=False,
    )
    async def stop_worker(
        request: Request, site_id: str, camera_id: str, generation_id: str
    ) -> JSONResponse:
        try:
            authorize_control(request, site_id, camera_id, generation_id)
            raw_json = await _read_bounded_json(request)
            if not isinstance(raw_json, dict) or len(raw_json) != 0:
                raise BrowserWorkerError(400, "INVALID_BROWSER_WORKER_COMMAND")
            reply = await manager.stop(site_id, camera_id, generation_id)
            return JSONResponse(
                reply.model_dump(by_alias=True), status_code=200, headers=_SAFE_HEADERS
            )
        except BrowserWorkerError as exc:
            return _json_error(exc.status, exc.code)
        except Exception:
            return _json_error(503, "BROWSER_WORKER_STOP_UNCERTAIN")

    @router.get(
        "/v1/browser-workers/{site_id}/{camera_id}/{generation_id}/status",
        include_in_schema=False,
    )
    async def status_worker(
        request: Request, site_id: str, camera_id: str, generation_id: str
    ) -> JSONResponse:
        try:
            authorize_control(request, site_id, camera_id, generation_id)
            content_length = request.headers.get("content-length")
            if content_length is not None and content_length != "0":
                raise BrowserWorkerError(400, "INVALID_BROWSER_WORKER_REQUEST")
            reply = await manager.status(site_id, camera_id, generation_id)
            return JSONResponse(
                reply.model_dump(by_alias=True), status_code=200, headers=_SAFE_HEADERS
            )
        except BrowserWorkerError as exc:
            return _json_error(exc.status, exc.code)
        except Exception:
            return _json_error(503, "BROWSER_WORKER_UNAVAILABLE")

    if include_media_route:
        if checked_preview is None:
            raise ValueError("Preview service token is required for browser media proxy")
        expected_preview = ("Bearer " + checked_preview.get_secret_value()).encode("ascii")

        @router.get("/v1/realtime/{operation:path}", include_in_schema=False)
        async def media_proxy(request: Request, operation: str) -> Response:
            auth = request.headers.getlist("authorization")
            if len(auth) != 1 or not secrets.compare_digest(
                auth[0].encode("utf-8"), expected_preview
            ):
                return _json_error(401, "UNAUTHENTICATED")
            proxied = await proxy_browser_media(
                manager,
                checked_preview,
                request,
                operation,
                allow_overlay_v2=allow_overlay_v2,
            )
            if proxied is None:
                return _json_error(404, "SOURCE_SCOPE_NOT_FOUND")
            return proxied

        @router.websocket("/v1/realtime/browser-ingest")
        async def browser_ingest_proxy(websocket: WebSocket) -> None:
            await proxy_browser_ingest(manager, checked_preview, websocket)

    return router
