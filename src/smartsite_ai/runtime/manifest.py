"""Strict manifest for a bounded multi-camera MF05/MF06 runtime."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from smartsite_ai.inference.ppe_profiles import (
    GOGGLES_SUPPLEMENT_PROFILES,
    MASK_SUPPLEMENT_PROFILES,
    SUPPLEMENTAL_PPE_PROFILES,
    ExperimentalPpeProfile,
    GogglesSupplementProfile,
    MaskSupplementProfile,
    PresentOnlyObjectProfile,
    SupplementalPpeProfile,
)
from smartsite_ai.ingestion.config import (
    _DEVICE_INDEX_RE,
    StreamConfig,
    _is_absolute_video_path,
)
from smartsite_ai.training.dataset_integrity import is_link_like

_ENV_NAME_RE = re.compile(r"^SMARTSITE_AI_[A-Z0-9_]{1,80}$")
_STREAM_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_SAFE_MESSAGES = frozenset(
    {
        "manifest schema version is unsupported",
        "manifest must contain 1 to 3 cameras",
        "duplicate stream id",
        "duplicate camera id",
        "duplicate camera external id",
        "duplicate outbox path",
        "duplicate evidence directory",
        "duplicate camera source",
        "duplicate camera source reference",
        "camera source credentials belong in an environment reference",
        "camera source environment name is invalid",
        "camera runtime manifest is invalid",
    }
)


class CameraRuntimeError(RuntimeError):
    """Operator-facing manifest or runtime failure whose text is safe to print."""


class _StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        populate_by_name=True,
        hide_input_in_errors=True,
    )


class PathCameraSource(_StrictModel):
    kind: Literal["path"]
    path: str = Field(min_length=1, max_length=1024)


class EnvCameraSource(_StrictModel):
    kind: Literal["env"]
    name: str = Field(min_length=1, max_length=96)


class BrowserCameraSource(_StrictModel):
    kind: Literal["browser"]


CameraSource = Annotated[
    PathCameraSource | EnvCameraSource | BrowserCameraSource, Field(discriminator="kind")
]


class TrackedV17Manifest(_StrictModel):
    site_id: UUID = Field(alias="siteId")
    profile_sha256: str = Field(alias="profileSha256", pattern=r"^[0-9a-f]{64}$")
    pending_seconds: float = Field(alias="pendingSeconds", gt=0, le=300, strict=True)
    predecessor_wait_seconds: float = Field(
        alias="predecessorWaitSeconds", gt=0, le=60, strict=True
    )
    max_pending: int = Field(alias="maxPending", strict=True, ge=1, le=1024)
    max_bytes: int = Field(alias="maxBytes", strict=True, ge=1, le=20_000_000)
    wire_version: Literal["1.7.0", "1.8.0"] = Field(default="1.7.0", alias="wireVersion")


class SampledContinuityManifest(_StrictModel):
    max_source_sequence_gap: int = Field(alias="maxSourceSequenceGap", strict=True, ge=1, le=64)
    max_capture_gap_ms: int = Field(alias="maxCaptureGapMs", strict=True, ge=1, le=2000)


class PersonTrackingManifest(_StrictModel):
    new_track_confidence: float = Field(
        alias="newTrackConfidence", strict=True, gt=0, le=1, allow_inf_nan=False
    )
    new_track_confirmation_frames: int = Field(
        alias="newTrackConfirmationFrames", strict=True, ge=1, le=64
    )
    association_iou_margin: float = Field(
        alias="associationIouMargin", strict=True, gt=0, le=1, allow_inf_nan=False
    )


class CameraManifestEntry(_StrictModel):
    stream_id: str = Field(alias="streamId", pattern=_STREAM_ID_RE.pattern)
    camera_id: UUID = Field(alias="cameraId")
    camera_external_id: str = Field(alias="cameraExternalId", min_length=1, max_length=128)
    ppe_region_id: UUID = Field(alias="ppeRegionId")
    source: CameraSource
    live: bool = False
    partitioned_frame_delivery: bool = Field(
        default=False, alias="partitionedFrameDelivery", strict=True
    )
    generation_bound_event_delivery: bool = Field(
        default=False, alias="generationBoundEventDelivery", strict=True
    )
    assigned_configuration: bool = Field(default=False, alias="assignedConfiguration", strict=True)
    target_fps: float | None = Field(default=None, alias="targetFps", gt=0, le=120)
    outbox: str = Field(min_length=1, max_length=1024)
    generation_credential_file: str | None = Field(
        default=None, alias="generationCredentialFile", min_length=1, max_length=1024
    )
    evidence_dir: str | None = Field(
        default=None, alias="evidenceDir", min_length=1, max_length=1024
    )

    tracked_v17: TrackedV17Manifest | None = Field(default=None, alias="trackedV17")
    sampled_continuity: SampledContinuityManifest | None = Field(
        default=None, alias="sampledContinuity"
    )
    person_tracking: PersonTrackingManifest | None = Field(default=None, alias="personTracking")
    zone_anchor: Literal["BOTTOM_CENTER", "BOX_CENTER"] = Field(
        default="BOTTOM_CENTER", alias="zoneAnchor"
    )
    private_evidence_upload: bool = Field(default=False, alias="privateEvidenceUpload", strict=True)

    @model_validator(mode="after")
    def require_absolute_runtime_paths(self) -> CameraManifestEntry:
        if self.assigned_configuration and self.tracked_v17 is None:
            raise ValueError("Assigned configuration requires a tracked camera")
        if isinstance(self.source, BrowserCameraSource) and self.tracked_v17 is None:
            raise ValueError("camera runtime manifest is invalid")
        if self.private_evidence_upload and (
            self.tracked_v17 is None or not self.live or self.evidence_dir is None
        ):
            raise ValueError("camera runtime manifest is invalid")
        if self.sampled_continuity is not None and (not self.live or self.tracked_v17 is None):
            raise ValueError("Sampled continuity requires a tracked LIVE camera")
        if self.tracked_v17 is not None and (
            not self.live
            or self.evidence_dir is None
            or self.generation_credential_file is None
            or self.partitioned_frame_delivery
            or self.generation_bound_event_delivery
            or self.tracked_v17.predecessor_wait_seconds >= self.tracked_v17.pending_seconds
        ):
            raise ValueError("camera runtime manifest is invalid")
        if self.generation_bound_event_delivery and self.generation_credential_file is None:
            raise ValueError("Bound event delivery requires an original generation credential")
        if self.generation_credential_file is not None and not _is_portable_absolute_path(
            self.generation_credential_file
        ):
            raise ValueError("camera runtime manifest is invalid")
        if not _is_portable_absolute_path(self.outbox):
            raise ValueError("camera runtime manifest is invalid")
        if self.evidence_dir is not None and not _is_portable_absolute_path(self.evidence_dir):
            raise ValueError("camera runtime manifest is invalid")
        return self


def _is_none(value: object) -> bool:
    return value is None


class CameraRuntimeManifest(_StrictModel):
    schema_version: Literal["1"] = Field(alias="schemaVersion")
    model_spec: str = Field(alias="modelSpec", min_length=1, max_length=1024)
    person_model_spec: str | None = Field(
        default=None, alias="personModelSpec", min_length=1, max_length=1024
    )
    supplement_model_spec: str | None = Field(
        default=None, alias="supplementModelSpec", min_length=1, max_length=1024
    )
    supplement_model_profile: SupplementalPpeProfile | None = Field(
        default=None, alias="supplementModelProfile"
    )
    supplement_emit_negatives: bool = Field(
        default=False, alias="supplementEmitNegatives", strict=True
    )
    goggles_supplement_model_spec: str | None = Field(
        default=None,
        alias="gogglesSupplementModelSpec",
        min_length=1,
        max_length=1024,
        exclude_if=_is_none,
    )
    goggles_supplement_model_profile: GogglesSupplementProfile | None = Field(
        default=None,
        alias="gogglesSupplementModelProfile",
        exclude_if=_is_none,
    )
    mask_supplement_model_spec: str | None = Field(
        default=None, alias="maskSupplementModelSpec", min_length=1, max_length=1024
    )
    mask_supplement_model_profile: MaskSupplementProfile | None = Field(
        default=None, alias="maskSupplementModelProfile"
    )
    mask_tracking_profile_sha256: str | None = Field(
        default=None, alias="maskTrackingProfileSha256", pattern=r"^[0-9a-f]{64}$"
    )
    present_only_object_model_spec: str | None = Field(
        default=None, alias="presentOnlyObjectModelSpec", min_length=1, max_length=1024
    )
    present_only_object_model_profile: PresentOnlyObjectProfile | None = Field(
        default=None, alias="presentOnlyObjectModelProfile"
    )
    eye_localization_model_spec: str | None = Field(
        default=None, alias="eyeLocalizationModelSpec", min_length=1, max_length=1024
    )
    experimental_model_profile: ExperimentalPpeProfile | None = Field(
        default=None, alias="experimentalModelProfile"
    )
    observation_schema_version: Literal["1.0.0", "1.1.0"] = Field(
        default="1.0.0", alias="observationSchemaVersion"
    )
    poll_interval_seconds: float = Field(default=5.0, alias="pollIntervalSeconds", gt=0, le=3600)
    stale_after_seconds: float = Field(default=60.0, alias="staleAfterSeconds", gt=0, le=86_400)
    delivery_interval_seconds: float = Field(
        default=0.25, alias="deliveryIntervalSeconds", gt=0, le=60
    )
    evidence_max_bytes: int = Field(
        default=1_048_576, alias="evidenceMaxBytes", gt=0, le=20_000_000
    )
    cameras: tuple[CameraManifestEntry, ...]

    @model_validator(mode="after")
    def validate_bounds(self) -> CameraRuntimeManifest:
        if (
            self.experimental_model_profile is not None
            and self.observation_schema_version != "1.1.0"
        ):
            raise ValueError("camera runtime manifest is invalid")
        if (self.supplement_model_spec is None) != (self.supplement_model_profile is None):
            raise ValueError("camera runtime manifest is invalid")
        if self.supplement_emit_negatives and self.supplement_model_spec is None:
            raise ValueError("camera runtime manifest is invalid")
        if self.supplement_model_spec is not None and (
            self.experimental_model_profile is not None
            or self.observation_schema_version != "1.1.0"
            or not _is_portable_absolute_path(self.supplement_model_spec)
        ):
            raise ValueError("camera runtime manifest is invalid")
        if (self.goggles_supplement_model_spec is None) != (
            self.goggles_supplement_model_profile is None
        ):
            raise ValueError("camera runtime manifest is invalid")
        if self.goggles_supplement_model_spec is not None and (
            self.experimental_model_profile is not None
            or self.supplement_model_profile not in SUPPLEMENTAL_PPE_PROFILES
            or self.goggles_supplement_model_profile not in GOGGLES_SUPPLEMENT_PROFILES
            or self.observation_schema_version != "1.1.0"
            or not _is_portable_absolute_path(self.goggles_supplement_model_spec)
        ):
            raise ValueError("camera runtime manifest is invalid")
        if (
            self.supplement_model_profile == "gloves-boots-four-class"
            and self.goggles_supplement_model_spec is None
        ):
            raise ValueError("camera runtime manifest is invalid")
        if (self.present_only_object_model_spec is None) != (
            self.present_only_object_model_profile is None
        ):
            raise ValueError("camera runtime manifest is invalid")
        if self.present_only_object_model_spec is not None and (
            self.experimental_model_profile is not None
            or not _is_portable_absolute_path(self.present_only_object_model_spec)
        ):
            raise ValueError("camera runtime manifest is invalid")
        if (self.mask_supplement_model_spec is None) != (
            self.mask_supplement_model_profile is None
        ):
            raise ValueError("camera runtime manifest is invalid")
        if self.mask_supplement_model_spec is not None and (
            self.experimental_model_profile is not None
            or self.supplement_model_profile not in SUPPLEMENTAL_PPE_PROFILES
            or not self.supplement_emit_negatives
            or self.observation_schema_version != "1.1.0"
            or not _is_portable_absolute_path(self.mask_supplement_model_spec)
        ):
            raise ValueError("camera runtime manifest is invalid")
        if self.mask_tracking_profile_sha256 is not None and (
            self.mask_supplement_model_profile not in MASK_SUPPLEMENT_PROFILES
            or any(
                camera.tracked_v17 is None or camera.tracked_v17.wire_version != "1.7.0"
                for camera in self.cameras
            )
        ):
            raise ValueError("Negotiated Mask policy requires a capable v1.7 host template")
        has_v18_mask_capability = (
            self.experimental_model_profile == "unified-ppe-15"
            or self.mask_supplement_model_profile in MASK_SUPPLEMENT_PROFILES
        )
        if (
            any(
                camera.tracked_v17 is not None and camera.tracked_v17.wire_version == "1.8.0"
                for camera in self.cameras
            )
            and not has_v18_mask_capability
        ):
            raise ValueError("camera runtime manifest is invalid")
        if not 1 <= len(self.cameras) <= 3:
            raise ValueError("manifest must contain 1 to 3 cameras")
        if self.stale_after_seconds < self.poll_interval_seconds:
            raise ValueError("camera runtime manifest is invalid")
        _reject_duplicates(self.cameras)
        if not _is_portable_absolute_path(self.model_spec):
            raise ValueError("camera runtime manifest is invalid")
        if self.person_model_spec is not None and not _is_portable_absolute_path(
            self.person_model_spec
        ):
            raise ValueError("camera runtime manifest is invalid")
        if self.eye_localization_model_spec is not None and not _is_portable_absolute_path(
            self.eye_localization_model_spec
        ):
            raise ValueError("camera runtime manifest is invalid")
        return self


class BoundCamera:
    """One camera whose source has been resolved and checked without being logged."""

    def __init__(
        self,
        entry: CameraManifestEntry,
        *,
        source: str,
        source_config: StreamConfig,
        outbox: Path,
        evidence_dir: Path | None,
    ) -> None:
        self.entry = entry
        self.source = source
        self.source_config = source_config
        self.outbox = outbox
        self.evidence_dir = evidence_dir

    @property
    def stream_id(self) -> str:
        return self.entry.stream_id

    @property
    def camera_external_id(self) -> str:
        return self.entry.camera_external_id


class BoundManifest:
    def __init__(
        self,
        manifest: CameraRuntimeManifest,
        cameras: tuple[BoundCamera, ...],
        *,
        model_spec: Path,
        person_model_spec: Path | None = None,
        supplement_model_spec: Path | None = None,
        goggles_supplement_model_spec: Path | None = None,
        mask_supplement_model_spec: Path | None = None,
        present_only_object_model_spec: Path | None = None,
        eye_localization_model_spec: Path | None = None,
    ) -> None:
        self.manifest = manifest
        self.cameras = cameras
        self.model_spec = model_spec
        self.person_model_spec = person_model_spec
        self.supplement_model_spec = supplement_model_spec
        self.goggles_supplement_model_spec = goggles_supplement_model_spec
        self.mask_supplement_model_spec = mask_supplement_model_spec
        self.present_only_object_model_spec = present_only_object_model_spec
        self.eye_localization_model_spec = eye_localization_model_spec


def parse_manifest(document: object) -> CameraRuntimeManifest:
    """Validate a manifest document. Paths and secrets are resolved separately."""

    if isinstance(document, dict) and document.get("schemaVersion") not in (None, "1"):
        raise CameraRuntimeError("manifest schema version is unsupported")
    try:
        return CameraRuntimeManifest.model_validate(document)
    except ValidationError as exc:
        raise CameraRuntimeError(_safe_validation_message(exc)) from None


def load_manifest_bytes(payload: bytes) -> CameraRuntimeManifest:
    try:
        document = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise CameraRuntimeError("camera runtime manifest is invalid") from exc
    return parse_manifest(document)


def bind_manifest(
    manifest: CameraRuntimeManifest,
    environ: Mapping[str, str],
) -> BoundManifest:
    """Resolve env-backed sources and require isolated absolute runtime paths."""

    model_spec = _existing_file(Path(manifest.model_spec), "model spec")
    person_model_spec = (
        _existing_file(Path(manifest.person_model_spec), "person model spec")
        if manifest.person_model_spec is not None
        else None
    )
    supplement_model_spec = (
        _existing_file(Path(manifest.supplement_model_spec), "supplement model spec")
        if manifest.supplement_model_spec is not None
        else None
    )
    goggles_supplement_model_spec = (
        _existing_file(
            Path(manifest.goggles_supplement_model_spec), "goggles supplement model spec"
        )
        if manifest.goggles_supplement_model_spec is not None
        else None
    )
    mask_supplement_model_spec = (
        _existing_file(Path(manifest.mask_supplement_model_spec), "mask supplement model spec")
        if manifest.mask_supplement_model_spec is not None
        else None
    )
    present_only_object_model_spec = (
        _existing_file(
            Path(manifest.present_only_object_model_spec), "present-only object model spec"
        )
        if manifest.present_only_object_model_spec is not None
        else None
    )
    eye_localization_model_spec = (
        _existing_file(Path(manifest.eye_localization_model_spec), "eye localization model spec")
        if manifest.eye_localization_model_spec is not None
        else None
    )
    bound: list[BoundCamera] = []
    seen_sources: set[str] = set()
    for entry in manifest.cameras:
        source = _resolve_source(entry, environ)
        identity = _resolved_source_identity(source)
        if identity in seen_sources:
            raise CameraRuntimeError("duplicate camera source")
        seen_sources.add(identity)
        try:
            source_config = StreamConfig(
                stream_id=entry.stream_id,
                camera_external_id=entry.camera_external_id,
                source_url=source,
                target_fps=entry.target_fps,
                is_live=entry.live,
                pace_replay=not entry.live,
                # LIVE consumers must not drain old samples after slow inference/delivery.
                max_queue_size=1 if entry.live else 5,
                max_consecutive_failures=3
                if isinstance(entry.source, BrowserCameraSource)
                else None
                if entry.live and entry.generation_credential_file is None
                else 1,
            )
        except ValueError:
            raise CameraRuntimeError(f"camera {entry.stream_id} source is invalid") from None
        outbox = _outbox_path(Path(entry.outbox))
        evidence_dir = None
        if entry.evidence_dir is not None:
            evidence_dir = _existing_dir(Path(entry.evidence_dir), "evidence directory")
        bound.append(
            BoundCamera(
                entry,
                source=source,
                source_config=source_config,
                outbox=outbox,
                evidence_dir=evidence_dir,
            )
        )
    return BoundManifest(
        manifest,
        tuple(bound),
        model_spec=model_spec,
        person_model_spec=person_model_spec,
        supplement_model_spec=supplement_model_spec,
        goggles_supplement_model_spec=goggles_supplement_model_spec,
        mask_supplement_model_spec=mask_supplement_model_spec,
        present_only_object_model_spec=present_only_object_model_spec,
        eye_localization_model_spec=eye_localization_model_spec,
    )


def _reject_duplicates(cameras: tuple[CameraManifestEntry, ...]) -> None:
    stream_ids: set[str] = set()
    camera_ids: set[str] = set()
    external_ids: set[str] = set()
    outboxes: set[str] = set()
    evidence_dirs: set[str] = set()
    source_keys: set[str] = set()
    for camera in cameras:
        _add_unique(stream_ids, camera.stream_id.casefold(), "duplicate stream id")
        _add_unique(camera_ids, str(camera.camera_id).casefold(), "duplicate camera id")
        _add_unique(
            external_ids,
            camera.camera_external_id.casefold(),
            "duplicate camera external id",
        )
        _add_unique(outboxes, _path_key(camera.outbox), "duplicate outbox path")
        if camera.evidence_dir is not None:
            _add_unique(
                evidence_dirs,
                _path_key(camera.evidence_dir),
                "duplicate evidence directory",
            )
        if isinstance(camera.source, BrowserCameraSource):
            continue
        source_key, source_error = _source_key(camera.source)
        if source_key in source_keys:
            raise ValueError(source_error)
        source_keys.add(source_key)


def _source_key(source: PathCameraSource | EnvCameraSource) -> tuple[str, str]:
    if isinstance(source, EnvCameraSource):
        if _ENV_NAME_RE.fullmatch(source.name) is None:
            raise ValueError("camera source environment name is invalid")
        return f"env:{source.name}", "duplicate camera source reference"
    if not _manifest_path_allowed(source.path):
        raise ValueError("camera source credentials belong in an environment reference")
    return f"path:{_path_key(source.path)}", "duplicate camera source"


def _manifest_path_allowed(value: str) -> bool:
    if "://" in value or value.lower().startswith("file:"):
        return False
    stripped = value.strip()
    return bool(_DEVICE_INDEX_RE.fullmatch(stripped) or _is_absolute_video_path(stripped))


def _resolved_source_identity(source: str) -> str:
    if _manifest_path_allowed(source):
        return f"path:{_path_key(source)}"
    return f"secret:{source}"


def _resolve_source(entry: CameraManifestEntry, environ: Mapping[str, str]) -> str:
    source = entry.source
    if isinstance(source, BrowserCameraSource):
        return f"browser://{entry.camera_id}"
    if isinstance(source, EnvCameraSource):
        value = environ.get(source.name)
        if value is None or not value.strip():
            raise CameraRuntimeError(
                f"camera {entry.stream_id} source environment variable {source.name} is unset"
            )
        return value
    return source.path


def _add_unique(seen: set[str], key: str, message: str) -> None:
    if key in seen:
        raise ValueError(message)
    seen.add(key)


def _path_key(value: str | Path) -> str:
    return os.path.normcase(str(Path(value).resolve(strict=False)))


def _is_portable_absolute_path(value: str) -> bool:
    """Recognize explicit POSIX and Windows absolute paths on either host OS."""

    return PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute()


def _existing_file(path: Path, label: str) -> Path:
    if not path.is_absolute():
        raise CameraRuntimeError(f"{label} path must be absolute")
    if path.is_symlink() or not path.is_file():
        raise CameraRuntimeError(f"{label} path must identify a regular non-symlink file")
    if is_link_like(path):
        raise CameraRuntimeError(f"{label} path must identify a regular non-symlink file")
    return path


def _existing_dir(path: Path, label: str) -> Path:
    if not path.is_absolute():
        raise CameraRuntimeError(f"{label} path must be absolute")
    if not path.is_dir() or is_link_like(path):
        raise CameraRuntimeError(
            f"{label} path must identify an existing regular non-symlink directory"
        )
    return path


def _outbox_path(path: Path) -> Path:
    if not path.is_absolute():
        raise CameraRuntimeError("outbox path must be absolute")
    if not path.parent.is_dir() or is_link_like(path.parent):
        raise CameraRuntimeError("outbox parent directory must already exist")
    if path.is_symlink() or (path.exists() and (not path.is_file() or is_link_like(path))):
        raise CameraRuntimeError("outbox path must identify a regular non-symlink file")
    return path


def _safe_validation_message(exc: ValidationError) -> str:
    messages: list[str] = []
    for error in exc.errors():
        message = str(error.get("msg", ""))
        if message.startswith("Value error, "):
            message = message.removeprefix("Value error, ")
        if message not in _SAFE_MESSAGES:
            return "camera runtime manifest is invalid"
        if message not in messages:
            messages.append(message)
    if not messages:
        return "camera runtime manifest is invalid"
    return "; ".join(messages)


__all__ = [
    "BoundCamera",
    "BoundManifest",
    "CameraRuntimeError",
    "CameraRuntimeManifest",
    "bind_manifest",
    "load_manifest_bytes",
    "parse_manifest",
]
