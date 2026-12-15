"""Explicit, side-effect-free loading for verified YOLO11 detector artifacts."""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any, Literal, Protocol
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    ValidationError,
    ValidationInfo,
    field_validator,
)

from smartsite_ai.inference.artifacts import (
    ArtifactChecksumMismatchError,
    ArtifactNotFoundError,
    ArtifactValidationError,
    ModelArtifactSpec,
    VerifiedModelArtifact,
    _has_link_like_component,
    _sha256_file,
    verify_model_artifact,
)
from smartsite_ai.inference.ppe_profiles import (
    GLOVES_BOOTS_FOUR_CLASS_MAP,
    LEGACY_PPE_5_PROFILE,
    MASK_TWO_CLASS_MAP,
    NATIVE_PPE_10_PROFILE,
    NOV26_12_CLASS_MAP,
    SUPPLEMENTAL_PPE_PROFILES,
    UNIFIED_PPE_15_PROFILE,
    ExperimentalPpeProfile,
    MaskSupplementProfile,
    PresentOnlyObjectProfile,
    SupplementalPpeProfile,
)
from smartsite_ai.inference.yolo import RawYoloDetection, Yolo11Detector
from smartsite_ai.inference.yunet_eye_landmarks import (
    DEFAULT_MAX_FRAME_CPU_BUDGET_MS,
    MAX_EYE_LANDMARK_OWNERS_PER_FRAME,
    MAX_HEAD_ROI_DIMENSION,
    YunetEyeLandmarkExtractor,
)
from smartsite_ai.ingestion.envelope import FrameEnvelope

CANONICAL_PPE_CLASS_MAP: tuple[tuple[int, str], ...] = LEGACY_PPE_5_PROFILE.class_map

_COCO_GROUPS: tuple[tuple[str, ...], ...] = (
    ("person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"),
    ("traffic light", "fire hydrant", "stop sign", "parking meter", "bench"),
    ("bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"),
    ("backpack", "umbrella", "handbag", "tie", "suitcase"),
    (
        "frisbee",
        "skis",
        "snowboard",
        "sports ball",
        "kite",
        "baseball bat",
        "baseball glove",
        "skateboard",
        "surfboard",
        "tennis racket",
    ),
    ("bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl"),
    (
        "banana",
        "apple",
        "sandwich",
        "orange",
        "broccoli",
        "carrot",
        "hot dog",
        "pizza",
        "donut",
        "cake",
    ),
    ("chair", "couch", "potted plant", "bed", "dining table", "toilet"),
    ("tv", "laptop", "mouse", "remote", "keyboard", "cell phone"),
    ("microwave", "oven", "toaster", "sink", "refrigerator"),
    ("book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"),
)
CANONICAL_COCO_80_CLASS_MAP: tuple[tuple[int, str], ...] = tuple(
    enumerate(name for group in _COCO_GROUPS for name in group)
)

_CANONICAL_PPE_JSON_CLASS_MAP = {
    str(class_id): class_name for class_id, class_name in CANONICAL_PPE_CLASS_MAP
}
_CANONICAL_COCO_80_JSON_CLASS_MAP = {
    str(class_id): class_name for class_id, class_name in CANONICAL_COCO_80_CLASS_MAP
}
_NOV26_12_JSON_CLASS_MAP = {
    str(class_id): class_name for class_id, class_name in NOV26_12_CLASS_MAP
}
_MAX_SPEC_BYTES = 256 * 1024
_MAX_PROMPT_EMBEDDING_BYTES = 1_048_576
_NO_NUL_PATTERN = r"^[^\x00]+$"
_MODEL_FAMILIES = frozenset({"yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x"})
_YOLOE_MODEL_FAMILIES = frozenset({"yoloe11n", "yoloe11s", "yoloe11m", "yoloe11l", "yoloe11x"})
_SECRET_FIELD_NAMES = frozenset(
    {"token", "password", "credential", "authorization", "apikey", "signedurl"}
)


def _class_map_items(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple(sorted(value.items()))
    return value


ProviderClassMap = Annotated[
    tuple[
        tuple[
            Annotated[str, Field(min_length=1, max_length=16, pattern=r"^[0-9]+$")],
            Annotated[str, Field(min_length=1, max_length=128, pattern=_NO_NUL_PATTERN)],
        ],
        ...,
    ],
    BeforeValidator(_class_map_items),
    PlainSerializer(lambda value: dict(value), return_type=dict[str, str]),
]


class _StrictFrozenModel(BaseModel):
    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
        validate_by_alias=True,
        validate_by_name=False,
    )


class _ArtifactSpecDocument(_StrictFrozenModel):
    artifact_id: str = Field(
        alias="artifactId", min_length=1, max_length=128, pattern=_NO_NUL_PATTERN
    )
    version: str = Field(min_length=1, max_length=64, pattern=_NO_NUL_PATTERN)
    model_family: str = Field(
        alias="modelFamily", min_length=1, max_length=64, pattern=_NO_NUL_PATTERN
    )
    artifact_path: str = Field(
        alias="artifactPath", min_length=1, max_length=4096, pattern=_NO_NUL_PATTERN
    )
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_url: str = Field(
        alias="sourceUrl", min_length=1, max_length=2048, pattern=_NO_NUL_PATTERN
    )
    license: str = Field(min_length=1, max_length=128, pattern=_NO_NUL_PATTERN)
    class_map: dict[str, str] = Field(alias="classMap")
    confidence_threshold: float = Field(alias="confidenceThreshold", ge=0.0, le=1.0)
    iou_threshold: float = Field(alias="iouThreshold", ge=0.0, le=1.0)
    image_size: list[Annotated[int, Field(ge=1, le=16_384)]] = Field(
        alias="imageSize", min_length=2, max_length=2
    )
    device: str = Field(min_length=1, max_length=128, pattern=_NO_NUL_PATTERN)

    @field_validator("model_family")
    @classmethod
    def validate_yolo11_family(cls, value: str) -> str:
        if value not in _MODEL_FAMILIES:
            raise ValueError("modelFamily must be an exact YOLO11 detector family")
        return value

    @field_validator("artifact_path")
    @classmethod
    def validate_absolute_local_path(cls, value: str) -> str:
        path = Path(value)
        if not path.is_absolute():
            raise ValueError("artifactPath must be an absolute local path")
        return value

    @field_validator("source_url")
    @classmethod
    def validate_public_https_url(cls, value: str) -> str:
        parsed = urlsplit(value)
        if (
            parsed.scheme != "https"
            or not parsed.netloc
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("sourceUrl must be a public HTTPS URL without credentials or query")
        return value

    @field_validator("class_map")
    @classmethod
    def validate_canonical_class_map(
        cls, value: dict[str, str], info: ValidationInfo
    ) -> dict[str, str]:
        context = info.context or {}
        if context.get("taxonomy") == "mask-two-class":
            if value != {str(key): name for key, name in MASK_TWO_CLASS_MAP}:
                raise ValueError("classMap must match the exact mask-two-class taxonomy")
            return value
        if context.get("taxonomy") == "coco-80-person":
            if value != _CANONICAL_COCO_80_JSON_CLASS_MAP:
                raise ValueError("classMap must match the exact canonical COCO 80 taxonomy")
            return value
        if context.get("taxonomy") in ("nov26-12", "nov26-distance"):
            if value != _NOV26_12_JSON_CLASS_MAP:
                raise ValueError("classMap must match the exact nov26-12 taxonomy")
            return value
        if context.get("taxonomy") == "gloves-boots-four-class":
            if value != {str(key): name for key, name in GLOVES_BOOTS_FOUR_CLASS_MAP}:
                raise ValueError("classMap must match the exact gloves-boots-four-class taxonomy")
            return value
        profile = context.get("experimental_profile")
        if profile is None:
            if value != _CANONICAL_PPE_JSON_CLASS_MAP:
                raise ValueError("classMap must contain exactly the five canonical PPE classes")
        elif profile == "native-ppe-10":
            expected = {str(key): name for key, name in NATIVE_PPE_10_PROFILE.class_map}
            if value != expected:
                raise ValueError("classMap must match the exact native-ppe-10 taxonomy")
        elif profile == "unified-ppe-15":
            expected = {str(key): name for key, name in UNIFIED_PPE_15_PROFILE.class_map}
            if value != expected:
                raise ValueError("classMap must match the exact unified-ppe-15 taxonomy")
        else:
            raise ValueError("unsupported experimental PPE profile")
        return value


class ProviderModelMetadata(_StrictFrozenModel):
    """Provider facts extracted from the loaded checkpoint, not copied from its spec."""

    provider_name: str = Field(
        alias="providerName", min_length=1, max_length=64, pattern=_NO_NUL_PATTERN
    )
    provider_version: str = Field(
        alias="providerVersion", min_length=1, max_length=64, pattern=_NO_NUL_PATTERN
    )
    architecture: str = Field(min_length=1, max_length=64, pattern=_NO_NUL_PATTERN)
    variant: Literal["n", "s", "m", "l", "x"]
    task: str = Field(min_length=1, max_length=32, pattern=_NO_NUL_PATTERN)
    class_map: ProviderClassMap = Field(alias="classMap", min_length=1, max_length=1024)

    @property
    def model_family(self) -> str:
        return f"{self.architecture}{self.variant}"


class LoadedYoloRunnerProtocol(Protocol):
    """Explicit lifecycle required by the shared loader."""

    @property
    def provider_metadata(self) -> object:
        """Return facts extracted from the provider after ``load``."""
        ...

    def load(self, artifact: VerifiedModelArtifact) -> None:
        """Load exactly the verified local artifact."""
        ...

    def predict(self, frame: FrameEnvelope) -> Iterable[RawYoloDetection]:
        """Return provider-neutral detections."""
        ...

    def close(self) -> None:
        """Release provider resources."""
        ...


RunnerFactory = Callable[[], LoadedYoloRunnerProtocol]
LoadedDetectorStack = tuple[
    Yolo11Detector,
    LoadedYoloRunnerProtocol,
    VerifiedModelArtifact,
    Mapping[int, str],
]


def _load_validated_spec(path: Path, *, context: dict[str, object]) -> ModelArtifactSpec:
    raw = _read_bounded_json(path)
    _reject_secret_fields(raw)
    if not isinstance(raw, dict):
        raise ArtifactValidationError("artifact spec must be a JSON object")

    try:
        document = _ArtifactSpecDocument.model_validate(raw, context=context)
        return ModelArtifactSpec.model_validate(
            {
                "artifact_id": document.artifact_id,
                "version": document.version,
                "model_family": document.model_family,
                "artifact_path": Path(document.artifact_path),
                "sha256": document.sha256,
                "source_url": document.source_url,
                "license": document.license,
                "class_map": tuple(
                    sorted((int(key), name) for key, name in document.class_map.items())
                ),
                "confidence_threshold": document.confidence_threshold,
                "iou_threshold": document.iou_threshold,
                "image_size": tuple(document.image_size),
                "device": document.device,
            }
        )
    except ValidationError as error:
        raise ArtifactValidationError(f"invalid artifact spec: {error}") from error


def load_artifact_spec(
    path: Path, *, experimental_profile: ExperimentalPpeProfile | None = None
) -> ModelArtifactSpec:
    """Read a strict artifact, optionally opting into a known experimental taxonomy.

    The default remains the five-class serving contract. Opt-in only declares
    detector labels; it grants no model acceptance or expanded wire capability.
    """

    if experimental_profile not in (None, "native-ppe-10", "unified-ppe-15"):
        raise ArtifactValidationError("unsupported experimental PPE profile")

    return _load_validated_spec(path, context={"experimental_profile": experimental_profile})


def load_person_artifact_spec(path: Path) -> ModelArtifactSpec:
    """Read a strict local COCO 80 person-detector artifact specification."""

    return _load_validated_spec(path, context={"taxonomy": "coco-80-person"})


def load_supplemental_artifact_spec(
    path: Path, *, profile: SupplementalPpeProfile = "nov26-12"
) -> ModelArtifactSpec:
    """Read a strict opt-in supplemental PPE artifact specification."""

    if profile not in SUPPLEMENTAL_PPE_PROFILES:
        raise ArtifactValidationError("unsupported supplemental PPE profile")
    return _load_validated_spec(path, context={"taxonomy": profile})


def load_mask_supplement_artifact_spec(
    path: Path, *, profile: MaskSupplementProfile = "unified15-mask-only"
) -> ModelArtifactSpec:
    """Read an explicit source taxonomy used solely for canonical Mask/NO-Mask evidence."""

    if profile == "mask-two-class":
        return _load_validated_spec(path, context={"taxonomy": "mask-two-class"})
    if profile != "unified15-mask-only":
        raise ArtifactValidationError("unsupported mask supplement PPE profile")
    return _load_validated_spec(path, context={"experimental_profile": "unified-ppe-15"})


class EyeLocalizationArtifactSpec(_StrictFrozenModel):
    """Declared metadata for an optional CPU YuNet eye-localization guard artifact."""

    artifact_id: str = Field(min_length=1, max_length=128, pattern=_NO_NUL_PATTERN)
    version: str = Field(min_length=1, max_length=64, pattern=_NO_NUL_PATTERN)
    model_family: Literal["yunet"]
    artifact_path: Path
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_url: str | None = Field(
        default=None, min_length=1, max_length=2048, pattern=_NO_NUL_PATTERN
    )
    license: Literal["MIT"]
    dataset_provenance: str = Field(min_length=1, max_length=512, pattern=_NO_NUL_PATTERN)
    device: Literal["cpu"] = "cpu"
    score_threshold: float = Field(default=0.5, gt=0.0, le=1.0)
    nms_threshold: float = Field(default=0.3, gt=0.0, le=1.0)
    max_roi_dimension: int = Field(default=MAX_HEAD_ROI_DIMENSION, ge=64, le=MAX_HEAD_ROI_DIMENSION)
    max_owners_per_frame: int = Field(
        default=MAX_EYE_LANDMARK_OWNERS_PER_FRAME, ge=1, le=MAX_EYE_LANDMARK_OWNERS_PER_FRAME
    )
    max_frame_cpu_budget_ms: float = Field(
        default=DEFAULT_MAX_FRAME_CPU_BUDGET_MS, gt=0.0, le=100.0
    )


class _EyeLocalizationSpecDocument(_StrictFrozenModel):
    artifact_id: str = Field(
        alias="artifactId", min_length=1, max_length=128, pattern=_NO_NUL_PATTERN
    )
    version: str = Field(min_length=1, max_length=64, pattern=_NO_NUL_PATTERN)
    model_family: str = Field(
        alias="modelFamily", min_length=1, max_length=64, pattern=_NO_NUL_PATTERN
    )
    artifact_path: str = Field(
        alias="artifactPath", min_length=1, max_length=4096, pattern=_NO_NUL_PATTERN
    )
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_url: str | None = Field(
        default=None, alias="sourceUrl", min_length=1, max_length=2048, pattern=_NO_NUL_PATTERN
    )
    license: str = Field(min_length=1, max_length=128, pattern=_NO_NUL_PATTERN)
    dataset_provenance: str = Field(
        alias="datasetProvenance", min_length=1, max_length=512, pattern=_NO_NUL_PATTERN
    )
    device: str = Field(default="cpu", min_length=1, max_length=64, pattern=_NO_NUL_PATTERN)
    score_threshold: float = Field(default=0.5, alias="scoreThreshold", gt=0.0, le=1.0)
    nms_threshold: float = Field(default=0.3, alias="nmsThreshold", gt=0.0, le=1.0)
    max_roi_dimension: int = Field(
        default=MAX_HEAD_ROI_DIMENSION,
        alias="maxRoiDimension",
        ge=64,
        le=MAX_HEAD_ROI_DIMENSION,
    )
    max_owners_per_frame: int = Field(
        default=MAX_EYE_LANDMARK_OWNERS_PER_FRAME,
        alias="maxOwnersPerFrame",
        ge=1,
        le=MAX_EYE_LANDMARK_OWNERS_PER_FRAME,
    )
    max_frame_cpu_budget_ms: float = Field(
        default=DEFAULT_MAX_FRAME_CPU_BUDGET_MS,
        alias="maxFrameCpuBudgetMs",
        gt=0.0,
        le=100.0,
    )

    @field_validator("model_family")
    @classmethod
    def validate_yunet_family(cls, value: str) -> str:
        if value != "yunet":
            raise ValueError("modelFamily must be yunet")
        return value

    @field_validator("license")
    @classmethod
    def validate_mit_license(cls, value: str) -> str:
        if value != "MIT":
            raise ValueError("eye localization weights license must be MIT")
        return value

    @field_validator("dataset_provenance")
    @classmethod
    def validate_dataset_provenance(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("datasetProvenance must be non-empty")
        return stripped

    @field_validator("device")
    @classmethod
    def validate_cpu_only_device(cls, value: str) -> str:
        if value != "cpu":
            raise ValueError("eye localization guard must run on cpu")
        return value

    @field_validator("artifact_path")
    @classmethod
    def validate_onnx_path(cls, value: str) -> str:
        if Path(value).suffix.lower() != ".onnx":
            raise ValueError("artifactPath must point to an .onnx file")
        return value

    @field_validator("source_url")
    @classmethod
    def validate_optional_source_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        parsed = urlsplit(value)
        if (
            parsed.scheme != "https"
            or not parsed.netloc
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("sourceUrl must be a public HTTPS URL without credentials or query")
        return value


def load_eye_localization_artifact_spec(path: str | Path) -> EyeLocalizationArtifactSpec:
    """Read and strictly validate a local CPU YuNet eye-localization artifact spec."""

    spec_path = Path(path)
    raw = _read_bounded_json(spec_path)
    _reject_secret_fields(raw)
    if not isinstance(raw, dict):
        raise ArtifactValidationError("artifact spec must be a JSON object")
    try:
        document = _EyeLocalizationSpecDocument.model_validate(raw)
        artifact_candidate = Path(document.artifact_path)
        resolved_candidate = (
            artifact_candidate
            if artifact_candidate.is_absolute()
            else (spec_path.resolve().parent / artifact_candidate)
        )
        return EyeLocalizationArtifactSpec.model_validate(
            {
                "artifact_id": document.artifact_id,
                "version": document.version,
                "model_family": document.model_family,
                "artifact_path": resolved_candidate,
                "sha256": document.sha256,
                "source_url": document.source_url,
                "license": document.license,
                "dataset_provenance": document.dataset_provenance,
                "device": document.device,
                "score_threshold": document.score_threshold,
                "nms_threshold": document.nms_threshold,
                "max_roi_dimension": document.max_roi_dimension,
                "max_owners_per_frame": document.max_owners_per_frame,
                "max_frame_cpu_budget_ms": document.max_frame_cpu_budget_ms,
            }
        )
    except ValidationError as error:
        raise ArtifactValidationError(f"invalid eye-localization artifact spec: {error}") from error


def _verify_eye_localization_onnx(path: Path, expected_sha256: str) -> Path:
    if not path.is_absolute():
        raise ArtifactValidationError("eye-localization ONNX path must be absolute")
    if path.suffix.lower() != ".onnx":
        raise ArtifactValidationError("eye-localization artifact must have an .onnx extension")
    try:
        if _has_link_like_component(path):
            raise ArtifactValidationError(
                "eye-localization ONNX path must not traverse a symlink, junction, or reparse point"
            )
    except ArtifactValidationError:
        raise
    except OSError as error:
        raise ArtifactValidationError(
            "eye-localization ONNX path boundary cannot be inspected"
        ) from error
    if not path.exists():
        raise ArtifactNotFoundError("eye-localization ONNX artifact does not exist")
    if not path.is_file():
        raise ArtifactValidationError("eye-localization ONNX path must be a regular file")
    resolved_path = path.resolve(strict=True)
    actual_sha256 = _sha256_file(resolved_path)
    if not hmac.compare_digest(expected_sha256, actual_sha256):
        raise ArtifactChecksumMismatchError(expected_sha256, actual_sha256)
    return resolved_path


def load_yunet_eye_landmark_extractor(
    path: str | Path,
    *,
    detector_factory: Callable[[Path, float, float], Any] | None = None,
    monotonic_clock: Callable[[], float] | None = None,
) -> tuple[YunetEyeLandmarkExtractor, EyeLocalizationArtifactSpec]:
    """Verify SHA-256 and load the optional CPU YuNet eye-landmark extractor."""

    spec = load_eye_localization_artifact_spec(path)
    verified_onnx = _verify_eye_localization_onnx(spec.artifact_path, spec.sha256)
    extractor = YunetEyeLandmarkExtractor(
        verified_onnx,
        score_threshold=spec.score_threshold,
        nms_threshold=spec.nms_threshold,
        max_roi_dimension=spec.max_roi_dimension,
        max_owners_per_frame=spec.max_owners_per_frame,
        max_frame_cpu_budget_ms=spec.max_frame_cpu_budget_ms,
        detector_factory=detector_factory,
        monotonic_clock=monotonic_clock,
    )
    return extractor, spec


def load_yolo11_detector(
    path: Path,
    *,
    runner_factory: RunnerFactory,
    experimental_profile: ExperimentalPpeProfile | None = None,
) -> LoadedDetectorStack:
    """Verify and load a YOLO11 detector through an injected explicit provider boundary."""

    spec = load_artifact_spec(path, experimental_profile=experimental_profile)
    return load_detector_artifact(
        spec,
        runner_factory=runner_factory,
        require_yolo11_metadata=True,
    )


def load_yolo11_person_detector(
    path: Path,
    *,
    runner_factory: RunnerFactory,
) -> LoadedDetectorStack:
    """Verify and load an opted-in canonical COCO 80 YOLO11 person detector."""

    spec = load_person_artifact_spec(path)
    return load_detector_artifact(
        spec,
        runner_factory=runner_factory,
        require_yolo11_metadata=True,
    )


@dataclass(frozen=True, slots=True)
class PresentOnlyArtifactSpec:
    """Verified JSON spec pairing a pinned YOLOE .pt checkpoint and .npy prompt embeddings."""

    artifact: ModelArtifactSpec
    prompt_embedding_path: Path
    prompt_embedding_sha256: str
    fall_gear_detail: bool = False
    paired_hook_detail: bool = False
    early_hook_detail: bool = False


class _PresentOnlySpecDocument(_StrictFrozenModel):
    fall_gear_detail: bool = Field(False, alias="fallGearDetail", strict=True)
    early_hook_detail: bool = Field(False, alias="earlyHookDetail", strict=True)
    paired_hook_detail: bool = Field(False, alias="pairedHookDetail", strict=True)
    artifact_id: str = Field(
        alias="artifactId", min_length=1, max_length=128, pattern=_NO_NUL_PATTERN
    )
    version: str = Field(min_length=1, max_length=64, pattern=_NO_NUL_PATTERN)
    model_family: str = Field(
        alias="modelFamily", min_length=1, max_length=64, pattern=_NO_NUL_PATTERN
    )
    artifact_path: str = Field(
        alias="artifactPath", min_length=1, max_length=1024, pattern=_NO_NUL_PATTERN
    )
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    prompt_embedding_path: str = Field(
        alias="promptEmbeddingPath", min_length=1, max_length=1024, pattern=_NO_NUL_PATTERN
    )
    prompt_embedding_sha256: str = Field(alias="promptEmbeddingSha256", pattern=r"^[0-9a-f]{64}$")
    source_url: str = Field(
        alias="sourceUrl", min_length=1, max_length=2048, pattern=_NO_NUL_PATTERN
    )
    license: str = Field(min_length=1, max_length=128, pattern=_NO_NUL_PATTERN)
    class_map: dict[str, str] = Field(alias="classMap")
    confidence_threshold: float = Field(alias="confidenceThreshold", ge=0.0, le=1.0)
    iou_threshold: float = Field(alias="iouThreshold", ge=0.0, le=1.0)
    image_size: list[Annotated[int, Field(ge=1, le=16_384)]] = Field(
        alias="imageSize", min_length=2, max_length=2
    )
    device: str = Field(min_length=1, max_length=128, pattern=_NO_NUL_PATTERN)

    @field_validator("model_family")
    @classmethod
    def validate_yoloe11_family(cls, value: str) -> str:
        if value not in _YOLOE_MODEL_FAMILIES:
            raise ValueError("modelFamily must be an exact yoloe11 detector family")
        return value

    @field_validator("artifact_path", "prompt_embedding_path")
    @classmethod
    def validate_absolute_path(cls, value: str) -> str:
        if not Path(value).is_absolute():
            raise ValueError("artifact and prompt embedding paths must be absolute local paths")
        return value

    @field_validator("source_url")
    @classmethod
    def validate_source_url(cls, value: str) -> str:
        parsed = urlsplit(value)
        if (
            parsed.scheme != "https"
            or not parsed.netloc
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("sourceUrl must be a public HTTPS URL without credentials or query")
        return value

    @field_validator("class_map")
    @classmethod
    def validate_mhh3_prompt_map(cls, value: dict[str, str]) -> dict[str, str]:
        if set(value.keys()) != {"0", "1", "2"} or any(
            not isinstance(name, str) or not name.strip() for name in value.values()
        ):
            raise ValueError(
                "classMap must match the exact 3-prompt yoloe-present-mhh-3 taxonomy (keys 0, 1, 2)"
            )
        return value


PresentOnlyRunnerFactory = Callable[[PresentOnlyArtifactSpec], LoadedYoloRunnerProtocol]


def load_present_only_artifact_spec(
    path: Path, *, profile: PresentOnlyObjectProfile = "yoloe-present-mhh-3"
) -> PresentOnlyArtifactSpec:
    """Read a strict opt-in pinned YOLOE (.pt + .npy) present-only artifact spec."""

    if profile != "yoloe-present-mhh-3":
        raise ArtifactValidationError("unsupported present-only object profile")
    raw = _read_bounded_json(path)
    _reject_secret_fields(raw)
    if not isinstance(raw, dict):
        raise ArtifactValidationError("artifact spec must be a JSON object")
    try:
        document = _PresentOnlySpecDocument.model_validate(raw)
        artifact_spec = ModelArtifactSpec.model_validate(
            {
                "artifact_id": document.artifact_id,
                "version": document.version,
                "model_family": document.model_family,
                "artifact_path": Path(document.artifact_path),
                "sha256": document.sha256,
                "source_url": document.source_url,
                "license": document.license,
                "class_map": tuple(
                    sorted((int(key), name) for key, name in document.class_map.items())
                ),
                "confidence_threshold": document.confidence_threshold,
                "iou_threshold": document.iou_threshold,
                "image_size": tuple(document.image_size),
                "device": document.device,
            }
        )
    except ValidationError as error:
        raise ArtifactValidationError(f"invalid present-only artifact spec: {error}") from error
    if document.early_hook_detail and not document.paired_hook_detail:
        raise ArtifactValidationError("earlyHookDetail requires pairedHookDetail")
    if document.paired_hook_detail and not document.fall_gear_detail:
        raise ArtifactValidationError("pairedHookDetail requires fallGearDetail")
    return PresentOnlyArtifactSpec(
        artifact=artifact_spec,
        prompt_embedding_path=Path(document.prompt_embedding_path),
        prompt_embedding_sha256=document.prompt_embedding_sha256,
        fall_gear_detail=document.fall_gear_detail,
        paired_hook_detail=document.paired_hook_detail,
        early_hook_detail=document.early_hook_detail,
    )


def _verify_prompt_embedding_file(path: Path, expected_sha256: str) -> None:
    if not path.is_absolute():
        raise ArtifactValidationError("prompt embedding path must be absolute")
    try:
        if _has_link_like_component(path):
            raise ArtifactValidationError(
                "prompt embedding path must not traverse a symlink, junction, or reparse point"
            )
    except ArtifactValidationError:
        raise
    except OSError as error:
        raise ArtifactValidationError(
            "prompt embedding path boundary cannot be inspected"
        ) from error
    if not path.exists():
        raise ArtifactNotFoundError("prompt embedding file does not exist")
    if not path.is_file():
        raise ArtifactValidationError("prompt embedding path must be a regular file")
    try:
        resolved_path = path.resolve(strict=True)
        with resolved_path.open("rb") as embedding_file:
            raw = embedding_file.read(_MAX_PROMPT_EMBEDDING_BYTES + 1)
    except FileNotFoundError as error:
        raise ArtifactNotFoundError("prompt embedding file does not exist") from error
    except OSError as error:
        raise ArtifactValidationError("prompt embedding file cannot be read") from error
    if len(raw) > _MAX_PROMPT_EMBEDDING_BYTES:
        raise ArtifactValidationError("prompt embedding file exceeds the 1 MiB limit")
    actual_sha = hashlib.sha256(raw).hexdigest()
    if not hmac.compare_digest(expected_sha256, actual_sha):
        raise ArtifactValidationError("prompt embedding SHA-256 checksum mismatch")


def load_yoloe_present_only_artifact(
    spec: PresentOnlyArtifactSpec,
    *,
    runner_factory: PresentOnlyRunnerFactory,
) -> LoadedDetectorStack:
    """Verify and load an already-validated pinned YOLOE (.pt + .npy) spec without re-reading."""

    if spec.artifact.model_family not in _YOLOE_MODEL_FAMILIES:
        raise ArtifactValidationError("modelFamily must be an exact yoloe11 detector family")
    if tuple(sorted(cid for cid, _ in spec.artifact.class_map)) != (0, 1, 2) or any(
        not name.strip() for _, name in spec.artifact.class_map
    ):
        raise ArtifactValidationError(
            "classMap must match the exact 3-prompt yoloe-present-mhh-3 taxonomy (keys 0, 1, 2)"
        )
    if len(spec.prompt_embedding_sha256) != 64 or any(
        ch not in "0123456789abcdef" for ch in spec.prompt_embedding_sha256
    ):
        raise ArtifactValidationError(
            "promptEmbeddingSha256 must be a 64-character lowercase hex SHA-256"
        )
    _verify_prompt_embedding_file(spec.prompt_embedding_path, spec.prompt_embedding_sha256)
    artifact = verify_model_artifact(spec.artifact)
    runner = runner_factory(spec)
    try:
        runner.load(artifact)
        metadata = _provider_metadata(runner.provider_metadata)
        _validate_yoloe_provider_matches_spec(metadata, artifact)
        detector = Yolo11Detector(artifact, runner)
    except BaseException:
        _close_safely(runner)
        raise

    class_map = MappingProxyType(dict(artifact.class_map))
    return detector, runner, artifact, class_map


def load_yoloe_present_only_detector(
    path: Path,
    *,
    runner_factory: PresentOnlyRunnerFactory,
    profile: PresentOnlyObjectProfile = "yoloe-present-mhh-3",
) -> LoadedDetectorStack:
    """Verify and load an opted-in pinned YOLOE (.pt + .npy) present-only detector."""

    spec = load_present_only_artifact_spec(path, profile=profile)
    return load_yoloe_present_only_artifact(spec, runner_factory=runner_factory)


def _validate_yoloe_provider_matches_spec(
    metadata: ProviderModelMetadata, artifact: VerifiedModelArtifact
) -> None:
    if metadata.architecture != "yoloe11":
        raise ArtifactValidationError("provider metadata does not prove a YOLOE-11 architecture")
    if metadata.task not in {"detect", "segment"}:
        raise ArtifactValidationError("provider metadata does not prove a supported YOLOE task")
    if metadata.model_family != artifact.model_family:
        raise ArtifactValidationError("provider metadata model family contradicts artifact spec")
    expected_class_map = {str(class_id): class_name for class_id, class_name in artifact.class_map}
    if dict(metadata.class_map) != expected_class_map:
        raise ArtifactValidationError("provider metadata class map contradicts artifact spec")


def load_yolo11_supplemental_detector(
    path: Path,
    *,
    runner_factory: RunnerFactory,
    profile: SupplementalPpeProfile = "nov26-12",
) -> LoadedDetectorStack:
    """Verify and load an opted-in YOLO11 supplemental PPE detector."""

    spec = load_supplemental_artifact_spec(path, profile=profile)
    return load_detector_artifact(
        spec,
        runner_factory=runner_factory,
        require_yolo11_metadata=True,
    )


def load_yolo11_mask_supplement_detector(
    path: Path,
    *,
    runner_factory: RunnerFactory,
    profile: MaskSupplementProfile = "unified15-mask-only",
) -> LoadedDetectorStack:
    """Verify and load an opted-in YOLO11 checkpoint with its exact Mask source taxonomy."""

    spec = load_mask_supplement_artifact_spec(path, profile=profile)
    return load_detector_artifact(
        spec,
        runner_factory=runner_factory,
        require_yolo11_metadata=True,
    )


def load_detector_artifact(
    spec: ModelArtifactSpec,
    *,
    runner_factory: RunnerFactory,
    require_yolo11_metadata: bool = False,
) -> LoadedDetectorStack:
    """Verify and load one local detector without changing its declared model identity.

    ``require_yolo11_metadata`` is reserved for the official evaluation gate. Local smoke
    commands may deliberately load a clearly labelled reference checkpoint without upgrading
    its claim to YOLO11.
    """

    artifact = verify_model_artifact(spec)
    runner = runner_factory()
    try:
        runner.load(artifact)
        if require_yolo11_metadata:
            metadata = _provider_metadata(runner.provider_metadata)
            _validate_provider_matches_spec(metadata, artifact)
        detector = Yolo11Detector(artifact, runner)
    except BaseException:
        _close_safely(runner)
        raise

    class_map = MappingProxyType(dict(artifact.class_map))
    return detector, runner, artifact, class_map


def _provider_metadata(value: object) -> ProviderModelMetadata:
    if not isinstance(value, (dict, ProviderModelMetadata)):
        raise ArtifactValidationError("provider metadata is absent or invalid")
    try:
        return ProviderModelMetadata.model_validate(value)
    except ValidationError as error:
        raise ArtifactValidationError(f"provider metadata is invalid: {error}") from error


def _validate_provider_matches_spec(
    metadata: ProviderModelMetadata, artifact: VerifiedModelArtifact
) -> None:
    if metadata.architecture != "yolo11":
        raise ArtifactValidationError("provider metadata does not prove a YOLO11 architecture")
    if metadata.task != "detect":
        raise ArtifactValidationError("provider metadata does not prove the detection task")
    if metadata.model_family != artifact.model_family:
        raise ArtifactValidationError("provider metadata model family contradicts artifact spec")
    expected_class_map = {str(class_id): class_name for class_id, class_name in artifact.class_map}
    if dict(metadata.class_map) != expected_class_map:
        raise ArtifactValidationError("provider metadata class map contradicts artifact spec")


def _read_bounded_json(path: Path) -> Any:
    try:
        if path.is_symlink() or not path.is_file():
            if not path.exists():
                raise ArtifactNotFoundError("artifact spec path does not exist")
            raise ArtifactValidationError("artifact spec path must be a regular file")
        if path.stat().st_size > _MAX_SPEC_BYTES:
            raise ArtifactValidationError("artifact spec exceeds the 256 KiB limit")
        raw_text = path.read_text(encoding="utf-8")
    except (ArtifactValidationError, ArtifactNotFoundError):
        raise
    except (OSError, UnicodeError) as error:
        raise ArtifactValidationError("artifact spec cannot be read as UTF-8") from error

    try:
        return json.loads(raw_text, object_pairs_hook=_object_without_duplicate_keys)
    except (json.JSONDecodeError, ValueError) as error:
        raise ArtifactValidationError("artifact spec must contain valid JSON") from error


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_secret_fields(value: Any) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            normalized_key = key.replace("_", "").replace("-", "").lower()
            if any(normalized_key.endswith(name) for name in _SECRET_FIELD_NAMES):
                raise ArtifactValidationError("artifact spec contains a secret-bearing field")
            _reject_secret_fields(child)
    elif isinstance(value, list):
        for child in value:
            _reject_secret_fields(child)


def _close_safely(runner: LoadedYoloRunnerProtocol) -> None:
    with suppress(BaseException):
        runner.close()
