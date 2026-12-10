"""Explicit-lifecycle Ultralytics adapter for packed BGR24 frames."""

import ast
import hashlib
import hmac
import os
import struct
from collections.abc import Callable, Mapping, Sequence
from importlib.metadata import version as distribution_version
from math import isfinite
from pathlib import Path
from threading import Lock

from smartsite_ai.inference.artifacts import VerifiedModelArtifact, _has_link_like_component
from smartsite_ai.inference.yolo import (
    DetectorUnavailableError,
    InferenceResultError,
    RawYoloDetection,
)
from smartsite_ai.ingestion.envelope import FrameEnvelope

_MAX_RAW_DETECTIONS = 1_024
_RAW_RESULT_LIMIT = _MAX_RAW_DETECTIONS + 1
_MAX_PROMPT_EMBEDDING_BYTES = 1_048_576
# Provider construction patches process-global offline guards, including after cancellation.
_PROVIDER_LOAD_LOCK = Lock()

ModelFactory = Callable[[Path], object]
YoloeModelFactory = Callable[
    [Path, tuple[str, ...], tuple[float, ...], tuple[int, int, int]], object
]
ImageFactory = Callable[[FrameEnvelope], object]
ProviderVersionFactory = Callable[[], str]


class UltralyticsYoloRunner:
    """Run a verified local Ultralytics model only after explicit loading.

    ``predict`` mutates provider state and ``Yolo11Detector`` dispatches it with
    the runtime-owned prediction executor. Concurrent calls are not proven safe.
    """

    concurrent_inference_safe = False

    def __init__(
        self,
        *,
        model_factory: ModelFactory | None = None,
        image_factory: ImageFactory | None = None,
        provider_version_factory: ProviderVersionFactory | None = None,
    ) -> None:
        self._model_factory = model_factory or _default_model_factory
        self._image_factory = image_factory or _bgr_image
        self._provider_version_factory = provider_version_factory or _ultralytics_version
        self._model: object | None = None
        self._artifact: VerifiedModelArtifact | None = None

    @property
    def provider_metadata(self) -> dict[str, object]:
        """Return facts read from the loaded provider checkpoint."""

        model = self._model
        if model is None:
            raise DetectorUnavailableError("Ultralytics runner is not loaded")
        return _extract_provider_metadata(model, self._provider_version_factory())

    def load(self, artifact: VerifiedModelArtifact) -> None:
        """Construct the model from an already verified local artifact."""
        if self._model is not None:
            raise DetectorUnavailableError("Ultralytics runner is already loaded")

        try:
            model = self._model_factory(artifact.resolved_path)
        except DetectorUnavailableError:
            raise
        except Exception as error:
            raise DetectorUnavailableError("Ultralytics model construction failed") from error

        self._model = model
        self._artifact = artifact

    def predict(self, frame: FrameEnvelope) -> tuple[RawYoloDetection, ...]:
        """Predict provider-neutral source-frame rows for one BGR24 frame."""
        model = self._model
        artifact = self._artifact
        if model is None or artifact is None:
            raise DetectorUnavailableError("Ultralytics runner is not loaded")
        if frame.pixel_format != "BGR24":
            raise DetectorUnavailableError("Ultralytics runner requires BGR24 frames")

        image = self._image_factory(frame)
        try:
            results = model.predict(
                source=image,
                conf=artifact.confidence_threshold,
                iou=artifact.iou_threshold,
                imgsz=_provider_image_size(artifact.image_size),
                device=artifact.device,
                verbose=False,
            )
        except Exception as error:
            raise DetectorUnavailableError("Ultralytics provider prediction failed") from error

        try:
            return _translate_first_result(
                results, artifact, expected_shape=(frame.height, frame.width)
            )
        except InferenceResultError:
            raise
        except Exception as error:
            raise DetectorUnavailableError(
                "Ultralytics provider returned an invalid result"
            ) from error

    def close(self) -> None:
        """Drop references to the model and its verified artifact."""
        self._model = None
        self._artifact = None


def _provider_image_size(image_size: tuple[int, int]) -> tuple[int, int]:
    """Convert a declared `(width, height)` pair into Ultralytics `[height, width]`."""

    width, height = image_size
    return (height, width)


def _ultralytics_version() -> str:
    return distribution_version("ultralytics")


def _extract_provider_metadata(model: object, provider_version: str) -> dict[str, object]:
    task = getattr(model, "task", None)
    names = getattr(model, "names", None)
    network = getattr(model, "model", None)
    yaml = getattr(network, "yaml", None)
    if not isinstance(yaml, Mapping):
        raise DetectorUnavailableError("Ultralytics checkpoint metadata is unavailable")

    yaml_file = yaml.get("yaml_file")
    yaml_stem = Path(yaml_file).stem if isinstance(yaml_file, str) else ""
    if yaml_stem not in {"yolo11", "yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x"}:
        raise DetectorUnavailableError(
            "Ultralytics checkpoint does not prove a YOLO11 architecture"
        )
    scale = yaml.get("scale")
    if scale not in {"n", "s", "m", "l", "x"}:
        raise DetectorUnavailableError("Ultralytics checkpoint has an invalid YOLO11 variant")
    if yaml_stem != "yolo11" and yaml_stem != f"yolo11{scale}":
        raise DetectorUnavailableError(
            "Ultralytics checkpoint YOLO11 variant metadata is inconsistent"
        )
    if not isinstance(task, str):
        raise DetectorUnavailableError("Ultralytics checkpoint task metadata is unavailable")
    if not isinstance(names, Mapping):
        raise DetectorUnavailableError("Ultralytics checkpoint class metadata is unavailable")

    class_map: dict[str, str] = {}
    for class_id, class_name in names.items():
        if isinstance(class_id, bool) or not isinstance(class_id, int):
            raise DetectorUnavailableError("Ultralytics checkpoint class IDs must be integers")
        if not isinstance(class_name, str):
            raise DetectorUnavailableError("Ultralytics checkpoint class names must be strings")
        class_map[str(class_id)] = class_name

    return {
        "providerName": "ultralytics",
        "providerVersion": provider_version,
        "architecture": "yolo11",
        "variant": scale,
        "task": task,
        "classMap": class_map,
    }


def _default_model_factory(path: Path) -> object:
    """Load one verified checkpoint without provider path rewrite, download, or install."""

    _require_exact_local_file(path)
    try:
        return _load_exact_ultralytics_model(path)
    except DetectorUnavailableError:
        raise
    except Exception as error:
        raise DetectorUnavailableError("Ultralytics model construction failed") from error


def _require_exact_local_file(path: Path) -> None:
    """Reject a verified path that is no longer the exact regular file that was checked."""

    if not path.is_absolute():
        raise DetectorUnavailableError("verified model artifact path must be absolute")
    if path.is_symlink() or not path.is_file():
        raise DetectorUnavailableError("verified model artifact is unavailable")


def _load_exact_ultralytics_model(path: Path) -> object:
    """Construct YOLO from the exact local path with network and auto-install closed."""

    with _PROVIDER_LOAD_LOCK:
        import ultralytics.nn.tasks as tasks
        import ultralytics.utils as ultralytics_utils
        import ultralytics.utils.checks as checks
        import ultralytics.utils.downloads as downloads
        from ultralytics import YOLO

        exact = Path(path)

        def exact_asset(file: str | Path, *_args: object, **_kwargs: object) -> str:
            if _path_key(file) != _path_key(exact):
                raise DetectorUnavailableError("provider requested a different model file")
            _require_exact_local_file(exact)
            return str(exact)

        original_requirements = checks.check_requirements

        def offline_requirements(*args: object, **kwargs: object) -> bool:
            install = bool(kwargs.get("install", True))
            satisfied = original_requirements(*args, **{**kwargs, "install": False})
            if install and satisfied is False:
                raise DetectorUnavailableError(
                    "verified model requires a missing dependency and auto-install is disabled"
                )
            return bool(satisfied)

        previous_autoinstall = os.environ.get("YOLO_AUTOINSTALL")
        original_download = downloads.attempt_download_asset
        original_tasks_requirements = tasks.check_requirements
        original_utils_autoinstall = ultralytics_utils.AUTOINSTALL
        original_checks_autoinstall = checks.AUTOINSTALL
        os.environ["YOLO_AUTOINSTALL"] = "false"
        downloads.attempt_download_asset = exact_asset
        checks.check_requirements = offline_requirements
        tasks.check_requirements = offline_requirements
        ultralytics_utils.AUTOINSTALL = False
        checks.AUTOINSTALL = False
        try:
            _require_exact_local_file(exact)
            return YOLO(exact)
        finally:
            downloads.attempt_download_asset = original_download
            checks.check_requirements = original_requirements
            tasks.check_requirements = original_tasks_requirements
            ultralytics_utils.AUTOINSTALL = original_utils_autoinstall
            checks.AUTOINSTALL = original_checks_autoinstall
            if previous_autoinstall is None:
                os.environ.pop("YOLO_AUTOINSTALL", None)
            else:
                os.environ["YOLO_AUTOINSTALL"] = previous_autoinstall


def _path_key(path: str | Path) -> str:
    """Compare provider paths without resolving links or removing characters."""

    return os.path.normcase(os.path.normpath(str(path)))


def _bgr_image(frame: FrameEnvelope) -> object:
    """Make the read-only provider image view from immutable packed BGR bytes."""
    import numpy as np

    return np.frombuffer(frame.buffer, dtype=np.uint8).reshape((frame.height, frame.width, 3))


def _validate_result_orig_shape(first_result: object, expected_shape: tuple[int, int]) -> None:
    orig_shape = getattr(first_result, "orig_shape", None)
    if orig_shape is None:
        return
    if (
        not isinstance(orig_shape, Sequence)
        or isinstance(orig_shape, (str, bytes, bytearray))
        or len(orig_shape) != 2
    ):
        raise InferenceResultError(
            "Ultralytics provider result orig_shape must be a (height, width) pair"
        )
    parsed_shape = tuple(_integral_value(dim, "orig_shape dimension") for dim in orig_shape)
    if parsed_shape != expected_shape:
        raise InferenceResultError(
            "Ultralytics provider result shape disagrees with source frame dimensions"
        )


def _translate_first_result(
    results: object,
    artifact: VerifiedModelArtifact,
    *,
    expected_shape: tuple[int, int] | None = None,
) -> tuple[RawYoloDetection, ...]:
    first_result = next(iter(results), None)
    if first_result is None:
        return ()
    if expected_shape is not None:
        _validate_result_orig_shape(first_result, expected_shape)

    boxes = first_result.boxes
    if boxes is None:
        return ()
    names = first_result.names
    class_map = dict(artifact.class_map)
    rows: list[RawYoloDetection] = []
    for coordinates, confidence, class_id in zip(
        boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), strict=True
    ):
        if len(rows) == _RAW_RESULT_LIMIT:
            break
        normalized_class_id = _class_id(class_id)
        _verify_class_name(names, normalized_class_id, class_map)
        if not isinstance(coordinates, list) or len(coordinates) != 4:
            raise InferenceResultError("Ultralytics provider box must contain four coordinates")
        x1, y1, x2, y2 = (_finite_float(value, "coordinate") for value in coordinates)
        rows.append(
            RawYoloDetection(
                class_id=normalized_class_id,
                confidence=_finite_float(confidence, "confidence"),
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
            )
        )
    return tuple(rows)


def _integral_value(value: object, label: str) -> int:
    if isinstance(value, bool):
        raise InferenceResultError(f"Ultralytics provider {label} must be an integer")
    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as error:
        raise InferenceResultError(f"Ultralytics provider {label} must be an integer") from error
    if not isfinite(numeric_value) or not numeric_value.is_integer():
        raise InferenceResultError(f"Ultralytics provider {label} must be an integer")
    return int(numeric_value)


def _class_id(value: object) -> int:
    return _integral_value(value, "class ID")


def _finite_float(value: object, label: str) -> float:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as error:
        raise InferenceResultError(f"Ultralytics provider {label} must be numeric") from error
    if not isfinite(numeric_value):
        raise InferenceResultError(f"Ultralytics provider {label} must be finite")
    return numeric_value


def _verify_class_name(names: object, class_id: int, class_map: dict[int, str]) -> None:
    if not isinstance(names, Mapping):
        raise InferenceResultError("Ultralytics provider class names must be a mapping")
    expected_name = class_map.get(class_id)
    provider_name = names.get(class_id)
    if expected_name is None or provider_name != expected_name:
        raise InferenceResultError(
            f"Ultralytics provider class name disagrees for class ID {class_id}"
        )


class UltralyticsYoloePresentOnlyRunner:
    """Offline, clip-free YOLOE runner using a pinned .pt checkpoint and .npy text embeddings."""

    concurrent_inference_safe = False

    def __init__(
        self,
        *,
        prompt_embedding_path: Path,
        prompt_embedding_sha256: str,
        prompt_names: tuple[str, ...],
        model_factory: YoloeModelFactory | None = None,
        image_factory: ImageFactory | None = None,
        provider_version_factory: ProviderVersionFactory | None = None,
    ) -> None:
        self._prompt_embedding_path = Path(prompt_embedding_path)
        self._prompt_embedding_sha256 = prompt_embedding_sha256
        self._prompt_names = tuple(prompt_names)
        self._model_factory = model_factory or _default_yoloe_model_factory
        self._image_factory = image_factory or _bgr_image
        self._provider_version_factory = provider_version_factory or _ultralytics_version
        self._model: object | None = None
        self._artifact: VerifiedModelArtifact | None = None

    @property
    def provider_metadata(self) -> dict[str, object]:
        model = self._model
        if model is None:
            raise DetectorUnavailableError("Ultralytics YOLOE runner is not loaded")
        return _extract_yoloe_provider_metadata(model, self._provider_version_factory())

    def load(self, artifact: VerifiedModelArtifact) -> None:
        if self._model is not None:
            raise DetectorUnavailableError("Ultralytics YOLOE runner is already loaded")
        values, shape = _read_verified_prompt_embedding_npy(
            self._prompt_embedding_path,
            expected_sha256=self._prompt_embedding_sha256,
            expected_prompt_count=len(self._prompt_names),
        )
        try:
            model = self._model_factory(artifact.resolved_path, self._prompt_names, values, shape)
        except DetectorUnavailableError:
            raise
        except Exception as error:
            raise DetectorUnavailableError("Ultralytics YOLOE construction failed") from error
        self._model = model
        self._artifact = artifact

    def predict(self, frame: FrameEnvelope) -> tuple[RawYoloDetection, ...]:
        model = self._model
        artifact = self._artifact
        if model is None or artifact is None:
            raise DetectorUnavailableError("Ultralytics YOLOE runner is not loaded")
        if frame.pixel_format != "BGR24":
            raise DetectorUnavailableError("Ultralytics YOLOE runner requires BGR24 frames")
        image = self._image_factory(frame)
        try:
            results = model.predict(
                source=image,
                conf=artifact.confidence_threshold,
                iou=artifact.iou_threshold,
                imgsz=_provider_image_size(artifact.image_size),
                device=artifact.device,
                verbose=False,
            )
        except Exception as error:
            raise DetectorUnavailableError("Ultralytics YOLOE prediction failed") from error
        try:
            return _translate_first_result(
                results, artifact, expected_shape=(frame.height, frame.width)
            )
        except InferenceResultError:
            raise
        except Exception as error:
            raise DetectorUnavailableError(
                "Ultralytics YOLOE provider returned an invalid result"
            ) from error

    def close(self) -> None:
        self._model = None
        self._artifact = None


def _read_verified_prompt_embedding_npy(
    path: Path, *, expected_sha256: str, expected_prompt_count: int
) -> tuple[tuple[float, ...], tuple[int, int, int]]:
    """Read and validate a standard little-endian float32/float16 .npy tensor without pickle."""
    if not path.is_absolute():
        raise DetectorUnavailableError("prompt embedding path must be absolute")
    try:
        if _has_link_like_component(path):
            raise DetectorUnavailableError(
                "prompt embedding path must not traverse a symlink, junction, or reparse point"
            )
    except DetectorUnavailableError:
        raise
    except OSError as error:
        raise DetectorUnavailableError(
            "prompt embedding path boundary cannot be inspected"
        ) from error
    if not path.exists() or not path.is_file():
        raise DetectorUnavailableError("prompt embedding file is unavailable")
    try:
        resolved_path = path.resolve(strict=True)
        with resolved_path.open("rb") as embedding_file:
            raw = embedding_file.read(_MAX_PROMPT_EMBEDDING_BYTES + 1)
    except OSError as error:
        raise DetectorUnavailableError("prompt embedding file cannot be read") from error
    if len(raw) > _MAX_PROMPT_EMBEDDING_BYTES:
        raise DetectorUnavailableError("prompt embedding file exceeds 1 MiB limit")

    if not hmac.compare_digest(expected_sha256, hashlib.sha256(raw).hexdigest()):
        raise DetectorUnavailableError("prompt embedding SHA-256 mismatch")
    if len(raw) < 10 or raw[:6] != b"\x93NUMPY":
        raise DetectorUnavailableError("prompt embedding is not a valid .npy file")
    major, minor = raw[6], raw[7]
    if (major, minor) == (1, 0):
        header_len = struct.unpack_from("<H", raw, 8)[0]
        header_start = 10
    elif (major, minor) == (2, 0) and len(raw) >= 12:
        header_len = struct.unpack_from("<I", raw, 8)[0]
        header_start = 12
    else:
        raise DetectorUnavailableError("unsupported .npy format version")
    data_start = header_start + header_len
    if data_start > len(raw):
        raise DetectorUnavailableError("truncated .npy header")
    try:
        header = ast.literal_eval(raw[header_start:data_start].decode("latin1").strip())
    except (SyntaxError, ValueError, UnicodeDecodeError) as error:
        raise DetectorUnavailableError("invalid .npy header metadata") from error
    if not isinstance(header, dict):
        raise DetectorUnavailableError("invalid .npy header structure")
    if header.get("fortran_order") is not False:
        raise DetectorUnavailableError("prompt embedding must use C-contiguous order")
    descr = header.get("descr")
    if descr == "<f4":
        fmt_char, itemsize = "f", 4
    elif descr == "<f2":
        fmt_char, itemsize = "e", 2
    else:
        raise DetectorUnavailableError(
            "prompt embedding dtype must be little-endian float32/float16"
        )
    shape = header.get("shape")
    if (
        not isinstance(shape, tuple)
        or len(shape) != 3
        or any(isinstance(dim, bool) or not isinstance(dim, int) for dim in shape)
        or shape[0] != 1
        or shape[1] != expected_prompt_count
        or not 1 <= shape[2] <= 4096
    ):
        raise DetectorUnavailableError(
            f"prompt embedding shape must be (1, {expected_prompt_count}, D)"
        )
    count = shape[0] * shape[1] * shape[2]
    payload = raw[data_start:]
    if len(payload) != count * itemsize:
        raise DetectorUnavailableError("prompt embedding byte size does not match shape")
    values = struct.unpack(f"<{count}{fmt_char}", payload)
    if not all(isfinite(value) for value in values):
        raise DetectorUnavailableError("prompt embedding contains non-finite values")
    return tuple(float(value) for value in values), (shape[0], shape[1], shape[2])


def _extract_yoloe_provider_metadata(model: object, provider_version: str) -> dict[str, object]:
    task = getattr(model, "task", None)
    names = getattr(model, "names", None)
    network = getattr(model, "model", None)
    yaml = getattr(network, "yaml", None)
    if not isinstance(yaml, Mapping):
        raise DetectorUnavailableError("Ultralytics YOLOE checkpoint metadata is unavailable")
    scale = yaml.get("scale")
    if scale not in {"n", "s", "m", "l", "x"}:
        raise DetectorUnavailableError("Ultralytics YOLOE checkpoint has an invalid variant")
    yaml_file = yaml.get("yaml_file")
    yaml_stem = Path(yaml_file).stem if isinstance(yaml_file, str) else ""
    valid_stems = {"yoloe-11", "yoloe-11-seg", f"yoloe-11{scale}", f"yoloe-11{scale}-seg"}
    if yaml_stem not in valid_stems:
        raise DetectorUnavailableError(
            "Ultralytics checkpoint does not prove a YOLOE-11 architecture"
        )
    if task not in {"detect", "segment"}:
        raise DetectorUnavailableError("Ultralytics YOLOE task metadata is invalid")
    if not isinstance(names, Mapping):
        raise DetectorUnavailableError("Ultralytics YOLOE class metadata is unavailable")
    class_map: dict[str, str] = {}
    for class_id, class_name in names.items():
        if isinstance(class_id, bool) or not isinstance(class_id, int):
            raise DetectorUnavailableError("Ultralytics YOLOE class IDs must be integers")
        if not isinstance(class_name, str):
            raise DetectorUnavailableError("Ultralytics YOLOE class names must be strings")
        class_map[str(class_id)] = class_name
    return {
        "providerName": "ultralytics",
        "providerVersion": provider_version,
        "architecture": "yoloe11",
        "variant": scale,
        "task": task,
        "classMap": class_map,
    }


def _default_yoloe_model_factory(
    path: Path,
    prompt_names: tuple[str, ...],
    embedding_values: tuple[float, ...],
    embedding_shape: tuple[int, int, int],
) -> object:
    """Load verified YOLOE checkpoint and bind pre-extracted embeddings offline (clip-free)."""
    _require_exact_local_file(path)
    with _PROVIDER_LOAD_LOCK:
        import torch
        import ultralytics.nn.tasks as tasks
        import ultralytics.utils as ultralytics_utils
        import ultralytics.utils.checks as checks
        import ultralytics.utils.downloads as downloads
        from ultralytics import YOLOE

        exact = Path(path)

        def exact_asset(file: str | Path, *_args: object, **_kwargs: object) -> str:
            if _path_key(file) != _path_key(exact):
                raise DetectorUnavailableError("provider requested a different model file")
            _require_exact_local_file(exact)
            return str(exact)

        original_requirements = checks.check_requirements

        def offline_requirements(*args: object, **kwargs: object) -> bool:
            install = bool(kwargs.get("install", True))
            satisfied = original_requirements(*args, **{**kwargs, "install": False})
            if install and satisfied is False:
                raise DetectorUnavailableError(
                    "verified model requires a missing dependency and auto-install is disabled"
                )
            return bool(satisfied)

        previous_autoinstall = os.environ.get("YOLO_AUTOINSTALL")
        previous_offline = os.environ.get("YOLO_OFFLINE")
        original_download = downloads.attempt_download_asset
        original_tasks_requirements = tasks.check_requirements
        original_utils_autoinstall = ultralytics_utils.AUTOINSTALL
        original_checks_autoinstall = checks.AUTOINSTALL
        os.environ["YOLO_AUTOINSTALL"] = "false"
        os.environ["YOLO_OFFLINE"] = "true"
        downloads.attempt_download_asset = exact_asset
        checks.check_requirements = offline_requirements
        tasks.check_requirements = offline_requirements
        ultralytics_utils.AUTOINSTALL = False
        checks.AUTOINSTALL = False
        try:
            _require_exact_local_file(exact)
            model = YOLOE(exact)
            pe_tensor = torch.tensor(embedding_values, dtype=torch.float32).reshape(embedding_shape)
            model.set_classes(list(prompt_names), pe_tensor)
            return model
        finally:
            downloads.attempt_download_asset = original_download
            checks.check_requirements = original_requirements
            tasks.check_requirements = original_tasks_requirements
            ultralytics_utils.AUTOINSTALL = original_utils_autoinstall
            checks.AUTOINSTALL = original_checks_autoinstall
            if previous_autoinstall is None:
                os.environ.pop("YOLO_AUTOINSTALL", None)
            else:
                os.environ["YOLO_AUTOINSTALL"] = previous_autoinstall
            if previous_offline is None:
                os.environ.pop("YOLO_OFFLINE", None)
            else:
                os.environ["YOLO_OFFLINE"] = previous_offline
