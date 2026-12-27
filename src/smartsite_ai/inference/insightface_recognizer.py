"""Opt-in face inference; Backend PostgreSQL owns encrypted enrollment templates."""

import asyncio
import gc
import hashlib
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet, InvalidToken

from smartsite_ai.config import Settings
from smartsite_ai.inference.enrollment_quality import (
    QUALITY_ACCEPTED,
    CaptureTarget,
    assess_enrollment_jpeg,
)
from smartsite_ai.inference.gate_continuity import GateContinuity
from smartsite_ai.inference.identity import (
    EncryptedFaceTemplate,
    FaceEnrollmentRequest,
    FaceEnrollmentResult,
    FaceRecognizerProtocol,
    FaceVerificationFrame,
    FaceVerificationResult,
    UnavailableFaceRecognizer,
)

_LOGGER = logging.getLogger(__name__)
_MODEL_NAME = "buffalo_l"
_MODEL_VERSION = "insightface-buffalo_l-public-demo"
_MODEL_FILES = ("det_10g.onnx", "w600k_r50.onnx")
_DET_SIZE = (640, 640)
_DET_THRESH = 0.5


class TemplateCipher:
    """Encrypt for PostgreSQL; never read or write local template files."""

    def __init__(self, key: str) -> None:
        self._fernet = Fernet(key.encode("ascii"))

    def encrypt(self, reference: str, embedding: list[float]) -> str:
        payload = {"reference": reference, "modelVersion": _MODEL_VERSION, "embedding": embedding}
        return self._fernet.encrypt(
            json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
        ).decode("ascii")

    def decrypt(self, template: EncryptedFaceTemplate) -> tuple[str, list[float]]:
        try:
            data = json.loads(self._fernet.decrypt(template.encrypted_template.encode("ascii")))
        except (InvalidToken, UnicodeError, ValueError) as exc:
            raise RuntimeError("face template cannot be decrypted") from exc
        if not isinstance(data, dict):
            raise RuntimeError("face template is malformed")
        reference, embedding = data.get("reference"), data.get("embedding")
        if (
            not isinstance(reference, str)
            or hashlib.sha256(reference.encode("utf-8")).hexdigest()
            != template.profile_reference_hash
            or data.get("modelVersion") != _MODEL_VERSION
            or not isinstance(embedding, list)
            or not 1 <= len(embedding) <= 512
            or not all(type(item) in (float, int) and math.isfinite(item) for item in embedding)
            or _normalize(embedding) is None
        ):
            raise RuntimeError("face template is malformed or incompatible")
        return reference, embedding


class InsightFaceDemoRecognizer:
    capability_status = "configured_demo"
    capability_reason = (
        "Academic/non-commercial InsightFace demo with encrypted database templates. "
        "Model loads lazily; no liveness detection or production authorization claim."
    )

    def __init__(
        self, model_root: Path, cipher: TemplateCipher, threshold: float, *, fast_cpu: bool = False
    ) -> None:
        self._model_root = model_root
        self._fast_cpu = fast_cpu
        self._cipher = cipher
        self._threshold = threshold
        self._analysis: Any | None = None
        self._load_lock = asyncio.Lock()
        self._continuity = GateContinuity()
        self._presence_lock = asyncio.Lock()

    async def enroll(self, request: FaceEnrollmentRequest) -> FaceEnrollmentResult:
        try:
            for sample, target in zip(request.samples, ("front", "left", "right"), strict=True):
                reason = await self._quality(sample.content, target)
                if reason != QUALITY_ACCEPTED:
                    return FaceEnrollmentResult(
                        enrollment_id=request.enrollment_id,
                        status="QUALITY_FAILED",
                        reason_code=reason,
                    )
            embeddings = [await self._embedding(sample.content) for sample in request.samples]
        except (RuntimeError, AttributeError, ValueError):
            return FaceEnrollmentResult(
                enrollment_id=request.enrollment_id,
                status="AI_UNAVAILABLE",
                reason_code="FACE_MODEL_UNAVAILABLE",
            )
        if any(embedding is None for embedding in embeddings):
            return FaceEnrollmentResult(
                enrollment_id=request.enrollment_id,
                status="QUALITY_FAILED",
                reason_code="FACE_QUALITY_INSUFFICIENT",
            )
        if any(_cosine(embeddings[0], embedding) < self._threshold for embedding in embeddings[1:]):
            return FaceEnrollmentResult(
                enrollment_id=request.enrollment_id,
                status="QUALITY_FAILED",
                reason_code="FACE_SAMPLES_INCONSISTENT",
            )
        centroid = _normalize([sum(items) / len(items) for items in zip(*embeddings, strict=True)])
        if centroid is None:
            return FaceEnrollmentResult(
                enrollment_id=request.enrollment_id,
                status="QUALITY_FAILED",
                reason_code="FACE_QUALITY_INSUFFICIENT",
            )
        reference = f"fp_{request.enrollment_id.hex}"
        return FaceEnrollmentResult(
            enrollment_id=request.enrollment_id,
            status="ENROLLED",
            model_version=_MODEL_VERSION,
            profile_reference=reference,
            encrypted_template=self._cipher.encrypt(reference, centroid),
            reason_code="ENROLLED",
        )

    async def verify(self, frame: FaceVerificationFrame) -> FaceVerificationResult:
        if frame.gate_presence_session is not None:
            async with self._presence_lock:
                try:
                    reason = await self._quality(frame.content, None)
                    if reason == "FACE_NOT_FOUND":
                        self._continuity.absent(frame.gate_presence_session, time.monotonic())
                    if reason == QUALITY_ACCEPTED:
                        asyncio.get_running_loop().call_later(
                            30, lambda: self._continuity.expire(time.monotonic())
                        )
                        embedding = await self._embedding(frame.content)
                        reason = (
                            self._continuity.observe(
                                frame.gate_presence_session, embedding, time.monotonic()
                            )
                            if embedding is not None
                            else "FACE_QUALITY_INSUFFICIENT"
                        )
                    return FaceVerificationResult(
                        verification_id=frame.verification_id,
                        status="UNKNOWN"
                        if reason.startswith("FACE_PRESENCE_")
                        else "QUALITY_FAILED",
                        reason_code=reason,
                    )
                except (RuntimeError, AttributeError, ValueError):
                    return FaceVerificationResult(
                        verification_id=frame.verification_id,
                        status="AI_UNAVAILABLE",
                        reason_code="FACE_MODEL_UNAVAILABLE",
                    )
        if frame.enrollment_target is not None:
            try:
                reason = await self._quality(frame.content, frame.enrollment_target)
            except (RuntimeError, AttributeError, ValueError):
                return FaceVerificationResult(
                    verification_id=frame.verification_id,
                    status="AI_UNAVAILABLE",
                    reason_code="FACE_MODEL_UNAVAILABLE",
                )
            return FaceVerificationResult(
                verification_id=frame.verification_id,
                status="UNKNOWN" if reason == QUALITY_ACCEPTED else "QUALITY_FAILED",
                reason_code=reason,
            )
        try:
            embedding = await self._embedding(frame.content)
            templates = [self._cipher.decrypt(template) for template in frame.templates]
        except RuntimeError:
            return FaceVerificationResult(
                verification_id=frame.verification_id,
                status="AI_UNAVAILABLE",
                reason_code="FACE_MODEL_OR_TEMPLATE_UNAVAILABLE",
            )
        if embedding is None:
            return FaceVerificationResult(
                verification_id=frame.verification_id,
                status="QUALITY_FAILED",
                model_version=_MODEL_VERSION,
                reason_code="FACE_QUALITY_INSUFFICIENT",
            )
        if not templates:
            return FaceVerificationResult(
                verification_id=frame.verification_id,
                status="UNKNOWN",
                model_version=_MODEL_VERSION,
                reason_code="NO_ENROLLMENTS",
            )
        try:
            scores = sorted(
                ((reference, _cosine(embedding, template)) for reference, template in templates),
                key=lambda entry: entry[1],
                reverse=True,
            )
        except RuntimeError:
            return FaceVerificationResult(
                verification_id=frame.verification_id,
                status="AI_UNAVAILABLE",
                reason_code="FACE_TEMPLATE_INCOMPATIBLE",
            )
        reference, score = scores[0]
        if score < self._threshold or (len(scores) > 1 and scores[1][1] >= self._threshold):
            return FaceVerificationResult(
                verification_id=frame.verification_id,
                status="LOW_CONFIDENCE",
                model_version=_MODEL_VERSION,
                reason_code="FACE_MATCH_UNCERTAIN",
            )
        return FaceVerificationResult(
            verification_id=frame.verification_id,
            status="MATCHED",
            model_version=_MODEL_VERSION,
            candidate_profile_reference=reference,
            score_band="HIGH" if score >= self._threshold + 0.12 else "MEDIUM",
            reason_code="FACE_MATCHED_DEMO",
        )

    async def _embedding(self, jpeg: bytes) -> list[float] | None:
        analysis = await self._analysis_instance()
        try:
            return await asyncio.to_thread(_embedding_from_jpeg, analysis, jpeg)
        except asyncio.CancelledError:
            raise
        except RuntimeError:
            raise
        except Exception as exc:
            _LOGGER.warning(
                "InsightFace embedding inference failed error_class=%s", type(exc).__name__
            )
            raise RuntimeError("InsightFace inference failed") from exc

    async def _quality(self, jpeg: bytes, target: CaptureTarget | None) -> str:
        analysis = await self._analysis_instance()
        try:
            return await asyncio.to_thread(assess_enrollment_jpeg, analysis, jpeg, target)
        except asyncio.CancelledError:
            raise
        except RuntimeError:
            raise
        except Exception as exc:
            _LOGGER.warning(
                "InsightFace quality inference failed error_class=%s", type(exc).__name__
            )
            raise RuntimeError("InsightFace inference failed") from exc

    async def _analysis_instance(self) -> Any:
        if self._analysis is not None:
            return self._analysis
        async with self._load_lock:
            if self._analysis is not None:
                return self._analysis
            model_directory = self._model_root / "models" / _MODEL_NAME
            if not all((model_directory / item).is_file() for item in _MODEL_FILES):
                raise RuntimeError("required InsightFace model artifacts are not installed")
            try:
                loaded = await asyncio.to_thread(
                    _load_analysis, self._model_root, fast_cpu=self._fast_cpu
                )
            except asyncio.CancelledError:
                raise
            except RuntimeError:
                raise
            except Exception as exc:
                _LOGGER.warning("InsightFace model load failed error_class=%s", type(exc).__name__)
                raise RuntimeError("InsightFace model failed to load") from exc
            self._analysis = loaded
            return self._analysis


class _BoundedFaceAnalysis:
    """Run only configured detection and recognition ONNX sessions (same buffalo_l models)."""

    def __init__(self, *, det_model: Any, rec_model: Any, face_cls: Any) -> None:
        self._det_model = det_model
        self._rec_model = rec_model
        self._face_cls = face_cls

    def get(self, img: Any, max_num: int = 0) -> list[Any]:
        bboxes, kpss = self._det_model.detect(img, max_num=max_num, metric="default")
        if bboxes.shape[0] == 0:
            return []
        faces: list[Any] = []
        for index in range(bboxes.shape[0]):
            bbox = bboxes[index, 0:4]
            det_score = bboxes[index, 4]
            kps = kpss[index] if kpss is not None else None
            face = self._face_cls(bbox=bbox, kps=kps, det_score=det_score)
            self._rec_model.get(img, face)
            faces.append(face)
        return faces


def _build_onnx_session_options(ort: Any, *, fast_cpu: bool) -> Any:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3 if fast_cpu else 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if fast_cpu
        else ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    )
    if fast_cpu:
        # Keep detector and recognizer threads asleep between camera samples.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return options


def _load_analysis(model_root: Path, *, fast_cpu: bool) -> Any:
    import onnxruntime as ort
    from insightface.app.common import Face
    from insightface.model_zoo.arcface_onnx import ArcFaceONNX
    from insightface.model_zoo.retinaface import RetinaFace

    ort.set_default_logger_severity(3)
    model_directory = model_root / "models" / _MODEL_NAME
    det_path = model_directory / _MODEL_FILES[0]
    rec_path = model_directory / _MODEL_FILES[1]

    session_options = _build_onnx_session_options(ort, fast_cpu=fast_cpu)
    providers = ["CPUExecutionProvider"]

    # Open only det_10g and w600k_r50 with low-memory CPU SessionOptions; FaceAnalysis.__init__
    # ignores sess_options and transiently loads every unused buffalo_l ONNX file first.
    det_session = ort.InferenceSession(
        str(det_path), sess_options=session_options, providers=providers
    )
    det_model = RetinaFace(model_file=str(det_path), session=det_session)
    # ctx_id=0 keeps the already-bound CPUExecutionProvider session without re-initializing it.
    det_model.prepare(0, input_size=_DET_SIZE, det_thresh=_DET_THRESH)

    rec_session = ort.InferenceSession(
        str(rec_path), sess_options=session_options, providers=providers
    )
    rec_model = ArcFaceONNX(model_file=str(rec_path), session=rec_session)
    gc.collect()
    return _BoundedFaceAnalysis(det_model=det_model, rec_model=rec_model, face_cls=Face)


def _embedding_from_jpeg(analysis: Any, jpeg: bytes) -> list[float] | None:
    import cv2
    import numpy as np

    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None
    faces = analysis.get(image)
    if len(faces) != 1 or float(faces[0].det_score) < 0.70:
        return None
    return _normalize([float(value) for value in faces[0].normed_embedding])


def _normalize(values: list[float]) -> list[float] | None:
    length = math.sqrt(sum(value * value for value in values))
    return (
        None if not math.isfinite(length) or length == 0.0 else [value / length for value in values]
    )


def _cosine(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise RuntimeError("face template dimensions do not match configured model")
    return sum(a * b for a, b in zip(left, right, strict=True))


def build_face_recognizer(settings: Settings) -> FaceRecognizerProtocol:
    if not settings.identity_demo_mode or settings.identity_model_root is None:
        return UnavailableFaceRecognizer()
    if (
        not settings.identity_model_root.is_absolute()
        or settings.identity_template_encryption_key is None
    ):
        return UnavailableFaceRecognizer()
    try:
        cipher = TemplateCipher(settings.identity_template_encryption_key.get_secret_value())
    except (ValueError, UnicodeEncodeError):
        return UnavailableFaceRecognizer()
    return InsightFaceDemoRecognizer(
        settings.identity_model_root,
        cipher,
        settings.identity_match_threshold,
        fast_cpu=settings.identity_fast_cpu,
    )
