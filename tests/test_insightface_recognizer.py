import asyncio
import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from cryptography.fernet import Fernet

from smartsite_ai.config import Settings
from smartsite_ai.inference.identity import UnavailableFaceRecognizer
from smartsite_ai.inference.insightface_recognizer import (
    InsightFaceDemoRecognizer,
    TemplateCipher,
    build_face_recognizer,
)


def test_database_template_encrypts_embeddings_without_writing_a_file(tmp_path: Path) -> None:
    from smartsite_ai.inference.identity import EncryptedFaceTemplate

    cipher = TemplateCipher(Fernet.generate_key().decode("ascii"))
    encrypted = cipher.encrypt("fp_demo", [0.6, 0.8])
    template = EncryptedFaceTemplate(
        profile_reference_hash=hashlib.sha256(b"fp_demo").hexdigest(),
        encrypted_template=encrypted,
    )
    assert cipher.decrypt(template) == ("fp_demo", [0.6, 0.8])
    assert "fp_demo" not in encrypted
    assert list(tmp_path.iterdir()) == []


def test_demo_recognizer_requires_explicit_private_configuration(tmp_path: Path) -> None:
    disabled = build_face_recognizer(Settings(_env_file=None))
    missing_key = build_face_recognizer(
        Settings(identity_demo_mode=True, identity_model_root=tmp_path, _env_file=None)
    )

    assert isinstance(disabled, UnavailableFaceRecognizer)
    assert isinstance(missing_key, UnavailableFaceRecognizer)


def test_demo_recognizer_is_configured_without_loading_or_downloading_model(tmp_path: Path) -> None:
    recognizer = build_face_recognizer(
        Settings(
            identity_demo_mode=True,
            identity_model_root=tmp_path,
            identity_template_encryption_key=Fernet.generate_key().decode("ascii"),
            _env_file=None,
        )
    )

    assert isinstance(recognizer, InsightFaceDemoRecognizer)


def test_enrollment_can_be_matched_after_ai_restart_using_database_ciphertext(
    tmp_path, monkeypatch
):
    from smartsite_ai.inference.identity import (
        EncryptedFaceTemplate,
        FaceEnrollmentRequest,
        FaceEnrollmentSample,
        FaceVerificationFrame,
    )

    key = Fernet.generate_key().decode("ascii")
    cipher = TemplateCipher(key)
    first = InsightFaceDemoRecognizer(tmp_path, cipher, 0.45)

    async def embedding(_self, _jpeg):
        return [0.6, 0.8]

    async def quality(_self, _jpeg, _target):
        return "FACE_QUALITY_ACCEPTED"

    monkeypatch.setattr(InsightFaceDemoRecognizer, "_embedding", embedding)
    monkeypatch.setattr(InsightFaceDemoRecognizer, "_quality", quality)
    enrollment_id = uuid4()
    samples = tuple(
        FaceEnrollmentSample(
            verification_id=enrollment_id,
            captured_at=datetime.now(UTC),
            mime_type="image/jpeg",
            content=b"synthetic-jpeg",
            sample_index=index,
        )
        for index in (1, 2, 3)
    )
    result = asyncio.run(
        first.enroll(FaceEnrollmentRequest(enrollment_id=enrollment_id, samples=samples))
    )
    assert result.status == "ENROLLED"
    stored = EncryptedFaceTemplate(
        profile_reference_hash=hashlib.sha256(result.profile_reference.encode()).hexdigest(),
        encrypted_template=result.encrypted_template,
    )
    restarted = InsightFaceDemoRecognizer(tmp_path, TemplateCipher(key), 0.45)
    frame = FaceVerificationFrame(
        verification_id=uuid4(),
        captured_at=datetime.now(UTC),
        mime_type="image/jpeg",
        content=b"synthetic-jpeg",
        templates=(stored,),
    )
    matched = asyncio.run(restarted.verify(frame))
    assert matched.status == "MATCHED"
    assert matched.candidate_profile_reference == result.profile_reference
    assert list(tmp_path.iterdir()) == []
    assert "encrypted_template" not in result.model_dump()
    assert "templates" not in frame.model_dump()
    without_database = asyncio.run(restarted.verify(frame.model_copy(update={"templates": ()})))
    assert without_database.status == "UNKNOWN"
    assert without_database.model_version == "insightface-buffalo_l-public-demo"
    wrong_key = InsightFaceDemoRecognizer(
        tmp_path, TemplateCipher(Fernet.generate_key().decode()), 0.45
    )
    assert asyncio.run(wrong_key.verify(frame)).status == "AI_UNAVAILABLE"


@pytest.mark.parametrize("failure", ["pose", "identity"])
def test_enrollment_rechecks_pose_and_same_identity_before_creating_template(
    tmp_path, monkeypatch, failure
):
    from smartsite_ai.inference.identity import FaceEnrollmentRequest, FaceEnrollmentSample

    recognizer = InsightFaceDemoRecognizer(
        tmp_path, TemplateCipher(Fernet.generate_key().decode()), 0.45
    )
    checked = []

    async def quality(_jpeg, target):
        checked.append(target)
        return (
            "FACE_POSE_LEFT_REQUIRED"
            if failure == "pose" and target == "left"
            else "FACE_QUALITY_ACCEPTED"
        )

    async def embedding(jpeg):
        assert failure != "pose", "Rejected quality must not create an embedding"
        return [1.0, 0.0] if jpeg == b"1" else [0.0, 1.0]

    monkeypatch.setattr(recognizer, "_quality", quality)
    monkeypatch.setattr(recognizer, "_embedding", embedding)
    enrollment_id = uuid4()
    samples = tuple(
        FaceEnrollmentSample(
            verification_id=enrollment_id,
            captured_at=datetime.now(UTC),
            mime_type="image/jpeg",
            content=str(index).encode(),
            sample_index=index,
        )
        for index in (1, 2, 3)
    )
    result = asyncio.run(
        recognizer.enroll(FaceEnrollmentRequest(enrollment_id=enrollment_id, samples=samples))
    )
    assert checked == (["front", "left"] if failure == "pose" else ["front", "left", "right"])
    assert result.status == "QUALITY_FAILED"
    assert result.reason_code == (
        "FACE_POSE_LEFT_REQUIRED" if failure == "pose" else "FACE_SAMPLES_INCONSISTENT"
    )
    assert result.encrypted_template is None
    assert result.profile_reference is None


def test_cipher_rejects_template_swaps_corruption_and_incompatible_dimensions(
    tmp_path, monkeypatch
):
    from smartsite_ai.inference.identity import EncryptedFaceTemplate, FaceVerificationFrame

    cipher = TemplateCipher(Fernet.generate_key().decode())
    token = cipher.encrypt("profile1", [0.6, 0.8])
    with pytest.raises(RuntimeError):
        cipher.decrypt(
            EncryptedFaceTemplate(profile_reference_hash="a" * 64, encrypted_template=token)
        )
    with pytest.raises(RuntimeError):
        cipher.decrypt(
            EncryptedFaceTemplate(
                profile_reference_hash=hashlib.sha256(b"profile1").hexdigest(),
                encrypted_template="a" * 120,
            )
        )

    async def embedding(_self, _jpeg):
        return [1.0, 0.0, 0.0]

    monkeypatch.setattr(InsightFaceDemoRecognizer, "_embedding", embedding)
    template = EncryptedFaceTemplate(
        profile_reference_hash=hashlib.sha256(b"profile1").hexdigest(), encrypted_template=token
    )
    frame = FaceVerificationFrame(
        verification_id=uuid4(),
        captured_at=datetime.now(UTC),
        mime_type="image/jpeg",
        content=b"fake",
        templates=(template,),
    )
    assert (
        asyncio.run(InsightFaceDemoRecognizer(tmp_path, cipher, 0.45).verify(frame)).status
        == "AI_UNAVAILABLE"
    )


class _FakeOnnxRuntimeException(Exception):
    """Simulates onnxruntime.capi.onnxruntime_pybind11_state.RuntimeException (not RuntimeError)."""


def _create_fake_buffalo_dir(model_root: Path) -> Path:
    model_dir = model_root / "models" / "buffalo_l"
    model_dir.mkdir(parents=True)
    for name in (
        "1k3d68.onnx",
        "2d106det.onnx",
        "det_10g.onnx",
        "genderage.onnx",
        "w600k_r50.onnx",
    ):
        (model_dir / name).write_bytes(b"synthetic-onnx")
    return model_dir


@pytest.mark.parametrize("fast_cpu", [False, True])
def test_load_analysis_configures_bounded_cpu_and_skips_unused_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fast_cpu: bool
) -> None:
    import sys
    import types

    model_dir = _create_fake_buffalo_dir(tmp_path)

    class _FakeExecutionMode:
        ORT_SEQUENTIAL = "ORT_SEQUENTIAL"

    class _FakeGraphOptimizationLevel:
        ORT_DISABLE_ALL = "ORT_DISABLE_ALL"
        ORT_ENABLE_BASIC = "ORT_ENABLE_BASIC"
        ORT_ENABLE_ALL = "ORT_ENABLE_ALL"

    class _FakeSessionOptions:
        def __init__(self) -> None:
            self.intra_op_num_threads = 0
            self.inter_op_num_threads = 0
            self.execution_mode = None
            self.enable_cpu_mem_arena = True
            self.enable_mem_pattern = True
            self.graph_optimization_level = _FakeGraphOptimizationLevel.ORT_ENABLE_ALL
            self.config: dict[str, str] = {}

        def add_session_config_entry(self, key: str, value: str) -> None:
            self.config[key] = value

    created_sessions: list[tuple[str, Any, list[str]]] = []
    severity_calls: list[int] = []

    class _FakeInferenceSession:
        def __init__(
            self,
            path: str,
            sess_options: Any = None,
            providers: list[str] | None = None,
        ) -> None:
            self.path = path
            self.sess_options = sess_options
            self.providers = list(providers or [])
            created_sessions.append((path, sess_options, self.providers))

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.ExecutionMode = _FakeExecutionMode  # type: ignore[attr-defined]
    fake_ort.GraphOptimizationLevel = _FakeGraphOptimizationLevel  # type: ignore[attr-defined]
    fake_ort.SessionOptions = _FakeSessionOptions  # type: ignore[attr-defined]
    fake_ort.InferenceSession = _FakeInferenceSession  # type: ignore[attr-defined]
    fake_ort.set_default_logger_severity = lambda level: severity_calls.append(level)  # type: ignore[attr-defined]

    det_prepare_calls: list[tuple[int, dict[str, Any]]] = []
    rec_init_calls: list[tuple[str, Any]] = []

    class _FakeFace(dict):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.__dict__.update(kwargs)

    class _FakeRetinaFace:
        def __init__(self, model_file: str, session: Any) -> None:
            self.model_file = model_file
            self.session = session

        def prepare(self, ctx_id: int, **kwargs: Any) -> None:
            det_prepare_calls.append((ctx_id, kwargs))

        def detect(self, _img: Any, max_num: int = 0, metric: str = "default") -> Any:
            assert max_num == 0
            assert metric == "default"

            class _FakeBoxes:
                shape = (1, 5)

                def __getitem__(self, key: Any) -> Any:
                    row, col = key
                    assert row == 0
                    if col == slice(0, 4):
                        return [10.0, 20.0, 210.0, 220.0]
                    return 0.95

            return _FakeBoxes(), [[[1.0, 2.0]] * 5]

    class _FakeArcFaceONNX:
        def __init__(self, model_file: str, session: Any) -> None:
            self.model_file = model_file
            self.session = session
            rec_init_calls.append((model_file, session))

        def get(self, _img: Any, face: Any) -> list[float]:
            face.embedding = [0.6, 0.8]
            face.normed_embedding = [0.6, 0.8]
            return face.embedding

    fake_insightface = types.ModuleType("insightface")
    fake_app = types.ModuleType("insightface.app")
    fake_common = types.ModuleType("insightface.app.common")
    fake_common.Face = _FakeFace  # type: ignore[attr-defined]
    fake_mz = types.ModuleType("insightface.model_zoo")
    fake_retina = types.ModuleType("insightface.model_zoo.retinaface")
    fake_retina.RetinaFace = _FakeRetinaFace  # type: ignore[attr-defined]
    fake_arc = types.ModuleType("insightface.model_zoo.arcface_onnx")
    fake_arc.ArcFaceONNX = _FakeArcFaceONNX  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "insightface", fake_insightface)
    monkeypatch.setitem(sys.modules, "insightface.app", fake_app)
    monkeypatch.setitem(sys.modules, "insightface.app.common", fake_common)
    monkeypatch.setitem(sys.modules, "insightface.model_zoo", fake_mz)
    monkeypatch.setitem(sys.modules, "insightface.model_zoo.retinaface", fake_retina)
    monkeypatch.setitem(sys.modules, "insightface.model_zoo.arcface_onnx", fake_arc)

    if fast_cpu:
        monkeypatch.setenv("SMARTSITE_AI_IDENTITY_FAST_CPU", "true")
    else:
        monkeypatch.delenv("SMARTSITE_AI_IDENTITY_FAST_CPU", raising=False)
    recognizer = build_face_recognizer(
        Settings(
            identity_demo_mode=True,
            identity_model_root=tmp_path,
            identity_template_encryption_key=Fernet.generate_key().decode("ascii"),
            _env_file=None,
        )
    )
    assert isinstance(recognizer, InsightFaceDemoRecognizer)
    assert not created_sessions
    analysis = asyncio.run(recognizer._analysis_instance())

    assert severity_calls == [3]
    # Only det_10g.onnx and w600k_r50.onnx are opened — never unused buffalo_l models
    assert [Path(path).name for path, _, _ in created_sessions] == [
        "det_10g.onnx",
        "w600k_r50.onnx",
    ]
    assert [Path(path) for path, _, _ in created_sessions] == [
        model_dir / "det_10g.onnx",
        model_dir / "w600k_r50.onnx",
    ]
    for _path, opts, providers in created_sessions:
        assert providers == ["CPUExecutionProvider"]
        assert opts is not None
        assert opts.intra_op_num_threads == (3 if fast_cpu else 1)
        assert opts.config == ({"session.intra_op.allow_spinning": "0"} if fast_cpu else {})
        assert opts.inter_op_num_threads == 1
        assert opts.execution_mode == _FakeExecutionMode.ORT_SEQUENTIAL
        assert opts.enable_cpu_mem_arena is False
        assert opts.enable_mem_pattern is False
        assert opts.graph_optimization_level == (
            _FakeGraphOptimizationLevel.ORT_ENABLE_ALL
            if fast_cpu
            else _FakeGraphOptimizationLevel.ORT_DISABLE_ALL
        )

    # Keeps det_size=(640, 640) and det_thresh=0.5 without triggering set_providers re-init
    assert det_prepare_calls == [(0, {"input_size": (640, 640), "det_thresh": 0.5})]
    assert len(rec_init_calls) == 1

    faces = analysis.get(object())
    assert len(faces) == 1
    assert faces[0].det_score == 0.95
    assert faces[0].normed_embedding == [0.6, 0.8]


def test_non_runtime_error_from_onnx_loader_returns_ai_unavailable_without_http_500(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient
    from pydantic import SecretStr

    from smartsite_ai.app import create_app
    from smartsite_ai.inference import insightface_recognizer as mod
    from smartsite_ai.inference.identity import FaceVerificationFrame

    _create_fake_buffalo_dir(tmp_path)
    load_calls = 0

    def _failing_loader(_model_root: Path, *, fast_cpu: bool) -> Any:
        nonlocal load_calls
        load_calls += 1
        raise _FakeOnnxRuntimeException("bad allocation while loading recognition model")

    monkeypatch.setattr(mod, "_load_analysis", _failing_loader)

    key = Fernet.generate_key().decode("ascii")
    token = "demo-identity-boundary-token-123456"
    app = create_app(
        Settings(
            identity_service_token=SecretStr(token),
            identity_demo_mode=True,
            identity_model_root=tmp_path,
            identity_template_encryption_key=SecretStr(key),
            _env_file=None,
        )
    )
    enrollment_id = uuid4()
    headers = {"authorization": f"Bearer {token}", "content-type": "image/jpeg"}

    with TestClient(app, raise_server_exceptions=False) as client:
        for index in (1, 2, 3):
            res = client.post(
                f"/v1/identity/enrollments/{enrollment_id}/samples/{index}",
                content=b"\xff\xd8\xff\xd9",
                headers=headers,
            )
            assert res.status_code == 200

        complete = client.post(
            f"/v1/identity/enrollments/{enrollment_id}/complete",
            headers={"authorization": f"Bearer {token}"},
        )
        assert complete.status_code == 200
        assert complete.json() == {
            "status": "AI_UNAVAILABLE",
            "modelVersion": None,
            "profileReference": None,
            "encryptedTemplate": None,
            "reasonCode": "FACE_MODEL_UNAVAILABLE",
        }

        verify = client.post(
            f"/v1/identity/verifications/{uuid4()}",
            json={"jpegBase64": "/9j/2Q==", "templates": []},
            headers={"authorization": f"Bearer {token}"},
        )
        assert verify.status_code == 200
        assert verify.json()["status"] == "AI_UNAVAILABLE"
        assert verify.json()["reasonCode"] == "FACE_MODEL_OR_TEMPLATE_UNAVAILABLE"

        verify_target = client.post(
            f"/v1/identity/verifications/{uuid4()}",
            json={"jpegBase64": "/9j/2Q==", "templates": [], "enrollmentTarget": "front"},
            headers={"authorization": f"Bearer {token}"},
        )
        assert verify_target.status_code == 200
        assert verify_target.json()["status"] == "AI_UNAVAILABLE"
        assert verify_target.json()["reasonCode"] == "FACE_MODEL_UNAVAILABLE"

        verify_presence = client.post(
            f"/v1/identity/verifications/{uuid4()}",
            json={
                "jpegBase64": "/9j/2Q==",
                "templates": [],
                "gatePresenceSession": "a" * 64,
            },
            headers={"authorization": f"Bearer {token}"},
        )
        assert verify_presence.status_code == 200
        assert verify_presence.json()["status"] == "AI_UNAVAILABLE"
        assert verify_presence.json()["reasonCode"] == "FACE_MODEL_UNAVAILABLE"

    assert load_calls == 4
    recognizer = app.state.face_recognizer
    assert isinstance(recognizer, InsightFaceDemoRecognizer)
    assert recognizer._analysis is None

    # Inference-time non-RuntimeError (after load succeeded) also maps cleanly to AI_UNAVAILABLE
    recognizer._analysis = object()

    def _failing_embedding(_analysis: Any, _jpeg: bytes) -> list[float] | None:
        raise _FakeOnnxRuntimeException("bad allocation during inference")

    monkeypatch.setattr(mod, "_embedding_from_jpeg", _failing_embedding)
    frame = FaceVerificationFrame(
        verification_id=uuid4(),
        captured_at=datetime.now(UTC),
        mime_type="image/jpeg",
        content=b"\xff\xd8\xff\xd9",
        templates=(),
    )
    inf_result = asyncio.run(recognizer.verify(frame))
    assert inf_result.status == "AI_UNAVAILABLE"
    assert inf_result.reason_code == "FACE_MODEL_OR_TEMPLATE_UNAVAILABLE"

    # Cancellation MUST propagate (never swallowed as AI_UNAVAILABLE)
    recognizer._analysis = None

    def _cancelled_loader(_model_root: Path, *, fast_cpu: bool) -> Any:
        raise asyncio.CancelledError()

    monkeypatch.setattr(mod, "_load_analysis", _cancelled_loader)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(recognizer._analysis_instance())
