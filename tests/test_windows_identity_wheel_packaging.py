"""Unit tests for the Windows insightface wheel packaging helper."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import zipfile
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "build_windows_identity_wheel.py"


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_windows_identity_wheel", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_extract_lock_targets_reads_exact_uv_lock_sdist_and_build_wheels() -> None:
    builder = _load_builder()
    lock_bytes = (_REPO_ROOT / "uv.lock").read_bytes()

    inputs = builder.extract_lock_targets(lock_bytes)
    assert inputs.uv_lock_sha256 == hashlib.sha256(lock_bytes).hexdigest()
    assert inputs.insightface_sdist.name == "insightface"
    assert inputs.insightface_sdist.version == "0.7.3"
    assert inputs.insightface_sdist.filename == "insightface-0.7.3.tar.gz"
    assert (
        inputs.insightface_sdist.sha256
        == "f191f719612ebb37018f41936814500544cd0f86e6fcd676c023f354c668ddf7"
    )
    assert inputs.insightface_sdist.size == 439490
    assert inputs.insightface_sdist.url.startswith("https://files.pythonhosted.org/")

    assert inputs.numpy_wheel.filename.endswith("-cp312-cp312-win_amd64.whl")
    assert inputs.cython_wheel.filename.endswith("-cp312-cp312-win_amd64.whl")


def test_verify_file_digest_fails_closed_on_tampered_bytes_or_size(tmp_path: Path) -> None:
    builder = _load_builder()
    payload = b"locked-sdist-content"
    target = tmp_path / "insightface-0.7.3.tar.gz"
    target.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    builder.verify_file_digest(target, expected_sha256=digest, expected_size=len(payload))

    with pytest.raises(RuntimeError, match="Size mismatch"):
        builder.verify_file_digest(target, expected_sha256=digest, expected_size=len(payload) + 1)

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        builder.verify_file_digest(target, expected_sha256="0" * 64, expected_size=len(payload))


def test_verify_built_wheel_archive_requires_compiled_cp312_win_amd64_extension(
    tmp_path: Path,
) -> None:
    builder = _load_builder()
    valid_wheel = tmp_path / "insightface-0.7.3-cp312-cp312-win_amd64.whl"
    with zipfile.ZipFile(valid_wheel, "w") as archive:
        archive.writestr("insightface/__init__.py", "__version__ = '0.7.3'\n")
        archive.writestr(
            "insightface/thirdparty/face3d/mesh/cython/mesh_core_cython.cp312-win_amd64.pyd",
            b"MZ-synthetic-pyd",
        )

    sha = builder.verify_built_wheel_archive(valid_wheel, expected_version="0.7.3")
    assert sha == hashlib.sha256(valid_wheel.read_bytes()).hexdigest()

    # Missing compiled Cython extension must fail closed
    incomplete = tmp_path / "missing" / "insightface-0.7.3-cp312-cp312-win_amd64.whl"
    incomplete.parent.mkdir()
    with zipfile.ZipFile(incomplete, "w") as archive:
        archive.writestr("insightface/__init__.py", "__version__ = '0.7.3'\n")
    with pytest.raises(RuntimeError, match="mesh_core_cython.cp312-win_amd64.pyd"):
        builder.verify_built_wheel_archive(incomplete, expected_version="0.7.3")

    # Wrong filename/tag must fail closed
    wrong_tag = tmp_path / "insightface-0.7.3-py3-none-any.whl"
    with zipfile.ZipFile(wrong_tag, "w") as archive:
        archive.writestr(
            "insightface/thirdparty/face3d/mesh/cython/mesh_core_cython.cp312-win_amd64.pyd",
            b"MZ-synthetic-pyd",
        )
    with pytest.raises(RuntimeError, match="Unexpected wheel filename"):
        builder.verify_built_wheel_archive(wrong_tag, expected_version="0.7.3")


def test_format_sha256sums_uses_standard_two_space_format() -> None:
    builder = _load_builder()
    rendered = builder.format_sha256sums([("a.whl", "a" * 64), ("provenance.json", "b" * 64)])
    assert rendered == f"{'a' * 64}  a.whl\n{'b' * 64}  provenance.json\n"
