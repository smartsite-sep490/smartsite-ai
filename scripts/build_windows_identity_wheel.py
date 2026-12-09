"""Build a Windows CPython 3.12 insightface wheel from the exact uv.lock sdist."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import tomllib
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_ALLOWED_HOST_PREFIX = "https://files.pythonhosted.org/"
_EXPECTED_PYD_SUFFIX = (
    "insightface/thirdparty/face3d/mesh/cython/mesh_core_cython.cp312-win_amd64.pyd"
)
_EXPECTED_WHEEL_TAG = "cp312-cp312-win_amd64"


@dataclass(frozen=True, slots=True)
class LockedArtifact:
    name: str
    version: str
    filename: str
    url: str
    sha256: str
    size: int


@dataclass(frozen=True, slots=True)
class LockedBuildInputs:
    uv_lock_sha256: str
    insightface_sdist: LockedArtifact
    numpy_wheel: LockedArtifact
    cython_wheel: LockedArtifact


def _parse_sha256(raw: object, *, label: str) -> str:
    if not isinstance(raw, str) or not raw.startswith("sha256:"):
        raise ValueError(f"{label} hash must use sha256: prefix")
    digest = raw.removeprefix("sha256:")
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError(f"{label} sha256 digest is invalid")
    return digest


def _validate_artifact(
    *,
    name: str,
    version: str,
    entry: dict[str, Any],
    label: str,
) -> LockedArtifact:
    url = entry.get("url")
    size = entry.get("size")
    if not isinstance(url, str) or not url.startswith(_ALLOWED_HOST_PREFIX):
        raise ValueError(f"{label} url must point to {_ALLOWED_HOST_PREFIX}")
    if type(size) is not int or size <= 0:
        raise ValueError(f"{label} size must be a positive integer")
    sha256 = _parse_sha256(entry.get("hash"), label=label)
    filename = url.rsplit("/", 1)[-1]
    if not filename or "/" in filename or "\\" in filename:
        raise ValueError(f"{label} filename is invalid")
    return LockedArtifact(
        name=name,
        version=version,
        filename=filename,
        url=url,
        sha256=sha256,
        size=size,
    )


def extract_lock_targets(lock_bytes: bytes) -> LockedBuildInputs:
    """Parse exact locked sdist and cp312 win_amd64 build wheels from uv.lock."""
    lock_sha256 = hashlib.sha256(lock_bytes).hexdigest()
    lock = tomllib.loads(lock_bytes.decode("utf-8"))
    packages = lock.get("package")
    if not isinstance(packages, list):
        raise ValueError("uv.lock is missing package list")

    by_name: dict[str, list[dict[str, Any]]] = {}
    for pkg in packages:
        if isinstance(pkg, dict) and isinstance(pkg.get("name"), str):
            by_name.setdefault(pkg["name"], []).append(pkg)

    def _single_pkg(pkg_name: str) -> dict[str, Any]:
        matches = by_name.get(pkg_name, [])
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one {pkg_name} entry in uv.lock, got {len(matches)}"
            )
        return matches[0]

    insightface_pkg = _single_pkg("insightface")
    insightface_sdist_entry = insightface_pkg.get("sdist")
    if not isinstance(insightface_sdist_entry, dict):
        raise ValueError("insightface entry in uv.lock has no sdist")
    insightface_sdist = _validate_artifact(
        name="insightface",
        version=str(insightface_pkg["version"]),
        entry=insightface_sdist_entry,
        label="insightface sdist",
    )

    def _cp312_win_wheel(pkg_name: str) -> LockedArtifact:
        pkg = _single_pkg(pkg_name)
        wheels = pkg.get("wheels")
        if not isinstance(wheels, list):
            raise ValueError(f"{pkg_name} entry in uv.lock has no wheels")
        matching = [
            w
            for w in wheels
            if isinstance(w, dict)
            and isinstance(w.get("url"), str)
            and w["url"].endswith(f"-{_EXPECTED_WHEEL_TAG}.whl")
        ]
        if len(matching) != 1:
            raise ValueError(
                f"Expected exactly one {_EXPECTED_WHEEL_TAG} wheel for {pkg_name}, "
                f"got {len(matching)}"
            )
        return _validate_artifact(
            name=pkg_name,
            version=str(pkg["version"]),
            entry=matching[0],
            label=f"{pkg_name} wheel",
        )

    return LockedBuildInputs(
        uv_lock_sha256=lock_sha256,
        insightface_sdist=insightface_sdist,
        numpy_wheel=_cp312_win_wheel("numpy"),
        cython_wheel=_cp312_win_wheel("cython"),
    )


def verify_file_digest(path: Path, *, expected_sha256: str, expected_size: int) -> None:
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError(
            f"Size mismatch for {path.name}: expected {expected_size}, got {actual_size}"
        )
    actual_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_sha256 != expected_sha256:
        raise RuntimeError(
            f"SHA-256 mismatch for {path.name}: expected {expected_sha256}, got {actual_sha256}"
        )


def download_verified(artifact: LockedArtifact, dest_dir: Path) -> Path:
    dest = dest_dir / artifact.filename
    request = urllib.request.Request(
        artifact.url,
        headers={"User-Agent": "smartsite-ai-windows-wheel-builder/1.0"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = response.read()
    dest.write_bytes(payload)
    verify_file_digest(dest, expected_sha256=artifact.sha256, expected_size=artifact.size)
    return dest


def verify_built_wheel_archive(wheel_path: Path, *, expected_version: str) -> str:
    expected_name = f"insightface-{expected_version}-{_EXPECTED_WHEEL_TAG}.whl"
    if wheel_path.name != expected_name:
        raise RuntimeError(
            f"Unexpected wheel filename {wheel_path.name!r}; expected {expected_name!r}"
        )
    with zipfile.ZipFile(wheel_path) as archive:
        names = set(archive.namelist())
    if _EXPECTED_PYD_SUFFIX not in names:
        raise RuntimeError(
            f"Compiled Windows Cython extension {_EXPECTED_PYD_SUFFIX!r} "
            f"missing from {wheel_path.name}"
        )
    return hashlib.sha256(wheel_path.read_bytes()).hexdigest()


def format_sha256sums(entries: list[tuple[str, str]]) -> str:
    return "".join(f"{digest}  {filename}\n" for filename, digest in entries)


def _run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> str:
    completed = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        if completed.stdout:
            print(completed.stdout, file=sys.stderr)
        if completed.stderr:
            print(completed.stderr, file=sys.stderr)
        raise subprocess.CalledProcessError(
            completed.returncode, cmd, output=completed.stdout, stderr=completed.stderr
        )
    return completed.stdout.strip()


def _detect_msvc_version() -> str:
    vswhere = Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")) / (
        r"Microsoft Visual Studio\Installer\vswhere.exe"
    )
    if not vswhere.is_file():
        return "unknown"
    try:
        output = _run(
            [
                str(vswhere),
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationVersion",
            ]
        )
        return output.splitlines()[0].strip() if output else "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _venv_python(venv_dir: Path) -> Path:
    return (
        venv_dir
        / ("Scripts" if os.name == "nt" else "bin")
        / ("python.exe" if os.name == "nt" else "python")
    )


def build_and_verify(
    *,
    repo_root: Path,
    output_dir: Path,
    smoke_test: bool,
) -> Path:
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12):
        raise RuntimeError(
            f"Windows CPython 3.12 is required; got {sys.platform} {platform.python_version()}"
        )

    lock_path = repo_root / "uv.lock"
    inputs = extract_lock_targets(lock_path.read_bytes())

    output_dir.mkdir(parents=True, exist_ok=True)
    for existing in output_dir.iterdir():
        if existing.is_file():
            existing.unlink()

    with tempfile.TemporaryDirectory(prefix="insightface-win-build-") as temp_raw:
        temp_dir = Path(temp_raw)
        downloads = temp_dir / "downloads"
        downloads.mkdir()

        sdist_path = download_verified(inputs.insightface_sdist, downloads)
        numpy_whl = download_verified(inputs.numpy_wheel, downloads)
        cython_whl = download_verified(inputs.cython_wheel, downloads)

        build_venv = temp_dir / "build-venv"
        _run(["uv", "venv", "--python", sys.executable, str(build_venv)], cwd=repo_root)
        build_py = _venv_python(build_venv)

        # Install exact locked numpy & cython wheels first, then PEP 517 build tooling.
        _run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(build_py),
                "--no-deps",
                str(numpy_whl),
                str(cython_whl),
            ]
        )
        _run(["uv", "pip", "install", "--python", str(build_py), "pip", "setuptools<81", "wheel"])

        build_env = os.environ.copy()
        build_env["PYTHONUTF8"] = "1"
        _run(
            [
                str(build_py),
                "-m",
                "pip",
                "wheel",
                "--no-build-isolation",
                "--no-deps",
                "--wheel-dir",
                str(output_dir),
                str(sdist_path),
            ],
            cwd=temp_dir,
            env=build_env,
        )

        built_wheels = sorted(output_dir.glob("*.whl"))
        if len(built_wheels) != 1:
            raise RuntimeError(f"Expected 1 built wheel, found {[w.name for w in built_wheels]}")
        wheel_path = built_wheels[0]
        wheel_sha256 = verify_built_wheel_archive(
            wheel_path, expected_version=inputs.insightface_sdist.version
        )

        toolchain_json = _run(
            [
                str(build_py),
                "-c",
                (
                    "import importlib.metadata as m, json, platform; "
                    "print(json.dumps({"
                    "'pythonVersion': platform.python_version(), "
                    "'numpyVersion': m.version('numpy'), "
                    "'cythonVersion': m.version('Cython'), "
                    "'setuptoolsVersion': m.version('setuptools'), "
                    "'wheelVersion': m.version('wheel'), "
                    "'pipVersion': m.version('pip')"
                    "}))"
                ),
            ]
        )
        toolchain = json.loads(toolchain_json)
        toolchain["msvcVersion"] = _detect_msvc_version()

        smoke_result: dict[str, Any] = {"executed": False}
        if smoke_test:
            smoke_venv = temp_dir / "smoke-venv"
            reqs_file = temp_dir / "identity-locked-without-insightface.txt"
            _run(
                [
                    "uv",
                    "export",
                    "--frozen",
                    "--extra",
                    "identity",
                    "--no-dev",
                    "--no-emit-project",
                    "--no-emit-package",
                    "insightface",
                    "-o",
                    str(reqs_file),
                ],
                cwd=repo_root,
            )
            _run(["uv", "venv", "--python", sys.executable, str(smoke_venv)], cwd=repo_root)
            smoke_py = _venv_python(smoke_venv)
            _run(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    str(smoke_py),
                    "--require-hashes",
                    "--no-deps",
                    "-r",
                    str(reqs_file),
                ],
                cwd=repo_root,
            )
            _run(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    str(smoke_py),
                    "--no-deps",
                    str(wheel_path),
                    str(repo_root),
                ],
                cwd=repo_root,
            )
            smoke_output = _run(
                [
                    str(smoke_py),
                    "-c",
                    (
                        "import json, cv2, insightface, numpy, onnxruntime; "
                        "from insightface.app import FaceAnalysis; "
                        "from insightface.thirdparty.face3d.mesh.cython import mesh_core_cython; "
                        "from smartsite_ai.inference.insightface_recognizer import ("
                        "InsightFaceDemoRecognizer, TemplateCipher); "
                        "print(json.dumps({"
                        "'passed': True, "
                        "'insightfaceVersion': insightface.__version__, "
                        "'numpyVersion': numpy.__version__, "
                        "'onnxruntimeVersion': onnxruntime.__version__, "
                        "'cv2Version': cv2.__version__, "
                        "'cythonModule': mesh_core_cython.__name__"
                        "}))"
                    ),
                ],
                cwd=temp_dir,
            )
            smoke_result = {"executed": True, **json.loads(smoke_output)}

    provenance: dict[str, Any] = {
        "schemaVersion": "1.0.0",
        "builtAt": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "uvLockSha256": inputs.uv_lock_sha256,
        "sourceSdist": {
            "name": inputs.insightface_sdist.name,
            "version": inputs.insightface_sdist.version,
            "filename": inputs.insightface_sdist.filename,
            "url": inputs.insightface_sdist.url,
            "size": inputs.insightface_sdist.size,
            "sha256": inputs.insightface_sdist.sha256,
            "verifiedAgainstUvLock": True,
        },
        "lockedBuildWheels": {
            "numpy": {
                "version": inputs.numpy_wheel.version,
                "filename": inputs.numpy_wheel.filename,
                "sha256": inputs.numpy_wheel.sha256,
            },
            "cython": {
                "version": inputs.cython_wheel.version,
                "filename": inputs.cython_wheel.filename,
                "sha256": inputs.cython_wheel.sha256,
            },
        },
        "builtWheel": {
            "filename": wheel_path.name,
            "pythonTag": _EXPECTED_WHEEL_TAG,
            "size": wheel_path.stat().st_size,
            "sha256": wheel_sha256,
            "compiledExtensionVerified": _EXPECTED_PYD_SUFFIX,
        },
        "buildToolchain": toolchain,
        "runner": {
            "repository": os.environ.get("GITHUB_REPOSITORY"),
            "ref": os.environ.get("GITHUB_REF"),
            "commitSha": os.environ.get("GITHUB_SHA"),
            "workflow": os.environ.get("GITHUB_WORKFLOW"),
            "runId": os.environ.get("GITHUB_RUN_ID"),
            "runAttempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
            "runnerOs": os.environ.get("RUNNER_OS", platform.system()),
            "imageOs": os.environ.get("IMAGEOS"),
            "imageVersion": os.environ.get("IMAGEVERSION"),
        },
        "smokeTest": smoke_result,
    }

    provenance_path = output_dir / "provenance.json"
    provenance_bytes = (json.dumps(provenance, indent=2, sort_keys=True) + "\n").encode("utf-8")
    provenance_path.write_bytes(provenance_bytes)
    provenance_sha256 = hashlib.sha256(provenance_bytes).hexdigest()

    sums_path = output_dir / "SHA256SUMS.txt"
    sums_path.write_text(
        format_sha256sums(
            [
                (wheel_path.name, wheel_sha256),
                (provenance_path.name, provenance_sha256),
            ]
        ),
        encoding="utf-8",
        newline="\n",
    )

    if shutil.which("uv") is None:
        raise RuntimeError("uv executable disappeared during build")
    return wheel_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build Windows CPython 3.12 insightface wheel from exact uv.lock sdist."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root containing uv.lock and pyproject.toml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for wheel, provenance.json, and SHA256SUMS.txt",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Install the built wheel with locked identity deps into a clean venv and import-test",
    )
    args = parser.parse_args(argv)
    wheel = build_and_verify(
        repo_root=args.repo_root.resolve(),
        output_dir=args.output_dir.resolve(),
        smoke_test=args.smoke_test,
    )
    print(f"Built verified wheel: {wheel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
