"""Explicit offline runtime-template reconciliation; dry-run by default.

This changes only pinned runtime manifests after excluding control/capture owners.
It never changes source registries, generations, outboxes or Backend state.
"""

import argparse
import hashlib
import json
import os
import socket
from contextlib import ExitStack
from pathlib import Path
from uuid import UUID, uuid4

from smartsite_ai.ingestion.configuration_process_lease import ConfigurationProcessLease
from smartsite_ai.operator_lifecycle_lease import operator_lifecycle_lease
from smartsite_ai.runtime.manifest import load_manifest_bytes
from smartsite_ai.tools.source_operator import _local_path, _read_document, load_operator_profile


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _compact(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":")).encode()


def _derive(parent: dict, saved, directory: Path) -> dict:
    derived = json.loads(json.dumps(parent))
    camera = derived["cameras"][0]
    camera["trackedV17"]["siteId"] = str(saved.site_id)
    camera.update(
        cameraId=str(saved.camera_id),
        cameraExternalId=saved.camera_external_id,
        streamId="camera-" + str(saved.camera_id),
        assignedConfiguration=True,
        outbox=str(directory / "outbox.sqlite"),
        evidenceDir=str(directory / "evidence"),
        generationCredentialFile=str(directory / "credential.json"),
    )
    return derived


def _reserve_port(stack: ExitStack, port: int) -> None:
    for family, address in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        handle = stack.enter_context(socket.socket(family, socket.SOCK_STREAM))
        if os.name == "nt":
            handle.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        if family == socket.AF_INET6:
            handle.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        try:
            handle.bind((address, port))
            handle.listen(1)
        except OSError as exc:
            raise ValueError("All control and preview owners must be stopped") from exc


def _atomic(path: Path, raw: bytes) -> None:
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


def upgrade_enrolled_runtime(
    profile_path: Path,
    candidate_path: Path,
    *,
    expected_parent_sha256: str,
    expected_candidate_sha256: str,
    control_port: int,
    apply: bool = False,
) -> dict:
    """Review/hash guard plus held port/OS leases; no unconditional startup overwrite."""
    profile = load_operator_profile(profile_path)
    old_bytes = _read_document(profile.runtime_manifest, 65_536)
    if _sha(old_bytes) != expected_parent_sha256:
        raise ValueError("Pinned parent runtime changed")
    candidate_bytes = _read_document(_local_path(candidate_path), 65_536)
    if _sha(candidate_bytes) != expected_candidate_sha256:
        raise ValueError("Pinned candidate runtime changed")
    old, candidate = json.loads(old_bytes), json.loads(candidate_bytes)
    for raw in (old_bytes, candidate_bytes):
        manifest = load_manifest_bytes(raw)
        if len(manifest.cameras) != 1 or manifest.cameras[0].tracked_v17 is None:
            raise ValueError("One tracked Camera template is required")
    if candidate["cameras"] != old["cameras"]:
        raise ValueError("Camera lifecycle and source fields must remain identical")
    ports = [
        control_port,
        profile.preview_port,
        *profile.enrollment_preview_ports,
        *profile.browser_worker_preview_ports,
    ]
    if any(not 1 <= port <= 65535 for port in ports) or len(ports) != len(set(ports)):
        raise ValueError("Distinct control and preview ports required")
    root = profile.state_directory / "enrolled"
    children = list(_local_path(root, directory=True).iterdir()) if root.exists() else []
    if len(children) > len(profile.enrollment_preview_ports):
        raise ValueError("Enrollment capacity changed")
    writes = [(profile.runtime_manifest, old_bytes, candidate_bytes)]
    guard_documents = [(profile_path, _read_document(profile_path, 16_384))]
    capture_paths = [profile.capture_manifest]
    states = [profile.state_directory]
    child_ports = set()
    parent_capture = json.loads(_read_document(profile.capture_manifest, 16_384))
    guard_documents.append(
        (profile.capture_manifest, _read_document(profile.capture_manifest, 16_384))
    )
    for directory in children:
        _local_path(directory, directory=True)
        saved = load_operator_profile(directory / "operator-profile.json")
        guard_documents.append(
            (
                directory / "operator-profile.json",
                _read_document(directory / "operator-profile.json", 16_384),
            )
        )
        if (
            str(saved.camera_id) != directory.name
            or saved.preview_port not in profile.enrollment_preview_ports
            or saved.preview_port in child_ports
            or saved.state_directory != directory
            or saved.runtime_manifest != directory / "runtime-manifest.json"
            or saved.capture_manifest != directory / "capture-manifest.json"
            or saved.host_manifest != profile.host_manifest
        ):
            raise ValueError("Enrolled child attribution changed")
        child_ports.add(saved.preview_port)
        expected_capture = {
            **parent_capture,
            "cameraExternalId": saved.camera_external_id,
            "streamId": "configuration-" + str(saved.camera_id),
            "port": saved.preview_port,
        }
        if _read_document(saved.capture_manifest, 16_384) != _compact(expected_capture):
            raise ValueError("Enrolled child capture attribution changed")
        guard_documents.append((saved.capture_manifest, _compact(expected_capture)))
        child_bytes = _read_document(saved.runtime_manifest, 65_536)
        if child_bytes != _compact(_derive(old, saved, directory)):
            raise ValueError("Pinned enrolled child runtime changed")
        replacement = _compact(_derive(candidate, saved, directory))
        if len(replacement) > 65_536:
            raise ValueError("Enrolled child runtime exceeds byte budget")
        load_manifest_bytes(replacement)
        writes.append((saved.runtime_manifest, child_bytes, replacement))
        capture_paths.append(saved.capture_manifest)
        states.append(saved.state_directory)
    browser = profile.state_directory / "browser-workers"
    if browser.exists():
        _local_path(browser, directory=True)
        if any(browser.rglob("*-owner.json")):
            raise ValueError("Unresolved browser owner requires normal reconciliation")
    leases = set()
    for capture_path, state in zip(capture_paths, states, strict=True):
        capture = json.loads(_read_document(capture_path, 16_384))
        directory = _local_path(Path(capture["lockDirectory"]), directory=True)
        leases.add((directory, UUID(capture["resourceId"])))
        generation = state / "generation.json"
        if generation.exists():
            metadata = json.loads(_read_document(generation, 16_384))
            guard_documents.append((generation, _read_document(generation, 16_384)))
            UUID(metadata["workerGenerationId"])
            if metadata.get("captureLeaseResourceId") is not None:
                leases.add((directory, UUID(metadata["captureLeaseResourceId"])))
    with ExitStack() as stack:
        control_lease = operator_lifecycle_lease(profile.state_directory)
        control_lease.acquire()
        stack.callback(control_lease.release)
        for port in ports:
            _reserve_port(stack, port)
        for directory, resource in sorted(leases, key=lambda item: (str(item[0]), str(item[1]))):
            lease = ConfigurationProcessLease(directory, resource)
            lease.acquire()
            stack.callback(lease.release)
        if (set(root.iterdir()) if root.exists() else set()) != set(children):
            raise ValueError("Enrolled child inventory changed")
        if browser.exists() and any(browser.rglob("*-owner.json")):
            raise ValueError("Unresolved browser owner requires normal reconciliation")
        for path, previous in guard_documents:
            if _read_document(path, 16_384) != previous:
                raise ValueError("Owner attribution changed during stopped-owner verification")
        for path, previous, _ in writes:
            if _read_document(path, 65_536) != previous:
                raise ValueError("Runtime changed during stopped-owner verification")
        backup = None
        if apply:
            backup = profile.state_directory / ("runtime-template-backup-" + uuid4().hex)
            backup.mkdir(mode=0o700)
            for index, (_, previous, _) in enumerate(writes):
                _atomic(backup / f"{index}.json", previous)
            changed = []
            try:
                # Child files first; parent last is the startup consistency marker.
                for path, previous, replacement in [*writes[1:], writes[0]]:
                    _atomic(path, replacement)
                    changed.append((path, previous))
            except BaseException:
                for path, previous in reversed(changed):
                    _atomic(path, previous)
                raise
        return {
            "applied": apply,
            "parentBeforeSha256": _sha(old_bytes),
            "parentAfterSha256": _sha(candidate_bytes),
            "runtimePins": [
                {
                    "path": str(path),
                    "beforeSha256": _sha(previous),
                    "afterSha256": _sha(replacement),
                }
                for path, previous, replacement in writes
            ],
            "enrolledRuntimeFiles": len(children),
            "backupDirectory": str(backup) if backup else None,
            "sourceGenerationOutboxStateChanged": False,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--expected-parent-sha256", required=True)
    parser.add_argument("--expected-candidate-sha256", required=True)
    parser.add_argument("--control-port", type=int, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    try:
        print(
            json.dumps(
                upgrade_enrolled_runtime(
                    args.profile,
                    args.candidate,
                    expected_parent_sha256=args.expected_parent_sha256,
                    expected_candidate_sha256=args.expected_candidate_sha256,
                    control_port=args.control_port,
                    apply=args.apply,
                )
            )
        )
        return 0
    except (ValueError, OSError, RuntimeError, KeyError, TypeError):
        print(json.dumps({"applied": False, "code": "STOPPED_TEMPLATE_RECONCILIATION_REQUIRED"}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
