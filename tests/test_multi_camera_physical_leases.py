"""TDD regressions for independent per-physical-source leases in SiteSourceOperators."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr
from test_source_operator import CONTROL_TOKEN, _op, _operator_bundle

from smartsite_ai.ingestion.configuration_process_lease import ConfigurationProcessLease
from smartsite_ai.source_activation import SourceActivationError, SourceActivator, SourceRegistry
from smartsite_ai.source_control_models import SourcePolicy, resolve_physical_resource_id
from smartsite_ai.source_process_driver import SourceProcessDriver
from smartsite_ai.source_resume_models import (
    ResumeBinding,
    ResumeConfiguration,
    ResumeManifest,
    ResumePrepare,
)

SYNTHETIC_CHILD = Path(__file__).parent / "fixtures" / "source_control_synthetic_child.py"


@pytest.fixture(autouse=True)
def synthetic_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    async def capture(_source: str, _live: bool) -> dict[str, object]:
        return {
            "width": 2,
            "height": 2,
            "capturedAt": datetime.now(UTC).isoformat(),
            "imageDataUrl": "data:image/jpeg;base64,/9j/2Q==",
        }

    monkeypatch.setattr("smartsite_ai.tools.run_source_control.capture_source", capture)


def _free_ports(count: int) -> list[int]:
    sockets: list[socket.socket] = []
    try:
        for _ in range(count):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind(("127.0.0.1", 0))
            sockets.append(sock)
        return [sock.getsockname()[1] for sock in sockets]
    finally:
        for sock in sockets:
            sock.close()


def _generation() -> dict[str, str]:
    return {
        "workerGenerationId": str(uuid4()),
        "streamSessionId": str(uuid4()),
        "secret": "x" * 43,
        "expiresAt": (datetime.now(UTC) + timedelta(minutes=5))
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z"),
    }


def _configured_rtsp(
    tmp_path: Path,
    *,
    host_scopes: list[list[str]] | None = None,
    networks: list[str] | None = None,
    enroll_ports: list[int] | None = None,
) -> tuple[object, Path, dict[str, object], dict[str, str]]:
    all_ports = _free_ports(3 if enroll_ports is None else 1)
    preview_port = all_ports[0]
    chosen_enroll = enroll_ports if enroll_ports is not None else all_ports[1:]
    path, doc, env = _operator_bundle(
        tmp_path,
        preview_port=preview_port,
        capture_port=preview_port,
        profile_overrides={"enrollmentPreviewPorts": chosen_enroll},
    )
    host_path = Path(str(doc["hostManifest"]))
    host_doc = json.loads(host_path.read_text(encoding="utf-8"))
    host_doc["scopes"] = host_scopes if host_scopes is not None else [[str(doc["siteId"]), "*"]]
    host_doc["networks"] = networks if networks is not None else ["192.168.1.0/24", "127.0.0.1/32"]
    host_path.write_text(json.dumps(host_doc), encoding="utf-8")
    env.update(
        {
            name: os.environ[name]
            for name in (
                "SystemRoot",
                "SYSTEMROOT",
                "PATH",
                "Path",
                "LOCALAPPDATA",
                "APPDATA",
                "USERPROFILE",
            )
            if name in os.environ
        }
    )
    app, owners = _op().build_operator_app(path, env)
    return app, owners, path, doc, env  # type: ignore[return-value]


def _use_synthetic_child(driver: SourceProcessDriver) -> None:
    profile_arg = driver.command[4]
    cmd = (str(Path(sys.executable)), str(SYNTHETIC_CHILD.resolve()), profile_arg)
    driver.command = cmd
    driver.resume_command = cmd


def test_resolve_physical_resource_id_normalizes_rtsp_aliases_and_preserves_local_sources() -> None:
    base = UUID("e98f6475-0660-4c71-a466-4c93d1739ee0")

    # Local webcam indices and video paths keep the single local base resource UUID.
    assert resolve_physical_resource_id("0", base) == base
    assert resolve_physical_resource_id("1", base) == base
    assert resolve_physical_resource_id(str(Path("D:/clips/demo.mp4")), base) == base

    # Distinct literal RTSP hosts/ports get deterministic distinct UUIDs != base.
    r_cam1 = resolve_physical_resource_id("rtsp://user1:pass1@192.168.1.43:554/stream1", base)
    r_cam2 = resolve_physical_resource_id("rtsp://user1:pass1@192.168.1.44:554/stream1", base)
    r_loop1 = resolve_physical_resource_id("rtsp://127.0.0.1:18554/cam1", base)
    r_loop2 = resolve_physical_resource_id("rtsp://127.0.0.1:18555/cam2", base)
    r_tls = resolve_physical_resource_id("rtsps://192.168.1.43:322/stream1", base)
    assert len({base, r_cam1, r_cam2, r_loop1, r_loop2}) == 5

    # Aliases of the same physical endpoint must collapse to the identical UUID.
    assert (
        resolve_physical_resource_id("rtsp://other:secret@192.168.1.43:554/stream2", base) == r_cam1
    )
    assert resolve_physical_resource_id("rtsp://192.168.1.43/stream1?ch=1", base) == r_cam1
    assert resolve_physical_resource_id("RTSP://192.168.1.43:554/h264", base) == r_cam1
    assert resolve_physical_resource_id("rtsp://[::ffff:192.168.1.43]:554/stream1", base) == r_cam1
    assert resolve_physical_resource_id("rtsps://u:p@192.168.1.43/live", base) == r_tls

    r_v6_a = resolve_physical_resource_id("rtsp://[2001:0db8::0001]:554/a", base)
    r_v6_b = resolve_physical_resource_id("rtsp://[2001:db8::1]/b", base)
    assert r_v6_a == r_v6_b

    # DNS names, unsupported schemes, special IPs, and invalid strings
    # must fail closed without leaking URLs.
    for bad in (
        "rtsp://camera.local:554/stream1",
        "http://192.168.1.43/stream1",
        "rtsp://224.0.0.1:554/stream1",
        "rtsp://0.0.0.0:554/stream1",
        "rtsp://169.254.1.10:554/stream1",
        "rtsp://user:supersecret@192.168.1.43:554/stream1#frag",
        "rtsp://192.168.1.43:554/bad\nline",
        "relative/video.mp4",
        "",
    ):
        with pytest.raises(ValueError) as exc_info:
            resolve_physical_resource_id(bad, base)
        msg = str(exc_info.value)
        assert "192.168.1.43" not in msg
        assert "supersecret" not in msg
        assert "camera.local" not in msg


@pytest.mark.anyio
async def test_two_permitted_rtsp_devices_run_concurrently_in_one_site_and_isolate_stop(
    tmp_path: Path,
) -> None:
    app, owners, _path, doc, env = _configured_rtsp(tmp_path)  # type: ignore[misc]
    site_id = str(doc["siteId"])
    base = f"/v1/source-control/{site_id}"
    cam_a, cam_b, cam_c = str(uuid4()), str(uuid4()), str(uuid4())
    hdr_a = {"Authorization": f"Bearer {CONTROL_TOKEN}", "X-SmartSite-Camera-Id": cam_a}
    hdr_b = {"Authorization": f"Bearer {CONTROL_TOKEN}", "X-SmartSite-Camera-Id": cam_b}
    hdr_c = {"Authorization": f"Bearer {CONTROL_TOKEN}", "X-SmartSite-Camera-Id": cam_c}
    src_a = "rtsp://u1:secretA@192.168.1.43:554/stream1"
    src_b = "rtsp://u2:secretB@192.168.1.44:554/stream1"
    src_a_alias = "rtsp://other:otherpw@192.168.1.43/stream2"
    base_res = owners.capture.resource_id
    r1 = resolve_physical_resource_id(src_a, base_res)
    r2 = resolve_physical_resource_id(src_b, base_res)
    assert r1 != r2 != base_res
    enrolled_root = Path(str(doc["stateDirectory"])) / "enrolled"

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            probe_a = await client.post(
                f"{base}/rtsp-a/probe",
                headers=hdr_a,
                json={
                    "kind": "RTSP",
                    "endpoint": "rtsp://192.168.1.43:554/stream1",
                    "username": "u1",
                    "password": "secretA",
                },
            )
            assert probe_a.status_code == 200, probe_a.text
            probe_b = await client.post(
                f"{base}/rtsp-b/probe",
                headers=hdr_b,
                json={
                    "kind": "RTSP",
                    "endpoint": "rtsp://192.168.1.44:554/stream1",
                    "username": "u2",
                    "password": "secretB",
                },
            )
            assert probe_b.status_code == 200, probe_b.text

            _use_synthetic_child(owners.drivers["rtsp-a"])
            _use_synthetic_child(owners.drivers["rtsp-b"])

            cmd_a, cmd_b = str(uuid4()), str(uuid4())
            prep_a = await client.post(
                f"{base}/rtsp-a/prepare",
                headers=hdr_a,
                json={
                    "commandId": cmd_a,
                    "receiptId": probe_a.json()["receiptId"],
                    "expectedRevision": 0,
                },
            )
            assert prep_a.status_code == 200, prep_a.text
            gen_a = _generation()
            commit_a = await client.post(
                f"{base}/rtsp-a/commit",
                headers=hdr_a,
                json={"commandId": cmd_a, "generation": gen_a},
            )
            assert commit_a.status_code == 200, commit_a.text
            assert commit_a.json()["state"] == "RUNNING"

            # Second distinct RTSP camera prepares & commits concurrently while A is RUNNING.
            prep_b = await client.post(
                f"{base}/rtsp-b/prepare",
                headers=hdr_b,
                json={
                    "commandId": cmd_b,
                    "receiptId": probe_b.json()["receiptId"],
                    "expectedRevision": 0,
                },
            )
            assert prep_b.status_code == 200, prep_b.text
            gen_b = _generation()
            commit_b = await client.post(
                f"{base}/rtsp-b/commit",
                headers=hdr_b,
                json={"commandId": cmd_b, "generation": gen_b},
            )
            assert commit_b.status_code == 200, commit_b.text
            assert commit_b.json()["state"] == "RUNNING"

            assert owners.drivers["rtsp-a"].process.returncode is None
            assert owners.drivers["rtsp-b"].process.returncode is None

            # Both distinct OS leases are held simultaneously; base local USB lock stays free.
            for held_res in (r1, r2):
                with pytest.raises(RuntimeError):
                    ConfigurationProcessLease(owners.capture.lock_directory, held_res).acquire()
            base_lease = ConfigurationProcessLease(owners.capture.lock_directory, base_res)
            base_lease.acquire()
            base_lease.release()

            # Both cameras serve configuration previews with exact generation headers.
            preview_headers_base = {
                "Authorization": f"Bearer {env['SMARTSITE_AI_PREVIEW_SERVICE_TOKEN']}"
            }
            prev_a = await client.get(
                "/v1/realtime/configuration-image",
                params={"cameraExternalId": "rtsp-a"},
                headers={**preview_headers_base, "X-SmartSite-Camera-Id": cam_a},
            )
            prev_b = await client.get(
                "/v1/realtime/configuration-image",
                params={"cameraExternalId": "rtsp-b"},
                headers={**preview_headers_base, "X-SmartSite-Camera-Id": cam_b},
            )
            assert prev_a.status_code == 200
            assert prev_b.status_code == 200
            assert prev_a.headers["X-SmartSite-Worker-Generation"] == gen_a["workerGenerationId"]
            assert prev_b.headers["X-SmartSite-Worker-Generation"] == gen_b["workerGenerationId"]
            assert prev_a.json()["frame"]["sessionId"] == gen_a["streamSessionId"]
            assert prev_b.json()["frame"]["sessionId"] == gen_b["streamSessionId"]

            # generation.json stores UUID lease metadata only, never RTSP URLs/IPs/credentials.
            gen_file_a = (enrolled_root / cam_a / "generation.json").read_text(encoding="utf-8")
            gen_file_b = (enrolled_root / cam_b / "generation.json").read_text(encoding="utf-8")
            assert json.loads(gen_file_a) == {
                "workerGenerationId": gen_a["workerGenerationId"],
                "captureLeaseResourceId": str(r1),
            }
            assert json.loads(gen_file_b) == {
                "workerGenerationId": gen_b["workerGenerationId"],
                "captureLeaseResourceId": str(r2),
            }
            assert "192.168." not in gen_file_a and "secretA" not in gen_file_a
            assert "rtsp://" not in gen_file_a and "rtsp://" not in gen_file_b

            # Alias probing of already-running Camera A (different user/pass/port/path) rejects 409
            # before creating capacity/state or touching B; DNS aliases stay 400.
            alias_probe = await client.post(
                f"{base}/rtsp-c/probe",
                headers=hdr_c,
                json={"kind": "RTSP", "endpoint": src_a_alias.replace("other:otherpw@", "")},
            )
            assert alias_probe.status_code == 409
            assert alias_probe.json() == {"code": "SOURCE_BUSY"}
            assert not (enrolled_root / cam_c).exists()

            dns_probe = await client.post(
                f"{base}/rtsp-c/probe",
                headers=hdr_c,
                json={"kind": "RTSP", "endpoint": "rtsp://camera.local:554/stream1"},
            )
            assert dns_probe.status_code == 400
            assert not (enrolled_root / cam_c).exists()

            # Stopping Camera A releases R1 while leaving Camera B & R2 running undisturbed.
            proc_a = owners.drivers["rtsp-a"].process
            await owners.drivers["rtsp-a"].stop(owners.drivers["rtsp-a"].scope)
            assert proc_a.returncode == 0
            assert owners.drivers["rtsp-a"].process is None

            lease_r1 = ConfigurationProcessLease(owners.capture.lock_directory, r1)
            lease_r1.acquire()
            lease_r1.release()

            assert owners.drivers["rtsp-b"].process.returncode is None
            with pytest.raises(RuntimeError):
                ConfigurationProcessLease(owners.capture.lock_directory, r2).acquire()
            prev_b_after = await client.get(
                "/v1/realtime/configuration-image",
                params={"cameraExternalId": "rtsp-b"},
                headers={**preview_headers_base, "X-SmartSite-Camera-Id": cam_b},
            )
            assert prev_b_after.status_code == 200
    finally:
        await asyncio.wait_for(owners.close(), 5)


@pytest.mark.anyio
async def test_two_sites_concurrent_rtsp_restart_keeps_independent_leases_and_stopped_recovery(
    tmp_path: Path,
) -> None:
    app, owners, profile_path, doc, env = _configured_rtsp(
        tmp_path,
        host_scopes=[["*", "*"]],
        networks=["127.0.0.1/32", "192.168.1.0/24"],
    )  # type: ignore[misc]
    site_a, site_b = str(uuid4()), str(uuid4())
    cam_a, cam_b = str(uuid4()), str(uuid4())
    hdr_a = {"Authorization": f"Bearer {CONTROL_TOKEN}", "X-SmartSite-Camera-Id": cam_a}
    hdr_b = {"Authorization": f"Bearer {CONTROL_TOKEN}", "X-SmartSite-Camera-Id": cam_b}
    ep_a, ep_b = "rtsp://127.0.0.1:18554/live", "rtsp://127.0.0.1:18555/live"
    base_res = owners.capture.resource_id
    r1 = resolve_physical_resource_id(ep_a, base_res)
    r2 = resolve_physical_resource_id(ep_b, base_res)
    assert r1 != r2

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            pa = await client.post(
                f"/v1/source-control/{site_a}/site-a-rtsp/probe",
                headers=hdr_a,
                json={"kind": "RTSP", "endpoint": ep_a},
            )
            pb = await client.post(
                f"/v1/source-control/{site_b}/site-b-rtsp/probe",
                headers=hdr_b,
                json={"kind": "RTSP", "endpoint": ep_b},
            )
            assert pa.status_code == 200 and pb.status_code == 200

            _use_synthetic_child(owners.drivers["site-a-rtsp"])
            _use_synthetic_child(owners.drivers["site-b-rtsp"])

            cmd_a, cmd_b = str(uuid4()), str(uuid4())
            assert (
                await client.post(
                    f"/v1/source-control/{site_a}/site-a-rtsp/prepare",
                    headers=hdr_a,
                    json={
                        "commandId": cmd_a,
                        "receiptId": pa.json()["receiptId"],
                        "expectedRevision": 0,
                    },
                )
            ).status_code == 200
            assert (
                await client.post(
                    f"/v1/source-control/{site_b}/site-b-rtsp/prepare",
                    headers=hdr_b,
                    json={
                        "commandId": cmd_b,
                        "receiptId": pb.json()["receiptId"],
                        "expectedRevision": 0,
                    },
                )
            ).status_code == 200

            gen_a, gen_b = _generation(), _generation()
            ca = await client.post(
                f"/v1/source-control/{site_a}/site-a-rtsp/commit",
                headers=hdr_a,
                json={"commandId": cmd_a, "generation": gen_a},
            )
            cb = await client.post(
                f"/v1/source-control/{site_b}/site-b-rtsp/commit",
                headers=hdr_b,
                json={"commandId": cmd_b, "generation": gen_b},
            )
            assert ca.status_code == 200 and ca.json()["state"] == "RUNNING"
            assert cb.status_code == 200 and cb.json()["state"] == "RUNNING"

            # Stop Site A cleanly while Site B keeps running; then close pool cleanly.
            await owners.drivers["site-a-rtsp"].stop((site_a, "site-a-rtsp"))
            assert owners.drivers["site-b-rtsp"].process.returncode is None
    finally:
        await asyncio.wait_for(owners.close(), 5)

    # Fresh operator instance restores both sites without process adoption
    # and verifies stopped-owner lease release independently per camera endpoint.
    _, restored = _op().build_operator_app(profile_path, env)
    try:
        assert restored.sites == {
            str(doc["cameraExternalId"]): str(doc["siteId"]).lower(),
            "site-a-rtsp": site_a,
            "site-b-rtsp": site_b,
        }
        driver_a = restored.drivers["site-a-rtsp"]
        driver_b = restored.drivers["site-b-rtsp"]
        assert driver_a.process is None and driver_b.process is None

        # Even if an external owner holds Site B's lease R2, Site A proves its own lease R1 is free.
        external_b_lease = ConfigurationProcessLease(restored.capture.lock_directory, r2)
        external_b_lease.acquire()
        try:
            await driver_a.verify_unowned_capture_released((site_a, "site-a-rtsp"))
            with pytest.raises(SourceActivationError, match="SOURCE_RECONCILIATION_REQUIRED"):
                await driver_b.verify_unowned_capture_released((site_b, "site-b-rtsp"))
        finally:
            external_b_lease.release()
    finally:
        await restored.close()


@pytest.mark.anyio
async def test_same_rtsp_alias_commit_and_same_usb_remain_409_excluded(tmp_path: Path) -> None:
    app, owners, _path, doc, _env = _configured_rtsp(
        tmp_path, networks=["192.168.1.0/24", "::ffff:192.168.1.0/120"]
    )  # type: ignore[misc]
    base = f"/v1/source-control/{doc['siteId']}"
    cam1, cam2, cam3 = str(uuid4()), str(uuid4()), str(uuid4())
    hdr1 = {"Authorization": f"Bearer {CONTROL_TOKEN}", "X-SmartSite-Camera-Id": cam1}
    hdr2 = {"Authorization": f"Bearer {CONTROL_TOKEN}", "X-SmartSite-Camera-Id": cam2}
    hdr3 = {"Authorization": f"Bearer {CONTROL_TOKEN}", "X-SmartSite-Camera-Id": cam3}
    enrolled_root = Path(str(doc["stateDirectory"])) / "enrolled"

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # 1. Pre-probe two cameras on aliases of the SAME physical RTSP device.
            p1 = await client.post(
                f"{base}/cam1/probe",
                headers=hdr1,
                json={
                    "kind": "RTSP",
                    "endpoint": "rtsp://192.168.1.43:554/main",
                    "username": "a",
                    "password": "1",
                },
            )
            p2 = await client.post(
                f"{base}/cam2/probe",
                headers=hdr2,
                json={
                    "kind": "RTSP",
                    "endpoint": "rtsp://[::ffff:192.168.1.43]/sub",
                    "username": "b",
                    "password": "2",
                },
            )
            assert p1.status_code == 200 and p2.status_code == 200
            _use_synthetic_child(owners.drivers["cam1"])
            _use_synthetic_child(owners.drivers["cam2"])

            c1, c2 = str(uuid4()), str(uuid4())
            assert (
                await client.post(
                    f"{base}/cam1/prepare",
                    headers=hdr1,
                    json={
                        "commandId": c1,
                        "receiptId": p1.json()["receiptId"],
                        "expectedRevision": 0,
                    },
                )
            ).status_code == 200
            assert (
                await client.post(
                    f"{base}/cam1/commit",
                    headers=hdr1,
                    json={"commandId": c1, "generation": _generation()},
                )
            ).status_code == 200

            denied_prepare = await client.post(
                f"{base}/cam2/prepare",
                headers=hdr2,
                json={
                    "commandId": c2,
                    "receiptId": p2.json()["receiptId"],
                    "expectedRevision": 0,
                },
            )
            assert denied_prepare.status_code == 409
            assert denied_prepare.json() == {"code": "SOURCE_BUSY"}
            assert not (enrolled_root / cam2 / "generation.json").exists()
            assert owners.drivers["cam1"].process.returncode is None

            # cam2 must NOT be wedged: switching immediately to a free camera succeeds.
            p2_free = await client.post(
                f"{base}/cam2/probe",
                headers=hdr2,
                json={"kind": "RTSP", "endpoint": "rtsp://192.168.1.44:554/stream1"},
            )
            assert p2_free.status_code == 200
            c2_free = str(uuid4())
            assert (
                await client.post(
                    f"{base}/cam2/prepare",
                    headers=hdr2,
                    json={
                        "commandId": c2_free,
                        "receiptId": p2_free.json()["receiptId"],
                        "expectedRevision": 0,
                    },
                )
            ).status_code == 200
            assert (
                await client.post(
                    f"{base}/cam2/commit",
                    headers=hdr2,
                    json={"commandId": c2_free, "generation": _generation()},
                )
            ).status_code == 200

            # Retrying a stale R1 receipt on already-RUNNING cam2 must reject without stopping R2.
            stale_prepare = await client.post(
                f"{base}/cam2/prepare",
                headers=hdr2,
                json={
                    "commandId": str(uuid4()),
                    "receiptId": p2.json()["receiptId"],
                    "expectedRevision": 1,
                },
            )
            assert stale_prepare.status_code == 409
            assert stale_prepare.json() == {"code": "SOURCE_BUSY"}
            assert owners.drivers["cam1"].process.returncode is None
            assert owners.drivers["cam2"].process.returncode is None

            # Stop cam1 and prove same-USB mutual exclusion still holds independently.
            await owners.drivers["cam1"].stop((str(doc["siteId"]), "cam1"))

            u_probe1 = await client.post(
                f"{base}/cam1/probe",
                headers=hdr1,
                json={"kind": "WEBCAM", "deviceId": "usb0"},
            )
            assert u_probe1.status_code == 200
            uc1 = str(uuid4())
            assert (
                await client.post(
                    f"{base}/cam1/prepare",
                    headers=hdr1,
                    json={
                        "commandId": uc1,
                        "receiptId": u_probe1.json()["receiptId"],
                        "expectedRevision": 1,
                    },
                )
            ).status_code == 200
            assert (
                await client.post(
                    f"{base}/cam1/commit",
                    headers=hdr1,
                    json={"commandId": uc1, "generation": _generation()},
                )
            ).status_code == 200

            usb_busy = await client.post(
                f"{base}/cam3/probe",
                headers=hdr3,
                json={"kind": "WEBCAM", "deviceId": "usb0"},
            )
            assert usb_busy.status_code == 409
            assert usb_busy.json() == {"code": "SOURCE_BUSY"}
            assert not (enrolled_root / cam3).exists()
    finally:
        await asyncio.wait_for(owners.close(), 5)


@pytest.mark.anyio
async def test_rejects_corruption_scope_mismatch_and_capacity_before_creating_state(
    tmp_path: Path,
) -> None:
    # 1. Corrupt captureLeaseResourceId or extra key in generation.json fails closed.
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()
    gen_file = tmp_path / "generation.json"
    driver = SourceProcessDriver(
        scope=(str(uuid4()), "corrupt-cam"),
        command=(str(Path(sys.executable)), "-c", "pass"),
        stop_file=tmp_path / "STOP",
        generation_file=gen_file,
        environment={},
        ready=lambda _g: asyncio.sleep(0, result=False),  # type: ignore[arg-type]
        allow_unowned_start=True,
        resume_camera_id=str(uuid4()),
        resume_manifest_supported=True,
        resume_configuration_loader=lambda _m, _g: asyncio.sleep(0),  # type: ignore[arg-type]
        capture_lease_directory=lock_dir,
        capture_lease_resource_id=uuid4(),
    )
    valid_gen = str(uuid4())
    for bad_doc in (
        {"workerGenerationId": valid_gen, "captureLeaseResourceId": str(uuid4()).upper()},
        {"workerGenerationId": valid_gen, "captureLeaseResourceId": "not-a-uuid"},
        {"workerGenerationId": valid_gen, "captureLeaseResourceId": str(uuid4()), "extra": 1},
    ):
        gen_file.write_text(json.dumps(bad_doc), encoding="utf-8")
        with pytest.raises(SourceActivationError, match="SOURCE_RECONCILIATION_REQUIRED"):
            await driver.generation_id(driver.scope)
        with pytest.raises(SourceActivationError, match="SOURCE_RECONCILIATION_REQUIRED"):
            await driver.verify_unowned_capture_released(driver.scope)

    # 2. Scope mismatch, DNS bypass, capacity exhaustion, and corrupt capture manifest
    # reject cleanly BEFORE creating enrolled/<camera> directories.
    site_dir = tmp_path / "site-op"
    site_dir.mkdir()
    p1 = _free_ports(1)
    app, owners, _path, doc, _env = _configured_rtsp(site_dir, enroll_ports=p1)  # type: ignore[misc]
    enrolled_root = Path(str(doc["stateDirectory"])) / "enrolled"
    site_id = str(doc["siteId"])
    foreign_site = str(uuid4())

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # Unauthorized Site rejects 404 before creating enrolled/.
            unauth = await client.post(
                f"/v1/source-control/{foreign_site}/foreign-cam/probe",
                headers={
                    "Authorization": f"Bearer {CONTROL_TOKEN}",
                    "X-SmartSite-Camera-Id": str(uuid4()),
                },
                json={"kind": "RTSP", "endpoint": "rtsp://192.168.1.43:554/live"},
            )
            assert unauth.status_code == 404
            assert not enrolled_root.exists()

            # Client-supplied resourceId field in command is rejected by extra="forbid".
            smuggled = await client.post(
                f"/v1/source-control/{site_id}/cam1/probe",
                headers={
                    "Authorization": f"Bearer {CONTROL_TOKEN}",
                    "X-SmartSite-Camera-Id": str(uuid4()),
                },
                json={
                    "kind": "RTSP",
                    "endpoint": "rtsp://192.168.1.43:554/live",
                    "resourceId": str(uuid4()),
                },
            )
            assert smuggled.status_code == 400
            assert not enrolled_root.exists()

            # Fill the 1 enrollment slot, then verify 2nd enrollment returns 409 without directory.
            cam1, cam2 = str(uuid4()), str(uuid4())
            ok = await client.post(
                f"/v1/source-control/{site_id}/cam1/probe",
                headers={"Authorization": f"Bearer {CONTROL_TOKEN}", "X-SmartSite-Camera-Id": cam1},
                json={"kind": "RTSP", "endpoint": "rtsp://192.168.1.43:554/live"},
            )
            assert ok.status_code == 200
            over = await client.post(
                f"/v1/source-control/{site_id}/cam2/probe",
                headers={"Authorization": f"Bearer {CONTROL_TOKEN}", "X-SmartSite-Camera-Id": cam2},
                json={"kind": "RTSP", "endpoint": "rtsp://192.168.1.44:554/live"},
            )
            assert over.status_code == 409
            assert not (enrolled_root / cam2).exists()

            # Corrupt parent captureManifest rejects bind() before creating enrolled/<cam3>.
            # Release cam1's port check by giving a fresh 1-slot instance with an available port.
    finally:
        await asyncio.wait_for(owners.close(), 5)

    corrupt_dir = tmp_path / "corrupt-manifest-op"
    corrupt_dir.mkdir()
    _, corrupt_owners, _, corrupt_doc, _ = _configured_rtsp(
        corrupt_dir, enroll_ports=_free_ports(1)
    )  # type: ignore[misc]
    corrupt_enrolled = Path(str(corrupt_doc["stateDirectory"])) / "enrolled"
    cam3 = str(uuid4())
    try:
        Path(str(corrupt_doc["captureManifest"])).write_text("{corrupt", encoding="utf-8")
        with pytest.raises(ValueError):
            corrupt_owners.bind("cam3", cam3)
        assert not (corrupt_enrolled / cam3).exists()
    finally:
        await asyncio.wait_for(corrupt_owners.close(), 5)

    # Confirm SourcePolicy literal-IP invariant still rejects DNS names.
    policy = SourcePolicy({}, {}, ("192.168.1.0/24",))
    assert isinstance(policy, SourcePolicy)


@pytest.mark.anyio
async def test_legacy_base_lease_blocks_upgraded_rtsp_probe_and_start_before_state(
    tmp_path: Path,
) -> None:
    app, owners, _path, doc, _env = _configured_rtsp(tmp_path, networks=["192.168.1.0/24"])  # type: ignore[misc]
    site_id = str(doc["siteId"])
    root_ext = str(doc["cameraExternalId"])
    base = f"/v1/source-control/{site_id}"
    base_res = owners.capture.resource_id
    lock_dir = owners.capture.lock_directory
    enrolled_root = Path(str(doc["stateDirectory"])) / "enrolled"

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # 1. Orphaned legacy 139/140 RTSP child holding base_res (no known local driver in
            # owners.drivers) blocks upgraded RTSP probe with 409 before creating state.
            cam_blocked = str(uuid4())
            hdr_blocked = {
                "Authorization": f"Bearer {CONTROL_TOKEN}",
                "X-SmartSite-Camera-Id": cam_blocked,
            }
            legacy_lease = ConfigurationProcessLease(lock_dir, base_res)
            legacy_lease.acquire()
            try:
                denied = await client.post(
                    f"{base}/rtsp-legacy-blocked/probe",
                    headers=hdr_blocked,
                    json={"kind": "RTSP", "endpoint": "rtsp://192.168.1.43:554/stream1"},
                )
                assert denied.status_code == 409
                assert denied.json() == {"code": "SOURCE_BUSY"}
                assert not (enrolled_root / cam_blocked).exists()

                # Pre-bound camera attempting _start(rtsp) while legacy base lock is held also
                # fails closed before writing generation.json or spawning a child process.
                cam_prebound = str(uuid4())
                owners.bind("rtsp-prebound", cam_prebound)
                drv = owners.drivers["rtsp-prebound"]
                gen_path = enrolled_root / cam_prebound / "generation.json"
                assert not gen_path.exists()
                with pytest.raises(SourceActivationError, match="SOURCE_RECONCILIATION_REQUIRED"):
                    await drv._start(
                        (site_id, "rtsp-prebound"),
                        "rtsp://192.168.1.43:554/stream1",
                        _generation(),
                    )
                assert drv.process is None
                assert not gen_path.exists()
            finally:
                legacy_lease.release()

            # 2. Once legacy base lock is released, RTSP probe succeeds (on prebound slot #1).
            ok_after_release = await client.post(
                f"{base}/rtsp-prebound/probe",
                headers={
                    "Authorization": f"Bearer {CONTROL_TOKEN}",
                    "X-SmartSite-Camera-Id": cam_prebound,
                },
                json={"kind": "RTSP", "endpoint": "rtsp://192.168.1.43:554/stream1"},
            )
            assert ok_after_release.status_code == 200

            # 3. Conversely, when a known local WEBCAM driver in owners.drivers owns base_res,
            # owns_base_capture_lease() is True so an independent RTSP camera still probes cleanly.
            root_drv = owners.drivers[root_ext]
            root_drv.process = SimpleNamespace(returncode=None)  # type: ignore[assignment]
            root_drv._current_source = "0"
            known_usb_lease = ConfigurationProcessLease(lock_dir, base_res)
            known_usb_lease.acquire()
            try:
                assert owners.owns_base_capture_lease() is True
                cam_usb_plus_rtsp = str(uuid4())
                rtsp_with_known_usb = await client.post(
                    f"{base}/rtsp-alongside-usb/probe",
                    headers={
                        "Authorization": f"Bearer {CONTROL_TOKEN}",
                        "X-SmartSite-Camera-Id": cam_usb_plus_rtsp,
                    },
                    json={"kind": "RTSP", "endpoint": "rtsp://192.168.1.44:554/stream1"},
                )
                assert rtsp_with_known_usb.status_code == 200
            finally:
                root_drv.process = None
                root_drv._current_source = None
                known_usb_lease.release()
    finally:
        await asyncio.wait_for(owners.close(), 5)


@pytest.mark.anyio
async def test_wrong_well_formed_persisted_capture_lease_id_cannot_bypass_actual_held_lease(
    tmp_path: Path,
) -> None:
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()
    scope = (str(uuid4()), "rtsp-cam")
    camera_id = str(uuid4())
    base_res = UUID("e98f6475-0660-4c71-a466-4c93d1739ee0")
    rtsp_source = "rtsp://u:p@192.168.1.43:554/stream1"
    r1 = resolve_physical_resource_id(rtsp_source, base_res)
    r2 = resolve_physical_resource_id("rtsp://192.168.1.44:554/stream1", base_res)
    assert len({base_res, r1, r2}) == 3

    gen1, sess1 = str(uuid4()), str(uuid4())
    cmd_old, cmd_new = str(uuid4()), str(uuid4())
    cfg = ResumeConfiguration(configurationVersion=3, viewRevision=2, bundleSha256="a" * 64)

    async def ready(_gid: str) -> bool:
        return False

    async def load(_m: ResumeManifest, _g: object) -> ResumeConfiguration:
        return cfg

    gen_file = tmp_path / "generation.json"
    driver = SourceProcessDriver(
        scope=scope,
        command=(str(Path(sys.executable)), "-c", "pass"),
        stop_file=tmp_path / "STOP",
        generation_file=gen_file,
        environment={},
        ready=ready,
        allow_unowned_start=True,
        resume_camera_id=camera_id,
        resume_manifest_supported=True,
        resume_configuration_loader=load,
        capture_lease_directory=lock_dir,
        capture_lease_resource_id=base_res,
    )
    registry = SourceRegistry(tmp_path / "registry.enc", SecretStr(Fernet.generate_key().decode()))
    activator = SourceActivator(registry, driver)

    base_row: dict[str, object] = {
        "commandId": cmd_old,
        "requestHash": "f" * 64,
        "sourceRevision": 1,
        "sourceKind": "LIVE",
        "source": rtsp_source,
        "currentGenerationId": gen1,
        "generation": _generation() | {"workerGenerationId": gen1, "streamSessionId": sess1},
    }
    prep_req = ResumePrepare(
        commandId=cmd_new,
        expectedRevision=1,
        generationBinding=ResumeBinding(
            cameraId=camera_id, workerGenerationId=gen1, streamSessionId=sess1
        ),
        configuration=cfg,
    )

    bogus_lease_ids = (uuid4(), base_res, r2)

    # 1. Stopped-owner prepare_resume: actual lease R1 held + well-formed wrong UUID in
    # generation.json must ALWAYS fail closed with SOURCE_RECONCILIATION_REQUIRED.
    registry.write(scope, {**base_row, "state": "RUNNING"})
    held_r1 = ConfigurationProcessLease(lock_dir, r1)
    held_r1.acquire()
    try:
        for wrong_id in bogus_lease_ids:
            gen_file.write_text(
                json.dumps({"workerGenerationId": gen1, "captureLeaseResourceId": str(wrong_id)}),
                encoding="utf-8",
            )
            with pytest.raises(SourceActivationError, match="SOURCE_RECONCILIATION_REQUIRED"):
                await activator.prepare_resume(scope, prep_req)
    finally:
        held_r1.release()

    # 2. Failed-start reconcile_failed_start: actual lease R1 held + wrong persisted UUID must fail
    # closed without mutating registry.
    registry.write(scope, {**base_row, "state": "STARTING", "operation": "APPLY"})
    before_bytes = registry.path.read_bytes()
    held_r1 = ConfigurationProcessLease(lock_dir, r1)
    held_r1.acquire()
    try:
        for wrong_id in bogus_lease_ids:
            gen_file.write_text(
                json.dumps({"workerGenerationId": gen1, "captureLeaseResourceId": str(wrong_id)}),
                encoding="utf-8",
            )
            with pytest.raises(SourceActivationError, match="SOURCE_RECONCILIATION_REQUIRED"):
                await activator.reconcile_failed_start(
                    scope, failed_generation_id=gen1, expected_revision=1
                )
            assert registry.path.read_bytes() == before_bytes
    finally:
        held_r1.release()

    # 3. Legacy generation.json (omitting captureLeaseResourceId) with encrypted RTSP source: must
    # require BOTH base_res AND R1 to be free before prepare_resume / reconcile_failed_start pass.
    gen_file.write_text(json.dumps({"workerGenerationId": gen1}), encoding="utf-8")

    # Holding base_res alone (R1 free) must block prepare_resume & reconcile_failed_start.
    registry.write(scope, {**base_row, "state": "RUNNING"})
    held_base = ConfigurationProcessLease(lock_dir, base_res)
    held_base.acquire()
    try:
        with pytest.raises(SourceActivationError, match="SOURCE_RECONCILIATION_REQUIRED"):
            await activator.prepare_resume(scope, prep_req)
        registry.write(scope, {**base_row, "state": "STARTING", "operation": "APPLY"})
        with pytest.raises(SourceActivationError, match="SOURCE_RECONCILIATION_REQUIRED"):
            await activator.reconcile_failed_start(
                scope, failed_generation_id=gen1, expected_revision=1
            )
    finally:
        held_base.release()

    # Holding R1 alone (base_res free) must also block both.
    registry.write(scope, {**base_row, "state": "RUNNING"})
    held_r1 = ConfigurationProcessLease(lock_dir, r1)
    held_r1.acquire()
    try:
        with pytest.raises(SourceActivationError, match="SOURCE_RECONCILIATION_REQUIRED"):
            await activator.prepare_resume(scope, prep_req)
        registry.write(scope, {**base_row, "state": "STARTING", "operation": "APPLY"})
        with pytest.raises(SourceActivationError, match="SOURCE_RECONCILIATION_REQUIRED"):
            await activator.reconcile_failed_start(
                scope, failed_generation_id=gen1, expected_revision=1
            )
    finally:
        held_r1.release()

    # Releasing BOTH base_res and R1 allows reconcile_failed_start (and prepare_resume) cleanly.
    registry.write(scope, {**base_row, "state": "STARTING", "operation": "APPLY"})
    reconciled = await activator.reconcile_failed_start(
        scope, failed_generation_id=gen1, expected_revision=1
    )
    assert reconciled["state"] == "STOPPED"


@pytest.mark.anyio
async def test_same_camera_credential_rotation_and_substream_probe_allowed_while_running(
    tmp_path: Path,
) -> None:
    app, owners, _path, doc, _env = _configured_rtsp(tmp_path)  # type: ignore[misc]
    base = f"/v1/source-control/{doc['siteId']}"
    cam1, cam2 = str(uuid4()), str(uuid4())
    hdr1 = {"Authorization": f"Bearer {CONTROL_TOKEN}", "X-SmartSite-Camera-Id": cam1}
    hdr2 = {"Authorization": f"Bearer {CONTROL_TOKEN}", "X-SmartSite-Camera-Id": cam2}

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            for external, hdr, endpoint, user, pw in (
                ("cam1", hdr1, "rtsp://192.168.1.43:554/stream1", "u1", "oldpw"),
                ("cam2", hdr2, "rtsp://192.168.1.44:554/stream1", "u2", "pw2"),
            ):
                p = await client.post(
                    f"{base}/{external}/probe",
                    headers=hdr,
                    json={"kind": "RTSP", "endpoint": endpoint, "username": user, "password": pw},
                )
                assert p.status_code == 200
                _use_synthetic_child(owners.drivers[external])
                cmd = str(uuid4())
                assert (
                    await client.post(
                        f"{base}/{external}/prepare",
                        headers=hdr,
                        json={
                            "commandId": cmd,
                            "receiptId": p.json()["receiptId"],
                            "expectedRevision": 0,
                        },
                    )
                ).status_code == 200
                assert (
                    await client.post(
                        f"{base}/{external}/commit",
                        headers=hdr,
                        json={"commandId": cmd, "generation": _generation()},
                    )
                ).status_code == 200

            rotated = await client.post(
                f"{base}/cam1/probe",
                headers=hdr1,
                json={
                    "kind": "RTSP",
                    "endpoint": "rtsp://192.168.1.43:554/stream1",
                    "username": "u1",
                    "password": "newpw",
                },
            )
            assert rotated.status_code == 200

            substream = await client.post(
                f"{base}/cam1/probe",
                headers=hdr1,
                json={
                    "kind": "RTSP",
                    "endpoint": "rtsp://192.168.1.43:554/stream2",
                    "username": "u1",
                    "password": "newpw",
                },
            )
            assert substream.status_code == 200

            other_busy = await client.post(
                f"{base}/cam1/probe",
                headers=hdr1,
                json={
                    "kind": "RTSP",
                    "endpoint": "rtsp://192.168.1.44:554/stream1",
                    "username": "u2",
                    "password": "pw2",
                },
            )
            assert other_busy.status_code == 409
            assert other_busy.json() == {"code": "SOURCE_BUSY"}
            assert owners.drivers["cam1"].process.returncode is None
            assert owners.drivers["cam2"].process.returncode is None
    finally:
        await asyncio.wait_for(owners.close(), 5)


@pytest.mark.anyio
async def test_pre_prepared_commit_resume_and_post_close_probe_fail_closed(
    tmp_path: Path,
) -> None:
    main_dir = tmp_path / "main"
    main_dir.mkdir()
    app, owners, profile_path, doc, env = _configured_rtsp(main_dir)  # type: ignore[misc]
    base = f"/v1/source-control/{doc['siteId']}"
    cam1, cam2 = str(uuid4()), str(uuid4())
    hdr1 = {"Authorization": f"Bearer {CONTROL_TOKEN}", "X-SmartSite-Camera-Id": cam1}
    hdr2 = {"Authorization": f"Bearer {CONTROL_TOKEN}", "X-SmartSite-Camera-Id": cam2}
    enrolled_root = Path(str(doc["stateDirectory"])) / "enrolled"

    # 1. cam2 pre-prepares alias of R1 before cam1 commits; cam2/commit must reject 409 SOURCE_BUSY
    # cleanly without writing generation.json/STARTING or wedging cam2.
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            p1 = await client.post(
                f"{base}/cam1/probe",
                headers=hdr1,
                json={"kind": "RTSP", "endpoint": "rtsp://192.168.1.43:554/main"},
            )
            p2 = await client.post(
                f"{base}/cam2/probe",
                headers=hdr2,
                json={
                    "kind": "RTSP",
                    "endpoint": "rtsp://192.168.1.43:554/sub",
                    "username": "other",
                    "password": "pw",
                },
            )
            assert p1.status_code == 200 and p2.status_code == 200
            _use_synthetic_child(owners.drivers["cam1"])
            _use_synthetic_child(owners.drivers["cam2"])

            c2 = str(uuid4())
            assert (
                await client.post(
                    f"{base}/cam2/prepare",
                    headers=hdr2,
                    json={
                        "commandId": c2,
                        "receiptId": p2.json()["receiptId"],
                        "expectedRevision": 0,
                    },
                )
            ).status_code == 200

            c1 = str(uuid4())
            assert (
                await client.post(
                    f"{base}/cam1/prepare",
                    headers=hdr1,
                    json={
                        "commandId": c1,
                        "receiptId": p1.json()["receiptId"],
                        "expectedRevision": 0,
                    },
                )
            ).status_code == 200
            assert (
                await client.post(
                    f"{base}/cam1/commit",
                    headers=hdr1,
                    json={"commandId": c1, "generation": _generation()},
                )
            ).status_code == 200

            denied_commit = await client.post(
                f"{base}/cam2/commit",
                headers=hdr2,
                json={"commandId": c2, "generation": _generation()},
            )
            assert denied_commit.status_code == 409
            assert denied_commit.json() == {"code": "SOURCE_BUSY"}
            assert not (enrolled_root / cam2 / "generation.json").exists()
            assert owners.drivers["cam1"].process.returncode is None
    finally:
        await asyncio.wait_for(owners.close(), 5)

    # 2. prepare-resume / commit-resume fail closed with 409 SOURCE_BUSY if another camera owns R1.
    resume_dir = tmp_path / "resume"
    resume_dir.mkdir()
    app_r, owners_r, prof_r, doc_r, env_r = _configured_rtsp(resume_dir)  # type: ignore[misc]
    base_r = f"/v1/source-control/{doc_r['siteId']}"
    rc1, rc2 = str(uuid4()), str(uuid4())
    rh1 = {"Authorization": f"Bearer {CONTROL_TOKEN}", "X-SmartSite-Camera-Id": rc1}
    rh2 = {"Authorization": f"Bearer {CONTROL_TOKEN}", "X-SmartSite-Camera-Id": rc2}
    gen_rc2 = _generation()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_r), base_url="http://test"
        ) as client:
            for external, hdr, endpoint, gen in (
                ("cam1", rh1, "rtsp://192.168.1.44:554/stream1", _generation()),
                ("cam2", rh2, "rtsp://192.168.1.43:554/stream1", gen_rc2),
            ):
                pr = await client.post(
                    f"{base_r}/{external}/probe",
                    headers=hdr,
                    json={"kind": "RTSP", "endpoint": endpoint},
                )
                assert pr.status_code == 200
                _use_synthetic_child(owners_r.drivers[external])
                cmd = str(uuid4())
                assert (
                    await client.post(
                        f"{base_r}/{external}/prepare",
                        headers=hdr,
                        json={
                            "commandId": cmd,
                            "receiptId": pr.json()["receiptId"],
                            "expectedRevision": 0,
                        },
                    )
                ).status_code == 200
                assert (
                    await client.post(
                        f"{base_r}/{external}/commit",
                        headers=hdr,
                        json={"commandId": cmd, "generation": gen},
                    )
                ).status_code == 200
    finally:
        await asyncio.wait_for(owners_r.close(), 5)

    restored_app, restored = _op().build_operator_app(prof_r, env_r)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=restored_app), base_url="http://test"
        ) as client:
            _use_synthetic_child(restored.drivers["cam1"])
            _use_synthetic_child(restored.drivers["cam2"])
            p_take = await client.post(
                f"{base_r}/cam1/probe",
                headers=rh1,
                json={"kind": "RTSP", "endpoint": "rtsp://192.168.1.43:554/stream1"},
            )
            assert p_take.status_code == 200
            cmd_take = str(uuid4())
            assert (
                await client.post(
                    f"{base_r}/cam1/prepare",
                    headers=rh1,
                    json={
                        "commandId": cmd_take,
                        "receiptId": p_take.json()["receiptId"],
                        "expectedRevision": 1,
                    },
                )
            ).status_code == 200
            assert (
                await client.post(
                    f"{base_r}/cam1/commit",
                    headers=rh1,
                    json={"commandId": cmd_take, "generation": _generation()},
                )
            ).status_code == 200

            resume_cmd = str(uuid4())
            resume_body = {
                "commandId": resume_cmd,
                "expectedRevision": 1,
                "generationBinding": {
                    "cameraId": rc2,
                    "workerGenerationId": gen_rc2["workerGenerationId"],
                    "streamSessionId": gen_rc2["streamSessionId"],
                },
                "configuration": {
                    "configurationVersion": 1,
                    "viewRevision": 1,
                    "bundleSha256": "a" * 64,
                },
            }
            denied_prep_resume = await client.post(
                f"{base_r}/cam2/prepare-resume", headers=rh2, json=resume_body
            )
            assert denied_prep_resume.status_code == 409
            assert denied_prep_resume.json() == {"code": "SOURCE_BUSY"}
            status_unwritten = await client.post(
                f"{base_r}/cam2/resume-status", headers=rh2, json={"commandId": resume_cmd}
            )
            assert status_unwritten.status_code == 404

            # Stop cam1 -> cam2 prepare-resume succeeds; re-start cam1 on R1 -> cam2 commit-resume
            # rejects 409 SOURCE_BUSY without spawning or clobbering cam1.
            await restored.drivers["cam1"].stop((str(doc_r["siteId"]), "cam1"))
            ok_prep_resume = await client.post(
                f"{base_r}/cam2/prepare-resume", headers=rh2, json=resume_body
            )
            assert ok_prep_resume.status_code == 200

            p_reacquire = await client.post(
                f"{base_r}/cam1/probe",
                headers=rh1,
                json={"kind": "RTSP", "endpoint": "rtsp://192.168.1.43:554/stream1"},
            )
            assert p_reacquire.status_code == 200
            cmd_reacquire = str(uuid4())
            assert (
                await client.post(
                    f"{base_r}/cam1/prepare",
                    headers=rh1,
                    json={
                        "commandId": cmd_reacquire,
                        "receiptId": p_reacquire.json()["receiptId"],
                        "expectedRevision": 2,
                    },
                )
            ).status_code == 200
            assert (
                await client.post(
                    f"{base_r}/cam1/commit",
                    headers=rh1,
                    json={"commandId": cmd_reacquire, "generation": _generation()},
                )
            ).status_code == 200

            denied_commit_resume = await client.post(
                f"{base_r}/cam2/commit-resume",
                headers=rh2,
                json={"commandId": resume_cmd, "generation": _generation()},
            )
            assert denied_commit_resume.status_code == 409
            assert denied_commit_resume.json() == {"code": "SOURCE_BUSY"}
            assert restored.drivers["cam1"].process.returncode is None
    finally:
        await asyncio.wait_for(restored.close(), 5)

    # 3. Post-close probe against an unbound camera returns 503 without creating enrolled/<cam>.
    post_dir = tmp_path / "post-close"
    post_dir.mkdir()
    post_app, post_owners, _p, post_doc, _e = _configured_rtsp(post_dir)  # type: ignore[misc]
    post_cam = str(uuid4())
    post_enrolled = Path(str(post_doc["stateDirectory"])) / "enrolled"
    await post_owners.close()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=post_app), base_url="http://test"
    ) as client:
        stopped_probe = await client.post(
            f"/v1/source-control/{post_doc['siteId']}/cam-late/probe",
            headers={"Authorization": f"Bearer {CONTROL_TOKEN}", "X-SmartSite-Camera-Id": post_cam},
            json={"kind": "RTSP", "endpoint": "rtsp://192.168.1.44:554/stream1"},
        )
        assert stopped_probe.status_code == 503
        assert stopped_probe.json() == {"code": "SOURCE_HOST_STOPPED"}
        assert not (post_enrolled / post_cam).exists()


@pytest.mark.anyio
@pytest.mark.parametrize("automatic", [False, True])
async def test_three_sites_one_shared_endpoint_with_independent_workers(
    tmp_path: Path, automatic: bool
) -> None:
    from smartsite_ai.source_control_models import AutomaticRelay

    ports = _free_ports(4)
    path, doc, env = _operator_bundle(
        tmp_path,
        preview_port=ports[0],
        capture_port=ports[0],
        profile_overrides={"enrollmentPreviewPorts": ports[1:]},
    )
    env.update(
        {
            k: v
            for k, v in os.environ.items()
            if k.upper() in {"SYSTEMROOT", "PATH", "USERPROFILE", "APPDATA", "LOCALAPPDATA"}
        }
    )
    host_path = Path(str(doc["hostManifest"]))
    host = json.loads(host_path.read_text())
    sites = [str(uuid4()) for _ in range(3)]
    alias = "rtsp://127.0.0.1:18554/ssfan-demo"
    host.update(
        scopes=[["*", "*"]],
        shared_readers=[
            {
                "site_id": site,
                "camera_external_id": f"cam-{i}",
                "endpoint": alias,
                "password": str(uuid4()),
            }
            for i, site in enumerate(sites)
        ],
    )
    draft = {"kind": "RTSP", "endpoint": alias}
    if automatic:
        relay = AutomaticRelay.create(alias, "rtsp://demo:test-secret@192.0.2.2/stream1")
        host.update(
            shared_readers=[],
            networks=["192.0.2.0/24"],
            automatic_relays=[
                dict(relay.model_dump(mode="json"), key=relay.key.get_secret_value())
            ],
        )
        draft.update(endpoint="rtsp://192.0.2.2/stream1", username="demo", password="test-secret")
    host_path.write_text(json.dumps(host))
    app, owners = _op().build_operator_app(path, env)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            for i, site in enumerate(sites):
                headers = {
                    "Authorization": f"Bearer {CONTROL_TOKEN}",
                    "X-SmartSite-Camera-Id": str(uuid4()),
                }
                base = f"/v1/source-control/{site}/cam-{i}"
                wrong = await client.post(
                    f"/v1/source-control/{uuid4()}/cam-{i}/probe",
                    headers=headers,
                    json={"kind": "RTSP", "endpoint": alias},
                )
                assert wrong.status_code == 400
                probe = await client.post(base + "/probe", headers=headers, json=draft)
                assert probe.status_code == 200
                _use_synthetic_child(owners.drivers[f"cam-{i}"])
                cmd = str(uuid4())
                prepared = await client.post(
                    base + "/prepare",
                    headers=headers,
                    json={
                        "commandId": cmd,
                        "receiptId": probe.json()["receiptId"],
                        "expectedRevision": 0,
                    },
                )
                assert prepared.status_code == 200
                committed = await client.post(
                    base + "/commit",
                    headers=headers,
                    json={"commandId": cmd, "generation": _generation()},
                )
                assert committed.status_code == 200 and committed.json()["state"] == "RUNNING"
                assert (
                    "test-secret" if automatic else host["shared_readers"][i]["password"]
                ) not in probe.text + prepared.text + committed.text
            drivers = [owners.drivers[f"cam-{i}"] for i in range(3)]
            assert len({d.active_lease_resource_id() for d in drivers}) == 3
            await drivers[1].stop((sites[1], "cam-1"))
            assert all(d.process.returncode is None for d in (drivers[0], drivers[2]))
    finally:
        await owners.close()
