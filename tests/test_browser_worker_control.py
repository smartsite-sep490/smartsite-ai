"""TDD tests for private AI-side browser worker control host (no real DB/camera/model)."""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import json
import logging
import os
import re
import socket
import sys
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from starlette.requests import Request
from test_source_operator import CONTROL_TOKEN, PREVIEW_TOKEN, _op, _operator_bundle

MODULE = "smartsite_ai.browser_worker_control"
FIXTURE_CHILD = Path(__file__).parent / "fixtures" / "browser_worker_synthetic_child.py"


def _mod():
    assert importlib.util.find_spec(MODULE) is not None, "browser_worker_control module missing"
    return importlib.import_module(MODULE)


def _utc_ms(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _free_ports(count: int) -> list[int]:
    sockets: list[socket.socket] = []
    ports: list[int] = []
    try:
        for _ in range(count):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(("127.0.0.1", 0))
            sockets.append(s)
            ports.append(s.getsockname()[1])
    finally:
        for s in sockets:
            s.close()
    return ports


def _payload(
    *,
    site_id: str,
    camera_id: str,
    generation_id: str,
    lease_id: str | None = None,
    camera_external_id: str = "browser-cam-1",
    reader_secret: str | None = None,
    gen_secret: str | None = None,
    expires_at: datetime | None = None,
) -> dict[str, Any]:
    lease = lease_id or str(uuid4())
    return {
        "cameraExternalId": camera_external_id,
        "reader": {
            "siteId": site_id,
            "cameraId": camera_id,
            "leaseId": lease,
            "readerSecret": reader_secret or ("r" * 43),
        },
        "generation": {
            "workerGenerationId": generation_id,
            "streamSessionId": lease,
            "secret": gen_secret or ("g" * 43),
            "expiresAt": _utc_ms(expires_at or (datetime.now(UTC) + timedelta(seconds=120))),
        },
    }


def _configure(
    tmp_path: Path,
    *,
    browser_ports: list[int] | None = None,
    scopes: list[list[str]] | None = None,
    enrollment_ports: list[int] | None = None,
    extra_env: dict[str, str] | None = None,
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    overrides: dict[str, object] = {}
    if browser_ports is not None:
        overrides["browserWorkerPreviewPorts"] = browser_ports
    if enrollment_ports is not None:
        overrides["enrollmentPreviewPorts"] = enrollment_ports
    path, doc, env = _operator_bundle(
        tmp_path,
        host_scopes=scopes if scopes is not None else None,
        profile_overrides=overrides or None,
    )
    if scopes is None:
        host_path = Path(str(doc["hostManifest"]))
        host_doc = json.loads(host_path.read_text(encoding="utf-8"))
        host_doc["scopes"] = [[doc["siteId"], "*"]]
        host_path.write_text(json.dumps(host_doc), encoding="utf-8")
    merged_env = dict(env)
    for key in (
        "PATH",
        "Path",
        "SystemRoot",
        "SYSTEMROOT",
        "WINDIR",
        "TEMP",
        "TMP",
        "USERPROFILE",
        "APPDATA",
        "LOCALAPPDATA",
    ):
        if key in os.environ:
            merged_env[key] = os.environ[key]
    if extra_env:
        merged_env.update(extra_env)
    return path, doc, merged_env


def _auth_headers(camera_id: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {CONTROL_TOKEN}",
        "X-SmartSite-Camera-Id": camera_id,
    }


def _preview_headers(camera_id: str | None = None) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {PREVIEW_TOKEN}"}
    if camera_id is not None:
        headers["X-SmartSite-Camera-Id"] = camera_id
    return headers


def _assert_no_secrets(text: str, *, reader_secret: str = "r" * 43, gen_secret: str = "g" * 43):
    assert CONTROL_TOKEN not in text
    assert PREVIEW_TOKEN not in text
    assert reader_secret not in text
    assert gen_secret not in text


class _StubProcess:
    def __init__(self, *, exit_immediately: int | None = None, hang_forever: bool = False) -> None:
        self.returncode: int | None = exit_immediately
        self.hang_forever = hang_forever
        self.terminated = 0
        self.killed = 0
        self._done = asyncio.Event()
        if exit_immediately is not None:
            self._done.set()

    def terminate(self) -> None:
        self.terminated += 1
        if not self.hang_forever and self.returncode is None:
            self.returncode = 0
            self._done.set()

    def kill(self) -> None:
        self.killed += 1
        if not self.hang_forever and self.returncode is None:
            self.returncode = -9
            self._done.set()

    def finish(self, code: int = 0) -> None:
        if self.returncode is None:
            self.returncode = code
        self._done.set()

    async def wait(self) -> int:
        await self._done.wait()
        return 0 if self.returncode is None else self.returncode


def test_profile_default_off_port_collisions_and_wildcard_requirement(tmp_path: Path) -> None:
    _mod()
    op = _op()
    profile_path, doc, env = _operator_bundle(tmp_path)
    loaded = op.load_operator_profile(profile_path)
    assert loaded.browser_worker_preview_ports == ()

    with TestClient(op.build_operator_app(profile_path, env)[0]) as client:
        cam = str(uuid4())
        gen = str(uuid4())
        resp = client.get(
            f"/v1/browser-workers/{doc['siteId']}/{cam}/{gen}/status",
            headers=_auth_headers(cam),
        )
        assert resp.status_code == 404

    for bad_ports in (
        [0],
        [65536],
        [62039, 62039],
        [62036],
        [62039, 62040, 62041],
        "62039",
        [True],
    ):
        bad_path = tmp_path / f"bad-ports-{abs(hash(str(bad_ports)))}.json"
        bad_path.write_text(
            json.dumps({**doc, "browserWorkerPreviewPorts": bad_ports}), encoding="utf-8"
        )
        with pytest.raises(ValueError):
            op.load_operator_profile(bad_path)

    overlap_path = tmp_path / "overlap-enrollment.json"
    overlap_path.write_text(
        json.dumps(
            {
                **doc,
                "enrollmentPreviewPorts": [62037, 62038],
                "browserWorkerPreviewPorts": [62038],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        op.load_operator_profile(overlap_path)

    # Enabling browserWorkerPreviewPorts without wildcard site scope fails closed at startup.
    no_wildcard_path, _, no_wildcard_env = _configure(
        tmp_path / "no-wild",
        browser_ports=[62041],
        scopes=[[str(doc["siteId"]), str(doc["cameraExternalId"])]],
    )
    with pytest.raises(ValueError):
        op.build_operator_app(no_wildcard_path, no_wildcard_env)


def test_site_operators_default_off_and_strips_browser_ports_from_enrolled_cameras(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fake_capture(_source: str, _live: bool):
        return {
            "width": 2,
            "height": 2,
            "capturedAt": datetime.now(UTC).isoformat(),
            "imageDataUrl": "data:image/jpeg;base64,/9j/2Q==",
        }

    monkeypatch.setattr("smartsite_ai.tools.run_source_control.capture_source", fake_capture)
    _mod()
    op = _op()

    off_path, off_doc, off_env = _configure(
        tmp_path / "site-off", browser_ports=[], enrollment_ports=[62037, 62038]
    )
    with TestClient(op.build_operator_app(off_path, off_env)[0]) as client:
        cam, gen = str(uuid4()), str(uuid4())
        assert (
            client.get(
                f"/v1/browser-workers/{off_doc['siteId']}/{cam}/{gen}/status",
                headers=_auth_headers(cam),
            ).status_code
            == 404
        )

    on_path, on_doc, on_env = _configure(
        tmp_path / "site-on", browser_ports=[62041, 62042], enrollment_ports=[62037, 62038]
    )
    app, owners = op.build_operator_app(on_path, on_env)
    with TestClient(app) as client:
        new_cam = str(uuid4())
        probe_resp = client.post(
            f"/v1/source-control/{on_doc['siteId']}/enrolled-cam/probe",
            headers=_auth_headers(new_cam),
            json={"kind": "WEBCAM", "deviceId": "usb0"},
        )
        assert probe_resp.status_code == 200
        enrolled_profile = json.loads(
            (
                Path(str(on_doc["stateDirectory"])) / "enrolled" / new_cam / "operator-profile.json"
            ).read_text(encoding="utf-8")
        )
        assert "browserWorkerPreviewPorts" not in enrolled_profile
        assert owners.browser_workers is not None


def test_pre_spawn_boundary_rejections_fail_without_spawns_or_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _mod()
    op = _op()
    spawns = 0

    async def fail_spawn(*_args, **_kwargs):
        nonlocal spawns
        spawns += 1
        raise AssertionError("Validation must reject before spawn")

    monkeypatch.setattr(mod.asyncio, "create_subprocess_exec", fail_spawn)
    profile_path, doc, env = _configure(tmp_path, browser_ports=[62041])
    site_id = str(doc["siteId"])
    camera_id = str(uuid4())
    generation_id = str(uuid4())
    base = f"/v1/browser-workers/{site_id}/{camera_id}/{generation_id}"
    valid = _payload(site_id=site_id, camera_id=camera_id, generation_id=generation_id)
    workers_dir = Path(str(doc["stateDirectory"])) / "browser-workers"

    with TestClient(op.build_operator_app(profile_path, env)[0]) as client:
        for headers in (
            {},
            {"Authorization": "Bearer wrong-" + ("x" * 40), "X-SmartSite-Camera-Id": camera_id},
            [
                ("Authorization", f"Bearer {CONTROL_TOKEN}"),
                ("Authorization", f"Bearer {CONTROL_TOKEN}"),
                ("X-SmartSite-Camera-Id", camera_id),
            ],
        ):
            r = client.post(base + "/start", headers=headers, json=valid)
            assert r.status_code == 401
            assert r.headers.get("cache-control") == "no-store"

        for headers in (
            {"Authorization": f"Bearer {CONTROL_TOKEN}"},
            {"Authorization": f"Bearer {CONTROL_TOKEN}", "X-SmartSite-Camera-Id": "not-uuid"},
            {"Authorization": f"Bearer {CONTROL_TOKEN}", "X-SmartSite-Camera-Id": str(uuid4())},
            [
                ("Authorization", f"Bearer {CONTROL_TOKEN}"),
                ("X-SmartSite-Camera-Id", camera_id),
                ("X-SmartSite-Camera-Id", camera_id),
            ],
        ):
            assert client.post(base + "/start", headers=headers, json=valid).status_code == 400
            assert client.get(base + "/status", headers=headers).status_code == 400
            assert client.post(base + "/stop", headers=headers, json={}).status_code == 400

        foreign = str(uuid4())
        foreign_body = _payload(site_id=foreign, camera_id=camera_id, generation_id=generation_id)
        assert (
            client.post(
                f"/v1/browser-workers/{foreign}/{camera_id}/{generation_id}/start",
                headers=_auth_headers(camera_id),
                json=foreign_body,
            ).status_code
            == 404
        )
        assert (
            client.get(
                f"/v1/browser-workers/{foreign}/{camera_id}/{generation_id}/status",
                headers=_auth_headers(camera_id),
            ).status_code
            == 404
        )

        assert (
            client.get(base + "/status?extra=1", headers=_auth_headers(camera_id)).status_code
            == 400
        )
        assert (
            client.post(
                base + "/start?extra=1", headers=_auth_headers(camera_id), json=valid
            ).status_code
            == 400
        )
        assert (
            client.post(
                base + "/stop?extra=1", headers=_auth_headers(camera_id), json={}
            ).status_code
            == 400
        )
        assert (
            client.post(
                base + "/stop", headers=_auth_headers(camera_id), json={"force": True}
            ).status_code
            == 400
        )

        dup_raw = json.dumps(valid)[:-1] + f', "cameraExternalId": "{valid["cameraExternalId"]}"}}'
        assert (
            client.post(
                base + "/start",
                headers={**_auth_headers(camera_id), "Content-Type": "application/json"},
                content=dup_raw.encode("utf-8"),
            ).status_code
            == 400
        )
        assert (
            client.post(
                base + "/start",
                headers={**_auth_headers(camera_id), "Content-Type": "application/json"},
                content=b"{" + (b" " * 12_500) + b"}",
            ).status_code
            == 413
        )
        for bad_body in (
            {**valid, "url": "http://127.0.0.1:9999"},
            {**valid, "command": ["python"]},
            {**valid, "previewPort": 62041},
            {**valid, "modelSpec": "/tmp/evil.pt"},
            {**valid, "cameraExternalId": "   "},
            {**valid, "generation": {**valid["generation"], "cameraId": camera_id}},
            {**valid, "generation": {**valid["generation"], "schemaVersion": "1.0.0"}},
            _payload(
                site_id=site_id,
                camera_id=camera_id,
                generation_id=generation_id,
                expires_at=datetime.now(UTC) - timedelta(seconds=1),
            ),
            _payload(
                site_id=site_id,
                camera_id=camera_id,
                generation_id=generation_id,
                expires_at=datetime.now(UTC) + timedelta(minutes=6),
            ),
            _payload(
                site_id=site_id,
                camera_id=camera_id,
                generation_id=generation_id,
                reader_secret="short",
            ),
            {**valid, "reader": {**valid["reader"], "siteId": str(uuid4())}},
            {**valid, "reader": {**valid["reader"], "cameraId": str(uuid4())}},
            {**valid, "reader": {**valid["reader"], "leaseId": str(uuid4())}},
            {
                **valid,
                "generation": {**valid["generation"], "workerGenerationId": str(uuid4())},
            },
        ):
            r = client.post(base + "/start", headers=_auth_headers(camera_id), json=bad_body)
            assert r.status_code == 400
            _assert_no_secrets(r.text)

    assert spawns == 0
    assert not any(workers_dir.glob("*/*")) if workers_dir.exists() else True


@pytest.mark.anyio
async def test_mocked_child_lifecycle_idempotency_conflict_and_capacity(tmp_path: Path) -> None:
    mod = _mod()
    profile_path, doc, env = _configure(tmp_path, browser_ports=[62041])
    op = _op()
    profile = op.load_operator_profile(profile_path)
    host = mod.HostManifest.model_validate_json(profile.host_manifest.read_text(encoding="utf-8"))

    children: list[tuple[int, _StubProcess]] = []

    async def launch(*_args, **kwargs) -> _StubProcess:
        proc = _StubProcess()
        cmd = list(_args)
        idx = cmd.index("--preview-port") + 1
        children.append((int(cmd[idx]), proc))
        return proc

    manager = mod.BrowserWorkerHostManager(
        profile=profile,
        host=host,
        environ=env,
        launcher=launch,
        stop_timeout_seconds=0.1,
        kill_timeout_seconds=0.1,
    )
    api = FastAPI()
    api.include_router(mod.browser_worker_router(manager, mod.SecretStr(CONTROL_TOKEN)))

    site_id = str(doc["siteId"])
    cam1, cam2 = str(uuid4()), str(uuid4())
    gen1, gen2, gen_other, gen_unknown = str(uuid4()), str(uuid4()), str(uuid4()), str(uuid4())
    r_sec, g_sec = "R" * 43, "G" * 43
    body1 = _payload(
        site_id=site_id,
        camera_id=cam1,
        generation_id=gen1,
        reader_secret=r_sec,
        gen_secret=g_sec,
    )
    base1 = f"/v1/browser-workers/{site_id}/{cam1}/{gen1}"

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api), base_url="http://host"
        ) as client:
            s0 = await client.get(
                f"/v1/browser-workers/{site_id}/{cam1}/{gen_unknown}/status",
                headers=_auth_headers(cam1),
            )
            assert s0.status_code == 200
            assert s0.json() == {"state": "STOPPED", "generationId": gen_unknown}
            assert s0.headers["cache-control"] == "no-store"

            r1 = await client.post(base1 + "/start", headers=_auth_headers(cam1), json=body1)
            assert r1.status_code == 200
            assert r1.json() == {"state": "RUNNING", "generationId": gen1}
            assert r1.headers["cache-control"] == "no-store"
            _assert_no_secrets(r1.text, reader_secret=r_sec, gen_secret=g_sec)
            assert len(children) == 1
            assert children[0][0] == 62041

            r1_retry = await client.post(base1 + "/start", headers=_auth_headers(cam1), json=body1)
            assert r1_retry.status_code == 200
            assert r1_retry.json() == {"state": "RUNNING", "generationId": gen1}
            assert len(children) == 1

            altered = {**body1, "cameraExternalId": "tampered"}
            assert (
                await client.post(base1 + "/start", headers=_auth_headers(cam1), json=altered)
            ).status_code == 409

            r2 = await client.post(
                f"/v1/browser-workers/{site_id}/{cam1}/{gen2}/start",
                headers=_auth_headers(cam1),
                json=_payload(site_id=site_id, camera_id=cam1, generation_id=gen2),
            )
            assert r2.status_code == 409

            stop_other = await client.post(
                f"/v1/browser-workers/{site_id}/{cam1}/{gen_other}/stop",
                headers=_auth_headers(cam1),
                json={},
            )
            assert stop_other.status_code == 200
            assert stop_other.json() == {"state": "STOPPED", "generationId": gen_other}
            assert (await client.get(base1 + "/status", headers=_auth_headers(cam1))).json() == {
                "state": "RUNNING",
                "generationId": gen1,
            }
            late_other = await client.post(
                f"/v1/browser-workers/{site_id}/{cam1}/{gen_other}/start",
                headers=_auth_headers(cam1),
                json=_payload(site_id=site_id, camera_id=cam1, generation_id=gen_other),
            )
            assert late_other.status_code == 409
            assert len(children) == 1

            r_cap = await client.post(
                f"/v1/browser-workers/{site_id}/{cam2}/{gen2}/start",
                headers=_auth_headers(cam2),
                json=_payload(
                    site_id=site_id,
                    camera_id=cam2,
                    generation_id=gen2,
                    camera_external_id="browser-cam-2",
                ),
            )
            assert r_cap.status_code == 503
            assert len(children) == 1

            stopped = await client.post(base1 + "/stop", headers=_auth_headers(cam1), json={})
            assert stopped.status_code == 200
            assert stopped.json() == {"state": "STOPPED", "generationId": gen1}
            assert children[0][1].terminated == 1

            stopped2 = await client.post(base1 + "/stop", headers=_auth_headers(cam1), json={})
            assert stopped2.status_code == 200

            assert (
                await client.post(base1 + "/start", headers=_auth_headers(cam1), json=body1)
            ).status_code == 409

            r_cam2 = await client.post(
                f"/v1/browser-workers/{site_id}/{cam2}/{gen2}/start",
                headers=_auth_headers(cam2),
                json=_payload(
                    site_id=site_id,
                    camera_id=cam2,
                    generation_id=gen2,
                    camera_external_id="browser-cam-2",
                ),
            )
            assert r_cam2.status_code == 200
            assert len(children) == 2
            assert children[1][0] == 62041
    finally:
        await manager.close()
        assert children[1][1].terminated == 1


@pytest.mark.anyio
async def test_watchdog_stops_expired_child_and_blocks_uncertain_stop(tmp_path: Path) -> None:
    mod = _mod()
    op = _op()

    p1, d1, e1 = _configure(tmp_path / "watchdog", browser_ports=[62041])
    prof1 = op.load_operator_profile(p1)
    host1 = mod.HostManifest.model_validate_json(prof1.host_manifest.read_text(encoding="utf-8"))
    procs: list[_StubProcess] = []

    async def launch_ok(*_args, **_kwargs):
        proc = _StubProcess()
        procs.append(proc)
        return proc

    mgr1 = mod.BrowserWorkerHostManager(
        profile=prof1,
        host=host1,
        environ=e1,
        launcher=launch_ok,
        stop_timeout_seconds=0.1,
        kill_timeout_seconds=0.1,
    )
    api1 = FastAPI()
    api1.include_router(mod.browser_worker_router(mgr1, mod.SecretStr(CONTROL_TOKEN)))
    site1 = str(d1["siteId"])
    cam1, cam2 = str(uuid4()), str(uuid4())
    gen1, gen2 = str(uuid4()), str(uuid4())

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api1), base_url="http://host"
        ) as c:
            start_r = await c.post(
                f"/v1/browser-workers/{site1}/{cam1}/{gen1}/start",
                headers=_auth_headers(cam1),
                json=_payload(
                    site_id=site1,
                    camera_id=cam1,
                    generation_id=gen1,
                    expires_at=datetime.now(UTC) + timedelta(milliseconds=250),
                ),
            )
            assert start_r.status_code == 200
            await asyncio.sleep(0.5)
            assert procs[0].terminated == 1
            assert not list((prof1.state_directory / "browser-workers").glob("*/*.json"))
            st = await c.get(
                f"/v1/browser-workers/{site1}/{cam1}/{gen1}/status",
                headers=_auth_headers(cam1),
            )
            assert st.status_code == 200
            assert st.json() == {"state": "STOPPED", "generationId": gen1}
            assert (
                await c.post(
                    f"/v1/browser-workers/{site1}/{cam2}/{gen2}/start",
                    headers=_auth_headers(cam2),
                    json=_payload(site_id=site1, camera_id=cam2, generation_id=gen2),
                )
            ).status_code == 200
    finally:
        await mgr1.close()

    # Failed stop retains fence + safe 500 on launch failure
    p2, d2, e2 = _configure(tmp_path / "fence", browser_ports=[62042])
    prof2 = op.load_operator_profile(p2)
    host2 = mod.HostManifest.model_validate_json(prof2.host_manifest.read_text(encoding="utf-8"))
    hang = _StubProcess(hang_forever=True)
    mode = "hang"

    async def launch_mode(*_args, **_kwargs):
        if mode == "boom":
            raise RuntimeError(f"leaked {'R' * 43} {'G' * 43} {CONTROL_TOKEN} {PREVIEW_TOKEN}")
        return hang

    mgr2 = mod.BrowserWorkerHostManager(
        profile=prof2,
        host=host2,
        environ=e2,
        launcher=launch_mode,
        stop_timeout_seconds=0.05,
        kill_timeout_seconds=0.05,
    )
    api2 = FastAPI()
    api2.include_router(mod.browser_worker_router(mgr2, mod.SecretStr(CONTROL_TOKEN)))
    site2 = str(d2["siteId"])
    cam_a, cam_b = str(uuid4()), str(uuid4())
    gen_a, gen_b = str(uuid4()), str(uuid4())

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api2), base_url="http://host"
        ) as c:
            assert (
                await c.post(
                    f"/v1/browser-workers/{site2}/{cam_a}/{gen_a}/start",
                    headers=_auth_headers(cam_a),
                    json=_payload(site_id=site2, camera_id=cam_a, generation_id=gen_a),
                )
            ).status_code == 200
            bad_stop = await c.post(
                f"/v1/browser-workers/{site2}/{cam_a}/{gen_a}/stop",
                headers=_auth_headers(cam_a),
                json={},
            )
            assert bad_stop.status_code == 503
            _assert_no_secrets(bad_stop.text)
            assert (
                await c.get(
                    f"/v1/browser-workers/{site2}/{cam_a}/{gen_a}/status",
                    headers=_auth_headers(cam_a),
                )
            ).status_code == 503
            assert (
                await c.post(
                    f"/v1/browser-workers/{site2}/{cam_a}/{gen_b}/start",
                    headers=_auth_headers(cam_a),
                    json=_payload(site_id=site2, camera_id=cam_a, generation_id=gen_b),
                )
            ).status_code == 409
            assert (
                await c.post(
                    f"/v1/browser-workers/{site2}/{cam_b}/{gen_b}/start",
                    headers=_auth_headers(cam_b),
                    json=_payload(
                        site_id=site2,
                        camera_id=cam_b,
                        generation_id=gen_b,
                        camera_external_id="browser-cam-2",
                    ),
                )
            ).status_code == 503
    finally:
        hang.finish(-9)
        with pytest.raises(mod.BrowserWorkerError):
            await mgr2.close()

    p3, d3, e3 = _configure(tmp_path / "start500", browser_ports=[62043])
    prof3 = op.load_operator_profile(p3)
    host3 = mod.HostManifest.model_validate_json(prof3.host_manifest.read_text(encoding="utf-8"))
    mode = "boom"
    mgr3 = mod.BrowserWorkerHostManager(profile=prof3, host=host3, environ=e3, launcher=launch_mode)
    api3 = FastAPI()
    api3.include_router(mod.browser_worker_router(mgr3, mod.SecretStr(CONTROL_TOKEN)))
    site3 = str(d3["siteId"])
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api3), base_url="http://host"
        ) as c:
            r500 = await c.post(
                f"/v1/browser-workers/{site3}/{cam_a}/{gen_a}/start",
                headers=_auth_headers(cam_a),
                json=_payload(
                    site_id=site3,
                    camera_id=cam_a,
                    generation_id=gen_a,
                    reader_secret="R" * 43,
                    gen_secret="G" * 43,
                ),
            )
            assert r500.status_code == 500
            assert r500.headers["cache-control"] == "no-store"
            _assert_no_secrets(r500.text, reader_secret="R" * 43, gen_secret="G" * 43)
            bw3_root = prof3.state_directory / "browser-workers"
            for secret_glob in ("*/*-generation.json", "*/*-reader.json", "*/*-manifest.json"):
                assert not list(bw3_root.glob(secret_glob))
            assert (bw3_root / cam_a / f"{gen_a}-owner.json").exists()
            stop_boom = await c.post(
                f"/v1/browser-workers/{site3}/{cam_a}/{gen_a}/stop",
                headers=_auth_headers(cam_a),
                json={},
            )
            assert stop_boom.status_code == 503
            assert stop_boom.json() == {"code": "BROWSER_WORKER_UNCONFIRMED"}
    finally:
        await mgr3.close()


@pytest.mark.anyio
async def test_real_synthetic_subprocess_lifecycle_preview_proxy_and_restart_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _mod()
    op = _op()
    monkeypatch.setattr(mod, "BROWSER_RUNTIME_TARGET", (str(FIXTURE_CHILD),))

    ports = _free_ports(2)
    profile_path, doc, env = _configure(
        tmp_path / "site-real", browser_ports=ports, enrollment_ports=[62037, 62038]
    )
    app, owners = op.build_operator_app(profile_path, env)
    site_id = str(doc["siteId"])
    cam1, cam2, cam3 = str(uuid4()), str(uuid4()), str(uuid4())
    gen1, gen2, gen3 = str(uuid4()), str(uuid4()), str(uuid4())
    r_sec, g_sec = "S" * 43, "K" * 43

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://host"
    ) as client:
        try:
            r1 = await client.post(
                f"/v1/browser-workers/{site_id}/{cam1}/{gen1}/start",
                headers=_auth_headers(cam1),
                json=_payload(
                    site_id=site_id,
                    camera_id=cam1,
                    generation_id=gen1,
                    camera_external_id="browser-zone-1",
                    reader_secret=r_sec,
                    gen_secret=g_sec,
                ),
            )
            assert r1.status_code == 200
            assert r1.json() == {"state": "RUNNING", "generationId": gen1}
            _assert_no_secrets(r1.text, reader_secret=r_sec, gen_secret=g_sec)

            cam_dir = Path(str(doc["stateDirectory"])) / "browser-workers" / cam1
            ready_file = cam_dir / "synthetic-ready.json"
            for _ in range(40):
                if ready_file.exists():
                    break
                await asyncio.sleep(0.05)
            assert ready_file.exists()
            ready = json.loads(ready_file.read_text(encoding="utf-8"))
            assert ready["cameraId"] == cam1
            assert ready["cameraExternalId"] == "browser-zone-1"
            assert ready["generationId"] == gen1
            assert ready["previewPort"] == ports[0]
            assert ready["assignedConfiguration"] is True
            assert ready["backendUrlPresent"] is True
            assert ready["backendTokenPresent"] is True

            gen_doc = json.loads((cam_dir / f"{gen1}-generation.json").read_text(encoding="utf-8"))
            assert gen_doc["schemaVersion"] == "1.0.0"
            assert gen_doc["cameraId"] == cam1
            assert gen_doc["workerGenerationId"] == gen1
            reader_doc = json.loads((cam_dir / f"{gen1}-reader.json").read_text(encoding="utf-8"))
            assert reader_doc["siteId"] == site_id
            assert reader_doc["cameraId"] == cam1
            owner_doc = json.loads((cam_dir / f"{gen1}-owner.json").read_text(encoding="utf-8"))
            assert owner_doc == {
                "siteId": site_id,
                "cameraId": cam1,
                "generationId": gen1,
                "previewPort": ports[0],
            }

            # Analyzed browser preview proxy works for all three /v1/realtime endpoints.
            for endpoint, expected_ct in (
                ("configuration-image", "application/json"),
                ("preview/latest", "application/json"),
                ("video-stream", "application/x-ndjson"),
            ):
                for _ in range(100):
                    p_resp = await client.get(
                        f"/v1/realtime/{endpoint}",
                        params={"cameraExternalId": "browser-zone-1"},
                        headers=_preview_headers(cam1),
                    )
                    if p_resp.status_code != 503:
                        break
                    await asyncio.sleep(0.02)
                assert p_resp.status_code == 200
                assert p_resp.headers.get("x-smartsite-worker-generation") == gen1
                assert p_resp.headers.get("cache-control") == "no-store"
                assert p_resp.headers.get("content-type", "").startswith(expected_ct)
                _assert_no_secrets(p_resp.text, reader_secret=r_sec, gen_secret=g_sec)

            # Camera header mismatch or unauthorized token rejected safely on preview
            assert (
                await client.get(
                    "/v1/realtime/preview/latest",
                    params={"cameraExternalId": "browser-zone-1"},
                    headers=_preview_headers(cam2),
                )
            ).status_code == 400
            assert (
                await client.get(
                    "/v1/realtime/preview/latest",
                    params={"cameraExternalId": "browser-zone-1"},
                )
            ).status_code == 401

            # Mismatched upstream generation header triggers fail-closed 503 with zero secret leak
            wrong_flag = cam_dir / "wrong-generation.flag"
            wrong_flag.write_text("1", encoding="utf-8")
            bad_gen_resp = await client.get(
                "/v1/realtime/preview/latest",
                params={"cameraExternalId": "browser-zone-1"},
                headers=_preview_headers(cam1),
            )
            assert bad_gen_resp.status_code == 503
            _assert_no_secrets(bad_gen_resp.text, reader_secret=r_sec, gen_secret=g_sec)
            wrong_flag.unlink()

            # Duplicate external ID on a different active camera is rejected (409)
            assert (
                await client.post(
                    f"/v1/browser-workers/{site_id}/{cam2}/{gen2}/start",
                    headers=_auth_headers(cam2),
                    json=_payload(
                        site_id=site_id,
                        camera_id=cam2,
                        generation_id=gen2,
                        camera_external_id="browser-zone-1",
                    ),
                )
            ).status_code == 409

            # Active physical driver on operator camera excludes browser launch (409)
            op_driver = owners.drivers[str(doc["cameraExternalId"])]
            op_driver.process = _StubProcess()
            op_driver._current_source = "0"
            assert (
                await client.post(
                    f"/v1/browser-workers/{site_id}/{doc['cameraId']}/{gen2}/start",
                    headers=_auth_headers(str(doc["cameraId"])),
                    json=_payload(
                        site_id=site_id, camera_id=str(doc["cameraId"]), generation_id=gen2
                    ),
                )
            ).status_code == 409
            op_driver.process = None
            op_driver._current_source = None

            # Second camera occupies second preview port; third hits bounded capacity (503)
            assert (
                await client.post(
                    f"/v1/browser-workers/{site_id}/{cam2}/{gen2}/start",
                    headers=_auth_headers(cam2),
                    json=_payload(
                        site_id=site_id,
                        camera_id=cam2,
                        generation_id=gen2,
                        camera_external_id="browser-zone-2",
                    ),
                )
            ).status_code == 200
            assert (
                await client.post(
                    f"/v1/browser-workers/{site_id}/{cam3}/{gen3}/start",
                    headers=_auth_headers(cam3),
                    json=_payload(
                        site_id=site_id,
                        camera_id=cam3,
                        generation_id=gen3,
                        camera_external_id="browser-zone-3",
                    ),
                )
            ).status_code == 503

            # Stopping cam1 stops child process, deletes private files, and ends preview
            assert (
                await client.post(
                    f"/v1/browser-workers/{site_id}/{cam1}/{gen1}/stop",
                    headers=_auth_headers(cam1),
                    json={},
                )
            ).json() == {"state": "STOPPED", "generationId": gen1}
            assert not (cam_dir / f"{gen1}-generation.json").exists()
            assert not (cam_dir / f"{gen1}-reader.json").exists()
            assert not (cam_dir / f"{gen1}-manifest.json").exists()
            assert not (cam_dir / f"{gen1}-owner.json").exists()
            assert (
                await client.get(
                    "/v1/realtime/preview/latest",
                    params={"cameraExternalId": "browser-zone-1"},
                    headers=_preview_headers(cam1),
                )
            ).status_code == 404
        finally:
            await owners.close()

    # Shutdown cleaned cam2 too
    cam2_dir = Path(str(doc["stateDirectory"])) / "browser-workers" / cam2
    assert not (cam2_dir / f"{gen2}-generation.json").exists()
    assert not (cam2_dir / f"{gen2}-reader.json").exists()

    # Single-mode build_operator_app also exposes control and /v1/realtime/* when configured.
    single_port = _free_ports(1)
    s_path, s_doc, s_env = _configure(tmp_path / "single-mode", browser_ports=single_port)
    s_app, s_driver = op.build_operator_app(s_path, s_env)
    with TestClient(s_app) as s_client:
        s_cam, s_gen = str(uuid4()), str(uuid4())
        sr = s_client.post(
            f"/v1/browser-workers/{s_doc['siteId']}/{s_cam}/{s_gen}/start",
            headers=_auth_headers(s_cam),
            json=_payload(
                site_id=str(s_doc["siteId"]),
                camera_id=s_cam,
                generation_id=s_gen,
                camera_external_id="single-browser-cam",
            ),
        )
        assert sr.status_code == 200
        # RUNNING confirms process ownership, not that the child has bound its HTTP socket yet.
        for _ in range(100):
            sp = s_client.get(
                "/v1/realtime/preview/latest",
                params={"cameraExternalId": "single-browser-cam"},
                headers=_preview_headers(s_cam),
            )
            if sp.status_code != 503:
                break
            await asyncio.sleep(0.02)
        assert sp.status_code == 200
        assert sp.headers.get("x-smartsite-worker-generation") == s_gen
        assert s_driver is not None

    # Restart scrubs leftover secrets WITHOUT deleting non-secret ownership markers:
    # unresolved owner blocks start/port reuse and answers 503 UNCONFIRMED on stop/status.
    stale_dir = Path(str(doc["stateDirectory"])) / "browser-workers" / cam1
    stale_dir.mkdir(parents=True, exist_ok=True)
    stale_dir.chmod(0o700)
    stale_secret = stale_dir / f"{gen3}-generation.json"
    stale_secret.write_text('{"workerGenerationId":"' + gen3 + '"}', encoding="utf-8")
    stale_secret.chmod(0o600)
    stale_owner = stale_dir / f"{gen3}-owner.json"
    stale_owner.write_text(
        json.dumps(
            {
                "siteId": site_id,
                "cameraId": cam1,
                "generationId": gen3,
                "previewPort": ports[0],
            }
        ),
        encoding="utf-8",
    )
    stale_owner.chmod(0o600)
    app_restarted, owners_restarted = op.build_operator_app(profile_path, env)
    try:
        assert not stale_secret.exists()
        assert stale_owner.exists()
        never_started_gen = str(uuid4())
        fresh_gen_cam1 = str(uuid4())
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_restarted), base_url="http://host"
        ) as c2:
            st_marked = await c2.get(
                f"/v1/browser-workers/{site_id}/{cam1}/{gen3}/status",
                headers=_auth_headers(cam1),
            )
            assert st_marked.status_code == 503
            stop_marked = await c2.post(
                f"/v1/browser-workers/{site_id}/{cam1}/{gen3}/stop",
                headers=_auth_headers(cam1),
                json={},
            )
            assert stop_marked.status_code == 503
            assert stale_owner.exists()

            # Marked camera cannot start any replacement while unresolved marker remains
            start_marked_cam = await c2.post(
                f"/v1/browser-workers/{site_id}/{cam1}/{fresh_gen_cam1}/start",
                headers=_auth_headers(cam1),
                json=_payload(
                    site_id=site_id,
                    camera_id=cam1,
                    generation_id=fresh_gen_cam1,
                    camera_external_id="browser-marked-cam1",
                ),
            )
            assert start_marked_cam.status_code == 503

            # Truly unknown never-started generation still answers STOPPED without clearing marker
            assert (
                await c2.get(
                    f"/v1/browser-workers/{site_id}/{cam2}/{never_started_gen}/status",
                    headers=_auth_headers(cam2),
                )
            ).json() == {"state": "STOPPED", "generationId": never_started_gen}
            assert stale_owner.exists()

            # Stopped gen2 tombstone survives restart; cam2 must use a fresh generation on ports[1]
            assert (
                await c2.post(
                    f"/v1/browser-workers/{site_id}/{cam2}/{gen2}/start",
                    headers=_auth_headers(cam2),
                    json=_payload(
                        site_id=site_id,
                        camera_id=cam2,
                        generation_id=gen2,
                        camera_external_id="browser-restarted-cam2",
                    ),
                )
            ).status_code == 409
            gen2_restarted = str(uuid4())
            start_cam2 = await c2.post(
                f"/v1/browser-workers/{site_id}/{cam2}/{gen2_restarted}/start",
                headers=_auth_headers(cam2),
                json=_payload(
                    site_id=site_id,
                    camera_id=cam2,
                    generation_id=gen2_restarted,
                    camera_external_id="browser-restarted-cam2",
                ),
            )
            assert start_cam2.status_code == 200
            cam2_ready = (
                Path(str(doc["stateDirectory"])) / "browser-workers" / cam2 / "synthetic-ready.json"
            )
            for _ in range(40):
                if cam2_ready.exists():
                    break
                await asyncio.sleep(0.05)
            assert cam2_ready.exists()
            assert json.loads(cam2_ready.read_text(encoding="utf-8"))["previewPort"] == ports[1]
            assert (
                await c2.post(
                    f"/v1/browser-workers/{site_id}/{cam3}/{fresh_gen_cam1}/start",
                    headers=_auth_headers(cam3),
                    json=_payload(
                        site_id=site_id,
                        camera_id=cam3,
                        generation_id=fresh_gen_cam1,
                        camera_external_id="browser-restarted-cam3",
                    ),
                )
            ).status_code == 503
    finally:
        await owners_restarted.close()


@pytest.mark.anyio
async def test_run_camera_runtime_passes_browser_worker_generation_to_preview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_tracked_runtime_selection import document

    from smartsite_ai.config import Settings
    from smartsite_ai.integrations.backend_configuration_client import BackendConfigurationClient
    from smartsite_ai.runtime.supervisor import CameraOutcome, OutboxCounts, RuntimeReport
    from smartsite_ai.tools import run_camera_runtime as cli

    m = _mod()
    assert m.BROWSER_RUNTIME_TARGET == ("-m", "smartsite_ai.tools.run_camera_runtime")
    assert sys.executable

    manifest, bundle = document(tmp_path)
    camera = manifest["cameras"][0]
    camera["source"] = {"kind": "browser"}
    camera["sampledContinuity"] = {"maxSourceSequenceGap": 64, "maxCaptureGapMs": 2000}
    generation = json.loads((tmp_path / "generation.json").read_text())
    assignment = {
        "siteId": camera["trackedV17"]["siteId"],
        "cameraId": camera["cameraId"],
        "leaseId": generation["streamSessionId"],
        "readerSecret": "r" * 43,
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    assignment_path = tmp_path / "browser.json"
    assignment_path.write_text(json.dumps(assignment))
    assignment_path.chmod(0o600)

    captured: dict[str, object] = {}

    async def fake_preview(plan, observers, service_token, *, host, port, **kwargs):
        assert await plan.preflight() is None
        captured.update(host=host, port=port, kwargs=kwargs, has_token=bool(service_token))
        return RuntimeReport(
            (
                CameraOutcome(
                    camera["streamId"],
                    camera["cameraExternalId"],
                    "completed",
                    outbox=OutboxCounts(0, 0, 0),
                ),
            ),
            model_loaded=True,
            model_closed=True,
        )

    def runtime_config(_settings, **_options):
        return BackendConfigurationClient(
            "https://backend.test",
            "service",
            policy_v2=True,
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200,
                    json=bundle.model_dump(mode="json", by_alias=True),
                    headers={"ETag": f'"sha256:{bundle.bundle_sha256}"'},
                )
            ),
        )

    monkeypatch.setattr(cli.BackendConfigurationClient, "from_settings", runtime_config)
    monkeypatch.setattr(cli, "run_with_camera_preview", fake_preview)
    code = await cli.run_manifest(
        manifest_path,
        settings=Settings(_env_file=None, preview_service_token=PREVIEW_TOKEN),
        browser_reader_assignment_file=assignment_path,
        preview_port=62049,
    )
    assert code == 0
    assert captured["port"] == 62049
    kwargs = captured["kwargs"]
    assert isinstance(kwargs, dict)
    assert set(kwargs) == {"worker_generation_ids", "browser_push_bindings"}
    assert kwargs["worker_generation_ids"] == {
        camera["cameraExternalId"]: generation["workerGenerationId"]
    }
    push_bindings = kwargs["browser_push_bindings"]
    assert set(push_bindings) == {camera["cameraExternalId"]}
    binding = push_bindings[camera["cameraExternalId"]]
    assert binding.camera_id == camera["cameraId"].lower()
    assert binding.camera_external_id == camera["cameraExternalId"]
    assert binding.generation_id == generation["workerGenerationId"]
    assert binding.lease_id == assignment["leaseId"].lower()


@pytest.mark.anyio
async def test_stop_before_start_durable_tombstone_restart_and_bounded_capacity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _mod()
    op = _op()
    assert mod.MAX_STOPPED_TOMBSTONES == 256
    assert mod.STOPPED_TOMBSTONE_TTL.total_seconds() == 300

    # 1) stop-before-start persists tombstone before replying STOPPED and blocks same & restarted
    clock_now = [datetime(2026, 11, 30, 12, 0, 0, 123456, tzinfo=UTC)]
    p1, d1, e1 = _configure(tmp_path / "race", browser_ports=[62041])
    prof1 = op.load_operator_profile(p1)
    host1 = mod.HostManifest.model_validate_json(prof1.host_manifest.read_text(encoding="utf-8"))
    spawns = 0

    async def counting_launcher(*_args, **_kwargs):
        nonlocal spawns
        spawns += 1
        return _StubProcess()

    mgr1 = mod.BrowserWorkerHostManager(
        profile=prof1,
        host=host1,
        environ=e1,
        launcher=counting_launcher,
        clock=lambda: clock_now[0],
        stop_timeout_seconds=0.1,
        kill_timeout_seconds=0.1,
    )
    api1 = FastAPI()
    api1.include_router(mod.browser_worker_router(mgr1, mod.SecretStr(CONTROL_TOKEN)))
    site1 = str(d1["siteId"])
    cam1 = str(uuid4())
    gen_race = str(uuid4())
    r_sec, g_sec = "Q" * 43, "W" * 43

    tombstones_path = prof1.state_directory / "browser-workers" / "stopped-tombstones.json"
    cam1_dir = prof1.state_directory / "browser-workers" / cam1
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api1), base_url="http://host"
        ) as c1:
            stop_resp = await c1.post(
                f"/v1/browser-workers/{site1}/{cam1}/{gen_race}/stop",
                headers=_auth_headers(cam1),
                json={},
            )
            assert stop_resp.status_code == 200
            assert stop_resp.json() == {"state": "STOPPED", "generationId": gen_race}
            assert stop_resp.headers["cache-control"] == "no-store"

            assert tombstones_path.exists()
            raw_store = tombstones_path.read_text(encoding="utf-8")
            _assert_no_secrets(raw_store, reader_secret=r_sec, gen_secret=g_sec)
            store_doc = json.loads(raw_store)
            assert store_doc["schemaVersion"] == "1.0.0"
            entry = store_doc["tombstones"][gen_race]
            assert entry["siteId"] == site1
            assert entry["cameraId"] == cam1
            assert entry["generationId"] == gen_race
            retain_dt = datetime.fromisoformat(f"{entry['retainUntil'][:-1]}+00:00")
            assert retain_dt >= clock_now[0] + timedelta(minutes=5)

            late_start = await c1.post(
                f"/v1/browser-workers/{site1}/{cam1}/{gen_race}/start",
                headers=_auth_headers(cam1),
                json=_payload(
                    site_id=site1,
                    camera_id=cam1,
                    generation_id=gen_race,
                    reader_secret=r_sec,
                    gen_secret=g_sec,
                    expires_at=clock_now[0] + timedelta(seconds=120),
                ),
            )
            assert late_start.status_code == 409
            assert late_start.headers["cache-control"] == "no-store"
            _assert_no_secrets(late_start.text, reader_secret=r_sec, gen_secret=g_sec)
            assert spawns == 0
            assert not (list(cam1_dir.glob("*.json")) if cam1_dir.exists() else [])
    finally:
        await mgr1.close()

    # Restart host on the same stateDirectory with an orphan temp file alongside tombstones
    clock_now[0] = clock_now[0] + timedelta(seconds=60)
    workers_root = prof1.state_directory / "browser-workers"
    orphan_tmp = workers_root / ".stopped-tombstones.json.9999.0123456789ab.tmp"
    orphan_tmp.write_text("{partial", encoding="utf-8")
    mgr2 = mod.BrowserWorkerHostManager(
        profile=prof1,
        host=host1,
        environ=e1,
        launcher=counting_launcher,
        clock=lambda: clock_now[0],
        stop_timeout_seconds=0.1,
        kill_timeout_seconds=0.1,
    )
    api2 = FastAPI()
    api2.include_router(mod.browser_worker_router(mgr2, mod.SecretStr(CONTROL_TOKEN)))
    try:
        assert not orphan_tmp.exists()
        assert tombstones_path.exists()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api2), base_url="http://host"
        ) as c2:
            late_after_restart = await c2.post(
                f"/v1/browser-workers/{site1}/{cam1}/{gen_race}/start",
                headers=_auth_headers(cam1),
                json=_payload(
                    site_id=site1,
                    camera_id=cam1,
                    generation_id=gen_race,
                    reader_secret=r_sec,
                    gen_secret=g_sec,
                    expires_at=clock_now[0] + timedelta(seconds=120),
                ),
            )
            assert late_after_restart.status_code == 409
            assert spawns == 0
            assert not (list(cam1_dir.glob("*.json")) if cam1_dir.exists() else [])
            st_resp = await c2.get(
                f"/v1/browser-workers/{site1}/{cam1}/{gen_race}/status",
                headers=_auth_headers(cam1),
            )
            assert st_resp.status_code == 200
            assert st_resp.json() == {"state": "STOPPED", "generationId": gen_race}
    finally:
        await mgr2.close()

    # 2) Concurrent stop while start awaits expired replacement never spawns stopped generation
    gate = asyncio.Event()
    terminating = asyncio.Event()

    class _GatedProcess(_StubProcess):
        def terminate(self) -> None:
            self.terminated += 1
            terminating.set()

        async def wait(self) -> int:
            await gate.wait()
            if self.returncode is None:
                self.returncode = 0
            return self.returncode

    race_clock = [datetime(2026, 11, 30, 13, 0, 0, tzinfo=UTC)]
    p_conc, d_conc, e_conc = _configure(tmp_path / "conc", browser_ports=[62041])
    prof_conc = op.load_operator_profile(p_conc)
    host_conc = mod.HostManifest.model_validate_json(
        prof_conc.host_manifest.read_text(encoding="utf-8")
    )
    conc_launches: list[str] = []

    async def launch_conc(*_args, **_kwargs):
        cmd = list(_args)
        gen_file = cmd[cmd.index("--generation-credential-file") + 1]
        conc_launches.append(Path(gen_file).name)
        if len(conc_launches) == 1:
            return _GatedProcess()
        return _StubProcess()

    mgr_conc = mod.BrowserWorkerHostManager(
        profile=prof_conc,
        host=host_conc,
        environ=e_conc,
        launcher=launch_conc,
        clock=lambda: race_clock[0],
        stop_timeout_seconds=1.0,
        kill_timeout_seconds=0.2,
    )
    api_conc = FastAPI()
    api_conc.include_router(mod.browser_worker_router(mgr_conc, mod.SecretStr(CONTROL_TOKEN)))
    site_c = str(d_conc["siteId"])
    cam_c = str(uuid4())
    gen_old, gen_interleaved = str(uuid4()), str(uuid4())
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api_conc), base_url="http://host"
        ) as cc:
            assert (
                await cc.post(
                    f"/v1/browser-workers/{site_c}/{cam_c}/{gen_old}/start",
                    headers=_auth_headers(cam_c),
                    json=_payload(
                        site_id=site_c,
                        camera_id=cam_c,
                        generation_id=gen_old,
                        expires_at=race_clock[0] + timedelta(seconds=30),
                    ),
                )
            ).status_code == 200
            race_clock[0] = race_clock[0] + timedelta(seconds=31)
            start_task = asyncio.create_task(
                cc.post(
                    f"/v1/browser-workers/{site_c}/{cam_c}/{gen_interleaved}/start",
                    headers=_auth_headers(cam_c),
                    json=_payload(
                        site_id=site_c,
                        camera_id=cam_c,
                        generation_id=gen_interleaved,
                        expires_at=race_clock[0] + timedelta(seconds=120),
                    ),
                )
            )
            await terminating.wait()
            stop_int = await cc.post(
                f"/v1/browser-workers/{site_c}/{cam_c}/{gen_interleaved}/stop",
                headers=_auth_headers(cam_c),
                json={},
            )
            assert stop_int.status_code == 200
            assert stop_int.json() == {"state": "STOPPED", "generationId": gen_interleaved}
            gate.set()
            interleaved_resp = await start_task
            assert interleaved_resp.status_code == 409
            assert len(conc_launches) == 1
    finally:
        gate.set()
        await mgr_conc.close()

    # 3) Bounded tombstone map (max 256, patched to 3) retains 5min and fails closed 503 when full
    monkeypatch.setattr(mod, "MAX_STOPPED_TOMBSTONES", 3)
    t0 = datetime(2026, 11, 30, 14, 0, 0, tzinfo=UTC)
    cap_clock = [t0]
    p_cap, d_cap, e_cap = _configure(tmp_path / "cap", browser_ports=[62041])
    prof_cap = op.load_operator_profile(p_cap)
    host_cap = mod.HostManifest.model_validate_json(
        prof_cap.host_manifest.read_text(encoding="utf-8")
    )
    cap_spawns = 0

    async def cap_launcher(*_args, **_kwargs):
        nonlocal cap_spawns
        cap_spawns += 1
        return _StubProcess()

    mgr_cap = mod.BrowserWorkerHostManager(
        profile=prof_cap,
        host=host_cap,
        environ=e_cap,
        launcher=cap_launcher,
        clock=lambda: cap_clock[0],
        stop_timeout_seconds=0.1,
        kill_timeout_seconds=0.1,
    )
    api_cap = FastAPI()
    api_cap.include_router(mod.browser_worker_router(mgr_cap, mod.SecretStr(CONTROL_TOKEN)))
    site_cap = str(d_cap["siteId"])
    cam_cap = str(uuid4())
    g1, g2, g3, g4 = str(uuid4()), str(uuid4()), str(uuid4()), str(uuid4())
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api_cap), base_url="http://host"
        ) as c_cap:
            for gid in (g1, g2, g3):
                r = await c_cap.post(
                    f"/v1/browser-workers/{site_cap}/{cam_cap}/{gid}/stop",
                    headers=_auth_headers(cam_cap),
                    json={},
                )
                assert r.status_code == 200
                assert r.json() == {"state": "STOPPED", "generationId": gid}

            # Repeating stop for already tombstoned generation succeeds idempotently at capacity
            assert (
                await c_cap.post(
                    f"/v1/browser-workers/{site_cap}/{cam_cap}/{g1}/stop",
                    headers=_auth_headers(cam_cap),
                    json={},
                )
            ).status_code == 200

            cap_clock[0] = t0 + timedelta(minutes=4, seconds=59)
            r_full = await c_cap.post(
                f"/v1/browser-workers/{site_cap}/{cam_cap}/{g4}/stop",
                headers=_auth_headers(cam_cap),
                json={},
            )
            assert r_full.status_code == 503
            assert r_full.headers["cache-control"] == "no-store"

            # Unexpired g1 tombstone was NOT evicted
            assert (
                await c_cap.post(
                    f"/v1/browser-workers/{site_cap}/{cam_cap}/{g1}/start",
                    headers=_auth_headers(cam_cap),
                    json=_payload(
                        site_id=site_cap,
                        camera_id=cam_cap,
                        generation_id=g1,
                        expires_at=cap_clock[0] + timedelta(seconds=60),
                    ),
                )
            ).status_code == 409
            assert cap_spawns == 0

            # Past 5-minute retention window, expired entries prune and g4 succeeds
            cap_clock[0] = t0 + timedelta(minutes=5, seconds=1)
            assert (
                await c_cap.post(
                    f"/v1/browser-workers/{site_cap}/{cam_cap}/{g4}/stop",
                    headers=_auth_headers(cam_cap),
                    json={},
                )
            ).status_code == 200
            assert (
                await c_cap.post(
                    f"/v1/browser-workers/{site_cap}/{cam_cap}/{g4}/start",
                    headers=_auth_headers(cam_cap),
                    json=_payload(
                        site_id=site_cap,
                        camera_id=cam_cap,
                        generation_id=g4,
                        expires_at=cap_clock[0] + timedelta(seconds=60),
                    ),
                )
            ).status_code == 409
            assert cap_spawns == 0
    finally:
        await mgr_cap.close()

    # 4) Stopping an active child when bounded tombstone store is full fails closed 503
    act_clock = [datetime(2026, 11, 30, 15, 0, 0, tzinfo=UTC)]
    p_act, d_act, e_act = _configure(tmp_path / "act-full", browser_ports=[62041])
    prof_act = op.load_operator_profile(p_act)
    host_act = mod.HostManifest.model_validate_json(
        prof_act.host_manifest.read_text(encoding="utf-8")
    )

    async def act_launcher(*_args, **_kwargs):
        return _StubProcess()

    mgr_act = mod.BrowserWorkerHostManager(
        profile=prof_act,
        host=host_act,
        environ=e_act,
        launcher=act_launcher,
        clock=lambda: act_clock[0],
        stop_timeout_seconds=0.1,
        kill_timeout_seconds=0.1,
    )
    api_act = FastAPI()
    api_act.include_router(mod.browser_worker_router(mgr_act, mod.SecretStr(CONTROL_TOKEN)))
    site_act = str(d_act["siteId"])
    cam_act = str(uuid4())
    g_active = str(uuid4())
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api_act), base_url="http://host"
        ) as c_act:
            assert (
                await c_act.post(
                    f"/v1/browser-workers/{site_act}/{cam_act}/{g_active}/start",
                    headers=_auth_headers(cam_act),
                    json=_payload(
                        site_id=site_act,
                        camera_id=cam_act,
                        generation_id=g_active,
                        expires_at=act_clock[0] + timedelta(seconds=120),
                    ),
                )
            ).status_code == 200
            for _ in range(3):
                gid = str(uuid4())
                assert (
                    await c_act.post(
                        f"/v1/browser-workers/{site_act}/{cam_act}/{gid}/stop",
                        headers=_auth_headers(cam_act),
                        json={},
                    )
                ).status_code == 200
            stop_active = await c_act.post(
                f"/v1/browser-workers/{site_act}/{cam_act}/{g_active}/stop",
                headers=_auth_headers(cam_act),
                json={},
            )
            assert stop_active.status_code == 503
            act_cam_dir = prof_act.state_directory / "browser-workers" / cam_act
            assert not (act_cam_dir / f"{g_active}-generation.json").exists()
            assert (act_cam_dir / f"{g_active}-owner.json").exists()
            assert (
                await c_act.get(
                    f"/v1/browser-workers/{site_act}/{cam_act}/{g_active}/status",
                    headers=_auth_headers(cam_act),
                )
            ).status_code == 503
    finally:
        with pytest.raises(mod.BrowserWorkerError):
            await mgr_act.close()

    # 5) Corrupt tombstone store fails closed on startup without deleting the file
    p_bad, _, e_bad = _configure(tmp_path / "corrupt", browser_ports=[62041])
    prof_bad = op.load_operator_profile(p_bad)
    host_bad = mod.HostManifest.model_validate_json(
        prof_bad.host_manifest.read_text(encoding="utf-8")
    )
    bad_dir = prof_bad.state_directory / "browser-workers"
    bad_dir.mkdir(parents=True, exist_ok=True)
    bad_dir.chmod(0o700)
    bad_store = bad_dir / "stopped-tombstones.json"
    bad_store.write_text("{corrupt", encoding="utf-8")
    bad_store.chmod(0o600)
    with pytest.raises(ValueError):
        mod.BrowserWorkerHostManager(profile=prof_bad, host=host_bad, environ=e_bad)
    assert bad_store.exists()


@pytest.mark.anyio
async def test_global_site_scope_browser_workers_two_sites_and_attribution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fake_capture(_source: str, _live: bool):
        return {
            "width": 2,
            "height": 2,
            "capturedAt": datetime.now(UTC).isoformat(),
            "imageDataUrl": "data:image/jpeg;base64,/9j/2Q==",
        }

    mod = _mod()
    op = _op()
    monkeypatch.setattr("smartsite_ai.tools.run_source_control.capture_source", fake_capture)
    monkeypatch.setattr(mod, "BROWSER_RUNTIME_TARGET", (str(FIXTURE_CHILD),))

    pool_ports = _free_ports(4)
    browser_ports = pool_ports[:2]
    enroll_ports = pool_ports[2:]
    profile_path, doc, env = _configure(
        tmp_path / "global-browser",
        scopes=[["*", "*"]],
        browser_ports=browser_ports,
        enrollment_ports=enroll_ports,
    )
    app, owners = op.build_operator_app(profile_path, env)
    site_a, site_b, site_c = str(uuid4()), str(uuid4()), str(uuid4())
    cam_a, cam_b, cam_c = str(uuid4()), str(uuid4()), str(uuid4())
    gen_a, gen_b, gen_c = str(uuid4()), str(uuid4()), str(uuid4())
    gen_other = str(uuid4())
    workers_root = Path(str(doc["stateDirectory"])) / "browser-workers"

    async def _wait_ready(cam_id: str) -> dict[str, Any]:
        ready = workers_root / cam_id / "synthetic-ready.json"
        for _ in range(50):
            if ready.exists():
                return json.loads(ready.read_text(encoding="utf-8"))
            await asyncio.sleep(0.05)
        raise AssertionError(f"Missing ready file for {cam_id}")

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://host"
        ) as client:
            # Start real children concurrently for two new Sites using the same host profile
            ra = await client.post(
                f"/v1/browser-workers/{site_a}/{cam_a}/{gen_a}/start",
                headers=_auth_headers(cam_a),
                json=_payload(
                    site_id=site_a,
                    camera_id=cam_a,
                    generation_id=gen_a,
                    camera_external_id="global-browser-a",
                ),
            )
            assert ra.status_code == 200
            rb = await client.post(
                f"/v1/browser-workers/{site_b}/{cam_b}/{gen_b}/start",
                headers=_auth_headers(cam_b),
                json=_payload(
                    site_id=site_b,
                    camera_id=cam_b,
                    generation_id=gen_b,
                    camera_external_id="global-browser-b",
                ),
            )
            assert rb.status_code == 200

            ready_a = await _wait_ready(cam_a)
            ready_b = await _wait_ready(cam_b)
            assert ready_a["siteId"] == site_a
            assert ready_b["siteId"] == site_b
            assert ready_a["previewPort"] == browser_ports[0]
            assert ready_b["previewPort"] == browser_ports[1]

            owner_a = json.loads((workers_root / cam_a / f"{gen_a}-owner.json").read_text())
            assert owner_a["siteId"] == site_a

            # Per-camera preview checks exact external ID, optional camera header & generation
            pb = await client.get(
                "/v1/realtime/preview/latest",
                params={"cameraExternalId": "global-browser-b"},
                headers=_preview_headers(cam_b),
            )
            assert pb.status_code == 200
            assert pb.headers.get("x-smartsite-worker-generation") == gen_b
            assert (
                await client.get(
                    "/v1/realtime/preview/latest",
                    params={"cameraExternalId": "global-browser-b"},
                    headers=_preview_headers(cam_a),
                )
            ).status_code == 400
            pb_no_hdr = await client.get(
                "/v1/realtime/preview/latest",
                params={"cameraExternalId": "global-browser-b"},
                headers=_preview_headers(),
            )
            assert pb_no_hdr.status_code == 200
            assert pb_no_hdr.headers.get("x-smartsite-worker-generation") == gen_b

            # Bounded capacity stays 2 across all Sites
            assert (
                await client.post(
                    f"/v1/browser-workers/{site_c}/{cam_c}/{gen_c}/start",
                    headers=_auth_headers(cam_c),
                    json=_payload(
                        site_id=site_c,
                        camera_id=cam_c,
                        generation_id=gen_c,
                        camera_external_id="global-browser-c",
                    ),
                )
            ).status_code == 503

            # Cross-Site start/stop/status on cam_a rejected 409 without files or stopping cam_a
            cross_start = await client.post(
                f"/v1/browser-workers/{site_b}/{cam_a}/{gen_other}/start",
                headers=_auth_headers(cam_a),
                json=_payload(
                    site_id=site_b,
                    camera_id=cam_a,
                    generation_id=gen_other,
                    camera_external_id="global-browser-rebound",
                ),
            )
            assert cross_start.status_code == 409
            assert not (workers_root / cam_a / f"{gen_other}-owner.json").exists()
            assert (
                await client.post(
                    f"/v1/browser-workers/{site_b}/{cam_a}/{gen_a}/stop",
                    headers=_auth_headers(cam_a),
                    json={},
                )
            ).status_code == 409
            assert (
                await client.get(
                    f"/v1/browser-workers/{site_b}/{cam_a}/{gen_a}/status",
                    headers=_auth_headers(cam_a),
                )
            ).status_code == 409
            assert (
                await client.get(
                    f"/v1/browser-workers/{site_a}/{cam_a}/{gen_a}/status",
                    headers=_auth_headers(cam_a),
                )
            ).json() == {"state": "RUNNING", "generationId": gen_a}

            # Stop cam_a cleanly; immutable attribution still blocks cross-Site rebind & physical
            assert (
                await client.post(
                    f"/v1/browser-workers/{site_a}/{cam_a}/{gen_a}/stop",
                    headers=_auth_headers(cam_a),
                    json={},
                )
            ).json() == {"state": "STOPPED", "generationId": gen_a}
            assert (workers_root / "camera-attributions.json").exists()
            assert (
                await client.post(
                    f"/v1/browser-workers/{site_b}/{cam_a}/{gen_other}/start",
                    headers=_auth_headers(cam_a),
                    json=_payload(
                        site_id=site_b,
                        camera_id=cam_a,
                        generation_id=gen_other,
                        camera_external_id="global-browser-rebound-after-stop",
                    ),
                )
            ).status_code == 409
            assert not (workers_root / cam_a / f"{gen_other}-owner.json").exists()

            # Cross-pool physical enrollment on a foreign Site with cam_a fails closed 409
            assert (
                await client.post(
                    f"/v1/source-control/{site_b}/phys-rebind-cam-a/probe",
                    headers=_auth_headers(cam_a),
                    json={"kind": "WEBCAM", "deviceId": "usb0"},
                )
            ).status_code == 409
            assert not (Path(str(doc["stateDirectory"])) / "enrolled" / cam_a).exists()
    finally:
        await owners.close()

    # Restart restores persisted attribution: blocks cam_a on site_b, allows cam_a on site_a
    app2, owners2 = op.build_operator_app(profile_path, env)
    try:
        gen_retry_ok = str(uuid4())
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2), base_url="http://host"
        ) as c2:
            assert (
                await c2.post(
                    f"/v1/browser-workers/{site_b}/{cam_a}/{gen_other}/start",
                    headers=_auth_headers(cam_a),
                    json=_payload(
                        site_id=site_b,
                        camera_id=cam_a,
                        generation_id=gen_other,
                        camera_external_id="restarted-cross-site",
                    ),
                )
            ).status_code == 409
            assert not (workers_root / cam_a / f"{gen_other}-owner.json").exists()
            assert (
                await c2.post(
                    f"/v1/browser-workers/{site_a}/{cam_a}/{gen_retry_ok}/start",
                    headers=_auth_headers(cam_a),
                    json=_payload(
                        site_id=site_a,
                        camera_id=cam_a,
                        generation_id=gen_retry_ok,
                        camera_external_id="global-browser-a",
                    ),
                )
            ).status_code == 200
            ready_restart = await _wait_ready(cam_a)
            assert ready_restart["siteId"] == site_a
    finally:
        await owners2.close()

    # Unresolved marker for a foreign Site fails closed if global wildcard scope is revoked
    stale_dir = workers_root / cam_a
    stale_gen = str(uuid4())
    (stale_dir / f"{stale_gen}-owner.json").write_text(
        json.dumps(
            {
                "siteId": site_b,
                "cameraId": cam_a,
                "generationId": stale_gen,
                "previewPort": browser_ports[0],
            }
        ),
        encoding="utf-8",
    )
    host_path = Path(str(doc["hostManifest"]))
    host_doc = json.loads(host_path.read_text(encoding="utf-8"))
    host_doc["scopes"] = [[doc["siteId"], "*"]]
    host_path.write_text(json.dumps(host_doc), encoding="utf-8")
    with pytest.raises(ValueError):
        op.build_operator_app(profile_path, env)

    # Exact-Site scope denies foreign Sites cleanly before files or spawn
    ex_path, ex_doc, ex_env = _configure(tmp_path / "exact-browser", browser_ports=_free_ports(1))
    ex_app, _ = op.build_operator_app(ex_path, ex_env)
    foreign_s, f_cam, f_gen = str(uuid4()), str(uuid4()), str(uuid4())
    with TestClient(ex_app) as ec:
        assert (
            ec.post(
                f"/v1/browser-workers/{foreign_s}/{f_cam}/{f_gen}/start",
                headers=_auth_headers(f_cam),
                json=_payload(site_id=foreign_s, camera_id=f_cam, generation_id=f_gen),
            ).status_code
            == 404
        )
        assert not (Path(str(ex_doc["stateDirectory"])) / "browser-workers" / f_cam).exists()


@pytest.mark.anyio
async def test_cancelled_or_raising_launcher_erects_ram_fence(tmp_path: Path) -> None:
    mod = _mod()
    op = _op()
    ports = _free_ports(2)
    profile_path, doc, env = _configure(tmp_path / "cancel", browser_ports=ports)
    profile = op.load_operator_profile(profile_path)
    host = mod.HostManifest.model_validate_json(profile.host_manifest.read_text(encoding="utf-8"))
    workers_dir = Path(str(doc["stateDirectory"])) / "browser-workers"
    site_id = str(doc["siteId"])
    cam1, cam2, cam3 = str(uuid4()), str(uuid4()), str(uuid4())
    gen1, gen1_retry, gen2, gen3 = str(uuid4()), str(uuid4()), str(uuid4()), str(uuid4())

    launch_entered = asyncio.Event()
    release_launch = asyncio.Event()
    launched_ports: list[int] = []
    mode = "hang_then_cancel"
    stub_children: list[_StubProcess] = []

    async def launcher(*_args, **_kwargs) -> _StubProcess:
        cmd = list(_args)
        port = int(cmd[cmd.index("--preview-port") + 1])
        launched_ports.append(port)
        if mode == "hang_then_cancel":
            launch_entered.set()
            await release_launch.wait()
            proc = _StubProcess()
            stub_children.append(proc)
            return proc
        if mode == "raise_unknown":
            raise RuntimeError("ambiguous remote spawn failure")
        proc = _StubProcess()
        stub_children.append(proc)
        return proc

    manager = mod.BrowserWorkerHostManager(
        profile=profile,
        host=host,
        environ=env,
        launcher=launcher,
        stop_timeout_seconds=0.1,
        kill_timeout_seconds=0.1,
    )
    api = FastAPI()
    api.include_router(mod.browser_worker_router(manager, mod.SecretStr(CONTROL_TOKEN)))

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api), base_url="http://host"
        ) as client:
            start_task = asyncio.create_task(
                client.post(
                    f"/v1/browser-workers/{site_id}/{cam1}/{gen1}/start",
                    headers=_auth_headers(cam1),
                    json=_payload(site_id=site_id, camera_id=cam1, generation_id=gen1),
                )
            )
            await asyncio.wait_for(launch_entered.wait(), timeout=2.0)
            start_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await start_task

            # Durable owner marker stays on disk while secret artifacts are scrubbed.
            assert (workers_dir / cam1 / f"{gen1}-owner.json").exists()
            assert not (workers_dir / cam1 / f"{gen1}-generation.json").exists()
            assert not (workers_dir / cam1 / f"{gen1}-reader.json").exists()
            assert not (workers_dir / cam1 / f"{gen1}-manifest.json").exists()

            # Stop and status must fail closed with 503 UNCONFIRMED, never 200 STOPPED.
            stop_reply = await client.post(
                f"/v1/browser-workers/{site_id}/{cam1}/{gen1}/stop",
                headers=_auth_headers(cam1),
                json={},
            )
            assert stop_reply.status_code == 503
            assert stop_reply.json() == {"code": "BROWSER_WORKER_UNCONFIRMED"}
            tombstones_path = workers_dir / "stopped-tombstones.json"
            assert not tombstones_path.exists()

            status_reply = await client.get(
                f"/v1/browser-workers/{site_id}/{cam1}/{gen1}/status",
                headers=_auth_headers(cam1),
            )
            assert status_reply.status_code == 503
            assert status_reply.json() == {"code": "BROWSER_WORKER_UNCONFIRMED"}

            retry_same_cam = await client.post(
                f"/v1/browser-workers/{site_id}/{cam1}/{gen1_retry}/start",
                headers=_auth_headers(cam1),
                json=_payload(site_id=site_id, camera_id=cam1, generation_id=gen1_retry),
            )
            assert retry_same_cam.status_code == 503
            assert retry_same_cam.json() == {"code": "BROWSER_WORKER_UNCONFIRMED"}

            # Other camera can still use ONLY the non-fenced second port; third exceeds capacity.
            mode = "raise_unknown"
            r_raise = await client.post(
                f"/v1/browser-workers/{site_id}/{cam2}/{gen2}/start",
                headers=_auth_headers(cam2),
                json=_payload(
                    site_id=site_id,
                    camera_id=cam2,
                    generation_id=gen2,
                    camera_external_id="browser-cam-2",
                ),
            )
            assert r_raise.status_code == 500
            assert r_raise.json() == {"code": "BROWSER_WORKER_START_FAILED"}
            assert launched_ports[-1] == ports[1]
            assert (workers_dir / cam2 / f"{gen2}-owner.json").exists()
            assert not (workers_dir / cam2 / f"{gen2}-generation.json").exists()
            assert (
                await client.post(
                    f"/v1/browser-workers/{site_id}/{cam2}/{gen2}/stop",
                    headers=_auth_headers(cam2),
                    json={},
                )
            ).status_code == 503

            mode = "normal"
            r_cap = await client.post(
                f"/v1/browser-workers/{site_id}/{cam3}/{gen3}/start",
                headers=_auth_headers(cam3),
                json=_payload(
                    site_id=site_id,
                    camera_id=cam3,
                    generation_id=gen3,
                    camera_external_id="browser-cam-3",
                ),
            )
            assert r_cap.status_code == 503
            assert r_cap.json() == {"code": "BROWSER_WORKER_CAPACITY_EXCEEDED"}
    finally:
        await manager.close()

    # Restart preserves both unresolved owner markers and keeps port/camera fencing intact.
    restarted_mgr = mod.BrowserWorkerHostManager(
        profile=profile,
        host=host,
        environ=env,
        launcher=launcher,
        stop_timeout_seconds=0.1,
        kill_timeout_seconds=0.1,
    )
    restarted_api = FastAPI()
    restarted_api.include_router(
        mod.browser_worker_router(restarted_mgr, mod.SecretStr(CONTROL_TOKEN))
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=restarted_api), base_url="http://host"
        ) as r_client:
            assert (
                await r_client.post(
                    f"/v1/browser-workers/{site_id}/{cam1}/{gen1}/stop",
                    headers=_auth_headers(cam1),
                    json={},
                )
            ).status_code == 503
            assert (
                await r_client.get(
                    f"/v1/browser-workers/{site_id}/{cam3}/{gen3}/status",
                    headers=_auth_headers(cam3),
                )
            ).status_code == 200
            assert (
                await r_client.post(
                    f"/v1/browser-workers/{site_id}/{cam3}/{gen3}/start",
                    headers=_auth_headers(cam3),
                    json=_payload(
                        site_id=site_id,
                        camera_id=cam3,
                        generation_id=gen3,
                        camera_external_id="browser-cam-3",
                    ),
                )
            ).status_code == 503
    finally:
        await restarted_mgr.close()

    # Immediate confirmed non-zero exit does NOT permanently fence its port.
    ok_ports = _free_ports(1)
    ok_path, ok_doc, ok_env = _configure(tmp_path / "exit-fast", browser_ports=ok_ports)
    ok_profile = op.load_operator_profile(ok_path)
    ok_host = mod.HostManifest.model_validate_json(
        ok_profile.host_manifest.read_text(encoding="utf-8")
    )
    ok_workers = Path(str(ok_doc["stateDirectory"])) / "browser-workers"
    ok_site = str(ok_doc["siteId"])
    fast_cam1, fast_cam2 = str(uuid4()), str(uuid4())
    fast_gen1, fast_gen2 = str(uuid4()), str(uuid4())
    attempts = 0

    async def fast_launcher(*_args, **_kwargs) -> _StubProcess:
        nonlocal attempts
        attempts += 1
        return _StubProcess(exit_immediately=1 if attempts == 1 else None)

    fast_mgr = mod.BrowserWorkerHostManager(
        profile=ok_profile,
        host=ok_host,
        environ=ok_env,
        launcher=fast_launcher,
        stop_timeout_seconds=0.1,
        kill_timeout_seconds=0.1,
    )
    fast_api = FastAPI()
    fast_api.include_router(mod.browser_worker_router(fast_mgr, mod.SecretStr(CONTROL_TOKEN)))
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=fast_api), base_url="http://host"
        ) as fast_client:
            r_fail = await fast_client.post(
                f"/v1/browser-workers/{ok_site}/{fast_cam1}/{fast_gen1}/start",
                headers=_auth_headers(fast_cam1),
                json=_payload(site_id=ok_site, camera_id=fast_cam1, generation_id=fast_gen1),
            )
            assert r_fail.status_code == 500
            assert not (ok_workers / fast_cam1 / f"{fast_gen1}-owner.json").exists()
            r_next = await fast_client.post(
                f"/v1/browser-workers/{ok_site}/{fast_cam2}/{fast_gen2}/start",
                headers=_auth_headers(fast_cam2),
                json=_payload(
                    site_id=ok_site,
                    camera_id=fast_cam2,
                    generation_id=fast_gen2,
                    camera_external_id="browser-cam-2",
                ),
            )
            assert r_next.status_code == 200
    finally:
        await fast_mgr.close()


@pytest.mark.anyio
async def test_status_rejects_foreign_camera_or_site_with_active_or_stopped_generation(
    tmp_path: Path,
) -> None:
    mod = _mod()
    op = _op()
    ports = _free_ports(2)
    profile_path, _, env = _configure(
        tmp_path / "status-cross", scopes=[["*", "*"]], browser_ports=ports
    )
    profile = op.load_operator_profile(profile_path)
    host = mod.HostManifest.model_validate_json(profile.host_manifest.read_text(encoding="utf-8"))

    async def launcher(*_args, **_kwargs) -> _StubProcess:
        return _StubProcess()

    manager = mod.BrowserWorkerHostManager(
        profile=profile,
        host=host,
        environ=env,
        launcher=launcher,
        stop_timeout_seconds=0.1,
        kill_timeout_seconds=0.1,
    )
    api = FastAPI()
    api.include_router(mod.browser_worker_router(manager, mod.SecretStr(CONTROL_TOKEN)))
    site_a, site_b = str(uuid4()), str(uuid4())
    cam1, cam2 = str(uuid4()), str(uuid4())
    gen1 = str(uuid4())

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api), base_url="http://host"
        ) as client:
            assert (
                await client.post(
                    f"/v1/browser-workers/{site_a}/{cam1}/{gen1}/start",
                    headers=_auth_headers(cam1),
                    json=_payload(site_id=site_a, camera_id=cam1, generation_id=gen1),
                )
            ).status_code == 200

            for bad_site, bad_cam in ((site_a, cam2), (site_b, cam2)):
                wrong = await client.get(
                    f"/v1/browser-workers/{bad_site}/{bad_cam}/{gen1}/status",
                    headers=_auth_headers(bad_cam),
                )
                assert wrong.status_code == 409
                assert wrong.json() == {"code": "BROWSER_WORKER_CONFLICT"}

            assert (
                await client.post(
                    f"/v1/browser-workers/{site_a}/{cam1}/{gen1}/stop",
                    headers=_auth_headers(cam1),
                    json={},
                )
            ).status_code == 200

            after_stop = await client.get(
                f"/v1/browser-workers/{site_a}/{cam2}/{gen1}/status",
                headers=_auth_headers(cam2),
            )
            assert after_stop.status_code == 409
            assert after_stop.json() == {"code": "BROWSER_WORKER_CONFLICT"}
    finally:
        await manager.close()


@pytest.mark.anyio
async def test_proxy_browser_media_optin_metadata_query_gates_and_forwarding(
    tmp_path: Path,
) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qsl, urlsplit

    mod = _mod()
    op = _op()
    ports = _free_ports(2)
    profile_path, doc, env = _configure(
        tmp_path / "media-optin", scopes=[["*", "*"]], browser_ports=ports
    )
    site_id = doc["siteId"]
    profile = op.load_operator_profile(profile_path)
    host = mod.HostManifest.model_validate_json(profile.host_manifest.read_text(encoding="utf-8"))
    cam1 = str(uuid4())
    cam2 = str(uuid4())
    gen1 = str(uuid4())
    external = "browser-optin-1"

    received: list[tuple[str, list[tuple[str, str]]]] = []
    emit_wrong_gen = False

    class _SpyHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args: object) -> None:
            pass

        def do_GET(self) -> None:
            if self.headers.get("Authorization") != f"Bearer {PREVIEW_TOKEN}":
                self.send_error(401)
                return
            parsed = urlsplit(self.path)
            query_items = parse_qsl(parsed.query, keep_blank_values=True)
            received.append((parsed.path, query_items))
            emitted_gen = "00000000-0000-4000-8000-000000000999" if emit_wrong_gen else gen1
            if parsed.path == "/v1/realtime/video-stream":
                body = (json.dumps({"ok": True, "query": query_items}) + "\n").encode("utf-8")
                ctype = "application/x-ndjson"
            else:
                body = json.dumps({"ok": True, "query": query_items}).encode("utf-8")
                ctype = "application/json"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-SmartSite-Worker-Generation", emitted_gen)
            if parsed.path == "/v1/realtime/video-stream":
                self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            self.wfile.write(body)

    async def launcher(*_args: object, **_kwargs: object) -> _StubProcess:
        return _StubProcess()

    manager = mod.BrowserWorkerHostManager(
        profile=profile,
        host=host,
        environ=env,
        launcher=launcher,
        stop_timeout_seconds=0.1,
        kill_timeout_seconds=0.1,
    )
    api = FastAPI()
    api.include_router(
        mod.browser_worker_router(
            manager,
            mod.SecretStr(CONTROL_TOKEN),
            preview_token=mod.SecretStr(PREVIEW_TOKEN),
            include_media_route=True,
        )
    )

    server: ThreadingHTTPServer | None = None
    thread: threading.Thread | None = None
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api), base_url="http://host"
        ) as client:
            start_resp = await client.post(
                f"/v1/browser-workers/{site_id}/{cam1}/{gen1}/start",
                headers=_auth_headers(cam1),
                json=_payload(
                    site_id=site_id,
                    camera_id=cam1,
                    generation_id=gen1,
                    camera_external_id=external,
                ),
            )
            assert start_resp.status_code == 200

            active = manager.active_preview_slot(external)
            assert active is not None
            _, _, preview_port = active
            server = ThreadingHTTPServer(("127.0.0.1", preview_port), _SpyHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            # 1. Default behavior (metadataVersion omitted) unchanged on all 3 endpoints
            for endpoint, expected_ct in (
                ("video-stream", "application/x-ndjson"),
                ("preview/latest", "application/json"),
                ("configuration-image", "application/json"),
            ):
                received.clear()
                resp = await client.get(
                    f"/v1/realtime/{endpoint}?cameraExternalId={external}",
                    headers=_preview_headers(cam1),
                )
                assert resp.status_code == 200
                assert resp.headers.get("x-smartsite-worker-generation") == gen1
                assert resp.headers.get("content-type", "").startswith(expected_ct)
                assert received == [(f"/v1/realtime/{endpoint}", [("cameraExternalId", external)])]

            # 2. Opt-in metadataVersion=1 allowed & forwarded on video-stream (either param order)
            for raw_qs in (
                f"cameraExternalId={external}&metadataVersion=1",
                f"metadataVersion=1&cameraExternalId={external}",
            ):
                received.clear()
                resp = await client.get(
                    f"/v1/realtime/video-stream?{raw_qs}",
                    headers=_preview_headers(cam1),
                )
                assert resp.status_code == 200
                assert resp.headers.get("x-smartsite-worker-generation") == gen1
                assert resp.headers.get("x-accel-buffering") == "no"
                assert received == [
                    (
                        "/v1/realtime/video-stream",
                        [("cameraExternalId", external), ("metadataVersion", "1")],
                    )
                ]

            # 3. Reject metadataVersion on preview/latest and configuration-image before upstream
            for endpoint in ("preview/latest", "configuration-image"):
                received.clear()
                bad_op = await client.get(
                    f"/v1/realtime/{endpoint}?cameraExternalId={external}&metadataVersion=1",
                    headers=_preview_headers(cam1),
                )
                assert bad_op.status_code == 400
                assert bad_op.json() == {"code": "INVALID_PREVIEW_QUERY"}
                assert received == []

            # 4. Reject invalid values, whitespace, duplicates, unknown keys, missing/empty camera
            invalid_queries = (
                f"cameraExternalId={external}&metadataVersion=",
                f"cameraExternalId={external}&metadataVersion",
                f"cameraExternalId={external}&metadataVersion=0",
                f"cameraExternalId={external}&metadataVersion=2",
                f"cameraExternalId={external}&metadataVersion=1.0",
                f"cameraExternalId={external}&metadataVersion=%201",
                f"cameraExternalId={external}&metadataVersion=1%20",
                f"cameraExternalId={external}&metadataVersion=%091",
                f"cameraExternalId={external}&cameraExternalId={external}",
                f"cameraExternalId={external}&cameraExternalId=other-cam",
                f"cameraExternalId={external}&metadataVersion=1&metadataVersion=1",
                f"cameraExternalId={external}&metadataVersion=1&metadataVersion=2",
                f"cameraExternalId={external}&extra=1",
                f"cameraExternalId={external}&metadataVersion=1&extra=1",
                f"cameraExternalId={external}&metadataversion=1",
                "metadataVersion=1",
                "cameraExternalId=&metadataVersion=1",
                "",
            )
            for raw_qs in invalid_queries:
                received.clear()
                url = (
                    f"/v1/realtime/video-stream?{raw_qs}" if raw_qs else "/v1/realtime/video-stream"
                )
                bad = await client.get(url, headers=_preview_headers(cam1))
                assert bad.status_code == 400, f"expected 400 for {raw_qs!r}, got {bad.status_code}"
                assert bad.json() == {"code": "INVALID_PREVIEW_QUERY"}, (
                    f"unexpected error code for {raw_qs!r}: {bad.json()}"
                )
                assert received == [], f"upstream contacted for invalid query {raw_qs!r}"

            # 5. Preserve auth, op, camera binding, unknown camera, and generation fence
            received.clear()
            unauth = await client.get(
                f"/v1/realtime/video-stream?cameraExternalId={external}&metadataVersion=1"
            )
            assert unauth.status_code == 401
            assert received == []

            bad_endpoint = await client.get(
                f"/v1/realtime/not-a-media-op?cameraExternalId={external}",
                headers=_preview_headers(cam1),
            )
            assert bad_endpoint.status_code == 400
            assert bad_endpoint.json() == {"code": "INVALID_CAMERA_BINDING"}
            assert received == []

            wrong_cam = await client.get(
                f"/v1/realtime/video-stream?cameraExternalId={external}&metadataVersion=1",
                headers=_preview_headers(cam2),
            )
            assert wrong_cam.status_code == 400
            assert wrong_cam.json() == {"code": "INVALID_CAMERA_BINDING"}
            assert received == []

            unknown_cam = await client.get(
                "/v1/realtime/video-stream?cameraExternalId=missing-cam&metadataVersion=1",
                headers=_preview_headers(cam1),
            )
            assert unknown_cam.status_code == 404
            assert received == []

            emit_wrong_gen = True
            bad_gen = await client.get(
                f"/v1/realtime/video-stream?cameraExternalId={external}&metadataVersion=1",
                headers=_preview_headers(cam1),
            )
            assert bad_gen.status_code == 503
            assert bad_gen.json() == {"code": "SOURCE_UNAVAILABLE"}
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None:
            thread.join(timeout=2)
        await manager.close()


_MEDIA_PROXY_DISCONNECT_KEYS = frozenset(
    {"event", "timestamp", "cameraId", "generationId", "operation", "errorType"}
)
_MEDIA_PROXY_UTC_MS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")
_STDLIB_LOG_KEYS = frozenset(logging.makeLogRecord({}).__dict__.keys()) | {
    "message",
    "asctime",
    "taskName",
}


class _FakeMediaUpstreamResponse:
    def __init__(
        self,
        *,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
        chunks: tuple[bytes, ...] = (),
        stream_exc: BaseException | None = None,
        aclose_exc: BaseException | None = None,
        on_upstream_close: Any = None,
    ) -> None:
        self.status_code = status_code
        self.headers = httpx.Headers(headers or {})
        self._chunks = chunks
        self._stream_exc = stream_exc
        self._aclose_exc = aclose_exc
        self._on_upstream_close = on_upstream_close

    async def aiter_bytes(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk
        if self._stream_exc is not None:
            raise self._stream_exc

    async def aclose(self) -> None:
        self._on_upstream_close()
        if self._aclose_exc is not None:
            raise self._aclose_exc


def _install_fake_media_httpx_client(
    monkeypatch: pytest.MonkeyPatch,
    mod: Any,
    next_response: Any,
    stats: dict[str, int],
) -> type[httpx.AsyncClient]:
    real_async_client = httpx.AsyncClient

    class _FakeAsyncClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def build_request(
            self,
            method: str,
            url: str,
            *,
            params: dict[str, str] | None = None,
            headers: dict[str, str] | None = None,
        ) -> httpx.Request:
            return httpx.Request(method, url, params=params, headers=headers)

        async def send(
            self,
            _request: httpx.Request,
            *,
            stream: bool = False,
        ) -> _FakeMediaUpstreamResponse:
            assert stream is True
            stats["send_calls"] += 1
            return next_response()

        async def aclose(self) -> None:
            stats["client_aclose_calls"] += 1

    monkeypatch.setattr(mod.httpx, "AsyncClient", _FakeAsyncClient)
    return real_async_client


@pytest.mark.anyio
async def test_proxy_browser_media_upstream_read_error_ends_stream_cleanly_and_closes_resources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    mod = _mod()
    op = _op()
    ports = _free_ports(2)
    profile_path, doc, env = _configure(
        tmp_path / "media-disconnect", scopes=[["*", "*"]], browser_ports=ports
    )
    site_id = doc["siteId"]
    profile = op.load_operator_profile(profile_path)
    host = mod.HostManifest.model_validate_json(profile.host_manifest.read_text(encoding="utf-8"))
    cam1 = str(uuid4())
    cam2 = str(uuid4())
    gen1 = str(uuid4())
    external = "browser-disconnect-1"

    stats = {"send_calls": 0, "upstream_aclose_calls": 0, "client_aclose_calls": 0}
    responses: list[_FakeMediaUpstreamResponse] = []

    def _next_response() -> _FakeMediaUpstreamResponse:
        assert responses, "unexpected upstream send call without configured response"
        return responses.pop(0)

    def _record_upstream_close() -> None:
        stats["upstream_aclose_calls"] += 1

    real_async_client = _install_fake_media_httpx_client(monkeypatch, mod, _next_response, stats)

    async def launcher(*_args: object, **_kwargs: object) -> _StubProcess:
        return _StubProcess()

    manager = mod.BrowserWorkerHostManager(
        profile=profile,
        host=host,
        environ=env,
        launcher=launcher,
        stop_timeout_seconds=0.1,
        kill_timeout_seconds=0.1,
    )
    api = FastAPI()
    api.include_router(
        mod.browser_worker_router(
            manager,
            mod.SecretStr(CONTROL_TOKEN),
            preview_token=mod.SecretStr(PREVIEW_TOKEN),
            include_media_route=True,
        )
    )

    caplog.set_level(logging.WARNING, logger=MODULE)
    try:
        async with real_async_client(
            transport=httpx.ASGITransport(app=api), base_url="http://host"
        ) as client:
            start_resp = await client.post(
                f"/v1/browser-workers/{site_id}/{cam1}/{gen1}/start",
                headers=_auth_headers(cam1),
                json=_payload(
                    site_id=site_id,
                    camera_id=cam1,
                    generation_id=gen1,
                    camera_external_id=external,
                ),
            )
            assert start_resp.status_code == 200

            # 1. Upstream ReadError mid-stream (e.g. explicit_stop) terminates boundedly with EOF
            #    and closes both upstream + client without leaking tokens/message text in logs.
            caplog.clear()
            responses.append(
                _FakeMediaUpstreamResponse(
                    status_code=200,
                    headers={
                        "Content-Type": "application/x-ndjson",
                        "Cache-Control": "no-store",
                        "X-SmartSite-Worker-Generation": gen1,
                        "X-Accel-Buffering": "no",
                    },
                    chunks=(b'{"seq":1}\n',),
                    stream_exc=httpx.ReadError(
                        f"socket reset secret={PREVIEW_TOKEN} ext={external} site={site_id}"
                    ),
                    on_upstream_close=_record_upstream_close,
                )
            )
            resp = await client.get(
                f"/v1/realtime/video-stream?cameraExternalId={external}",
                headers=_preview_headers(cam1),
            )
            assert resp.status_code == 200
            assert resp.content == b'{"seq":1}\n'
            assert stats == {
                "send_calls": 1,
                "upstream_aclose_calls": 1,
                "client_aclose_calls": 1,
            }

            proxy_records = [r for r in caplog.records if r.name == MODULE]
            assert len(proxy_records) == 1
            rec = proxy_records[0]
            assert rec.levelno == logging.WARNING
            payload = json.loads(rec.getMessage())
            assert set(payload.keys()) == _MEDIA_PROXY_DISCONNECT_KEYS
            assert payload["event"] == "browser_media_proxy_upstream_disconnected"
            assert payload["cameraId"] == cam1
            assert payload["generationId"] == gen1
            assert payload["operation"] == "video-stream"
            assert payload["errorType"] == "ReadError"
            assert _MEDIA_PROXY_UTC_MS_RE.fullmatch(payload["timestamp"]) is not None
            assert set(rec.__dict__.keys()) - _STDLIB_LOG_KEYS == _MEDIA_PROXY_DISCONNECT_KEYS
            serialized = (rec.getMessage(), repr(rec.args), repr(rec.__dict__))
            for forbidden in (PREVIEW_TOKEN, CONTROL_TOKEN, external, site_id, "socket reset"):
                for text in serialized:
                    assert forbidden not in text

            # 2. Pre-stream auth, camera binding, non-200, and generation fence remain unchanged.
            unauth = await client.get(f"/v1/realtime/video-stream?cameraExternalId={external}")
            assert unauth.status_code == 401
            assert stats["send_calls"] == 1

            wrong_cam = await client.get(
                f"/v1/realtime/video-stream?cameraExternalId={external}",
                headers=_preview_headers(cam2),
            )
            assert wrong_cam.status_code == 400
            assert wrong_cam.json() == {"code": "INVALID_CAMERA_BINDING"}
            assert stats["send_calls"] == 1

            responses.append(
                _FakeMediaUpstreamResponse(
                    status_code=503,
                    headers={"X-SmartSite-Worker-Generation": gen1},
                    on_upstream_close=_record_upstream_close,
                )
            )
            non_200 = await client.get(
                f"/v1/realtime/video-stream?cameraExternalId={external}",
                headers=_preview_headers(cam1),
            )
            assert non_200.status_code == 503
            assert non_200.json() == {"code": "SOURCE_UNAVAILABLE"}
            assert stats == {
                "send_calls": 2,
                "upstream_aclose_calls": 2,
                "client_aclose_calls": 2,
            }

            responses.append(
                _FakeMediaUpstreamResponse(
                    status_code=200,
                    headers={
                        "X-SmartSite-Worker-Generation": "00000000-0000-4000-8000-000000000999"
                    },
                    on_upstream_close=_record_upstream_close,
                )
            )
            wrong_gen = await client.get(
                f"/v1/realtime/video-stream?cameraExternalId={external}",
                headers=_preview_headers(cam1),
            )
            assert wrong_gen.status_code == 503
            assert wrong_gen.json() == {"code": "SOURCE_UNAVAILABLE"}
            assert stats == {
                "send_calls": 3,
                "upstream_aclose_calls": 3,
                "client_aclose_calls": 3,
            }

        # 3. client.aclose() still runs even if upstream.aclose() fails during ReadError teardown.
        responses.append(
            _FakeMediaUpstreamResponse(
                status_code=200,
                headers={"X-SmartSite-Worker-Generation": gen1},
                chunks=(b'{"seq":2}\n',),
                stream_exc=httpx.ReadError("reset"),
                aclose_exc=RuntimeError("close boom"),
                on_upstream_close=_record_upstream_close,
            )
        )
        req = Request(
            {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "GET",
                "scheme": "http",
                "path": "/v1/realtime/video-stream",
                "raw_path": b"/v1/realtime/video-stream",
                "query_string": f"cameraExternalId={external}".encode("ascii"),
                "headers": [(b"x-smartsite-camera-id", cam1.encode("ascii"))],
                "client": ("127.0.0.1", 12345),
                "server": ("127.0.0.1", 80),
            }
        )
        proxied = await mod.proxy_browser_media(
            manager, mod.SecretStr(PREVIEW_TOKEN), req, "video-stream"
        )
        assert isinstance(proxied, StreamingResponse)
        iterator = proxied.body_iterator
        assert await anext(iterator) == b'{"seq":2}\n'
        with pytest.raises(RuntimeError, match="close boom"):
            await anext(iterator)
        assert stats == {
            "send_calls": 4,
            "upstream_aclose_calls": 4,
            "client_aclose_calls": 4,
        }
    finally:
        await manager.close()


@pytest.mark.anyio
async def test_proxy_browser_media_preserves_cancellation_and_closes_resources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    mod = _mod()
    op = _op()
    ports = _free_ports(2)
    profile_path, doc, env = _configure(
        tmp_path / "media-cancel", scopes=[["*", "*"]], browser_ports=ports
    )
    site_id = doc["siteId"]
    profile = op.load_operator_profile(profile_path)
    host = mod.HostManifest.model_validate_json(profile.host_manifest.read_text(encoding="utf-8"))
    cam1 = str(uuid4())
    gen1 = str(uuid4())
    external = "browser-cancel-1"

    stats = {"send_calls": 0, "upstream_aclose_calls": 0, "client_aclose_calls": 0}

    def _record_upstream_close() -> None:
        stats["upstream_aclose_calls"] += 1

    def _next_response() -> _FakeMediaUpstreamResponse:
        return _FakeMediaUpstreamResponse(
            status_code=200,
            headers={
                "Content-Type": "application/x-ndjson",
                "Cache-Control": "no-store",
                "X-SmartSite-Worker-Generation": gen1,
            },
            chunks=(b'{"seq":1}\n',),
            stream_exc=asyncio.CancelledError(),
            on_upstream_close=_record_upstream_close,
        )

    _install_fake_media_httpx_client(monkeypatch, mod, _next_response, stats)

    async def launcher(*_args: object, **_kwargs: object) -> _StubProcess:
        return _StubProcess()

    manager = mod.BrowserWorkerHostManager(
        profile=profile,
        host=host,
        environ=env,
        launcher=launcher,
        stop_timeout_seconds=0.1,
        kill_timeout_seconds=0.1,
    )
    caplog.set_level(logging.WARNING, logger=MODULE)
    try:
        req = mod.BrowserWorkerStartRequest.model_validate(
            _payload(
                site_id=site_id,
                camera_id=cam1,
                generation_id=gen1,
                camera_external_id=external,
            )
        )
        await manager.start(site_id, cam1, gen1, req)
        caplog.clear()

        http_req = Request(
            {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "GET",
                "scheme": "http",
                "path": "/v1/realtime/video-stream",
                "raw_path": b"/v1/realtime/video-stream",
                "query_string": f"cameraExternalId={external}".encode("ascii"),
                "headers": [(b"x-smartsite-camera-id", cam1.encode("ascii"))],
                "client": ("127.0.0.1", 12345),
                "server": ("127.0.0.1", 80),
            }
        )
        proxied = await mod.proxy_browser_media(
            manager, mod.SecretStr(PREVIEW_TOKEN), http_req, "video-stream"
        )
        assert isinstance(proxied, StreamingResponse)
        iterator = proxied.body_iterator
        assert await anext(iterator) == b'{"seq":1}\n'
        with pytest.raises(asyncio.CancelledError):
            await anext(iterator)

        assert stats == {
            "send_calls": 1,
            "upstream_aclose_calls": 1,
            "client_aclose_calls": 1,
        }
        assert [r for r in caplog.records if r.name == MODULE] == []
    finally:
        await manager.close()


@pytest.mark.anyio
async def test_proxy_browser_media_cleanup_timeout_still_closes_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _mod()
    op = _op()
    ports = _free_ports(2)
    profile_path, doc, env = _configure(
        tmp_path / "media-timeout", scopes=[["*", "*"]], browser_ports=ports
    )
    site_id = doc["siteId"]
    profile = op.load_operator_profile(profile_path)
    host = mod.HostManifest.model_validate_json(profile.host_manifest.read_text(encoding="utf-8"))
    cam1 = str(uuid4())
    gen1 = str(uuid4())
    external = "browser-timeout-1"

    upstream_cancelled = asyncio.Event()
    stats = {"send_calls": 0, "upstream_aclose_calls": 0, "client_aclose_calls": 0}

    class _HungUpstreamResponse:
        status_code = 200
        headers = httpx.Headers({"X-SmartSite-Worker-Generation": gen1})

        async def aiter_bytes(self) -> AsyncIterator[bytes]:
            yield b'{"seq":1}\n'
            raise httpx.ReadError("reset")

        async def aclose(self) -> None:
            stats["upstream_aclose_calls"] += 1
            try:
                await asyncio.Event().wait()
            finally:
                upstream_cancelled.set()

    class _HungClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def build_request(
            self,
            method: str,
            url: str,
            *,
            params: dict[str, str] | None = None,
            headers: dict[str, str] | None = None,
        ) -> httpx.Request:
            return httpx.Request(method, url, params=params, headers=headers)

        async def send(self, _request: httpx.Request, *, stream: bool = False) -> Any:
            assert stream is True
            stats["send_calls"] += 1
            return _HungUpstreamResponse()

        async def aclose(self) -> None:
            await asyncio.sleep(0)
            stats["client_aclose_calls"] += 1

    monkeypatch.setattr(mod, "_MEDIA_PROXY_CLOSE_TIMEOUT_SECONDS", 0.02)
    monkeypatch.setattr(mod.httpx, "AsyncClient", _HungClient)

    async def launcher(*_args: object, **_kwargs: object) -> _StubProcess:
        return _StubProcess()

    manager = mod.BrowserWorkerHostManager(
        profile=profile,
        host=host,
        environ=env,
        launcher=launcher,
        stop_timeout_seconds=0.1,
        kill_timeout_seconds=0.1,
    )
    try:
        req = mod.BrowserWorkerStartRequest.model_validate(
            _payload(
                site_id=site_id,
                camera_id=cam1,
                generation_id=gen1,
                camera_external_id=external,
            )
        )
        await manager.start(site_id, cam1, gen1, req)

        http_req = Request(
            {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "GET",
                "scheme": "http",
                "path": "/v1/realtime/video-stream",
                "raw_path": b"/v1/realtime/video-stream",
                "query_string": f"cameraExternalId={external}".encode("ascii"),
                "headers": [(b"x-smartsite-camera-id", cam1.encode("ascii"))],
                "client": ("127.0.0.1", 12345),
                "server": ("127.0.0.1", 80),
            }
        )
        proxied = await mod.proxy_browser_media(
            manager, mod.SecretStr(PREVIEW_TOKEN), http_req, "video-stream"
        )
        assert isinstance(proxied, StreamingResponse)
        chunks = await asyncio.wait_for(
            _collect_async_chunks(proxied.body_iterator),
            timeout=1.0,
        )
        assert chunks == [b'{"seq":1}\n']
        assert upstream_cancelled.is_set()
        assert stats == {
            "send_calls": 1,
            "upstream_aclose_calls": 1,
            "client_aclose_calls": 1,
        }
    finally:
        await manager.close()


async def _collect_async_chunks(iterator: Any) -> list[bytes]:
    return [chunk async for chunk in iterator]


@pytest.mark.anyio
async def test_proxy_browser_media_non_transport_http_errors_remain_visible(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    mod = _mod()
    op = _op()
    ports = _free_ports(2)
    profile_path, doc, env = _configure(
        tmp_path / "media-non-transport", scopes=[["*", "*"]], browser_ports=ports
    )
    site_id = doc["siteId"]
    profile = op.load_operator_profile(profile_path)
    host = mod.HostManifest.model_validate_json(profile.host_manifest.read_text(encoding="utf-8"))
    cam1 = str(uuid4())
    gen1 = str(uuid4())
    external = "browser-non-transport-1"

    stats = {"send_calls": 0, "upstream_aclose_calls": 0, "client_aclose_calls": 0}
    responses: list[_FakeMediaUpstreamResponse] = []

    def _next_response() -> _FakeMediaUpstreamResponse:
        assert responses, "unexpected upstream send call without configured response"
        return responses.pop(0)

    def _record_upstream_close() -> None:
        stats["upstream_aclose_calls"] += 1

    _install_fake_media_httpx_client(monkeypatch, mod, _next_response, stats)

    async def launcher(*_args: object, **_kwargs: object) -> _StubProcess:
        return _StubProcess()

    manager = mod.BrowserWorkerHostManager(
        profile=profile,
        host=host,
        environ=env,
        launcher=launcher,
        stop_timeout_seconds=0.1,
        kill_timeout_seconds=0.1,
    )
    caplog.set_level(logging.WARNING, logger=MODULE)
    try:
        req = mod.BrowserWorkerStartRequest.model_validate(
            _payload(
                site_id=site_id,
                camera_id=cam1,
                generation_id=gen1,
                camera_external_id=external,
            )
        )
        await manager.start(site_id, cam1, gen1, req)

        http_req = Request(
            {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "GET",
                "scheme": "http",
                "path": "/v1/realtime/video-stream",
                "raw_path": b"/v1/realtime/video-stream",
                "query_string": f"cameraExternalId={external}".encode("ascii"),
                "headers": [(b"x-smartsite-camera-id", cam1.encode("ascii"))],
                "client": ("127.0.0.1", 12345),
                "server": ("127.0.0.1", 80),
            }
        )
        non_transport_cases: tuple[tuple[type[httpx.HTTPError], httpx.HTTPError], ...] = (
            (
                httpx.HTTPStatusError,
                httpx.HTTPStatusError(
                    "upstream status error",
                    request=httpx.Request("GET", "http://127.0.0.1/v1/realtime/video-stream"),
                    response=httpx.Response(502),
                ),
            ),
            (
                httpx.DecodingError,
                httpx.DecodingError("corrupt body encoding"),
            ),
        )
        for index, (exc_type, exc) in enumerate(non_transport_cases, start=1):
            caplog.clear()
            responses.append(
                _FakeMediaUpstreamResponse(
                    status_code=200,
                    headers={"X-SmartSite-Worker-Generation": gen1},
                    chunks=(b'{"seq":1}\n',),
                    stream_exc=exc,
                    on_upstream_close=_record_upstream_close,
                )
            )
            proxied = await mod.proxy_browser_media(
                manager, mod.SecretStr(PREVIEW_TOKEN), http_req, "video-stream"
            )
            assert isinstance(proxied, StreamingResponse)
            iterator = proxied.body_iterator
            assert await anext(iterator) == b'{"seq":1}\n'
            with pytest.raises(exc_type):
                await anext(iterator)
            assert stats == {
                "send_calls": index,
                "upstream_aclose_calls": index,
                "client_aclose_calls": index,
            }
            disconnect_records = [
                r
                for r in caplog.records
                if r.name == MODULE
                and json.loads(r.getMessage()).get("event")
                == "browser_media_proxy_upstream_disconnected"
            ]
            assert disconnect_records == []
    finally:
        await manager.close()
