import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError
from test_source_operator import CONTROL_TOKEN, _op, _operator_bundle

from smartsite_ai.source_control_api import source_control_router
from smartsite_ai.source_control_models import SourceDraft, SourceRejected
from smartsite_ai.tools.run_source_control import HostManifest


def manifest(**changes):
    return HostManifest(
        host_id="edge", label="Camera processor", scopes=[(str(uuid4()), "camera")], **changes
    )


@pytest.mark.parametrize(
    "endpoint",
    [
        "rtsp://192.168.1.43:554/stream1",
        "rtsp://172.16.130.231:554/stream2",
        "rtsp://10.30.2.15:8554/Streaming/Channels/101",
        "rtsps://100.100.10.25:322/camera",
        "rtsp://8.8.4.4:10554/cam/realmonitor?channel=1&subtype=0",
        "rtsps://[fd12:3456::10]:322/live",
        "rtsps://[2606:4700:4700::1111]:322/live",
    ],
)
def test_one_opted_in_host_accepts_distinct_camera_ips_without_manual_cidrs(endpoint):
    policy = manifest(rtsp_address_policy="UNICAST").source_policy()
    assert policy.resolve(SourceDraft(kind="RTSP", endpoint=endpoint)) == endpoint


@pytest.mark.parametrize(
    "endpoint",
    [
        "rtsp://127.0.0.1:554/live",
        "rtsp://169.254.169.254:80/latest/meta-data",
        "rtsp://100.100.100.200/latest/meta-data",
        "rtsp://168.63.129.16/live",
        "rtsp://[fd00:ec2::254]:80/latest/meta-data",
        "rtsp://0.0.0.0/live",
        "rtsp://224.0.0.1/live",
        "rtsp://255.255.255.255/live",
        "rtsp://240.1.2.3/live",
        "rtsp://192.0.2.10/live",
        "rtsp://[::1]/live",
        "rtsp://[::]/live",
        "rtsp://[fe80::1]/live",
        "rtsp://[ff02::1]/live",
        "rtsp://[2001:db8::1]/live",
        "rtsp://[::ffff:169.254.169.254]/live",
        "rtsp://[2002:7f00:1::]/live",
        "rtsp://camera.example/live",
        "http://172.16.130.231/live",
        "rtsp://u:secret@172.16.130.231/live",
    ],
)
def test_unicast_mode_keeps_sensitive_and_invalid_destinations_out(endpoint):
    with pytest.raises(SourceRejected, match="^SOURCE_NOT_ALLOWED$"):
        manifest(rtsp_address_policy="UNICAST").source_policy().resolve(
            SourceDraft(kind="RTSP", endpoint=endpoint)
        )


def test_default_mode_still_requires_operator_approved_networks():
    with pytest.raises(SourceRejected):
        manifest().source_policy().resolve(
            SourceDraft(kind="RTSP", endpoint="rtsp://172.16.130.231:554/stream1")
        )
    with pytest.raises(ValidationError):
        manifest(rtsp_address_policy="ALLOW_EVERYTHING")


def test_unicast_capability_and_probe_preserve_auth_scope_and_credentials():
    host = manifest(rtsp_address_policy="UNICAST")
    site, camera = host.scopes[0]
    calls = []

    async def probe(source, live, scope):
        calls.append((source, live, scope))
        return {
            "width": 2,
            "height": 2,
            "capturedAt": "2026-12-11T00:00:00Z",
            "imageDataUrl": "data:image/jpeg;base64,/9j/2Q==",
        }

    app = FastAPI()
    app.include_router(
        source_control_router(
            host_id=host.host_id,
            label=host.label,
            scopes=set(host.scopes),
            policy=host.source_policy(),
            service_token=SecretStr("a" * 48),
            probe=probe,
        )
    )
    client = TestClient(app)
    url = f"/v1/source-control/{site}/{camera}"
    headers = {"Authorization": "Bearer " + "a" * 48}
    body = {
        "kind": "RTSP",
        "endpoint": "rtsp://172.16.130.231:554/stream1",
        "username": "camera",
        "password": "safe@:/fixture",
    }
    assert client.post(url + "/probe", json=body).status_code == 401
    assert (
        client.post(
            f"/v1/source-control/{uuid4()}/{camera}/probe", headers=headers, json=body
        ).status_code
        == 404
    )
    assert calls == []
    assert "RTSP" in client.get(url + "/capabilities", headers=headers).json()["sourceKinds"]
    response = client.post(url + "/probe", headers=headers, json=body)
    assert response.status_code == 200
    assert "safe@:/fixture" not in response.text
    assert calls == [
        ("rtsp://camera:safe%40%3A%2Ffixture@172.16.130.231:554/stream1", True, (site, camera))
    ]


def test_unicast_mode_preserves_only_the_exact_local_relay_exception():
    pin = "rtsp://127.0.0.1:18554/camera"
    policy = manifest(rtsp_address_policy="UNICAST", local_relay_endpoints=(pin,)).source_policy()
    assert policy.resolve(SourceDraft(kind="RTSP", endpoint=pin)) == pin
    for endpoint in (pin + "2", pin + "?x", "rtsp://127.0.0.1:18555/camera"):
        with pytest.raises(SourceRejected):
            policy.resolve(SourceDraft(kind="RTSP", endpoint=endpoint))


def test_site_operator_enrolls_rtsp_with_no_per_camera_network_edit(tmp_path, monkeypatch):
    path, document, environ = _operator_bundle(tmp_path)
    host_path = Path(document["hostManifest"])
    host = json.loads(host_path.read_text())
    host.update(scopes=[[document["siteId"], "*"]], networks=[], rtsp_address_policy="UNICAST")
    host_path.write_text(json.dumps(host))
    document["enrollmentPreviewPorts"] = [62037, 62038]
    path.write_text(json.dumps(document))
    calls = []

    async def capture(source, live):
        calls.append(source)
        return {
            "width": 2,
            "height": 2,
            "capturedAt": datetime.now(UTC).isoformat(),
            "imageDataUrl": "data:image/jpeg;base64,/9j/2Q==",
        }

    monkeypatch.setattr("smartsite_ai.tools.run_source_control.capture_source", capture)
    app, _ = _op().build_operator_app(path, environ)
    camera_id = str(uuid4())
    headers = {"Authorization": f"Bearer {CONTROL_TOKEN}", "X-SmartSite-Camera-Id": camera_id}
    url = f"/v1/source-control/{document['siteId']}/new-rtsp-camera"
    with TestClient(app) as client:
        assert "RTSP" in client.get(url + "/capabilities", headers=headers).json()["sourceKinds"]
        for endpoint in ("rtsp://172.16.130.231:554/stream1", "rtsp://10.20.30.40:8554/live"):
            response = client.post(
                url + "/probe", headers=headers, json={"kind": "RTSP", "endpoint": endpoint}
            )
            assert response.status_code == 200, response.text
        assert len(calls) == 2
        assert (
            client.post(
                url + "/probe",
                headers=headers,
                json={"kind": "RTSP", "endpoint": "rtsp://169.254.169.254/live"},
            ).status_code
            == 400
        )
        assert len(calls) == 2
    assert json.loads(host_path.read_text()) == host
