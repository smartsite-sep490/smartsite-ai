"""Site-scoped access to an operator-managed, shared RTSP path."""

import json
from uuid import uuid4

import pytest
from pydantic import SecretStr, ValidationError

from smartsite_ai.runtime.source_control_child import _require_live_source
from smartsite_ai.source_control_models import (
    SourceDraft,
    SourceRejected,
    resolve_physical_resource_id,
)
from smartsite_ai.tools.run_source_control import HostManifest
from smartsite_ai.tools.shared_rtsp import relay_settings

ALIAS = "rtsp://127.0.0.1:18554/ssfan-demo"


def host_for(sites: list[str]) -> HostManifest:
    return HostManifest.model_validate(
        {
            "host_id": "host",
            "label": "test",
            "scopes": [("*", "*")],
            "networks": ["127.0.0.1/32", "192.0.2.0/24"],
            "shared_readers": [
                {
                    "site_id": site,
                    "camera_external_id": f"cam-{i}",
                    "endpoint": ALIAS,
                    "password": uuid4().hex,
                }
                for i, site in enumerate(sites)
            ],
        }
    )


def test_only_authorized_site_camera_pair_can_probe_or_resume() -> None:
    sites = [str(uuid4()) for _ in range(3)]
    host = host_for(sites)
    policy = host.source_policy()
    source = SourceDraft(kind="RTSP", endpoint=SecretStr(ALIAS))
    base = uuid4()
    slots = set()
    for i, site in enumerate(sites):
        scope = (site, f"cam-{i}")
        url = policy.resolve(source, scope)
        _require_live_source(url, policy, scope)
        slots.add(resolve_physical_resource_id(url, base))
        for denied in [
            None,
            (site, "foreign"),
            (sites[(i + 1) % 3], scope[1]),
            (str(uuid4()), scope[1]),
        ]:
            with pytest.raises(SourceRejected):
                policy.resolve(source, denied)
            with pytest.raises(SourceRejected):
                _require_live_source(url, policy, denied)
        with pytest.raises(SourceRejected):
            policy.resolve(
                SourceDraft(
                    kind="RTSP",
                    endpoint=SecretStr(ALIAS),
                    username=SecretStr("a"),
                    password=SecretStr("b"),
                ),
                scope,
            )
        with pytest.raises(SourceRejected):
            policy.resolve(SourceDraft(kind="RTSP", endpoint=SecretStr(ALIAS + "?extra")), scope)
    assert len(slots) == 3
    assert resolve_physical_resource_id(
        "rtsp://192.0.2.1/stream1", base
    ) == resolve_physical_resource_id("rtsp://192.0.2.1/stream2", base)


def test_single_on_demand_path_read_only_and_no_plaintext_credentials() -> None:
    host = host_for([str(uuid4()) for _ in range(3)])
    config = relay_settings(host, ALIAS)
    assert config["rtspAddress"] == "127.0.0.1:18554"
    assert list(config["paths"]) == ["ssfan-demo"]
    assert config["paths"]["ssfan-demo"]["sourceOnDemand"]
    for reader, user in zip(host.shared_readers, config["authInternalUsers"], strict=True):
        assert reader.password.get_secret_value() not in json.dumps(config)
        assert user["user"] == reader.user
        assert user["permissions"] == [{"action": "read", "path": "ssfan-demo"}]
        assert user["ips"] == ["127.0.0.1"]
    with pytest.raises(ValueError):
        relay_settings(host, ALIAS + "-unknown")
    with pytest.raises(ValidationError):
        host_for([host.shared_readers[0].site_id] * 2)


def test_host_refuses_parallel_direct_camera_and_releases_after_failure(tmp_path, monkeypatch):
    from pathlib import Path
    from uuid import UUID

    from test_source_operator import _operator_bundle

    from smartsite_ai.ingestion.configuration_process_lease import ConfigurationProcessLease
    from smartsite_ai.tools import shared_rtsp

    profile, doc, _env = _operator_bundle(tmp_path)
    capture = json.loads(Path(doc["captureManifest"]).read_text())
    camera = "rtsp://192.0.2.10:554/stream1"
    source_id = resolve_physical_resource_id(
        "rtsp://192.0.2.10/stream2", UUID(capture["resourceId"])
    )
    other = ConfigurationProcessLease(Path(capture["lockDirectory"]), source_id)
    calls = []

    def run(*args):
        calls.append(1)
        with pytest.raises(RuntimeError):
            other.acquire()
        raise OSError("simulated shutdown")

    monkeypatch.setattr(shared_rtsp, "run_relay", run)
    other.acquire()
    try:
        with pytest.raises(RuntimeError):
            shared_rtsp.serve_profile(tmp_path, profile, ALIAS, camera)
        assert not calls
    finally:
        other.release()
    with pytest.raises(OSError):
        shared_rtsp.serve_profile(tmp_path, profile, ALIAS, camera)
    assert calls == [1]
    other.acquire()
    other.release()


@pytest.mark.parametrize("conflict", ["password", "port", "scope"])
def test_shared_reader_conflicts_rejected_before_operator_start(conflict: str) -> None:
    host = host_for([str(uuid4()) for _ in range(2)])
    doc = host.model_dump()
    first, second = doc["shared_readers"]
    if conflict == "password":
        second["password"] = first["password"]
    elif conflict == "port":
        second["endpoint"] = ALIAS + "-other"
    else:
        doc["scopes"] = [(first["site_id"], first["camera_external_id"])]
    with pytest.raises(ValidationError) as exc:
        HostManifest.model_validate(doc)
    assert first["password"].get_secret_value() not in str(exc.value)


def test_auto_share_three_sites_with_same_credentials_and_separate_leases():
    from urllib.parse import urlsplit

    import httpx

    from smartsite_ai.source_control_models import AutomaticRelay
    from smartsite_ai.tools.shared_rtsp import relay_auth

    sites = [str(uuid4()) for _ in range(3)]
    origin = "rtsp://operator:p%40ss@192.0.2.9/stream1"
    relay = AutomaticRelay.create(ALIAS, origin)
    doc = host_for(sites[:2]).model_dump()
    doc["automatic_relays"] = [relay]
    host = HostManifest.model_validate(doc)
    policy = host.source_policy()
    draft = SourceDraft(
        kind="RTSP",
        endpoint=SecretStr("rtsp://192.0.2.9:554/stream1"),
        username=SecretStr("operator"),
        password=SecretStr("p@ss"),
    )
    scopes = [(site, f"cam-{i}") for i, site in enumerate(sites)]
    urls = [policy.resolve(draft, scope) for scope in scopes]
    base = uuid4()
    assert len({resolve_physical_resource_id(u, base) for u in urls}) == 3
    assert urls[:2] == [r.source() for r in host.shared_readers]
    assert policy.resolve(draft, scopes[2]) == urls[2]
    config = relay_settings(host, ALIAS)
    with relay_auth(host, ALIAS, origin, config), httpx.Client(trust_env=False) as client:
        for scope, url in zip(scopes, urls, strict=True):
            assert "192.0.2.9" not in url
            _require_live_source(url, policy, scope)
            with pytest.raises(SourceRejected):
                _require_live_source(url, policy, (scope[0], "another"))
            parsed = urlsplit(url)
            payload = dict(
                user=parsed.username,
                password=parsed.password,
                protocol="rtsp",
                ip="127.0.0.1",
                action="read",
                path="ssfan-demo",
            )
            assert client.post(config["authHTTPAddress"], json=payload).is_success
            for change in [
                dict(password="bad"),
                dict(path="other"),
                dict(action="publish"),
                dict(ip="192.0.2.9"),
            ]:
                assert not client.post(config["authHTTPAddress"], json=payload | change).is_success
    with pytest.raises(ValueError), relay_auth(host, ALIAS, origin + "2", config):
        pytest.fail()
    for change in [
        dict(password=SecretStr("wrong")),
        dict(endpoint=SecretStr("rtsp://192.0.2.9/stream2")),
    ]:
        with pytest.raises(SourceRejected):
            policy.resolve(draft.model_copy(update=change), scopes[2])
    with pytest.raises(SourceRejected):
        policy.resolve(draft)
    limited = HostManifest.model_validate(doc | {"scopes": scopes[:2]})
    with pytest.raises(SourceRejected):
        limited.source_policy().resolve(draft, scopes[2])
    with pytest.raises(SourceRejected):
        _require_live_source(urls[2], limited.source_policy(), scopes[2])
