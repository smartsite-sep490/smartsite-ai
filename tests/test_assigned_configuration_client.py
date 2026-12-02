from datetime import UTC, datetime, timedelta
from uuid import UUID

import httpx
import pytest

from smartsite_ai.integrations.backend_configuration_client import BackendConfigurationClient
from smartsite_ai.integrations.worker_generation import WorkerGenerationCredential


def credential():
    return WorkerGenerationCredential.model_validate(
        {
            "schemaVersion": "1.0.0",
            "cameraId": "11111111-1111-4111-8111-111111111111",
            "workerGenerationId": "22222222-2222-4222-8222-222222222222",
            "streamSessionId": "33333333-3333-4333-8333-333333333333",
            "secret": "s" * 43,
            "expiresAt": (datetime.now(UTC) + timedelta(minutes=2))
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"),
        }
    )


@pytest.mark.anyio
async def test_assigned_configuration_headers_are_scoped_and_never_in_url_or_repr():
    grant = credential()
    site = UUID("44444444-4444-4444-8444-444444444444")
    calls = []

    def handle(request):
        calls.append(request)
        assert request.headers["x-worker-site-id"] == str(site)
        assert request.headers["x-worker-generation-id"] == grant.worker_generation_id
        assert request.headers["x-worker-stream-session-id"] == grant.stream_session_id
        assert request.headers["x-worker-generation-secret"] == grant.secret.get_secret_value()
        assert grant.secret.get_secret_value() not in str(request.url)
        return httpx.Response(304)

    async with BackendConfigurationClient(
        "https://backend.example",
        "fixture-service-token",
        policy_v2=True,
        transport=httpx.MockTransport(handle),
    ) as client:
        client.bind_assigned_configuration(site, grant)
        assert grant.secret.get_secret_value() not in repr(client)
        await client.fetch_bundle(
            grant.camera_id, expected_camera_external_id="SYNTHETIC", etag='"known"'
        )
        with pytest.raises(ValueError):
            await client.fetch_bundle(
                "55555555-5555-4555-8555-555555555555",
                expected_camera_external_id="OTHER",
                etag='"known"',
            )
    assert len(calls) == 1


def test_assignment_requires_policy_client_and_current_validated_generation():
    grant = credential()
    client = BackendConfigurationClient("https://backend.example", "fixture-service-token")
    with pytest.raises(ValueError):
        client.bind_assigned_configuration(UUID(int=1), grant)
    client = BackendConfigurationClient(
        "https://backend.example", "fixture-service-token", policy_v2=True
    )
    expired = grant.model_copy(update={"expires_at": "2020-01-01T00:00:00.000Z"})
    with pytest.raises(RuntimeError):
        client.bind_assigned_configuration(UUID(int=1), expired)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "browser,lease",
    [
        (False, None),
        (True, "00000000-0000-4000-8000-000000000032"),
        (True, None),
        (True, "00000000-0000-4000-8000-000000000099"),
    ],
)
async def test_manifest_preflight_binds_assigned_policy_without_model_or_source(
    tmp_path, browser, lease
):
    from test_tracked_runtime_selection import document

    from smartsite_ai.runtime.assembly import close_configuration_clients, preflight_manifest
    from smartsite_ai.runtime.manifest import bind_manifest, parse_manifest

    value, bundle = document(tmp_path)
    value["cameras"][0]["assignedConfiguration"] = True
    if browser:
        value["cameras"][0]["source"] = {"kind": "browser"}
    calls = []

    def respond(request):
        calls.append(request)
        assert request.headers["x-worker-site-id"] == value["cameras"][0]["trackedV17"]["siteId"]
        assert request.headers["x-worker-generation-secret"] == "x" * 43
        return httpx.Response(
            200,
            json=bundle.model_dump(mode="json", by_alias=True),
            headers={"ETag": f'"sha256:{bundle.bundle_sha256}"'},
        )

    def client():
        return BackendConfigurationClient(
            "https://backend.example",
            "fixture-service-token",
            policy_v2=True,
            transport=httpx.MockTransport(respond),
        )

    failed, plans = await preflight_manifest(
        bind_manifest(parse_manifest(value), {}),
        configuration_client_factory=client,
        policy_v2_client_factory=client,
        browser_capture_lease=UUID(lease) if lease else None,
    )
    try:
        if browser and lease != "00000000-0000-4000-8000-000000000032":
            assert failed is not None
            assert not plans
            assert not calls
            return
        assert failed is None
        assert len(plans) == len(calls) == 1
    finally:
        await close_configuration_clients(plans)
