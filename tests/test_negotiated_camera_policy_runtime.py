"""Select camera policy/wire pairs from authenticated, fully validated saved bundles."""

import httpx
import pytest
from test_mask_supplement_runtime import _setup_mixed_v17_v18_manifest

from smartsite_ai.domain.mask_policy_configuration_bundle import MaskCameraPolicyConfigurationBundle
from smartsite_ai.integrations.backend_configuration_client import (
    BackendConfigurationClient,
    BackendConfigurationResponseError,
    ConfigurationBundleResult,
)
from smartsite_ai.runtime.assembly import preflight_manifest
from smartsite_ai.runtime.manifest import CameraRuntimeError, parse_manifest

MASK_PROFILE = "9" * 64


def negotiating_bound(tmp_path):
    bound, v20, v21, *_ = _setup_mixed_v17_v18_manifest(tmp_path)
    document = bound.manifest.model_dump(mode="json", by_alias=True)
    document["maskTrackingProfileSha256"] = MASK_PROFILE
    for camera in document["cameras"]:
        camera["trackedV17"]["wireVersion"] = "1.7.0"
        camera["assignedConfiguration"] = True
    bound.manifest = parse_manifest(document)
    for camera, entry in zip(bound.cameras, bound.manifest.cameras, strict=True):
        camera.entry = entry
    return bound, v20, v21


def test_negotiation_requires_explicit_mask_capability_and_strict_profile_sha(tmp_path):
    bound, *_ = negotiating_bound(tmp_path)
    document = bound.manifest.model_dump(mode="json", by_alias=True)
    for value in ["x" * 64, "", True]:
        with pytest.raises(CameraRuntimeError):
            parse_manifest(document | {"maskTrackingProfileSha256": value})
    with pytest.raises(CameraRuntimeError):
        parse_manifest(
            document | {"maskSupplementModelSpec": None, "maskSupplementModelProfile": None}
        )


@pytest.mark.anyio
async def test_negotiated_client_decodes_both_versions_and_keeps_hash_scope_checks(tmp_path):
    _, v20, v21, *_ = _setup_mixed_v17_v18_manifest(tmp_path)

    async def reply(request):
        bundle = v20 if v20.camera_id in request.url.path else v21
        return httpx.Response(
            200,
            headers={"etag": f'"sha256:{bundle.bundle_sha256}"'},
            content=bundle.model_dump_json(by_alias=True).encode(),
        )

    async with BackendConfigurationClient(
        "https://backend.example",
        "synthetic-service-token",
        policy_v2=True,
        negotiate_policy=True,
        transport=httpx.MockTransport(reply),
    ) as client:
        for bundle in [v20, v21]:
            result = await client.fetch_bundle(
                bundle.camera_id, expected_camera_external_id=bundle.camera_external_id
            )
            assert result.bundle.schema_version == bundle.schema_version
            assert result.bundle.bundle_sha256 == bundle.bundle_sha256
        with pytest.raises(BackendConfigurationResponseError):
            await client.fetch_bundle(v21.camera_id, expected_camera_external_id="WRONG-CAMERA")


@pytest.mark.anyio
async def test_one_host_selects_v17_and_v18_per_camera_without_mutating_parent_template(tmp_path):
    bound, v20, v21 = negotiating_bound(tmp_path)
    bundles = {v20.camera_id: v20, v21.camera_id: v21}
    bindings = []

    class Client:
        def bind_assigned_configuration(self, site_id, credential):
            bindings.append((site_id, credential.camera_id))

        async def fetch_bundle(self, camera_id, *, expected_camera_external_id, **_kwargs):
            bundle = bundles[str(camera_id)]
            assert bundle.camera_external_id == expected_camera_external_id
            return ConfigurationBundleResult(bundle, f'"sha256:{bundle.bundle_sha256}"')

        async def aclose(self):
            pass

    failure, plans = await preflight_manifest(
        bound,
        configuration_client_factory=lambda: None,
        negotiated_policy_client_factory=Client,
        check_only=True,
    )
    assert failure is None
    assert len(plans) == 2
    assert [plan.bound.entry.tracked_v17.wire_version for plan in plans] == ["1.7.0", "1.8.0"]
    assert (
        plans[0].bound.entry.tracked_v17.profile_sha256
        == bound.cameras[0].entry.tracked_v17.profile_sha256
    )
    assert plans[1].bound.entry.tracked_v17.profile_sha256 == MASK_PROFILE
    assert [camera.entry.tracked_v17.wire_version for camera in bound.cameras] == ["1.7.0", "1.7.0"]
    assert len(bindings) == 2
    assert isinstance(
        await plans[1].store.get_bundle(v21.camera_external_id), MaskCameraPolicyConfigurationBundle
    )
    for plan in plans:
        await plan.configuration_client.aclose()
