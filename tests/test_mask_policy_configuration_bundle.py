from __future__ import annotations

import copy
import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from smartsite_ai.core.canonical_hash import compute_canonical_payload_hash
from smartsite_ai.domain.configuration_bundle import PPE_ITEMS, CameraConfigurationBundle
from smartsite_ai.domain.policy_configuration_bundle import CameraPolicyConfigurationBundle

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS_DIR = ROOT / "contracts"
SIX_PPE_ITEMS = ("HARD_HAT", "SAFETY_VEST", "GLOVES", "BOOTS", "GOGGLES", "MASK")


def v21_content() -> dict[str, Any]:
    return json.loads(
        (CONTRACTS_DIR / "schemas/v2.1/examples/mask-policy-configuration-bundle.json").read_text(
            encoding="utf-8"
        )
    )


def v21_body(value: dict[str, Any] | None = None) -> dict[str, Any]:
    raw = v21_content() if value is None else value
    return {key: item for key, item in raw.items() if key != "bundleSha256"}


def packet(body: dict[str, Any]) -> bytes:
    return json.dumps(
        {**body, "bundleSha256": compute_canonical_payload_hash(body)},
        separators=(",", ":"),
    ).encode("utf-8")


@pytest.fixture
def mask_module():
    name = "smartsite_ai.domain.mask_policy_configuration_bundle"
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name:
            raise
        pytest.fail("The v2.1 Mask policy bundle decoder is not implemented")


def test_decodes_canonical_v2_1_example_without_rewriting_content_or_hash(mask_module) -> None:
    example_path = CONTRACTS_DIR / "schemas/v2.1/examples/mask-policy-configuration-bundle.json"
    hashes = json.loads(
        (CONTRACTS_DIR / "schemas/v1.8/examples/mask-contract-hashes.json").read_text(
            encoding="utf-8"
        )
    )
    raw_bytes = example_path.read_bytes()
    expected_body = v21_body()

    bundle_cls = mask_module.MaskCameraPolicyConfigurationBundle
    decoded = bundle_cls.from_wire_bytes(raw_bytes)
    parsed = mask_module.parse_mask_camera_policy_configuration_bundle(raw_bytes)

    assert decoded == parsed
    assert decoded.schema_version == "2.1.0"
    assert (
        decoded.bundle_sha256
        == hashes["bundleSha256"]
        == "05f703a6aa84ff9c181b66cd41e5aa9445c80db1d18b73a177614b10f42359a9"
    )
    assert (
        decoded.model_dump(mode="json", by_alias=True, exclude={"bundle_sha256"}) == expected_body
    )
    assert decoded.camera_ppe_policy.required_ppe == ("HARD_HAT", "MASK")
    assert decoded.regions[0].ppe_policy.required_ppe == ("GLOVES", "MASK")
    assert decoded.regions[1].ppe_policy.required_ppe == ("GLOVES",)
    assert decoded.regions[2].ppe_policy.mode == "DISABLED"
    assert decoded.regions[2].ppe_policy.reason == "Temporary PPE policy exception"


def test_six_item_vocabulary_and_resolution_including_mask(mask_module) -> None:
    assert PPE_ITEMS == ("HARD_HAT", "SAFETY_VEST", "GLOVES", "BOOTS", "GOGGLES")
    assert mask_module.MASK_POLICY_PPE_ITEMS == SIX_PPE_ITEMS
    assert "MASK" in mask_module.MASK_POLICY_PPE_ITEMS
    assert "FULL_BODY_HARNESS" not in mask_module.MASK_POLICY_PPE_ITEMS
    assert "LANYARD_HOOK" not in mask_module.MASK_POLICY_PPE_ITEMS

    bundle_cls = mask_module.MaskCameraPolicyConfigurationBundle
    example = bundle_cls.from_wire_bytes(packet(v21_body()))

    outside = example.resolve_ppe_policy(())
    assert outside.scope == "CAMERA"
    assert outside.required_ppe == ("HARD_HAT", "MASK")

    r1, r2, r3 = (region.region_id for region in example.regions)
    assert example.resolve_ppe_policy((r1,)).required_ppe == ("GLOVES", "MASK")
    assert example.resolve_ppe_policy((r2,)).required_ppe == ("GLOVES",)
    assert example.resolve_ppe_policy((r3,)).required_ppe == ()
    assert example.resolve_ppe_policy((r1, r2, r3)).required_ppe == ("GLOVES", "MASK")

    all_six = v21_body()
    all_six["cameraPpePolicy"] = {"mode": "EXPLICIT", "requiredPpe": list(SIX_PPE_ITEMS)}
    all_six["regions"][0]["ppePolicy"] = {"mode": "INHERIT"}
    all_six["regions"][1]["ppePolicy"] = {
        "mode": "EXPLICIT",
        "requiredPpe": list(reversed(SIX_PPE_ITEMS)),
    }
    parsed_six = bundle_cls.from_wire_bytes(packet(all_six))
    assert parsed_six.camera_ppe_policy.required_ppe == SIX_PPE_ITEMS
    assert parsed_six.regions[1].ppe_policy.required_ppe == tuple(reversed(SIX_PPE_ITEMS))
    assert parsed_six.resolve_ppe_policy((r1,)).required_ppe == tuple(sorted(SIX_PPE_ITEMS))

    no_regions = {**v21_body(), "regions": []}
    assert bundle_cls.from_wire_bytes(packet(no_regions)).regions == ()
    assert parsed_six.to_region_configuration().schema_version == "1.0.0"


def test_excludes_harness_hook_and_invalid_policies(mask_module) -> None:
    bundle_cls = mask_module.MaskCameraPolicyConfigurationBundle
    for invalid_policy in (
        {"mode": "EXPLICIT", "requiredPpe": ["FULL_BODY_HARNESS"]},
        {"mode": "EXPLICIT", "requiredPpe": ["LANYARD_HOOK"]},
        {"mode": "EXPLICIT", "requiredPpe": ["MASK", "FULL_BODY_HARNESS"]},
        {"mode": "EXPLICIT", "requiredPpe": ["UNKNOWN_PPE"]},
        {"mode": "EXPLICIT", "requiredPpe": ["MASK", "MASK"]},
        {"mode": "EXPLICIT", "requiredPpe": [*SIX_PPE_ITEMS, "MASK"]},
        {"mode": "EXPLICIT", "requiredPpe": []},
        {"mode": "DISABLED", "reason": "   "},
        {"mode": "DISABLED", "reason": chr(0xFEFF)},
        {"mode": "DISABLED", "reason": "line1\nline2"},
        {"mode": "DISABLED", "reason": "😀" * 251},
    ):
        with pytest.raises(ValueError):
            bundle_cls.from_wire_bytes(packet({**v21_body(), "cameraPpePolicy": invalid_policy}))
        region_mutated = copy.deepcopy(v21_body())
        region_mutated["regions"][0]["ppePolicy"] = invalid_policy
        with pytest.raises(ValueError):
            bundle_cls.from_wire_bytes(packet(region_mutated))

    with pytest.raises(ValueError):
        bundle_cls.from_wire_bytes(packet({**v21_body(), "cameraPpePolicy": {"mode": "INHERIT"}}))


def test_rejects_incompatible_versions_tampered_hashes_and_malformed_wire(mask_module) -> None:
    bundle_cls = mask_module.MaskCameraPolicyConfigurationBundle

    for bad_version in ("2.0.0", "1.0.0", "1.8.0", "2.2.0", 2.1, None):
        with pytest.raises(ValueError):
            bundle_cls.from_wire_bytes(packet({**v21_body(), "schemaVersion": bad_version}))

    missing_version = v21_body()
    missing_version.pop("schemaVersion")
    with pytest.raises(ValueError):
        bundle_cls.from_wire_bytes(packet(missing_version))

    signed = json.loads(packet(v21_body()))
    tampered_camera = copy.deepcopy(signed)
    tampered_camera["cameraPpePolicy"] = {"mode": "DISABLED", "reason": "Tampered"}
    with pytest.raises(ValueError):
        bundle_cls.from_wire_bytes(json.dumps(tampered_camera).encode("utf-8"))

    for extra in ({"actorId": "invented"}, {"workerId": "invented"}):
        with pytest.raises(ValueError):
            bundle_cls.from_wire_bytes(packet({**v21_body(), **extra}))
        region_extra = copy.deepcopy(v21_body())
        region_extra["regions"][0].update(extra)
        with pytest.raises(ValueError):
            bundle_cls.from_wire_bytes(packet(region_extra))

    for field, bad_value in (
        ("configurationVersion", True),
        ("configurationVersion", 0),
        ("viewRevision", 1.5),
        ("cameraId", "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeee1".upper()),
        ("issuedAt", "2026-02-30T00:00:00.000Z"),
    ):
        with pytest.raises(ValueError):
            bundle_cls.from_wire_bytes(packet({**v21_body(), field: bad_value}))

    duplicate_key = packet(v21_body()).replace(
        b'"configurationVersion":4', b'"configurationVersion":4,"configurationVersion":4'
    )
    for bad_wire in (b"\xff", b"{", b"null", b"[]", b" " * 262_145, duplicate_key):
        with pytest.raises(ValueError):
            bundle_cls.from_wire_bytes(bad_wire)
        with pytest.raises(ValueError):
            mask_module.parse_mask_camera_policy_configuration_bundle(bad_wire)

    with pytest.raises(TypeError):
        bundle_cls.from_wire_bytes("{}")

    dup_region = copy.deepcopy(v21_body())
    dup_region["regions"][1]["regionId"] = dup_region["regions"][0]["regionId"]
    with pytest.raises(ValueError):
        bundle_cls.from_wire_bytes(packet(dup_region))

    crossed_poly = copy.deepcopy(v21_body())
    crossed_poly["regions"][0]["polygon"]["coordinates"] = [[0, 0], [1, 1], [0, 1], [1, 0]]
    with pytest.raises(ValueError):
        bundle_cls.from_wire_bytes(packet(crossed_poly))

    valid_bundle = bundle_cls.from_wire_bytes(packet(v21_body()))
    known = valid_bundle.regions[0].region_id
    for bad_selection in (
        ("unknown",),
        (known, known),
        (None,),
        known,
        tuple("x" for _ in range(65)),
    ):
        with pytest.raises(ValueError):
            valid_bundle.resolve_ppe_policy(bad_selection)


def test_preserves_legacy_v2_and_v1_decoders_and_import_boundary(mask_module) -> None:
    v2_example = (
        CONTRACTS_DIR / "schemas/v2/examples/camera-policy-configuration-bundle.json"
    ).read_bytes()
    v2_decoded = CameraPolicyConfigurationBundle.from_wire_bytes(v2_example)
    assert v2_decoded.schema_version == "2.0.0"

    v21_raw = (
        CONTRACTS_DIR / "schemas/v2.1/examples/mask-policy-configuration-bundle.json"
    ).read_bytes()
    with pytest.raises(ValueError):
        CameraPolicyConfigurationBundle.from_wire_bytes(v21_raw)
    with pytest.raises(ValueError):
        CameraConfigurationBundle.from_wire_bytes(v21_raw)
    with pytest.raises(ValueError):
        mask_module.MaskCameraPolicyConfigurationBundle.from_wire_bytes(v2_example)

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; "
            "sys.path.insert(0, str(Path.cwd() / 'src')); "
            "import smartsite_ai.domain.mask_policy_configuration_bundle as module; "
            "assert Path(module.__file__).is_relative_to(Path.cwd() / 'src'); "
            "assert not {'torch', 'cv2', 'ultralytics', 'fastapi'}.intersection(sys.modules)",
        ],
        cwd=ROOT,
        capture_output=True,
        check=True,
        timeout=10,
    )
