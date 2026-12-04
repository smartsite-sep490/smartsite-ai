"""Managed preview-stage opt-in propagation, without cameras, GPUs, or network."""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import pytest
from test_browser_worker_control import _configure
from test_source_operator import (
    PREVIEW_TOKEN,
    _op,
    _operator_bundle,
    _resume_manifest_json,
    _valid_child_generation,
)

from smartsite_ai.config import Settings

FLAG = "SMARTSITE_AI_PREVIEW_OBJECT_OVERLAY_V2"
FORBIDDEN_CHILD_KEYS = (
    "DATABASE_URL",
    "SMARTSITE_AI_SOURCE_CONTROL_TOKEN",
    "SMARTSITE_AI_SOURCE_REGISTRY_KEY",
)


def _managed_app(tmp_path, monkeypatch, kind, supplied):
    # A supplied mapping must win over both ambient environment and local dotenv.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(FLAG, "false" if supplied == "true" else "true")
    (tmp_path / ".env").write_text(f"{FLAG}=true\n", encoding="utf-8")
    path, doc, env = _configure(
        tmp_path / "bundle",
        browser_ports=[62039],
        enrollment_ports=[62037] if kind == "site" else None,
        extra_env={"DATABASE_URL": "postgresql://fake.invalid/not-used"},
    )
    if supplied is not None:
        env[FLAG] = supplied
    app, owners = _op().build_operator_app(path, env)
    driver = owners.drivers[str(doc["cameraExternalId"])] if kind == "site" else owners
    return app, owners, driver, doc


@pytest.mark.parametrize("kind", ["site", "single-browser"])
@pytest.mark.parametrize("supplied", [None, "false", "true"])
def test_only_explicit_preview_optin_reaches_both_child_environments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, supplied: str | None
):
    app, _owners, driver, _doc = _managed_app(tmp_path, monkeypatch, kind, supplied)
    manager = app.state.browser_workers
    for environment in (driver.environment, manager._child_env):
        assert environment.get(FLAG) == supplied
        for key in FORBIDDEN_CHILD_KEYS:
            assert key not in environment


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["site", "single-browser"])
@pytest.mark.parametrize("supplied", [None, "false", "true"])
async def test_managed_media_v2_gate_uses_supplied_mapping_not_ambient_or_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, supplied: str | None
):
    app, _owners, _driver, _doc = _managed_app(tmp_path, monkeypatch, kind, supplied)
    # No owner exists for this source: enabled V2 must reach the normal 404 scope gate,
    # whereas disabled V2 must stop at query validation without making an upstream request.
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        path = "/v1/realtime/video-stream?cameraExternalId=not-enrolled&metadataVersion="
        headers = {"Authorization": f"Bearer {PREVIEW_TOKEN}"}
        assert (await client.get(path + "1", headers=headers)).status_code == 404
        reply = await client.get(path + "2", headers=headers)
        assert reply.status_code == (404 if supplied == "true" else 400)
        assert (await client.get(path + "2")).status_code == 401


@pytest.mark.parametrize("kind", ["site", "single-browser"])
def test_invalid_preview_optin_fails_before_managed_app_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
):
    with pytest.raises(ValueError):
        _managed_app(tmp_path, monkeypatch, kind, "not-a-boolean")


@pytest.mark.anyio
@pytest.mark.parametrize("supplied", [None, "false", "true"])
async def test_resume_child_receives_explicit_settings_and_restores_ambient_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, supplied: str | None
):
    op = _op()
    profile, doc, env = _operator_bundle(tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(f"{FLAG}=true\n", encoding="utf-8")
    ambient = "false" if supplied == "true" else "true"
    monkeypatch.setenv(FLAG, ambient)
    child_env = {
        key: env[key]
        for key in (
            "SMARTSITE_AI_PREVIEW_SERVICE_TOKEN",
            "SMARTSITE_AI_BACKEND_SERVICE_TOKEN",
            "SMARTSITE_AI_BACKEND_INGESTION_URL",
        )
    }
    child_env.update(
        {
            "SMARTSITE_AI_SOURCE_RUNTIME_SOURCE": "0",
            "SMARTSITE_AI_SOURCE_RUNTIME_GENERATION": json.dumps(_valid_child_generation()),
            "SMARTSITE_AI_SOURCE_RUNTIME_EXPECTED_CONFIGURATION": _resume_manifest_json(
                str(doc["cameraId"])
            ),
        }
    )
    if supplied is not None:
        child_env[FLAG] = supplied
    observed = []

    async def fake_run_manifest(*_args, **kwargs):
        settings = kwargs.get("settings") or Settings(_env_file=None)
        observed.append((settings.preview_object_overlay_v2, os.environ.get(FLAG)))
        return 0

    monkeypatch.setattr(op, "run_manifest", fake_run_manifest)
    assert await op.run_operator_child(profile, child_env) == 0
    assert observed == [(supplied == "true", supplied)]
    assert os.environ.get(FLAG) == ambient
