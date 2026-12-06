"""Browser-only opt-in budget keeps a bounded session from restarting at120s."""

import json
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from test_browser_worker_control import _configure, _mod, _op, _payload, _StubProcess


@pytest.mark.anyio
async def test_browser_session_budget_preserves_owner_after_original_two_minutes(tmp_path):
    mod = _mod()
    path, doc, env = _configure(tmp_path, browser_ports=[62041])
    doc["browserWorkerGenerationMaxLifetimeSeconds"] = 28800
    path.write_text(json.dumps(doc))
    profile = _op().load_operator_profile(path)
    host = mod.HostManifest.model_validate_json(profile.host_manifest.read_text())
    now = [datetime.now(UTC)]
    children = []

    async def launch(*_args, **_kwargs):
        process = _StubProcess()
        children.append(process)
        return process

    manager = mod.BrowserWorkerHostManager(
        profile=profile,
        host=host,
        environ=env,
        launcher=launch,
        clock=lambda: now[0],
        stop_timeout_seconds=0.01,
        kill_timeout_seconds=0.01,
    )
    camera, generation = str(uuid4()), str(uuid4())
    payload = _payload(
        site_id=doc["siteId"],
        camera_id=camera,
        generation_id=generation,
        # Backend requests three minutes below the host ceiling; DB may be ahead.
        expires_at=now[0] + timedelta(hours=8, minutes=-3, seconds=2),
    )
    request = mod.BrowserWorkerStartRequest.model_validate(payload)
    try:
        oversized = mod.BrowserWorkerStartRequest.model_validate(
            _payload(
                site_id=doc["siteId"],
                camera_id=camera,
                generation_id=str(uuid4()),
                expires_at=now[0] + timedelta(hours=8, seconds=1),
            )
        )
        with pytest.raises(mod.BrowserWorkerError):
            await manager.start(
                doc["siteId"], camera, oversized.generation.worker_generation_id, oversized
            )
        assert not children
        await manager.start(doc["siteId"], camera, generation, request)
        now[0] += timedelta(seconds=121)
        await manager.start(doc["siteId"], camera, generation, request)
        assert len(children) == 1
        assert children[0].returncode is None
        altered = mod.BrowserWorkerStartRequest.model_validate(
            {**payload, "cameraExternalId": "different-source"}
        )
        with pytest.raises(mod.BrowserWorkerError):
            await manager.start(doc["siteId"], camera, generation, altered)
        await manager.stop(doc["siteId"], camera, generation)
        now[0] += timedelta(minutes=6)
        with pytest.raises(mod.BrowserWorkerError):
            await manager.start(doc["siteId"], camera, generation, request)
        assert len(children) == 1
    finally:
        await manager.close()
    restarted = mod.BrowserWorkerHostManager(
        profile=profile, host=host, environ=env, launcher=launch, clock=lambda: now[0]
    )
    try:
        with pytest.raises(mod.BrowserWorkerError):
            await restarted.start(doc["siteId"], camera, generation, request)
        assert len(children) == 1
    finally:
        await restarted.close()


@pytest.mark.anyio
async def test_default_browser_budget_rejects_session_length_without_opt_in(tmp_path):
    mod = _mod()
    path, doc, env = _configure(tmp_path, browser_ports=[62041])
    profile = _op().load_operator_profile(path)
    host = mod.HostManifest.model_validate_json(profile.host_manifest.read_text())
    now = datetime.now(UTC)
    manager = mod.BrowserWorkerHostManager(
        profile=profile, host=host, environ=env, clock=lambda: now
    )
    camera, generation = str(uuid4()), str(uuid4())
    request = mod.BrowserWorkerStartRequest.model_validate(
        _payload(
            site_id=doc["siteId"],
            camera_id=camera,
            generation_id=generation,
            expires_at=now + timedelta(hours=8),
        )
    )
    try:
        with pytest.raises(mod.BrowserWorkerError):
            await manager.start(doc["siteId"], camera, generation, request)
    finally:
        await manager.close()


@pytest.mark.parametrize("budget", [True, 299, 28801, "28800"])
def test_browser_session_budget_rejects_invalid_operator_budget(tmp_path, budget):
    path, doc, _ = _configure(tmp_path)
    doc["browserWorkerGenerationMaxLifetimeSeconds"] = budget
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        _op().load_operator_profile(path)
