"""Local lease renewal checks. No live source, GPU, or backend required."""

import asyncio
import json
import os
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from test_opencv_source import FakeCapture, FakeCv2, make_bgr_frame, make_config
from test_source_operator import _valid_child_generation
from test_source_resume import OLD, SCOPE, request
from test_source_runtime_status import process_driver

from smartsite_ai.runtime.media_host import RenewalPreview
from smartsite_ai.runtime.warm_renewal import WarmResources, next_binding
from smartsite_ai.source_activation import SourceActivationError
from smartsite_ai.source_resume_models import ResumeManifest, ResumePrepare


def current():
    req = request()
    return ResumeManifest(generationBinding=req.generationBinding, configuration=req.configuration)


def renewed():
    return _valid_child_generation(
        worker_generation_id=str(uuid4()), stream_session_id=str(uuid4())
    )


@pytest.mark.parametrize(
    "bad", ["workerGenerationId", "streamSessionId", "expiresAt", "cameraId", "secret"]
)
def test_rejects_stale_partial_or_retargeted_credential(bad):
    generation = renewed()
    generation[bad] = OLD.get(bad, "bad") if bad.endswith("Id") else "invalid"
    with pytest.raises((ValueError, RuntimeError)):
        next_binding(current(), json.dumps(generation).encode())


@pytest.mark.anyio
async def test_renewal_reuses_native_capture_but_restarts_sequence(monkeypatch):
    frames = [make_bgr_frame(64, 64) for _ in range(20)]
    native = FakeCapture(frames=frames)
    cv = FakeCv2(lambda _: native)
    warm = WarmResources()
    config = make_config().model_copy(update={"is_live": True})
    source = warm.source(config)
    monkeypatch.setattr(source, "_load_cv2", lambda: cv)
    await source.connect()
    first = await source.read_frame()
    source.draining = True
    await source.close()
    assert native.release_calls == 0
    assert warm.source(config) is source
    await source.connect()
    second = await source.read_frame()
    assert first and second and first.session_id != second.session_id
    assert first.sequence_number == second.sequence_number == 0
    assert len(cv.video_capture_inputs) == 1
    with pytest.raises(ValueError):
        warm.source(make_config("rtsp://other.local/live"))
    await warm.release()
    assert native.release_calls == 1


@pytest.mark.anyio
async def test_private_handoff_requires_drain_then_new_binding(tmp_path):
    driver = process_driver(tmp_path)
    driver._warm_renewal = True
    previous = current()
    driver._active_manifest = previous
    driver._owned_generation = OLD
    driver._current_source = "rtsp://camera.local/live"

    class Pipe:
        returncode = None

        def __init__(self):
            self.stdin = self
            self.stdout = asyncio.StreamReader()
            self.writes = []

        def write(self, data):
            self.writes.append(data)

        async def drain(self):
            pass

    pipe = Pipe()
    driver.process = pipe
    req = ResumePrepare.model_validate(
        {**request().model_dump(), "purpose": "LEASE_RENEWAL", "expectedRuntimeState": "RUNNING"}
    )
    preparing = asyncio.create_task(driver.prepare_renewal(SCOPE, req))
    await asyncio.sleep(0)
    assert not preparing.done() and pipe.writes == [b"prepare\n"]
    pipe.stdout.feed_data(b"drained\n")
    await preparing
    assert driver._owned_generation is None
    assert driver.owns_prepared_renewal(SCOPE, driver._current_source, req)
    assert not driver.owns_prepared_renewal(SCOPE, "rtsp://other.local/live", req)
    generation = renewed()
    manifest = next_binding(previous, json.dumps(generation).encode())
    with pytest.raises(SourceActivationError):
        await driver._start(SCOPE, "rtsp://different.local/live", generation, manifest)
    await driver._start(SCOPE, driver._current_source, generation, manifest)
    assert driver.process is pipe and json.loads(pipe.writes[-1]) == generation
    assert driver._owned_generation == generation


@pytest.mark.anyio
async def test_pending_preview_never_returns_retired_camera():
    preview = RenewalPreview()
    preview._authorization = b"Bearer synthetic"
    transport = httpx.ASGITransport(app=preview)
    async with httpx.AsyncClient(transport=transport, base_url="http://local") as c:
        assert (await c.get("/")).status_code == 401
        waiting = asyncio.create_task(c.get("/", headers={"Authorization": "Bearer synthetic"}))
        await asyncio.sleep(0)
        assert not waiting.done()
        app = FastAPI()

        @app.get("/")
        async def latest():
            return {"generation": "new"}

        preview.app = app
        preview.ready.set()
        assert (await waiting).json() == {"generation": "new"}
        await preview.close()
        assert (await c.get("/", headers={"Authorization": "Bearer synthetic"})).status_code == 503


@pytest.mark.anyio
async def test_video_does_not_wait_for_analysis_during_renewal():
    preview = RenewalPreview()
    preview._authorization = b"Bearer synthetic"
    app = FastAPI()

    @app.get("/v1/realtime/configuration-image")
    async def configuration():
        return {"generation": "current"}

    preview.app = app
    preview.ready.set()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=preview),
        base_url="http://local",
        headers={"Authorization": "Bearer synthetic"},
    ) as client:
        pending = asyncio.create_task(client.get("/v1/realtime/preview/latest"))
        await asyncio.sleep(0)
        image = await client.get("/v1/realtime/configuration-image")
        assert image.json() == {"generation": "current"}
        assert not pending.done()
        await preview.close()
        assert (await pending).status_code == 503


@pytest.mark.anyio
async def test_warm_renewal_rejects_manifest_change_and_releases_once():
    resources = WarmResources()
    resources.check_manifest(b"first")
    resources.check_manifest(b"first")
    with pytest.raises(ValueError):
        resources.check_manifest(b"changed")

    close = AsyncMock()
    resources.release_model = close
    await resources.release()
    close.assert_awaited_once()


@pytest.mark.anyio
@pytest.mark.parametrize("abandon", [False, True])
async def test_handoff_ack_follows_drain_and_stopping_releases_retained_resources(
    monkeypatch, abandon
):
    from smartsite_ai.runtime import warm_renewal as channel

    commands = asyncio.Queue()
    ready = asyncio.Event()
    drained = asyncio.Event()
    acknowledged = asyncio.Event()
    release = AsyncMock()
    seen = []

    def ack(fd, data):
        assert drained.is_set()
        assert fd == 1 and data == b"drained\n"
        acknowledged.set()
        return len(data)

    monkeypatch.setattr(channel, "_read_packet", commands.get)
    monkeypatch.setattr(channel.os, "write", ack)
    key = "SMARTSITE_AI_SOURCE_RUNTIME_GENERATION"
    monkeypatch.setenv(key, json.dumps(OLD))
    monkeypatch.setenv(
        "SMARTSITE_AI_SOURCE_RUNTIME_EXPECTED_CONFIGURATION", current().model_dump_json()
    )

    async def run(resources):
        seen.append((resources, json.loads(os.environ[key])["workerGenerationId"]))
        resources.release_model = release
        resources.source(make_config())
        if len(seen) == 2:
            return 0
        ready.set()
        try:
            await asyncio.Future()
        finally:
            await asyncio.sleep(0)
            drained.set()

    worker = asyncio.create_task(channel.run_renewable(current(), run))
    try:
        await asyncio.wait_for(ready.wait(), 2)
        commands.put_nowait(b"prepare")
        await asyncio.wait_for(acknowledged.wait(), 2)
        assert not worker.done() and len(seen) == 1
        release.assert_not_awaited()
        if not abandon:
            replacement = renewed()
            commands.put_nowait(json.dumps(replacement).encode())
            assert await asyncio.wait_for(worker, 2) == 0
            assert seen[1] == (seen[0][0], replacement["workerGenerationId"])
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
    release.assert_awaited_once()
