"""Focused TDD unit tests for safe browser worker exit/stop lifecycle diagnostics."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from test_browser_worker_control import (
    _configure,
    _mod,
    _op,
    _payload,
    _StubProcess,
)
from test_source_operator import CONTROL_TOKEN, PREVIEW_TOKEN

LOGGER_NAME = "smartsite_ai.browser_worker_control"
WHITELIST_KEYS = frozenset(
    {"event", "timestamp", "cameraId", "generationId", "trigger", "returncode"}
)
_ISO_UTC_MS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")
_STDLIB_RECORD_KEYS = frozenset(logging.makeLogRecord({}).__dict__.keys()) | {
    "message",
    "asctime",
    "taskName",
}


class _DelayedExitProcess(_StubProcess):
    """Stub process that stays alive after terminate() until explicitly released."""

    def __init__(self, *, exit_code_on_release: int = 0) -> None:
        super().__init__()
        self._exit_code_on_release = exit_code_on_release
        self.terminate_called = asyncio.Event()

    def terminate(self) -> None:
        self.terminated += 1
        self.terminate_called.set()

    def release(self) -> None:
        if self.returncode is None:
            self.returncode = self._exit_code_on_release
        self._done.set()


class _LateExitOnSecondReadProcess(_StubProcess):
    """Returns None until armed, then None once (_reap_dead_locked) and numeric code next."""

    def __init__(self, code: int) -> None:
        super().__init__()
        self._armed = False
        self._reads = 0
        self._late_code = code

    def arm(self) -> None:
        self._armed = True
        self._reads = 0

    @property  # type: ignore[override]
    def returncode(self) -> int | None:
        if not self._armed:
            return None
        self._reads += 1
        if self._reads <= 1:
            return None
        return self._late_code

    @returncode.setter
    def returncode(self, _value: int | None) -> None:
        pass


def _make_manager(
    tmp_path: Path,
    *,
    launcher: Any,
    clock: Any = None,
    browser_ports: list[int] | None = None,
    extra_env: dict[str, str] | None = None,
):
    mod = _mod()
    op = _op()
    profile_path, doc, env = _configure(
        tmp_path,
        browser_ports=browser_ports or [62041, 62042],
        extra_env=extra_env,
    )
    profile = op.load_operator_profile(profile_path)
    host = mod.HostManifest.model_validate_json(profile.host_manifest.read_text(encoding="utf-8"))
    manager = mod.BrowserWorkerHostManager(
        profile=profile,
        host=host,
        environ=env,
        launcher=launcher,
        clock=clock,
        stop_timeout_seconds=0.2,
        kill_timeout_seconds=0.1,
    )
    return mod, manager, str(doc["siteId"])


def _start_request(mod: Any, **kwargs: Any) -> Any:
    return mod.BrowserWorkerStartRequest.model_validate(_payload(**kwargs))


def _lifecycle_events(caplog: pytest.LogCaptureFixture) -> list[tuple[logging.LogRecord, dict]]:
    entries: list[tuple[logging.LogRecord, dict]] = []
    for record in caplog.records:
        if record.name != LOGGER_NAME:
            continue
        parsed = json.loads(record.getMessage())
        assert isinstance(parsed, dict)
        entries.append((record, parsed))
    return entries


def _assert_whitelisted_event(
    record: logging.LogRecord,
    payload: dict[str, Any],
    *,
    event: str,
    camera_id: str,
    generation_id: str,
    trigger: str,
    returncode: int | None,
    forbidden: tuple[str, ...] = (),
) -> None:
    assert record.levelno == logging.WARNING
    assert set(payload.keys()) == WHITELIST_KEYS
    assert payload["event"] == event
    assert payload["cameraId"] == camera_id
    assert payload["generationId"] == generation_id
    assert payload["trigger"] == trigger
    if returncode is None:
        assert payload["returncode"] is None
    else:
        assert type(payload["returncode"]) is int
        assert payload["returncode"] == returncode
    assert isinstance(payload["timestamp"], str)
    assert _ISO_UTC_MS_RE.fullmatch(payload["timestamp"]) is not None

    # Extra fields on LogRecord must match the exact 6-key whitelist (no hidden extras).
    custom_record_keys = set(record.__dict__.keys()) - _STDLIB_RECORD_KEYS
    assert custom_record_keys == WHITELIST_KEYS
    for key, value in payload.items():
        assert getattr(record, key) == value

    # Strict non-leakage check across message, args, and full LogRecord dict.
    serialized_parts = (record.getMessage(), repr(record.args), repr(record.__dict__))
    for secret in forbidden:
        for text in serialized_parts:
            assert secret not in text


@pytest.mark.anyio
async def test_reap_dead_logs_child_exit_once_including_uncertain_tombstone_failure(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)
    t0 = datetime(2026, 12, 8, 11, 5, 0, 123000, tzinfo=UTC)
    procs: list[_StubProcess] = []

    async def launch(*_args, **_kwargs) -> _StubProcess:
        proc = _StubProcess()
        procs.append(proc)
        return proc

    mod, mgr, site_id = _make_manager(
        tmp_path / "clean-reap",
        launcher=launch,
        clock=lambda: t0,
    )
    cam1, gen1 = str(uuid4()), str(uuid4())
    try:
        await mgr.start(
            site_id,
            cam1,
            gen1,
            _start_request(
                mod,
                site_id=site_id,
                camera_id=cam1,
                generation_id=gen1,
                expires_at=t0 + timedelta(seconds=120),
            ),
        )
        # Child exits before manager stop; simulate exit observed by _reap_dead_locked first.
        procs[0].returncode = 42
        reply = await mgr.status(site_id, cam1, gen1)
        assert reply.state == "STOPPED"

        events = _lifecycle_events(caplog)
        assert len(events) == 1
        rec, payload = events[0]
        _assert_whitelisted_event(
            rec,
            payload,
            event="browser_worker_reaped_dead",
            camera_id=cam1,
            generation_id=gen1,
            trigger="reap_dead",
            returncode=42,
        )
        assert payload["timestamp"] == "2026-12-08T11:05:00.123Z"

        # Repeated status calls and resolving proc._done must NOT emit duplicate records.
        procs[0].finish(42)
        await asyncio.sleep(0.02)
        assert (await mgr.status(site_id, cam1, gen1)).state == "STOPPED"
        assert len(_lifecycle_events(caplog)) == 1
    finally:
        await mgr.close()

    # Reap-once even when tombstone persistence fails and slot becomes uncertain.
    caplog.clear()
    procs2: list[_StubProcess] = []

    async def launch2(*_args, **_kwargs) -> _StubProcess:
        proc = _StubProcess()
        procs2.append(proc)
        return proc

    mod2, mgr2, site2 = _make_manager(
        tmp_path / "uncertain-reap",
        launcher=launch2,
        clock=lambda: t0,
    )
    cam2, gen2 = str(uuid4()), str(uuid4())
    await mgr2.start(
        site2,
        cam2,
        gen2,
        _start_request(
            mod2,
            site_id=site2,
            camera_id=cam2,
            generation_id=gen2,
            expires_at=t0 + timedelta(seconds=120),
        ),
    )

    def fail_tombstone(_tombstones: Any) -> None:
        raise mod2.BrowserWorkerError(503, "BROWSER_WORKER_UNCONFIRMED")

    monkeypatch.setattr(mgr2, "_persist_tombstones_locked", fail_tombstone)
    procs2[0].returncode = 137

    with pytest.raises(mod2.BrowserWorkerError) as exc_info:
        await mgr2.status(site2, cam2, gen2)
    assert exc_info.value.status == 503
    assert len(_lifecycle_events(caplog)) == 1
    rec2, payload2 = _lifecycle_events(caplog)[0]
    _assert_whitelisted_event(
        rec2,
        payload2,
        event="browser_worker_reaped_dead",
        camera_id=cam2,
        generation_id=gen2,
        trigger="reap_dead",
        returncode=137,
    )

    with pytest.raises(mod2.BrowserWorkerError):
        await mgr2.status(site2, cam2, gen2)
    assert len(_lifecycle_events(caplog)) == 1
    with pytest.raises(mod2.BrowserWorkerError):
        await mgr2.close()
    assert len(_lifecycle_events(caplog)) == 1


@pytest.mark.anyio
async def test_watchdog_distinguishes_child_exit_before_stop_from_generation_expiry(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)
    procs: list[_StubProcess] = []

    async def launch(*_args, **_kwargs) -> _StubProcess:
        proc = _StubProcess()
        procs.append(proc)
        return proc

    mod, mgr, site_id = _make_manager(tmp_path / "watchdog", launcher=launch)
    cam1, gen1 = str(uuid4()), str(uuid4())
    cam2, gen2 = str(uuid4()), str(uuid4())
    try:
        # Case 1: spontaneous child exit BEFORE generation expiry.
        await mgr.start(
            site_id,
            cam1,
            gen1,
            _start_request(
                mod,
                site_id=site_id,
                camera_id=cam1,
                generation_id=gen1,
                camera_external_id="cam-exit",
                expires_at=datetime.now(UTC) + timedelta(seconds=120),
            ),
        )
        procs[0].finish(1)
        for _ in range(30):
            if cam1 not in mgr._slots:
                break
            await asyncio.sleep(0.01)
        assert cam1 not in mgr._slots
        assert (await mgr.status(site_id, cam1, gen1)).state == "STOPPED"

        events = _lifecycle_events(caplog)
        assert len(events) == 1
        _assert_whitelisted_event(
            events[0][0],
            events[0][1],
            event="browser_worker_stop_initiated",
            camera_id=cam1,
            generation_id=gen1,
            trigger="watchdog_child_exit",
            returncode=1,
        )

        # Case 2: generation expires while child is still alive -> manager stops child.
        caplog.clear()
        await mgr.start(
            site_id,
            cam2,
            gen2,
            _start_request(
                mod,
                site_id=site_id,
                camera_id=cam2,
                generation_id=gen2,
                camera_external_id="cam-expire",
                expires_at=datetime.now(UTC) + timedelta(milliseconds=80),
            ),
        )
        for _ in range(50):
            if cam2 not in mgr._slots:
                break
            await asyncio.sleep(0.01)
        assert cam2 not in mgr._slots
        assert procs[1].terminated == 1

        events2 = _lifecycle_events(caplog)
        assert len(events2) == 1
        _assert_whitelisted_event(
            events2[0][0],
            events2[0][1],
            event="browser_worker_stop_initiated",
            camera_id=cam2,
            generation_id=gen2,
            trigger="watchdog_generation_expired",
            returncode=None,
        )
    finally:
        await mgr.close()


@pytest.mark.anyio
async def test_explicit_stop_and_concurrent_stop_emit_once_before_child_exit(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)
    delayed = _DelayedExitProcess(exit_code_on_release=0)
    second = _StubProcess()
    queue: list[_StubProcess] = [delayed, second]

    async def launch(*_args, **_kwargs) -> _StubProcess:
        return queue.pop(0)

    mod, mgr, site_id = _make_manager(tmp_path / "explicit", launcher=launch)
    cam1, gen1, gen2 = str(uuid4()), str(uuid4()), str(uuid4())
    try:
        await mgr.start(
            site_id,
            cam1,
            gen1,
            _start_request(
                mod,
                site_id=site_id,
                camera_id=cam1,
                generation_id=gen1,
                expires_at=datetime.now(UTC) + timedelta(seconds=120),
            ),
        )
        stop_task = asyncio.create_task(mgr.stop(site_id, cam1, gen1))
        await asyncio.wait_for(delayed.terminate_called.wait(), timeout=1.0)

        # While gen1 is stopping, concurrent stop() and replacement start(gen2) must NOT re-log.
        stop_dup = asyncio.create_task(mgr.stop(site_id, cam1, gen1))
        start_next = asyncio.create_task(
            mgr.start(
                site_id,
                cam1,
                gen2,
                _start_request(
                    mod,
                    site_id=site_id,
                    camera_id=cam1,
                    generation_id=gen2,
                    expires_at=datetime.now(UTC) + timedelta(seconds=120),
                ),
            )
        )
        await asyncio.sleep(0.02)
        events_mid = _lifecycle_events(caplog)
        assert len(events_mid) == 1
        _assert_whitelisted_event(
            events_mid[0][0],
            events_mid[0][1],
            event="browser_worker_stop_initiated",
            camera_id=cam1,
            generation_id=gen1,
            trigger="explicit_stop",
            returncode=None,
        )

        delayed.release()
        assert (await stop_task).state == "STOPPED"
        assert (await stop_dup).state == "STOPPED"
        assert (await start_next).state == "RUNNING"
        assert len(_lifecycle_events(caplog)) == 1
    finally:
        await mgr.close()

    # Closing manager logs manager_close once for gen2 (alive at close -> returncode=None).
    events_end = _lifecycle_events(caplog)
    assert len(events_end) == 2
    _assert_whitelisted_event(
        events_end[1][0],
        events_end[1][1],
        event="browser_worker_stop_initiated",
        camera_id=cam1,
        generation_id=gen2,
        trigger="manager_close",
        returncode=None,
    )

    # Concurrent close() while explicit stop() is in flight emits only once.
    caplog.clear()
    delayed2 = _DelayedExitProcess(exit_code_on_release=0)

    async def launch_single(*_args, **_kwargs) -> _StubProcess:
        return delayed2

    mod2, mgr2, site2 = _make_manager(tmp_path / "stop-close-race", launcher=launch_single)
    cam_r, gen_r = str(uuid4()), str(uuid4())
    await mgr2.start(
        site2,
        cam_r,
        gen_r,
        _start_request(
            mod2,
            site_id=site2,
            camera_id=cam_r,
            generation_id=gen_r,
            expires_at=datetime.now(UTC) + timedelta(seconds=120),
        ),
    )
    t_stop = asyncio.create_task(mgr2.stop(site2, cam_r, gen_r))
    await asyncio.wait_for(delayed2.terminate_called.wait(), timeout=1.0)
    t_close = asyncio.create_task(mgr2.close())
    await asyncio.sleep(0.02)
    delayed2.release()
    await asyncio.gather(t_stop, t_close)
    events_race = _lifecycle_events(caplog)
    assert len(events_race) == 1
    _assert_whitelisted_event(
        events_race[0][0],
        events_race[0][1],
        event="browser_worker_stop_initiated",
        camera_id=cam_r,
        generation_id=gen_r,
        trigger="explicit_stop",
        returncode=None,
    )


@pytest.mark.anyio
async def test_start_replace_status_and_close_callsite_triggers(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)
    clock_now = [datetime(2026, 12, 8, 12, 0, 0, tzinfo=UTC)]
    late_proc = _LateExitOnSecondReadProcess(code=7)
    queue: list[_StubProcess] = [
        _StubProcess(),
        _StubProcess(),
        late_proc,
        _StubProcess(),
        _StubProcess(),
    ]

    async def launch(*_args, **_kwargs) -> _StubProcess:
        return queue.pop(0)

    mod, mgr, site_id = _make_manager(
        tmp_path / "triggers",
        launcher=launch,
        clock=lambda: clock_now[0],
    )
    cam1, cam2 = str(uuid4()), str(uuid4())
    gen1, gen2, gen3, gen4, gen5 = (str(uuid4()) for _ in range(5))
    try:
        # 1) start() replacing an expired slot -> trigger="start_replace_expired", returncode=None
        await mgr.start(
            site_id,
            cam1,
            gen1,
            _start_request(
                mod,
                site_id=site_id,
                camera_id=cam1,
                generation_id=gen1,
                expires_at=clock_now[0] + timedelta(seconds=120),
            ),
        )
        clock_now[0] = clock_now[0] + timedelta(seconds=121)
        await mgr.start(
            site_id,
            cam1,
            gen2,
            _start_request(
                mod,
                site_id=site_id,
                camera_id=cam1,
                generation_id=gen2,
                expires_at=clock_now[0] + timedelta(seconds=120),
            ),
        )
        events = _lifecycle_events(caplog)
        assert len(events) == 1
        _assert_whitelisted_event(
            events[0][0],
            events[0][1],
            event="browser_worker_stop_initiated",
            camera_id=cam1,
            generation_id=gen1,
            trigger="start_replace_expired",
            returncode=None,
        )

        # 2) status() observing expired slot -> trigger="status_generation_expired", returncode=None
        caplog.clear()
        clock_now[0] = clock_now[0] + timedelta(seconds=121)
        assert (await mgr.status(site_id, cam1, gen2)).state == "STOPPED"
        events = _lifecycle_events(caplog)
        assert len(events) == 1
        _assert_whitelisted_event(
            events[0][0],
            events[0][1],
            event="browser_worker_stop_initiated",
            camera_id=cam1,
            generation_id=gen2,
            trigger="status_generation_expired",
            returncode=None,
        )

        # 3) status() catching child exit after reap -> trigger="status_child_exit", returncode=7
        caplog.clear()
        await mgr.start(
            site_id,
            cam1,
            gen3,
            _start_request(
                mod,
                site_id=site_id,
                camera_id=cam1,
                generation_id=gen3,
                expires_at=clock_now[0] + timedelta(seconds=120),
            ),
        )
        late_proc.arm()
        assert (await mgr.status(site_id, cam1, gen3)).state == "STOPPED"
        events = _lifecycle_events(caplog)
        assert len(events) == 1
        _assert_whitelisted_event(
            events[0][0],
            events[0][1],
            event="browser_worker_stop_initiated",
            camera_id=cam1,
            generation_id=gen3,
            trigger="status_child_exit",
            returncode=7,
        )

        # 4) close() with one alive slot (returncode=None) and one already-dead slot (returncode=9)
        caplog.clear()
        await mgr.start(
            site_id,
            cam1,
            gen4,
            _start_request(
                mod,
                site_id=site_id,
                camera_id=cam1,
                generation_id=gen4,
                camera_external_id="cam-close-alive",
                expires_at=clock_now[0] + timedelta(seconds=120),
            ),
        )
        await mgr.start(
            site_id,
            cam2,
            gen5,
            _start_request(
                mod,
                site_id=site_id,
                camera_id=cam2,
                generation_id=gen5,
                camera_external_id="cam-close-dead",
                expires_at=clock_now[0] + timedelta(seconds=120),
            ),
        )
        mgr._slots[cam2].process.returncode = 9  # type: ignore[misc]
    finally:
        await mgr.close()

    close_events = {p["cameraId"]: (r, p) for r, p in _lifecycle_events(caplog)}
    assert set(close_events.keys()) == {cam1, cam2}
    _assert_whitelisted_event(
        close_events[cam1][0],
        close_events[cam1][1],
        event="browser_worker_stop_initiated",
        camera_id=cam1,
        generation_id=gen4,
        trigger="manager_close",
        returncode=None,
    )
    _assert_whitelisted_event(
        close_events[cam2][0],
        close_events[cam2][1],
        event="browser_worker_stop_initiated",
        camera_id=cam2,
        generation_id=gen5,
        trigger="manager_close",
        returncode=9,
    )


@pytest.mark.anyio
async def test_non_leakage_strict_whitelist_across_both_lifecycle_events(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)
    reader_secret = "R_SENTINEL_SECRET_" + ("x" * 25)
    gen_secret = "G_SENTINEL_SECRET_" + ("y" * 25)
    env_sentinel = "SENTINEL_DEVICE_ENV_999"
    evidence_sentinel = str(tmp_path / "sentinel-evidence-dir")
    url_like_external = "https://sentinel-host.invalid/secret-cam"
    launched_cmds: list[tuple[str, ...]] = []
    procs: list[_StubProcess] = []

    async def launch(*args: str, **_kwargs: Any) -> _StubProcess:
        launched_cmds.append(args)
        proc = _StubProcess()
        procs.append(proc)
        return proc

    mod, mgr, site_id = _make_manager(
        tmp_path / "nonleak",
        launcher=launch,
        extra_env={
            "SMARTSITE_AI_REALTIME_DEVICE": env_sentinel,
            "EVIDENCE_LOCAL_ROOT": evidence_sentinel,
        },
    )
    cam1, cam2 = str(uuid4()), str(uuid4())
    gen1, gen2 = str(uuid4()), str(uuid4())
    try:
        await mgr.start(
            site_id,
            cam1,
            gen1,
            _start_request(
                mod,
                site_id=site_id,
                camera_id=cam1,
                generation_id=gen1,
                camera_external_id=url_like_external,
                reader_secret=reader_secret,
                gen_secret=gen_secret,
                expires_at=datetime.now(UTC) + timedelta(seconds=120),
            ),
        )
        await mgr.start(
            site_id,
            cam2,
            gen2,
            _start_request(
                mod,
                site_id=site_id,
                camera_id=cam2,
                generation_id=gen2,
                camera_external_id="https://sentinel-host.invalid/secret-cam-2",
                reader_secret=reader_secret,
                gen_secret=gen_secret,
                expires_at=datetime.now(UTC) + timedelta(seconds=120),
            ),
        )
        procs[0].returncode = -15
        await mgr.status(site_id, cam1, gen1)
        await mgr.stop(site_id, cam2, gen2)
    finally:
        await mgr.close()

    assert len(launched_cmds) == 2
    forbidden = (
        CONTROL_TOKEN,
        PREVIEW_TOKEN,
        reader_secret,
        gen_secret,
        env_sentinel,
        evidence_sentinel,
        url_like_external,
        "sentinel-host.invalid",
        str(tmp_path),
        "-generation.json",
        "-reader.json",
        "-manifest.json",
        "outbox.sqlite",
        "--manifest",
        "run_camera_runtime",
        site_id,
    )
    events = _lifecycle_events(caplog)
    assert len(events) == 2
    _assert_whitelisted_event(
        events[0][0],
        events[0][1],
        event="browser_worker_reaped_dead",
        camera_id=cam1,
        generation_id=gen1,
        trigger="reap_dead",
        returncode=-15,
        forbidden=forbidden,
    )
    _assert_whitelisted_event(
        events[1][0],
        events[1][1],
        event="browser_worker_stop_initiated",
        camera_id=cam2,
        generation_id=gen2,
        trigger="explicit_stop",
        returncode=None,
        forbidden=forbidden,
    )


@pytest.mark.anyio
async def test_logging_failure_never_interferes_with_reap_explicit_stop_or_expiry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    procs: list[_StubProcess] = []

    async def launch(*_args: Any, **_kwargs: Any) -> _StubProcess:
        proc = _StubProcess()
        procs.append(proc)
        return proc

    mod, mgr, site_id = _make_manager(tmp_path / "noninterference", launcher=launch)

    # 1) Failing logging handler (handle raises directly) must not block reap.
    class _ExplodingHandler(logging.Handler):
        def handle(self, _record: logging.LogRecord) -> bool:
            raise OSError("disk full on stderr")

    logger = logging.getLogger(LOGGER_NAME)
    exploding = _ExplodingHandler()
    logger.addHandler(exploding)
    prev_propagate = logger.propagate
    logger.propagate = False
    try:
        cam1, gen1 = str(uuid4()), str(uuid4())
        await mgr.start(
            site_id,
            cam1,
            gen1,
            _start_request(
                mod,
                site_id=site_id,
                camera_id=cam1,
                generation_id=gen1,
                camera_external_id="cam-reap-fail",
                expires_at=datetime.now(UTC) + timedelta(seconds=120),
            ),
        )
        procs[0].returncode = 13
        assert (await mgr.status(site_id, cam1, gen1)).state == "STOPPED"
        assert cam1 not in mgr._slots

        # 2) Direct _LOGGER.warning raising must not block explicit stop or watchdog expiry.
        def boom(*_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("logger unavailable")

        monkeypatch.setattr(mod._LOGGER, "warning", boom)

        cam2, gen2 = str(uuid4()), str(uuid4())
        await mgr.start(
            site_id,
            cam2,
            gen2,
            _start_request(
                mod,
                site_id=site_id,
                camera_id=cam2,
                generation_id=gen2,
                camera_external_id="cam-stop-fail",
                expires_at=datetime.now(UTC) + timedelta(seconds=120),
            ),
        )
        assert (await mgr.stop(site_id, cam2, gen2)).state == "STOPPED"
        assert procs[1].terminated == 1
        assert cam2 not in mgr._slots

        cam3, gen3 = str(uuid4()), str(uuid4())
        await mgr.start(
            site_id,
            cam3,
            gen3,
            _start_request(
                mod,
                site_id=site_id,
                camera_id=cam3,
                generation_id=gen3,
                camera_external_id="cam-expiry-fail",
                expires_at=datetime.now(UTC) + timedelta(milliseconds=80),
            ),
        )
        for _ in range(50):
            if cam3 not in mgr._slots:
                break
            await asyncio.sleep(0.01)
        assert cam3 not in mgr._slots
        assert procs[2].terminated == 1
        assert (await mgr.status(site_id, cam3, gen3)).state == "STOPPED"
    finally:
        logger.removeHandler(exploding)
        logger.propagate = prev_propagate
        await mgr.close()
