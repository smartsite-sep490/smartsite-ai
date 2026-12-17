"""Local host failure tests. No camera or network required."""

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from uuid import NAMESPACE_URL, uuid4, uuid5

import pytest
from test_source_runtime_status import OLD, SCOPE, process_driver, request

from smartsite_ai.ingestion.configuration_process_lease import ConfigurationProcessLease
from smartsite_ai.tools.source_host_supervisor import supervise


def test_standalone_cannot_take_over_during_guard_backoff(tmp_path, monkeypatch):
    from test_source_operator import _operator_bundle

    from smartsite_ai.tools import source_host_supervisor as host
    from smartsite_ai.tools import source_operator

    path, _, env = _operator_bundle(tmp_path, profile_overrides={"minimumAvailableMemoryBytes": 1})
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    state = source_operator.load_operator_profile(path).state_directory
    (state / "PAUSE_SUPERVISOR").touch()
    monkeypatch.setattr(host, "os", type("Platform", (), {"name": "nt"}))
    monkeypatch.setattr(sys, "argv", ["host", "--profile", str(path)])

    lease = ConfigurationProcessLease(
        state, uuid5(NAMESPACE_URL, "smartsite-guard:" + str(state).casefold())
    )
    lease.acquire()
    try:
        with pytest.raises(RuntimeError):
            host.main()
    finally:
        lease.release()
    assert host.main() == 0


@pytest.mark.skipif(os.name != "nt", reason="Windows nested job containment")
def test_guard_recovers_lost_supervisor_with_same_epoch_and_no_orphan(tmp_path, monkeypatch):
    import _winapi

    from test_source_operator import _operator_bundle

    from smartsite_ai.tools import source_host_supervisor as host

    profile, _, env = _operator_bundle(
        tmp_path, profile_overrides={"minimumAvailableMemoryBytes": 1}
    )
    marker = tmp_path / "starts"
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1] / "src"))
    monkeypatch.setenv("TEST_MARKER", str(marker))
    monkeypatch.setattr(sys, "argv", ["host", "--profile", str(profile), "--guard-supervisor"])
    jobs = []
    monkeypatch.setattr(host, "contain_operator", lambda: jobs.append("outer"))
    spawn = subprocess.Popen
    script = """
import os, sys, subprocess
from pathlib import Path
from smartsite_ai.tools import source_host_supervisor as host
def start(command, env):
    marker = Path(os.environ['TEST_MARKER'])
    with marker.open('a') as f:
        print(env['SMARTSITE_OPERATOR_EPOCH'], file=f)
    if len(marker.read_text().splitlines()) == 1:
        worker = subprocess.Popen([sys.executable,'-c','import time; time.sleep(25)'])
        print(worker.pid, flush=True)
        sys.stdin.readline()
        os._exit(17)
    return subprocess.Popen([sys.executable,'-c','pass'])
host._spawn_operator = start
host.supervise = lambda launch, *a, **kw: launch()
raise SystemExit(host.main())
"""
    handles = []

    def start_guarded(command, env):
        assert "--guarded" in command
        child = spawn(
            [command[0], "-c", script, *command[3:]],
            env=env,
            stdout=subprocess.PIPE,
            stdin=subprocess.PIPE,
        )
        if not handles:
            pid = int(child.stdout.readline())
            handles.append(_winapi.OpenProcess(0x100000, False, pid))
            child.stdin.close()
        else:
            assert _winapi.WaitForSingleObject(handles[0], 5000) == 0
        return child

    monkeypatch.setattr(host, "_spawn_operator", start_guarded)
    monkeypatch.setattr(
        host,
        "supervise",
        lambda launch, ready, paused, **kw: supervise(
            launch, lambda: True, paused, sleep=lambda _: None, **kw
        ),
    )
    try:
        assert host.main() == 0
        assert jobs == ["outer"]
        first, second = marker.read_text().splitlines()
        assert first == second
    finally:
        for handle in handles:
            _winapi.CloseHandle(handle)


@pytest.mark.parametrize("both_closed", [False, True])
def test_logging_pipe_loss_does_not_stop_recovery_or_bypass_fuse(monkeypatch, capsys, both_closed):
    class DeadPipe:
        def write(self, _data):
            raise BrokenPipeError()

    readiness = iter([False] + [True] * 12)
    results = iter([None, 1, 1, 1, 1, 1, 0])
    delays = []
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", DeadPipe())
        if both_closed:
            patch.setattr(sys, "stderr", DeadPipe())
        status = supervise(
            lambda: next(results),
            lambda: next(readiness),
            lambda: False,
            sleep=delays.append,
            retry_spawn_memory=True,
        )
    assert status == 1
    assert next(results) == 0
    assert delays == [5, 5, 2, 5, 2, 5, 4, 5, 8, 5, 16, 5]
    if not both_closed:
        fallback = capsys.readouterr().err
        assert "HOST_WAITING_FOR_MEMORY" in fallback
        assert "HOST_SPAWN_MEMORY_PRESSURE" in fallback
        assert fallback.count("HOST_EXITED") == 5


@pytest.mark.parametrize("failure", ["encode", "write"])
def test_low_memory_diagnostics_cannot_terminate_supervision(monkeypatch, failure):
    from smartsite_ai.tools import source_host_supervisor as host

    def exhausted(*args, **kwargs):
        raise MemoryError

    readiness = iter([False, True, True])
    sleeps = []
    with monkeypatch.context() as patch:
        if failure == "encode":
            patch.setattr(host.json, "dumps", exhausted)
        else:
            patch.setattr(sys, "stdout", type("Sink", (), {"write": exhausted})())
        assert (
            supervise(lambda: 0, lambda: next(readiness), lambda: False, sleep=sleeps.append) == 0
        )
    assert sleeps == [5, 5]


def test_low_memory_then_crash_backoff_and_clean_exit():
    sleeps = []
    starts = []
    ready = iter([False, True, False, True, True, True, True, True, True])
    codes = iter([1, 1, 0])

    def launch():
        starts.append(len(sleeps))
        return next(codes)

    assert supervise(launch, lambda: next(ready), lambda: False, sleep=sleeps.append) == 0
    assert starts == [4, 6, 8]
    assert sleeps == [5, 5, 5, 5, 2, 5, 4, 5]


@pytest.mark.parametrize("winerror", [8, 14, 1455, 5])
def test_memory_loss_between_admission_and_process_creation(monkeypatch, capsys, winerror):
    from smartsite_ai.tools import source_host_supervisor as host

    def failed_spawn(*args, **kwargs):
        error = OSError("private path")
        error.winerror = winerror
        raise error

    monkeypatch.setattr(subprocess, "Popen", failed_spawn)
    sleeps = []
    checks = iter([True, True, False, True, True])
    attempts = []

    def launch():
        attempts.append(1)
        return host._spawn_operator([], {}) if len(attempts) == 1 else 0

    if winerror == 5:
        with pytest.raises(OSError):
            supervise(launch, lambda: next(checks), lambda: False, sleep=sleeps.append)
        assert len(attempts) == 1
    else:
        assert supervise(launch, lambda: next(checks), lambda: False, sleep=sleeps.append) == 0
        assert sleeps == [5, 2, 5, 5]
        output = capsys.readouterr().out
        assert "HOST_SPAWN_MEMORY_PRESSURE" in output
        assert "private path" not in output


def test_memory_retry_survives_pressure_but_does_not_reset_real_crashes():
    codes = iter([1] * 4 + [None] * 8 + [1])
    sleeps = []
    launches = []

    def launch():
        launches.append(1)
        return next(codes)

    assert (
        supervise(launch, lambda: True, lambda: False, sleep=sleeps.append, retry_spawn_memory=True)
        == 1
    )
    assert len(launches) == 13
    assert sleeps[9::2] == [2, 4, 8, 16, 32, 60, 60, 60]
    assert sleeps[::2] == [5] * 13


def test_memory_retry_obeys_maintenance_and_default_fuse():
    starts = []

    def launch():
        starts.append(1)
        return None

    assert supervise(launch, lambda: True, lambda: False, sleep=lambda _: None) == 1
    assert len(starts) == 5
    starts.clear()
    assert (
        supervise(
            launch,
            lambda: True,
            lambda: len(starts) == 7,
            sleep=lambda _: None,
            retry_spawn_memory=True,
        )
        == 0
    )
    assert len(starts) == 7


def test_slow_watchdog_exits_cannot_reset_the_crash_budget():
    now = 0
    attempts = 0

    def launch():
        nonlocal now, attempts
        attempts += 1
        now += 450
        return 73

    assert (
        supervise(
            launch, lambda: True, lambda: attempts >= 6, clock=lambda: now, sleep=lambda _: None
        )
        == 1
    )
    assert attempts == 5


def test_fuse_and_maintenance():
    starts = []

    def fail():
        starts.append(True)
        return 1

    assert supervise(fail, lambda: True, lambda: False, sleep=lambda _: None) == 1
    assert len(starts) == 5
    assert supervise(fail, lambda: True, lambda: True, sleep=lambda _: None) == 0
    assert len(starts) == 5


@pytest.mark.parametrize("source", ["0", "rtsp://192.0.2.11:554/stream1"])
def test_only_same_supervisor_and_released_capture_can_report_exit(tmp_path, monkeypatch, source):
    receipt_dir = tmp_path / "epoch"
    receipt_dir.mkdir()
    resource = uuid4()

    def driver():
        d = process_driver(tmp_path)
        d.capture_lease_directory = tmp_path
        d.capture_lease_resource_id = resource
        d.supervisor_directory = receipt_dir
        return d

    async def spawn(*args, **kwargs):
        return object()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    original = driver()
    asyncio.run(original.start(SCOPE, source, OLD))
    replacement = driver()
    binding = request().generationBinding

    def status():
        return replacement.runtime_state(SCOPE, source, binding)

    assert status() == "EXITED"
    assert (
        replacement.runtime_state(
            SCOPE, source, binding.model_copy(update={"streamSessionId": str(uuid4())})
        )
        == "RECONCILIATION_REQUIRED"
    )
    lease = ConfigurationProcessLease(tmp_path, resource)
    lease.acquire()
    try:
        assert status() == "RECONCILIATION_REQUIRED"
    finally:
        lease.release()
    replacement.supervisor_directory = tmp_path
    assert status() == "RECONCILIATION_REQUIRED"
    replacement.supervisor_directory = receipt_dir
    replacement.stop_file.touch()
    assert status() == "STOPPED"
    replacement.stop_file.unlink()
    from test_source_resume import request as resume_request
    from test_source_resume import setup

    from smartsite_ai.runtime.memory_admission import probe_memory_admission
    from smartsite_ai.source_activation import SourceActivationError, SourceActivator
    from smartsite_ai.source_resume_models import ResumePrepare

    # Use a real encrypted registry and the normal automatic resume guard.
    active, _ = setup(tmp_path)
    active.registry.write(SCOPE, {**active.registry.read(SCOPE), "source": source})
    available = 99
    active = SourceActivator(
        active.registry,
        replacement,
        minimum_available_memory_bytes=100,
        memory_probe=lambda floor: probe_memory_admission(floor, available_bytes=lambda: available),
    )
    req = ResumePrepare.model_validate(
        {**resume_request().model_dump(), "expectedRuntimeState": "EXITED"}
    )
    with pytest.raises(SourceActivationError):
        asyncio.run(active.prepare_resume(SCOPE, req))
    assert not replacement.stop_file.exists()
    available = 100
    prepared = asyncio.run(active.prepare_resume(SCOPE, req))
    assert prepared["state"] == "PREPARED"
    assert asyncio.run(active.prepare_resume(SCOPE, req)) == prepared
    assert status() == "STOPPED"
    replacement.stop_file.unlink()
    (receipt,) = receipt_dir.iterdir()
    receipt.write_bytes(b"partial")
    assert status() == "RECONCILIATION_REQUIRED"


@pytest.mark.skipif(os.name != "nt", reason="Windows job containment")
def test_abrupt_operator_death_reaps_descendant():
    import _winapi

    code = """
import sys, subprocess
from smartsite_ai.tools.source_host_supervisor import contain_operator
contain_operator()
child = subprocess.Popen([sys.executable, '-c','import time;time.sleep(25)'],
                         stdout=subprocess.DEVNULL)
print(child.pid,flush=True)
sys.stdin.read()
"""
    with subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
    ) as p:
        try:
            pid = int(p.stdout.readline())
            handle = _winapi.OpenProcess(0x100000, False, pid)
            try:
                p.kill()
                p.wait(timeout=5)
                assert _winapi.WaitForSingleObject(handle, 5000) == 0
            finally:
                _winapi.CloseHandle(handle)
        finally:
            if p.poll() is None:
                p.kill()


@pytest.mark.skipif(os.name != "nt", reason="Windows operator recovery")
@pytest.mark.parametrize("fault", ["exit", "stall", "memory"])
def test_supervisor_relaunches_real_operator_after_abrupt_loss(
    tmp_path, monkeypatch, fault, capsys
):
    from test_source_operator import _operator_bundle

    from smartsite_ai.tools import source_host_supervisor as host

    profile, _, env = _operator_bundle(
        tmp_path, profile_overrides={"minimumAvailableMemoryBytes": 1}
    )
    marker = tmp_path / "started"
    child_script = """
import os
from pathlib import Path
from smartsite_ai.tools import source_operator, source_host_supervisor
original = source_operator._serve_operator
async def simulated_serve(server, driver, *, watchdog=None):
    marker=Path(os.environ['TEST_MARKER'])
    assert driver.supervisor_directory.is_dir()
    with marker.open('a') as f:
        f.write(driver.supervisor_directory.name+'\\n')
    if len(marker.read_text().splitlines()) == 1:
        if os.environ["TEST_FAULT"] == "memory":
            marker.with_suffix(".oom").touch()
            raise MemoryError("controlled operator allocation failure")
        if watchdog is None:
            os._exit(17)
        assert watchdog[1] == 60
        async def hang():
            import time
            server.started = True
            time.sleep(3)
        server.serve = hang
        await original(server, driver, watchdog=(watchdog[0], 0.2))
    else:
        # A replacement PID alone does not establish a working preview path.
        import asyncio, base64
        from smartsite_ai.ingestion.queue import PreviewFrameQueue
        from smartsite_ai.ingestion.testing import make_test_frame
        from smartsite_ai.runtime.media_preview import CameraPreviewObserver
        queue = PreviewFrameQueue()
        preview = CameraPreviewObserver(
            "ext-media", queue, source_kind="LIVE", is_streaming=lambda: True
        )
        event = asyncio.Event()
        preview.subscribe(event)
        await preview.start()
        try:
            frame = make_test_frame("media", 1).model_copy(
                update={"width": 64, "height": 64, "payload": bytes(64 * 64 * 3)}
            )
            for seq in (1, 2):
                event.clear()
                queue.put(frame.model_copy(update={"sequence_number": seq}))
                await asyncio.wait_for(event.wait(), timeout=5)
                packet = preview.latest()
                assert packet["sequenceNumber"] == str(seq)
                jpeg = base64.b64decode(packet["imageDataUrl"].split(",", 1)[1], validate=True)
                assert jpeg.startswith(bytes.fromhex("ffd8"))
                assert jpeg.endswith(bytes.fromhex("ffd9"))
            assert preview.configuration_image()["frame"]["sessionId"] == str(frame.session_id)
            marker.with_suffix(".preview").write_text(packet["sequenceNumber"])
        finally:
            preview.unsubscribe(event)
            assert await preview.stop()
source_operator._serve_operator = simulated_serve
raise SystemExit(source_host_supervisor.main())
"""
    spawn = subprocess.Popen

    def synthetic_operator(command, *, env):
        assert command[1:3] == ["-m", "smartsite_ai.tools.source_host_supervisor"]
        return spawn([command[0], "-c", child_script, *command[3:]], env=env)

    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1] / "src"))
    monkeypatch.setenv("TEST_MARKER", str(marker))
    args = ["supervisor", "--profile", str(profile)]
    monkeypatch.setenv("TEST_FAULT", fault)
    stall = fault == "stall"
    if stall:
        args.extend(["--stall-timeout-seconds", "60"])
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(subprocess, "Popen", synthetic_operator)
    # After the operator fails, a low sample and an unreadable sample must both
    # reset stabilization. The running process is real, the memory input is bounded.
    samples = [True, True]
    if fault == "memory":
        samples.extend([False, True, MemoryError()])
    samples.extend([True, True])
    remaining = iter(samples)

    def probe():
        sample = next(remaining)
        if isinstance(sample, MemoryError):
            raise sample
        return sample

    monkeypatch.setattr(
        host,
        "supervise",
        lambda launch, ready, paused, **kwargs: supervise(
            launch, probe, paused, sleep=lambda _: None, **kwargs
        ),
    )
    assert host.main() == 0
    assert list(remaining) == []
    assert marker.with_suffix(".oom").exists() == (fault == "memory")
    first, second = marker.read_text().splitlines()
    assert first == second
    assert marker.with_suffix(".preview").read_text() == "2"
    assert ("HOST_EVENT_LOOP_STALLED" in capsys.readouterr().out) == stall


def test_maintenance_marker_created_during_ready_probe_prevents_relaunch():
    # Case A: paused becomes True on the second consecutive ready probe, right before launch().
    sleeps = []
    starts = []
    paused = False
    ready_calls = 0

    def ready_then_pause():
        nonlocal paused, ready_calls
        ready_calls += 1
        if ready_calls == 2:
            paused = True
        return True

    def launch():
        starts.append(len(sleeps))
        return 0

    assert supervise(launch, ready_then_pause, lambda: paused, sleep=sleeps.append) == 0
    assert starts == []
    assert sleeps == [5]

    # Case B: paused becomes True while launch() is running and the child exits non-zero.
    sleeps.clear()
    starts.clear()
    paused = False

    def launch_then_pause_and_fail():
        nonlocal paused
        starts.append(1)
        paused = True
        return 1

    assert (
        supervise(launch_then_pause_and_fail, lambda: True, lambda: paused, sleep=sleeps.append)
        == 0
    )
    assert starts == [1]
    assert sleeps == [5]


@pytest.mark.parametrize("exit_code", [0, 130, 0xC000013A, -1073741510])
def test_ctrl_c_exit_signed_and_unsigned_stop_without_relaunch(capsys, exit_code):
    sleeps = []
    starts = []

    def launch():
        starts.append(len(sleeps))
        return exit_code

    assert supervise(launch, lambda: True, lambda: False, sleep=sleeps.append) == 0
    assert starts == [1]
    assert sleeps == [5]
    assert "HOST_EXITED" not in capsys.readouterr().out


def test_wait_operator_handles_repeated_ctrl_c_and_timeout_cleanly():
    from smartsite_ai.tools import source_host_supervisor as host

    class FakeChild:
        def __init__(self, steps):
            self._steps = iter(steps)
            self.kills = 0
            self.exited = False
            self.wait_calls = 0

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            self.exited = True

        def wait(self, timeout=None):
            self.wait_calls += 1
            step = next(self._steps)
            if isinstance(step, type) and issubclass(step, BaseException):
                raise step()
            if isinstance(step, BaseException):
                raise step
            return step

        def kill(self):
            self.kills += 1

    graceful = FakeChild([KeyboardInterrupt, 0])
    assert host._wait_operator(graceful, shutdown_timeout=1.0) == 130
    assert graceful.kills == 0
    assert graceful.exited

    timed_out = FakeChild([KeyboardInterrupt, subprocess.TimeoutExpired("op", 1.0), -9])
    assert host._wait_operator(timed_out, shutdown_timeout=1.0) == 130
    assert timed_out.kills == 1
    assert timed_out.exited

    repeated_ctrl_c = FakeChild(
        [KeyboardInterrupt, KeyboardInterrupt, KeyboardInterrupt, -1073741510]
    )
    assert host._wait_operator(repeated_ctrl_c, shutdown_timeout=1.0) == 130
    assert repeated_ctrl_c.kills == 1
    assert repeated_ctrl_c.wait_calls == 4
    assert repeated_ctrl_c.exited


@pytest.mark.skipif(os.name != "nt", reason="Windows operator recovery")
def test_unreadable_maintenance_marker_stops_before_spawn(tmp_path, monkeypatch):
    from test_source_operator import _operator_bundle

    from smartsite_ai.tools import source_host_supervisor as host

    profile, _, env = _operator_bundle(
        tmp_path, profile_overrides={"minimumAvailableMemoryBytes": 1}
    )
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(sys, "argv", ["supervisor", "--profile", str(profile)])
    monkeypatch.setattr(host, "probe_memory_admission", lambda _: type("P", (), {"ready": True})())
    monkeypatch.setattr(
        host, "_spawn_operator", lambda *args, **kwargs: pytest.fail("unsafe spawn")
    )
    real_stat = os.stat

    def restricted_stat(path, *args, **kwargs):
        if str(path).endswith("PAUSE_SUPERVISOR"):
            raise PermissionError("unreadable marker")
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", restricted_stat)
    assert host.main() == 0


@pytest.mark.skipif(os.name != "nt", reason="Windows supervisor launch path")
@pytest.mark.parametrize("pressure", ["none", "profile", "environment"])
def test_launch_rechecks_pause_marker_after_profile_reload(tmp_path, monkeypatch, pressure):
    from test_source_operator import _operator_bundle

    from smartsite_ai.tools import source_host_supervisor as host
    from smartsite_ai.tools import source_operator

    profile_path, _, env = _operator_bundle(
        tmp_path, profile_overrides={"minimumAvailableMemoryBytes": 1}
    )
    real_load = source_operator.load_operator_profile
    loaded_profile = real_load(profile_path)
    load_calls = 0

    def load_and_pause(path):
        nonlocal load_calls
        load_calls += 1
        if pressure == "profile" and load_calls == 2:
            raise MemoryError
        result = real_load(path)
        if load_calls == 2 + int(pressure != "none"):
            (loaded_profile.state_directory / "PAUSE_SUPERVISOR").write_text("maintenance\n")
        return result

    if pressure == "environment":
        original = type(os.environ).__getitem__
        monkeypatch.setenv("TEST_OPERATOR_ENV_COPY", "synthetic")

        def read_environment(mapping, key):
            if load_calls == 2 and key == "TEST_OPERATOR_ENV_COPY":
                raise MemoryError
            return original(mapping, key)

        monkeypatch.setattr(type(os.environ), "__getitem__", read_environment)
    monkeypatch.setattr(source_operator, "load_operator_profile", load_and_pause)
    monkeypatch.setattr(
        host,
        "_spawn_operator",
        lambda *args, **kwargs: pytest.fail("must not spawn after PAUSE_SUPERVISOR appears"),
    )
    monkeypatch.setattr(
        host, "probe_memory_admission", lambda floor: type("P", (), {"ready": True})()
    )
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(sys, "argv", ["supervisor", "--profile", str(profile_path)])
    original_supervise = host.supervise
    monkeypatch.setattr(
        host,
        "supervise",
        lambda launch, ready, paused, **kwargs: original_supervise(
            launch, ready, paused, sleep=lambda _: None, **kwargs
        ),
    )

    assert host.main() == 0
    assert load_calls == 2 + int(pressure != "none")


def test_memory_error_sampling_resources_requires_two_new_checks_before_launch():
    checks = iter([True, None, True, True])
    sleeps = []
    starts = []

    def probe():
        sample = next(checks)
        if sample is None:
            raise MemoryError
        return sample

    assert supervise(lambda: starts.append(1) or 0, probe, lambda: False, sleep=sleeps.append) == 0
    assert sleeps == [5, 5, 5]
    assert starts == [1]


@pytest.mark.parametrize("outcome", [0, 1, 78, 130, RuntimeError("private")])
def test_task_guard_contains_descendants_and_never_retries_handled_stops(
    monkeypatch, outcome, capsys
):
    from smartsite_ai.tools import source_host_supervisor as host

    calls = []
    monkeypatch.setattr(host, "contain_operator", lambda: calls.append("job"))

    monkeypatch.setattr(host, "os", type("Platform", (), {"name": "nt"}))
    monkeypatch.setattr(sys, "argv", ["host", "--profile", "unused"])

    def run(args, parser):
        calls.append(args.guard_supervisor)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(host, "_run_host", run)
    assert host.scheduled_guard() == 0
    assert calls == ["job", True]
    report = capsys.readouterr().out
    assert "private" not in report
    assert ("HOST_TASK_HALTED" in report) == (outcome not in (0, 130))


def test_scheduled_recovery_template_is_dormant_bounded_and_uses_guard():
    from xml.etree import ElementTree

    path = Path(__file__).resolve().parents[1] / "deploy" / "source-host-task.example.xml"
    task = ElementTree.parse(path).getroot()
    ns = {"": "http://schemas.microsoft.com/windows/2004/02/mit/task"}
    assert task.findtext("Settings/Enabled", namespaces=ns) == "false"
    assert task.findtext("Settings/MultipleInstancesPolicy", namespaces=ns) == "IgnoreNew"
    assert task.find("Settings/RestartOnFailure", namespaces=ns) is None
    triggers = task.findall("Triggers/BootTrigger", ns)
    assert [t.findtext("Delay", namespaces=ns) for t in triggers] == [
        "PT60S",
        "PT75S",
        "PT90S",
        "PT105S",
    ]
    assert all(t.findtext("Repetition/Interval", namespaces=ns) == "PT1M" for t in triggers)
    assert task.findtext("Settings/ExecutionTimeLimit", namespaces=ns) == "PT0S"
    assert task.findtext("Principals/Principal/RunLevel", namespaces=ns) == "LeastPrivilege"
    assert task.findtext("Actions/Exec/Arguments", namespaces=ns).startswith(
        "-I -m smartsite_ai.tools.source_host_task "
    )


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object")
def test_outer_task_loss_reaps_nested_operator_and_releases_capture(tmp_path):
    import _winapi
    import time

    resource = uuid4()
    script = tmp_path / "tree.py"
    script.write_text(
        """
import os, sys, subprocess, time
from pathlib import Path
from uuid import UUID
from smartsite_ai.tools import source_host_supervisor as host
from smartsite_ai.ingestion.configuration_process_lease import ConfigurationProcessLease

root = Path(__file__).parent
role, key = sys.argv[1:]
def spawn(name):
    subprocess.Popen([sys.executable, __file__, name, key], stdin=subprocess.DEVNULL)
def run(args, parser):
    assert args.guard_supervisor
    spawn('operator')
    for _ in range(300):
        if (root / 'crash').exists():
            os._exit(73)
        time.sleep(.05)
    return 1
if role == 'outer':
    host._run_host = run
    sys.argv = ["host", "--profile", "unused"]
    sys.exit(host.scheduled_guard())
if role == 'operator':
    host.contain_operator()
    spawn('capture')
else:
    lease = ConfigurationProcessLease(root, UUID(key))
    lease.acquire()
(root / (role+'.tmp')).write_text(str(os.getpid()))
(root / (role+'.tmp')).rename(root / role)
time.sleep(20)
""",
        encoding="utf-8",
    )
    handles = []
    lease = ConfigurationProcessLease(tmp_path, resource)
    with subprocess.Popen(
        [sys.executable, str(script), "outer", str(resource)],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
    ) as outer:
        try:
            deadline = time.monotonic() + 12
            for role in ("operator", "capture"):
                path = tmp_path / role
                while not path.exists():
                    assert outer.poll() is None and time.monotonic() < deadline
                    time.sleep(0.02)
                handles.append(_winapi.OpenProcess(0x100000, False, int(path.read_text())))
            with pytest.raises(RuntimeError, match="ownership"):
                lease.acquire()
            (tmp_path / "crash").touch()
            assert outer.wait(timeout=5) == 73
            for handle in handles:
                assert _winapi.WaitForSingleObject(handle, 5000) == 0
            lease.acquire()
            lease.release()
        finally:
            (tmp_path / "crash").touch()
            for handle in handles:
                _winapi.CloseHandle(handle)


def test_periodic_task_bounds_abrupt_loss_and_honors_pause(tmp_path, monkeypatch):
    from smartsite_ai.tools import source_host_task as task

    monkeypatch.setattr(task, "_profile_state", lambda: tmp_path)

    calls = []

    def crash(*, slot):
        calls.append(1)
        raise SystemExit(15)

    monkeypatch.setattr(task, "scheduled_guard", crash)
    args = ["host", "--retry-directory", str(tmp_path), "--profile", "test"]
    monkeypatch.setattr(sys, "argv", args)
    pause = tmp_path / "PAUSE_SUPERVISOR"
    pause.touch()
    assert task.run() == 0
    assert not calls
    pause.unlink()
    for _ in range(3):
        with pytest.raises(SystemExit):
            task.run()
    assert task.run() == 0
    assert len(calls) == 3


def test_periodic_task_handled_stop_cannot_reset_crash_fuse(tmp_path, monkeypatch):
    from smartsite_ai.tools import source_host_task as task

    monkeypatch.setattr(task, "_profile_state", lambda: tmp_path)

    calls = []
    monkeypatch.setattr(
        task, "scheduled_guard", lambda *, slot: calls.append(sys.argv.copy()) or 78
    )
    monkeypatch.setattr(
        sys, "argv", ["host", "--retry-directory", str(tmp_path), "--profile", "test"]
    )
    assert task.run() == task.run() == 0
    assert calls == [["host", "--profile", "test"]]


@pytest.mark.parametrize("mode", ["relative", "missing", "file", "halted", "blank"])
def test_periodic_task_cannot_launch_from_unsafe_or_halted_state(tmp_path, monkeypatch, mode):
    from smartsite_ai.tools import source_host_task as task

    monkeypatch.setattr(task, "_profile_state", lambda: tmp_path)

    state = tmp_path / "state"
    if mode == "file":
        state.touch()
    if mode == "halted":
        state.mkdir()
        (state / "scheduled-halted").touch()
    location = {"relative": "state", "blank": ""}.get(mode, str(state))
    monkeypatch.setattr(task, "scheduled_guard", lambda *, slot: pytest.fail("unexpected launch"))
    monkeypatch.setattr(sys, "argv", ["host", "--retry-directory", location, "--profile", "test"])
    assert task.run() == 0
    assert not list(tmp_path.rglob("scheduled-attempt-*"))


@pytest.mark.parametrize("mode", ["mismatch", "busy", "pause", "clean"])
def test_periodic_task_preflight_and_clean_shutdown(tmp_path, monkeypatch, mode):
    from smartsite_ai.tools import source_host_task as task

    monkeypatch.setattr(
        sys, "argv", ["host", "--retry-directory", str(tmp_path), "--profile", "test"]
    )
    monkeypatch.setattr(
        task, "_profile_state", lambda: tmp_path / "other" if mode == "mismatch" else tmp_path
    )
    calls = []

    def guard(*, slot):
        calls.append(1)
        if mode == "pause":
            (tmp_path / "PAUSE_SUPERVISOR").touch()
        return 0

    monkeypatch.setattr(task, "scheduled_guard", guard)
    lease = ConfigurationProcessLease(
        tmp_path, uuid5(NAMESPACE_URL, "smartsite-supervisor:" + str(tmp_path).casefold())
    )
    if mode == "busy":
        lease.acquire()
    try:
        assert task.run() == 0
        assert calls == ([] if mode in ("mismatch", "busy") else [1])
        assert not list(tmp_path.glob("scheduled-*"))
    finally:
        lease.release()


@pytest.mark.parametrize("handled", [True, False])
def test_timer_reports_marker_conflicts_after_guard_exit(tmp_path, monkeypatch, handled):
    from smartsite_ai.tools import source_host_task as task

    seen = []
    monkeypatch.setattr(task, "_profile_state", lambda: tmp_path)
    monkeypatch.setattr(task, "_report", seen.append)
    monkeypatch.setattr(sys, "argv", ["host", "--retry-directory", str(tmp_path)])

    def guard(*, slot):
        if handled:
            (tmp_path / "scheduled-halted").touch()
        else:
            (tmp_path / "scheduled-attempt-0" / "foreign").touch()
        return int(handled)

    monkeypatch.setattr(task, "scheduled_guard", guard)
    assert task.run() == 0
    assert seen == ["HOST_TASK_STATE_UNAVAILABLE"]
    assert (tmp_path / "scheduled-attempt-0").is_dir()
    if handled:
        assert task.run() == 0
        assert seen[-1] == "HOST_TASK_HALTED"
    else:
        assert (tmp_path / "scheduled-attempt-0" / "foreign").is_file()


@pytest.mark.skipif(os.name != "nt", reason="Windows scheduled guard")
@pytest.mark.parametrize("failure_at", [1, 2])
def test_timer_retries_boot_memory_pressure_without_latching(tmp_path, monkeypatch, failure_at):
    from types import SimpleNamespace

    from smartsite_ai.tools import source_host_supervisor as host
    from smartsite_ai.tools import source_host_task as task
    from smartsite_ai.tools import source_operator

    calls = []

    def load(path):
        calls.append(path)
        if len(calls) == failure_at:
            raise MemoryError
        return SimpleNamespace(state_directory=tmp_path)

    monkeypatch.setattr(source_operator, "load_operator_profile", load)
    monkeypatch.setattr(host, "contain_operator", lambda: None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["host", "--retry-directory", str(tmp_path), "--profile", "test", "--retry-spawn-memory"],
    )
    assert task.run() == 0
    assert len(calls) == failure_at
    assert not list(tmp_path.glob("scheduled-*"))
    started = []
    monkeypatch.setattr(task, "scheduled_guard", lambda *, slot: started.append(True) or 0)
    (tmp_path / "PAUSE_SUPERVISOR").touch()
    assert task.run() == 0
    assert not started
    (tmp_path / "PAUSE_SUPERVISOR").unlink()
    assert task.run() == 0
    assert started == [True]


def test_supervisor_catches_frozen_serving_process_and_honors_pause(tmp_path):
    from smartsite_ai.tools.source_host_supervisor import _wait_operator

    pulse = bytearray([0])
    marker = tmp_path / "PAUSE_SUPERVISOR"
    stops = []

    class Child:
        calls = 0

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def poll(self):
            return None

        def wait(self, timeout=None):
            self.calls += 1
            if timeout is None or self.calls > 39:
                return 0
            assert timeout == 15
            if self.calls == 9:
                pulse[0] = 1
            if self.calls == 14:
                pulse[0] = 2
            if self.calls == 19:
                marker.touch()
            if self.calls == 27:
                marker.unlink()
            if self.calls == 31:
                pulse[0] = 0
            if self.calls == 33:
                pulse[0] = 3
            raise subprocess.TimeoutExpired("test", timeout)

    child = Child()
    _wait_operator(child, heartbeat=pulse, state=tmp_path, stall_timeout=60, terminate=stops.append)
    assert stops == [73]
    assert child.calls == 39


@pytest.mark.parametrize("error", [MemoryError(), 8, 14, 1455, 5])
def test_guard_heartbeat_retries_only_memory_failures(monkeypatch, error):
    from types import SimpleNamespace

    from smartsite_ai.tools import source_host_supervisor as host

    def allocate(*args, **kwargs):
        if isinstance(error, MemoryError):
            raise error
        exc = OSError()
        exc.winerror = error
        raise exc

    monkeypatch.setattr(host, "mmap", SimpleNamespace(mmap=allocate))
    if error == 5:
        with pytest.raises(OSError):
            host._open_heartbeat("test")
    else:
        assert host._open_heartbeat("test") is None


def test_scheduled_handoff_only_after_crash_with_same_profile_and_released_lease(
    tmp_path, monkeypatch
):
    from smartsite_ai.tools.source_host_supervisor import _scheduled_receipts

    resource = uuid4()
    source = "rtsp://192.0.2.11:554/stream1"

    def driver(folder):
        d = process_driver(tmp_path)
        d.capture_lease_directory = tmp_path
        d.capture_lease_resource_id = resource
        d.supervisor_directory = folder
        return d

    async def spawn(*args, **kwargs):
        return object()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    for i in range(3):
        (tmp_path / f"scheduled-attempt-{i}").mkdir()
    original = _scheduled_receipts(tmp_path, 0, "a" * 64)
    asyncio.run(driver(original).start(SCOPE, source, OLD))
    binding = request().generationBinding
    replacement = _scheduled_receipts(tmp_path, 1, "a" * 64)
    assert not original.exists()
    active = driver(replacement)
    assert active.runtime_state(SCOPE, source, binding) == "EXITED"
    assert (
        active.runtime_state(SCOPE, source.replace(".11:", ".12:"), binding)
        == "RECONCILIATION_REQUIRED"
    )
    lease = ConfigurationProcessLease(tmp_path, resource)
    lease.acquire()
    try:
        assert active.runtime_state(SCOPE, source, binding) == "RECONCILIATION_REQUIRED"
    finally:
        lease.release()
    other = _scheduled_receipts(tmp_path, 2, "b" * 64)
    assert driver(other).runtime_state(SCOPE, source, binding) == "RECONCILIATION_REQUIRED"


def test_scheduled_handoff_rejects_foreign_slot(tmp_path):
    from smartsite_ai.tools.source_host_supervisor import _scheduled_receipts

    (tmp_path / "scheduled-attempt-0").write_text("foreign")
    (tmp_path / "scheduled-attempt-1").mkdir()
    with pytest.raises(ValueError):
        _scheduled_receipts(tmp_path, 1, "a" * 64)


def test_clean_scheduled_stop_retires_proof_before_releasing_slot(tmp_path, monkeypatch):
    from test_source_operator import _operator_bundle

    from smartsite_ai.tools import source_host_supervisor as host
    from smartsite_ai.tools import source_host_task as task

    path, doc, _ = _operator_bundle(tmp_path, profile_overrides={"minimumAvailableMemoryBytes": 1})
    state = Path(doc["stateDirectory"])
    monkeypatch.setattr(host, "os", type("Platform", (), {"name": "nt", "path": os.path}))
    monkeypatch.setattr(host, "contain_operator", lambda: None)
    monkeypatch.setattr(
        sys, "argv", ["host", "--retry-directory", str(state), "--profile", str(path)]
    )

    def stop(*args, **kwargs):
        (folder,) = (state / "scheduled-attempt-0").glob("receipts-*")
        assert not [p for p in folder.iterdir() if p.name != "launch-0.json"]
        (folder / ("a" * 64)).write_bytes(b"x" * 32)
        return 0

    monkeypatch.setattr(host, "supervise", stop)
    for _ in range(2):
        assert task.run() == 0
        assert not list(state.glob("scheduled-*"))
    assert len(list(state.glob("retired-receipts-*"))) == 2


def test_task_launch_record_contains_only_local_timing_and_session(tmp_path, monkeypatch):
    import json

    from smartsite_ai.tools import source_host_supervisor as host

    monkeypatch.setattr(host, "_windows_session", lambda: (0, 65001))
    monkeypatch.setattr(host.time, "time_ns", lambda: 1790000000000000000)
    host._record_scheduled_launch(tmp_path, 1)
    record = tmp_path / "launch-1.json"
    assert json.loads(record.read_bytes()) == {
        "windowsSessionId": 0,
        "uptimeMs": 65001,
        "startedAtUnixMs": 1790000000000,
        "attempt": 1,
    }
    monkeypatch.setattr(host, "_windows_session", lambda: (4, 80000))
    host._record_scheduled_launch(tmp_path, 1)
    assert json.loads(record.read_bytes())["windowsSessionId"] == 0


def test_task_launch_diagnostics_cannot_prevent_recovery(tmp_path, monkeypatch):
    from smartsite_ai.tools import source_host_supervisor as host

    def unavailable():
        raise OSError("unreadable session")

    monkeypatch.setattr(host, "_windows_session", unavailable)
    host._record_scheduled_launch(tmp_path, 0)
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(os.name != "nt", reason="Windows session accounting")
def test_task_session_reads_own_process():
    from smartsite_ai.tools.source_host_supervisor import _windows_session

    session, uptime = _windows_session()
    assert session >= 0 and uptime > 0


@pytest.mark.parametrize(
    ("samples", "expected"),
    [([True, True], [1]), ([True, False, True, True], [1, 5, 5]), ([False, True, True], [5, 5])],
)
def test_guard_fast_initial_check_never_shortens_memory_recovery(samples, expected):
    probes = iter(samples)
    sleeps = []
    exits = iter([1, 0])
    assert (
        supervise(
            lambda: next(exits),
            lambda: next(probes, True),
            lambda: False,
            sleep=sleeps.append,
            fast_first_check=True,
        )
        == 0
    )
    assert sleeps == expected + [2, 5]
