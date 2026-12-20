"""Only disposable subprocesses may exercise the hard exit path."""

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from smartsite_ai.tools.operator_watchdog import STALL_EXIT, watch_serving_loop


@pytest.mark.parametrize("skip", ["startup", "shutdown", "pause", "responsive"])
def test_never_exit_outside_stalled_service(tmp_path, skip):
    import time

    server = SimpleNamespace(
        started=skip != "startup", should_exit=skip == "shutdown", force_exit=False
    )
    if skip == "pause":
        (tmp_path / "PAUSE_SUPERVISOR").touch()
    exits = []

    async def run():
        with watch_serving_loop(server, tmp_path, 0.1, terminate=exits.append):
            if skip == "responsive":
                await asyncio.sleep(0.35)
            else:
                time.sleep(0.35)
        time.sleep(0.15)

    asyncio.run(run())
    assert not exits


def test_prediction_watchdog_resets_during_site_maintenance(tmp_path):
    import time
    from threading import Event

    from smartsite_ai.inference.execution import prediction_guard
    from smartsite_ai.tools.operator_watchdog import watch_predictions

    marker = tmp_path / "PAUSE_SUPERVISOR"
    marker.touch()
    exited = Event()
    with watch_predictions(0.2, state=tmp_path, terminate=lambda _: exited.set()):
        guard = prediction_guard.get()
        assert guard is not None
        with guard():
            time.sleep(0.4)
            assert not exited.is_set()
            marker.unlink()
            assert not exited.wait(0.08)
            assert exited.wait(1.0)


def test_prediction_watchdog_ends_only_a_stalled_prediction_with_responsive_loop(tmp_path):
    script = """
import asyncio, time
from smartsite_ai.tools.operator_watchdog import watch_predictions
from smartsite_ai.inference.execution import inference_execution, run_prediction
async def run():
    with watch_predictions(0.2), inference_execution():
        await asyncio.sleep(0.4)
        print("idle-ok", flush=True)
        for _ in range(12):
            await run_prediction(lambda: time.sleep(0.03))
        print("progress-ok", flush=True)
        stalled = asyncio.create_task(run_prediction(lambda: time.sleep(4)))
        await asyncio.sleep(0.1)
        print("loop-ok", flush=True)
        await stalled
asyncio.run(run())
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
        timeout=12,
        check=False,
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert result.stdout.splitlines() == ["idle-ok", "progress-ok", "loop-ok"]
    assert result.returncode == STALL_EXIT


def test_stalled_operator_exits_without_a_viewer(tmp_path):
    script = """
import asyncio, sys, time
from pathlib import Path
from types import SimpleNamespace
from smartsite_ai.tools.operator_watchdog import watch_serving_loop
async def run():
    server = SimpleNamespace(started=True, should_exit=False, force_exit=False)
    with watch_serving_loop(server, Path(sys.argv[1]), 0.2):
        await asyncio.sleep(0.3)
        time.sleep(3)
asyncio.run(run())
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
        timeout=12,
        check=False,
    )
    assert result.returncode == STALL_EXIT


@pytest.mark.skipif(os.name != "nt", reason="Windows shared heartbeat")
def test_operator_heartbeat_only_armed_while_serving(tmp_path, monkeypatch):
    import mmap
    from uuid import uuid4

    from smartsite_ai.tools.operator_watchdog import HEARTBEAT_ENV

    tag = "Local\\SmartSite-test-" + uuid4().hex
    monkeypatch.setenv(HEARTBEAT_ENV, tag)
    server = SimpleNamespace(started=False, should_exit=False, force_exit=False)

    exits = []

    async def run():
        with mmap.mmap(-1, 1, tagname=tag) as pulse:
            with watch_serving_loop(server, tmp_path, 8, terminate=exits.append):
                assert HEARTBEAT_ENV not in os.environ
                assert pulse[0] == 0
                server.started = True
                await asyncio.sleep(1.2)
                assert pulse[0] != 0
                server.should_exit = True
                await asyncio.sleep(1.2)
                assert pulse[0] == 0
            assert pulse[0] == 0

    asyncio.run(run())
    assert not exits
