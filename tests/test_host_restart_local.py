"""Windows loopback rehearsal. No Task Scheduler registration or live sources."""

import json
import os
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import httpx
import pytest
from test_source_operator import _operator_bundle


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Objects")
@pytest.mark.parametrize("fault", ["inner-loss", "outer-loss", "frozen-operator"])
def test_source_task_restarts_without_viewers(tmp_path, fault):
    psutil = pytest.importorskip("psutil")
    with socket.socket() as sock, socket.socket() as preview:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        preview.bind(("127.0.0.1", 0))
        preview_port = preview.getsockname()[1]
    profile, doc, fake = _operator_bundle(
        tmp_path,
        preview_port=preview_port,
        profile_overrides={"minimumAvailableMemoryBytes": 1},
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("SMARTSITE_")}
    env.update(fake)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    command = [
        sys.executable,
        "-m",
        "smartsite_ai.tools.source_host_task",
        "--profile",
        str(profile),
        "--port",
        str(port),
    ]
    if fault == "outer-loss":
        command[3:3] = ["--retry-directory", str(doc["stateDirectory"])]
    if fault == "frozen-operator":
        command.extend(["--stall-timeout-seconds", "60"])
    url = f"http://127.0.0.1:{port}/v1/source-control/{doc['siteId']}/{doc['cameraExternalId']}/capabilities"
    headers = {"Authorization": "Bearer " + fake["SMARTSITE_AI_SOURCE_CONTROL_TOKEN"]}
    with (
        (tmp_path / "host.log").open("wb") as log,
        ExitStack() as processes,
        httpx.Client(trust_env=False, timeout=1) as client,
    ):

        def start_task():
            return processes.enter_context(
                subprocess.Popen(
                    command, env=env, cwd=tmp_path, stdout=log, stderr=subprocess.STDOUT
                )
            )

        task = start_task()
        root = psutil.Process(task.pid)

        def member(mode):
            for child in root.children(recursive=True):
                try:
                    args = child.cmdline()
                    if (
                        str(profile) in args
                        and mode in args
                        and "smartsite_ai.tools.source_host_supervisor" in args
                    ):
                        # Windows venv launchers can have the same arguments as Python.
                        if not child.children():
                            return child
                        if mode == "--guarded" and any(
                            "--contained" in c.cmdline() for c in child.children()
                        ):
                            return child
                except psutil.NoSuchProcess:
                    continue
            return None

        def ready(old=None):
            start = time.monotonic()
            while time.monotonic() - start < 40:
                assert task.poll() is None
                proc = member("--contained")
                if proc and proc != old:
                    try:
                        response = client.get(url, headers=headers)
                    except httpx.TransportError:
                        pass
                    else:
                        assert response.status_code == 200
                        assert response.json()["configurationResumeSupported"] is True
                        print(
                            "Control ready in", round(time.monotonic() - start, 2), "s", flush=True
                        )
                        return proc
                time.sleep(0.2)
            pytest.fail("Source control did not recover")

        try:
            operator = ready()
            if fault == "frozen-operator":
                # Freeze only the real loopback operator. Its own watchdog
                # cannot run, and the forwarding Windows launcher stays alive.
                supervisor = member("--guarded")
                assert supervisor is not None
                time.sleep(2)
                started = time.monotonic()
                operator.suspend()
                try:
                    operator.wait(timeout=125)
                finally:
                    if operator.is_running():
                        operator.resume()
                supervisor.wait(timeout=10)
                replacement = ready(operator)
                print(
                    "Recovery including timeout", round(time.monotonic() - started, 2), flush=True
                )
                assert replacement != operator and not operator.is_running()
                assert b"HOST_EVENT_LOOP_STALLED" in (tmp_path / "host.log").read_bytes()
                return
            if fault == "outer-loss":
                # Simulate the external scheduler retry, never install a local task.
                state = Path(str(doc["stateDirectory"]))
                (receipts,) = (state / "scheduled-attempt-0").glob("receipts-*")
                proof = receipts / ("a" * 64)
                proof.write_bytes(b"x" * 32)
                tree = [root, *root.children(recursive=True)]
                # Kill the real interpreter, not the forwarding venv launcher.
                guard = next(
                    proc
                    for proc in tree
                    if "smartsite_ai.tools.source_host_task" in proc.cmdline()
                    and str(profile) in proc.cmdline()
                    and any("--guarded" in child.cmdline() for child in proc.children())
                )
                guard.kill()
                assert task.wait(timeout=8) != 0
                _, remaining = psutil.wait_procs(tree, timeout=8)
                assert not remaining
                task = start_task()
                root = psutil.Process(task.pid)
                ready(operator)
                assert not receipts.exists()
                replacement = state / "scheduled-attempt-1" / receipts.name
                assert (replacement / proof.name).read_bytes() == b"x" * 32
                launches = [
                    json.loads((replacement / f"launch-{i}.json").read_bytes()) for i in (0, 1)
                ]
                assert [record["attempt"] for record in launches] == [0, 1]
                assert launches[0]["windowsSessionId"] == launches[1]["windowsSessionId"]
                assert launches[0]["uptimeMs"] < launches[1]["uptimeMs"]
                return
            for mode in ("--contained", "--guarded"):
                victim = member(mode)
                assert victim is not None
                victim.kill()
                operator.wait(timeout=6)
                operator = ready(operator)
        finally:
            (Path(str(doc["stateDirectory"])) / "PAUSE_SUPERVISOR").touch()
            descendants = root.children(recursive=True) if root.is_running() else []
            for child in descendants:
                try:
                    if (
                        "smartsite_ai.tools.source_host_task" in child.cmdline()
                        and str(profile) in child.cmdline()
                    ):
                        child.kill()
                except psutil.NoSuchProcess:
                    pass
            if task.poll() is None:
                task.kill()
            task.wait(timeout=5)
            _, alive = psutil.wait_procs(descendants, timeout=8)
            assert not alive
            assert b"HOST_TASK_HALTED" not in (tmp_path / "host.log").read_bytes()
