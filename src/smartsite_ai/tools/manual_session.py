"""Foreground-only Windows session for a reviewed camera host and tunnel."""

import argparse
import json
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from uuid import NAMESPACE_URL, uuid4, uuid5

from smartsite_ai.ingestion.configuration_process_lease import ConfigurationProcessLease
from smartsite_ai.tools.source_host_supervisor import contain_operator


def is_listening(port: int) -> bool:
    if not port:
        return False
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            return True
    except OSError:
        return False


def _lease(root: Path) -> ConfigurationProcessLease:
    return ConfigurationProcessLease(root, uuid5(NAMESPACE_URL, "smartsite-manual-session"))


def stop(root: Path) -> int:
    """Only the current instance consumes its own request. Never kill by name or PID."""
    lock = _lease(root)
    until = time.monotonic() + 12
    target = None
    while time.monotonic() < until:
        try:
            lock.acquire()
        except RuntimeError:
            try:
                epoch = (root / "session").read_text(encoding="ascii")
            except FileNotFoundError:
                time.sleep(0.05)
                continue
            if target is None:
                target = epoch
            if target != epoch:
                return 0
            if len(epoch) != 32 or not all(c in "0123456789abcdef" for c in epoch):
                return 1
            (root / f"stop-{epoch}").touch()
            time.sleep(0.1)
        else:
            try:
                if target is not None:
                    (root / f"stop-{target}").unlink(missing_ok=True)
                (root / "session").unlink(missing_ok=True)
                return 0
            finally:
                lock.release()
    return 1


def _spawn(cmd: list[str]) -> subprocess.Popen:
    return subprocess.Popen(
        cmd, stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW
    )


def _loop(request: Path, host: list[str], tunnel: list[str], port: Callable[[], int]) -> int:
    worker = None
    edge = None
    next_host = next_edge = 0.0
    host_failures = edge_failures = 0
    started = connected = 0.0
    while not request.exists():
        now = time.monotonic()
        if worker is not None and worker.poll() is not None:
            if edge is not None:
                edge.kill()
                edge.wait(timeout=5)
                edge = None
            if worker.returncode in (0, 64):
                return worker.returncode
            host_failures = 1 if now - started > 300 else host_failures + 1
            if host_failures >= 5:
                return 1
            next_host = now + 2**host_failures
            print("Host stopped. Waiting before recovery.", flush=True)
            worker = None
        if worker is None and now >= next_host:
            if is_listening(port()):
                print("Control port occupied. Existing applications left alone.", flush=True)
                return 1
            worker = _spawn(
                [
                    sys.executable,
                    "-I",
                    "-m",
                    "smartsite_ai.tools.manual_session",
                    "child",
                    *host,
                ]
            )
            started = now
            print("Starting SmartSite host...", flush=True)
        if edge is not None and edge.poll() is not None:
            edge_failures = 1 if now - connected > 300 else edge_failures + 1
            next_edge = now + min(60, 2 ** min(edge_failures, 6))
            edge = None
            print("Tunnel stopped. Retrying without restarting AI.", flush=True)
        if (
            worker is not None
            and now >= next_edge
            and edge is None
            and is_listening(port())
            and not request.exists()
            and worker.poll() is None
        ):
            edge = _spawn(tunnel)
            connected = now
            print("Control port open. Tunnel started. Check video in SmartSite.", flush=True)
        time.sleep(0.25 if edge is None else 0.5)
    return 0


def run(root: Path, host: list[str], tunnel: list[str], port: Callable[[], int]) -> int:
    """Own this entire process tree until the foreground process exits."""
    lock = _lease(root)
    try:
        lock.acquire()
    except RuntimeError:
        print("Session already running or state directory unavailable.", flush=True)
        return 2
    # Keep the lease descriptor until process exit, alongside the Job handle.
    contain_operator()
    epoch = uuid4().hex
    temp = root / f"session-{epoch}"
    temp.write_text(epoch, encoding="ascii")
    temp.replace(root / "session")
    request = root / f"stop-{epoch}"
    try:
        return _loop(request, host, tunnel, port)
    finally:
        (root / "session").unlink(missing_ok=True)
        request.unlink(missing_ok=True)


def main() -> int:
    if sys.platform != "win32":
        raise SystemExit("Windows only")
    if sys.argv[1:2] == ["child"]:
        contain_operator()
        return subprocess.call(sys.argv[2:], stdin=subprocess.DEVNULL)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("start", "stop"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    root = args.directory.resolve(strict=True)
    if args.action == "stop":
        return stop(root)

    config = json.loads((root / "session.json").read_text(encoding="utf-8-sig"))
    host = [config["powershell"], "-NoProfile", "-NonInteractive", "-File", str(root / "Host.ps1")]
    tunnel = [
        config["cloudflared"],
        "tunnel",
        "--config",
        config["tunnelConfig"],
        "--protocol",
        "http2",
        "run",
    ]
    for path in (host[0], host[-1], tunnel[0], tunnel[3]):
        if not Path(path).is_absolute() or not Path(path).is_file():
            raise SystemExit("Missing session dependency")
    return run(root, host, tunnel, lambda: config["controlPort"])


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
