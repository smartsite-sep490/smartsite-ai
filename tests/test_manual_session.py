"""Exercise a real Windows process tree, without a camera, cloud or GPU."""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows job objects")


def wait_for(condition):
    until = time.monotonic() + 25
    while time.monotonic() < until:
        if condition():
            return
        time.sleep(0.1)
    pytest.fail("manual session timed out")


@pytest.mark.parametrize("abrupt", [False, True])
def test_manual_session_recovers_and_stops(tmp_path: Path, abrupt):
    from smartsite_ai.tools.manual_session import is_listening

    child = tmp_path / "fixture.py"
    child.write_text(
        """import pathlib, socket, sys, subprocess, time, os
role = sys.argv[1]
if role == 'host':
    sock = socket.socket()
    sock.bind(('127.0.0.1',0))
    sock.listen()
    pathlib.Path('port').write_text(str(sock.getsockname()[1]))
    subprocess.Popen([sys.executable, __file__, 'leaf'])
with open(role, 'a') as out:
    print(os.getpid(), file=out)
while not pathlib.Path(role+'.crash').exists():
    time.sleep(.05)
pathlib.Path(role+'.crash').unlink()
sys.exit(42)
"""
    )
    launcher = tmp_path / "test.py"
    launcher.write_text(
        """from pathlib import Path
import sys,os,threading,time
def close():
    while not Path("close").exists():time.sleep(.05)
    os._exit(77)
if len(sys.argv)==1: threading.Thread(target=close,daemon=True).start()
from smartsite_ai.tools.manual_session import run, stop
root = Path.cwd()
if len(sys.argv)>1:
    sys.exit(stop(root))
def cmd(role):
    return [sys._base_executable, 'fixture.py', role]
sys.exit(run(root,cmd('host'),cmd('tunnel'),
             lambda:int(Path('port').read_text() or 0) if Path('port').exists() else 0))
"""
    )
    argv = [sys.executable, str(launcher)]

    def count(role):
        path = tmp_path / role
        return len(path.read_text().splitlines()) if path.exists() else 0

    def invoke(*args):
        return subprocess.run([*argv, *args], cwd=tmp_path, timeout=15).returncode

    assert invoke("stop") == 0
    process = subprocess.Popen(argv, cwd=tmp_path)
    try:
        wait_for(lambda: count("tunnel") == 1 and count("leaf") == 1)
        assert invoke() == 2
        (tmp_path / "tunnel.crash").touch()
        wait_for(lambda: count("tunnel") == 2)
        assert count("host") == 1
        (tmp_path / "host.crash").touch()
        wait_for(lambda: count("host") == 2 and count("leaf") == 2 and count("tunnel") >= 3)
        port = int((tmp_path / "port").read_text())
        assert is_listening(port)
        if abrupt:
            (tmp_path / "close").touch()
        else:
            assert invoke("stop") == 0
        assert process.wait(timeout=10) == (77 if abrupt else 0)
        wait_for(lambda: not is_listening(port))
        assert invoke("stop") == 0
        import ctypes

        for role in ("host", "leaf", "tunnel"):
            for pid in (tmp_path / role).read_text().splitlines():
                kernel = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel.OpenProcess.restype = ctypes.c_void_p
                raw = kernel.OpenProcess(0x100000, False, int(pid))
                if raw:
                    handle = ctypes.c_void_p(raw)
                    try:
                        assert kernel.WaitForSingleObject(handle, 3000) == 0
                    finally:
                        kernel.CloseHandle(handle)
                else:
                    assert ctypes.get_last_error() == 87
    finally:
        if process.poll() is None:
            invoke("stop")
            process.wait(timeout=10)
