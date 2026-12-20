"""Offline Task Scheduler preparation. No registration, elevation or real account."""

import os
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest
from test_source_operator import _operator_bundle

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows Task Scheduler XML")
SCRIPT = Path(__file__).resolve().parents[1] / "deploy" / "Prepare-SourceHostTask.ps1"


def test_prepare_disabled_boot_task(tmp_path):
    private = tmp_path / "private & local"
    private.mkdir()
    profile, doc, _ = _operator_bundle(private)
    state = Path(doc["stateDirectory"])
    output = tmp_path / "test.xml"

    current_sid = subprocess.check_output(
        [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "[Security.Principal.WindowsIdentity]::GetCurrent().User.Value",
        ],
        text=True,
    ).strip()
    if not current_sid.startswith("S-1-5-21-"):
        pytest.skip("Needs a Windows user SID to validate the disabled task")

    def prepare(sid=current_sid):
        return subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-File",
                str(SCRIPT),
                "-OperatorProfile",
                str(profile),
                "-OperatorSid",
                sid,
                "-OutputFile",
                str(output),
                "-Interpreter",
                sys.executable,
            ],
            capture_output=True,
            timeout=40,
        )

    assert prepare("S-1-5-18").returncode != 0
    assert not output.exists()
    assert prepare("S-1-5-21-123-456-789-1010").returncode != 0
    assert not output.exists()
    marker = state / "PAUSE_SUPERVISOR"
    marker.touch()
    assert prepare().returncode != 0
    assert marker.exists() and not output.exists()
    marker.unlink()
    for name in ("scheduled-attempt-1", "scheduled-halted"):
        stale = state / name
        stale.mkdir()
        assert prepare().returncode != 0
        assert stale.is_dir() and not output.exists()
        stale.rmdir()
    result = prepare()
    assert result.returncode == 0, result.stderr
    root = ElementTree.parse(output)
    ns = {"": "http://schemas.microsoft.com/windows/2004/02/mit/task"}
    assert root.findtext("Settings/Enabled", namespaces=ns) == "false"
    assert root.findtext("Principals/Principal/LogonType", namespaces=ns) == "Password"
    assert root.findtext("Actions/Exec/Command", namespaces=ns) == sys.executable
    args = root.findtext("Actions/Exec/Arguments", namespaces=ns)
    assert f'--retry-directory "{state}" --profile "{profile}"' in args
    output.write_bytes(b"keep")
    assert prepare().returncode != 0
    assert output.read_bytes() == b"keep"
