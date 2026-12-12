from pathlib import Path

import pytest

from smartsite_ai.runtime.supervisor import CameraOutcome, RuntimeReport
from smartsite_ai.tools import run_camera_runtime as cli


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("reason", "expected"),
    [("timeout", 71), ("authentication_failed", 72), ("read_error", 73), ("secret", 70)],
)
async def test_browser_child_failure_code_is_private_and_bounded(
    monkeypatch: pytest.MonkeyPatch, reason: str, expected: int
) -> None:
    async def fake_report(*args: object, **kwargs: object) -> RuntimeReport:
        return RuntimeReport(
            (
                CameraOutcome(
                    "s",
                    "c",
                    "failed",
                    reason_code="SOURCE_STREAM_ERROR",
                    source_error_reason=reason,
                ),
            ),
            True,
            True,
        )

    monkeypatch.setattr(cli, "_run_manifest_report", fake_report)
    monkeypatch.setenv("SMARTSITE_BROWSER_CHILD_DIAGNOSTICS", "1")
    assert await cli.run_manifest(Path("m"), browser_reader_assignment_file=Path("a")) == expected
    assert await cli.run_manifest(Path("m")) == 1
    monkeypatch.delenv("SMARTSITE_BROWSER_CHILD_DIAGNOSTICS")
    assert await cli.run_manifest(Path("m"), browser_reader_assignment_file=Path("a")) == 1
