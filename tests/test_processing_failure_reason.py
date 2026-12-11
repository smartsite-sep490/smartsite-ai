"""Terminal diagnostics distinguish source failure from tracked-policy failure safely."""

from __future__ import annotations

import json

import pytest
from test_multi_camera_runtime import _StopPoller

from smartsite_ai.processing_worker import ProcessingWorkerSourceError
from smartsite_ai.runtime.supervisor import (
    CameraSession,
    RuntimeReport,
    report_payload,
    supervise_sessions,
)
from smartsite_ai.tools.source_operator import _sanitize_runtime_outcome


@pytest.mark.anyio
@pytest.mark.parametrize(
    "reason",
    [
        "SOURCE_STREAM_ERROR",
        "SOURCE_NO_PROCESSABLE_FRAME",
        "TRACKED_POLICY_REQUIRED",
        "TRACKED_CONTEXT_MISMATCH",
    ],
)
async def test_terminal_failure_reason_survives_report_and_private_outcome(reason: str) -> None:
    class FailedWorker:
        async def run(self):
            raise ProcessingWorkerSourceError(reason)

    outcomes = await supervise_sessions(
        (CameraSession("synthetic-stream", "synthetic-camera", FailedWorker(), _StopPoller()),)
    )
    payload = report_payload(RuntimeReport(outcomes, model_loaded=True, model_closed=True))
    assert payload["cameras"][0]["reasonCode"] == reason
    assert _sanitize_runtime_outcome(payload)["cameras"][0]["reasonCode"] == reason


@pytest.mark.parametrize("reason", ["secret-canary", "rtsp://secret:password@camera", 7, None])
def test_private_outcome_drops_unknown_reason_and_exception_messages(reason: object) -> None:
    payload = {
        "cameras": [
            {
                "status": "failed",
                "errorClass": "ProcessingWorkerSourceError",
                "reasonCode": reason,
                "message": "secret-canary rtsp://secret:password@camera",
            }
        ]
    }
    result = _sanitize_runtime_outcome(payload)
    assert "reasonCode" not in result["cameras"][0]
    assert "secret-canary" not in json.dumps(result)
    assert "password" not in json.dumps(result)


def test_processing_failure_rejects_arbitrary_reason() -> None:
    with pytest.raises(ValueError, match="failure reason"):
        ProcessingWorkerSourceError("secret-canary")
