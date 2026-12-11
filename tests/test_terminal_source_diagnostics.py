import asyncio
import json

import pytest

from smartsite_ai.processing_worker import ProcessingWorkerResult, ProcessingWorkerSourceError
from smartsite_ai.runtime.supervisor import (
    CameraSession,
    RuntimeReport,
    report_payload,
    supervise_sessions,
)
from smartsite_ai.tools.source_operator import _sanitize_runtime_outcome


class _StoppedPoller:
    async def run(self, stop: asyncio.Event) -> None:
        await stop.wait()


@pytest.mark.anyio
async def test_terminal_source_diagnostics_survive_supervisor_and_private_report_sanitizer():
    class Worker:
        async def run(self) -> ProcessingWorkerResult:
            raise ProcessingWorkerSourceError(
                "SOURCE_STREAM_ERROR",
                source_error_reason="connection_closed_eof",
                frames_processed=17,
                events_enqueued=4,
            )

    outcomes = await supervise_sessions(
        (CameraSession("stream", "CAM", Worker(), _StoppedPoller()),)
    )
    payload = report_payload(RuntimeReport(outcomes, model_loaded=True, model_closed=True))
    clean = _sanitize_runtime_outcome(payload, expected_camera_external_id="CAM")
    assert clean is not None
    row = clean["cameras"][0]
    assert row == {
        "streamId": "stream",
        "cameraExternalId": "CAM",
        "status": "failed",
        "framesProcessed": 17,
        "eventsEnqueued": 4,
        "errorClass": "ProcessingWorkerSourceError",
        "reasonCode": "SOURCE_STREAM_ERROR",
        "sourceErrorReason": "connection_closed_eof",
    }


@pytest.mark.parametrize("reason", ["rtsp://u:p@host", "MemoryError: secret", "", None, {}, True])
def test_private_report_drops_unallowlisted_source_reason(reason):
    payload = {
        "cameras": [
            {
                "status": "failed",
                "errorClass": "ProcessingWorkerSourceError",
                "reasonCode": "SOURCE_STREAM_ERROR",
                "sourceErrorReason": reason,
            }
        ]
    }
    clean = _sanitize_runtime_outcome(payload)
    assert clean is not None
    assert "sourceErrorReason" not in clean["cameras"][0]
    assert "secret" not in json.dumps(clean)
    assert "rtsp" not in json.dumps(clean)


@pytest.mark.parametrize(
    "error_class,reason_code",
    [
        ("RuntimeError", "SOURCE_STREAM_ERROR"),
        ("ProcessingWorkerSourceError", "TRACKED_CONTEXT_MISMATCH"),
    ],
)
def test_source_reason_is_only_emitted_for_terminal_capture_failure(error_class, reason_code):
    clean = _sanitize_runtime_outcome(
        {
            "cameras": [
                {
                    "status": "failed",
                    "errorClass": error_class,
                    "reasonCode": reason_code,
                    "sourceErrorReason": "read_error",
                }
            ]
        }
    )
    assert clean is not None
    assert "sourceErrorReason" not in clean["cameras"][0]


@pytest.mark.parametrize("count", [-1, 1.5, True, "2"])
def test_source_failure_rejects_invalid_measured_counts(count):
    with pytest.raises(ValueError, match="Invalid processing work counts"):
        ProcessingWorkerSourceError("SOURCE_STREAM_ERROR", frames_processed=count)
