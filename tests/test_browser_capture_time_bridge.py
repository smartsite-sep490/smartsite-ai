"""Bridge scheduling accounts for transit age before waiting on admission."""

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from test_tracked_bounded_detect_ahead import _make_fixture

from smartsite_ai.ingestion.queue import QueueClosedError
from smartsite_ai.processing_worker import HeadlessCameraProcessingWorker, TrackedCapturePolicy
from smartsite_ai.tracking.continuity import FrameContinuityPolicy


@pytest.mark.anyio
async def test_wan_aged_frame_bridges_without_waiting_another_local_interval(tmp_path):
    now = datetime.now(UTC)
    fix = await _make_fixture(tmp_path, clock=lambda: now)
    frame = fix.make_frame(1, captured_at=now - timedelta(seconds=1.5))
    policy = FrameContinuityPolicy(max_source_sequence_gap=64, max_capture_gap=timedelta(seconds=2))

    class Worker(HeadlessCameraProcessingWorker):
        async def _process_frame(self, source, **kwargs):
            # Model/admission is a separate tested boundary; stage one accepted capture.
            self._last_tracked_sequence = source.sequence_number
            self._last_frame_enqueued = False

        async def _wait_tracked_confirmation_for_capture(self, credential, **kwargs):
            if kwargs["last_sequence"] is None:
                return True
            return await super()._wait_tracked_confirmation_for_capture(credential, **kwargs)

    stream = SimpleNamespace(
        config=SimpleNamespace(is_live=True),
        get_frame=AsyncMock(side_effect=[frame, QueueClosedError("done")]),
    )
    worker = Worker(
        stream=stream,
        detector=SimpleNamespace(),
        pipeline=SimpleNamespace(),
        ppe_region_id="region",
        configurations=fix.store,
        outbox=fix.outbox,
        dispatcher=SimpleNamespace(),
        delivery_context_provider=fix.issue_context,
        tracked_capture=TrackedCapturePolicy(
            credential=fix.credential,
            site_id="00000000-0000-4000-8000-000000000077",
            profile_sha256="b" * 64,
            pending_seconds=30,
            predecessor_wait_seconds=10,
            max_pending=4,
            max_bytes=500_000,
            continuity_policy=policy,
        ),
        confirm_tracked_before_capture=True,
    )
    worker._live_staging_queue = asyncio.Queue(maxsize=2)
    worker._next_tracked_confirmation_seconds = AsyncMock(return_value=5.0)
    # There is unconfirmed delivery, but a staging slot remains available for a bridge.
    worker._live_staging_idle = lambda: False
    # A 1.5-second-old capture has already crossed the reviewed bridge interval.
    # Waiting a fresh local interval (~1.1s) would exceed its two-second continuity bound.
    processed, _ = await asyncio.wait_for(worker._capture_frames(), timeout=0.2)
    assert processed == 1
    assert stream.get_frame.await_count == 2
