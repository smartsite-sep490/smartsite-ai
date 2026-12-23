"""Share one detector across cameras and prioritize durable inference over preview."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable
from typing import Literal

from smartsite_ai.inference.models import DetectionBatch
from smartsite_ai.inference.protocol import DetectorProtocol, preliminary_inference
from smartsite_ai.ingestion.envelope import FrameEnvelope


def runner_requires_serialization(runner: object) -> bool:
    """Serialize unless the loaded runner explicitly proves concurrent access safe."""

    return getattr(runner, "concurrent_inference_safe", False) is not True


class SerializingDetector:
    """Hold one detector call at a time, including work dispatched to a thread."""

    def __init__(self, detector: DetectorProtocol) -> None:
        self._detector = detector
        self._lock = asyncio.Lock()

    async def detect(self, frame: FrameEnvelope) -> DetectionBatch:
        async with self._lock:
            return await self._detector.detect(frame)


class _DurableLaneDetector:
    def __init__(self, lane: PriorityDetectorLane) -> None:
        self._lane = lane

    async def detect(self, frame: FrameEnvelope) -> DetectionBatch:
        return await self._lane.detect_durable(frame)


class PriorityDetectorLane:
    """Serialize single-GPU access with strict FIFO priority for durable detection.

    Preliminary object preview executes only when durable detection is idle and no
    durable caller is waiting, yielding or skipping cleanly whenever durable demand
    arrives.
    """

    def __init__(self, detector: DetectorProtocol) -> None:
        self._detector = detector
        self._active_kind: Literal["durable", "preliminary"] | None = None
        self._durable_waiters: deque[asyncio.Future[bool]] = deque()
        self._preview_waiters: deque[asyncio.Future[bool]] = deque()

    def has_durable_demand(self) -> bool:
        return self._active_kind == "durable" or bool(self._durable_waiters)

    def durable_detector(self) -> DetectorProtocol:
        return _DurableLaneDetector(self)

    def _reject_preview_waiters(self) -> None:
        while self._preview_waiters:
            waiter = self._preview_waiters.popleft()
            if not waiter.done():
                waiter.set_result(False)

    def _release(self) -> None:
        while self._durable_waiters:
            waiter = self._durable_waiters.popleft()
            if not waiter.done():
                self._active_kind = "durable"
                waiter.set_result(True)
                return
        while self._preview_waiters:
            waiter = self._preview_waiters.popleft()
            if not waiter.done():
                self._active_kind = "preliminary"
                waiter.set_result(True)
                return
        self._active_kind = None

    async def _acquire_durable(self) -> None:
        self._reject_preview_waiters()
        if self._active_kind is None:
            self._active_kind = "durable"
            return
        fut: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        self._durable_waiters.append(fut)
        try:
            await fut
        except BaseException:
            if fut in self._durable_waiters:
                self._durable_waiters.remove(fut)
            elif not fut.cancelled() and fut.done() and fut.result():
                self._release()
            raise

    async def detect_durable(self, frame: FrameEnvelope) -> DetectionBatch:
        """Execute one durable detection ahead of any waiting preliminary preview work."""
        await self._acquire_durable()
        try:
            return await self._detector.detect(frame)
        finally:
            self._release()

    async def detect(self, frame: FrameEnvelope) -> DetectionBatch:
        """Fulfill DetectorProtocol directly using the high-priority durable lane."""
        return await self.detect_durable(frame)

    async def try_detect_preliminary(
        self,
        frame: FrameEnvelope,
        *,
        select_frame: Callable[[], FrameEnvelope | None] | None = None,
    ) -> DetectionBatch | None:
        """Execute preliminary preview detection if GPU is free of durable demand."""
        if self.has_durable_demand():
            return None
        if self._active_kind is not None:
            fut: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
            self._preview_waiters.append(fut)
            try:
                granted = await fut
            except BaseException:
                if fut in self._preview_waiters:
                    self._preview_waiters.remove(fut)
                elif not fut.cancelled() and fut.done() and fut.result():
                    self._release()
                raise
            if not granted:
                return None
            if self._durable_waiters:
                self._release()
                return None
        else:
            self._active_kind = "preliminary"
        token = preliminary_inference.set(True)
        try:
            # Other cameras can occupy the lane beyond the preview deadline.
            # Check after admission, under the same release guard as inference.
            if select_frame is not None:
                selected = select_frame()
                if selected is None:
                    return None
                frame = selected
            return await self._detector.detect(frame)
        finally:
            preliminary_inference.reset(token)
            self._release()


def share_detector(detector: DetectorProtocol, runner: object) -> DetectorProtocol:
    """Return the detector, wrapping it when the runner is not proven thread-safe."""

    if runner_requires_serialization(runner):
        return SerializingDetector(detector)
    return detector


__all__ = [
    "PriorityDetectorLane",
    "SerializingDetector",
    "runner_requires_serialization",
    "share_detector",
]
