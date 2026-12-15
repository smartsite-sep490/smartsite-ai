"""Bounded latest-frame queue enforcing drop-stale backpressure and graceful closure."""

import asyncio
import time
from collections.abc import Callable

from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.ingestion.source import IngestionError


def _default_monotonic_clock() -> float:
    try:
        return asyncio.get_running_loop().time()
    except RuntimeError:
        return time.monotonic()


class QueueClosedError(IngestionError):
    """Raised when an operation is attempted on a closed BoundedFrameQueue."""


class BoundedFrameQueue:
    """Bounded FIFO queue that drops oldest frames when full to guarantee low-latency processing.

    In live video ingestion, queues must not grow unbounded when downstream consumers
    (e.g., neural network detectors) process slower than camera frame rates.
    This queue drops the stalest frame when capacity is reached and records monotonic
    dropped metrics.

    When closed, pending and future getters are unblocked and raise QueueClosedError.
    """

    def __init__(
        self,
        maxsize: int = 5,
        *,
        monotonic_clock: Callable[[], float] | None = None,
    ) -> None:
        if maxsize < 1:
            raise ValueError(f"maxsize must be at least 1, got {maxsize}")
        self._maxsize = maxsize
        self._monotonic_clock = monotonic_clock or _default_monotonic_clock
        self._queue: asyncio.Queue[tuple[FrameEnvelope, float]] = asyncio.Queue(maxsize=maxsize)
        self._enqueued_count = 0
        self._dequeued_count = 0
        self._dropped_count = 0
        self._closed = False
        self._close_event = asyncio.Event()

    @property
    def maxsize(self) -> int:
        return self._maxsize

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def enqueued_count(self) -> int:
        return self._enqueued_count

    @property
    def dequeued_count(self) -> int:
        return self._dequeued_count

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    def close(self) -> None:
        """Mark queue as closed and awaken all pending getters with QueueClosedError."""
        if not self._closed:
            self._closed = True
            self._close_event.set()

    def put(self, frame: FrameEnvelope) -> FrameEnvelope | None:
        """Put a frame envelope into the queue.

        If the queue is full, the oldest stale frame is dropped and returned.

        Raises:
            QueueClosedError: If the queue is already closed.
        """
        if self._closed:
            raise QueueClosedError("Cannot put into a closed queue")

        enqueued_monotonic = self._monotonic_clock()
        dropped: FrameEnvelope | None = None
        if self._queue.full():
            try:
                dropped, _ = self._queue.get_nowait()
                self._dropped_count += 1
            except asyncio.QueueEmpty:
                dropped = None

        self._queue.put_nowait((frame, enqueued_monotonic))
        self._enqueued_count += 1
        return dropped

    async def _get_entry(self) -> tuple[FrameEnvelope, float]:
        """Asynchronously retrieve the next available (frame, enqueued_monotonic) entry."""
        # First drain any already available items
        if not self._queue.empty():
            entry = self._queue.get_nowait()
            self._dequeued_count += 1
            return entry

        if self._closed:
            raise QueueClosedError("Queue is closed")

        queue_task = asyncio.create_task(self._queue.get())
        close_task = asyncio.create_task(self._close_event.wait())

        try:
            done, _ = await asyncio.wait(
                [queue_task, close_task],
                return_when=asyncio.FIRST_COMPLETED,
            )
            if queue_task in done:
                entry = queue_task.result()
                self._dequeued_count += 1
                return entry

            raise QueueClosedError("Queue is closed")
        finally:
            # Own both children through cleanup without swallowing caller cancellation.
            for task in (queue_task, close_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(queue_task, close_task, return_exceptions=True)

    async def get(self) -> FrameEnvelope:
        """Asynchronously retrieve the next available frame envelope.

        Raises:
            QueueClosedError: If queue is closed or closed while waiting.
        """
        frame, _ = await self._get_entry()
        return frame

    async def get_with_enqueued_monotonic(self) -> tuple[FrameEnvelope, float]:
        """Asynchronously retrieve the next frame envelope and its local enqueue timestamp.

        Raises:
            QueueClosedError: If queue is closed or closed while waiting.
        """
        return await self._get_entry()

    def get_nowait(self) -> FrameEnvelope:
        """Retrieve the next frame envelope synchronously without waiting.

        Raises:
            QueueClosedError: If queue is empty and closed.
            asyncio.QueueEmpty: If the queue is empty and not closed.
        """
        if self._queue.empty():
            if self._closed:
                raise QueueClosedError("Queue is closed")
            raise asyncio.QueueEmpty
        frame, _ = self._queue.get_nowait()
        self._dequeued_count += 1
        return frame

    def qsize(self) -> int:
        return self._queue.qsize()

    def empty(self) -> bool:
        return self._queue.empty()

    def full(self) -> bool:
        return self._queue.full()

    def clear(self) -> None:
        """Drain all current frames from queue without altering monotonic counters."""
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break


class PreviewFrameQueue:
    """Single-frame observer lane; source invalidation also fences pending getters."""

    def __init__(self) -> None:
        self._current = BoundedFrameQueue(maxsize=1)
        self._revision = 0
        self._session_id: str | None = None
        self._closed = False
        self._enqueued_count = 0
        self._dequeued_count = 0
        self._dropped_count = 0

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def session_id(self) -> str | None:
        """Latest source session admitted, including frames waiting for encoding."""
        return self._session_id

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def enqueued_count(self) -> int:
        return self._enqueued_count

    @property
    def dequeued_count(self) -> int:
        return self._dequeued_count

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    def put(self, frame: FrameEnvelope) -> FrameEnvelope | None:
        dropped = self._current.put(frame)
        self._session_id = str(frame.session_id)
        self._enqueued_count += 1
        self._dropped_count += int(dropped is not None)
        return dropped

    def empty(self) -> bool:
        return self._current.empty()

    def clear(self) -> None:
        self._revision += 1
        self._session_id = None
        previous = self._current
        if not self._closed:
            self._current = BoundedFrameQueue(maxsize=1)
        previous.clear()
        previous.close()

    def close(self) -> None:
        self._closed = True
        self.clear()

    async def get(self) -> FrameEnvelope:
        while True:
            current = self._current
            try:
                frame = await current.get()
            except QueueClosedError:
                if self._closed:
                    raise
                continue
            if self.is_closed:
                raise QueueClosedError("Preview queue is closed")
            if current is self._current:
                self._dequeued_count += 1
                return frame
            # The old generation may have dequeued pixels before clear(). Retry
            # against the replacement queue, retaining its first fresh frame.
