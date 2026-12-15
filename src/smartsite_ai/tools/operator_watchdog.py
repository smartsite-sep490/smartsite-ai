"""Local liveness probes for a contained operator, independent of camera traffic."""

import asyncio
import mmap
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Lock, Thread
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import uvicorn

STALL_EXIT = 73
HEARTBEAT_ENV = "SMARTSITE_OPERATOR_HEARTBEAT"


def maintenance_requested(state: Path) -> bool:
    """Block destructive recovery as well as launches when the marker is unreadable."""
    try:
        (state / "PAUSE_SUPERVISOR").lstat()
    except FileNotFoundError:
        return False
    except OSError:
        pass  # An unreadable maintenance state must not trigger termination.
    return True


@contextmanager
def watch_predictions(
    timeout: float, *, state: Path | None = None, terminate: Callable[[int], object] = os._exit
) -> Iterator[None]:
    """Dedicated inference child only. Never unlock a GPU lane with work still running."""
    from smartsite_ai.inference.execution import prediction_guard

    stopped = Event()
    lock = Lock()
    active: dict[object, int] = {}

    @contextmanager
    def guard() -> Iterator[None]:
        key = object()
        with lock:
            active[key] = 0
        try:
            yield
        finally:
            with lock:
                del active[key]

    def monitor() -> None:
        # First observation establishes a baseline. Require four subsequent
        # waits on the very same call so a laptop suspend counts at most once.
        while not stopped.wait(timeout / 4):
            paused = state is not None and maintenance_requested(state)
            with lock:
                for key, ticks in active.items():
                    if paused:
                        active[key] = 0
                        continue
                    if ticks >= 4 and not stopped.is_set():
                        terminate(STALL_EXIT)
                        return
                    active[key] = ticks + 1

    thread = Thread(target=monitor, name="prediction-watchdog", daemon=True)
    thread.start()
    token = prediction_guard.set(guard)
    try:
        yield
    finally:
        prediction_guard.reset(token)
        stopped.set()
        thread.join()


@contextmanager
def watch_serving_loop(
    server: "uvicorn.Server",
    state: Path,
    timeout: float,
    *,
    terminate: Callable[[int], object] = os._exit,
) -> Iterator[None]:
    """Only the contained process can safely exit without draining descendants."""
    loop = asyncio.get_running_loop()
    stopped = Event()
    answered = Event()

    def serving() -> bool:
        if not server.started or server.should_exit or server.force_exit:
            return False
        return not maintenance_requested(state)

    def monitor() -> None:
        pending = False
        misses = 0
        # Count separate waits, not wall time. One long host suspend is not a stall.
        while not stopped.wait(timeout / 4):
            if not serving():
                misses = 0
                continue
            if pending and not answered.is_set():
                misses += 1
                if misses >= 4 and serving() and not stopped.is_set() and not answered.is_set():
                    terminate(STALL_EXIT)
                    return
                continue
            misses = 0
            answered.clear()
            loop.call_soon_threadsafe(answered.set)
            pending = True

    thread = Thread(target=monitor, name="operator-watchdog", daemon=True)
    tag = os.environ.pop(HEARTBEAT_ENV, None)
    pulse = mmap.mmap(-1, 1, tagname=tag) if tag and os.name == "nt" else None
    timer = None

    def tick() -> None:
        nonlocal timer
        if pulse is not None:
            # Zero disarms the outer watchdog during startup and shutdown.
            live = server.started and not server.should_exit and not server.force_exit
            pulse[0] = (pulse[0] % 255) + 1 if live else 0
            # Avoid counter wrap between slow samples even at a 3600 s timeout.
            timer = loop.call_later(max(1.0, timeout / 8) if live else 1.0, tick)

    try:
        tick()
        thread.start()
        yield
    finally:
        stopped.set()
        if timer is not None:
            timer.cancel()
        if pulse is not None:
            pulse[0] = 0
            pulse.close()
        if thread.ident is not None:
            thread.join()
