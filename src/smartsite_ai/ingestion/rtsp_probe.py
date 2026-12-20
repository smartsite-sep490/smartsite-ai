"""Fixed FFmpeg probe budget for a dedicated multi-RTSP process."""

import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

from smartsite_ai.ingestion.config import StreamConfig

_OPTIONS = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
_FAST = "rtsp_flags;prefer_tcp|analyzeduration;500000|probesize;32768"


@contextmanager
def multi_camera_probe(sources: Sequence[StreamConfig]) -> Iterator[None]:
    """Set once before opening sources, never from a capture thread or shared host."""
    if (
        len(sources) < 2
        or _OPTIONS in os.environ
        or os.environ.get("SMARTSITE_AI_FAST_RTSP_PROBE", "1") != "1"
        or not all(
            config.is_live and config.get_raw_source_url().lower().startswith("rtsp://")
            for config in sources
        )
    ):
        yield
        return

    # FFmpeg probes can serialize inside OpenCV. Keep transport fallback and
    # leave the preset in scope for reconnects until all workers have stopped.
    native = None
    key = _OPTIONS.encode("ascii")
    if os.name == "nt":
        # Some Windows OpenCV wheels read the legacy CRT's private environment.
        # Python updates the UCRT. Set both before starting any capture threads.
        import ctypes

        native = ctypes.CDLL("msvcrt.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
        native.getenv.restype = ctypes.c_char_p
        native.getenv.argtypes = native._putenv.argtypes = [ctypes.c_char_p]
        if native.getenv(key) is not None:
            yield
            return

    os.environ[_OPTIONS] = _FAST
    try:
        if native is not None and native._putenv(key + b"=" + _FAST.encode("ascii")):
            raise OSError("Could not set the Windows RTSP probe budget")
        yield
    finally:
        if native is not None and native.getenv(key) == _FAST.encode("ascii"):
            native._putenv(key + b"=")
        if os.environ.get(_OPTIONS) == _FAST:
            os.environ.pop(_OPTIONS, None)
