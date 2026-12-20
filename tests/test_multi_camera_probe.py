"""RTSP startup tuning belongs only to a dedicated multi-camera command."""

import os

import pytest

from smartsite_ai.ingestion.config import StreamConfig
from smartsite_ai.ingestion.rtsp_probe import multi_camera_probe


def source(key, scheme="rtsp"):
    return StreamConfig(
        stream_id=key,
        camera_external_id=key,
        source_url=f"{scheme}://127.0.0.1/{key}",
        is_live=True,
    )


OPTIONS = "OPENCV_FFMPEG_CAPTURE_OPTIONS"


def test_multi_camera_probe_restores_on_failure(monkeypatch):
    monkeypatch.delenv(OPTIONS, raising=False)
    monkeypatch.delenv("SMARTSITE_AI_FAST_RTSP_PROBE", raising=False)
    with pytest.raises(RuntimeError, match="stop"), multi_camera_probe([source("a"), source("b")]):
        assert os.environ[OPTIONS] == "rtsp_flags;prefer_tcp|analyzeduration;500000|probesize;32768"
        raise RuntimeError("stop")
    assert OPTIONS not in os.environ


def test_probe_preserves_single_mixed_and_operator_settings(monkeypatch):
    monkeypatch.delenv(OPTIONS, raising=False)
    monkeypatch.delenv("SMARTSITE_AI_FAST_RTSP_PROBE", raising=False)
    sources = [source("a"), source("b")]
    for configs in (sources[:1], [source("a"), source("b", "http")]):
        with multi_camera_probe(configs):
            assert OPTIONS not in os.environ
    monkeypatch.setenv("SMARTSITE_AI_FAST_RTSP_PROBE", "0")
    with multi_camera_probe(sources):
        assert OPTIONS not in os.environ
    monkeypatch.delenv("SMARTSITE_AI_FAST_RTSP_PROBE")
    monkeypatch.setenv(OPTIONS, "rtsp_transport;udp")
    with multi_camera_probe(sources):
        assert os.environ[OPTIONS] == "rtsp_transport;udp"
    assert os.environ[OPTIONS] == "rtsp_transport;udp"


@pytest.mark.skipif(os.name != "nt", reason="Windows FFmpeg runtime")
def test_probe_visible_to_windows_native_decoder(monkeypatch):
    import ctypes

    native = ctypes.CDLL("msvcrt.dll", winmode=0x800)
    native.getenv.restype = ctypes.c_char_p
    key = OPTIONS.encode("ascii")
    original = native.getenv(key)
    monkeypatch.delenv("SMARTSITE_AI_FAST_RTSP_PROBE", raising=False)
    with multi_camera_probe([source("a"), source("b")]):
        if original is None and OPTIONS in os.environ:
            assert native.getenv(key) == os.environ[OPTIONS].encode("ascii")
        else:
            assert native.getenv(key) == original
    assert native.getenv(key) == original
