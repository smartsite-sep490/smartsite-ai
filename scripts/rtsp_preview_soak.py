"""Loopback-only RTSP/TCP soak. No inference consumer, credentials or image files."""

import asyncio
import json
import re
import struct
import sys
from fractions import Fraction

import av
import numpy as np

from smartsite_ai.ingestion.config import StreamConfig
from smartsite_ai.ingestion.opencv_source import OpenCvFrameSource
from smartsite_ai.ingestion.queue import PreviewFrameQueue
from smartsite_ai.ingestion.rtsp_probe import multi_camera_probe
from smartsite_ai.ingestion.status import StreamState
from smartsite_ai.ingestion.worker import StreamWorker
from smartsite_ai.runtime.media_preview import CameraPreviewObserver


def pictures():
    codec = av.CodecContext.create("libx264", "w")
    codec.width, codec.height = 320, 180
    codec.pix_fmt = "yuv420p"
    codec.time_base = Fraction(1, 10)
    codec.options = {"preset": "ultrafast", "tune": "zerolatency", "g": "10"}
    for i in range(10):
        img = np.zeros((180, 320, 3), dtype=np.uint8)
        img[:, i * 30 : i * 30 + 16] = 180
        frame = av.VideoFrame.from_ndarray(img, format="bgr24")
        frame.pts = i
        (packet,) = codec.encode(frame)
        units = re.split(rb"\x00\x00\x00?\x01", bytes(packet))[1:]
        assert units and max(map(len, units)) < 1400
        yield units


async def serve(reader, writer, frames, stalled=None):
    try:
        async with asyncio.timeout(10):
            while True:
                req = (await reader.readuntil(b"\r\n\r\n")).decode("ascii")
                method = req.split()[0]
                seq = re.search(r"CSeq: (\d+)", req)[1]
                body = ""
                fields = "Session: 12345\r\n"
                if method == "OPTIONS":
                    fields = "Public: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN\r\n"
                elif method == "DESCRIBE":
                    body = (
                        "v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=fixture\r\nt=0 0\r\n"
                        "m=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\n"
                        "a=fmtp:96 packetization-mode=1\r\na=control:trackID=0\r\n"
                    )
                    fields = "Content-Type: application/sdp\r\n"
                elif method == "SETUP":
                    fields += "Transport: RTP/AVP/TCP;unicast;interleaved=0-1\r\n"
                elif method != "PLAY":
                    return
                writer.write(
                    (
                        f"RTSP/1.0 200 OK\r\nCSeq: {seq}\r\n{fields}"
                        f"Content-Length: {len(body)}\r\n\r\n{body}"
                    ).encode()
                )
                await writer.drain()
                if method == "PLAY":
                    break
        n = 0
        i = 0
        while not reader.at_eof() and not writer.is_closing():
            if stalled is not None and "/stall " in req and i == 40 and not stalled.is_set():
                # Keep the socket connected but stop delivering RTP once.
                stalled.set()
                await reader.read()
                return
            units = frames[i % 10]
            for k, unit in enumerate(units):
                marker = 224 if k == len(units) - 1 else 96
                writer.write(
                    struct.pack(
                        "!BBHBBHII", 36, 0, len(unit) + 12, 128, marker, n % 65536, i * 9000, 42
                    )
                    + unit
                )
                n += 1
            await writer.drain()
            i += 1
            await asyncio.sleep(0.1)
    except (ConnectionError, asyncio.IncompleteReadError):
        pass
    finally:
        writer.close()


def camera(port, key):
    return StreamConfig(
        stream_id=key,
        camera_external_id=key,
        source_url=f"rtsp://127.0.0.1:{port}/{key}",
        is_live=True,
        max_queue_size=2,
    )


async def measure(config, seconds):
    key = config.stream_id
    queue = PreviewFrameQueue()
    stream = StreamWorker(config, source=OpenCvFrameSource(config), preview_frames=queue)
    view = CameraPreviewObserver(
        key, queue, source_kind="LIVE", is_streaming=lambda: stream.state == StreamState.STREAMING
    )
    event = asyncio.Event()
    view.subscribe(event)
    now = asyncio.get_running_loop().time
    start = now()
    first = start
    previous = None
    gap = 0.0
    count = 0
    await view.start()
    try:
        await stream.start()
        while previous is None or now() - first < seconds:
            await asyncio.wait_for(event.wait(), timeout=8)
            event.clear()
            packet = view.latest()
            if packet is None:
                raise RuntimeError("No fresh JPEG")
            current = now()
            if previous is None:
                first = current
                session = packet["sessionId"]
                sequence = -1
            else:
                gap = max(gap, current - previous)
            if session != packet["sessionId"] or int(packet["sequenceNumber"]) <= sequence:
                raise RuntimeError("Interrupted capture sequence")
            sequence = int(packet["sequenceNumber"])
            previous = current
            count += 1
            if count % 300 == 1:
                print(key, count, round(first - start, 3), round(gap, 3), flush=True)
        snapshot = view.configuration_image()
        if not snapshot or snapshot["frame"]["sessionId"] != session:
            raise RuntimeError("Missing setup image")
        return dict(
            camera=key,
            frames=count,
            seconds=previous - first,
            first=first - start,
            gap=gap,
            dropped=stream.queue.dropped_count,
        )
    finally:
        view.unsubscribe(event)
        await stream.stop()
        await view.stop()


async def recover(config, stalled):
    queue = PreviewFrameQueue()
    stream = StreamWorker(
        config, source=OpenCvFrameSource(config, live_read_attempts=3), preview_frames=queue
    )
    view = CameraPreviewObserver(
        "stall",
        queue,
        source_kind="LIVE",
        is_streaming=lambda: stream.state == StreamState.STREAMING,
    )
    now = asyncio.get_running_loop().time
    await view.start()
    try:
        async with asyncio.timeout(25):
            await stream.start()
            await stalled.wait()
            start = now()
            first = view.latest()
            if not first:
                raise RuntimeError("First session never delivered a JPEG")
            while view.latest() is not None:
                await asyncio.sleep(0.02)
            expired = now() - start
            while True:
                await asyncio.sleep(0.02)
                current = view.latest()
                if current and current["sessionId"] == first["sessionId"]:
                    raise RuntimeError("Retired session published stale pixels after timeout")
                if current:
                    snapshot = view.configuration_image()
                    if snapshot and snapshot["frame"]["sessionId"] == current["sessionId"]:
                        print(json.dumps(dict(expired=expired, recovered=now() - start)))
                        return int(expired > 2.2)
    finally:
        await stream.stop()
        await view.stop()


async def main(seconds, *, stall=False, peers=2):
    frames = list(pictures())
    stalled = asyncio.Event() if stall else None
    async with await asyncio.start_server(
        lambda r, w: serve(r, w, frames, stalled), "127.0.0.1", 0
    ) as server:
        port = server.sockets[0].getsockname()[1]
        healthy = [camera(port, key) for key in ("cam-a", "cam-b")[:peers]]
        target = camera(port, "stall") if stall else None
        configs = healthy + ([target] if target else [])
        with multi_camera_probe(configs):
            async with asyncio.TaskGroup() as group:
                feeds = [group.create_task(measure(config, seconds)) for config in healthy]
                recovery = group.create_task(recover(target, stalled)) if target else None
        results = [feed.result() for feed in feeds]
        if results:
            print(json.dumps(results))
        failed = any(r["gap"] > 2 or r["first"] > 5 or not r["dropped"] for r in results)
        return int(failed or (recovery is not None and recovery.result() != 0))


if __name__ == "__main__":
    if sys.argv[1:] == ["--stall"]:
        raise SystemExit(asyncio.run(main(0, stall=True, peers=0)))
    if sys.argv[1:] == ["--isolation"]:
        raise SystemExit(asyncio.run(main(30, stall=True)))
    raise SystemExit(asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 1800)))
