"""Opt-in pixel-free overlay-metadata stream on /v1/realtime/video-stream (overlayVersion=1)."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from uuid import UUID

import httpx
import pytest
from fastapi import FastAPI
from pydantic import SecretStr
from test_camera_media_observer import encoded, until
from test_policy_configuration_bundle import content as policy_content
from test_policy_configuration_bundle import packet as policy_packet
from test_processing_worker import _configuration

from smartsite_ai.camera_media_api import camera_media_router
from smartsite_ai.domain.observations import TechnicalObservationEvent
from smartsite_ai.domain.policy_configuration_bundle import CameraPolicyConfigurationBundle
from smartsite_ai.inference.models import DetectionBatch, NormalizedDetection
from smartsite_ai.inference.ppe_profiles import UNIFIED_PPE_15_PROFILE
from smartsite_ai.ingestion.queue import PreviewFrameQueue
from smartsite_ai.ingestion.testing import make_test_frame
from smartsite_ai.pipelines.analysis_frame import AnalysisFrame
from smartsite_ai.runtime.analysis_preview import (
    MAX_OVERLAY_METADATA_BYTES,
    AnalysisPreviewObserver,
    encode_overlay_metadata,
)
from smartsite_ai.runtime.media_preview import CameraPreviewObserver

_FORBIDDEN_IMAGE_KEYS = frozenset(
    {
        "imageDataUrl",
        "image",
        "imageBytes",
        "imageSha256",
        "jpeg",
        "jpegBase64",
        "dataUrl",
        "pixels",
        "frame",
        "bytes",
        "mediaVersion",
        "previewVersion",
        "schemaVersion",
    }
)


def _sample_event(
    frame,
    *,
    track_id: int = 7,
    ppe_items: tuple[tuple[str, str], ...] = (("HARD_HAT", "MISSING"), ("SAFETY_VEST", "PRESENT")),
    include_box: bool = True,
) -> TechnicalObservationEvent:
    person: dict[str, object] = {
        "type": "PERSON",
        "trackId": track_id,
        "confidence": 0.92,
    }
    if include_box:
        person["boundingBox"] = {
            "coordinateSpace": "NORMALIZED_0_1",
            "x1": 0.2,
            "y1": 0.15,
            "x2": 0.55,
            "y2": 0.85,
        }
    observations: list[dict[str, object]] = [person]
    for item, status in ppe_items:
        observations.append(
            {
                "type": "PPE",
                "trackId": track_id,
                "ppeItem": item,
                "status": status,
                "regionId": "22222222-2222-4222-8222-222222222222",
                "geometryVersion": 1,
            }
        )
    return TechnicalObservationEvent.create(
        event_id="11111111-1111-4111-8111-111111111111",
        camera_external_id=frame.camera_external_id,
        stream_session_id=str(frame.session_id),
        captured_at=frame.captured_at_iso,
        frame_dimensions={"width": frame.width, "height": frame.height},
        observations=observations,
    )


def _sample_raw_batch(frame) -> DetectionBatch:
    detections = tuple(
        NormalizedDetection(
            class_id=class_id,
            class_name=class_name,
            confidence=0.88,
            bounding_box={"x1": 0.2, "y1": 0.2, "x2": 0.5, "y2": 0.8},
        )
        for class_id, class_name in UNIFIED_PPE_15_PROFILE.class_map
    )
    return DetectionBatch.from_frame(
        frame,
        model_artifact_id="yolo11s-ppe-8fam-candidate-v1",
        model_version="test-v1",
        model_sha256="e" * 64,
        detections=detections,
    )


def test_encode_overlay_metadata_is_pixel_free_bounded_and_preserves_present_only_objects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import smartsite_ai.realtime as realtime_mod
    import smartsite_ai.runtime.jpeg_preview as jpeg_preview_mod

    def fail_jpeg(*_args, **_kwargs):
        raise AssertionError("JPEG encoder must never run for pixel-free overlay metadata")

    monkeypatch.setattr(jpeg_preview_mod, "encode_bgr24_jpeg_data_url", fail_jpeg)
    monkeypatch.setattr(realtime_mod, "encode_bgr24_jpeg_data_url", fail_jpeg)

    now = datetime.now(UTC)
    frame = make_test_frame(
        "overlay", 42, camera_external_id="CAM-GATE-01", captured_at=now
    ).model_copy(update={"width": 1920, "height": 1080, "payload": b"\x00" * (1920 * 1080 * 3)})
    event = _sample_event(frame)
    raw = _sample_raw_batch(frame)

    metadata = encode_overlay_metadata(
        AnalysisFrame(
            frame,
            event,
            _configuration(),
            "ppe",
            frozenset({(7, "HARD_HAT")}),
            occupied_zone_regions=frozenset({(7, "22222222-2222-4222-8222-222222222222")}),
            raw_detections=raw,
            zone_anchor="BOX_CENTER",
        )
    )

    assert metadata["type"] == "overlay-metadata"
    assert metadata["overlayVersion"] == 1
    assert metadata["sourceKind"] == "LIVE"
    assert metadata["cameraExternalId"] == "CAM-GATE-01"
    assert metadata["sessionId"] == str(frame.session_id)
    assert metadata["sequenceNumber"] == "42"
    assert metadata["capturedAt"] == frame.captured_at_iso
    assert (metadata["width"], metadata["height"]) == (1280, 720)
    assert metadata["zoneAnchor"] == "BOX_CENTER"
    assert _FORBIDDEN_IMAGE_KEYS.isdisjoint(metadata.keys())

    assert len(metadata["detections"]) == 1
    person = metadata["detections"][0]
    assert person["trackId"] == 7
    assert person["alertState"] == "CONFIRMED"
    assert person["confirmedMissingItems"] == ["HARD_HAT"]
    assert person["ppeStatus"]["HARD_HAT"] == "MISSING"
    assert person["ppeStatus"]["SAFETY_VEST"] == "PRESENT"
    assert "fullbody-Harness" not in person["ppeStatus"]
    assert "Lanyard-Hook" not in person["ppeStatus"]

    assert len(metadata["zoneDetections"]) == 1
    assert metadata["zoneDetections"][0]["active"] is True
    assert metadata["zoneDetections"][0]["regionId"] == "22222222-2222-4222-8222-222222222222"

    objects = metadata["modelObjects"]
    assert objects["scope"] == "OBJECT_DETECTION_ONLY"
    assert (13, "fullbody-Harness") in [
        (d["classId"], d["className"]) for d in objects["detections"]
    ]
    assert (14, "Lanyard-Hook") in [(d["classId"], d["className"]) for d in objects["detections"]]

    serialized = json.dumps(metadata, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    assert len(serialized) <= MAX_OVERLAY_METADATA_BYTES


def test_encode_overlay_metadata_keeps_required_contract_ppe_keys_when_policy_disables_ppe() -> (
    None
):
    value = policy_content()
    value["cameraPpePolicy"] = {"mode": "DISABLED", "reason": "Camera PPE policy disabled for test"}
    value["regions"] = []
    configuration = CameraPolicyConfigurationBundle.from_wire_bytes(policy_packet(value))
    frame = make_test_frame("overlay", 5, camera_external_id=configuration.camera_external_id)
    event = _sample_event(frame, ppe_items=(("HARD_HAT", "MISSING"), ("SAFETY_VEST", "PRESENT")))

    metadata = encode_overlay_metadata(
        AnalysisFrame(frame, event, configuration, "ppe", frozenset({(7, "HARD_HAT")}))
    )

    person = metadata["detections"][0]
    assert "HARD_HAT" in person["ppeStatus"]
    assert "SAFETY_VEST" in person["ppeStatus"]
    assert person["alertState"] == "UNKNOWN"
    assert person["confirmedMissingItems"] == []
    assert person["active"] is False


def test_encode_overlay_metadata_omits_boxless_person_and_drops_oversized_raw_objects() -> None:
    now = datetime.now(UTC)
    frame = make_test_frame("overlay", 11, camera_external_id="CAM-GATE-01", captured_at=now)
    no_box_event = _sample_event(frame, include_box=False)
    metadata_no_box = encode_overlay_metadata(
        AnalysisFrame(frame, no_box_event, _configuration(), "ppe", frozenset())
    )
    assert metadata_no_box["detections"] == []
    assert metadata_no_box["zoneDetections"] == []

    # 450 raw model objects exceed the 32 KiB wire budget; optional modelObjects
    # must be dropped before failing closed while keeping canonical detections.
    huge_raw = DetectionBatch.from_frame(
        frame,
        model_artifact_id="yolo11s-ppe-8fam-candidate-v1",
        model_version="test-v1",
        model_sha256="e" * 64,
        detections=tuple(
            NormalizedDetection(
                class_id=0,
                class_name="Person",
                confidence=0.9123456,
                bounding_box={"x1": 0.1, "y1": 0.1, "x2": 0.5, "y2": 0.8},
            )
            for _ in range(450)
        ),
    )
    boxed_event = _sample_event(frame, include_box=True)
    trimmed = encode_overlay_metadata(
        AnalysisFrame(
            frame, boxed_event, _configuration(), "ppe", frozenset(), raw_detections=huge_raw
        )
    )
    assert "modelObjects" not in trimmed
    assert len(trimmed["detections"]) == 1
    assert (
        len(json.dumps(trimmed, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
        <= MAX_OVERLAY_METADATA_BYTES
    )


@pytest.mark.anyio
async def test_analysis_observer_publishes_metadata_without_waiting_for_slow_jpeg_encoder() -> None:
    now = datetime.now(UTC)
    frame = make_test_frame("overlay", 14, camera_external_id="CAM-GATE-01", captured_at=now)
    event = _sample_event(frame)
    jpeg_started = asyncio.Event()
    jpeg_release = asyncio.Event()
    loop = asyncio.get_running_loop()

    def slow_jpeg_encoder(_item: AnalysisFrame) -> dict[str, object]:
        loop.call_soon_threadsafe(jpeg_started.set)
        fut = asyncio.run_coroutine_threadsafe(jpeg_release.wait(), loop)
        fut.result(timeout=2)
        return {"sequenceNumber": "14"}

    config_current = True

    async def current(_item: AnalysisFrame) -> bool:
        return config_current

    observer = AnalysisPreviewObserver(
        "CAM-GATE-01",
        current=current,
        clock=lambda: now,
        encoder=slow_jpeg_encoder,
    )
    await observer.start()
    try:
        observer.offer(AnalysisFrame(frame, event, _configuration(), "ppe", frozenset()))
        await asyncio.wait_for(jpeg_started.wait(), timeout=1.0)
        # Pixel-free metadata is already ready while the 1280px JPEG encoder is still blocked!
        metadata = await observer.latest_metadata()
        assert metadata is not None
        assert metadata["sequenceNumber"] == "14"
        assert metadata["type"] == "overlay-metadata"
        assert await observer.latest() is None

        # Config invalidation immediately hides metadata fail-closed.
        config_current = False
        assert await observer.latest_metadata() is None
        config_current = True

        # Expiry >= 2s hides metadata fail-closed.
        now += timedelta(seconds=2)
        assert await observer.latest_metadata() is None
    finally:
        jpeg_release.set()
        assert await observer.stop()


@pytest.mark.anyio
async def test_video_stream_optin_multiplexes_on_one_slot_and_preserves_default() -> None:
    now = datetime.now(UTC)
    queue = PreviewFrameQueue()
    config_current = True

    async def current(_item: AnalysisFrame) -> bool:
        return config_current

    analysis = AnalysisPreviewObserver("CAM-GATE-01", current=current, clock=lambda: now)
    raw = CameraPreviewObserver(
        "CAM-GATE-01",
        queue,
        source_kind="LIVE",
        is_streaming=lambda: True,
        clock=lambda: now,
        encoder=encoded,
        analysis=analysis,
    )
    app = FastAPI()
    app.include_router(
        camera_media_router({"CAM-GATE-01": raw}, SecretStr("x" * 32), max_stream_seconds=0.08)
    )
    headers = {"Authorization": "Bearer " + "x" * 32}
    await raw.start()
    try:
        session_a = UUID("11111111-1111-4111-8111-111111111111")
        frame1 = make_test_frame(
            "overlay", 10, camera_external_id="CAM-GATE-01", captured_at=now, session_id=session_a
        )
        queue.put(frame1)
        await until(lambda: raw.latest() is not None)
        analysis.offer(
            AnalysisFrame(
                frame1,
                _sample_event(frame1),
                _configuration(),
                "ppe",
                frozenset({(7, "HARD_HAT")}),
            )
        )
        assert await analysis.latest_metadata() is not None

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # Unsupported versions, duplicates, extra keys, and wrong endpoints return 400.
            assert (
                await client.get(
                    "/v1/realtime/video-stream?cameraExternalId=CAM-GATE-01&metadataVersion=2",
                    headers=headers,
                )
            ).status_code == 400
            assert (
                await client.get(
                    "/v1/realtime/video-stream?cameraExternalId=CAM-GATE-01&metadataVersion=1&metadataVersion=1",
                    headers=headers,
                )
            ).status_code == 400
            assert (
                await client.get(
                    "/v1/realtime/video-stream?cameraExternalId=CAM-GATE-01&metadataVersion=1&extra=1",
                    headers=headers,
                )
            ).status_code == 400
            assert (
                await client.get(
                    "/v1/realtime/preview/latest?cameraExternalId=CAM-GATE-01&metadataVersion=1",
                    headers=headers,
                )
            ).status_code == 400
            assert (
                await client.get(
                    "/v1/realtime/configuration-image?cameraExternalId=CAM-GATE-01&metadataVersion=1",
                    headers=headers,
                )
            ).status_code == 400

            # Default stream (omitting metadataVersion) emits ONLY media-frame.
            default_res = await client.get(
                "/v1/realtime/video-stream?cameraExternalId=CAM-GATE-01",
                headers=headers,
            )
            assert default_res.status_code == 200
            default_packets = [json.loads(line) for line in default_res.text.splitlines()]
            assert [p["type"] for p in default_packets] == ["media-frame"]

            # Opt-in metadataVersion=1 multiplexes media-frame + overlay-metadata on 1 slot.
            optin_res = await client.get(
                "/v1/realtime/video-stream?cameraExternalId=CAM-GATE-01&metadataVersion=1",
                headers=headers,
            )
            assert optin_res.status_code == 200
            packets = [json.loads(line) for line in optin_res.text.splitlines()]
            assert [p["type"] for p in packets] == ["media-frame", "overlay-metadata"]
            assert packets[0]["sequenceNumber"] == "10"
            assert packets[1]["overlayVersion"] == 1
            assert packets[1]["sourceKind"] == "LIVE"
            assert packets[1]["sessionId"] == str(session_a)
            assert packets[1]["sequenceNumber"] == "10"
            assert packets[1]["detections"][0]["confirmedMissingItems"] == ["HARD_HAT"]

            # Viewer cap: 2 concurrent opt-in streams succeed, 3rd returns 429 (1 slot/stream).
            responses = await asyncio.gather(
                client.get(
                    "/v1/realtime/video-stream?cameraExternalId=CAM-GATE-01&metadataVersion=1",
                    headers=headers,
                ),
                client.get(
                    "/v1/realtime/video-stream?cameraExternalId=CAM-GATE-01&metadataVersion=1",
                    headers=headers,
                ),
                client.get(
                    "/v1/realtime/video-stream?cameraExternalId=CAM-GATE-01&metadataVersion=1",
                    headers=headers,
                ),
            )
            assert sorted(r.status_code for r in responses) == [200, 200, 429]
    finally:
        await raw.stop()


@pytest.mark.anyio
async def test_video_stream_optin_rejects_replay_ahead_and_cross_session_metadata() -> None:
    now = datetime.now(UTC)
    headers = {"Authorization": "Bearer " + "x" * 32}

    # 1. REPLAY observer fails closed on metadataVersion=1 before streaming.
    replay_queue = PreviewFrameQueue()
    replay_observer = CameraPreviewObserver(
        "CAM-REPLAY-01",
        replay_queue,
        source_kind="REPLAY",
        is_streaming=lambda: True,
        clock=lambda: now,
        encoder=encoded,
    )
    # 2. LIVE observer where analysis metadata is ahead of raw sequence or from another session.
    live_queue = PreviewFrameQueue()

    async def always_current(_item: AnalysisFrame) -> bool:
        return True

    analysis = AnalysisPreviewObserver("CAM-GATE-01", current=always_current, clock=lambda: now)
    live_observer = CameraPreviewObserver(
        "CAM-GATE-01",
        live_queue,
        source_kind="LIVE",
        is_streaming=lambda: True,
        clock=lambda: now,
        encoder=encoded,
        analysis=analysis,
    )

    app = FastAPI()
    app.include_router(
        camera_media_router(
            {"CAM-REPLAY-01": replay_observer, "CAM-GATE-01": live_observer},
            SecretStr("x" * 32),
            max_stream_seconds=0.06,
        )
    )
    await replay_observer.start()
    await live_observer.start()
    try:
        replay_queue.put(
            make_test_frame("replay", 1, camera_external_id="CAM-REPLAY-01", captured_at=now)
        )
        await until(lambda: replay_observer.latest() is not None)

        session_a = UUID("11111111-1111-4111-8111-111111111111")
        session_b = UUID("22222222-2222-4222-8222-222222222222")
        raw_frame = make_test_frame(
            "live", 10, camera_external_id="CAM-GATE-01", captured_at=now, session_id=session_a
        )
        live_queue.put(raw_frame)
        await until(lambda: live_observer.latest() is not None)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # REPLAY fails closed on metadataVersion=1, while default stream still works.
            assert (
                await client.get(
                    "/v1/realtime/video-stream?cameraExternalId=CAM-REPLAY-01&metadataVersion=1",
                    headers=headers,
                )
            ).status_code == 400
            assert (
                await client.get(
                    "/v1/realtime/video-stream?cameraExternalId=CAM-REPLAY-01",
                    headers=headers,
                )
            ).status_code == 200

            # Metadata ahead of raw sequence (seq 12 > raw seq 10) must NOT be emitted.
            ahead_frame = make_test_frame(
                "live", 12, camera_external_id="CAM-GATE-01", captured_at=now, session_id=session_a
            )
            analysis.offer(
                AnalysisFrame(
                    ahead_frame, _sample_event(ahead_frame), _configuration(), "ppe", frozenset()
                )
            )
            assert await analysis.latest_metadata() is not None
            res_ahead = await client.get(
                "/v1/realtime/video-stream?cameraExternalId=CAM-GATE-01&metadataVersion=1",
                headers=headers,
            )
            assert res_ahead.status_code == 200
            assert [json.loads(line)["type"] for line in res_ahead.text.splitlines()] == [
                "media-frame"
            ]

            # Metadata from a different sessionId (session_b vs raw session_a) must NOT be emitted.
            other_session_frame = make_test_frame(
                "live", 9, camera_external_id="CAM-GATE-01", captured_at=now, session_id=session_b
            )
            analysis.offer(
                AnalysisFrame(
                    other_session_frame,
                    _sample_event(other_session_frame),
                    _configuration(),
                    "ppe",
                    frozenset(),
                )
            )
            cross_meta = await analysis.latest_metadata()
            assert cross_meta is not None and cross_meta["sessionId"] == str(session_b)
            res_cross = await client.get(
                "/v1/realtime/video-stream?cameraExternalId=CAM-GATE-01&metadataVersion=1",
                headers=headers,
            )
            assert res_cross.status_code == 200
            assert [json.loads(line)["type"] for line in res_cross.text.splitlines()] == [
                "media-frame"
            ]
    finally:
        await replay_observer.stop()
        await live_observer.stop()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("stage", "buffered", "skew", "failure"),
    [
        ("legacy", False, False, None),
        ("TRACKED_ANALYSIS", False, False, None),
        ("PRELIMINARY_OBJECT_PREVIEW", False, False, None),
        ("TRACKED_ANALYSIS", True, False, None),
        ("TRACKED_ANALYSIS", True, True, None),
        *[
            (stage, False, False, failure)
            for stage in ("legacy", "TRACKED_ANALYSIS", "PRELIMINARY_OBJECT_PREVIEW")
            for failure in ("stall", "unavailable", "oom")
        ],
    ],
)
async def test_stream_discards_metadata_retired_during_lookup(
    monkeypatch, stage, buffered, skew, failure
):
    now = datetime.now(UTC)
    queue = PreviewFrameQueue()

    async def current(_item: AnalysisFrame) -> bool:
        return True

    camera = "CAM-GATE-01"
    analysis = AnalysisPreviewObserver(camera, current=current, clock=lambda: now)
    raw = CameraPreviewObserver(
        camera,
        queue,
        source_kind="LIVE",
        is_streaming=lambda: True,
        clock=lambda: now,
        encoder=encoded,
        analysis=analysis,
    )
    version = 1 if stage == "legacy" else 2
    first = make_test_frame("first", 10, camera_external_id=camera, captured_at=now)
    replacement = make_test_frame("next", 0, camera_external_id=camera, captured_at=now)
    old_id = str(first.session_id)
    new_id = str(replacement.session_id)
    invalidated = []

    async def delayed_lookup(**kwargs):
        if kwargs["expected_session_id"] != old_id:
            if failure and kwargs["after_sequence"] < 0:
                return {
                    "type": "overlay-metadata",
                    "overlayVersion": version,
                    "sourceKind": "LIVE",
                    "cameraExternalId": camera,
                    "sessionId": new_id,
                    "sequenceNumber": "0",
                    "capturedAt": encoded(replacement)["capturedAt"],
                    **({"overlayStage": stage} if version == 2 else {}),
                }
            return None
        queue.put(replacement)
        if failure == "stall":
            await asyncio.Event().wait()
        if failure == "unavailable":
            raise RuntimeError("analysis worker unavailable")
        if failure == "oom":
            raise MemoryError("overlay allocation failed")
        await until(lambda: (raw.latest() or {}).get("sessionId") == new_id)
        monkeypatch.setattr(analysis, "invalidate_tracked_stage", lambda: invalidated.append(True))
        return {
            "type": "overlay-metadata",
            "overlayVersion": version,
            "sourceKind": "LIVE",
            "cameraExternalId": camera,
            "sessionId": old_id,
            "sequenceNumber": "10",
            "capturedAt": (now - timedelta(seconds=1)).isoformat()
            if skew
            else encoded(first)["capturedAt"],
            **({"overlayStage": stage} if version == 2 else {}),
        }

    method = {
        "legacy": "latest_metadata",
        "TRACKED_ANALYSIS": "latest_tracked_metadata_v2",
        "PRELIMINARY_OBJECT_PREVIEW": "latest_preliminary_metadata_v2",
    }[stage]
    monkeypatch.setattr(analysis, method, delayed_lookup)
    app = FastAPI()
    app.include_router(
        camera_media_router(
            {camera: raw}, SecretStr("x" * 32), max_stream_seconds=0.3, allow_overlay_v2=True
        )
    )
    await raw.start()
    try:
        queue.put(first)
        await until(lambda: raw.latest() is not None)
        if buffered:
            queue.put(first.model_copy(update={"sequence_number": 11}))
            await until(lambda: (raw.latest() or {}).get("sequenceNumber") == "11")
            monkeypatch.setattr(analysis, "pending_tracked_identity", lambda: (old_id, 10))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            res = await client.get(
                f"/v1/realtime/video-stream?cameraExternalId={camera}&metadataVersion={version}",
                headers={"Authorization": "Bearer " + "x" * 32},
            )
        assert res.status_code == 200
        packets = [json.loads(line) for line in res.text.splitlines()]
        assert not invalidated
        assert packets[0]["sequenceNumber"] == "10"
        expected = [("media-frame", old_id), ("media-frame", new_id)]
        if failure:
            expected.append(("overlay-metadata", new_id))
            assert packets[-1]["sequenceNumber"] == "0"
        assert [(p["type"], p["sessionId"]) for p in packets] == expected
    finally:
        await raw.stop()


@pytest.mark.anyio
async def test_video_stream_optin_handles_independent_cadence_and_session_switch() -> None:
    now = datetime.now(UTC)
    queue = PreviewFrameQueue()

    async def always_current(_item: AnalysisFrame) -> bool:
        return True

    analysis = AnalysisPreviewObserver("CAM-GATE-01", current=always_current, clock=lambda: now)
    raw = CameraPreviewObserver(
        "CAM-GATE-01",
        queue,
        source_kind="LIVE",
        is_streaming=lambda: True,
        clock=lambda: now,
        encoder=encoded,
        analysis=analysis,
        min_encode_interval_seconds=0.033,
    )
    app = FastAPI()
    app.include_router(
        camera_media_router({"CAM-GATE-01": raw}, SecretStr("x" * 32), max_stream_seconds=0.4)
    )
    headers = {"Authorization": "Bearer " + "x" * 32}
    session_a = UUID("11111111-1111-4111-8111-111111111111")
    session_b = UUID("22222222-2222-4222-8222-222222222222")
    await raw.start()
    try:
        f1 = make_test_frame(
            "live", 1, camera_external_id="CAM-GATE-01", captured_at=now, session_id=session_a
        )
        queue.put(f1)
        await until(lambda: raw.latest() is not None)

        async def feeder() -> None:
            await asyncio.sleep(0.02)
            analysis.offer(
                AnalysisFrame(f1, _sample_event(f1), _configuration(), "ppe", frozenset())
            )
            await asyncio.sleep(0.05)
            f2 = make_test_frame(
                "live", 2, camera_external_id="CAM-GATE-01", captured_at=now, session_id=session_a
            )
            queue.put(f2)
            await asyncio.sleep(0.05)
            f3 = make_test_frame(
                "live", 3, camera_external_id="CAM-GATE-01", captured_at=now, session_id=session_a
            )
            queue.put(f3)
            await asyncio.sleep(0.05)
            analysis.offer(
                AnalysisFrame(
                    f3,
                    _sample_event(f3),
                    _configuration(),
                    "ppe",
                    frozenset({(7, "HARD_HAT")}),
                )
            )
            await asyncio.sleep(0.05)
            # New capture session starts at sequence 0: metadata cursor must reset!
            fb0 = make_test_frame(
                "live", 0, camera_external_id="CAM-GATE-01", captured_at=now, session_id=session_b
            )
            queue.put(fb0)
            await asyncio.sleep(0.05)
            analysis.offer(
                AnalysisFrame(fb0, _sample_event(fb0), _configuration(), "ppe", frozenset())
            )

        feeder_task = asyncio.create_task(feeder())
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            res = await client.get(
                "/v1/realtime/video-stream?cameraExternalId=CAM-GATE-01&metadataVersion=1",
                headers=headers,
            )
        await feeder_task

        assert res.status_code == 200
        packets = [json.loads(line) for line in res.text.splitlines()]
        media_identities = [
            (p["sessionId"], p["sequenceNumber"]) for p in packets if p["type"] == "media-frame"
        ]
        overlay_identities = [
            (p["sessionId"], p["sequenceNumber"])
            for p in packets
            if p["type"] == "overlay-metadata"
        ]
        assert (str(session_a), "1") in media_identities
        assert (str(session_a), "3") in media_identities
        assert (str(session_b), "0") in media_identities
        assert overlay_identities == [
            (str(session_a), "1"),
            (str(session_a), "3"),
            (str(session_b), "0"),
        ]
        # Subscriber events must be released cleanly when the stream ends.
        assert len(raw._subscribers) == 0
        assert len(analysis._subscribers) == 0
    finally:
        await raw.stop()


@pytest.mark.anyio
async def test_analysis_observer_latest_metadata_fails_closed_when_metadata_encoder_rejects() -> (
    None
):
    now = datetime.now(UTC)
    frame = make_test_frame("overlay", 20, camera_external_id="CAM-GATE-01", captured_at=now)

    async def always_current(_item: AnalysisFrame) -> bool:
        return True

    def rejecting_encoder(_item: AnalysisFrame) -> dict[str, object]:
        raise ValueError("Overlay metadata exceeds 32768 byte limit")

    observer = AnalysisPreviewObserver(
        "CAM-GATE-01",
        current=always_current,
        clock=lambda: now,
        metadata_encoder=rejecting_encoder,
    )
    await observer.start()
    try:
        observer.offer(AnalysisFrame(frame, None, _configuration(), "ppe", frozenset()))
        assert await observer.latest_metadata() is None
        assert observer.state == "RUNNING"
    finally:
        assert await observer.stop()


@pytest.mark.anyio
async def test_p5_review_mask_filtering_short_circuit_and_wakeable_stop() -> None:
    now = datetime.now(UTC)
    session_id = UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
    frame = make_test_frame(
        "overlay", 30, camera_external_id="CAM-GATE-01", captured_at=now, session_id=session_id
    )

    # P1a: Confirmed non-contract MASK only -> active=False, alertState=UNKNOWN
    mask_only_event = TechnicalObservationEvent.create(
        event_id="33333333-3333-4333-8333-333333333333",
        camera_external_id="CAM-GATE-01",
        stream_session_id=str(session_id),
        captured_at=frame.captured_at_iso,
        frame_dimensions={"width": frame.width, "height": frame.height},
        observations=[
            {
                "type": "PERSON",
                "trackId": 4,
                "confidence": 0.9,
                "boundingBox": {
                    "coordinateSpace": "NORMALIZED_0_1",
                    "x1": 0.1,
                    "y1": 0.1,
                    "x2": 0.4,
                    "y2": 0.8,
                },
            },
        ],
    )
    payload_mask_only = encode_overlay_metadata(
        AnalysisFrame(frame, mask_only_event, _configuration(), "ppe", frozenset({(4, "MASK")}))
    )
    det = payload_mask_only["detections"][0]
    assert det["confirmedMissingItems"] == []
    assert det["active"] is False
    assert det["alertState"] == "UNKNOWN"
    assert det["label"] == "PPE UNKNOWN"
    assert "MASK" not in det["ppeStatus"]
    assert "MASK" not in det["label"]

    # P1b: Confirmed MASK + unconfirmed HARD_HAT MISSING -> PENDING_CONFIRMATION
    mask_and_hat_event = TechnicalObservationEvent.create(
        event_id="44444444-4444-4444-8444-444444444444",
        camera_external_id="CAM-GATE-01",
        stream_session_id=str(session_id),
        captured_at=frame.captured_at_iso,
        frame_dimensions={"width": frame.width, "height": frame.height},
        observations=[
            {
                "type": "PERSON",
                "trackId": 5,
                "confidence": 0.92,
                "boundingBox": {
                    "coordinateSpace": "NORMALIZED_0_1",
                    "x1": 0.15,
                    "y1": 0.15,
                    "x2": 0.45,
                    "y2": 0.85,
                },
            },
            {
                "type": "PPE",
                "trackId": 5,
                "ppeItem": "HARD_HAT",
                "status": "MISSING",
                "regionId": "22222222-2222-4222-8222-222222222222",
                "geometryVersion": 3,
            },
        ],
    )
    payload_pending = encode_overlay_metadata(
        AnalysisFrame(frame, mask_and_hat_event, _configuration(), "ppe", frozenset({(5, "MASK")}))
    )
    det_pending = payload_pending["detections"][0]
    assert det_pending["confirmedMissingItems"] == []
    assert det_pending["active"] is False
    assert det_pending["alertState"] == "PENDING_CONFIRMATION"
    assert det_pending["label"] == "PPE CHECK PENDING"

    # P2-1: latest_metadata short-circuits before _current()/encoding when caught up
    current_calls = 0

    async def counting_current(_item: AnalysisFrame) -> bool:
        nonlocal current_calls
        current_calls += 1
        return True

    obs = AnalysisPreviewObserver("CAM-GATE-01", current=counting_current, clock=lambda: now)
    await obs.start()
    try:
        obs.offer(AnalysisFrame(frame, _sample_event(frame), _configuration(), "ppe", frozenset()))
        first = await obs.latest_metadata(
            expected_session_id=str(session_id), after_sequence=-1, max_sequence=30
        )
        assert first is not None
        calls_after_first = current_calls
        skipped = await obs.latest_metadata(
            expected_session_id=str(session_id), after_sequence=30, max_sequence=30
        )
        assert skipped is None
        assert current_calls == calls_after_first
    finally:
        assert await obs.stop()

    # P2-4: bool min_encode_interval_seconds rejected & stop() wakes immediately from 1.0s sleep
    queue = PreviewFrameQueue()
    with pytest.raises(ValueError):
        CameraPreviewObserver(
            "CAM-GATE-01",
            queue,
            source_kind="LIVE",
            is_streaming=lambda: True,
            min_encode_interval_seconds=True,  # type: ignore[arg-type]
        )
    slow_obs = CameraPreviewObserver(
        "CAM-GATE-01",
        queue,
        source_kind="LIVE",
        is_streaming=lambda: True,
        clock=lambda: now,
        encoder=lambda f: {
            "type": "media-frame",
            "mediaVersion": 1,
            "cameraExternalId": f.camera_external_id,
            "sessionId": str(f.session_id),
            "sequenceNumber": str(f.sequence_number),
            "capturedAt": f.captured_at_iso,
            "width": f.width,
            "height": f.height,
            "imageDataUrl": "data:image/jpeg;base64,/9j/2w==",
        },
        stop_timeout=0.3,
        min_encode_interval_seconds=1.0,
    )
    await slow_obs.start()
    queue.put(frame)
    await until(lambda: slow_obs.latest() is not None)
    assert await slow_obs.stop() is True
