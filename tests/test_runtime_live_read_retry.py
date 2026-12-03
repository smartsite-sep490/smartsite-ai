"""Production entrypoints retain one native capture through bounded empty reads."""

import asyncio
import json
from types import MappingProxyType

import pytest
from test_generation_runtime_claim import CAMERA, REGION, ConfigurationClient
from test_opencv_live_read_retry import ScriptedCapture
from test_opencv_source import FakeCv2, install_fake_cv2, make_bgr_frame
from test_person_model_runtime import (
    _StopPoller,
    _verified_artifact,
    _WarmupRecordingRunner,
    _write_manifest,
)

from smartsite_ai.config import Settings
from smartsite_ai.inference.yolo import Yolo11Detector
from smartsite_ai.integrations.outbox import OutboxCounts
from smartsite_ai.processing_worker import ProcessingWorkerResult
from smartsite_ai.runtime.supervisor import CameraSession
from smartsite_ai.tools import run_camera_runtime, run_camera_worker


@pytest.mark.parametrize("entrypoint", ["manifest", "single"])
@pytest.mark.parametrize("scenario", ["transient", "exhausted", "replay"])
def test_runtime_selects_bounded_live_retry_without_changing_replay(
    tmp_path, monkeypatch, entrypoint, scenario
):
    live = scenario != "replay"
    source_value = "rtsp://192.0.2.20:554/stream1" if live else str(tmp_path / "replay.mp4")
    if not live:
        (tmp_path / "replay.mp4").write_bytes(b"synthetic-video")
    reads = [(True, make_bgr_frame(2, 2, 1)), (False, None), (True, None)]
    if scenario != "exhausted":
        reads.append((True, make_bgr_frame(2, 2, 2)))
    capture = ScriptedCapture(reads)
    cv2 = FakeCv2(lambda _: capture)
    install_fake_cv2(monkeypatch, cv2)
    cli = run_camera_runtime if entrypoint == "manifest" else run_camera_worker
    artifact = _verified_artifact(tmp_path, "core", ((0, "person"),))
    runner = _WarmupRecordingRunner("core", [], detections=())
    monkeypatch.setattr(
        cli,
        "load_yolo11_detector",
        lambda *_a, **_kw: (
            Yolo11Detector(artifact, runner),
            runner,
            artifact,
            MappingProxyType(dict(artifact.class_map)),
        ),
    )
    monkeypatch.setattr(
        cli.BackendConfigurationClient, "from_settings", lambda *_a, **_kw: ConfigurationClient()
    )
    checked = []

    class CheckingWorker:
        def __init__(self, source):
            self.source = source

        async def run(self):
            await self.source.connect()
            try:
                first = await self.source.read_frame()
                second = await self.source.read_frame()
                assert first is not None
                if scenario == "transient":
                    assert second is not None
                    assert first.session_id == second.session_id
                    assert (first.sequence_number, second.sequence_number) == (0, 1)
                    assert second.payload == bytes([2]) * 12
                else:
                    assert second is None
                assert capture.read_calls == (4 if live else 2)
                assert len(cv2.video_capture_inputs) == 1
                assert capture.release_calls == 0
                checked.append(True)
            finally:
                await self.source.close()
            return ProcessingWorkerResult(1, 0, OutboxCounts(0, 0, 0))

    if entrypoint == "manifest":
        path, _ = _write_manifest(tmp_path, with_person_model=False)
        document = json.loads(path.read_text())
        document["cameras"][0]["live"] = live
        monkeypatch.setenv("SMARTSITE_AI_TEST_RTSP_SOURCE", source_value)
        document["cameras"][0]["source"] = {"kind": "env", "name": "SMARTSITE_AI_TEST_RTSP_SOURCE"}
        path.write_text(json.dumps(document))

        def assemble(plans, detector, *, source_factory, **_kwargs):
            plan = plans[0]
            return (
                CameraSession(
                    stream_id=plan.bound.stream_id,
                    camera_external_id=plan.bound.camera_external_id,
                    worker=CheckingWorker(source_factory(plan.bound.source_config)),
                    poller=_StopPoller(),
                ),
            )

        monkeypatch.setattr(cli, "assemble_sessions", assemble)
        result = asyncio.run(cli.run_manifest(path, settings=Settings(_env_file=None)))
    else:
        monkeypatch.setattr(
            cli.BackendClient, "from_settings", lambda *_a, **_kw: ConfigurationClient()
        )
        monkeypatch.setattr(
            cli,
            "HeadlessCameraProcessingWorker",
            lambda *, stream, **_kw: CheckingWorker(stream.source),
        )
        args = cli.build_parser().parse_args(
            [
                "--source",
                source_value,
                "--stream-id",
                "synthetic",
                "--camera-id",
                str(CAMERA),
                "--camera-external-id",
                "CAM",
                "--ppe-region-id",
                str(REGION),
                "--model-spec",
                str(tmp_path / "model.json"),
                "--outbox",
                str(tmp_path / "outbox.sqlite"),
                *(["--live"] if live else []),
            ]
        )
        args.model_spec.write_text("{}")
        result = asyncio.run(cli.run_worker(args, settings=Settings(_env_file=None)))
    assert result == 0
    assert checked == [True]
    assert capture.release_calls == 1
