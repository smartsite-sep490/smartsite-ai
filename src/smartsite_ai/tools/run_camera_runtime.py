"""Supervise 1–3 MF05/MF06 cameras with one verified YOLO11s load."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections.abc import Callable
from contextlib import ExitStack, suppress
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from smartsite_ai.browser_push_ingest_api import BrowserPushIngestBinding
from smartsite_ai.config import Settings
from smartsite_ai.inference.execution import inference_execution
from smartsite_ai.inference.goggles_scale_consensus import (
    DistanceDetailDetector,
    GogglesScaleConsensusDetector,
)
from smartsite_ai.inference.loading import (
    PresentOnlyArtifactSpec,
    load_present_only_artifact_spec,
    load_yolo11_detector,
    load_yolo11_mask_supplement_detector,
    load_yolo11_person_detector,
    load_yolo11_supplemental_detector,
    load_yoloe_present_only_artifact,
    load_yunet_eye_landmark_extractor,
)
from smartsite_ai.inference.person_anchored import (
    CompositeSupplementalDetector,
    GlovesBootsSupplementDetector,
    Nov26GogglesOnlySupplementDetector,
    Nov26SupplementDetector,
    PersonAnchoredPpeDetector,
    PresentOnlyObjectSupplementDetector,
    SupplementalPpeDetector,
    Unified15MaskOnlySupplementDetector,
)
from smartsite_ai.inference.ppe_profiles import (
    GOGGLES_SUPPLEMENT_PROFILES,
    SUPPLEMENTAL_PPE_PROFILES,
)
from smartsite_ai.inference.protocol import DetectorProtocol, EyeLandmarkExtractorProtocol
from smartsite_ai.inference.ultralytics_runner import (
    UltralyticsYoloePresentOnlyRunner,
    UltralyticsYoloRunner,
)
from smartsite_ai.ingestion.browser_uplink import (
    BrowserPushFrameSource,
    BrowserUplinkFrameSource,
    HybridBrowserFrameSource,
)
from smartsite_ai.ingestion.config import StreamConfig
from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.ingestion.opencv_source import OpenCvFrameSource
from smartsite_ai.ingestion.rtsp_probe import multi_camera_probe
from smartsite_ai.ingestion.source import SourceTransientTransportError
from smartsite_ai.integrations.backend_client import (
    BackendClient,
    TransientBrowserFrameReadError,
)
from smartsite_ai.integrations.backend_configuration_client import BackendConfigurationClient
from smartsite_ai.integrations.safety_face_job_poller import (
    SafetyFaceJobPoller,
    build_live_claim_provider,
)
from smartsite_ai.integrations.worker_generation import load_worker_generation
from smartsite_ai.runtime.assembly import (
    CameraPlan,
    assemble_sessions,
    close_configuration_clients,
    preflight_manifest,
)
from smartsite_ai.runtime.browser_reader_assignment import (
    BrowserReaderAssignment,
    load_browser_reader_assignment,
)
from smartsite_ai.runtime.generation_manifest import bind_generation_manifest
from smartsite_ai.runtime.inference_lane import (
    PriorityDetectorLane,
    SerializingDetector,
    share_detector,
)
from smartsite_ai.runtime.manifest import (
    BrowserCameraSource,
    CameraRuntimeError,
    bind_manifest,
    load_manifest_bytes,
)
from smartsite_ai.runtime.media_host import run_with_camera_preview
from smartsite_ai.runtime.media_preview import CameraPreviewObserver
from smartsite_ai.runtime.source_control_child import (
    GENERATION_ENV,
    SOURCE_ENV,
    bind_source_control_child,
    bind_source_control_child_memory,
)
from smartsite_ai.runtime.supervisor import (
    CameraSession,
    RuntimePlan,
    RuntimeReport,
    _finish_cleanup,
    execute_runtime,
    exit_code,
    report_payload,
)
from smartsite_ai.source_resume_models import ResumeBinding, ResumeConfiguration, ResumeManifest
from smartsite_ai.tools.run_source_control import HostManifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="absolute path of the 1-3 camera runtime manifest",
    )
    parser.add_argument("--generation-credential-file", type=Path)
    parser.add_argument("--browser-reader-assignment-file", type=Path)
    parser.add_argument("--expected-camera-id", type=UUID)
    parser.add_argument("--expected-outbox", type=Path)
    parser.add_argument(
        "--preview-port",
        type=int,
        help="explicit raw-preview HTTP port; requires SMARTSITE_AI_PREVIEW_SERVICE_TOKEN",
    )
    parser.add_argument("--require-resume-manifest", action="store_true")
    parser.add_argument("--source-control-profile", type=Path)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify Backend camera configuration and warm up the model without opening cameras",
    )
    return parser


async def _read_browser_frame_packet(
    backend: BackendClient,
    assignment: BrowserReaderAssignment,
    after_sequence: int,
) -> dict[str, object] | None:
    try:
        return await backend.read_browser_frame(
            assignment.site_id,
            assignment.camera_id,
            assignment.lease_id,
            after_sequence,
            assignment.reader_secret,
        )
    except TransientBrowserFrameReadError:
        raise SourceTransientTransportError("Browser frame transport failed") from None


def _synthetic_warmup_frame(camera_external_id: str, stream_id: str) -> FrameEnvelope:
    """Construct a synthetic 640x480 black BGR24 frame discarded after pre-capture warmup.

    Matching the 4:3 VGA source aspect avoids a rectangular letterbox shape recompile
    on the first real camera frame before CUDA/provider caches are warm.
    """
    return FrameEnvelope(
        stream_id=stream_id,
        session_id=UUID(int=0),
        camera_external_id=camera_external_id,
        captured_at=datetime(2026, 1, 1, tzinfo=UTC),
        width=640,
        height=480,
        sequence_number=0,
        pixel_format="BGR24",
        payload=bytes(640 * 480 * 3),
    )


async def run_manifest(
    manifest_path: Path,
    *,
    settings: Settings | None = None,
    generation_credential_file: Path | None = None,
    browser_reader_assignment_file: Path | None = None,
    expected_camera_id: UUID | None = None,
    expected_outbox: Path | None = None,
    preview_port: int | None = None,
    require_resume_manifest: bool = False,
    source_control_profile: Path | None = None,
    check_only: bool = False,
    _dedicated_cli: bool = False,
    report_callback: Callable[[dict[str, object]], None] | None = None,
) -> int:
    if report_callback is not None and not callable(report_callback):
        raise TypeError("report_callback must be callable")
    try:
        report = await _run_manifest_report(
            manifest_path,
            settings=settings,
            generation_credential_file=generation_credential_file,
            browser_reader_assignment_file=browser_reader_assignment_file,
            expected_camera_id=expected_camera_id,
            expected_outbox=expected_outbox,
            preview_port=preview_port,
            require_resume_manifest=require_resume_manifest,
            source_control_profile=source_control_profile,
            check_only=check_only,
            _dedicated_cli=_dedicated_cli,
        )
    except Exception as exc:
        if report_callback is not None:
            with suppress(Exception):
                report_callback({"errorClass": type(exc).__name__})
        raise
    payload = report_payload(report)
    if check_only:
        payload["mode"] = "check"
    if report_callback is not None:
        with suppress(Exception):
            report_callback(payload)
    print(json.dumps(payload, separators=(",", ":")))
    if check_only:
        return (
            0
            if report.model_closed
            and report.cameras
            and all(camera.status == "configuration_checked" for camera in report.cameras)
            else 1
        )
    result = exit_code(report)
    if (
        result == 1
        and browser_reader_assignment_file is not None
        and os.environ.get("SMARTSITE_BROWSER_CHILD_DIAGNOSTICS") == "1"
        and len(report.cameras) == 1
    ):
        # Only the private launcher consumes these codes. Keep stdout/stderr private.
        camera = report.cameras[0]
        if camera.reason_code == "SOURCE_STREAM_ERROR":
            return {
                "timeout": 71,
                "authentication_failed": 72,
                "read_error": 73,
                "connection_error": 74,
                "frame_integrity_error": 75,
                "session_sequence_error": 76,
                "connection_closed_eof": 77,
                "shutdown_timeout": 78,
            }.get(camera.source_error_reason or "", 70)
        return {
            "SOURCE_NO_PROCESSABLE_FRAME": 79,
            "TRACKED_POLICY_REQUIRED": 80,
            "TRACKED_CONTEXT_MISMATCH": 81,
        }.get(camera.reason_code or "", 82 if not report.model_loaded else 83)
    return result


async def _run_manifest_report(
    manifest_path: Path,
    *,
    settings: Settings | None = None,
    generation_credential_file: Path | None = None,
    browser_reader_assignment_file: Path | None = None,
    expected_camera_id: UUID | None = None,
    expected_outbox: Path | None = None,
    preview_port: int | None = None,
    require_resume_manifest: bool = False,
    source_control_profile: Path | None = None,
    check_only: bool = False,
    _dedicated_cli: bool = False,
) -> RuntimeReport:
    if check_only and (preview_port is not None or source_control_profile is not None):
        raise CameraRuntimeError("Check mode cannot start preview or bind a source-control child")
    if source_control_profile is None and any(
        key in os.environ for key in (SOURCE_ENV, GENERATION_ENV)
    ):
        raise CameraRuntimeError(
            "Runtime source credentials require an explicit source-control profile"
        )
    raw_expected = os.environ.get("SMARTSITE_AI_SOURCE_RUNTIME_EXPECTED_CONFIGURATION")
    if (require_resume_manifest or source_control_profile is not None) and raw_expected is None:
        raise CameraRuntimeError("Expected resume manifest is required")
    expected_resume = None
    if raw_expected is not None:
        if len(raw_expected.encode("utf-8")) > 12_000:
            raise CameraRuntimeError("Expected resume manifest is too large")
        expected_resume = ResumeManifest.model_validate_json(raw_expected)
    supervised = any(
        value is not None
        for value in (
            generation_credential_file,
            browser_reader_assignment_file,
            expected_camera_id,
            expected_outbox,
            source_control_profile,
        )
    )
    runtime_settings = settings or (Settings(_env_file=None) if supervised else Settings())
    if preview_port is not None and (
        type(preview_port) is not int or not 1 <= preview_port <= 65535
    ):
        raise CameraRuntimeError("Preview port must be between 1 and 65535")
    if preview_port is not None and runtime_settings.preview_service_token is None:
        raise CameraRuntimeError("Preview service token must be configured")
    if not manifest_path.is_absolute() or not manifest_path.is_file():
        raise CameraRuntimeError("manifest path must identify an absolute existing file")
    manifest = load_manifest_bytes(manifest_path.read_bytes())
    browser_cameras = tuple(
        camera for camera in manifest.cameras if isinstance(camera.source, BrowserCameraSource)
    )
    browser_assignment = None
    if browser_cameras or browser_reader_assignment_file is not None:
        if (
            len(browser_cameras) != 1
            or len(manifest.cameras) != 1
            or browser_reader_assignment_file is None
            or source_control_profile is not None
        ):
            raise CameraRuntimeError("Browser webcam requires a single supervised assignment")
        browser_camera = browser_cameras[0]
        browser_assignment = load_browser_reader_assignment(browser_reader_assignment_file)
        if (
            browser_camera.tracked_v17 is None
            or browser_assignment.camera_id != browser_camera.camera_id
            or browser_assignment.site_id != browser_camera.tracked_v17.site_id
        ):
            raise CameraRuntimeError("Browser reader scope does not match the camera manifest")
    generation_override = None
    if source_control_profile is not None:
        if (
            expected_camera_id is None
            or generation_credential_file is not None
            or expected_outbox is not None
            or expected_resume is None
            or not source_control_profile.is_absolute()
            or not source_control_profile.is_file()
            or source_control_profile.resolve() != source_control_profile
        ):
            raise CameraRuntimeError("Source-control profile requires fixed reviewed runtime paths")
        with source_control_profile.open("rb") as profile_file:
            profile_bytes = profile_file.read(65_537)
        if len(profile_bytes) > 65_536:
            raise CameraRuntimeError("Source-control profile is too large")
        host = HostManifest.model_validate_json(profile_bytes)
        binding_options = {
            "policy": host.source_policy(),
            "scopes": set(host.scopes),
            "camera_id": expected_camera_id,
            "environ": os.environ,
            "expected": expected_resume,
        }
        if os.name == "nt":
            try:
                manifest, generation_override = bind_source_control_child_memory(
                    manifest, **binding_options
                )
            finally:
                # Do not inherit the new generation secret into further children.
                os.environ.pop(GENERATION_ENV, None)
        else:
            manifest = bind_source_control_child(manifest, **binding_options)
    else:
        manifest = bind_generation_manifest(
            manifest, generation_credential_file, expected_camera_id, expected_outbox
        )
    bound = bind_manifest(manifest, os.environ)
    if browser_assignment is not None:
        camera = bound.cameras[0].entry
        if camera.generation_credential_file is None:
            raise CameraRuntimeError("Browser webcam requires a generation credential")
        generation_override = load_worker_generation(
            Path(camera.generation_credential_file), camera.camera_id, now=datetime.now(UTC)
        )
        if generation_override.stream_session_id != str(browser_assignment.lease_id):
            raise CameraRuntimeError("Browser reader lease does not match the worker generation")
    plans: list[CameraPlan] = []
    backend_clients: list[BackendClient] = []
    runner: UltralyticsYoloRunner | None = None
    supplement_runner: UltralyticsYoloRunner | None = None
    goggles_supplement_runner: UltralyticsYoloRunner | None = None
    mask_supplement_runner: UltralyticsYoloRunner | None = None
    present_only_runner: UltralyticsYoloePresentOnlyRunner | None = None
    person_runner: UltralyticsYoloRunner | None = None
    eye_landmark_extractor: EyeLandmarkExtractorProtocol | None = None
    observers: dict[str, CameraPreviewObserver] = {}
    browser_push_source: BrowserPushFrameSource | None = None
    browser_push_bindings: dict[str, BrowserPushIngestBinding] | None = None
    if (
        browser_assignment is not None
        and preview_port is not None
        and generation_override is not None
    ):
        browser_camera = bound.cameras[0]
        browser_push_source = BrowserPushFrameSource(
            stream_id=browser_camera.stream_id,
            camera_external_id=browser_camera.camera_external_id,
            session_id=browser_assignment.lease_id,
        )
        active_generation = generation_override

        def _browser_generation_current() -> bool:
            try:
                active_generation.ensure_current(datetime.now(UTC))
            except RuntimeError:
                return False
            return True

        browser_push_bindings = {
            browser_camera.camera_external_id: BrowserPushIngestBinding(
                camera_id=str(browser_assignment.camera_id).lower(),
                camera_external_id=browser_camera.camera_external_id,
                generation_id=active_generation.worker_generation_id,
                lease_id=str(browser_assignment.lease_id).lower(),
                source=browser_push_source,
                is_current=_browser_generation_current,
            )
        }

    async def preflight() -> tuple[object, ...] | None:
        failure, prepared = await preflight_manifest(
            bound,
            configuration_client_factory=lambda: BackendConfigurationClient.from_settings(
                runtime_settings
            ),
            policy_v2_client_factory=lambda: BackendConfigurationClient.from_settings(
                runtime_settings, policy_v2=True
            ),
            policy_v21_client_factory=lambda: BackendConfigurationClient.from_settings(
                runtime_settings, policy_v2=True, policy_v21=True
            ),
            **(
                {
                    "negotiated_policy_client_factory": lambda: (
                        BackendConfigurationClient.from_settings(
                            runtime_settings, policy_v2=True, negotiate_policy=True
                        )
                    )
                }
                if bound.manifest.mask_tracking_profile_sha256 is not None
                else {}
            ),
            generation_override=generation_override,
            **(
                {"browser_capture_lease": browser_assignment.lease_id} if browser_assignment else {}
            ),
            **({"check_only": True} if check_only else {}),
        )
        plans.extend(prepared)
        if failure is None and expected_resume is not None:
            if len(prepared) != 1:
                raise CameraRuntimeError("Resume must bind exactly one tracked LIVE camera")
            plan = prepared[0]
            if (
                plan.generation is None
                or plan.bound.entry.tracked_v17 is None
                or not plan.bound.source_config.is_live
            ):
                raise CameraRuntimeError("Resume requires a tracked LIVE generation")
            actual_binding = ResumeBinding(
                cameraId=str(plan.bound.entry.camera_id),
                workerGenerationId=plan.generation.worker_generation_id,
                streamSessionId=plan.generation.stream_session_id,
            )
            bundle = await plan.store.get_bundle(plan.bound.camera_external_id)
            if (
                actual_binding != expected_resume.generationBinding
                or bundle is None
                or str(bundle.camera_id) != actual_binding.cameraId
            ):
                raise CameraRuntimeError("Expected resume generation binding changed")
            expected_resume.require_configuration(
                ResumeConfiguration(
                    configurationVersion=bundle.configuration_version,
                    viewRevision=bundle.view_revision,
                    bundleSha256=bundle.bundle_sha256,
                )
            )
        return failure

    async def open_model() -> DetectorProtocol:
        nonlocal runner, supplement_runner, goggles_supplement_runner, mask_supplement_runner
        nonlocal present_only_runner, person_runner, eye_landmark_extractor
        detector, loaded_runner, _artifact, _class_map = load_yolo11_detector(
            bound.model_spec,
            runner_factory=UltralyticsYoloRunner,
            experimental_profile=bound.manifest.experimental_model_profile,
        )
        loaded_supplement_runner = None
        loaded_goggles_supplement_runner = None
        loaded_mask_supplement_runner = None
        loaded_present_only_runner = None
        loaded_person_runner = None
        loaded_eye_landmark_extractor: EyeLandmarkExtractorProtocol | None = None
        try:
            if not isinstance(loaded_runner, UltralyticsYoloRunner):
                raise TypeError("runtime detector loader returned an unexpected runner")
            supplements: list[DetectorProtocol] = []
            if bound.supplement_model_spec is not None:
                supplement_profile = bound.manifest.supplement_model_profile
                if supplement_profile is None:
                    raise CameraRuntimeError("camera runtime manifest is invalid")
                raw_supplement, loaded_supplement_runner, _, _ = load_yolo11_supplemental_detector(
                    bound.supplement_model_spec,
                    runner_factory=UltralyticsYoloRunner,
                    profile=supplement_profile,
                )
                if not isinstance(loaded_supplement_runner, UltralyticsYoloRunner):
                    raise TypeError("runtime supplemental loader returned an unexpected runner")
                supplements.append(
                    GlovesBootsSupplementDetector(
                        raw_supplement, emit_negatives=bound.manifest.supplement_emit_negatives
                    )
                    if supplement_profile == "gloves-boots-four-class"
                    else Nov26SupplementDetector(
                        DistanceDetailDetector(
                            raw_supplement,
                            include_goggles=bound.goggles_supplement_model_spec is None,
                        )
                        if supplement_profile == "nov26-distance"
                        else raw_supplement,
                        emit_negatives=bound.manifest.supplement_emit_negatives,
                        include_goggles=(bound.goggles_supplement_model_spec is None),
                    )
                )
            if bound.goggles_supplement_model_spec is not None:
                if (
                    bound.supplement_model_spec is None
                    or bound.manifest.supplement_model_profile not in SUPPLEMENTAL_PPE_PROFILES
                    or bound.manifest.goggles_supplement_model_profile
                    not in GOGGLES_SUPPLEMENT_PROFILES
                ):
                    raise CameraRuntimeError("camera runtime manifest is invalid")
                raw_goggles, loaded_goggles_supplement_runner, _, _ = (
                    load_yolo11_supplemental_detector(
                        bound.goggles_supplement_model_spec,
                        runner_factory=UltralyticsYoloRunner,
                        profile="nov26-12",
                    )
                )
                if not isinstance(loaded_goggles_supplement_runner, UltralyticsYoloRunner):
                    raise TypeError(
                        "runtime goggles supplement loader returned an unexpected runner"
                    )
                supplements.append(
                    Nov26GogglesOnlySupplementDetector(
                        GogglesScaleConsensusDetector(raw_goggles)
                        if bound.manifest.goggles_supplement_model_profile
                        in ("nov26-goggles-two-scale", "nov26-goggles-two-scale-hand-refine")
                        else raw_goggles,
                        emit_negatives=bound.manifest.supplement_emit_negatives,
                    )
                )
            if bound.mask_supplement_model_spec is not None:
                mask_profile = bound.manifest.mask_supplement_model_profile
                if mask_profile is None:
                    raise CameraRuntimeError("camera runtime manifest is invalid")
                raw_mask, loaded_mask_supplement_runner, _, _ = (
                    load_yolo11_mask_supplement_detector(
                        bound.mask_supplement_model_spec,
                        runner_factory=UltralyticsYoloRunner,
                        profile=mask_profile,
                    )
                )
                if not isinstance(loaded_mask_supplement_runner, UltralyticsYoloRunner):
                    raise TypeError("runtime mask supplement loader returned an unexpected runner")
                supplements.append(
                    Unified15MaskOnlySupplementDetector(raw_mask, profile=mask_profile)
                )
            if bound.present_only_object_model_spec is not None:
                present_profile = bound.manifest.present_only_object_model_profile
                if present_profile is None:
                    raise CameraRuntimeError("camera runtime manifest is invalid")
                present_spec = load_present_only_artifact_spec(
                    bound.present_only_object_model_spec,
                    profile=present_profile,
                )

                def _yoloe_runner_factory(
                    spec: PresentOnlyArtifactSpec,
                ) -> UltralyticsYoloePresentOnlyRunner:
                    return UltralyticsYoloePresentOnlyRunner(
                        prompt_embedding_path=spec.prompt_embedding_path,
                        prompt_embedding_sha256=spec.prompt_embedding_sha256,
                        prompt_names=tuple(name for _, name in spec.artifact.class_map),
                    )

                raw_present, loaded_present_only_runner, _, _ = load_yoloe_present_only_artifact(
                    present_spec,
                    runner_factory=_yoloe_runner_factory,
                )
                if not isinstance(loaded_present_only_runner, UltralyticsYoloePresentOnlyRunner):
                    raise TypeError("runtime present-only loader returned an unexpected runner")
                supplements.append(
                    PresentOnlyObjectSupplementDetector(
                        raw_present,
                        prompt_class_map=present_spec.artifact.class_map,
                        fall_gear_detail=present_spec.fall_gear_detail,
                        paired_hook_detail=present_spec.paired_hook_detail,
                        early_hook_detail=present_spec.early_hook_detail,
                        prompt_embedding_sha256=present_spec.prompt_embedding_sha256,
                        include_mask=(getattr(bound, "mask_supplement_model_spec", None) is None),
                    )
                )
            if len(supplements) == 1:
                detector = SupplementalPpeDetector(core=detector, supplement=supplements[0])
            elif len(supplements) > 1:
                detector = SupplementalPpeDetector(
                    core=detector,
                    supplement=CompositeSupplementalDetector(
                        tuple(supplements),
                        refine_hands=bound.manifest.goggles_supplement_model_profile
                        in ("nov26-goggles-hand-refine", "nov26-goggles-two-scale-hand-refine"),
                    ),
                )
            if bound.person_model_spec is not None:
                persons, loaded_person_runner, _, _ = load_yolo11_person_detector(
                    bound.person_model_spec, runner_factory=UltralyticsYoloRunner
                )
                if not isinstance(loaded_person_runner, UltralyticsYoloRunner):
                    raise TypeError("runtime person loader returned an unexpected runner")
                detector = PersonAnchoredPpeDetector(ppe=detector, persons=persons)
            if bound.eye_localization_model_spec is not None:
                loaded_eye_landmark_extractor, _ = load_yunet_eye_landmark_extractor(
                    bound.eye_localization_model_spec
                )
            if runtime_settings.preview_object_overlay_v2 and preview_port is not None:
                shared = PriorityDetectorLane(detector)
            else:
                shared = (
                    SerializingDetector(detector)
                    if any(
                        item is not None
                        for item in (
                            loaded_person_runner,
                            loaded_supplement_runner,
                            loaded_goggles_supplement_runner,
                            loaded_mask_supplement_runner,
                            loaded_present_only_runner,
                        )
                    )
                    else share_detector(detector, loaded_runner)
                )
            warmup_camera = bound.cameras[0]
            await shared.detect(
                _synthetic_warmup_frame(warmup_camera.camera_external_id, warmup_camera.stream_id)
            )
        except BaseException:

            def _close_if_closable(candidate: object) -> None:
                close = getattr(candidate, "close", None)
                if callable(close):
                    close()

            with ExitStack() as stack:
                for candidate in (
                    loaded_runner,
                    loaded_supplement_runner,
                    loaded_goggles_supplement_runner,
                    loaded_mask_supplement_runner,
                    loaded_present_only_runner,
                    loaded_person_runner,
                    loaded_eye_landmark_extractor,
                ):
                    stack.callback(_close_if_closable, candidate)
            raise
        runner = loaded_runner
        supplement_runner = loaded_supplement_runner
        goggles_supplement_runner = loaded_goggles_supplement_runner
        mask_supplement_runner = loaded_mask_supplement_runner
        present_only_runner = loaded_present_only_runner
        person_runner = loaded_person_runner
        eye_landmark_extractor = loaded_eye_landmark_extractor
        return shared

    async def close_model() -> None:
        with ExitStack() as stack:
            for item in (
                runner,
                supplement_runner,
                goggles_supplement_runner,
                mask_supplement_runner,
                present_only_runner,
                person_runner,
                eye_landmark_extractor,
            ):
                if item is not None:
                    stack.callback(item.close)

    def build_sessions(detector: DetectorProtocol) -> tuple[CameraSession, ...]:
        def backend_client_factory() -> BackendClient:
            client = BackendClient.from_settings(runtime_settings)
            backend_clients.append(client)
            return client

        def source_factory(config: StreamConfig) -> OpenCvFrameSource | BrowserUplinkFrameSource:
            assignment = browser_assignment
            if assignment is None:
                return OpenCvFrameSource(config, live_read_attempts=3 if config.is_live else 1)
            backend = backend_client_factory()

            async def read_packet(after_sequence: int) -> dict[str, object] | None:
                return await _read_browser_frame_packet(backend, assignment, after_sequence)

            http_source = BrowserUplinkFrameSource.from_frame_reader(
                read_packet,
                stream_id=config.stream_id,
                camera_external_id=config.camera_external_id,
                session_id=assignment.lease_id,
            )
            if browser_push_source is not None:
                return HybridBrowserFrameSource(
                    push_source=browser_push_source,
                    fallback_source=http_source,
                )
            return http_source

        return assemble_sessions(
            plans,
            detector,
            backend_client_factory=backend_client_factory,
            source_factory=source_factory,
            evidence_max_bytes=bound.manifest.evidence_max_bytes,
            delivery_interval_seconds=bound.manifest.delivery_interval_seconds,
            experimental_model_profile=bound.manifest.experimental_model_profile,
            supplement_model_profile=bound.manifest.supplement_model_profile,
            goggles_supplement_model_profile=bound.manifest.goggles_supplement_model_profile,
            supplement_emit_negatives=bound.manifest.supplement_emit_negatives,
            present_only_object_model_profile=bound.manifest.present_only_object_model_profile,
            mask_supplement_model_profile=bound.manifest.mask_supplement_model_profile,
            observation_schema_version=bound.manifest.observation_schema_version,
            preview_observers=observers if preview_port is not None else None,
            request_tracked_frame_progress=runtime_settings.tracked_frame_request_progress,
            combined_tracked_frame_delivery=runtime_settings.tracked_frame_combined_delivery,
            tracked_frame_detect_ahead=runtime_settings.tracked_frame_detect_ahead,
            preliminary_object_preview=runtime_settings.preview_object_overlay_v2,
            eye_landmark_extractor=eye_landmark_extractor,
        )

    def build_auxiliary_pollers() -> tuple[SafetyFaceJobPoller, ...]:
        if not runtime_settings.auto_face_job_drain:
            return ()
        claim_provider = build_live_claim_provider(plans)
        if claim_provider is None:
            return ()
        drain_client = BackendClient.from_settings(runtime_settings, max_retries=0)
        backend_clients.append(drain_client)
        return (
            SafetyFaceJobPoller(
                client=drain_client,
                claim_provider=claim_provider,
            ),
        )

    async def close_clients() -> None:
        for client in backend_clients:
            await client.aclose()
        await close_configuration_clients(plans)

    try:
        plan = RuntimePlan(
            preflight=preflight,
            open_model=open_model,
            close_model=close_model,
            build_sessions=build_sessions,
            build_auxiliary_pollers=build_auxiliary_pollers,
        )
        preview_options: dict[str, object] = {}
        if source_control_profile is not None and expected_resume is not None:
            preview_options["worker_generation_ids"] = {
                bound.cameras[
                    0
                ].camera_external_id: expected_resume.generationBinding.workerGenerationId
            }
        elif browser_assignment is not None and generation_override is not None:
            preview_options["worker_generation_ids"] = {
                bound.cameras[0].camera_external_id: generation_override.worker_generation_id
            }
            if browser_push_bindings is not None:
                preview_options["browser_push_bindings"] = browser_push_bindings
        if runtime_settings.preview_object_overlay_v2:
            preview_options["allow_overlay_v2"] = True
        with ExitStack() as runtime_context:
            if _dedicated_cli and not check_only:
                runtime_context.enter_context(
                    multi_camera_probe([camera.source_config for camera in bound.cameras])
                )
            runtime_context.enter_context(inference_execution())
            if check_only:
                report = await execute_runtime(
                    plan,
                    check_cameras=tuple(
                        (camera.stream_id, camera.camera_external_id) for camera in bound.cameras
                    ),
                )
            elif preview_port is None:
                report = await execute_runtime(plan)
            else:
                report = await run_with_camera_preview(
                    plan,
                    observers,
                    runtime_settings.preview_service_token,
                    host=str(runtime_settings.host),
                    port=preview_port,
                    **preview_options,
                )
    finally:
        if browser_push_source is not None:
            browser_push_source.revoke()
        await _finish_cleanup(close_clients())

    return report


def run(argv: list[str] | None = None, *, _dedicated_cli: bool = False) -> int:
    args = build_parser().parse_args(argv)
    preview_options = {} if args.preview_port is None else {"preview_port": args.preview_port}
    resume_options = {"require_resume_manifest": True} if args.require_resume_manifest else {}
    if _dedicated_cli:
        resume_options["_dedicated_cli"] = True
    if args.browser_reader_assignment_file is not None:
        resume_options["browser_reader_assignment_file"] = args.browser_reader_assignment_file
    if args.check:
        resume_options["check_only"] = True
    try:
        if args.source_control_profile is not None:
            return asyncio.run(
                run_manifest(
                    args.manifest,
                    source_control_profile=args.source_control_profile,
                    expected_camera_id=args.expected_camera_id,
                    generation_credential_file=args.generation_credential_file,
                    expected_outbox=args.expected_outbox,
                    **preview_options,
                    **resume_options,
                )
            )
        if any(
            value is not None
            for value in (
                args.generation_credential_file,
                args.expected_camera_id,
                args.expected_outbox,
            )
        ):
            return asyncio.run(
                run_manifest(
                    args.manifest,
                    generation_credential_file=args.generation_credential_file,
                    expected_camera_id=args.expected_camera_id,
                    expected_outbox=args.expected_outbox,
                    **preview_options,
                    **resume_options,
                )
            )
        return asyncio.run(run_manifest(args.manifest, **preview_options, **resume_options))
    except KeyboardInterrupt:
        return 130
    except CameraRuntimeError as exc:
        print(
            json.dumps(
                {"error": "CameraRuntimeError", "message": str(exc)},
                separators=(",", ":"),
            )
        )
        return 1
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__}, separators=(",", ":")))
        return 1


def main() -> None:
    raise SystemExit(run(_dedicated_cli=True))


if __name__ == "__main__":
    main()
