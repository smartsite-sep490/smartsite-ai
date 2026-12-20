"""Build per-camera MF05/MF06 sessions that share one detector."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal
from uuid import UUID

from smartsite_ai.core.region_configuration_store import RegionConfigurationStore
from smartsite_ai.domain.configuration_bundle import CameraConfigurationBundle
from smartsite_ai.domain.mask_policy_configuration_bundle import MaskCameraPolicyConfigurationBundle
from smartsite_ai.domain.policy_configuration_bundle import CameraPolicyConfigurationBundle
from smartsite_ai.evidence.local_publisher import LocalEvidencePublisher
from smartsite_ai.inference.ppe_profiles import (
    GOGGLES_SUPPLEMENT_PROFILES,
    MASK_SUPPLEMENT_PROFILES,
    SUPPLEMENTAL_PPE_PROFILES,
    ExperimentalPpeProfile,
    GogglesSupplementProfile,
    MaskSupplementProfile,
    PresentOnlyObjectProfile,
    SupplementalPpeProfile,
    experimental_ppe_profile,
)
from smartsite_ai.inference.protocol import DetectorProtocol, EyeLandmarkExtractorProtocol
from smartsite_ai.ingestion.browser_uplink import BrowserUplinkFrameSource
from smartsite_ai.ingestion.config import StreamConfig
from smartsite_ai.ingestion.queue import PreviewFrameQueue
from smartsite_ai.ingestion.status import StreamState
from smartsite_ai.ingestion.worker import StreamWorker
from smartsite_ai.integrations.backend_client import BackendClient
from smartsite_ai.integrations.backend_configuration_client import (
    BackendConfigurationClient,
    ConfigurationBundleResult,
)
from smartsite_ai.integrations.configuration_poller import CameraConfigurationPoller
from smartsite_ai.integrations.frame_evidence_upload import TrackedFrameEvidenceUploader
from smartsite_ai.integrations.outbox import OutboxDispatcher, SqliteEventOutbox
from smartsite_ai.integrations.worker_generation import (
    GenerationBoundSource,
    WorkerGenerationCredential,
    load_worker_generation,
)
from smartsite_ai.pipelines.analysis_frame import AnalysisFrame, PreliminaryObjectFrame
from smartsite_ai.pipelines.mf05_mf06 import Mf05Mf06Pipeline
from smartsite_ai.pipelines.ppe import PpePipeline
from smartsite_ai.pipelines.zones import RestrictedZonePipeline
from smartsite_ai.processing_worker import HeadlessCameraProcessingWorker, TrackedCapturePolicy
from smartsite_ai.runtime.analysis_preview import AnalysisPreviewObserver
from smartsite_ai.runtime.inference_lane import PriorityDetectorLane
from smartsite_ai.runtime.manifest import BoundCamera, BoundManifest, CameraRuntimeError
from smartsite_ai.runtime.media_preview import CameraPreviewObserver
from smartsite_ai.runtime.preliminary_preview import PreliminaryObjectPreviewWorker
from smartsite_ai.runtime.supervisor import (
    CameraOutcome,
    CameraSession,
    _finish_cleanup,
    startup_outcomes,
)
from smartsite_ai.tracking.continuity import FrameContinuityPolicy
from smartsite_ai.tracking.iou_tracker import IoUPersonTracker

SourceFactory = Callable[[StreamConfig], object]
BackendClientFactory = Callable[[], BackendClient]
ConfigurationClientFactory = Callable[[], BackendConfigurationClient]


@dataclass(frozen=True, slots=True)
class CameraPlan:
    bound: BoundCamera
    store: RegionConfigurationStore
    poller: CameraConfigurationPoller
    configuration_client: BackendConfigurationClient
    generation: WorkerGenerationCredential | None = None


def _ppe_pipeline_for_runtime(
    *,
    experimental_model_profile: ExperimentalPpeProfile | None,
    supplement_model_profile: SupplementalPpeProfile | None,
    supplement_emit_negatives: bool,
    allow_mask: bool,
    present_only_object_model_profile: PresentOnlyObjectProfile | None = None,
    mask_supplement_model_profile: MaskSupplementProfile | None = None,
) -> PpePipeline:
    if mask_supplement_model_profile not in (None, *MASK_SUPPLEMENT_PROFILES):
        raise CameraRuntimeError("unsupported mask supplement PPE profile")
    if present_only_object_model_profile not in (None, "yoloe-present-mhh-3"):
        raise CameraRuntimeError("unsupported present-only object profile")
    if mask_supplement_model_profile is not None and (
        experimental_model_profile is not None
        or supplement_model_profile not in SUPPLEMENTAL_PPE_PROFILES
        or not supplement_emit_negatives
    ):
        raise CameraRuntimeError(
            "Mask supplement profile requires supplemental nov26-12 with emit_negatives"
        )
    if present_only_object_model_profile is not None and (
        experimental_model_profile is not None
        or (allow_mask and mask_supplement_model_profile not in MASK_SUPPLEMENT_PROFILES)
    ):
        raise CameraRuntimeError(
            "Present-only object profile cannot combine with experimental or v1.8 Mask profiles"
        )
    if supplement_model_profile is not None:
        if experimental_model_profile is not None or (
            allow_mask
            and (
                not supplement_emit_negatives
                or mask_supplement_model_profile not in MASK_SUPPLEMENT_PROFILES
            )
        ):
            raise CameraRuntimeError(
                "Supplemental nov26 profile cannot combine with experimental or v1.8 Mask profiles"
            )
        pipeline = PpePipeline.for_supplemental_profile(
            supplement_model_profile,
            emit_negatives=supplement_emit_negatives,
            allow_mask=allow_mask,
        )
    else:
        profile = experimental_ppe_profile(experimental_model_profile)
        pipeline = PpePipeline.for_model_profile(profile, allow_mask=allow_mask)
    if present_only_object_model_profile == "yoloe-present-mhh-3":
        # A shared Mask detector must not leak observations into a v1.7 camera.
        pipeline.enable_regional_presence(include_mask=mask_supplement_model_profile is None)
    return pipeline


async def preflight_manifest(
    bound: BoundManifest,
    *,
    configuration_client_factory: ConfigurationClientFactory,
    policy_v2_client_factory: ConfigurationClientFactory | None = None,
    policy_v21_client_factory: ConfigurationClientFactory | None = None,
    negotiated_policy_client_factory: ConfigurationClientFactory | None = None,
    generation_override: WorkerGenerationCredential | None = None,
    browser_capture_lease: UUID | None = None,
    check_only: bool = False,
) -> tuple[tuple[CameraOutcome, ...] | None, tuple[CameraPlan, ...]]:
    """Confirm every camera region before a model or source is opened."""

    plans: list[CameraPlan] = []
    identities = [(camera.stream_id, camera.camera_external_id) for camera in bound.cameras]
    try:
        if generation_override is not None:
            # Only a trusted source-control or browser launch supplies this private value.
            # Revalidate even model_construct/model_copy instances before using it.
            generation_override = WorkerGenerationCredential.model_validate(
                generation_override.model_dump(by_alias=True)
            )
            if (
                len(bound.cameras) != 1
                or bound.cameras[0].entry.tracked_v17 is None
                or not bound.cameras[0].source_config.is_live
                or generation_override.camera_id != str(bound.cameras[0].entry.camera_id)
            ):
                raise CameraRuntimeError("Source-control generation binding is invalid")
            generation_override.ensure_current(datetime.now(UTC))
        for camera in bound.cameras:
            mask_profile = getattr(bound.manifest, "mask_tracking_profile_sha256", None)
            negotiating = mask_profile is not None
            tracked = camera.entry.tracked_v17 is not None
            wire_version = (
                getattr(camera.entry.tracked_v17, "wire_version", "1.7.0") if tracked else "1.7.0"
            )
            is_v18 = tracked and wire_version == "1.8.0"
            factory = (
                negotiated_policy_client_factory
                if negotiating
                else policy_v21_client_factory
                if is_v18
                else policy_v2_client_factory
                if tracked
                else configuration_client_factory
            )
            if factory is None:
                raise CameraRuntimeError(
                    "Tracked v1.8 requires an explicit v2.1 client"
                    if is_v18
                    else "Tracked v1.7 requires an explicit v2 client"
                )
            client = factory()
            try:
                generation = generation_override
                if generation is None and camera.entry.generation_credential_file is not None:
                    generation = load_worker_generation(
                        Path(camera.entry.generation_credential_file),
                        camera.entry.camera_id,
                        now=datetime.now(UTC),
                    )
                is_browser = camera.entry.source.kind == "browser"
                if is_browser != (browser_capture_lease is not None) or (
                    is_browser
                    and (
                        generation is None
                        or generation.stream_session_id != str(browser_capture_lease)
                    )
                ):
                    raise CameraRuntimeError(
                        "Browser reader lease does not match the worker generation"
                    )
                if camera.entry.assigned_configuration:
                    if generation is None or camera.entry.tracked_v17 is None:
                        raise CameraRuntimeError(
                            "Assigned configuration requires a worker generation"
                        )
                    client.bind_assigned_configuration(camera.entry.tracked_v17.site_id, generation)
                if negotiating:
                    if not tracked or not camera.entry.assigned_configuration or generation is None:
                        raise CameraRuntimeError(
                            "Policy negotiation requires assigned camera credentials"
                        )
                    selected = await client.fetch_bundle(
                        camera.entry.camera_id,
                        expected_camera_external_id=camera.camera_external_id,
                    )
                    if not isinstance(selected, ConfigurationBundleResult) or not isinstance(
                        selected.bundle,
                        (CameraPolicyConfigurationBundle, MaskCameraPolicyConfigurationBundle),
                    ):
                        raise CameraRuntimeError("Negotiated camera policy is unavailable")
                    if (
                        selected.bundle.camera_id != str(camera.entry.camera_id)
                        or selected.bundle.camera_external_id != camera.camera_external_id
                    ):
                        raise CameraRuntimeError("Negotiated camera policy scope changed")
                    is_v18 = isinstance(selected.bundle, MaskCameraPolicyConfigurationBundle)
                    selected_tracking = camera.entry.tracked_v17.model_copy(
                        update={
                            "wire_version": "1.8.0" if is_v18 else "1.7.0",
                            "profile_sha256": mask_profile
                            if is_v18
                            else camera.entry.tracked_v17.profile_sha256,
                        }
                    )
                    camera = BoundCamera(
                        camera.entry.model_copy(update={"tracked_v17": selected_tracking}),
                        source=camera.source,
                        source_config=camera.source_config,
                        outbox=camera.outbox,
                        evidence_dir=camera.evidence_dir,
                    )
                if generation is not None and not check_only:
                    await SqliteEventOutbox(camera.outbox).claim_worker_session(
                        camera.entry.camera_id,
                        UUID(generation.worker_generation_id),
                        UUID(generation.stream_session_id),
                        browser_capture=is_browser,
                    )
                ppe_pipeline = _ppe_pipeline_for_runtime(
                    experimental_model_profile=bound.manifest.experimental_model_profile,
                    supplement_model_profile=getattr(
                        bound.manifest, "supplement_model_profile", None
                    ),
                    supplement_emit_negatives=bool(
                        getattr(bound.manifest, "supplement_emit_negatives", False)
                    ),
                    allow_mask=is_v18,
                    present_only_object_model_profile=getattr(
                        bound.manifest, "present_only_object_model_profile", None
                    ),
                    mask_supplement_model_profile=getattr(
                        bound.manifest, "mask_supplement_model_profile", None
                    ),
                )
                store = RegionConfigurationStore(
                    allow_policy_v2=tracked and not is_v18,
                    allow_policy_v21=is_v18,
                    supported_ppe_items=frozenset(ppe_pipeline.supported_items),
                )
                poller = CameraConfigurationPoller(
                    client=client,
                    store=store,
                    camera_id=camera.entry.camera_id,
                    camera_external_id=camera.camera_external_id,
                    poll_interval_seconds=bound.manifest.poll_interval_seconds,
                    stale_after_seconds=bound.manifest.stale_after_seconds,
                    require_bundle=generation is not None
                    or camera.entry.partitioned_frame_delivery
                    or tracked,
                    pin_bundle_scope=tracked,
                )
                await poller.refresh()
                poller.ensure_fresh()
                fetched_bundle = await store.get_bundle(camera.camera_external_id)
                if is_v18 and not isinstance(fetched_bundle, MaskCameraPolicyConfigurationBundle):
                    raise CameraRuntimeError(
                        "Tracked v1.8 requires a v2.1 Mask configuration bundle"
                    )
                if (
                    tracked
                    and not is_v18
                    and not isinstance(fetched_bundle, CameraPolicyConfigurationBundle)
                ):
                    raise CameraRuntimeError("Tracked v1.7 requires a v2 configuration bundle")
                await _require_ppe_region(
                    store, camera.camera_external_id, camera.entry.ppe_region_id
                )
            except BaseException:
                await _finish_cleanup(client.aclose())
                raise
            plans.append(
                CameraPlan(
                    bound=camera,
                    store=store,
                    poller=poller,
                    configuration_client=client,
                    generation=generation,
                )
            )
    except asyncio.CancelledError:
        await _finish_cleanup(_close_plans(plans))
        raise
    except Exception as exc:
        await _finish_cleanup(_close_plans(plans))
        error_class = type(exc).__name__
        failed_stream = bound.cameras[len(plans)].stream_id
        failures = ((failed_stream, error_class),)
        return startup_outcomes(identities, failures), ()
    return None, tuple(plans)


def assemble_sessions(
    plans: Sequence[CameraPlan],
    detector: DetectorProtocol,
    *,
    backend_client_factory: BackendClientFactory,
    source_factory: SourceFactory,
    evidence_max_bytes: int,
    delivery_interval_seconds: float,
    experimental_model_profile: ExperimentalPpeProfile | None = None,
    supplement_model_profile: SupplementalPpeProfile | None = None,
    goggles_supplement_model_profile: GogglesSupplementProfile | None = None,
    supplement_emit_negatives: bool = False,
    present_only_object_model_profile: PresentOnlyObjectProfile | None = None,
    mask_supplement_model_profile: MaskSupplementProfile | None = None,
    observation_schema_version: Literal["1.0.0", "1.1.0"] = "1.0.0",
    preview_observers: dict[str, CameraPreviewObserver] | None = None,
    request_tracked_frame_progress: bool = False,
    combined_tracked_frame_delivery: bool = False,
    tracked_frame_detect_ahead: bool = False,
    preliminary_object_preview: bool = False,
    eye_landmark_extractor: EyeLandmarkExtractorProtocol | None = None,
) -> tuple[CameraSession, ...]:
    """Create isolated tracker, poller, outbox, and evidence state per camera."""

    if not 1 <= len(plans) <= 3:
        raise CameraRuntimeError("runtime requires 1 to 3 cameras")
    if type(request_tracked_frame_progress) is not bool:
        raise CameraRuntimeError("request_tracked_frame_progress must be a boolean")
    if type(preliminary_object_preview) is not bool:
        raise CameraRuntimeError("preliminary_object_preview must be a boolean")
    if type(combined_tracked_frame_delivery) is not bool or (
        combined_tracked_frame_delivery and not request_tracked_frame_progress
    ):
        raise CameraRuntimeError("Combined delivery requires explicit request-driven progress")
    if type(tracked_frame_detect_ahead) is not bool or (
        tracked_frame_detect_ahead and not request_tracked_frame_progress
    ):
        raise CameraRuntimeError(
            "Detect-ahead scheduling requires explicit request-driven progress"
        )
    if preview_observers is not None and (
        not isinstance(preview_observers, dict) or preview_observers
    ):
        raise CameraRuntimeError("Preview registry must be an empty per-runtime dictionary")
    if experimental_model_profile not in (None, "native-ppe-10", "unified-ppe-15"):
        raise CameraRuntimeError("unsupported experimental PPE profile")
    if supplement_model_profile not in (None, *SUPPLEMENTAL_PPE_PROFILES):
        raise CameraRuntimeError("unsupported supplemental PPE profile")
    if (
        supplement_model_profile == "gloves-boots-four-class"
        and goggles_supplement_model_profile not in GOGGLES_SUPPLEMENT_PROFILES
    ):
        raise CameraRuntimeError("gloves-boots-four-class requires the paired goggles specialist")
    if present_only_object_model_profile not in (None, "yoloe-present-mhh-3"):
        raise CameraRuntimeError("unsupported present-only object profile")
    if mask_supplement_model_profile not in (None, *MASK_SUPPLEMENT_PROFILES):
        raise CameraRuntimeError("unsupported mask supplement PPE profile")
    if type(supplement_emit_negatives) is not bool:
        raise CameraRuntimeError("supplement_emit_negatives must be a boolean")
    if (
        supplement_model_profile is not None
        or present_only_object_model_profile is not None
        or mask_supplement_model_profile is not None
    ) and experimental_model_profile is not None:
        raise CameraRuntimeError(
            "Supplemental profiles cannot combine with experimental PPE profile"
        )
    if mask_supplement_model_profile is not None and (
        supplement_model_profile not in SUPPLEMENTAL_PPE_PROFILES or not supplement_emit_negatives
    ):
        raise CameraRuntimeError(
            "Mask supplement profile requires supplemental nov26-12 with emit_negatives"
        )
    if observation_schema_version not in ("1.0.0", "1.1.0"):
        raise CameraRuntimeError("unsupported observation schema version")
    if (
        experimental_model_profile is not None
        or supplement_model_profile is not None
        or mask_supplement_model_profile is not None
    ) and observation_schema_version != "1.1.0":
        raise CameraRuntimeError("expanded PPE requires a configured v1.1.0 consumer")
    sessions: list[CameraSession] = []
    priority_lane: PriorityDetectorLane | None = None
    if preliminary_object_preview and preview_observers is not None:
        priority_lane = (
            detector
            if isinstance(detector, PriorityDetectorLane)
            else PriorityDetectorLane(detector)
        )
    for plan in plans:
        camera = plan.bound
        tracked_options = camera.entry.tracked_v17
        tracked_wire_version: Literal["1.7.0", "1.8.0"] = (
            getattr(tracked_options, "wire_version", "1.7.0")
            if tracked_options is not None
            else "1.7.0"
        )
        is_v18 = tracked_options is not None and tracked_wire_version == "1.8.0"
        sampled = camera.entry.sampled_continuity
        if sampled is not None and (tracked_options is None or not camera.source_config.is_live):
            raise CameraRuntimeError("Sampled continuity requires a tracked LIVE camera")
        continuity_policy = (
            FrameContinuityPolicy(
                max_source_sequence_gap=sampled.max_source_sequence_gap,
                max_capture_gap=timedelta(milliseconds=sampled.max_capture_gap_ms),
            )
            if sampled is not None
            else None
        )
        tracked_capture = None
        if tracked_options is not None:
            if (
                plan.generation is None
                or camera.evidence_dir is None
                or not camera.source_config.is_live
            ):
                raise CameraRuntimeError(
                    "Tracked v1.7 requires a live generation and evidence storage"
                )
            tracked_capture = TrackedCapturePolicy(
                credential=plan.generation,
                site_id=str(tracked_options.site_id),
                profile_sha256=tracked_options.profile_sha256,
                pending_seconds=tracked_options.pending_seconds,
                predecessor_wait_seconds=tracked_options.predecessor_wait_seconds,
                max_pending=tracked_options.max_pending,
                max_bytes=tracked_options.max_bytes,
                continuity_policy=continuity_policy,
            )
        evidence_publisher = None
        if camera.evidence_dir is not None:
            evidence_publisher = LocalEvidencePublisher(
                root_dir=camera.evidence_dir,
                max_jpeg_bytes=evidence_max_bytes,
                bind_content_hash=camera.entry.partitioned_frame_delivery
                or tracked_capture is not None,
            )
        person_tracking = camera.entry.person_tracking
        pipeline = Mf05Mf06Pipeline(
            tracker=IoUPersonTracker(
                require_motion_after_dropout=True,
                continuity_policy=continuity_policy,
                new_track_confidence=(
                    person_tracking.new_track_confidence if person_tracking is not None else None
                ),
                new_track_confirmation_frames=(
                    person_tracking.new_track_confirmation_frames
                    if person_tracking is not None
                    else 1
                ),
                association_iou_margin=(
                    person_tracking.association_iou_margin if person_tracking is not None else None
                ),
            ),
            ppe=_ppe_pipeline_for_runtime(
                experimental_model_profile=experimental_model_profile,
                supplement_model_profile=supplement_model_profile,
                supplement_emit_negatives=supplement_emit_negatives,
                allow_mask=is_v18,
                present_only_object_model_profile=present_only_object_model_profile,
                mask_supplement_model_profile=mask_supplement_model_profile,
            ),
            zones=RestrictedZonePipeline(
                continuity_policy=continuity_policy, anchor=camera.entry.zone_anchor
            ),
            ppe_region_id=str(camera.entry.ppe_region_id),
            schema_version=observation_schema_version,
            tracked_v17=tracked_capture is not None,
            tracked_wire_version=tracked_wire_version,
        )
        source = source_factory(camera.source_config)
        browser_lease = (
            source.assigned_session_id if isinstance(source, BrowserUplinkFrameSource) else None
        )
        if browser_lease is not None and tracked_capture is None:
            raise CameraRuntimeError("Browser webcam requires a tracked generation")
        if plan.generation is not None:
            plan.generation.ensure_current(datetime.now(UTC))
            source = GenerationBoundSource(
                source, plan.generation, browser_uplink_session_id=browser_lease
            )
            plan.poller.enable_generation_ack(source)
        outbox = SqliteEventOutbox(
            camera.outbox,
            tracked_initial_result_delay=(
                timedelta(0)
                if tracked_capture is not None and request_tracked_frame_progress
                else timedelta(milliseconds=100)
            ),
        )
        delivery_backend = backend_client_factory()
        preview_queue = PreviewFrameQueue() if preview_observers is not None else None
        stream = StreamWorker(
            config=camera.source_config,
            source=source,
            preview_frames=preview_queue,
            browser_uplink_session_id=browser_lease,
        )
        preview = None
        analysis = None
        worker_ref: list[HeadlessCameraProcessingWorker] = []
        if preview_queue is not None:

            async def current_analysis(
                item: AnalysisFrame | PreliminaryObjectFrame,
                stream=stream,
                store=plan.store,
                poller=plan.poller,
            ) -> bool:
                try:
                    poller.ensure_fresh()
                except Exception:
                    return False
                current = await store.get_active_configuration(item.frame.camera_external_id)
                return current is item.configuration and stream.owns_current_frame(item.frame)

            analysis = AnalysisPreviewObserver(
                camera.camera_external_id,
                current=current_analysis,
                owns_frame=stream.owns_current_frame,
            )
            preliminary_worker = None
            if (
                preliminary_object_preview
                and priority_lane is not None
                and camera.source_config.is_live
            ):
                preliminary_worker = PreliminaryObjectPreviewWorker(
                    camera_external_id=camera.camera_external_id,
                    ppe_region_id=str(camera.entry.ppe_region_id),
                    lane=priority_lane,
                    analysis=analysis,
                    configuration_provider=plan.store.get_active_configuration,
                    configuration_guard=plan.poller.ensure_fresh,
                    owns_frame=stream.owns_current_frame,
                    durable_sequence=lambda sid, ref=worker_ref: (
                        ref[0].latest_durable_sequence(sid) if ref else None
                    ),
                    person_min_confidence=(
                        person_tracking.new_track_confidence
                        if person_tracking is not None
                        else None
                    ),
                    zone_anchor=camera.entry.zone_anchor,
                    eye_landmark_extractor=eye_landmark_extractor,
                )
            preview = CameraPreviewObserver(
                camera.camera_external_id,
                preview_queue,
                source_kind="LIVE" if camera.source_config.is_live else "REPLAY",
                is_streaming=lambda stream=stream: stream.state == StreamState.STREAMING,
                analysis=analysis,
                preliminary=preliminary_worker,
            )
            preview_observers[camera.camera_external_id] = preview
        worker_detector = (
            priority_lane.durable_detector() if priority_lane is not None else detector
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=worker_detector,
            pipeline=pipeline,
            ppe_region_id=str(camera.entry.ppe_region_id),
            configurations=plan.store,
            outbox=outbox,
            dispatcher=OutboxDispatcher(
                outbox,
                delivery_backend,
                generation_credential=plan.generation
                if tracked_capture is not None or camera.entry.generation_bound_event_delivery
                else None,
                tracked_batch_limit=tracked_capture.max_pending
                if tracked_capture is not None
                else None,
                tracked_evidence_upload=TrackedFrameEvidenceUploader(
                    delivery_backend, camera.evidence_dir
                )
                if camera.entry.private_evidence_upload and camera.evidence_dir is not None
                else None,
                request_tracked_frame_progress=(
                    tracked_capture is not None and request_tracked_frame_progress
                ),
                combined_tracked_delivery=(
                    tracked_capture is not None and combined_tracked_frame_delivery
                ),
            ),
            tracked_capture=tracked_capture,
            confirm_tracked_before_capture=(
                tracked_capture is not None and request_tracked_frame_progress
            ),
            tracked_detect_ahead=(tracked_capture is not None and tracked_frame_detect_ahead),
            analysis_observer=analysis.offer if analysis is not None else None,
            experimental_object_preview=(
                experimental_model_profile == "unified-ppe-15"
                or supplement_model_profile in SUPPLEMENTAL_PPE_PROFILES
                or mask_supplement_model_profile in MASK_SUPPLEMENT_PROFILES
                or present_only_object_model_profile == "yoloe-present-mhh-3"
            ),
            delivery_context_provider=plan.poller.snapshot_delivery_context
            if tracked_capture is not None or camera.entry.generation_bound_event_delivery
            else None,
            configuration_guard=plan.poller.ensure_fresh,
            delivery_interval_seconds=delivery_interval_seconds,
            evidence_publisher=evidence_publisher,
            partitioned_frame_delivery=camera.entry.partitioned_frame_delivery,
            eye_landmark_extractor=eye_landmark_extractor,
        )
        worker_ref.append(worker)
        sessions.append(
            CameraSession(
                stream_id=camera.stream_id,
                camera_external_id=camera.camera_external_id,
                worker=worker,
                poller=plan.poller,
                preview=preview,
            )
        )
    return tuple(sessions)


async def close_configuration_clients(plans: Sequence[CameraPlan]) -> None:
    await _close_plans(plans)


async def _close_plans(plans: Sequence[CameraPlan]) -> None:
    for plan in plans:
        await plan.configuration_client.aclose()


async def _require_ppe_region(
    store: RegionConfigurationStore,
    camera_external_id: str,
    ppe_region_id: UUID,
) -> None:
    configuration = await store.get_active_configuration(camera_external_id)
    if configuration is None:
        raise CameraRuntimeError("Backend returned no active camera region configuration")
    if isinstance(
        configuration,
        (
            CameraConfigurationBundle,
            CameraPolicyConfigurationBundle,
            MaskCameraPolicyConfigurationBundle,
        ),
    ):
        return
    expected = str(ppe_region_id).casefold()
    if not any(region.region_id.casefold() == expected for region in configuration.regions):
        raise CameraRuntimeError(
            "configured PPE region is absent from the active camera configuration"
        )


__all__ = [
    "CameraPlan",
    "assemble_sessions",
    "close_configuration_clients",
    "preflight_manifest",
]
