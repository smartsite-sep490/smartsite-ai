"""MF05/MF06 orchestration into the locked technical observation event."""

from collections.abc import Mapping
from typing import Literal
from uuid import UUID

from smartsite_ai.core.region_configuration_store import CameraBundle
from smartsite_ai.domain.configuration_bundle import CameraConfigurationBundle
from smartsite_ai.domain.mask_policy_configuration_bundle import MaskCameraPolicyConfigurationBundle
from smartsite_ai.domain.observations import (
    FrameDimensions,
    PersonObservation,
    TechnicalObservationEvent,
)
from smartsite_ai.domain.policy_configuration_bundle import CameraPolicyConfigurationBundle
from smartsite_ai.domain.regions import CameraRegionConfiguration
from smartsite_ai.domain.tracked_observations import TrackedScopeTransitionRequired
from smartsite_ai.inference.models import DetectionBatch
from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.pipelines._geometry import (
    FaceEyeMouthLandmarks,
    OwnerBoxKey,
    to_observation_bounding_box,
)
from smartsite_ai.pipelines.observation_frame import ObservationFrame
from smartsite_ai.pipelines.ppe import PpePipeline
from smartsite_ai.pipelines.zones import RestrictedZonePipeline, ZoneTemporalState
from smartsite_ai.tracking.iou_tracker import IoUPersonTracker
from smartsite_ai.tracking.protocol import TrackerProtocol


class Mf05Mf06Pipeline:
    """Run tracking, PPE association and zone-entry observation generation."""

    def __init__(
        self,
        *,
        tracker: TrackerProtocol,
        ppe: PpePipeline,
        zones: RestrictedZonePipeline,
        ppe_region_id: str,
        schema_version: Literal["1.0.0", "1.1.0"] = "1.0.0",
        tracked_v17: bool = False,
        tracked_wire_version: Literal["1.7.0", "1.8.0"] = "1.7.0",
    ) -> None:
        if not ppe_region_id:
            raise ValueError("ppe_region_id must not be empty")
        if schema_version not in ("1.0.0", "1.1.0"):
            raise ValueError("unsupported observation schema version")
        if schema_version == "1.0.0" and ppe.minimum_schema_version == "1.1.0":
            raise ValueError("expanded PPE requires a configured v1.1.0 consumer")
        if tracked_wire_version not in ("1.7.0", "1.8.0"):
            raise ValueError("unsupported tracked observation wire version")
        if tracked_wire_version == "1.8.0" and (not tracked_v17 or not ppe.allows_mask):
            raise ValueError("Tracked v1.8 requires tracked mode and opt-in Mask PPE support")
        self._tracker = tracker
        self._ppe = ppe
        self._zones = zones
        self._ppe_region_id = ppe_region_id.casefold()
        self._schema_version = schema_version
        self._tracked_v17 = tracked_v17
        self._tracked_wire_version: Literal["1.7.0", "1.8.0"] = tracked_wire_version
        self._tracked_scope: (
            tuple[str, str, UUID, int, str, int, int, int, str, str, str] | None
        ) = None

    @property
    def tracked_wire_version(self) -> Literal["1.7.0", "1.8.0"]:
        return self._tracked_wire_version

    @property
    def allows_mask(self) -> bool:
        return self._tracked_wire_version == "1.8.0" and self._ppe.allows_mask

    @property
    def zone_anchor(self) -> Literal["BOTTOM_CENTER", "BOX_CENTER"]:
        return self._zones.anchor

    def checkpoint_temporal_state(self) -> ZoneTemporalState:
        return self._zones.checkpoint_temporal_state()

    def restore_temporal_state(self, state: object) -> None:
        if not isinstance(state, ZoneTemporalState):
            raise TypeError("Invalid zone confirmation checkpoint")
        # Keep processed tracking state and its monotonically allocated IDs.
        self._zones.restore_temporal_state(state)

    def checkpoint_derived_state(
        self,
    ) -> tuple[ZoneTemporalState, object | None, tuple[object, ...] | None]:
        """Capture full derived pipeline state (zones, tracker/segments, tracked scope)."""
        checkpoint_tracker = getattr(self._tracker, "checkpoint_state", None)
        tracker_state = checkpoint_tracker() if checkpoint_tracker is not None else None
        return (self._zones.checkpoint_temporal_state(), tracker_state, self._tracked_scope)

    def restore_derived_state(self, state: object) -> None:
        if (
            not isinstance(state, tuple)
            or len(state) != 3
            or not isinstance(state[0], ZoneTemporalState)
        ):
            raise TypeError("Invalid pipeline derived checkpoint")
        zone_state, tracker_state, tracked_scope = state
        self._zones.restore_temporal_state(zone_state)
        restore_tracker = getattr(self._tracker, "restore_state", None)
        if restore_tracker is not None and tracker_state is not None:
            restore_tracker(tracker_state)
        self._tracked_scope = tracked_scope

    def process(
        self,
        batch: DetectionBatch,
        *,
        region_configuration: CameraRegionConfiguration | CameraBundle,
        event_id: str,
        face_landmarks_by_owner: Mapping[OwnerBoxKey, FaceEyeMouthLandmarks] | None = None,
    ) -> TechnicalObservationEvent | None:
        """Create one technical event, or ``None`` when no person is observable."""

        frame = self.observe(
            batch,
            region_configuration=region_configuration,
            event_id=event_id,
            face_landmarks_by_owner=face_landmarks_by_owner,
        )
        return None if frame is None else frame.to_event()

    def observe(
        self,
        batch: DetectionBatch,
        *,
        region_configuration: CameraRegionConfiguration | CameraBundle,
        event_id: str,
        source_frame: FrameEnvelope | None = None,
        face_landmarks_by_owner: Mapping[OwnerBoxKey, FaceEyeMouthLandmarks] | None = None,
    ) -> ObservationFrame | None:
        """Observe the whole frame before transport capacity or delivery filtering."""

        frame = self.observe_frame(
            batch,
            region_configuration=region_configuration,
            event_id=event_id,
            source_frame=source_frame,
            face_landmarks_by_owner=face_landmarks_by_owner,
        )
        return frame if frame.observations else None

    def observe_frame(
        self,
        batch: DetectionBatch,
        *,
        region_configuration: CameraRegionConfiguration | CameraBundle,
        event_id: str,
        source_frame: FrameEnvelope | None = None,
        face_landmarks_by_owner: Mapping[OwnerBoxKey, FaceEyeMouthLandmarks] | None = None,
    ) -> ObservationFrame:
        """Keep captured-frame lifecycle internally, including no-person observations.

        Call exactly one observation path per source batch. Empty observations are
        not a safety/Zone EXIT claim or a serializable empty legacy event. Failed
        capture/inference has no batch here and must not be converted to emptiness.
        """
        is_policy_bundle = isinstance(
            region_configuration,
            (CameraPolicyConfigurationBundle, MaskCameraPolicyConfigurationBundle),
        )
        if self._tracked_v17 != is_policy_bundle:
            raise ValueError("Tracked v1.7 PPE requires a v2 camera policy bundle")
        if self._tracked_v17:
            if self._tracked_wire_version == "1.8.0" and not isinstance(
                region_configuration, MaskCameraPolicyConfigurationBundle
            ):
                raise ValueError("Tracked v1.8 PPE requires a v2.1 Mask policy bundle")
            if self._tracked_wire_version == "1.7.0" and not isinstance(
                region_configuration, CameraPolicyConfigurationBundle
            ):
                raise ValueError("Tracked v1.7 PPE requires a v2.0 camera policy bundle")
        if batch.camera_external_id != region_configuration.camera_external_id:
            raise ValueError(
                "camera region configuration does not match the detection batch camera"
            )
        ppe_region = next(
            (
                region
                for region in region_configuration.regions
                if region.region_id.casefold() == self._ppe_region_id
            ),
            None,
        )
        is_bundle = isinstance(
            region_configuration,
            (
                CameraConfigurationBundle,
                CameraPolicyConfigurationBundle,
                MaskCameraPolicyConfigurationBundle,
            ),
        )
        if ppe_region is None and not is_bundle:
            raise ValueError(
                f"PPE observation region {self._ppe_region_id!r} is not in the configuration"
            )

        if self._tracked_v17:
            scope = (
                region_configuration.camera_id,
                batch.stream_id,
                batch.session_id,
                region_configuration.configuration_version,
                region_configuration.bundle_sha256,
                region_configuration.view_revision,
                batch.frame_width,
                batch.frame_height,
                batch.model_artifact_id,
                batch.model_version,
                batch.model_sha256,
            )
            if self._tracked_scope is not None and self._tracked_scope != scope:
                raise TrackedScopeTransitionRequired(
                    "Tracked source requires a trusted scope transition"
                )
            self._tracked_scope = scope
        revision = region_configuration.view_revision if is_bundle else None
        if source_frame is not None and isinstance(self._tracker, IoUPersonTracker):
            tracked_frame = self._tracker.update(
                batch, view_revision=revision, source_frame=source_frame
            )
        else:
            tracked_frame = self._tracker.update(batch, view_revision=revision)
        person_observations = tuple(
            PersonObservation.model_validate(
                {
                    "type": "PERSON",
                    "trackId": person.track_id,
                    "confidence": person.detection.confidence,
                    "boundingBox": to_observation_bounding_box(person.bounding_box).to_wire_dict(),
                }
            )
            for person in tracked_frame.persons
        )
        ppe_landmark_kwargs = (
            {"face_landmarks_by_owner": face_landmarks_by_owner} if face_landmarks_by_owner else {}
        )
        if is_policy_bundle:
            observations_by_region = []
            for region in region_configuration.regions:
                required = region_configuration.resolve_ppe_policy((region.region_id,)).required_ppe
                if required:
                    observations_by_region.extend(
                        observation
                        for observation in self._ppe.process(
                            tracked_frame, region, **ppe_landmark_kwargs
                        )
                        if observation.ppe_item in required
                    )
                    if self._tracked_v17:
                        observations_by_region.extend(
                            self._ppe.process_regional_presence(
                                tracked_frame,
                                region,
                                include_mask=self._tracked_wire_version != "1.8.0",
                            )
                        )
            if self._tracked_v17:
                observations_by_region.extend(
                    self._ppe.process_camera(
                        tracked_frame,
                        region_configuration.regions,
                        region_configuration.resolve_ppe_policy(()).required_ppe,
                        **ppe_landmark_kwargs,
                    )
                )
            ppe_observations = tuple(observations_by_region)
            restricted_zone_configuration = region_configuration.to_region_configuration()
        elif isinstance(region_configuration, CameraConfigurationBundle):
            ppe_observations = tuple(
                observation
                for region in region_configuration.regions
                if region.required_ppe
                for observation in self._ppe.process(tracked_frame, region, **ppe_landmark_kwargs)
                if observation.ppe_item in region.required_ppe
            )
            restricted_zone_configuration = region_configuration.to_region_configuration()
        else:
            assert ppe_region is not None
            ppe_observations = self._ppe.process(tracked_frame, ppe_region, **ppe_landmark_kwargs)
            restricted_zone_configuration = region_configuration.model_copy(
                update={
                    "regions": tuple(
                        region
                        for region in region_configuration.regions
                        if region.region_id.casefold() != self._ppe_region_id
                    )
                }
            )
        zone_observations = self._zones.process(
            tracked_frame,
            restricted_zone_configuration,
            view_revision=(region_configuration.view_revision if is_bundle else None),
            include_entry_origin=self._tracked_v17,
        )
        observations = [*person_observations, *ppe_observations, *zone_observations]
        return ObservationFrame(
            schema_version=self._schema_version,
            event_id=event_id,
            camera_external_id=batch.camera_external_id,
            stream_session_id=str(batch.session_id),
            captured_at=batch.captured_at.isoformat(),
            frame_dimensions=FrameDimensions(width=batch.frame_width, height=batch.frame_height),
            observations=tuple(observations),
            source_sequence_number=batch.sequence_number,
            subject_segments=tracked_frame.subject_segments,
            retired_segments=tracked_frame.retired_segments,
            requires_tracked_wire=self._tracked_v17,
            camera_configuration_version=region_configuration.configuration_version,
            tracked_wire_version=self._tracked_wire_version if self._tracked_v17 else "1.7.0",
        )

    def occupied_zone_track_regions(
        self,
        *,
        stream_id: str,
        session_id: UUID,
        active_track_ids: tuple[int, ...],
    ) -> frozenset[tuple[int, str]]:
        """Expose confirmed MF06 occupancy for realtime presentation only."""

        return self._zones.occupied_track_regions(
            stream_id=stream_id,
            session_id=session_id,
            active_track_ids=active_track_ids,
        )


__all__ = ["Mf05Mf06Pipeline"]
