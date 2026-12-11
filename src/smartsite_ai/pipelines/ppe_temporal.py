"""Deterministic temporal confirmation, clearing, and cooldown for PPE candidates."""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from uuid import UUID

from smartsite_ai.domain.configuration_bundle import PPE_ITEMS
from smartsite_ai.domain.mask_policy_configuration_bundle import (
    MASK_POLICY_PPE_ITEMS,
    MaskPolicyPpeItem,
)
from smartsite_ai.domain.observations import (
    PpeObservation,
    TechnicalObservationEvent,
)
from smartsite_ai.domain.tracked_observations import (
    CameraPpeObservation,
    RegionalSupplementalPpeObservation,
)
from smartsite_ai.pipelines.observation_frame import FrameObservation, ObservationFrame


@dataclass(frozen=True, slots=True)
class ConfirmedPpeCandidate:
    """An immutable candidate episode confirmed by consecutive missing evidence."""

    stream_id: str
    session_id: UUID
    track_id: int
    ppe_item: MaskPolicyPpeItem
    first_seen_at: datetime
    confirmed_at: datetime
    region_id: str | None = None
    geometry_version: int | None = None


@dataclass(slots=True)
class _TrackItemState:
    last_seen_at: datetime
    consecutive_missing: int = 0
    consecutive_clear: int = 0
    first_seen_at: datetime | None = None
    confirmed: bool = False
    bridged_omission: bool = False


class TemporalPpeCandidateGate:
    """Evaluate consecutive missing observations against clearing and cooldown policies."""

    def __init__(
        self,
        *,
        confirmation_frames: int = 3,
        clear_frames: int = 2,
        cooldown: timedelta = timedelta(seconds=10),
        track_expiry: timedelta = timedelta(seconds=1),
        allow_mask: bool = False,
    ) -> None:
        if confirmation_frames <= 0:
            raise ValueError("confirmation_frames must be positive")
        if clear_frames <= 0:
            raise ValueError("clear_frames must be positive")
        if cooldown < timedelta(0):
            raise ValueError("cooldown must not be negative")
        if track_expiry < timedelta(0):
            raise ValueError("track_expiry must not be negative")

        self._confirmation_frames = confirmation_frames
        self._clear_frames = clear_frames
        self._cooldown = cooldown
        self._track_expiry = track_expiry
        self._items = MASK_POLICY_PPE_ITEMS if allow_mask else PPE_ITEMS

        self._last_observed_at: dict[tuple[str, UUID], datetime] = {}
        self._states: dict[
            tuple[str, UUID, int, MaskPolicyPpeItem, str | None, int], _TrackItemState
        ] = {}
        self._cooldowns: dict[
            tuple[str, UUID, int, MaskPolicyPpeItem, str | None, int], datetime
        ] = {}

    def update(
        self,
        *,
        stream_id: str,
        session_id: UUID,
        observed_at: datetime,
        active_track_ids: Sequence[int],
        observations: Sequence[
            PpeObservation | CameraPpeObservation | RegionalSupplementalPpeObservation
        ],
        camera_configuration_version: int | None = None,
    ) -> tuple[ConfirmedPpeCandidate, ...]:
        """Update temporal state and return new confirmed candidates outside cooldown."""

        stream_key = (stream_id, session_id)
        last_observed = self._last_observed_at.get(stream_key)
        if last_observed is not None and observed_at <= last_observed:
            raise ValueError(
                f"observed_at must be strictly increasing for {stream_id}/{session_id}: "
                f"{observed_at} <= {last_observed}"
            )
        self._last_observed_at[stream_key] = observed_at

        # Other sessions have independent clocks; expire only this session's cooldowns.
        for key, confirmed_at in tuple(self._cooldowns.items()):
            if key[:2] == stream_key and observed_at - confirmed_at >= self._cooldown:
                del self._cooldowns[key]

        # Deduplicate active tracks preserving order
        unique_active_track_ids = tuple(dict.fromkeys(active_track_ids))
        active_track_set = set(unique_active_track_ids)
        for key, state in list(self._states.items()):
            if key[0] == stream_id and key[1] == session_id:
                track_id = key[2]
                if track_id not in active_track_set:
                    if observed_at - state.last_seen_at > self._track_expiry:
                        del self._states[key]
                    else:
                        # An absent person provides no PPE evidence. Retain an already
                        # confirmed episode until expiry, but neither confirmation nor
                        # clearing evidence is consecutive across this frame.
                        state.consecutive_clear = 0
                        if not state.confirmed:
                            state.consecutive_missing = 0
                            state.first_seen_at = None

        obs_by_track_item: dict[
            tuple[int, MaskPolicyPpeItem, str | None, int],
            PpeObservation | CameraPpeObservation | RegionalSupplementalPpeObservation,
        ] = {}
        conflicting_items: set[tuple[int, MaskPolicyPpeItem, str | None, int]] = set()
        for obs in observations:
            if obs.type != "PPE" or obs.ppe_item not in self._items:
                continue
            key = _ppe_binding(obs, camera_configuration_version)
            if key is None:
                continue
            if key in conflicting_items:
                continue
            previous = obs_by_track_item.get(key)
            if previous is not None and previous.status != obs.status:
                # Ambiguous same-frame evidence is UNKNOWN regardless of ordering.
                # A later duplicate cannot restore a contradicted item. Consistent
                # duplicates count once because temporal evidence is per frame.
                conflicting_items.add(key)
                obs_by_track_item.pop(key)
            else:
                obs_by_track_item[key] = obs

        # Missing evidence and cooldown belong to one immutable region geometry.
        bindings = (
            set(obs_by_track_item)
            | conflicting_items
            | {key[2:] for key in self._states if key[:2] == stream_key}
        )
        confirmed_candidates: list[ConfirmedPpeCandidate] = []
        for track_id in unique_active_track_ids:
            track_bindings = sorted(
                (key for key in bindings if key[0] == track_id),
                key=lambda key: (self._items.index(key[1]), key[2] or "", key[3]),
            )
            for binding in track_bindings:
                _, item, region_id, geometry_version = binding
                state_key = (stream_id, session_id, *binding)
                obs = obs_by_track_item.get(binding)
                state = self._states.get(state_key)

                # Reappearance expiry: if active track reappears after > track_expiry
                # without intermediate frames
                if state is not None and (observed_at - state.last_seen_at > self._track_expiry):
                    state = None
                    self._states.pop(state_key, None)

                if state is None:
                    state = _TrackItemState(last_seen_at=observed_at)
                    self._states[state_key] = state
                state.last_seen_at = observed_at

                # One omission can pause a camera helmet run. Never count it as evidence.
                if not state.consecutive_missing:
                    state.bridged_omission = False
                if (
                    not state.confirmed
                    and state.bridged_omission
                    and state.first_seen_at is not None
                    and observed_at - state.first_seen_at > timedelta(seconds=1)
                ):
                    state.consecutive_missing = 0
                    state.first_seen_at = None
                    state.bridged_omission = False

                if obs is not None and obs.status == "MISSING":
                    state.consecutive_missing += 1
                    state.consecutive_clear = 0
                    if state.first_seen_at is None:
                        state.first_seen_at = observed_at

                    if (
                        state.consecutive_missing >= self._confirmation_frames
                        and not state.confirmed
                    ):
                        last_confirmed = self._cooldowns.get(state_key)
                        if last_confirmed is None or (
                            observed_at - last_confirmed >= self._cooldown
                        ):
                            candidate = ConfirmedPpeCandidate(
                                stream_id=stream_id,
                                session_id=session_id,
                                track_id=track_id,
                                ppe_item=item,
                                region_id=region_id,
                                geometry_version=geometry_version,
                                first_seen_at=state.first_seen_at,
                                confirmed_at=observed_at,
                            )
                            confirmed_candidates.append(candidate)
                            self._cooldowns[state_key] = observed_at
                            state.confirmed = True
                elif obs is not None and obs.status == "PRESENT":
                    # Only explicit positive evidence clears a missing episode. An
                    # omitted item is UNKNOWN, not proof that the worker is compliant.
                    state.consecutive_clear += 1
                    if not state.confirmed:
                        # Before confirmation, explicit PRESENT evidence immediately
                        # resets the pending missing streak.
                        state.consecutive_missing = 0
                        state.first_seen_at = None
                    elif state.consecutive_clear >= self._clear_frames:
                        # After confirmation, clear_frames consecutive PRESENT frames
                        # are required to reset the confirmed episode.
                        state.consecutive_missing = 0
                        state.first_seen_at = None
                        state.confirmed = False
                else:
                    if (
                        item == "HARD_HAT"
                        and region_id is None
                        and camera_configuration_version == geometry_version
                        and binding not in conflicting_items
                        and not state.confirmed
                        and state.consecutive_missing > 0
                        and not state.bridged_omission
                    ):
                        state.bridged_omission = True
                        continue
                    # Other unknowns break pending evidence but never prove compliance.
                    state.consecutive_clear = 0
                    if not state.confirmed:
                        state.consecutive_missing = 0
                        state.first_seen_at = None

        return tuple(confirmed_candidates)

    def confirmed_track_items(
        self,
        *,
        stream_id: str,
        session_id: UUID,
        active_track_ids: Sequence[int],
    ) -> frozenset[tuple[int, MaskPolicyPpeItem]]:
        """Return currently confirmed PPE items for active tracks in one stream session."""

        active = set(active_track_ids)
        return frozenset(
            (track_id, item)
            for (state_stream, state_session, track_id, item, _, _), state in self._states.items()
            if state_stream == stream_id
            and state_session == session_id
            and track_id in active
            and state.confirmed
        )


def _event_capture_time(value: str) -> datetime | None:
    """Parse an event instant without rounding sub-microsecond evidence into a match."""

    fraction = re.search(r"\.([0-9]+)", value)
    if fraction is not None and any(digit != "0" for digit in fraction.group(1)[6:]):
        return None
    try:
        captured_at = datetime.fromisoformat(value.replace("t", "T").replace("z", "Z"))
        if captured_at.utcoffset() is None:
            return None
        return captured_at.astimezone(UTC)
    except (ValueError, OverflowError):
        # Canonical RFC3339 can represent leap seconds; datetime cannot. Abstain
        # from PPE confirmation without discarding unrelated Zone observations.
        return None


def _ppe_binding(
    observation: PpeObservation | CameraPpeObservation | RegionalSupplementalPpeObservation,
    camera_configuration_version: int | None,
) -> tuple[int, MaskPolicyPpeItem, str | None, int] | None:
    if observation.ppe_item in ("FULL_BODY_HARNESS", "LANYARD_HOOK"):
        return None
    if isinstance(observation, CameraPpeObservation):
        if type(camera_configuration_version) is not int or camera_configuration_version < 1:
            return None
        return observation.track_id, observation.ppe_item, None, camera_configuration_version
    return (
        observation.track_id,
        observation.ppe_item,
        observation.region_id.casefold(),
        observation.geometry_version,
    )


def _tracked_delivery_observations(
    event: TechnicalObservationEvent | ObservationFrame,
    confirmed_ppe_candidates: Sequence[ConfirmedPpeCandidate]
    | Iterable[ConfirmedPpeCandidate] = (),
    *,
    require_trigger: bool = True,
) -> list[FrameObservation] | None:
    """Select full-frame observations for Backend delivery and timeline recording.

    Returns observations containing:
    - PERSON, ZONE_ENTRY, and other non-PPE observations unchanged.
    - PPE observations with status PRESENT unchanged.
    - PPE observations with status MISSING only when track, item and region geometry match
      a confirmed candidate belonging to this event's stream session and capture instant.
    - Returns None if no deliverable trigger (ZONE_ENTRY or confirmed PPE/MISSING) remains.
    """

    event_session_id = UUID(event.stream_session_id)
    captured_at = _event_capture_time(event.captured_at)
    confirmed_keys: set[tuple[int, MaskPolicyPpeItem, str | None, int]] = set()
    if captured_at is not None:
        for candidate in confirmed_ppe_candidates:
            if (
                candidate.session_id != event_session_id
                or candidate.confirmed_at.utcoffset() is None
                or candidate.first_seen_at.utcoffset() is None
            ):
                continue
            try:
                confirmed_at = candidate.confirmed_at.astimezone(UTC)
                first_seen_at = candidate.first_seen_at.astimezone(UTC)
            except (ValueError, OverflowError):
                continue
            if confirmed_at == captured_at and first_seen_at <= confirmed_at:
                confirmed_keys.add(
                    (
                        candidate.track_id,
                        candidate.ppe_item,
                        candidate.region_id.casefold() if candidate.region_id is not None else None,
                        candidate.geometry_version,
                    )
                )

    filtered_observations = []
    has_deliverable_trigger = False

    for obs in event.observations:
        if obs.type == "ZONE_ENTRY":
            filtered_observations.append(obs)
            has_deliverable_trigger = True
        elif obs.type == "PPE":
            if obs.status == "PRESENT":
                filtered_observations.append(obs)
            elif (
                obs.status == "MISSING"
                and _ppe_binding(obs, getattr(event, "camera_configuration_version", None))
                in confirmed_keys
            ):
                filtered_observations.append(obs)
                has_deliverable_trigger = True
        else:
            filtered_observations.append(obs)

    if require_trigger and not has_deliverable_trigger:
        return None

    return filtered_observations


def _delivery_observations(
    event: ObservationFrame | TechnicalObservationEvent,
    confirmed_ppe_candidates: Iterable[ConfirmedPpeCandidate],
) -> list[FrameObservation] | None:
    event_session_str = event.stream_session_id
    confirmed_keys = {
        (candidate.track_id, candidate.ppe_item, candidate.region_id, candidate.geometry_version)
        for candidate in confirmed_ppe_candidates
        if str(candidate.session_id) == event_session_str
    }

    filtered_observations = []
    has_deliverable_trigger = False

    for obs in event.observations:
        if obs.type == "ZONE_ENTRY":
            filtered_observations.append(obs)
            has_deliverable_trigger = True
        elif obs.type == "PPE":
            if obs.status == "PRESENT":
                filtered_observations.append(obs)
            elif obs.status == "MISSING" and (
                (obs.track_id, obs.ppe_item, obs.region_id, obs.geometry_version) in confirmed_keys
                or (obs.track_id, obs.ppe_item, None, None) in confirmed_keys
            ):
                filtered_observations.append(obs)
                has_deliverable_trigger = True
        else:
            filtered_observations.append(obs)

    if not has_deliverable_trigger or not filtered_observations:
        return None

    return filtered_observations


def tracked_delivery_frame(
    frame: ObservationFrame, confirmed_ppe_candidates: Iterable[ConfirmedPpeCandidate]
) -> ObservationFrame:
    observations = _tracked_delivery_observations(
        frame, confirmed_ppe_candidates, require_trigger=False
    )
    return replace(frame, observations=tuple(observations or ()))


def filter_event_for_delivery(
    event: TechnicalObservationEvent,
    confirmed_ppe_candidates: Sequence[ConfirmedPpeCandidate]
    | Iterable[ConfirmedPpeCandidate] = (),
) -> TechnicalObservationEvent | None:
    """Retain the single-event API for already bounded transport events."""
    observations = _delivery_observations(event, confirmed_ppe_candidates)
    if observations is None:
        return None
    return TechnicalObservationEvent.create(
        event_id=event.event_id,
        camera_external_id=event.camera_external_id,
        stream_session_id=event.stream_session_id,
        captured_at=event.captured_at,
        frame_dimensions=event.frame_dimensions,
        observations=observations,
        evidence=event.evidence,
        schema_version=event.schema_version,
        frame_partition=event.frame_partition,
    )


def events_for_delivery(
    frame: ObservationFrame | TechnicalObservationEvent,
    confirmed_ppe_candidates: Sequence[ConfirmedPpeCandidate]
    | Iterable[ConfirmedPpeCandidate] = (),
    *,
    partition_sequence_number: int | None = None,
) -> tuple[TechnicalObservationEvent, ...]:
    """Confirm/filter the full frame once, then validate bounded transport parts."""
    if isinstance(frame, TechnicalObservationEvent):
        if partition_sequence_number is not None:
            raise ValueError("Partitioned delivery requires the full ObservationFrame")
        event = filter_event_for_delivery(frame, confirmed_ppe_candidates)
        return () if event is None else (event,)
    observations = _delivery_observations(frame, confirmed_ppe_candidates)
    if observations is None:
        return ()
    selected = replace(frame, observations=tuple(observations))
    if partition_sequence_number is not None:
        return selected.to_partitioned_events(sequence_number=partition_sequence_number)
    events = selected.to_events()
    if len(events) > 1:
        raise ValueError("Multipart delivery requires explicit v1.4 frame metadata")
    return events


def should_post_event(
    event: TechnicalObservationEvent,
    confirmed_ppe_candidates: Sequence[ConfirmedPpeCandidate]
    | Iterable[ConfirmedPpeCandidate] = (),
) -> bool:
    """Return whether a technical observation event should be posted to the Backend."""

    return filter_event_for_delivery(event, confirmed_ppe_candidates) is not None


__all__ = [
    "ConfirmedPpeCandidate",
    "TemporalPpeCandidateGate",
    "filter_event_for_delivery",
    "events_for_delivery",
    "should_post_event",
]
