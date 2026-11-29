"""Pure tracked frame encoding; Backend admission remains a separate boundary."""

import re
from typing import Any, Literal
from uuid import UUID, uuid5

from smartsite_ai.domain.observations import ObservationFramePartition
from smartsite_ai.domain.tracked_frame_result import (
    AdmittedSubject,
    TrackedFrameReferences,
    TrackedFrameResult,
)
from smartsite_ai.domain.tracked_observations import validate_tracked_wire_event
from smartsite_ai.pipelines.observation_frame import ObservationFrame, PartSubjectReference
from smartsite_ai.tracking.continuity import FrameContinuityPolicy

CapturedCoverageReason = Literal["INFERENCE_ERROR", "AMBIGUOUS_PROCESSING", "FRAME_DROPPED"]


def _source_sequence(frame: ObservationFrame, profile_sha256: str) -> int:
    sequence = frame.source_sequence_number
    if type(sequence) is not int or not 0 <= sequence <= 2**64 - 1:
        raise ValueError("Tracked frame requires an unsigned 64-bit source sequence")
    if not re.fullmatch("[0-9a-f]{64}", profile_sha256):
        raise ValueError("Tracked frame requires a canonical profile digest")
    return sequence


def _empty_part(frame: ObservationFrame, sequence: int) -> dict[str, Any]:
    partition = ObservationFramePartition(
        frameId=frame.event_id, sequenceNumber=str(sequence), partIndex=0, partCount=1
    )
    return {
        "cameraExternalId": frame.camera_external_id,
        "streamSessionId": frame.stream_session_id,
        "capturedAt": frame.captured_at,
        "frameDimensions": frame.frame_dimensions.model_dump(by_alias=True),
        "framePartition": partition.model_dump(by_alias=True),
        "observations": [],
        "evidence": [],
    }


def _tracked_part_id(event: dict[str, Any]) -> str:
    partition = event["framePartition"]
    if event.get("schemaVersion") in ("1.7.0", "1.8.0"):
        return event["eventId"]
    return str(uuid5(UUID(partition["frameId"]), f"observation-v1.5-part:{partition['partIndex']}"))


def encode_incomplete_tracked_frame(
    frame: ObservationFrame,
    *,
    profile_sha256: str,
    reason: CapturedCoverageReason,
) -> tuple[dict[str, Any], ...]:
    """Keep observed data for review without constructing an expected admission seal."""
    if reason not in ("INFERENCE_ERROR", "AMBIGUOUS_PROCESSING", "FRAME_DROPPED"):
        raise ValueError("Invalid captured-frame coverage reason")
    sequence = _source_sequence(frame, profile_sha256)
    if frame.requires_tracked_wire:
        parts = frame.tracked_policy_parts(sequence_number=sequence)
    elif frame.observations:
        parts = tuple(
            part.to_wire_dict() for part in frame.to_partitioned_events(sequence_number=sequence)
        )
    else:
        parts = (_empty_part(frame, sequence),)
    for part in parts:
        part.update(
            schemaVersion=frame.tracked_wire_version if frame.requires_tracked_wire else "1.5.0",
            eventId=_tracked_part_id(part),
            continuity={
                "schemaVersion": "1.0.0",
                "profileSha256": profile_sha256,
                "coverage": {"status": "INCOMPLETE", "reason": reason},
                "subjects": [],
                "retiredSegments": [],
            },
        )
    for part in parts:
        validate_tracked_wire_event(part)
    return parts


def encode_complete_tracked_frame(
    frame: ObservationFrame,
    *,
    scope_sha256: str,
    profile_sha256: str,
    predecessor: TrackedFrameResult | None = None,
    continuity_policy: FrameContinuityPolicy | None = None,
) -> tuple[tuple[dict[str, Any], ...], TrackedFrameReferences]:
    """Encode a complete captured frame and the references expected from its seal."""
    sequence = _source_sequence(frame, profile_sha256)

    subjects = {}
    retirements = [
        {"segmentId": str(item.segment_id), "reason": item.reason}
        for item in frame.retired_segments
    ]
    if frame.requires_tracked_wire:
        by_track = frame.tracking_subjects(sequence_number=sequence)
        parts = [
            (
                part,
                tuple(
                    PartSubjectReference(part["eventId"], index, by_track[observation["trackId"]])
                    for index, observation in enumerate(part["observations"])
                    if observation["type"] == "PERSON"
                ),
            )
            for part in frame.tracked_policy_parts(sequence_number=sequence)
        ]
    elif frame.observations or frame.subject_segments:
        packed = frame.pack_with_tracking(sequence_number=sequence)
        parts = [(part.event.to_wire_dict(), part.subjects) for part in packed]
    else:
        parts = [(_empty_part(frame, sequence), ())]
    if len(retirements) > len(parts) * 256:
        raise ValueError("Tracked retirements exceed the available part capacity")

    prior_subjects = (
        predecessor.subject_references()
        if isinstance(predecessor, TrackedFrameResult)
        and predecessor.scope_sha256 == scope_sha256
        and (continuity_policy or FrameContinuityPolicy()).allows_sequence(
            int(predecessor.sequence_number), sequence
        )
        else {}
    )
    for index, (event, refs) in enumerate(parts):
        event_id = _tracked_part_id(event)
        claims = []
        for ref in refs:
            subject = ref.subject
            segment_id = str(subject.segment_id)
            if subject.previous_sequence_number is None:
                link = {"kind": "START", "reason": subject.reason}
            else:
                prior = prior_subjects.get(segment_id)
                if (
                    prior is None
                    or not isinstance(predecessor, TrackedFrameResult)
                    or type(subject.previous_sequence_number) is not int
                    or subject.previous_sequence_number != int(predecessor.sequence_number)
                ):
                    raise ValueError("Tracked continuation requires the exact admitted predecessor")
                previous_event_id, previous_person_index = prior
                if previous_event_id == event_id:
                    raise ValueError("Tracked continuation cannot reference its own event")
                link = {
                    "kind": "CONTINUE",
                    "previousEventId": previous_event_id,
                    "previousPersonObservationIndex": previous_person_index,
                }
            claims.append(
                {
                    "segmentId": segment_id,
                    "personObservationIndex": ref.person_observation_index,
                    "link": link,
                }
            )
            # The first part containing this segment supplies its original PERSON index.
            if segment_id not in subjects:
                subjects[segment_id] = AdmittedSubject(
                    segmentId=segment_id,
                    eventId=event_id,
                    personObservationIndex=ref.person_observation_index,
                )

        event.update(
            schemaVersion=frame.tracked_wire_version if frame.requires_tracked_wire else "1.5.0",
            eventId=event_id,
            continuity={
                "schemaVersion": "1.0.0",
                "profileSha256": profile_sha256,
                "coverage": {"status": "COMPLETE"},
                "subjects": claims,
                "retiredSegments": retirements[index * 256 : (index + 1) * 256],
            },
        )

    expected = TrackedFrameReferences(
        scopeSha256=scope_sha256,
        sequenceNumber=str(sequence),
        subjects=tuple(subjects.values()),
        retiredSegmentIds=tuple(item["segmentId"] for item in retirements),
    )
    for event, _ in parts:
        validate_tracked_wire_event(event)
    return tuple(event for event, _ in parts), expected
