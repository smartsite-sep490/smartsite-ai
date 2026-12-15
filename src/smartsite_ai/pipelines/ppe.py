"""MF05 PPE-to-person association and technical observation generation."""

from collections.abc import Iterable, Iterator, Mapping
from typing import Final, Literal

from smartsite_ai.domain.mask_policy_configuration_bundle import (
    MASK_POLICY_PPE_ITEMS,
    MaskPolicyPpeItem,
)
from smartsite_ai.domain.observations import PpeObservation
from smartsite_ai.domain.regions import CameraObservationRegionConfiguration
from smartsite_ai.domain.tracked_observations import (
    CameraPpeObservation,
    MaskCameraPpeObservation,
    RegionalSupplementalPpeObservation,
)
from smartsite_ai.inference.models import NormalizedDetection
from smartsite_ai.inference.ppe_profiles import (
    LEGACY_PPE_5_PROFILE,
    NATIVE_PPE_10_PROFILE,
    SUPPLEMENTAL_PPE_PROFILES,
    UNIFIED_PPE_15_PROFILE,
    PpeModelProfile,
    SupplementalPpeProfile,
)
from smartsite_ai.pipelines._geometry import (
    FaceEyeMouthLandmarks,
    OwnerBoxKey,
    bottom_center,
    box_center,
    box_contains_point,
    conflicts_with_face,
    fits_boots_foot_region,
    fits_gloves_hand_region,
    fits_goggles_eye_region,
    fits_goggles_face_landmarks,
    fits_mask_region,
    intersection_over_second,
    lookup_face_landmarks,
    point_in_polygon,
    to_observation_bounding_box,
)
from smartsite_ai.tracking.models import TrackedFrame, TrackedPerson

PpeItem = Literal["HARD_HAT", "SAFETY_VEST", "GLOVES", "BOOTS", "GOGGLES"]
PpeEvidenceItem = PpeItem | Literal["MASK", "FULL_BODY_HARNESS", "LANYARD_HOOK"]
PPE_ITEMS: Final[tuple[PpeItem, ...]] = ("HARD_HAT", "SAFETY_VEST", "GLOVES", "BOOTS", "GOGGLES")
DEFAULT_PPE_CLASS_NAMES: Final[dict[PpeItem, frozenset[str]]] = {
    "HARD_HAT": frozenset({"hard_hat", "hard hat", "hardhat", "helmet", "safety helmet"}),
    "SAFETY_VEST": frozenset({"safety_vest", "safety vest", "high visibility vest", "vest"}),
}
DEFAULT_MISSING_PPE_CLASS_NAMES: Final[dict[PpeItem, frozenset[str]]] = {
    "HARD_HAT": frozenset({"no-hardhat", "no hardhat", "no_hardhat", "no helmet"}),
    "SAFETY_VEST": frozenset({"no-safety vest", "no safety vest", "no_safety_vest", "no vest"}),
}


class PpePipeline:
    """Associate detector PPE boxes with current person tracks.

    The pipeline emits technical ``PRESENT``/``MISSING`` observations only when the
    detector explicitly identifies an affirmative or negative PPE class. It does not
    decide which PPE a site policy requires or whether a person violated it. An
    undetected item remains unknown by default. Evidence fitting multiple people
    is also unknown, including competitors outside the configured region. Callers
    can opt into legacy absence-based observations for a controlled evaluation,
    but that fallback cannot override ambiguous or contradictory evidence.
    A ``None`` class map selects defaults; an explicit empty map disables that
    evidence family. Empty positive and negative maps disable all PPE emission.
    """

    _EDGE_CLIP_MARGIN: Final[float] = 0.02
    _MINIMUM_EDGE_CLIPPED_PERSON_HEIGHT: Final[float] = 0.20
    _MINIMUM_EDGE_CLIPPED_PERSON_AREA: Final[float] = 0.025

    def __init__(
        self,
        *,
        class_names_by_item: Mapping[MaskPolicyPpeItem, Iterable[str]] | None = None,
        missing_class_names_by_item: Mapping[MaskPolicyPpeItem, Iterable[str]] | None = None,
        minimum_association_coverage: float = 0.25,
        minimum_observable_person_height: float = 0.1,
        emit_missing: bool = False,
        allow_mask: bool = False,
    ) -> None:
        if not 0.0 <= minimum_association_coverage <= 1.0:
            raise ValueError("minimum_association_coverage must be between 0 and 1")
        if not 0.0 < minimum_observable_person_height <= 1.0:
            raise ValueError("minimum_observable_person_height must be greater than 0")
        if type(allow_mask) is not bool:
            raise ValueError("allow_mask must be an explicit boolean")

        allowed_items: tuple[MaskPolicyPpeItem, ...] = (
            MASK_POLICY_PPE_ITEMS if allow_mask else PPE_ITEMS  # type: ignore[assignment]
        )
        present_mapping = (
            DEFAULT_PPE_CLASS_NAMES if class_names_by_item is None else class_names_by_item
        )
        missing_mapping = (
            DEFAULT_MISSING_PPE_CLASS_NAMES
            if missing_class_names_by_item is None
            else missing_class_names_by_item
        )
        class_to_observation: dict[
            str, tuple[MaskPolicyPpeItem, Literal["PRESENT", "MISSING"]]
        ] = {}
        for status, source_mapping in (("PRESENT", present_mapping), ("MISSING", missing_mapping)):
            for item, names in source_mapping.items():
                if item not in allowed_items:
                    raise ValueError(f"unsupported PPE item: {item}")
                for name in names:
                    normalized_name = name.casefold().strip()
                    if not normalized_name:
                        raise ValueError("PPE class names must not be empty")
                    candidate = (item, status)
                    previous = class_to_observation.setdefault(normalized_name, candidate)
                    if previous != candidate:
                        raise ValueError(f"PPE class name maps to multiple observations: {name}")

        self._class_to_observation = class_to_observation
        self._items = tuple(
            item for item in allowed_items if item in present_mapping or item in missing_mapping
        )
        self._minimum_association_coverage = minimum_association_coverage
        self._minimum_observable_person_height = minimum_observable_person_height
        self._emit_missing = emit_missing
        self._allow_mask = allow_mask
        self._regional_presence_enabled = False
        self._regional_presence_include_mask = False

    @property
    def supported_items(self) -> tuple[MaskPolicyPpeItem, ...]:
        """Declared observation families, not accuracy or wearing qualification."""
        return self._items

    @property
    def allows_mask(self) -> bool:
        """Whether explicit opt-in Mask PRESENT/MISSING observations are enabled."""
        return self._allow_mask

    @property
    def regional_presence_enabled(self) -> bool:
        """Object evidence support is separate from the five required-PPE policies."""
        return self._regional_presence_enabled

    @property
    def regional_presence_includes_mask(self) -> bool:
        return self._regional_presence_enabled and self._regional_presence_include_mask

    def enable_regional_presence(self, *, include_mask: bool) -> None:
        """Attach positive object evidence from a configured supplemental detector."""
        if type(include_mask) is not bool:
            raise ValueError("include_mask must be an explicit boolean")
        if include_mask and self._allow_mask:
            raise ValueError("regional presence Mask cannot combine with allow_mask=True")
        self._regional_presence_enabled = True
        self._regional_presence_include_mask = include_mask

    @property
    def minimum_schema_version(self) -> Literal["1.0.0", "1.1.0"]:
        """Minimum consumer version for the configured observation families."""
        return (
            "1.1.0"
            if any(item not in ("HARD_HAT", "SAFETY_VEST") for item in self._items)
            else "1.0.0"
        )

    @classmethod
    def for_model_profile(
        cls, profile: PpeModelProfile, *, allow_mask: bool = False
    ) -> "PpePipeline":
        """Opt into exact native evidence; never derive negatives from absence.

        Association still requires one observable person owner. A profile is
        a taxonomy declaration, not model accuracy or wire-version acceptance.
        """
        if type(allow_mask) is not bool:
            raise ValueError("allow_mask must be an explicit boolean")
        if allow_mask and profile != UNIFIED_PPE_15_PROFILE:
            raise ValueError("Opt-in Mask observations require unified-ppe-15 profile")
        if profile == LEGACY_PPE_5_PROFILE:
            return cls()
        if profile not in (NATIVE_PPE_10_PROFILE, UNIFIED_PPE_15_PROFILE):
            raise ValueError("unsupported PPE model profile")
        present: dict[MaskPolicyPpeItem, frozenset[str]] = {
            **DEFAULT_PPE_CLASS_NAMES,
            "GLOVES": frozenset({"gloves"}),
            "BOOTS": frozenset({"boots"}),
            "GOGGLES": frozenset({"goggles"}),
        }
        missing: dict[MaskPolicyPpeItem, frozenset[str]] = {
            "HARD_HAT": DEFAULT_MISSING_PPE_CLASS_NAMES["HARD_HAT"],
            "GLOVES": frozenset({"no-gloves"}),
            "BOOTS": frozenset({"no-boots"}),
            "GOGGLES": frozenset({"no-goggles"}),
        }
        if profile == UNIFIED_PPE_15_PROFILE:
            missing["SAFETY_VEST"] = DEFAULT_MISSING_PPE_CLASS_NAMES["SAFETY_VEST"]
            if allow_mask:
                present["MASK"] = frozenset({"mask"})
                missing["MASK"] = frozenset({"no-mask"})
        pipeline = cls(
            class_names_by_item=present,
            missing_class_names_by_item=missing,
            allow_mask=allow_mask,
        )
        pipeline._regional_presence_enabled = profile == UNIFIED_PPE_15_PROFILE
        pipeline._regional_presence_include_mask = (
            pipeline._regional_presence_enabled and not allow_mask
        )
        return pipeline

    @classmethod
    def for_supplemental_profile(
        cls,
        profile: SupplementalPpeProfile,
        *,
        emit_negatives: bool = False,
        allow_mask: bool = False,
    ) -> "PpePipeline":
        """Build a pipeline exposing only actually supported supplemental families.

        When ``emit_negatives=False`` (default), only core ``HARD_HAT`` and
        ``SAFETY_VEST`` remain policy-enforceable so noisy non-core negatives
        cannot produce false MISSING alerts; visible Gloves/Boots/Goggles still
        flow through preview ``modelObjects``. When ``emit_negatives=True``,
        explicit ``Gloves/Boots/Goggles`` + ``NO-*`` classes are mapped while
        ``MASK`` requires explicit opt-in ``allow_mask=True`` (never inferred from
        absent/unobservable faces), and ``FULL_BODY_HARNESS`` / ``LANYARD_HOOK``
        remain excluded.
        """
        if profile not in SUPPLEMENTAL_PPE_PROFILES:
            raise ValueError("unsupported supplemental PPE profile")
        if type(emit_negatives) is not bool:
            raise ValueError("emit_negatives must be an explicit boolean")
        if type(allow_mask) is not bool:
            raise ValueError("allow_mask must be an explicit boolean")
        if allow_mask and not emit_negatives:
            raise ValueError("Opt-in Mask observations require emit_negatives=True")
        if not emit_negatives:
            return cls()
        present: dict[MaskPolicyPpeItem, frozenset[str]] = {
            **DEFAULT_PPE_CLASS_NAMES,
            "GLOVES": frozenset({"gloves"}),
            "BOOTS": frozenset({"boots"}),
            "GOGGLES": frozenset({"goggles"}),
        }
        missing: dict[MaskPolicyPpeItem, frozenset[str]] = {
            **DEFAULT_MISSING_PPE_CLASS_NAMES,
            "GLOVES": frozenset({"no-gloves"}),
            "BOOTS": frozenset({"no-boots"}),
            "GOGGLES": frozenset({"no-goggles"}),
        }
        if allow_mask:
            present["MASK"] = frozenset({"mask"})
            missing["MASK"] = frozenset({"no-mask"})
        return cls(
            class_names_by_item=present,
            missing_class_names_by_item=missing,
            allow_mask=allow_mask,
        )

    def process_regional_presence(
        self,
        tracked_frame: TrackedFrame,
        observation_region: CameraObservationRegionConfiguration,
        *,
        include_mask: bool = True,
        face_landmarks_by_owner: Mapping[OwnerBoxKey, FaceEyeMouthLandmarks] | None = None,
    ) -> tuple[RegionalSupplementalPpeObservation, ...]:
        """Emit only explicit positive object evidence, with normal ownership guards."""
        if not self._regional_presence_enabled:
            return ()
        eligible = tuple(
            person
            for person in tracked_frame.persons
            if point_in_polygon(
                bottom_center(person.bounding_box), observation_region.polygon.coordinates
            )
        )
        mapping: dict[str, tuple[PpeEvidenceItem, Literal["PRESENT", "MISSING"]]] = {
            "fullbody-harness": ("FULL_BODY_HARNESS", "PRESENT"),
            "lanyard-hook": ("LANYARD_HOOK", "PRESENT"),
        }
        if include_mask and self._regional_presence_include_mask:
            mapping["mask"] = ("MASK", "PRESENT")
            mapping["no-mask"] = ("MASK", "MISSING")
        associations, conflicts = self._associate(
            tracked_frame,
            eligible,
            class_mapping=mapping,
            face_landmarks_by_owner=face_landmarks_by_owner,
        )
        return tuple(
            RegionalSupplementalPpeObservation.model_validate(
                {
                    **self._observation_fields(track, item, status, detection),
                    "regionId": observation_region.region_id,
                    "geometryVersion": observation_region.geometry_version,
                }
            )
            for (track, item), (status, detection) in associations.items()
            if (track, item) not in conflicts and status == "PRESENT"
        )

    def process(
        self,
        tracked_frame: TrackedFrame,
        observation_region: CameraObservationRegionConfiguration,
        *,
        face_landmarks_by_owner: Mapping[OwnerBoxKey, FaceEyeMouthLandmarks] | None = None,
    ) -> tuple[PpeObservation | RegionalSupplementalPpeObservation, ...]:
        """Build PPE observations using the supplied immutable region context."""

        eligible_people = tuple(
            person
            for person in tracked_frame.persons
            if point_in_polygon(
                bottom_center(person.bounding_box),
                observation_region.polygon.coordinates,
            )
        )
        observations: list[PpeObservation | RegionalSupplementalPpeObservation] = []
        for track_id, item, status, detection in self._observations(
            tracked_frame,
            eligible_people,
            face_landmarks_by_owner=face_landmarks_by_owner,
        ):
            payload = {
                **self._observation_fields(track_id, item, status, detection),
                "regionId": observation_region.region_id,
                "geometryVersion": observation_region.geometry_version,
            }
            if item == "MASK":
                observations.append(RegionalSupplementalPpeObservation.model_validate(payload))
            else:
                observations.append(PpeObservation.model_validate(payload))
        return tuple(observations)

    def process_camera(
        self,
        tracked_frame: TrackedFrame,
        regions: Iterable[CameraObservationRegionConfiguration],
        required_ppe: Iterable[MaskPolicyPpeItem],
        *,
        face_landmarks_by_owner: Mapping[OwnerBoxKey, FaceEyeMouthLandmarks] | None = None,
    ) -> tuple[CameraPpeObservation | MaskCameraPpeObservation, ...]:
        """Evaluate the camera default only for tracks outside all configured polygons."""
        required = frozenset(required_ppe)
        if not required:
            return ()
        scopes = tuple(regions)
        outside = tuple(
            person
            for person in tracked_frame.persons
            if not any(
                point_in_polygon(bottom_center(person.bounding_box), region.polygon.coordinates)
                for region in scopes
            )
        )
        observations: list[CameraPpeObservation | MaskCameraPpeObservation] = []
        for track_id, item, status, detection in self._observations(
            tracked_frame,
            outside,
            face_landmarks_by_owner=face_landmarks_by_owner,
        ):
            if item not in required:
                continue
            payload = {
                **self._observation_fields(track_id, item, status, detection),
                "scope": "CAMERA",
            }
            if item == "MASK":
                observations.append(MaskCameraPpeObservation.model_validate(payload))
            else:
                observations.append(CameraPpeObservation.model_validate(payload))
        return tuple(observations)

    def _observations(
        self,
        tracked_frame: TrackedFrame,
        eligible_people: tuple[TrackedPerson, ...],
        *,
        face_landmarks_by_owner: Mapping[OwnerBoxKey, FaceEyeMouthLandmarks] | None = None,
    ) -> Iterator[
        tuple[int, MaskPolicyPpeItem, Literal["PRESENT", "MISSING"], NormalizedDetection | None]
    ]:
        if not eligible_people:
            return
        associations, conflicted = self._associate(
            tracked_frame,
            eligible_people,
            face_landmarks_by_owner=face_landmarks_by_owner,
        )
        for person in eligible_people:
            for item in self._items:
                key = (person.track_id, item)
                if key in conflicted:
                    continue
                association = associations.get(key)
                if association is not None:
                    status, detection = association
                    if status == "MISSING" and not self._is_observable_for_missing(person):
                        continue
                    yield person.track_id, item, status, detection
                elif (
                    item != "MASK"
                    and self._emit_missing
                    and self._is_observable(person)
                    and self._is_observable_for_missing(person)
                ):
                    yield person.track_id, item, "MISSING", None

    def _associate(
        self,
        tracked_frame: TrackedFrame,
        eligible_people: tuple[TrackedPerson, ...],
        *,
        class_mapping: Mapping[str, tuple[PpeEvidenceItem, Literal["PRESENT", "MISSING"]]]
        | None = None,
        face_landmarks_by_owner: Mapping[OwnerBoxKey, FaceEyeMouthLandmarks] | None = None,
    ) -> tuple[
        dict[
            tuple[int, PpeEvidenceItem], tuple[Literal["PRESENT", "MISSING"], NormalizedDetection]
        ],
        set[tuple[int, PpeEvidenceItem]],
    ]:
        best_by_status: dict[
            tuple[int, PpeEvidenceItem, Literal["PRESENT", "MISSING"]],
            tuple[float, float, int, NormalizedDetection],
        ] = {}
        eligible_track_ids = {person.track_id for person in eligible_people}
        conflicted: set[tuple[int, PpeEvidenceItem]] = set()
        abstained_spatial: set[tuple[int, PpeEvidenceItem]] = set()
        mapping = self._class_to_observation if class_mapping is None else class_mapping
        for detection_index, detection in enumerate(tracked_frame.batch.detections):
            observation = mapping.get(detection.class_name.casefold())
            if observation is None:
                continue
            item, status = observation

            candidates: list[tuple[float, TrackedPerson]] = []
            detection_center = box_center(detection.bounding_box)
            # Region membership controls emission, not who could own this PPE.
            for person in tracked_frame.persons + tracked_frame.provisional_persons:
                coverage = intersection_over_second(person.bounding_box, detection.bounding_box)
                if coverage < self._minimum_association_coverage:
                    continue
                if not box_contains_point(person.bounding_box, detection_center):
                    continue
                candidates.append((coverage, person))

            if not candidates:
                continue
            if len(candidates) > 1:
                conflicted.update(
                    (person.track_id, item)
                    for _coverage, person in candidates
                    if person.track_id in eligible_track_ids
                )
                continue
            ((coverage, person),) = candidates
            if person.track_id not in eligible_track_ids:
                continue
            # Region localization guards: when same-frame eye/nose/mouth landmarks exist for this
            # owner, apply fits_goggles_face_landmarks; otherwise fall back to the coarse upper-half
            # heuristic. Out-of-region boxes abstain to UNKNOWN without fabricating MISSING.
            if item in {"GLOVES", "FULL_BODY_HARNESS", "LANYARD_HOOK"} and conflicts_with_face(
                lookup_face_landmarks(face_landmarks_by_owner, person.bounding_box),
                detection.bounding_box,
                harness=item == "FULL_BODY_HARNESS",
            ):
                abstained_spatial.add((person.track_id, item))
                continue
            if item == "GOGGLES":
                owner_face = (
                    lookup_face_landmarks(face_landmarks_by_owner, person.bounding_box)
                    if face_landmarks_by_owner
                    else None
                )
                goggles_fit = (
                    fits_goggles_face_landmarks(
                        owner_face, detection.bounding_box, detection_center
                    )
                    if owner_face is not None
                    else fits_goggles_eye_region(
                        person.bounding_box, detection.bounding_box, detection_center
                    )
                )
                if not goggles_fit:
                    abstained_spatial.add((person.track_id, item))
                    continue
            if item == "MASK" and not fits_mask_region(
                person.bounding_box,
                detection.bounding_box,
                lookup_face_landmarks(face_landmarks_by_owner, person.bounding_box),
            ):
                abstained_spatial.add((person.track_id, item))
                continue
            if item == "GLOVES" and not fits_gloves_hand_region(
                person.bounding_box, detection.bounding_box, detection_center
            ):
                abstained_spatial.add((person.track_id, item))
                continue
            if item == "BOOTS" and not fits_boots_foot_region(
                person.bounding_box, detection.bounding_box, detection_center
            ):
                abstained_spatial.add((person.track_id, item))
                continue
            status_key = (person.track_id, item, status)
            candidate = (coverage, detection.confidence, -detection_index, detection)
            current = best_by_status.get(status_key)
            if current is None or candidate[:3] > current[:3]:
                best_by_status[status_key] = candidate

        grouped: dict[
            tuple[int, PpeEvidenceItem],
            dict[Literal["PRESENT", "MISSING"], tuple[float, float, int, NormalizedDetection]],
        ] = {}
        for (track_id, item, status), value in best_by_status.items():
            grouped.setdefault((track_id, item), {})[status] = value

        result: dict[
            tuple[int, PpeEvidenceItem],
            tuple[Literal["PRESENT", "MISSING"], NormalizedDetection],
        ] = {}
        for (track_id, item), statuses in grouped.items():
            if len(statuses) == 1:
                ((status, candidate),) = statuses.items()
                result[(track_id, item)] = (status, candidate[3])
            elif len(statuses) > 1:
                conflicted.add((track_id, item))

        for key in abstained_spatial:
            if key not in result:
                conflicted.add(key)

        return result, conflicted

    def _is_observable(self, person: TrackedPerson) -> bool:
        box = person.bounding_box
        return (
            box.x1 > 0.0
            and box.y1 > 0.0
            and box.x2 < 1.0
            and box.y2 < 1.0
            and box.y2 - box.y1 >= self._minimum_observable_person_height
        )

    def _is_observable_for_missing(self, person: TrackedPerson) -> bool:
        """Require an observable body area before emitting explicit MISSING verdicts."""
        box = person.bounding_box
        width = box.x2 - box.x1
        height = box.y2 - box.y1
        if height < self._minimum_observable_person_height:
            return False
        edge_clipped = (
            box.x1 <= self._EDGE_CLIP_MARGIN
            or box.y1 <= self._EDGE_CLIP_MARGIN
            or box.x2 >= 1.0 - self._EDGE_CLIP_MARGIN
            or box.y2 >= 1.0 - self._EDGE_CLIP_MARGIN
        )
        return not (
            edge_clipped
            and (
                height < self._MINIMUM_EDGE_CLIPPED_PERSON_HEIGHT
                or width * height < self._MINIMUM_EDGE_CLIPPED_PERSON_AREA
            )
        )

    @staticmethod
    def _observation_fields(
        track_id: int,
        item: PpeEvidenceItem,
        status: Literal["PRESENT", "MISSING"],
        detection: NormalizedDetection | None,
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "type": "PPE",
            "trackId": track_id,
            "ppeItem": item,
            "status": status,
        }
        if detection is not None:
            payload["confidence"] = detection.confidence
            payload["boundingBox"] = to_observation_bounding_box(
                detection.bounding_box
            ).to_wire_dict()
        return payload


__all__ = [
    "DEFAULT_MISSING_PPE_CLASS_NAMES",
    "DEFAULT_PPE_CLASS_NAMES",
    "PPE_ITEMS",
    "PpeItem",
    "PpePipeline",
]
