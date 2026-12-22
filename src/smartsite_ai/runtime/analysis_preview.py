"""Latest exact analyzed-frame preview, separate from raw camera media."""

import asyncio
import copy
import json
import math
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from smartsite_ai.domain.mask_policy_configuration_bundle import MaskCameraPolicyConfigurationBundle
from smartsite_ai.domain.policy_configuration_bundle import CameraPolicyConfigurationBundle
from smartsite_ai.evidence.models import FrameBatchBindingError
from smartsite_ai.inference.models import NormalizedBoundingBox, NormalizedDetection
from smartsite_ai.inference.ppe_profiles import UNIFIED_PPE_15_PROFILE
from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.pipelines._geometry import (
    PPE_OWNER_MIN_COVERAGE,
    FaceEyeMouthLandmarks,
    OwnerBoxKey,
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
from smartsite_ai.pipelines.analysis_frame import AnalysisFrame, PreliminaryObjectFrame
from smartsite_ai.processing_worker import validate_frame_batch_binding
from smartsite_ai.runtime.jpeg_preview import thumbnail_dimensions
from smartsite_ai.runtime.supervisor import _finish_cleanup
from smartsite_ai.tracking.iou_tracker import bounding_box_iou

MAX_OVERLAY_METADATA_BYTES = 32_768
MAX_OVERLAY_ZONE_POLYGONS = 64
MAX_OVERLAY_DETECTIONS = 256
MAX_OVERLAY_MODEL_OBJECTS = 512
_REQUIRED_CORE_PPE_KEYS = ("HARD_HAT", "SAFETY_VEST")
_ALLOWED_PPE_ITEMS = frozenset({"HARD_HAT", "SAFETY_VEST", "GLOVES", "BOOTS", "GOGGLES"})
PRELIMINARY_OBJECT_CLASS_IDS = frozenset({0, 1, 3, 5, 7, 9, 11, 13, 14})
_GLOVES_PREVIEW_CLASS_IDS = frozenset({5, 6})
_BOOTS_PREVIEW_CLASS_IDS = frozenset({7, 8})
_GOGGLES_PREVIEW_CLASS_IDS = frozenset({9, 10})
_MASK_PREVIEW_CLASS_IDS = frozenset({11, 12})
_MAX_SESSION_FRONTIERS = 16


def _validate_optional_unit_interval(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0.0 < float(value) <= 1.0
    ):
        raise ValueError(f"Preliminary {name} must be in (0, 1]")
    return float(value)


def _record_session_frontier(mapping: dict[UUID, Any], session_id: UUID, value: Any) -> None:
    if session_id not in mapping and len(mapping) >= _MAX_SESSION_FRONTIERS:
        mapping.pop(next(iter(mapping)))
    mapping[session_id] = value


def _filter_preliminary_detections(
    candidates: list[tuple[NormalizedDetection, str, dict[str, Any]]],
    *,
    person_min_confidence: float | None,
    person_nms_iou_threshold: float | None,
) -> list[tuple[NormalizedDetection, str, dict[str, Any]]]:
    """Reuse configured Person confidence, box validity, and class-0 NMS without track IDs."""
    valid_candidates = [
        (idx, det, name, box)
        for idx, (det, name, box) in enumerate(candidates)
        if _is_valid_normalized_box(box)
        and (
            det.class_id != 0
            or person_min_confidence is None
            or float(det.confidence) >= person_min_confidence
        )
    ]
    if person_nms_iou_threshold is None:
        return [(det, name, box) for _, det, name, box in valid_candidates]

    person_candidates = [item for item in valid_candidates if item[1].class_id == 0]
    person_candidates.sort(key=lambda item: (-float(item[1].confidence), item[0]))
    kept_persons: list[NormalizedDetection] = []
    kept_indexes: set[int] = set()
    for idx, det, _name, _box in person_candidates:
        if any(
            bounding_box_iou(det.bounding_box, kept.bounding_box) >= person_nms_iou_threshold
            for kept in kept_persons
        ):
            continue
        kept_persons.append(det)
        kept_indexes.add(idx)

    return [
        (det, name, box)
        for idx, det, name, box in valid_candidates
        if det.class_id != 0 or idx in kept_indexes
    ]


def _extract_tracked_person_boxes(
    item: AnalysisFrame | PreliminaryObjectFrame,
) -> list[NormalizedBoundingBox]:
    if not isinstance(item, AnalysisFrame) or item.observation is None:
        return []
    observations = getattr(item.observation, "observations", None)
    if observations is None:
        return []
    boxes: list[NormalizedBoundingBox] = []
    for obs in observations:
        obs_type = obs.get("type") if isinstance(obs, dict) else getattr(obs, "type", None)
        if obs_type != "PERSON":
            continue
        raw_box = (
            obs.get("boundingBox") if isinstance(obs, dict) else getattr(obs, "bounding_box", None)
        )
        if raw_box is None:
            continue
        if isinstance(raw_box, dict):
            if not _is_valid_normalized_box(raw_box):
                continue
            boxes.append(
                NormalizedBoundingBox(
                    x1=float(raw_box["x1"]),
                    y1=float(raw_box["y1"]),
                    x2=float(raw_box["x2"]),
                    y2=float(raw_box["y2"]),
                )
            )
            continue
        x1 = getattr(raw_box, "x1", None)
        y1 = getattr(raw_box, "y1", None)
        x2 = getattr(raw_box, "x2", None)
        y2 = getattr(raw_box, "y2", None)
        if (
            isinstance(x1, (int, float))
            and isinstance(y1, (int, float))
            and isinstance(x2, (int, float))
            and isinstance(y2, (int, float))
        ):
            boxes.append(
                NormalizedBoundingBox(
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                )
            )
    return boxes


def _matching_owners(
    boxes: list[NormalizedBoundingBox] | tuple[NormalizedBoundingBox, ...],
    box: NormalizedBoundingBox,
    center: tuple[float, float],
) -> list[NormalizedBoundingBox]:
    return [
        person
        for person in boxes
        if intersection_over_second(person, box) >= PPE_OWNER_MIN_COVERAGE
        and box_contains_point(person, center)
    ]


def _filter_preview_ppe_objects(
    candidates: list[tuple[NormalizedDetection, str, dict[str, Any]]],
    *,
    owner_person_boxes: list[NormalizedBoundingBox],
    pending_boxes: tuple[NormalizedBoundingBox, ...] = (),
    face_landmarks_by_owner: Mapping[OwnerBoxKey, FaceEyeMouthLandmarks] | None = None,
) -> list[tuple[NormalizedDetection, str, dict[str, Any]]]:
    """Bound Mask size and drop impossible person-owned PPE in guarded previews."""
    frame_bounds = NormalizedBoundingBox(x1=0.0, y1=0.0, x2=1.0, y2=1.0)
    guarded: list[tuple[NormalizedDetection, str, dict[str, Any]]] = []
    for det, name, box in candidates:
        is_goggles = det.class_id in _GOGGLES_PREVIEW_CLASS_IDS
        is_gloves = det.class_id in _GLOVES_PREVIEW_CLASS_IDS
        is_boots = det.class_id in _BOOTS_PREVIEW_CLASS_IDS
        is_mask = det.class_id in _MASK_PREVIEW_CLASS_IDS
        # A missing Person must not bypass the oversized-Mask guard shown on a live view.
        if is_mask and not fits_mask_region(frame_bounds, det.bounding_box):
            continue
        is_fall_gear = det.class_id in (13, 14)
        if not (
            is_goggles
            or is_gloves
            or is_boots
            or is_mask
            or (is_fall_gear and face_landmarks_by_owner)
        ):
            guarded.append((det, name, box))
            continue
        center = box_center(det.bounding_box)
        # Before track admission a second person must still pass spatial checks.
        # Never let a pending duplicate override a tracked owner.
        owners = _matching_owners(owner_person_boxes, det.bounding_box, center)
        pending = not owners and (is_goggles or is_gloves or is_fall_gear)
        if pending:
            owners = _matching_owners(pending_boxes, det.bounding_box, center)
        # Preserve detached-object semantics when no valid person owns the box.
        # When one or more valid owners match, use same-frame eye/nose/mouth landmarks
        # when available for Goggles, else fall back to coarse spatial region checks.
        if owners:
            if (is_gloves or is_fall_gear) and any(
                conflicts_with_face(
                    lookup_face_landmarks(face_landmarks_by_owner, owner),
                    det.bounding_box,
                    harness=det.class_id == 13,
                )
                for owner in owners
            ):
                continue
            if is_goggles and pending:
                # Pending boxes can locate a person without reliably sizing
                # the head. Reject gear wholly below the nose and both eyes.
                fits_any_owner = any(
                    fits_goggles_eye_region(owner, det.bounding_box, center)
                    and (
                        (face := lookup_face_landmarks(face_landmarks_by_owner, owner)) is None
                        or det.bounding_box.y1
                        <= max(face.nose[1], face.eye_mid[1] + abs(face.eye_rise) / 2)
                    )
                    for owner in owners
                )
            elif is_goggles:
                fits_any_owner = any(
                    fits_goggles_face_landmarks(face, det.bounding_box, center)
                    if (face := lookup_face_landmarks(face_landmarks_by_owner, owner)) is not None
                    else fits_goggles_eye_region(owner, det.bounding_box, center)
                    for owner in owners
                )
            elif is_mask:
                fits_any_owner = len(owners) == 1 and fits_mask_region(
                    owners[0],
                    det.bounding_box,
                    lookup_face_landmarks(face_landmarks_by_owner, owners[0]),
                )
            elif is_gloves:
                fits_any_owner = any(
                    fits_gloves_hand_region(owner, det.bounding_box, center) for owner in owners
                )
            elif is_fall_gear:
                fits_any_owner = True
            else:
                fits_any_owner = any(
                    fits_boots_foot_region(owner, det.bounding_box, center) for owner in owners
                )
            if not fits_any_owner:
                continue
        guarded.append((det, name, box))
    return guarded


def _validated_model_objects(
    item: AnalysisFrame | PreliminaryObjectFrame,
    *,
    allowed_class_ids: frozenset[int] | None = None,
    filter_preliminary_persons: bool = False,
    person_min_confidence: float | None = None,
    person_nms_iou_threshold: float | None = None,
) -> dict[str, Any] | None:
    raw = item.raw_detections
    if raw is None:
        return None
    validate_frame_batch_binding(item.frame, raw)
    class_map = dict(UNIFIED_PPE_15_PROFILE.class_map)
    # The explicit two-artifact adapter retains COCO's lowercase Person label.
    object_names = [
        "Person"
        if (raw.model_artifact_id, raw.model_version, d.class_id, d.class_name)
        == ("person-anchored-ppe", "v1", 0, "person")
        else d.class_name
        for d in raw.detections
    ]
    if any(
        class_map.get(d.class_id) != name
        for d, name in zip(raw.detections, object_names, strict=True)
    ):
        raise ValueError("Raw preview class mapping does not match unified-ppe-15")
    filtered = [
        (
            d,
            name,
            to_observation_bounding_box(d.bounding_box).model_dump(by_alias=True),
        )
        for d, name in zip(raw.detections, object_names, strict=True)
        if allowed_class_ids is None or d.class_id in allowed_class_ids
    ]
    if filter_preliminary_persons:
        filtered = _filter_preliminary_detections(
            filtered,
            person_min_confidence=person_min_confidence,
            person_nms_iou_threshold=person_nms_iou_threshold,
        )
    if item.enforce_ppe_spatial_guards:
        tracked_boxes = _extract_tracked_person_boxes(item)
        effective_min_conf = (
            person_min_confidence
            if person_min_confidence is not None
            else (
                _validate_optional_unit_interval(
                    item.person_min_confidence, "person_min_confidence"
                )
                if isinstance(item, AnalysisFrame)
                else None
            )
        )
        owner_person_boxes = [
            det.bounding_box
            for det, _name, _box in filtered
            if det.class_id == 0
            and (effective_min_conf is None or float(det.confidence) >= effective_min_conf)
        ]
        filtered = _filter_preview_ppe_objects(
            filtered,
            owner_person_boxes=tracked_boxes or owner_person_boxes,
            pending_boxes=tuple(owner_person_boxes) if tracked_boxes else (),
            face_landmarks_by_owner=(
                dict(item.face_landmarks_by_owner) if item.face_landmarks_by_owner else None
            ),
        )
    detections = [
        {
            "classId": d.class_id,
            "className": name,
            "confidence": d.confidence,
            "boundingBox": box,
        }
        for d, name, box in filtered
    ]
    return {
        # Legacy immutable v1 preview envelope identifier kept fixed at "yolo11s" for Backend/Web
        # wire compatibility (including composed runtimes that pair legacy-ppe-5 with nov26-12 and
        # opt-in yoloe-present-mhh-3). It is NOT a single-weight family claim; true composed
        # provenance (core, supplement, YOLOE .pt, and pinned .npy digest) lives in artifactId +
        # artifactSha256.
        "modelFamily": "yolo11s",
        "experimental": True,
        "scope": "OBJECT_DETECTION_ONLY",
        "artifactId": raw.model_artifact_id,
        "artifactSha256": raw.model_sha256,
        "detections": detections,
    }


def _extract_zone_polygons(configuration: Any, ppe_region_id: str) -> list[dict[str, Any]]:
    zone_polygons: list[dict[str, Any]] = []
    seen_regions: set[str] = set()
    for region in configuration.regions if configuration is not None else ():
        if region.region_id.casefold() == ppe_region_id.casefold():
            continue
        region_key = region.region_id.casefold()
        if region_key in seen_regions:
            raise ValueError("Duplicate case-insensitive zone polygon regionId")
        seen_regions.add(region_key)
        zone_polygons.append(
            {
                "regionId": region.region_id,
                "geometryVersion": region.geometry_version,
                "coordinates": [list(point) for point in region.polygon.coordinates],
            }
        )
    if len(zone_polygons) > MAX_OVERLAY_ZONE_POLYGONS:
        raise ValueError("Overlay metadata exceeds zone polygon limit")
    return zone_polygons


def _apply_policy_bundle_detections(
    detections: list[dict[str, Any]],
    configuration: CameraPolicyConfigurationBundle | MaskCameraPolicyConfigurationBundle,
    *,
    ensure_core_ppe_keys: bool = False,
) -> None:
    for person in detections:
        box = person.get("boundingBox")
        if not box:
            person.update(alertState="UNKNOWN", label="PPE UNKNOWN", active=False)
            continue
        point = ((box["x1"] + box["x2"]) / 2, box["y2"])
        regions = tuple(
            region.region_id
            for region in configuration.regions
            if point_in_polygon(point, region.polygon.coordinates)
        )
        required = configuration.resolve_ppe_policy(regions).required_ppe
        # Immutable v1 preview/overlay-metadata ppeStatus strictly carries the 5 canonical items;
        # Mask/Harness/Hook visibility stays in modelObjects (OBJECT_DETECTION_ONLY).
        preview_required = tuple(ppe for ppe in required if ppe in _ALLOWED_PPE_ITEMS)
        filtered_required = len(preview_required) != len(required)
        observed = person["ppeStatus"]
        status = {ppe: observed.get(ppe, "UNKNOWN") for ppe in preview_required}
        missing = sorted(ppe for ppe, state in status.items() if state == "MISSING")
        raw_confirmed = list(person.get("confirmedMissingItems") or ())
        confirmed = sorted(ppe for ppe in raw_confirmed if ppe in preview_required)
        filtered_unsupported_confirmed = any(ppe not in _ALLOWED_PPE_ITEMS for ppe in raw_confirmed)
        if ensure_core_ppe_keys:
            for core_item in _REQUIRED_CORE_PPE_KEYS:
                status.setdefault(core_item, "UNKNOWN")
        person["ppeStatus"] = status
        person["confirmedMissingItems"] = confirmed
        person["active"] = bool(confirmed)
        if confirmed:
            person.update(alertState="CONFIRMED", label="MISSING " + confirmed[0].replace("_", " "))
        elif missing:
            person.update(alertState="PENDING_CONFIRMATION", label="PPE CHECK PENDING")
        elif (
            required
            and not filtered_required
            and not filtered_unsupported_confirmed
            and all(status.get(ppe) == "PRESENT" for ppe in preview_required)
        ):
            person.update(alertState="COMPLIANT", label="PPE COMPLIANT")
        else:
            person.update(
                alertState="UNKNOWN",
                label=(
                    "PPE UNKNOWN"
                    if (required or filtered_unsupported_confirmed)
                    else "PPE CHECK DISABLED"
                ),
            )


def _sanitize_v1_detection_ppe(
    person: dict[str, Any], *, ensure_core_ppe_keys: bool
) -> tuple[dict[str, str], list[str], str, bool, str]:
    """Keep immutable v1 PPE fields on the 5 canonical items without fabricating COMPLIANT."""
    raw_status = person.get("ppeStatus") or {}
    ppe_status = {
        k: v
        for k, v in raw_status.items()
        if k in _ALLOWED_PPE_ITEMS and v in ("PRESENT", "MISSING", "UNKNOWN")
    }
    filtered_unsupported_non_present = any(
        k not in _ALLOWED_PPE_ITEMS and v != "PRESENT" for k, v in raw_status.items()
    )
    if ensure_core_ppe_keys:
        for core_item in _REQUIRED_CORE_PPE_KEYS:
            ppe_status.setdefault(core_item, "UNKNOWN")
    raw_confirmed = list(person.get("confirmedMissingItems") or ())
    confirmed_missing = [k for k in raw_confirmed if k in _ALLOWED_PPE_ITEMS]
    filtered_confirmed = len(confirmed_missing) != len(raw_confirmed)
    alert_state = str(person.get("alertState") or "UNKNOWN")
    active = bool(person.get("active"))
    label = str(person.get("label") or "PPE UNKNOWN")[:128]
    if confirmed_missing:
        alert_state = "CONFIRMED"
        active = True
        if filtered_confirmed:
            label = "MISSING " + ", ".join(item.replace("_", " ") for item in confirmed_missing)
    elif alert_state == "CONFIRMED" or filtered_confirmed:
        active = False
        if "MISSING" in ppe_status.values():
            alert_state = "PENDING_CONFIRMATION"
            label = "PPE CHECK PENDING"
        else:
            # Never mark COMPLIANT after filtering an unsupported confirmed family (e.g. MASK).
            alert_state = "UNKNOWN"
            label = "PPE UNKNOWN"
    elif alert_state == "COMPLIANT" and (
        "MISSING" in ppe_status.values() or filtered_unsupported_non_present
    ):
        active = False
        if "MISSING" in ppe_status.values():
            alert_state = "PENDING_CONFIRMATION"
            label = "PPE CHECK PENDING"
        else:
            alert_state = "UNKNOWN"
            label = "PPE UNKNOWN"
    elif (
        alert_state == "PENDING_CONFIRMATION"
        and filtered_unsupported_non_present
        and "MISSING" not in ppe_status.values()
    ):
        active = False
        alert_state = "UNKNOWN"
        label = "PPE UNKNOWN"
    return ppe_status, confirmed_missing, alert_state, active, label[:128]


_ALLOWED_BOX_KEYS = frozenset({"x1", "y1", "x2", "y2", "coordinateSpace"})


def _is_valid_normalized_box(box: Any) -> bool:
    if not isinstance(box, dict):
        return False
    if not set(box.keys()).issubset(_ALLOWED_BOX_KEYS):
        return False
    if "coordinateSpace" in box and box["coordinateSpace"] != "NORMALIZED_0_1":
        return False
    coords = (box.get("x1"), box.get("y1"), box.get("x2"), box.get("y2"))
    if not all(
        isinstance(v, (int, float))
        and not isinstance(v, bool)
        and math.isfinite(v)
        and 0.0 <= float(v) <= 1.0
        for v in coords
    ):
        return False
    x1, y1, x2, y2 = (float(v) for v in coords)
    return x1 < x2 and y1 < y2


def encode_analysis_frame(item: AnalysisFrame) -> dict[str, Any]:
    if item.zone_anchor not in ("BOTTOM_CENTER", "BOX_CENTER"):
        raise ValueError("Invalid Zone preview anchor")
    model_objects = _validated_model_objects(item)
    # Keep the existing technical preview mapping, without starting its socket
    # runtime, model, camera, or Backend delivery loop.
    from smartsite_ai.realtime import build_realtime_preview

    payload = build_realtime_preview(
        item.observation,
        item.frame,
        configuration=item.configuration,
        ppe_region_id=item.ppe_region_id,
        confirmed_ppe_items=item.confirmed_ppe_items,
        occupied_zone_regions=item.occupied_zone_regions,
    )
    if model_objects is not None:
        payload["modelObjects"] = model_objects
    if item.zone_anchor == "BOX_CENTER":
        payload["zoneAnchor"] = item.zone_anchor
    if isinstance(
        item.configuration, (CameraPolicyConfigurationBundle, MaskCameraPolicyConfigurationBundle)
    ):
        _apply_policy_bundle_detections(payload["detections"], item.configuration)
    for person in payload["detections"]:
        ppe_status, confirmed_missing, alert_state, active, label = _sanitize_v1_detection_ppe(
            person, ensure_core_ppe_keys=False
        )
        person["ppeStatus"] = ppe_status
        person["confirmedMissingItems"] = confirmed_missing
        person["alertState"] = alert_state
        person["active"] = active
        person["label"] = label
    return payload


def encode_overlay_metadata(item: AnalysisFrame) -> dict[str, Any]:
    """Encode a pixel-free canonical overlay-metadata v1 packet without JPEG work."""
    if item.zone_anchor not in ("BOTTOM_CENTER", "BOX_CENTER"):
        raise ValueError("Invalid Zone preview anchor")
    model_objects = _validated_model_objects(item)
    out_width, out_height = thumbnail_dimensions(item.frame.width, item.frame.height, 1280)

    from smartsite_ai.realtime import _ui_frame

    ui = _ui_frame(
        item.observation,
        out_width,
        out_height,
        confirmed_ppe_items=item.confirmed_ppe_items,
        occupied_zone_regions=item.occupied_zone_regions,
    )
    if isinstance(
        item.configuration, (CameraPolicyConfigurationBundle, MaskCameraPolicyConfigurationBundle)
    ):
        _apply_policy_bundle_detections(
            ui["detections"], item.configuration, ensure_core_ppe_keys=True
        )

    zone_polygons = _extract_zone_polygons(item.configuration, item.ppe_region_id)

    detections: list[dict[str, Any]] = []
    seen_tracks: set[int] = set()
    for person in ui["detections"]:
        box = person.get("boundingBox")
        track_id = person.get("trackId")
        if not _is_valid_normalized_box(box) or type(track_id) is not int or track_id < 0:
            continue
        if track_id in seen_tracks:
            continue
        seen_tracks.add(track_id)
        ppe_status, confirmed_missing, alert_state, active, label = _sanitize_v1_detection_ppe(
            person, ensure_core_ppe_keys=True
        )
        entry: dict[str, Any] = {
            "trackId": track_id,
            "confidence": float(person.get("confidence") or 0.0),
            "active": active,
            "label": label,
            "boundingBox": box,
            "ppeStatus": ppe_status,
            "alertState": alert_state,
            "confirmedMissingItems": confirmed_missing,
        }
        if person.get("regionId") is not None:
            entry["regionId"] = person["regionId"]
        detections.append(entry)
        if len(detections) >= MAX_OVERLAY_DETECTIONS:
            break

    zone_detections: list[dict[str, Any]] = []
    seen_zone_keys: set[tuple[int, str]] = set()
    for zone_det in ui["zoneDetections"]:
        box = zone_det.get("boundingBox")
        track_id = zone_det.get("trackId")
        if not _is_valid_normalized_box(box) or type(track_id) is not int or track_id < 0:
            continue
        region_id = zone_det.get("regionId")
        dedup_key = (track_id, region_id.casefold() if isinstance(region_id, str) else "")
        if dedup_key in seen_zone_keys:
            continue
        seen_zone_keys.add(dedup_key)
        zone_entry: dict[str, Any] = {
            "trackId": track_id,
            "confidence": float(zone_det.get("confidence") or 0.0),
            "active": bool(zone_det.get("active")),
            "label": str(zone_det.get("label") or "OUTSIDE ZONE")[:128],
            "boundingBox": box,
            "regionId": region_id,
        }
        zone_detections.append(zone_entry)
        if len(zone_detections) >= MAX_OVERLAY_DETECTIONS:
            break

    payload: dict[str, Any] = {
        "type": "overlay-metadata",
        "overlayVersion": 1,
        "sourceKind": "LIVE",
        "cameraExternalId": item.frame.camera_external_id,
        "sessionId": str(item.frame.session_id),
        "sequenceNumber": str(item.frame.sequence_number),
        "capturedAt": item.frame.captured_at_iso,
        "width": out_width,
        "height": out_height,
        "zoneAnchor": item.zone_anchor,
        "zonePolygons": zone_polygons,
        "detections": detections,
        "zoneDetections": zone_detections,
    }
    if model_objects is not None:
        if len(model_objects["detections"]) > MAX_OVERLAY_MODEL_OBJECTS:
            model_objects = {
                **model_objects,
                "detections": model_objects["detections"][:MAX_OVERLAY_MODEL_OBJECTS],
            }
        payload["modelObjects"] = model_objects

    encoded_bytes = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(encoded_bytes) > MAX_OVERLAY_METADATA_BYTES and "modelObjects" in payload:
        payload.pop("modelObjects", None)
        encoded_bytes = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
    if len(encoded_bytes) > MAX_OVERLAY_METADATA_BYTES:
        raise ValueError("Overlay metadata exceeds 32768 byte limit")
    return payload


def encode_overlay_metadata_v2_tracked(item: AnalysisFrame) -> dict[str, Any]:
    """Encode an explicit opt-in overlay-metadata v2 packet for tracked analysis."""
    payload = encode_overlay_metadata(item)
    payload["overlayVersion"] = 2
    payload["overlayStage"] = "TRACKED_ANALYSIS"
    encoded_bytes = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(encoded_bytes) > MAX_OVERLAY_METADATA_BYTES and "modelObjects" in payload:
        payload.pop("modelObjects", None)
        encoded_bytes = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
    if len(encoded_bytes) > MAX_OVERLAY_METADATA_BYTES:
        raise ValueError("Overlay metadata exceeds 32768 byte limit")
    return payload


def encode_overlay_metadata_v2_preliminary(item: PreliminaryObjectFrame) -> dict[str, Any]:
    """Encode an opt-in v2 preliminary positive-only object packet with zero verdicts."""
    if item.zone_anchor not in ("BOTTOM_CENTER", "BOX_CENTER"):
        raise ValueError("Invalid Zone preview anchor")
    if item.raw_detections is None:
        raise ValueError("Preliminary preview requires raw detections")
    person_min_conf = _validate_optional_unit_interval(
        item.person_min_confidence, "person_min_confidence"
    )
    person_nms_iou = _validate_optional_unit_interval(
        item.person_nms_iou_threshold, "person_nms_iou_threshold"
    )
    model_objects = _validated_model_objects(
        item,
        allowed_class_ids=PRELIMINARY_OBJECT_CLASS_IDS,
        filter_preliminary_persons=True,
        person_min_confidence=person_min_conf,
        person_nms_iou_threshold=person_nms_iou,
    )
    if model_objects is None:
        raise ValueError("Preliminary preview requires raw detections")
    if len(model_objects["detections"]) > MAX_OVERLAY_MODEL_OBJECTS:
        model_objects = {
            **model_objects,
            "detections": model_objects["detections"][:MAX_OVERLAY_MODEL_OBJECTS],
        }
    out_width, out_height = thumbnail_dimensions(item.frame.width, item.frame.height, 1280)
    zone_polygons = _extract_zone_polygons(item.configuration, item.ppe_region_id)
    payload: dict[str, Any] = {
        "type": "overlay-metadata",
        "overlayVersion": 2,
        "overlayStage": "PRELIMINARY_OBJECT_PREVIEW",
        "sourceKind": "LIVE",
        "cameraExternalId": item.frame.camera_external_id,
        "sessionId": str(item.frame.session_id),
        "sequenceNumber": str(item.frame.sequence_number),
        "capturedAt": item.frame.captured_at_iso,
        "width": out_width,
        "height": out_height,
        "zoneAnchor": item.zone_anchor,
        "zonePolygons": zone_polygons,
        "modelObjects": model_objects,
    }
    encoded_bytes = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(encoded_bytes) > MAX_OVERLAY_METADATA_BYTES:
        raise ValueError("Overlay metadata exceeds 32768 byte limit")
    return payload


class AnalysisPreviewObserver:
    """One pending analysis packet and one drained encoder, never an unbounded backlog."""

    def __init__(
        self,
        camera_external_id: str,
        *,
        current: Callable[[AnalysisFrame | PreliminaryObjectFrame], Awaitable[bool]],
        owns_frame: Callable[[FrameEnvelope], bool] | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        encoder: Callable[[AnalysisFrame], dict[str, Any]] = encode_analysis_frame,
        metadata_encoder: Callable[[AnalysisFrame], dict[str, Any]] = encode_overlay_metadata,
        metadata_v2_tracked_encoder: Callable[[AnalysisFrame], dict[str, Any]] = (
            encode_overlay_metadata_v2_tracked
        ),
        metadata_v2_preliminary_encoder: Callable[[PreliminaryObjectFrame], dict[str, Any]] = (
            encode_overlay_metadata_v2_preliminary
        ),
    ) -> None:
        self.camera_external_id = camera_external_id
        self._current, self._clock, self._encoder = current, clock, encoder
        self._owns_frame = owns_frame
        self._metadata_encoder = metadata_encoder
        self._metadata_v2_tracked_encoder = metadata_v2_tracked_encoder
        self._metadata_v2_preliminary_encoder = metadata_v2_preliminary_encoder
        self._pending: AnalysisFrame | None = None
        self._latest: tuple[AnalysisFrame, dict[str, Any]] | None = None
        self._pending_metadata: AnalysisFrame | None = None
        self._latest_metadata: tuple[AnalysisFrame, dict[str, Any]] | None = None
        self._pending_preliminary: PreliminaryObjectFrame | None = None
        self._latest_tracked_metadata_v2: tuple[AnalysisFrame, dict[str, Any]] | None = None
        self._latest_preliminary_metadata: tuple[PreliminaryObjectFrame, dict[str, Any]] | None = (
            None
        )
        self._latest_tracked_seq_by_session: dict[UUID, int] = {}
        self._latest_tracked_captured_at_by_session: dict[UUID, datetime] = {}
        self._latest_prelim_seq_by_session: dict[UUID, int] = {}
        self._latest_prelim_captured_at_by_session: dict[UUID, datetime] = {}
        self._subscribers: set[asyncio.Event] = set()
        self._ready = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._stopping = False
        self.state = "IDLE"
        self.reason: str | None = None

    def invalidate_tracked_stage(self) -> None:
        """Clear pending/cached TRACKED_ANALYSIS metadata slots without touching frontiers."""
        self._pending_metadata = None
        self._latest_metadata = None
        self._latest_tracked_metadata_v2 = None

    def invalidate_preliminary_stage(self) -> None:
        """Clear pending/cached PRELIMINARY_OBJECT_PREVIEW metadata slots."""
        self._pending_preliminary = None
        self._latest_preliminary_metadata = None

    def reset_stage_slots(self, *, keep_session_id: UUID | None = None) -> None:
        """Clear both v2 stage slots, caches, and frontiers on session or revision reset."""
        if keep_session_id is None:
            self.invalidate_tracked_stage()
            self.invalidate_preliminary_stage()
            self._latest_tracked_seq_by_session.clear()
            self._latest_tracked_captured_at_by_session.clear()
            self._latest_prelim_seq_by_session.clear()
            self._latest_prelim_captured_at_by_session.clear()
            self._notify()
            return
        if (
            self._pending_metadata is not None
            and self._pending_metadata.frame.session_id != keep_session_id
        ):
            self._pending_metadata = None
        if (
            self._latest_metadata is not None
            and self._latest_metadata[0].frame.session_id != keep_session_id
        ):
            self._latest_metadata = None
        if (
            self._latest_tracked_metadata_v2 is not None
            and self._latest_tracked_metadata_v2[0].frame.session_id != keep_session_id
        ):
            self._latest_tracked_metadata_v2 = None
        if (
            self._pending_preliminary is not None
            and self._pending_preliminary.frame.session_id != keep_session_id
        ):
            self._pending_preliminary = None
        if (
            self._latest_preliminary_metadata is not None
            and self._latest_preliminary_metadata[0].frame.session_id != keep_session_id
        ):
            self._latest_preliminary_metadata = None
        for mapping in (
            self._latest_tracked_seq_by_session,
            self._latest_tracked_captured_at_by_session,
            self._latest_prelim_seq_by_session,
            self._latest_prelim_captured_at_by_session,
        ):
            for stale_sid in [k for k in mapping if k != keep_session_id]:
                del mapping[stale_sid]
        self._notify()

    def _clear_slots_and_frontiers(self) -> None:
        self._latest = self._pending = None
        self.invalidate_tracked_stage()
        self.invalidate_preliminary_stage()
        self._latest_tracked_seq_by_session.clear()
        self._latest_tracked_captured_at_by_session.clear()
        self._latest_prelim_seq_by_session.clear()
        self._latest_prelim_captured_at_by_session.clear()

    def subscribe(self, event: asyncio.Event) -> None:
        self._subscribers.add(event)

    def unsubscribe(self, event: asyncio.Event) -> None:
        self._subscribers.discard(event)

    def _notify(self) -> None:
        for event in tuple(self._subscribers):
            event.set()

    def _accept_offer(self, item: AnalysisFrame | PreliminaryObjectFrame) -> bool:
        # Reject retired sessions before they can clear the active session's slots.
        return (
            self.state == "RUNNING"
            and self._fresh(item)
            and (self._owns_frame is None or self._owns_frame(item.frame))
        )

    def _fresh(self, item: AnalysisFrame | PreliminaryObjectFrame) -> bool:
        age = (self._clock() - item.frame.captured_at).total_seconds()
        return item.frame.camera_external_id == self.camera_external_id and -1 <= age < 2

    def latest_known_sequence(self, session_id: UUID) -> int | None:
        """Highest sequence offered to this observer for a session across tracked/preliminary."""
        candidates: list[int] = []
        tracked = self._latest_tracked_seq_by_session.get(session_id)
        if tracked is not None:
            candidates.append(tracked)
        prelim_seen = self._latest_prelim_seq_by_session.get(session_id)
        if prelim_seen is not None:
            candidates.append(prelim_seen)
        prelim = self._pending_preliminary
        if prelim is not None and prelim.frame.session_id == session_id:
            candidates.append(prelim.frame.sequence_number)
        return max(candidates) if candidates else None

    def pending_tracked_identity(self) -> tuple[str, int] | None:
        """Return (session_id, sequence_number) of the currently fresh pending tracked slot."""
        if self.state != "RUNNING" or self._pending_metadata is None:
            return None
        if not self._fresh(self._pending_metadata):
            return None
        return (
            str(self._pending_metadata.frame.session_id),
            self._pending_metadata.frame.sequence_number,
        )

    def pending_preliminary_identity(self) -> tuple[str, int] | None:
        """Return (session_id, sequence_number) of the currently fresh pending preliminary slot."""
        if self.state != "RUNNING" or self._pending_preliminary is None:
            return None
        if not self._fresh(self._pending_preliminary):
            return None
        return (
            str(self._pending_preliminary.frame.session_id),
            self._pending_preliminary.frame.sequence_number,
        )

    def offer(self, item: AnalysisFrame) -> None:
        if not self._accept_offer(item):
            return
        event = item.observation
        if event is not None and (
            event.camera_external_id != item.frame.camera_external_id
            or event.stream_session_id != str(item.frame.session_id)
            or datetime.fromisoformat(event.captured_at) != item.frame.captured_at
            or event.frame_dimensions.width != item.frame.width
            or event.frame_dimensions.height != item.frame.height
        ):
            self._clear_slots_and_frontiers()
            self.reason = "analysis_frame_binding_invalid"
            self._notify()
            return
        sid = item.frame.session_id
        prev_seq = self._latest_tracked_seq_by_session.get(sid)
        if prev_seq is None or item.frame.sequence_number > prev_seq:
            _record_session_frontier(
                self._latest_tracked_seq_by_session, sid, item.frame.sequence_number
            )
        prev_cap = self._latest_tracked_captured_at_by_session.get(sid)
        if prev_cap is None or item.frame.captured_at > prev_cap:
            _record_session_frontier(
                self._latest_tracked_captured_at_by_session, sid, item.frame.captured_at
            )
        prelim = self._pending_preliminary
        if prelim is not None:
            if prelim.frame.session_id != sid:
                self._latest_prelim_seq_by_session.pop(prelim.frame.session_id, None)
                self._latest_prelim_captured_at_by_session.pop(prelim.frame.session_id, None)
                self.invalidate_preliminary_stage()
            elif (
                prelim.configuration is not item.configuration
                or prelim.frame.sequence_number <= item.frame.sequence_number
            ):
                self.invalidate_preliminary_stage()
        if self._latest_preliminary_metadata is not None:
            cached_prelim = self._latest_preliminary_metadata[0]
            if (
                cached_prelim.frame.session_id != sid
                or cached_prelim.configuration is not item.configuration
                or cached_prelim.frame.sequence_number <= item.frame.sequence_number
            ):
                self._latest_preliminary_metadata = None
        self._pending = item
        self._pending_metadata = item
        self._latest_metadata = None
        self._latest_tracked_metadata_v2 = None
        self._ready.set()
        self._notify()

    def offer_preliminary(self, item: PreliminaryObjectFrame) -> None:
        """Store at most one preliminary object preview if strictly advancing its frontier."""
        if not self._accept_offer(item):
            return
        sid = item.frame.session_id
        tracked = self._pending_metadata
        if tracked is not None and (
            tracked.frame.session_id != sid or tracked.configuration is not item.configuration
        ):
            if tracked.frame.session_id != sid:
                self._latest_tracked_seq_by_session.pop(tracked.frame.session_id, None)
                self._latest_tracked_captured_at_by_session.pop(tracked.frame.session_id, None)
            self.invalidate_tracked_stage()
        else:
            if self._latest_tracked_metadata_v2 is not None:
                cached_tracked = self._latest_tracked_metadata_v2[0]
                if (
                    cached_tracked.frame.session_id != sid
                    or cached_tracked.configuration is not item.configuration
                ):
                    self._latest_tracked_metadata_v2 = None
            if self._latest_metadata is not None:
                cached_v1 = self._latest_metadata[0]
                if (
                    cached_v1.frame.session_id != sid
                    or cached_v1.configuration is not item.configuration
                ):
                    self._latest_metadata = None
        tracked_seq = self._latest_tracked_seq_by_session.get(sid, -1)
        if item.frame.sequence_number <= tracked_seq:
            return
        prev_prelim_seq = self._latest_prelim_seq_by_session.get(sid)
        if prev_prelim_seq is not None and item.frame.sequence_number <= prev_prelim_seq:
            return
        prev_prelim_cap = self._latest_prelim_captured_at_by_session.get(sid)
        if prev_prelim_cap is not None and item.frame.captured_at < prev_prelim_cap:
            return
        self._pending_preliminary = item
        self._latest_preliminary_metadata = None
        _record_session_frontier(
            self._latest_prelim_seq_by_session, sid, item.frame.sequence_number
        )
        _record_session_frontier(
            self._latest_prelim_captured_at_by_session, sid, item.frame.captured_at
        )
        self._notify()

    async def latest(self) -> dict[str, Any] | None:
        if self.state != "RUNNING" or self._latest is None:
            return None
        item, payload = self._latest
        valid = await self._current(item)
        return (
            copy.deepcopy(payload)
            if valid and self._fresh(item) and self.state == "RUNNING"
            else None
        )

    async def latest_metadata(
        self,
        *,
        expected_session_id: str | None = None,
        after_sequence: int | None = None,
        max_sequence: int | None = None,
    ) -> dict[str, Any] | None:
        """Return pixel-free overlay-metadata v1 without waiting for 1280px JPEG encode."""
        if self.state != "RUNNING":
            return None
        candidate = self._pending_metadata
        if candidate is None or not self._fresh(candidate):
            return None
        if (
            expected_session_id is not None
            and str(candidate.frame.session_id) != expected_session_id
        ):
            return None
        if after_sequence is not None and candidate.frame.sequence_number <= after_sequence:
            return None
        if max_sequence is not None and candidate.frame.sequence_number > max_sequence:
            return None
        if (
            not await self._current(candidate)
            or not self._fresh(candidate)
            or self.state != "RUNNING"
        ):
            return None
        if self._latest_metadata is not None and self._latest_metadata[0] is candidate:
            return copy.deepcopy(self._latest_metadata[1])
        try:
            payload = self._metadata_encoder(candidate)
        except ValueError:
            if self._pending_metadata is candidate:
                self._pending_metadata = None
            if self._latest_metadata is not None and self._latest_metadata[0] is candidate:
                self._latest_metadata = None
            return None
        if (
            self.state != "RUNNING"
            or not self._fresh(candidate)
            or not await self._current(candidate)
        ):
            return None
        if self._pending_metadata is candidate:
            self._latest_metadata = candidate, copy.deepcopy(payload)
        return payload

    def _eligible_v2(
        self,
        candidate: AnalysisFrame | PreliminaryObjectFrame | None,
        *,
        expected_session_id: str | None,
        after_sequence: int | None,
        max_sequence: int | None,
        min_captured_at: datetime | None = None,
    ) -> bool:
        if candidate is None or not self._fresh(candidate):
            return False
        if (
            expected_session_id is not None
            and str(candidate.frame.session_id) != expected_session_id
        ):
            return False
        if after_sequence is not None and candidate.frame.sequence_number <= after_sequence:
            return False
        if max_sequence is not None and candidate.frame.sequence_number > max_sequence:
            return False
        return min_captured_at is None or candidate.frame.captured_at >= min_captured_at

    def _invalidate_tracked_if_candidate(self, candidate: AnalysisFrame) -> None:
        if self._pending_metadata is candidate:
            self._pending_metadata = None
        if self._latest_metadata is not None and self._latest_metadata[0] is candidate:
            self._latest_metadata = None
        if (
            self._latest_tracked_metadata_v2 is not None
            and self._latest_tracked_metadata_v2[0] is candidate
        ):
            self._latest_tracked_metadata_v2 = None

    def _invalidate_preliminary_if_candidate(self, candidate: PreliminaryObjectFrame) -> None:
        if self._pending_preliminary is candidate:
            self._pending_preliminary = None
        if (
            self._latest_preliminary_metadata is not None
            and self._latest_preliminary_metadata[0] is candidate
        ):
            self._latest_preliminary_metadata = None

    async def latest_tracked_metadata_v2(
        self,
        *,
        expected_session_id: str | None = None,
        after_sequence: int | None = None,
        max_sequence: int | None = None,
        min_captured_at: datetime | None = None,
    ) -> dict[str, Any] | None:
        """Return latest valid TRACKED_ANALYSIS v2 metadata along its independent stage frontier."""
        if self.state != "RUNNING":
            return None
        candidate = self._pending_metadata
        if candidate is None:
            return None
        if not self._fresh(candidate):
            self._invalidate_tracked_if_candidate(candidate)
            return None
        if not self._eligible_v2(
            candidate,
            expected_session_id=expected_session_id,
            after_sequence=after_sequence,
            max_sequence=max_sequence,
            min_captured_at=min_captured_at,
        ):
            return None
        if (
            not await self._current(candidate)
            or not self._fresh(candidate)
            or self.state != "RUNNING"
        ):
            self._invalidate_tracked_if_candidate(candidate)
            return None
        if (
            self._latest_tracked_metadata_v2 is not None
            and self._latest_tracked_metadata_v2[0] is candidate
        ):
            return copy.deepcopy(self._latest_tracked_metadata_v2[1])
        try:
            payload = self._metadata_v2_tracked_encoder(candidate)
        except (ValueError, FrameBatchBindingError):
            self._invalidate_tracked_if_candidate(candidate)
            return None
        if (
            self.state != "RUNNING"
            or not self._fresh(candidate)
            or not await self._current(candidate)
        ):
            self._invalidate_tracked_if_candidate(candidate)
            return None
        if self._pending_metadata is candidate:
            self._latest_tracked_metadata_v2 = candidate, copy.deepcopy(payload)
        return payload

    async def latest_preliminary_metadata_v2(
        self,
        *,
        expected_session_id: str | None = None,
        after_sequence: int | None = None,
        max_sequence: int | None = None,
        min_captured_at: datetime | None = None,
    ) -> dict[str, Any] | None:
        """Return latest valid PRELIMINARY_OBJECT_PREVIEW v2 metadata without tracked verdicts."""
        if self.state != "RUNNING":
            return None
        candidate = self._pending_preliminary
        if candidate is None:
            return None
        if not self._fresh(candidate):
            self._invalidate_preliminary_if_candidate(candidate)
            return None
        if not self._eligible_v2(
            candidate,
            expected_session_id=expected_session_id,
            after_sequence=after_sequence,
            max_sequence=max_sequence,
            min_captured_at=min_captured_at,
        ):
            return None
        if (
            not await self._current(candidate)
            or not self._fresh(candidate)
            or self.state != "RUNNING"
        ):
            self._invalidate_preliminary_if_candidate(candidate)
            return None
        if (
            self._latest_preliminary_metadata is not None
            and self._latest_preliminary_metadata[0] is candidate
        ):
            return copy.deepcopy(self._latest_preliminary_metadata[1])
        try:
            payload = self._metadata_v2_preliminary_encoder(candidate)
        except (ValueError, FrameBatchBindingError):
            self._invalidate_preliminary_if_candidate(candidate)
            return None
        if (
            self.state != "RUNNING"
            or not self._fresh(candidate)
            or not await self._current(candidate)
        ):
            self._invalidate_preliminary_if_candidate(candidate)
            return None
        if self._pending_preliminary is candidate:
            self._latest_preliminary_metadata = candidate, copy.deepcopy(payload)
        return payload

    async def latest_metadata_v2(
        self,
        *,
        expected_session_id: str | None = None,
        after_sequence: int | None = None,
        max_sequence: int | None = None,
        min_captured_at: datetime | None = None,
    ) -> dict[str, Any] | None:
        """Return latest valid opt-in v2 overlay packet, preferring TRACKED_ANALYSIS on ties."""
        if self.state != "RUNNING":
            return None
        tracked_seq = (
            self._pending_metadata.frame.sequence_number
            if self._pending_metadata is not None
            else -1
        )
        prelim_seq = (
            self._pending_preliminary.frame.sequence_number
            if self._pending_preliminary is not None
            else -1
        )
        getters = (
            (self.latest_tracked_metadata_v2, self.latest_preliminary_metadata_v2)
            if tracked_seq >= prelim_seq
            else (self.latest_preliminary_metadata_v2, self.latest_tracked_metadata_v2)
        )
        for getter in getters:
            payload = await getter(
                expected_session_id=expected_session_id,
                after_sequence=after_sequence,
                max_sequence=max_sequence,
                min_captured_at=min_captured_at,
            )
            if payload is not None:
                return payload
        return None

    async def start(self) -> None:
        if self.state == "RUNNING":
            return
        if self.state != "IDLE":
            raise RuntimeError("Analysis observer lifecycle has ended")
        self.state = "RUNNING"
        self._task = asyncio.create_task(self._run(), name="camera-analysis-preview")

    async def _run(self) -> None:
        try:
            while not self._stopping:
                await self._ready.wait()
                self._ready.clear()
                item, self._pending = self._pending, None
                if item is None or not self._fresh(item) or not await self._current(item):
                    continue
                payload = await _finish_cleanup(asyncio.to_thread(self._encoder, item))
                if not self._stopping and await self._current(item) and self._fresh(item):
                    self._latest = item, copy.deepcopy(payload)
        except asyncio.CancelledError:
            raise
        except Exception:
            self.state, self.reason = "FAILED", "analysis_preview_encoding_failed"
        finally:
            self._clear_slots_and_frontiers()
            if self.state != "FAILED":
                self.state = "STOPPED"
            self._notify()

    async def stop(self) -> bool:
        self._stopping = True
        self._clear_slots_and_frontiers()
        self._ready.set()
        self._notify()
        if self._task is None:
            self.state = "STOPPED"
            return True
        done, _ = await asyncio.wait({self._task}, timeout=2)
        return bool(done)

    async def wait_for_release(self) -> None:
        if not self._stopping:
            raise RuntimeError("Stop must be requested before draining analysis preview")
        if self._task is not None:
            await _finish_cleanup(self._task)
