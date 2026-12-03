"""Latest exact analyzed-frame preview, separate from raw camera media."""

import asyncio
import copy
import json
import math
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from smartsite_ai.domain.mask_policy_configuration_bundle import MaskCameraPolicyConfigurationBundle
from smartsite_ai.domain.policy_configuration_bundle import CameraPolicyConfigurationBundle
from smartsite_ai.inference.ppe_profiles import UNIFIED_PPE_15_PROFILE
from smartsite_ai.pipelines._geometry import point_in_polygon, to_observation_bounding_box
from smartsite_ai.pipelines.analysis_frame import AnalysisFrame
from smartsite_ai.processing_worker import validate_frame_batch_binding
from smartsite_ai.runtime.jpeg_preview import thumbnail_dimensions
from smartsite_ai.runtime.supervisor import _finish_cleanup

MAX_OVERLAY_METADATA_BYTES = 32_768
MAX_OVERLAY_ZONE_POLYGONS = 64
MAX_OVERLAY_DETECTIONS = 256
MAX_OVERLAY_MODEL_OBJECTS = 512
_REQUIRED_CORE_PPE_KEYS = ("HARD_HAT", "SAFETY_VEST")
_ALLOWED_PPE_ITEMS = frozenset({"HARD_HAT", "SAFETY_VEST", "GLOVES", "BOOTS", "GOGGLES"})


def _validated_model_objects(item: AnalysisFrame) -> dict[str, Any] | None:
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
        "detections": [
            {
                "classId": d.class_id,
                "className": name,
                "confidence": d.confidence,
                "boundingBox": to_observation_bounding_box(d.bounding_box).model_dump(
                    by_alias=True
                ),
            }
            for d, name in zip(raw.detections, object_names, strict=True)
        ],
    }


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

    zone_polygons: list[dict[str, Any]] = []
    seen_regions: set[str] = set()
    for region in item.configuration.regions if item.configuration is not None else ():
        if region.region_id.casefold() == item.ppe_region_id.casefold():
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


class AnalysisPreviewObserver:
    """One pending analysis packet and one drained encoder, never an unbounded backlog."""

    def __init__(
        self,
        camera_external_id: str,
        *,
        current: Callable[[AnalysisFrame], Awaitable[bool]],
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        encoder: Callable[[AnalysisFrame], dict[str, Any]] = encode_analysis_frame,
        metadata_encoder: Callable[[AnalysisFrame], dict[str, Any]] = encode_overlay_metadata,
    ) -> None:
        self.camera_external_id = camera_external_id
        self._current, self._clock, self._encoder = current, clock, encoder
        self._metadata_encoder = metadata_encoder
        self._pending: AnalysisFrame | None = None
        self._latest: tuple[AnalysisFrame, dict[str, Any]] | None = None
        self._pending_metadata: AnalysisFrame | None = None
        self._latest_metadata: tuple[AnalysisFrame, dict[str, Any]] | None = None
        self._subscribers: set[asyncio.Event] = set()
        self._ready = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._stopping = False
        self.state = "IDLE"
        self.reason: str | None = None

    def subscribe(self, event: asyncio.Event) -> None:
        self._subscribers.add(event)

    def unsubscribe(self, event: asyncio.Event) -> None:
        self._subscribers.discard(event)

    def _notify(self) -> None:
        for event in tuple(self._subscribers):
            event.set()

    def _fresh(self, item: AnalysisFrame) -> bool:
        age = (self._clock() - item.frame.captured_at).total_seconds()
        return item.frame.camera_external_id == self.camera_external_id and -1 <= age < 2

    def offer(self, item: AnalysisFrame) -> None:
        if self.state != "RUNNING" or not self._fresh(item):
            return
        event = item.observation
        if event is not None and (
            event.camera_external_id != item.frame.camera_external_id
            or event.stream_session_id != str(item.frame.session_id)
            or datetime.fromisoformat(event.captured_at) != item.frame.captured_at
            or event.frame_dimensions.width != item.frame.width
            or event.frame_dimensions.height != item.frame.height
        ):
            self._latest = self._pending = None
            self._latest_metadata = self._pending_metadata = None
            self.reason = "analysis_frame_binding_invalid"
            self._notify()
            return
        self._pending = item
        self._pending_metadata = item
        self._ready.set()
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
            self._latest = self._pending = None
            self._latest_metadata = self._pending_metadata = None
            if self.state != "FAILED":
                self.state = "STOPPED"
            self._notify()

    async def stop(self) -> bool:
        self._stopping = True
        self._latest = self._pending = None
        self._latest_metadata = self._pending_metadata = None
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
