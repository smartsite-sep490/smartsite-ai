"""Opt-in v2.1 policy bundle + v1.8 Mask/8-family AI producer wiring regressions.

Proves strict opt-in boundaries:
- Legacy v2.0 / v1.7 / 5-item defaults remain completely unchanged.
- Explicit v1.8 + v2.1 wiring requires unified-ppe-15 and supports all 6 policy PPE
  items (HARD_HAT, SAFETY_VEST, GLOVES, BOOTS, GOGGLES, MASK) with explicit negative
  evidence only (never inferred from absence).
- FULL_BODY_HARNESS and LANYARD_HOOK remain strictly PRESENT_ONLY on enabled REGION
  scope (never requiredPpe, never MISSING, never CAMERA scope, never violation evidence).
- Immutable preview / overlay-metadata v1 ppeStatus stays strictly within the 5 canonical
  items while raw modelObjects preserves all 15 experimental classes.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import httpx
import jsonschema
import pytest
from test_mask_policy_configuration_bundle import packet as v21_packet
from test_mask_policy_configuration_bundle import v21_body
from test_policy_configuration_bundle import content as v20_content
from test_policy_configuration_bundle import packet as v20_packet

from smartsite_ai.core.region_configuration_store import (
    RegionConfigurationApplyOutcome,
    RegionConfigurationConflict,
    RegionConfigurationStore,
)
from smartsite_ai.domain.event_delivery_context import EventDeliveryContext
from smartsite_ai.domain.mask_policy_configuration_bundle import (
    MASK_POLICY_PPE_ITEMS,
    MaskCameraPolicyConfigurationBundle,
)
from smartsite_ai.domain.policy_configuration_bundle import CameraPolicyConfigurationBundle
from smartsite_ai.domain.tracked_observations import (
    MaskCameraPpeObservation,
    MaskTrackedObservationEvent,
    RegionalSupplementalPpeObservation,
    TrackedScopeTransitionRequired,
)
from smartsite_ai.evidence.local_publisher import LocalEvidencePublisher
from smartsite_ai.inference.models import DetectionBatch, NormalizedDetection
from smartsite_ai.inference.ppe_profiles import (
    LEGACY_PPE_5_PROFILE,
    NATIVE_PPE_10_PROFILE,
    UNIFIED_PPE_15_PROFILE,
)
from smartsite_ai.ingestion.config import StreamConfig
from smartsite_ai.ingestion.envelope import FrameEnvelope
from smartsite_ai.ingestion.worker import StreamWorker
from smartsite_ai.integrations.backend_configuration_client import (
    BackendConfigurationClient,
    BackendConfigurationResponseError,
    ConfigurationBundleResult,
)
from smartsite_ai.integrations.outbox import OutboxDispatcher, SqliteEventOutbox
from smartsite_ai.integrations.worker_generation import WorkerGenerationCredential
from smartsite_ai.pipelines.analysis_frame import AnalysisFrame
from smartsite_ai.pipelines.mf05_mf06 import Mf05Mf06Pipeline
from smartsite_ai.pipelines.ppe import PpePipeline
from smartsite_ai.pipelines.zones import RestrictedZonePipeline
from smartsite_ai.processing_worker import HeadlessCameraProcessingWorker, TrackedCapturePolicy
from smartsite_ai.runtime.analysis_preview import (
    encode_analysis_frame,
    encode_overlay_metadata,
)
from smartsite_ai.runtime.assembly import assemble_sessions, preflight_manifest
from smartsite_ai.runtime.manifest import CameraRuntimeError, parse_manifest
from smartsite_ai.tracking.iou_tracker import IoUPersonTracker

ROOT = Path(__file__).resolve().parents[1]
V18_SCHEMA_PATH = ROOT / "contracts/schemas/v1.8/technical-observation-event.json"
V14_SCHEMA_PATH = ROOT / "contracts/schemas/v1.4/technical-observation-event.json"

SITE_ID = "77777777-7777-4777-8777-777777777777"
PROFILE_SHA = "b" * 64
REGION_ONE = "11111111-1111-4111-8111-111111111111"
CAMERA_ID = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeee1"
CAMERA_EXT = "CAM-MASK-01"
GENERATION_ID = "22222222-2222-4222-8222-222222222222"
SESSION_ID = UUID("33333333-3333-4333-8333-333333333333")
GENERATION_SECRET = "A" * 43


def _v18_schema_validator() -> jsonschema.Draft202012Validator:
    from referencing import Registry, Resource

    schemas = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((ROOT / "contracts/schemas").glob("v*/technical-observation-event.json"))
    ]
    v18_schema = json.loads(V18_SCHEMA_PATH.read_text(encoding="utf-8"))
    registry = Registry().with_resources(
        [(schema["$id"], Resource.from_contents(schema)) for schema in schemas]
    )
    return jsonschema.Draft202012Validator(v18_schema, registry=registry)


def _make_v21_bundle(
    *,
    camera_required: tuple[str, ...] = ("HARD_HAT", "MASK"),
    region_required: tuple[str, ...] = MASK_POLICY_PPE_ITEMS,
    region_mode: str = "EXPLICIT",
    configuration_version: int = 4,
    view_revision: int = 2,
    camera_id: str = CAMERA_ID,
    camera_external_id: str = CAMERA_EXT,
) -> MaskCameraPolicyConfigurationBundle:
    body = v21_body()
    body["cameraId"] = camera_id
    body["cameraExternalId"] = camera_external_id
    body["configurationVersion"] = configuration_version
    body["viewRevision"] = view_revision
    body["cameraPpePolicy"] = (
        {"mode": "EXPLICIT", "requiredPpe": list(camera_required)}
        if camera_required
        else {"mode": "DISABLED", "reason": "Camera default disabled for test"}
    )
    region_policy: dict[str, Any]
    if region_mode == "EXPLICIT":
        region_policy = {"mode": "EXPLICIT", "requiredPpe": list(region_required)}
    elif region_mode == "DISABLED":
        region_policy = {"mode": "DISABLED", "reason": "Region PPE disabled for test"}
    else:
        region_policy = {"mode": "INHERIT"}
    body["regions"] = [
        {
            "regionId": REGION_ONE,
            "geometryVersion": 1,
            "zoneId": "44444444-4444-4444-8444-444444444444",
            "policyRevision": 1,
            "coordinateSpace": "NORMALIZED_0_1",
            "polygon": {"coordinates": [[0.1, 0.1], [0.6, 0.1], [0.6, 0.9], [0.1, 0.9]]},
            "ppePolicy": region_policy,
        }
    ]
    return MaskCameraPolicyConfigurationBundle.from_wire_bytes(v21_packet(body))


def _det(
    name: str, box: tuple[float, float, float, float], conf: float = 0.9
) -> NormalizedDetection:
    class_id = next(
        cid
        for cid, cname in UNIFIED_PPE_15_PROFILE.class_map
        if cname.casefold() == name.casefold()
    )
    return NormalizedDetection(
        class_id=class_id,
        class_name=next(
            cname for cid, cname in UNIFIED_PPE_15_PROFILE.class_map if cid == class_id
        ),
        confidence=conf,
        bounding_box={"x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]},
    )


def _frame(seq: int, captured_at: datetime, *, session_id: UUID = SESSION_ID) -> FrameEnvelope:
    return FrameEnvelope(
        stream_id="cam-mask-stream",
        session_id=session_id,
        camera_external_id=CAMERA_EXT,
        captured_at=captured_at,
        width=64,
        height=48,
        sequence_number=seq,
        payload=bytes(64 * 48 * 3),
    )


def _batch(frame: FrameEnvelope, detections: Iterable[NormalizedDetection]) -> DetectionBatch:
    return DetectionBatch.from_frame(
        frame,
        model_artifact_id="unified-ppe-test",
        model_version="v1",
        model_sha256="c" * 64,
        detections=tuple(detections),
    )


class _FixedSource:
    def __init__(self, frames: list[FrameEnvelope]) -> None:
        self._frames = list(frames)
        self._connected = False

    @property
    def source_id(self) -> str:
        return "cam-mask-stream"

    @property
    def is_connected(self) -> bool:
        return self._connected

    async def connect(self) -> None:
        self._connected = True

    async def read_frame(self) -> FrameEnvelope | None:
        if not self._frames:
            return None
        return self._frames.pop(0)

    async def close(self) -> None:
        self._connected = False


class _ScriptedDetector:
    def __init__(self, detections_by_seq: dict[int, tuple[NormalizedDetection, ...]]) -> None:
        self._detections_by_seq = detections_by_seq

    async def detect(self, frame: FrameEnvelope) -> DetectionBatch:
        return _batch(frame, self._detections_by_seq.get(frame.sequence_number, ()))


def _credential() -> WorkerGenerationCredential:
    expires = (datetime.now(UTC) + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%S.%f")[
        :-3
    ] + "Z"
    return WorkerGenerationCredential(
        schemaVersion="1.0.0",
        cameraId=CAMERA_ID,
        workerGenerationId=GENERATION_ID,
        streamSessionId=str(SESSION_ID),
        secret=GENERATION_SECRET,
        expiresAt=expires,
    )


def _base_manifest_doc(*, profile: str | None, wire_version: str = "1.8.0") -> dict[str, Any]:
    doc: dict[str, Any] = {
        "schemaVersion": "1",
        "modelSpec": "/tmp/model-spec.json",
        "observationSchemaVersion": "1.1.0" if profile is not None else "1.0.0",
        "cameras": [
            {
                "streamId": "cam-mask-stream",
                "cameraId": CAMERA_ID,
                "cameraExternalId": CAMERA_EXT,
                "ppeRegionId": REGION_ONE,
                "source": {"kind": "path", "path": "/tmp/sample.mp4"},
                "live": True,
                "outbox": "/tmp/outbox.sqlite3",
                "generationCredentialFile": "/tmp/generation.json",
                "evidenceDir": "/tmp/evidence",
                "trackedV17": {
                    "siteId": SITE_ID,
                    "profileSha256": PROFILE_SHA,
                    "pendingSeconds": 60,
                    "predecessorWaitSeconds": 10,
                    "maxPending": 16,
                    "maxBytes": 1_000_000,
                    "wireVersion": wire_version,
                },
            }
        ],
    }
    if profile is not None:
        doc["experimentalModelProfile"] = profile
    return doc


def test_manifest_accepts_explicit_v18_only_with_unified_15_profile() -> None:
    parsed = parse_manifest(_base_manifest_doc(profile="unified-ppe-15", wire_version="1.8.0"))
    assert parsed.cameras[0].tracked_v17 is not None
    assert parsed.cameras[0].tracked_v17.wire_version == "1.8.0"

    default_doc = _base_manifest_doc(profile=None, wire_version="1.7.0")
    del default_doc["cameras"][0]["trackedV17"]["wireVersion"]
    parsed_default = parse_manifest(default_doc)
    assert parsed_default.cameras[0].tracked_v17 is not None
    assert parsed_default.cameras[0].tracked_v17.wire_version == "1.7.0"

    for unsupported_profile in (None, "native-ppe-10"):
        with pytest.raises(CameraRuntimeError, match="camera runtime manifest is invalid"):
            parse_manifest(_base_manifest_doc(profile=unsupported_profile, wire_version="1.8.0"))


def test_ppe_pipeline_mask_optin_fail_closed_and_never_infers_missing_from_absence() -> None:
    for profile in (LEGACY_PPE_5_PROFILE, NATIVE_PPE_10_PROFILE):
        with pytest.raises(ValueError, match="unified-ppe-15"):
            PpePipeline.for_model_profile(profile, allow_mask=True)

    default_u15 = PpePipeline.for_model_profile(UNIFIED_PPE_15_PROFILE)
    assert not default_u15.allows_mask
    assert "MASK" not in default_u15.supported_items

    mask_u15 = PpePipeline.for_model_profile(UNIFIED_PPE_15_PROFILE, allow_mask=True)
    assert mask_u15.allows_mask
    assert mask_u15.supported_items == MASK_POLICY_PPE_ITEMS

    # Even with emit_missing=True on an explicit constructor, MASK/Harness/Hook are never inferred
    # as MISSING from absence.
    absence_pipe = PpePipeline(
        class_names_by_item={"HARD_HAT": ("hardhat",), "MASK": ("mask",)},
        missing_class_names_by_item={"HARD_HAT": ("no-hardhat",), "MASK": ("no-mask",)},
        emit_missing=True,
        allow_mask=True,
    )
    bundle = _make_v21_bundle()
    now = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)
    frame = _frame(1, now)
    batch = _batch(frame, (_det("Person", (0.2, 0.2, 0.45, 0.8)),))
    tracked = IoUPersonTracker().update(batch, view_revision=bundle.view_revision)
    obs = absence_pipe.process(tracked, bundle.regions[0])
    assert {(o.ppe_item, o.status) for o in obs} == {("HARD_HAT", "MISSING")}


def test_store_and_client_enforce_explicit_v21_optin_and_reject_harness_hook_policy() -> None:
    async def scenario() -> None:
        v21 = _make_v21_bundle()
        v20 = CameraPolicyConfigurationBundle.from_wire_bytes(v20_packet(v20_content()))

        with pytest.raises(ValueError):
            RegionConfigurationStore(
                allow_policy_v21=True,
                supported_ppe_items=frozenset({"HARD_HAT", "FULL_BODY_HARNESS"}),
            )
        with pytest.raises(ValueError):
            RegionConfigurationStore(
                allow_policy_v21=True,
                supported_ppe_items=frozenset({"HARD_HAT", "LANYARD_HOOK"}),
            )

        v20_only_store = RegionConfigurationStore(
            allow_policy_v2=True, supported_ppe_items=frozenset({"HARD_HAT", "SAFETY_VEST"})
        )
        with pytest.raises(RegionConfigurationConflict, match="v2.1"):
            await v20_only_store.apply_bundle(v21)

        v21_store = RegionConfigurationStore(
            allow_policy_v2=False,
            allow_policy_v21=True,
            supported_ppe_items=frozenset(MASK_POLICY_PPE_ITEMS),
        )
        with pytest.raises(RegionConfigurationConflict, match="v2"):
            await v21_store.apply_bundle(v20)
        assert await v21_store.apply_bundle(v21) is RegionConfigurationApplyOutcome.APPLIED

        # Client opt-in pairing: policy_v21 requires policy_v2=True, accepts 2.1.0, rejects 2.0.0.
        with pytest.raises(ValueError):
            BackendConfigurationClient("https://api.example.test", "token", policy_v21=True)

        v21_raw = v21.model_dump_json(by_alias=True).encode("utf-8")
        v20_raw = v20.model_dump_json(by_alias=True).encode("utf-8")

        def make_transport(payload: bytes, sha: str) -> httpx.MockTransport:
            def handler(request: httpx.Request) -> httpx.Response:
                assert request.url.path.endswith("/configuration-bundle/v2")
                return httpx.Response(
                    200,
                    content=payload,
                    headers={"Content-Type": "application/json", "ETag": f'"sha256:{sha}"'},
                )

            return httpx.MockTransport(handler)

        async with BackendConfigurationClient(
            "https://api.example.test",
            "token",
            policy_v2=True,
            policy_v21=False,
            transport=make_transport(v21_raw, v21.bundle_sha256),
        ) as old_client:
            with pytest.raises(BackendConfigurationResponseError):
                await old_client.fetch_bundle(CAMERA_ID, expected_camera_external_id=CAMERA_EXT)

        async with BackendConfigurationClient(
            "https://api.example.test",
            "token",
            policy_v2=True,
            policy_v21=True,
            transport=make_transport(v20_raw, v20.bundle_sha256),
        ) as v21_client_wrong:
            with pytest.raises(BackendConfigurationResponseError):
                await v21_client_wrong.fetch_bundle(
                    v20.camera_id, expected_camera_external_id=v20.camera_external_id
                )

        async with BackendConfigurationClient(
            "https://api.example.test",
            "token",
            policy_v2=True,
            policy_v21=True,
            transport=make_transport(v21_raw, v21.bundle_sha256),
        ) as v21_client:
            fetched = await v21_client.fetch_bundle(
                CAMERA_ID, expected_camera_external_id=CAMERA_EXT
            )
            assert isinstance(fetched, ConfigurationBundleResult)
            assert isinstance(fetched.bundle, MaskCameraPolicyConfigurationBundle)
            assert fetched.bundle.bundle_sha256 == v21.bundle_sha256

    asyncio.run(scenario())


def test_v18_worker_emits_all_six_missing_plus_present_only_harness_hook_and_camera_mask(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        v21 = _make_v21_bundle(
            camera_required=("HARD_HAT", "MASK"),
            region_required=MASK_POLICY_PPE_ITEMS,
        )
        store = RegionConfigurationStore(
            allow_policy_v21=True,
            supported_ppe_items=frozenset(MASK_POLICY_PPE_ITEMS),
        )
        assert await store.apply_bundle(v21) is RegionConfigurationApplyOutcome.APPLIED

        # Person 1 INSIDE region (0.1..0.6, 0.1..0.9): missing all 6 PPE + visible Harness & Hook.
        # Person 2 OUTSIDE region (0.7..0.92, 0.2..0.85): camera-default policy missing MASK
        # and HARD_HAT plus visible Harness & Hook (which MUST NOT be emitted on CAMERA scope!).
        p1_box = (0.18, 0.2, 0.44, 0.82)
        p2_box = (0.70, 0.2, 0.92, 0.82)
        p1_item = (0.24, 0.30, 0.38, 0.50)
        p1_boots_item = (0.24, 0.68, 0.38, 0.80)
        p2_item = (0.76, 0.30, 0.86, 0.50)
        frame_dets = (
            _det("Person", p1_box),
            _det("NO-Hardhat", p1_item),
            _det("NO-Safety Vest", p1_item),
            _det("NO-Gloves", p1_item),
            _det("NO-Boots", p1_boots_item),
            _det("NO-Goggles", p1_item),
            _det("NO-Mask", p1_item),
            _det("fullbody-Harness", p1_item),
            _det("Lanyard-Hook", p1_item),
            _det("Person", p2_box),
            _det("NO-Hardhat", p2_item),
            _det("NO-Mask", p2_item),
            _det("fullbody-Harness", p2_item),
            _det("Lanyard-Hook", p2_item),
        )

        t0 = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)
        frames = [_frame(seq, t0 + timedelta(milliseconds=seq * 200)) for seq in (1, 2, 3)]
        detector = _ScriptedDetector({f.sequence_number: frame_dets for f in frames})
        source = _FixedSource(frames)
        stream = StreamWorker(
            StreamConfig(
                stream_id="cam-mask-stream",
                camera_external_id=CAMERA_EXT,
                source_url="fake://mask-v18",
                is_live=True,
                max_consecutive_failures=1,
            ),
            source=source,
        )
        pipeline = Mf05Mf06Pipeline(
            tracker=IoUPersonTracker(),
            ppe=PpePipeline.for_model_profile(UNIFIED_PPE_15_PROFILE, allow_mask=True),
            zones=RestrictedZonePipeline(entry_confirmation_frames=10),
            ppe_region_id=REGION_ONE,
            schema_version="1.1.0",
            tracked_v17=True,
            tracked_wire_version="1.8.0",
        )
        cred = _credential()
        outbox = SqliteEventOutbox(tmp_path / "mask-v18.sqlite3")

        class _RecordingBackend:
            def __init__(self) -> None:
                self.posted_parts: list[dict[str, Any]] = []

            async def post_tracked_part(
                self, _credential: WorkerGenerationCredential, wire: bytes
            ) -> Any:
                from smartsite_ai.core.canonical_hash import compute_canonical_payload_hash
                from smartsite_ai.domain.tracked_raw_receipt import TrackedRawReceipt

                envelope = json.loads(wire.decode("utf-8"))
                event = envelope["event"]
                context = EventDeliveryContext.model_validate(envelope["context"])
                payload_hash = compute_canonical_payload_hash(event)
                self.posted_parts.append(event)
                return TrackedRawReceipt.model_validate(
                    {
                        "kind": "RAW_STORED",
                        "eventId": event["eventId"],
                        "payloadHash": payload_hash,
                        "bindingHash": context.binding_hash(payload_hash),
                    }
                )

            async def read_tracked_frame_result(
                self,
                _credential: WorkerGenerationCredential,
                _frame_id: str,
                *,
                scope_sha256: str,
                sequence_number: str,
                subjects: dict[str, tuple[str, int]],
                retired_segment_ids: set[str],
            ) -> Any:
                from smartsite_ai.domain.tracked_frame_result import TrackedFrameResult

                return TrackedFrameResult.model_validate(
                    {
                        "kind": "ADMITTED_TRACKED_FRAME",
                        "scopeSha256": scope_sha256,
                        "sequenceNumber": sequence_number,
                        "subjects": [
                            {
                                "segmentId": segment_id,
                                "eventId": ev_id,
                                "personObservationIndex": person_idx,
                            }
                            for segment_id, (ev_id, person_idx) in subjects.items()
                        ],
                        "retiredSegmentIds": sorted(retired_segment_ids),
                    }
                )

        backend = _RecordingBackend()
        posted_parts = backend.posted_parts
        evidence_dir = tmp_path / "evidence"
        evidence_dir.mkdir()
        publisher = LocalEvidencePublisher(
            root_dir=evidence_dir, max_jpeg_bytes=1_048_576, bind_content_hash=True
        )
        captured_previews: list[AnalysisFrame] = []

        async def delivery_context(
            bundle: Any, frame_env: FrameEnvelope, source_kind: Any
        ) -> EventDeliveryContext:
            return EventDeliveryContext(
                schemaVersion="1.0.0",
                cameraId=bundle.camera_id,
                workerGenerationId=cred.worker_generation_id,
                streamSessionId=str(frame_env.session_id),
                configurationVersion=bundle.configuration_version,
                viewRevision=bundle.view_revision,
                bundleSha256=bundle.bundle_sha256,
                receiptCommandId=str(uuid4()),
                sourceKind=source_kind,
            )

        dispatcher = OutboxDispatcher(
            outbox,
            backend,  # type: ignore[arg-type]
            generation_credential=cred,
            tracked_batch_limit=4,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=stream,
            detector=detector,
            pipeline=pipeline,
            ppe_region_id=REGION_ONE,
            configurations=store,
            outbox=outbox,
            dispatcher=dispatcher,
            evidence_publisher=publisher,
            tracked_capture=TrackedCapturePolicy(
                credential=cred,
                site_id=SITE_ID,
                profile_sha256=PROFILE_SHA,
                pending_seconds=60.0,
                predecessor_wait_seconds=5.0,
                max_pending=16,
                max_bytes=1_000_000,
            ),
            delivery_context_provider=delivery_context,
            analysis_observer=captured_previews.append,
            experimental_object_preview=True,
            delivery_interval_seconds=0.05,
        )
        await outbox.initialize()
        for f in frames:
            await worker._process_frame(f)
            await dispatcher.drain_once()

        assert len(posted_parts) == 3
        validator = _v18_schema_validator()
        for ev in posted_parts:
            assert ev["schemaVersion"] == "1.8.0"
            validator.validate(ev)
            MaskTrackedObservationEvent.model_validate(ev)

        event3 = posted_parts[2]
        # Confirmed frame 3 must carry hash-bound FRAME evidence!
        assert len(event3["evidence"]) == 1
        assert event3["evidence"][0]["kind"] == "FRAME"
        assert event3["evidence"][0]["sha256"]

        # Region subject (track 1): ALL 6 MISSING + Harness/Hook PRESENT_ONLY (zero duplicates!)
        t1_ppe = [o for o in event3["observations"] if o["type"] == "PPE" and o["trackId"] == 1]
        assert {(o["ppeItem"], o["status"]) for o in t1_ppe} == {
            ("HARD_HAT", "MISSING"),
            ("SAFETY_VEST", "MISSING"),
            ("GLOVES", "MISSING"),
            ("BOOTS", "MISSING"),
            ("GOGGLES", "MISSING"),
            ("MASK", "MISSING"),
            ("FULL_BODY_HARNESS", "PRESENT"),
            ("LANYARD_HOOK", "PRESENT"),
        }
        assert len(t1_ppe) == 8
        assert all("regionId" in o and "scope" not in o for o in t1_ppe)

        # Camera-scope subject (track 2): HARD_HAT & MASK MISSING on scope="CAMERA",
        # ZERO Harness/Hook on CAMERA scope!
        t2_ppe = [o for o in event3["observations"] if o["type"] == "PPE" and o["trackId"] == 2]
        assert {(o["ppeItem"], o["status"]) for o in t2_ppe} == {
            ("HARD_HAT", "MISSING"),
            ("MASK", "MISSING"),
        }
        assert all(o.get("scope") == "CAMERA" and "regionId" not in o for o in t2_ppe)

        # Preview & overlay-metadata v1 MUST keep ppeStatus/confirmedMissingItems strictly to
        # the 5 immutable v1 contract items while modelObjects preserves all raw detections!
        assert len(captured_previews) == 3
        preview3 = encode_analysis_frame(captured_previews[2])
        overlay3 = encode_overlay_metadata(captured_previews[2])
        forbidden_v1_keys = {"MASK", "FULL_BODY_HARNESS", "LANYARD_HOOK"}
        for pkt in (preview3, overlay3):
            for det_row in pkt["detections"]:
                assert not (set(det_row["ppeStatus"]) & forbidden_v1_keys)
                assert not (set(det_row["confirmedMissingItems"]) & forbidden_v1_keys)
            raw_names = {obj["className"] for obj in pkt["modelObjects"]["detections"]}
            assert {"NO-Mask", "fullbody-Harness", "Lanyard-Hook"}.issubset(raw_names)

    asyncio.run(scenario())


def test_harness_hook_present_only_never_triggers_missing_or_violation_evidence(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        v21 = _make_v21_bundle(camera_required=("MASK",), region_required=("MASK",))
        store = RegionConfigurationStore(
            allow_policy_v21=True, supported_ppe_items=frozenset(MASK_POLICY_PPE_ITEMS)
        )
        await store.apply_bundle(v21)
        p1_box = (0.2, 0.2, 0.45, 0.8)
        p1_item = (0.25, 0.3, 0.4, 0.5)
        # Only Person + fullbody-Harness + Lanyard-Hook (NO Mask/NO-Mask -> Mask is UNKNOWN!)
        dets = (
            _det("Person", p1_box),
            _det("fullbody-Harness", p1_item),
            _det("Lanyard-Hook", p1_item),
        )
        t0 = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)
        frames = [_frame(seq, t0 + timedelta(milliseconds=seq * 200)) for seq in (1, 2, 3)]
        pipeline = Mf05Mf06Pipeline(
            tracker=IoUPersonTracker(),
            ppe=PpePipeline.for_model_profile(UNIFIED_PPE_15_PROFILE, allow_mask=True),
            zones=RestrictedZonePipeline(entry_confirmation_frames=10),
            ppe_region_id=REGION_ONE,
            schema_version="1.1.0",
            tracked_v17=True,
            tracked_wire_version="1.8.0",
        )
        cred = _credential()
        outbox = SqliteEventOutbox(tmp_path / "present-only.sqlite3")
        evidence_dir = tmp_path / "ev"
        evidence_dir.mkdir()
        publisher = LocalEvidencePublisher(
            root_dir=evidence_dir, max_jpeg_bytes=1_048_576, bind_content_hash=True
        )
        previews: list[AnalysisFrame] = []

        async def ctx(bundle: Any, f: FrameEnvelope, sk: Any) -> EventDeliveryContext:
            return EventDeliveryContext(
                schemaVersion="1.0.0",
                cameraId=bundle.camera_id,
                workerGenerationId=cred.worker_generation_id,
                streamSessionId=str(f.session_id),
                configurationVersion=bundle.configuration_version,
                viewRevision=bundle.view_revision,
                bundleSha256=bundle.bundle_sha256,
                receiptCommandId=str(uuid4()),
                sourceKind=sk,
            )

        class _PresentBackend:
            def __init__(self) -> None:
                self.posted_present: list[dict[str, Any]] = []

            async def post_tracked_part(
                self, _credential: WorkerGenerationCredential, wire: bytes
            ) -> Any:
                from smartsite_ai.core.canonical_hash import compute_canonical_payload_hash
                from smartsite_ai.domain.tracked_raw_receipt import TrackedRawReceipt

                envelope = json.loads(wire.decode("utf-8"))
                ev = envelope["event"]
                context = EventDeliveryContext.model_validate(envelope["context"])
                payload_hash = compute_canonical_payload_hash(ev)
                self.posted_present.append(ev)
                return TrackedRawReceipt.model_validate(
                    {
                        "kind": "RAW_STORED",
                        "eventId": ev["eventId"],
                        "payloadHash": payload_hash,
                        "bindingHash": context.binding_hash(payload_hash),
                    }
                )

            async def read_tracked_frame_result(
                self,
                _credential: WorkerGenerationCredential,
                _frame_id: str,
                *,
                scope_sha256: str,
                sequence_number: str,
                subjects: dict[str, tuple[str, int]],
                retired_segment_ids: set[str],
            ) -> Any:
                from smartsite_ai.domain.tracked_frame_result import TrackedFrameResult

                return TrackedFrameResult.model_validate(
                    {
                        "kind": "ADMITTED_TRACKED_FRAME",
                        "scopeSha256": scope_sha256,
                        "sequenceNumber": sequence_number,
                        "subjects": [
                            {
                                "segmentId": segment_id,
                                "eventId": ev_id,
                                "personObservationIndex": person_idx,
                            }
                            for segment_id, (ev_id, person_idx) in subjects.items()
                        ],
                        "retiredSegmentIds": sorted(retired_segment_ids),
                    }
                )

        present_backend = _PresentBackend()
        posted_present = present_backend.posted_present
        dispatcher = OutboxDispatcher(
            outbox,
            present_backend,  # type: ignore[arg-type]
            generation_credential=cred,
            tracked_batch_limit=4,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=StreamWorker(
                StreamConfig(
                    stream_id="cam-mask-stream",
                    camera_external_id=CAMERA_EXT,
                    source_url="fake://present-only",
                    is_live=True,
                ),
                source=_FixedSource(frames),
            ),
            detector=_ScriptedDetector({f.sequence_number: dets for f in frames}),
            pipeline=pipeline,
            ppe_region_id=REGION_ONE,
            configurations=store,
            outbox=outbox,
            dispatcher=dispatcher,
            evidence_publisher=publisher,
            tracked_capture=TrackedCapturePolicy(
                credential=cred,
                site_id=SITE_ID,
                profile_sha256=PROFILE_SHA,
                pending_seconds=60.0,
                predecessor_wait_seconds=5.0,
                max_pending=16,
                max_bytes=1_000_000,
            ),
            delivery_context_provider=ctx,
            analysis_observer=previews.append,
        )
        await outbox.initialize()
        for f in frames:
            await worker._process_frame(f)
            await dispatcher.drain_once()

        assert len(posted_present) == 3
        for ev in posted_present:
            assert ev["schemaVersion"] == "1.8.0"
            assert ev["evidence"] == []
            ppe = [o for o in ev["observations"] if o["type"] == "PPE"]
            assert {(o["ppeItem"], o["status"]) for o in ppe} == {
                ("FULL_BODY_HARNESS", "PRESENT"),
                ("LANYARD_HOOK", "PRESENT"),
            }
        # Mask-only region with no v1 items must honestly report UNKNOWN (never COMPLIANT!)
        overlay = encode_overlay_metadata(previews[-1])
        assert overlay["detections"][0]["alertState"] == "UNKNOWN"
        assert overlay["detections"][0]["label"] == "PPE UNKNOWN"

    asyncio.run(scenario())


def test_competing_people_and_contradictory_mask_abstain_and_scope_switch_fails_closed() -> None:
    v21 = _make_v21_bundle(region_required=("MASK", "HARD_HAT"))
    pipeline = Mf05Mf06Pipeline(
        tracker=IoUPersonTracker(),
        ppe=PpePipeline.for_model_profile(UNIFIED_PPE_15_PROFILE, allow_mask=True),
        zones=RestrictedZonePipeline(),
        ppe_region_id=REGION_ONE,
        schema_version="1.1.0",
        tracked_v17=True,
        tracked_wire_version="1.8.0",
    )
    t0 = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)
    f1 = _frame(1, t0)
    # Two overlapping people share an ambiguous NO-Mask box -> BOTH abstain for MASK!
    # Person 1 also has contradictory Hardhat + NO-Hardhat -> abstains for HARD_HAT!
    # Person 2 has clean unambiguous Hardhat -> keeps HARD_HAT:PRESENT!
    b1 = _batch(
        f1,
        (
            _det("Person", (0.15, 0.2, 0.40, 0.8)),
            _det("Person", (0.30, 0.2, 0.55, 0.8)),
            _det("NO-Mask", (0.31, 0.28, 0.39, 0.38)),
            _det("Hardhat", (0.17, 0.21, 0.27, 0.30)),
            _det("NO-Hardhat", (0.17, 0.21, 0.27, 0.30)),
            _det("Hardhat", (0.43, 0.21, 0.53, 0.30)),
        ),
    )
    obs_frame = pipeline.observe_frame(b1, region_configuration=v21, event_id=str(uuid4()))
    assert obs_frame.tracked_wire_version == "1.8.0"
    ppe_obs = [o for o in obs_frame.observations if o.type == "PPE"]
    assert all(o.ppe_item != "MASK" for o in ppe_obs)
    assert [(o.ppe_item, o.status) for o in ppe_obs] == [("HARD_HAT", "PRESENT")]

    # Scope switch (configurationVersion bump) raises TrackedScopeTransitionRequired fail-closed!
    v21_next = _make_v21_bundle(region_required=("MASK", "HARD_HAT"), configuration_version=5)
    f2 = _frame(2, t0 + timedelta(milliseconds=200))
    with pytest.raises(TrackedScopeTransitionRequired):
        pipeline.observe_frame(
            _batch(f2, (_det("Person", (0.15, 0.2, 0.40, 0.8)),)),
            region_configuration=v21_next,
            event_id=str(uuid4()),
        )

    # Strict version mismatch: v1.8 pipeline rejects v2.0 bundle!
    v20 = CameraPolicyConfigurationBundle.from_wire_bytes(v20_packet(v20_content()))
    with pytest.raises(ValueError, match="2.1"):
        pipeline.observe_frame(_batch(f1, ()), region_configuration=v20, event_id=str(uuid4()))


def test_runtime_preflight_and_assembly_wire_explicit_v18_bundle_v21(tmp_path: Path) -> None:
    async def scenario() -> None:
        v21 = _make_v21_bundle()
        cred = _credential()

        class _Client:
            closed = False

            async def fetch_bundle(self, *_args: Any, **_kwargs: Any) -> ConfigurationBundleResult:
                return ConfigurationBundleResult(bundle=v21, etag=f'"sha256:{v21.bundle_sha256}"')

            async def aclose(self) -> None:
                self.closed = True

        client = _Client()
        ev_dir = tmp_path / "ev"
        ev_dir.mkdir()
        entry = SimpleNamespace(
            stream_id="cam-mask-stream",
            camera_id=UUID(CAMERA_ID),
            ppe_region_id=UUID(REGION_ONE),
            generation_credential_file=None,
            assigned_configuration=False,
            source=SimpleNamespace(kind="path"),
            tracked_v17=SimpleNamespace(
                site_id=UUID(SITE_ID),
                profile_sha256=PROFILE_SHA,
                pending_seconds=60.0,
                predecessor_wait_seconds=10.0,
                max_pending=16,
                max_bytes=1_000_000,
                wire_version="1.8.0",
            ),
            sampled_continuity=None,
            person_tracking=None,
            zone_anchor="BOTTOM_CENTER",
            private_evidence_upload=False,
            partitioned_frame_delivery=False,
            generation_bound_event_delivery=False,
        )
        camera = SimpleNamespace(
            stream_id="cam-mask-stream",
            camera_external_id=CAMERA_EXT,
            outbox=tmp_path / "runtime.sqlite3",
            evidence_dir=ev_dir,
            source_config=StreamConfig(
                stream_id="cam-mask-stream",
                camera_external_id=CAMERA_EXT,
                source_url="fake://v18-runtime",
                is_live=True,
            ),
            entry=entry,
        )
        bound = SimpleNamespace(
            cameras=(camera,),
            manifest=SimpleNamespace(
                experimental_model_profile="unified-ppe-15",
                observation_schema_version="1.1.0",
                poll_interval_seconds=2.0,
                stale_after_seconds=10.0,
            ),
        )

        # Missing explicit v2.1 client factory must fail closed!
        failure, empty_plans = await preflight_manifest(
            bound,  # type: ignore[arg-type]
            configuration_client_factory=lambda: client,  # type: ignore[arg-type]
            policy_v2_client_factory=lambda: client,  # type: ignore[arg-type]
            generation_override=cred,
            check_only=True,
        )
        assert failure is not None and not empty_plans

        # Explicit v2.1 client factory succeeds and assembles a v1.8 session!
        failure_ok, plans = await preflight_manifest(
            bound,  # type: ignore[arg-type]
            configuration_client_factory=lambda: client,  # type: ignore[arg-type]
            policy_v2_client_factory=lambda: client,  # type: ignore[arg-type]
            policy_v21_client_factory=lambda: client,  # type: ignore[arg-type]
            generation_override=cred,
            check_only=True,
        )
        assert failure_ok is None and len(plans) == 1
        sessions = assemble_sessions(
            plans,
            _ScriptedDetector({}),  # type: ignore[arg-type]
            backend_client_factory=lambda: None,  # type: ignore[arg-type]
            source_factory=lambda _cfg: _FixedSource([]),
            evidence_max_bytes=1_048_576,
            delivery_interval_seconds=0.1,
            experimental_model_profile="unified-ppe-15",
            observation_schema_version="1.1.0",
        )
        assert len(sessions) == 1
        assert sessions[0].worker._pipeline.tracked_wire_version == "1.8.0"
        assert sessions[0].worker._pipeline.allows_mask is True
        await client.aclose()

    asyncio.run(scenario())


def test_v18_camera_mask_present_does_not_duplicate_regional_mask() -> None:
    v21 = _make_v21_bundle(region_required=("HARD_HAT", "MASK"))
    pipeline = Mf05Mf06Pipeline(
        tracker=IoUPersonTracker(),
        ppe=PpePipeline.for_model_profile(UNIFIED_PPE_15_PROFILE, allow_mask=True),
        zones=RestrictedZonePipeline(),
        ppe_region_id=REGION_ONE,
        schema_version="1.1.0",
        tracked_v17=True,
        tracked_wire_version="1.8.0",
    )
    f1 = _frame(1, datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC))
    box = (0.2, 0.2, 0.45, 0.8)
    item = (0.25, 0.3, 0.38, 0.45)
    b1 = _batch(
        f1,
        (
            _det("Person", box),
            _det("Hardhat", item),
            _det("Mask", item),
            _det("fullbody-Harness", item),
            _det("Lanyard-Hook", item),
        ),
    )
    obs = pipeline.observe_frame(b1, region_configuration=v21, event_id=str(uuid4()))
    ppe = [o for o in obs.observations if o.type == "PPE"]
    mask_obs = [o for o in ppe if o.ppe_item == "MASK"]
    assert len(mask_obs) == 1
    assert isinstance(mask_obs[0], RegionalSupplementalPpeObservation)
    assert mask_obs[0].status == "PRESENT"
    assert {(o.ppe_item, o.status) for o in ppe} == {
        ("HARD_HAT", "PRESENT"),
        ("MASK", "PRESENT"),
        ("FULL_BODY_HARNESS", "PRESENT"),
        ("LANYARD_HOOK", "PRESENT"),
    }

    # Camera scope outside region: MASK PRESENT emits MaskCameraPpeObservation (no Harness/Hook!)
    out_box = (0.7, 0.2, 0.9, 0.8)
    out_item = (0.75, 0.3, 0.85, 0.45)
    b2 = _batch(
        _frame(2, datetime(2026, 12, 1, 12, 0, 1, tzinfo=UTC)),
        (
            _det("Person", out_box),
            _det("Mask", out_item),
            _det("fullbody-Harness", out_item),
            _det("Lanyard-Hook", out_item),
        ),
    )
    obs2 = pipeline.observe_frame(b2, region_configuration=v21, event_id=str(uuid4()))
    ppe2 = [o for o in obs2.observations if o.type == "PPE"]
    assert len(ppe2) == 1
    assert isinstance(ppe2[0], MaskCameraPpeObservation)
    assert ppe2[0].status == "PRESENT"


def test_overlay_metadata_and_analysis_snapshot_never_mark_compliant_when_mask_filtered() -> None:
    """Immutable v1 preview/overlay must stay 5-item and downgrade to UNKNOWN, never COMPLIANT."""
    from smartsite_ai.domain.observations import (
        BoundingBox,
        FrameDimensions,
        PersonObservation,
        PpeObservation,
    )
    from smartsite_ai.pipelines.observation_frame import ObservationFrame

    v21 = _make_v21_bundle(
        camera_required=("HARD_HAT", "SAFETY_VEST", "MASK"),
        region_required=("HARD_HAT", "SAFETY_VEST", "MASK"),
    )
    frame = _frame(1, datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC))
    dims = FrameDimensions(width=frame.width, height=frame.height)
    box = BoundingBox(coordinateSpace="NORMALIZED_0_1", x1=0.2, y1=0.2, x2=0.45, y2=0.8)

    # Case 1: MASK confirmed MISSING while HARD_HAT & SAFETY_VEST are both PRESENT.
    # Neither overlay-metadata nor analysis-snapshot may ever report COMPLIANT or leak MASK!
    mask_missing_obs = ObservationFrame(
        schema_version="1.8.0",
        event_id=str(uuid4()),
        camera_external_id=CAMERA_EXT,
        stream_session_id=str(frame.session_id),
        captured_at=frame.captured_at_iso,
        frame_dimensions=dims,
        observations=(
            PersonObservation(type="PERSON", trackId=1, confidence=0.95, boundingBox=box),
            PpeObservation(
                type="PPE",
                trackId=1,
                ppeItem="HARD_HAT",
                status="PRESENT",
                regionId=REGION_ONE,
                geometryVersion=1,
            ),
            PpeObservation(
                type="PPE",
                trackId=1,
                ppeItem="SAFETY_VEST",
                status="PRESENT",
                regionId=REGION_ONE,
                geometryVersion=1,
            ),
            RegionalSupplementalPpeObservation(
                type="PPE",
                trackId=1,
                ppeItem="MASK",
                status="MISSING",
                regionId=REGION_ONE,
                geometryVersion=1,
            ),
        ),
    )

    for cfg in (None, v21):
        af_mask_confirmed = AnalysisFrame(
            frame,
            mask_missing_obs,
            cfg,
            REGION_ONE,
            frozenset({(1, "MASK")}),
        )
        for encoded in (
            encode_overlay_metadata(af_mask_confirmed),
            encode_analysis_frame(af_mask_confirmed),
        ):
            det = encoded["detections"][0]
            assert det["alertState"] == "UNKNOWN"
            assert det["alertState"] != "COMPLIANT"
            assert det["active"] is False
            assert det["confirmedMissingItems"] == []
            assert "MASK" not in det["ppeStatus"]
            assert "MASK" not in det["label"]
            assert det["ppeStatus"]["HARD_HAT"] == "PRESENT"
            assert det["ppeStatus"]["SAFETY_VEST"] == "PRESENT"

        # Unconfirmed MASK MISSING + core PRESENT must also never become COMPLIANT.
        af_mask_pending = AnalysisFrame(
            frame,
            mask_missing_obs,
            cfg,
            REGION_ONE,
            frozenset(),
        )
        for encoded in (
            encode_overlay_metadata(af_mask_pending),
            encode_analysis_frame(af_mask_pending),
        ):
            det = encoded["detections"][0]
            assert det["alertState"] == "UNKNOWN"
            assert det["active"] is False
            assert "MASK" not in det["ppeStatus"]
            assert "MASK" not in det["label"]

    # Case 2: Core confirmed HARD_HAT MISSING + MASK confirmed MISSING still reports CONFIRMED
    # for HARD_HAT only, keeping immutable v1 fields free of MASK.
    core_missing_obs = ObservationFrame(
        schema_version="1.8.0",
        event_id=str(uuid4()),
        camera_external_id=CAMERA_EXT,
        stream_session_id=str(frame.session_id),
        captured_at=frame.captured_at_iso,
        frame_dimensions=dims,
        observations=(
            PersonObservation(type="PERSON", trackId=1, confidence=0.95, boundingBox=box),
            PpeObservation(
                type="PPE",
                trackId=1,
                ppeItem="HARD_HAT",
                status="MISSING",
                regionId=REGION_ONE,
                geometryVersion=1,
            ),
            PpeObservation(
                type="PPE",
                trackId=1,
                ppeItem="SAFETY_VEST",
                status="PRESENT",
                regionId=REGION_ONE,
                geometryVersion=1,
            ),
            RegionalSupplementalPpeObservation(
                type="PPE",
                trackId=1,
                ppeItem="MASK",
                status="MISSING",
                regionId=REGION_ONE,
                geometryVersion=1,
            ),
        ),
    )
    for cfg in (None, v21):
        af_core = AnalysisFrame(
            frame,
            core_missing_obs,
            cfg,
            REGION_ONE,
            frozenset({(1, "HARD_HAT"), (1, "MASK")}),
        )
        for encoded in (encode_overlay_metadata(af_core), encode_analysis_frame(af_core)):
            det = encoded["detections"][0]
            assert det["alertState"] == "CONFIRMED"
            assert det["active"] is True
            assert det["confirmedMissingItems"] == ["HARD_HAT"]
            assert "MASK" not in det["ppeStatus"]
            assert "MASK" not in det["label"]
            assert "HARD HAT" in det["label"]

    # Case 3: Required MASK PRESENT + core PRESENT under v2.1 still cannot claim COMPLIANT
    # on v1 preview because required family MASK was filtered out of immutable v1 fields.
    all_present_obs = ObservationFrame(
        schema_version="1.8.0",
        event_id=str(uuid4()),
        camera_external_id=CAMERA_EXT,
        stream_session_id=str(frame.session_id),
        captured_at=frame.captured_at_iso,
        frame_dimensions=dims,
        observations=(
            PersonObservation(type="PERSON", trackId=1, confidence=0.95, boundingBox=box),
            PpeObservation(
                type="PPE",
                trackId=1,
                ppeItem="HARD_HAT",
                status="PRESENT",
                regionId=REGION_ONE,
                geometryVersion=1,
            ),
            PpeObservation(
                type="PPE",
                trackId=1,
                ppeItem="SAFETY_VEST",
                status="PRESENT",
                regionId=REGION_ONE,
                geometryVersion=1,
            ),
            RegionalSupplementalPpeObservation(
                type="PPE",
                trackId=1,
                ppeItem="MASK",
                status="PRESENT",
                regionId=REGION_ONE,
                geometryVersion=1,
            ),
        ),
    )
    af_required_mask = AnalysisFrame(frame, all_present_obs, v21, REGION_ONE, frozenset())
    for encoded in (
        encode_overlay_metadata(af_required_mask),
        encode_analysis_frame(af_required_mask),
    ):
        det = encoded["detections"][0]
        assert det["alertState"] == "UNKNOWN"
        assert det["active"] is False
        assert "MASK" not in det["ppeStatus"]


def test_v18_non_mask_region_ignores_no_mask_and_preserves_compliant_state(
    tmp_path: Path,
) -> None:
    """Under v1.8.0, a region requiring only HARD_HAT must ignore NO-Mask and Mask entirely."""

    async def scenario() -> None:
        v21 = _make_v21_bundle(camera_required=("HARD_HAT",), region_required=("HARD_HAT",))
        store = RegionConfigurationStore(
            allow_policy_v21=True, supported_ppe_items=frozenset(MASK_POLICY_PPE_ITEMS)
        )
        await store.apply_bundle(v21)
        p_box = (0.2, 0.2, 0.45, 0.8)
        item_box = (0.25, 0.3, 0.4, 0.5)
        dets = (_det("Person", p_box), _det("Hardhat", item_box), _det("NO-Mask", item_box))
        t0 = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)
        frames = [_frame(seq, t0 + timedelta(milliseconds=seq * 200)) for seq in (1, 2, 3)]
        pipeline = Mf05Mf06Pipeline(
            tracker=IoUPersonTracker(),
            ppe=PpePipeline.for_model_profile(UNIFIED_PPE_15_PROFILE, allow_mask=True),
            zones=RestrictedZonePipeline(entry_confirmation_frames=10),
            ppe_region_id=REGION_ONE,
            schema_version="1.1.0",
            tracked_v17=True,
            tracked_wire_version="1.8.0",
        )
        cred = _credential()
        outbox = SqliteEventOutbox(tmp_path / "non-mask-region.sqlite3")
        evidence_dir = tmp_path / "ev"
        evidence_dir.mkdir()
        publisher = LocalEvidencePublisher(
            root_dir=evidence_dir, max_jpeg_bytes=1_048_576, bind_content_hash=True
        )
        previews: list[AnalysisFrame] = []

        async def ctx(bundle: Any, f: FrameEnvelope, sk: Any) -> EventDeliveryContext:
            return EventDeliveryContext(
                schemaVersion="1.0.0",
                cameraId=bundle.camera_id,
                workerGenerationId=cred.worker_generation_id,
                streamSessionId=str(f.session_id),
                configurationVersion=bundle.configuration_version,
                viewRevision=bundle.view_revision,
                bundleSha256=bundle.bundle_sha256,
                receiptCommandId=str(uuid4()),
                sourceKind=sk,
            )

        posted: list[dict[str, Any]] = []

        class _Backend:
            async def post_tracked_part(
                self, _credential: WorkerGenerationCredential, wire: bytes
            ) -> Any:
                from smartsite_ai.core.canonical_hash import compute_canonical_payload_hash
                from smartsite_ai.domain.tracked_raw_receipt import TrackedRawReceipt

                envelope = json.loads(wire.decode("utf-8"))
                event = envelope["event"]
                posted.append(event)
                context = EventDeliveryContext.model_validate(envelope["context"])
                payload_hash = compute_canonical_payload_hash(event)
                return TrackedRawReceipt.model_validate(
                    {
                        "kind": "RAW_STORED",
                        "eventId": event["eventId"],
                        "payloadHash": payload_hash,
                        "bindingHash": context.binding_hash(payload_hash),
                    }
                )

            async def read_tracked_frame_result(
                self,
                _credential: WorkerGenerationCredential,
                _frame_id: str,
                *,
                scope_sha256: str,
                sequence_number: str,
                subjects: dict[str, tuple[str, int]],
                retired_segment_ids: set[str],
            ) -> Any:
                from smartsite_ai.domain.tracked_frame_result import TrackedFrameResult

                return TrackedFrameResult.model_validate(
                    {
                        "kind": "ADMITTED_TRACKED_FRAME",
                        "scopeSha256": scope_sha256,
                        "sequenceNumber": sequence_number,
                        "subjects": [
                            {
                                "segmentId": segment_id,
                                "eventId": ev_id,
                                "personObservationIndex": person_idx,
                            }
                            for segment_id, (ev_id, person_idx) in subjects.items()
                        ],
                        "retiredSegmentIds": sorted(retired_segment_ids),
                    }
                )

        dispatcher = OutboxDispatcher(
            outbox,
            _Backend(),  # type: ignore[arg-type]
            generation_credential=cred,
            tracked_batch_limit=4,
        )
        worker = HeadlessCameraProcessingWorker(
            stream=StreamWorker(
                StreamConfig(
                    stream_id="cam-mask-stream",
                    camera_external_id=CAMERA_EXT,
                    source_url="fake://non-mask-region",
                    is_live=True,
                ),
                source=_FixedSource(frames),
            ),
            detector=_ScriptedDetector({f.sequence_number: dets for f in frames}),
            pipeline=pipeline,
            ppe_region_id=REGION_ONE,
            configurations=store,
            outbox=outbox,
            dispatcher=dispatcher,
            evidence_publisher=publisher,
            tracked_capture=TrackedCapturePolicy(
                credential=cred,
                site_id=SITE_ID,
                profile_sha256=PROFILE_SHA,
                pending_seconds=60.0,
                predecessor_wait_seconds=5.0,
                max_pending=16,
                max_bytes=1_000_000,
            ),
            delivery_context_provider=ctx,
            analysis_observer=previews.append,
        )
        await outbox.initialize()
        for f in frames:
            await worker._process_frame(f)
            await dispatcher.drain_once()

        assert len(posted) == 3
        for ev in posted:
            assert ev["schemaVersion"] == "1.8.0"
            assert ev["evidence"] == []
            ppe = [o for o in ev["observations"] if o["type"] == "PPE"]
            assert [(o["ppeItem"], o["status"]) for o in ppe] == [("HARD_HAT", "PRESENT")]
        assert previews[-1].confirmed_ppe_items == frozenset()
        for encoded in (
            encode_overlay_metadata(previews[-1]),
            encode_analysis_frame(previews[-1]),
        ):
            det = encoded["detections"][0]
            assert det["alertState"] == "COMPLIANT"
            assert det["active"] is False
            assert det["confirmedMissingItems"] == []

    asyncio.run(scenario())
