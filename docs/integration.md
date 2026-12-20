# Tích hợp SmartSite Backend

## Tracked-result lookup pacing

The normal camera runtime and single-camera worker wait 100 ms after valid receipts for all raw
parts before their first sealed-result lookup. Backend raw intake remains separate from admission;
`RAW_STORED` never advances a tracked predecessor. This small initial delay avoids spending a query
before an asynchronous admission sweep can run. A real pending result still uses the existing
250 ms per-frame cooldown, eight result queries per source per second, and `Retry-After` handling.
Repeated raw receipts do not restart the delay. Generic outbox callers retain immediate first
lookup unless they explicitly opt in. This is pacing behavior, not a measured FPS guarantee.

## Supervised browser webcam capture

During HTTP-to-WebSocket handover, opening the upstream socket does not mean the
browser can send yet: Backend still checks authorization and renews the capture
lease before returning READY. The hybrid source continues authenticated HTTP
reads until the first validated push frame from that socket connection. Once
push delivery starts, HTTP polling stops for that connection, including during
short gaps between push frames. A reconnect needs its own first valid push frame.
Frames decoded across a socket change are rejected; cancellation and revocation
still release pending reads. Camera/session binding, frame freshness, sequence
ordering and the reviewed tracking continuity limits are unchanged.

The one-camera tracked LIVE runtime can select `"source": {"kind": "browser"}`.
The trusted supervisor passes an absolute private file via
`--browser-reader-assignment-file`. The file contains `siteId`, `cameraId`,
`leaseId`, and `readerSecret`. Its IDs must match the runtime manifest and the
issued generation. The runtime requests frames through Backend over HTTPS
(loopback HTTP is available for local integration tests). The supervisor is
responsible for issuing and renewing the grant. A valid grant controls frame
reads. Tracked event authorization still uses the worker generation.

A trusted replacement can use the same browser capture lease with a newly
issued generation. Backend fences the old reader and sets the sequence floor
for the replacement. The local outbox retains every consumed generation and
continues to reject a physical source or another camera claiming that lease.
Historical outbox claims without a source type remain single-use. Begin a new
browser capture when upgrading an active legacy claim. The SQLite claim
migration is atomic and preserves queued events. Older runtimes expect the
previous table shape, so validate a compatible outbox recovery plan before
rolling back binaries. Preserve both outbox copies until pending evidence has
been reconciled.

## Typed regional PPE evidence

The tracked v1.5–v1.7 DTO accepts the existing canonical regional Mask,
full-body Harness and Lanyard Hook shapes referenced from v1.4. Harness/Hook
remain `PRESENT` only; they never assert absence, fit or safe anchorage. The
five-family CAMERA shape and legacy DTOs remain unchanged. Same-part PERSON,
region geometry and unmixed CAMERA/REGION checks still apply.

In an explicitly configured `unified-ppe-15` or composed `yoloe-present-mhh-3`
tracked worker, enabled regional PPE monitoring also carries positive object
evidence (`FULL_BODY_HARNESS` and `LANYARD_HOOK` strictly `PRESENT` only; plus
`MASK: PRESENT` only on `v1.7.0` runtimes without an explicit
`maskSupplementModelProfile`). When a shared host also configures
`maskSupplementModelProfile`, `v1.8.0` cameras keep explicit `MASK`
(`PRESENT`/`MISSING`) owned by the Mask supplement and `v1.7.0` cameras suppress
regional presence `MASK` to prevent cross-camera leakage. It uses the same
unambiguous Person ownership checks as existing PPE. Contradictory Mask evidence
remains unknown. Disabled regions, people outside all regions, non-tracked
pipelines and legacy/native10 profiles without `yoloe-present-mhh-3` retain
their prior behavior. These extra objects do not enter missing-item
confirmation, required-PPE policies, wearing/tie-off conclusions or compliance
claims; they remain in the complete tracked frame for Backend evidence/grouping.

This does not select or qualify a model, enable additional required-PPE policies
or prove eight-family live monitoring. The five-item capability declaration
continues to describe supported required-PPE policies, separate from raw object
and regional positive evidence.

## Explicit sampled LIVE continuity

Live analysis publishes the processed preview before staging tracked evidence.
A single ordered staging task can hold up to four queued observations, limited
further by the configured outbox item limit. It retains frame pixels only for
potential evidence. When this queue fills, processing waits instead of dropping
observations or expanding memory. Staging rechecks the active configuration,
waits for the exact admitted predecessor, and uses the existing durable outbox.
Normal source completion drains the queue. If staging fails, the worker stops
and retains the events already committed to the outbox for retry.

When request-driven tracked confirmation is enabled alongside `sampledContinuity`,
normal fast confirmations stay on the direct post-seal path without spilling into
deferred staging. If Backend confirmation is delayed past the continuity-safe
capture pacing threshold (by elapsed time or ingested source sequence advance),
the worker hands subsequent fresh frames to the same single ordered staging task
without cancelling the in-flight Backend request, keeping consecutive processed
frames within the configured 64-frame / 2000 ms bounds until the finite queue
fills. If a genuine external source stall or sustained Backend outage still
exceeds the finite staging buffer or `predecessorWaitSeconds`, the worker fails
closed, rolls back uncommitted derived state, and preserves durably committed
outbox rows for recovery.

A tracked LIVE camera manifest may opt into `sampledContinuity` with both
`maxSourceSequenceGap` (strict integer 1–64) and `maxCaptureGapMs` (strict
integer 1–2000). Omission preserves strict consecutive-sequence behavior. This
trusted operator setting must agree with the Backend's reviewed tracking head
bounds and profile digest; changing it requires a new reviewed profile and worker
generation, not a worker-supplied authorization decision.

The same bounded policy governs subject segments, Zone/PPE temporal state and
tracked predecessor encoding. Raw capture sequence numbers, frame timestamps,
event IDs and evidence hashes remain unchanged. A continuation references the
exact previous processed sequence and its Backend-admitted subject/event, never
an arbitrary older frame or a raw-storage acknowledgement. Missing admission,
scope/view/session/model changes, ambiguous association and bounds exceeded still
break continuity. This tracks an unambiguous visible subject; it does not identify
a Worker, prove actions during omitted frames, or grant Zone permission. Real
camera stability and duplicate-alert acceptance require a separate runtime check.

## Opt-in empty LIVE read budget

`OpenCvFrameSource` defaults to one native read. An explicitly composed worker may
set `live_read_attempts=3` and `live_read_retry_delay=0.1` to tolerate transient
empty reads on the **same open capture**. Attempts are bounded to 1–5 and delay is
finite in (0, 1] seconds. No network/camera reopen, new session or synthetic frame is
created. Real frames retain their actual capture time and consecutive sequences.
Replay EOF remains immediate; native exceptions and corrupt frames still fail.
Exhaustion returns `None` through the existing worker failure path. Cancellation
propagates, and native reads still drain before release. The retry count/backoff
does not bound the duration of a blocked native read; that existing limitation
requires process-level supervision. No worker opts in automatically, and this is
not evidence of physical-camera, reconnection or production acceptance.

Nguồn chuẩn: `contracts/schemas/v1/technical-observation-event.json` tại commit bất biến ghi trong `contracts/metadata.json` của repository `smartsite`.

Phiên bản event contract đang dùng: **1.0.0**. Schema và golden vectors được vendor nguyên bytes; CI tải đúng source commit và fail nếu có drift.

## Contract foundation đang chạy

Service mặc định ở `127.0.0.1:8000`; trong Compose, các container cùng mạng dùng `http://ai:8000`. Backend consumer hiện là `POST http://backend:3000/api/v1/integrations/ai/events`, xác thực bằng Bearer service token.

- `GET /health/live`: 200, `{"status":"ok","service":"smartsite-ai"}`.
- `GET /health/ready`: 200 sau startup, `{"status":"ready","service":"smartsite-ai","scope":"api","inference_ready":false}`. Ngoài lifecycle trả 503 với `status: "not_ready"`.
- `GET /v1/capabilities`: `api_version: "v1"`, `inference_ready: false`, `capabilities` gồm camera, detector, zone, identity, openai. Mỗi capability có `status: "not_configured"`, `provider` và `reason`. Các ghi chú không chứa secret hoặc model path.

Không dùng API readiness để bật nghiệp vụ PPE/Zone. Headless/multi-camera worker và inference có lifecycle opt-in riêng; không tự mở nguồn hay tải model khi API khởi động. Readiness API không chứng minh worker, camera hoặc chất lượng model đã được nghiệm thu. OpenAPI development mô tả các HTTP endpoint hiện có.

Mọi thay đổi contract phải bắt đầu ở repo `smartsite`, commit schema trước, sau đó vendor bytes và cập nhật source SHA/checksums ở repo này. Không sửa schema vendored trước.

## Opt-in Person tracking admission

### Zone point selection for camera views

The per-camera runtime setting `zoneAnchor` accepts `BOTTOM_CENTER` (the existing
default) or `BOX_CENTER`. The explicit center mode tests the center of the current
Person bounding box against the configured image polygon; it is useful for a
reviewed laptop demo view where the frame clips the lower body. It does not prove
floor contact or Worker identity and does not change Backend access policy.
Entry still requires three consecutive inside observations and exit requires two
outside observations. Track/view/session/continuity resets remain in force.

The selected point is immutable for that pipeline instance. Changing it requires
a reviewed technical profile and fresh generation, preserving old event history.
Only `BOX_CENTER` adds optional `zoneAnchor` metadata to the analyzed preview.
Deploy the canonical Platform parser and matching Web point/help rendering before
enabling the producer; legacy/default preview JSON remains unchanged.

### Person detector and track admission

The headless camera manifest may separately specify `personModelSpec`, an absolute
path to a reviewed local COCO-80 YOLO11 artifact specification. Its full class map,
provider metadata and weight checksum are verified by the explicit Person loader;
the existing PPE artifact loader still rejects that taxonomy.
Both models receive the same source frame through `PersonAnchoredPpeDetector`.
Only the reference model's Person detections are retained; every non-Person PPE
detection from the PPE model is preserved. Non-Person COCO detections are discarded.
Batch metadata uses the adapter's existing two-artifact composition fingerprint.
Both runners share one serialized inference lane and are closed on failure/shutdown.
An opted-in Person model failure never falls back to the PPE model's Person boxes.
Omitting `personModelSpec` keeps the original single-model lifecycle.

Each camera in the runtime manifest may supply `personTracking` with
`newTrackConfidence` (finite number in `(0, 1]`),
`newTrackConfirmationFrames` (integer in `[1, 64]`) and
`associationIouMargin` (finite number in `(0, 1]`). All three fields are required
when the object is present. Unknown fields, booleans and numeric strings are rejected.
Omitting the object preserves existing tracker defaults.

These settings connect the existing Person tracker admission, confirmation and
unambiguous association controls to the headless camera runtime. They do not
change detector/PPE thresholds, Zone geometry, access policy, or Worker identity.
Weak detections cannot start tracks below the selected admission confidence;
new tracks require the selected confirmation window. Ambiguous crossings still
retire unresolved tracks. The settings do not suppress persistent high-confidence
false Person detections or establish detector accuracy. Include selected settings
in the reviewed runtime/profile release and use a new generation when changing them.

## Explicit Camera PPE policy bundle v2

The default legacy event and configuration routes are unchanged. The separately opted-in
`BackendConfigurationClient(policy_v2=True)` reads `configuration-bundle/v2` and requires
its ETag to match the validated immutable bundle hash. `CameraPolicyConfigurationBundle`
preserves the Camera default, Region INHERIT/EXPLICIT/DISABLED policies, geometry and Zone
provenance without changing signed wire content. Schema/example provenance is recorded
separately in `contracts/metadata.json`; CI compares the exact bytes with the immutable
Platform commit, including the existing referenced v1 Region schema.

Consumers must explicitly select `RegionConfigurationStore(allow_policy_v2=True)` and
`CameraConfigurationPoller(require_bundle=True)`. Default stores refuse policy v2. Once v2
is installed, a legacy bundle cannot replace it. Installation retains policy and geometry
as one snapshot. `resolve_ppe_policy` accepts the supplied containing Region IDs; it does
not establish geometric containment, wearing, identity, or a business violation. An empty
selection applies the Camera policy without fabricating a Region.

The poller's existing definitive generation ACK, freshness/expiry, serialized retry,
in-flight snapshot checks and finite replay draining remain in force for v2. Delivery
context source kind remains an explicit caller selection under the existing runtime
boundary; the decoder does not prove a source is live. A receipt confirms configuration
loading, not detection accuracy or authorization. Decoder/storage alone do not activate
a producer. The explicit v2 manifest/worker and tracked v1.7 encoder are described below;
camera/model activation, qualification and service deployment remain separate gates.

## Thiết kế dự kiến

- Backend cấp cấu hình camera/Zone theo phạm vi AI được phép.
- AI quan sát video, tạo ID sự kiện ổn định và tham chiếu bằng chứng.
- Backend xác thực producer, kiểm tra payload và chống trùng khi AI retry.
- Backend quyết định quyền vào theo identity, Zone và thời gian; AI không truy cập trực tiếp database nghiệp vụ.
- Mất quyền truy cập hoặc không định danh được phải có trạng thái riêng.

Client có timeout riêng cho connect/read/write/pool; retry tối đa ba lần chỉ với lỗi transport, 408, 429 và 5xx. 4xx nghiệp vụ không retry. Mọi request dict được Pydantic validate trước khi gửi; acknowledgement phải có status hợp lệ, `alertIds` và cùng `eventId`.

## Local diagnostic camera preview

The authenticated `/ws/realtime` demo endpoint sends `previewVersion: 1` messages containing
the exact inference frame as `imageDataUrl` (JPEG), its detections, and the configured restricted
`zonePolygons`. Each message includes `cameraExternalId`, `sessionId`, decimal-string
`sequenceNumber`, `capturedAt`, and encoded image `width`/`height`. JPEG output is bounded to
1280 pixels per dimension and 1 MiB before Base64 encoding. Normalized boxes and polygons use
the same image coordinate space. Empty detection frames still carry pixels and source identity.

Clients must display the image and its boxes together, bound image decoding, and discard stale
work after disconnect/session changes. A separately playing MP4 cannot be used as the background
for realtime boxes. These transient diagnostic pixels do not replace authenticated retained
evidence or change `TechnicalObservationEvent` v1.0.0. The controlled laptop/Tapo profiles remain
exclusive to the durable worker; shared live-camera preview fan-out is not implemented here.
Model/artifact initialization runs in a background thread after the client connects, so it does
not occupy the API event loop. Cancellation preserves ownership of the loading task and closes
a model that finishes loading after cancellation, including repeated cancellation requests.
Provider construction serializes its process-wide offline guards with a threading lock:
a replacement connection cannot restore download/auto-install defaults while a cancelled
connection's native model loader is still constructing a checkpoint.

Cancelling a YOLO detection waits for its already-started native prediction to finish before
propagating cancellation. This preserves the shared inference lane and prevents single-camera,
multicamera, or preview cleanup from closing the runner while prediction is active. Repeated
cancellation does not abandon that work; a late provider error is consumed while cancellation
remains the caller outcome. This is graceful ownership, not a hard shutdown timeout: a permanently
hung native provider still requires process-level recovery.

## Release

### Explicit tracked Camera/Region PPE producer

The explicit `MaskTrackedObservationEvent` reader validates the vendored v1.8
Camera PPE contract and its original PERSON, scope, and continuity constraints.
The existing runtime still emits v1.5–v1.7. Enabling v1.8 emission requires a
compatible Backend admission/storage path and a qualified Mask model profile.

The multi-camera `smartsite-ai-camera-runtime` manifest has an optional per-camera
`trackedV17` object. This selects policy-bundle v2, tracked event v1.7 and the tracked
part/result endpoints together. Defaults and the existing `partitionedFrameDelivery`
and `generationBoundEventDelivery` profiles remain unchanged. The new option cannot
be combined with either legacy delivery flag.

```json
{
  "trackedV17": {
    "siteId": "00000000-0000-4000-8000-000000000077",
    "profileSha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
    "pendingSeconds": 30,
    "predecessorWaitSeconds": 1,
    "maxPending": 2,
    "maxBytes": 100000
  }
}
```

This is a synthetic fragment, not a deployable or qualified model profile. A real
entry additionally requires `live: true`, private absolute `evidenceDir` and
`generationCredentialFile` paths, the existing source/outbox fields, and a Backend
profile/Camera allowlist that matches the approved producer. The profile digest must
come from release qualification, not be invented to bypass a Backend rejection.
Generation/session claims, installed-bundle identity, ACK freshness and source
cancellation remain enforced. No model, camera or inference starts on import.

A tracked generation is pinned to one immutable bundle/view and producer scope.
Its poller refuses to install or acknowledge a changed bundle, invalidates its
cached delivery context and reports `TrackedScopeTransitionRequired`. The worker
and pipeline also refuse cross-scope continuation, retirement or model/session/
dimension changes. Receipt refresh for the identical bundle remains valid. A
trusted Backend source-transition owner must finish the prior scope and authorize
the replacement source before new settings can be used. Automatic source handoff
for live configuration changes is a separate integration gate still open; do not
reset tracker IDs or re-label old captures to bypass it. A saved policy is not
proof that the stopped worker applied that policy.

The producer applies Camera PPE outside all configured polygons. Inside a polygon,
the issued Region INHERIT/EXPLICIT/DISABLED policy applies; DISABLED does not fall
back to Camera PPE. Temporal confirmation is bound to the Region geometry or Camera
configuration and cannot borrow a streak across those boundaries. Tracked delivery
also requires the candidate's exact session and captured instant; old manually
constructed legacy candidates are not valid tracked confirmations.

Each complete frame's original wire bytes and expected subject references enter
SQLite atomically. A `RAW_STORED` receipt confirms storage only. A continuation can
use the prior frame only after its exact `ADMITTED_TRACKED_FRAME` result is checked.
Unresolved/expired work does not become a predecessor or a successful source drain.
Final-source draining uses the earliest outstanding frame's original stored expiry,
not a fresh lease and not the shorter predecessor-polling timeout.
Evidence keeps the original frame/part identity and JPEG SHA. Empty captured frames
may retain lifecycle data; failed inference is not an empty safe scene.

This tracked worker mode requires LIVE admission. Existing legacy REPLAY handling
is preserved; Backend review-only replay receipts must not be treated as operational
admitted seals or real safety notifications. Backend rollout must coordinate its
explicit v1.7 profile and forward schema fence; a v1.6 runtime cannot be used as a
mixed-version canary against a widened v1.7 schema. Local unit/mock transport proofs
do not qualify a model, physical camera, production rollout or end-to-end alert flow.

AI có version/image riêng. Mỗi release ghi model version, cấu hình có ảnh hưởng, phiên bản contract và Backend đã kiểm thử cùng. Thay model không mặc nhiên đồng nghĩa API thay đổi; cần chạy lại đo chất lượng và ca nghiệm thu.

## Shared capture preview and setup images (explicit runtime opt-in)

`smartsite-ai-camera-runtime --manifest /absolute/private/runtime.json --preview-port 8123`
opts into the media host. Without `--preview-port`, the runtime keeps its previous inference-only
construction. Configure `SMARTSITE_AI_PREVIEW_SERVICE_TOKEN` server-side to match the Backend's
`SMARTSITE_AI_SERVICE_TOKEN`. The token is never a browser credential or a CLI argument.
The host uses `SMARTSITE_AI_HOST` (default127.0.0.1). Its socket is bound before runtime preflight
or model/camera activation, so a port conflict cannot leave a second camera owner running.
On Linux, successive starts of the updated worker can reuse the port during TCP TIME_WAIT.
The first upgrade from a worker that did not enable address reuse can still report
`Preview bind is unavailable`. Confirm the old worker has stopped, let its TCP
connections finish expiring, then retry the new worker on the same port.
A running preview listener still owns the port. For a Docker worker launched as a container,
use `--init --stop-signal SIGINT` so `docker stop` asks the runtime to release its own resources.

Configure the Backend's existing `SMARTSITE_AI_PREVIEW_SOURCES` allowlist for the camera's external
ID and this host's origin. Loopback is appropriate only when reachable from the Backend host;
remote operation still requires reviewed TLS/network routing and secret management. This source
addition does not configure a tunnel, change the website, or deploy either service.

The opt-in assembly gives each StreamWorker a `PreviewFrameQueue()` and one CameraPreviewObserver.
Validated immutable frames enter this single-slot lane before inference sampling. A slow encoder
or viewer cannot steal inference frames, block capture on a consumer, or open another camera.
Source release replaces the preview generation; stopped/failed streams invalidate cached images.
An encoding that completes after invalidation is discarded. Runtime completion/cancellation drains
owned preview encoding after worker/poller cleanup. Previously delivered pixels remain client-held
bytes; the API and Backend recheck freshness for each new response.

The observer-only routes use the server Bearer token and accept exactly one cameraExternalId query:

- `/v1/realtime/video-stream`: existing Backend-compatible9-key CameraMediaFrame NDJSON, at most640px
  per side and180000characters per image data URL. Images contain original session/sequence/capture
  metadata and no detections, Worker identity or business conclusion. The API reserves at most2
  viewers per camera/4per runtime; response lifetime includes stalled ASGI sends and is bounded by
  600seconds plus at most50ms for a final empty body. Browser disconnect releases a viewer slot,
  not the capture owner. When opt-in `metadataVersion=2` is active on a stream, any fresh pending
  `TRACKED_ANALYSIS` or `PRELIMINARY_OBJECT_PREVIEW` slot whose matching raw frame is still
  retained in the bounded recent-encoded ring is flushed as `[media-frame(T), overlay-metadata(T)]`
  before jumping to a newer raw frame; if raw `T` was never emitted on that viewer stream (or was
  evicted), unpaired tracked metadata is suppressed for that viewer without invalidating the shared
  observer slot while known-raw `capturedAt` mismatches still fail closed.
- `/v1/realtime/configuration-image`: the same capture observer provides a fresh image with purpose
  REGION_CONFIGURATION, explicit LIVE/REPLAY source kind and SHA256 of the exact JPEG bytes. It
  does not start the separate capture-only configuration runtime. Manager/Site authorization and
  version/reference persistence remain in the Backend's existing configuration-image flow.

Raw-video encoding is off the event loop, paced at no more than 30 encodes/second by
default, with at most one pending frame. Slow encoding drops superseded frames;
it does not build a playback backlog. This is a ceiling, not a throughput promise:
source capture, browser uplink, network and viewer rendering must also sustain the
cadence. Model inference and analyzed overlays retain their independent cadence;
the raw-video ceiling does not mean 30 new AI results per second.
Browser ingest ACKs recommend 33 ms while retaining their existing v1 fields.
This requires the paired Backend parser and pacing support: older Backend builds
reject ACK intervals below 50 ms. Deploy the compatible Web first, Backend second,
then AI; roll back AI before restoring an older Backend. Do not activate this AI
revision independently against an incompatible Backend.
When no current raw frame is available, the route returns503; a request never activates a camera/model. Raw display pixels
are not retained evidence and are not an AI overlay. The analyzed-frame `/preview/latest` surface is now supplied by the same opt-in host.
Physical camera/browser acceptance, independent detection quality and rollout remain separate gates.
### Exact analyzed-frame overlay

`/v1/realtime/preview/latest?cameraExternalId=...` requires the same server token and camera scope
as the raw stream. It returns the existing `{sourceKind,frame}` response expected by the Backend.
The processing worker offers an immutable packet after detector/frame binding, configuration guards
and temporal processing. One pending packet and one off-loop encoder retain original pixels,
capture time, sequence, observations and confirmed Zone occupancy. They do not borrow a newer raw
frame. Configuration/session/freshness are checked before/after encoding and again on API reads.
When no current analyzed frame is available, the route returns503, including during warmup. Raw preview remains independent.

Snapshot and tracked overlay person detections always include both `HARD_HAT` and
`SAFETY_VEST` in `ppeStatus`. An item outside the active policy is serialized as
`UNKNOWN` after evaluating that policy. This preserves the Backend preview contract
without adding requirements or generating missing-item alerts.

Expanded v2 policies resolve each person's bottom-center location using the same geometry helper
and canonical Camera/Region PPE resolver. Required PPE with no observation remains UNKNOWN;
COMPLIANT requires a nonempty required set with every item observed PRESENT. DISABLED does not
become a safety-compliance conclusion. Track IDs remain local technical tracks. TemporalCONFIRMED
preview is technical evidence status, not a Backend-approved case, Worker identity or Zone permission.
The immutable occupancy snapshot keeps people visibly inside between entry transitions.

With the explicit `unified-ppe-15` model profile, analyzed previews also include the existing
`modelObjects` object-detection-only contract. Its artifact identity and normalized raw boxes are
bound to the exact analyzed frame, including Mask, Harness and Hook classes. Class-ID/name or
frame mismatch makes that preview unavailable. Other model profiles keep their prior payload.
When explicitly combined with the Person detector, the preview retains the composition's artifact
identity and provenance digest; only its COCO class-0 `person` label is rendered as `Person` for
the preview taxonomy. The original detector batch and all other class bindings stay unchanged.
These experimental objects do not create tracks, change wearer PPE status, confirm missing PPE,
or enter durable alert delivery. Model selection alone does not establish accuracy, correct wearing
or safe anchorage; production model acceptance and rollout remain separate.

For explicit offline evaluation of additional PPE without replacing core detections,
`SupplementalPpeDetector(core=legacy5_detector, supplement=unified15_detector)` retains
the original Person/hat/vest objects and adds only canonical classes 5–14. Wrap this
inside `PersonAnchoredPpeDetector(ppe=supplemented, persons=person_detector)` when
using a separate Person model. Both batches must match the same frame and declared
taxonomies; failures propagate and do not silently become compliant or degraded output.
The composition digest binds both artifacts and their versions. It does not load or
admit a model, change a default manifest, or enable new policy families. Mask, Harness
and Hook remain raw object evidence where wearer/policy support is unavailable. When an
opt-in present-only YOLOE object supplement (`yoloe-present-mhh-3`) participates in the
composition, the immutable v1 preview `modelObjects.modelFamily` field remains the legacy
`"yolo11s"` envelope value strictly for Backend/Web wire compatibility; true composed
provenance (including the YOLOE `.pt` SHA-256, pinned `.npy` prompt-embedding SHA-256,
and prompt map) is bound in `modelObjects.artifactId` and `modelObjects.artifactSha256`
rather than `modelFamily`.
Additional inference can change latency and frame cadence: unchanged core objects do
not prove unchanged tracking or alert metrics. Benchmark and qualify before rollout.

A preview sink failure is logged using a fixed safe diagnostic and the sink is retired until restart;
it does not interrupt durable event handling. Preview/API availability does not prove successful
Backend ingestion, persistence, recipient notification or independent model accuracy.

### Explicit single-camera source operator

`python -m smartsite_ai.tools.source_operator --profile ABSOLUTE_PROFILE_PATH --port 62035`
composes the reviewed source-control driver with capture-only setup and generation-bound
inference resume. It binds control HTTP to loopback; an external gateway and Backend host
allowlist remain separate deployment requirements. Importing the module or constructing its
app starts no camera, inference, subprocess or network request.

The profile has schemaVersion `1.0.0`, Site UUID, Camera UUID, cameraExternalId,
absolute hostManifest/captureManifest/runtimeManifest paths, an existing private
stateDirectory, and a distinct previewPort. The manifests must describe the same single
LIVE tracked camera and Site. The capture manifest uses sourceEnv
`SMARTSITE_AI_SOURCE_RUNTIME_SOURCE` and tokenEnv `SMARTSITE_AI_PREVIEW_SERVICE_TOKEN`.
Keep the profile, manifests, encrypted registry and lock directory outside Git.

Server environment requires separate source-control, preview and Backend service tokens,
`SMARTSITE_AI_SOURCE_REGISTRY_KEY` (persistent Fernet key), and
`SMARTSITE_AI_BACKEND_INGESTION_URL`. Never put them in browser settings. Only the selected
source, generation credential and bounded required runtime values reach the owned child;
registry encryption and control credentials do not. Missing/corrupt ownership state is
not repaired by adopting an unknown process. Do not delete the registry or STOP latch to
recover a running camera; reconcile ownership through the existing lifecycle.

Setup explicitly starts the existing model-free capture runtime. Resume verifies the
Backend v2 configuration revision, view and hash before invoking the existing tracked
runtime. Both modes acquire the same resource lease. Readiness requires an authenticated,
fresh image from the expected generation; an open port alone is insufficient. Parent
shutdown stops its owned child on the same event loop. Cooperative stop drains native
cleanup before releasing the resource; uncertainty keeps recovery fail-closed.

This composition does not qualify model accuracy, authorize Zone access, deploy a gateway,
or prove event delivery, R2 evidence, grouped cases or recipient notifications. Those
require an actual authorized Backend/camera release and separate end-to-end acceptance.

## Generation-scoped configuration for assigned physical cameras

A physical tracked camera manifest can opt in with `assignedConfiguration: true`.
Preflight loads the existing private generation credential and binds the v2 policy
client to its camera, the manifest Site, generation ID and stream session. Each GET
and configuration ACK includes `x-worker-site-id`, `x-worker-generation-id`,
`x-worker-stream-session-id` and `x-worker-generation-secret`, alongside the existing
Backend service token. Secrets remain in headers and private runtime files, never URLs.
A different camera or expired credential is rejected locally before transport.

The Backend must support this assigned path before enabling the option. It checks
current generation ownership and the persisted physical source assignment; an AI
credential alone does not enroll or authorize a camera. Browser capture and legacy
manifests keep their existing configuration path. This option adds configuration
transport, not model qualification or end-to-end readiness.

## Draft physical runtime liveness (paired Backend integration pending)

The private host advertises `captureResumeSupported: true` with runtime status.
Upgrade the Backend capability reader first. For an exited capture generation
before a policy is available, prepare-resume accepts `configuration` equal to
`{"mode":"CAPTURE_ONLY"}` only with `expectedRuntimeState` equal to `EXITED`.
The persisted receipt records the new binding for idempotent commit and status.
The child uses the original source and capture command. This receipt cannot
serve as an inference manifest or downgrade a prior inference resume.
Unconfirmed ownership, missing admission, manual stops and stale sessions
remain ineligible. Roll back the host before the Backend.

If a replacement child exits before readiness, the private registry records
`CAPTURE_EXITED` against the replacement generation. A later attempt still
requires a new command, matching host and generation evidence, a fresh EXITED
probe, current source policy and resource admission. A timeout with ambiguous
ownership remains blocked for reconciliation. This internal state is never
returned as a successful activation.

An opt-in physical source operator advertises `runtimeStatusSupported: true`.
The authenticated Backend may POST `/v1/source-control/{siteId}/{cameraExternalId}/runtime-status`
with `expectedRevision` and a `generationBinding` containing `cameraId`,
`workerGenerationId` and `streamSessionId`. The Site operator also requires its
existing `X-SmartSite-Camera-Id` binding. The strict bounded request never carries
a source URL, camera credential or generation secret.

A 200 response contains `schemaVersion: "1.0.0"`, the same `sourceRevision` and
`generationBinding`, and `state`: `RUNNING`, `EXITED`, `STOPPED` or
`RECONCILIATION_REQUIRED`. `EXITED` is possible only for the locally held child
handle whose attributed source and generation/session match the encrypted
RUNNING registry, after a known process exit and without a stop request.
Unknown owners, changed sources, unresolved attribution and explicit stops are
never recoverable exit evidence. This read does not poll readiness, open media,
load a model, reap, start a process, change a registry or issue a generation.
`RUNNING` describes process liveness only; it does not attest fresh video or AI.

Responses always include `resourcesReady`, `resourceReason` and
`admissionConfigured`. Only EXITED probes resources; other states return false,
NOT_CHECKED and the actual configuration flag. Optional reviewed operator setting
`minimumAvailableMemoryBytes` enables host-memory admission. Missing configuration
returns NOT_CONFIGURED; low or unreadable memory returns MEMORY_LOW or
MEMORY_UNAVAILABLE, all with resourcesReady false. READY is true only when the
configured floor is met. There is no universal safe default and no GPU capacity
guarantee. Existing enrolled profiles omit an absent setting byte-for-byte;
changing a configured setting requires explicit operator profile reconciliation.

The automatic consumer must require exact EXITED pins and resourcesReady true,
retain bounded cooldown/start budgets, recheck current Backend authority and
explicit stop intent, and use prepare/renew/commit for a fresh generation.
Automatic prepare adds `expectedRuntimeState: "EXITED"`; under the same activation
lock, a new command rechecks registry attribution, owned exit and resource
admission before changing state. A STOPPED, running, unknown or memory-low child
cannot pass this guard. Existing same-command retries retain idempotency, and
omitting the optional guard preserves previous request fingerprints.

Preview503, missing frames, unreachable status, unsupported capability and
ambiguous responses are not EXITED proof. No automatic Backend caller is enabled
by this producer addition. The 5-second status deadline covers lock waits,
including Site dispatch; bodies keep the existing 12 KB limit. Errors use stable
redacted codes. Existing immutable observation contracts are unchanged. The
source-control additions remain draft until Backend canonical types and paired
consumer tests are reviewed; do not hand-edit vendored contract provenance.

### Physical runtime terminal diagnostics

The private physical-camera `runtime-outcome.json` retains a fixed `reasonCode` for
`ProcessingWorkerSourceError`: `SOURCE_STREAM_ERROR` (ingestion ended in error),
`SOURCE_NO_PROCESSABLE_FRAME` (no frame could be processed), `TRACKED_POLICY_REQUIRED`
(policy/wire mismatch), or `TRACKED_CONTEXT_MISMATCH` (tracked delivery context mismatch).
The latter two do not establish an RTSP/network failure. These diagnostics contain no
exception messages or source URLs and do not alter retries, authorization or model behavior.

### Browser worker failure diagnosis

The private browser launcher enables numeric failure categories for the one-camera
runtime. Inspect the local lifecycle event for the exact camera and generation.
Stream failure codes are 70 (unclassified), 71 (timeout), 72 (authentication),
73 (read), 74 (connection), 75 (frame integrity), 76 (sequence), 77 (end of stream)
and 78 (shutdown timeout). Code 79 means no processable frame, 80 missing tracked
policy, 81 tracked context mismatch, 82 another failure before model load and 83
another failure after model load. Code 1 remains possible before a camera report
exists. Codes do not authorize a restart. The normal CLI and RTSP exit codes
are unchanged. Never collect raw child output to diagnose these failures.

A remote protocol disconnect while fetching a browser frame uses the existing
bounded transient recovery path. Authorization failures and invalid frame data
remain terminal.

### M2 recovery and physical worker renewal

A launch that runs out of memory while building the operator environment has
no child to reclaim. The supervisor closes the pending heartbeat and repeats
memory admission before trying again. A failure after starting a process
requires ownership reconciliation. A failed wait is not evidence of exit.

For a running physical worker the backend sends both
`expectedRuntimeState: RUNNING` and `purpose: LEASE_RENEWAL`. Prepare checks the
current lease, resource threshold and owner. On Windows, a supervised RTSP
analysis child with unchanged configuration can retain its native reader,
capture lock, loopback listener and model. The old runtime drains before the
private pipe acknowledges prepare. Frames between owners are discarded.
Commit validates the configuration again and supplies a new generation and
stream session through the pipe. Only new frames are published. Track state
and event delivery clients are not carried across generations.

The loopback listener waits up to 1.5 seconds for new images during the switch
(up to 16 waiting requests). Configuration images can resume independently of
analysis. Unavailable frames return 503. Existing streaming clients still need
to handle a session boundary. The child releases retained resources if no
commit arrives within 45 seconds. Unsupported sources and changed policies
retain the cooperative stop and restart path. A failed drain must never
authorize two capture owners.

Measure the largest gap between successive capture timestamps while continuously
requesting preview and configuration images. Verify a new generation header,
an unchanged RTSP socket, and advancing frames for each rotation. A loopback
control fixture does not replace an unattended backend soak.

### Assigned live source before AI activation

The configuration-only process for an assigned LIVE camera also publishes
authenticated raw video on the existing video-stream endpoint. The capture
owner validates frame identity and freshness before feeding a latest-only
queue. Up to ten encodes per second are independent of configuration JPEGs.
Clients must treat this as video only until matching analysis arrives. The
source-to-analysis handover still requires a new generation and reconnect.

During active live analysis, a detector-unavailable exception drops the failed
frame. Capture continues while the detector backs off up to four seconds and
tries a newer frame. Invalid detections, permission or policy errors and replay
failures do not use this path. Native process termination still requires host
recovery. No new camera credentials or public endpoints are required.
