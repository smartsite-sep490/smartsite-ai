# SmartSite AI

## Optional two-scale Goggles recovery

`gogglesSupplementModelProfile: "nov26-goggles-two-scale"` reuses the configured
nov26 Goggles checkpoint. The default `nov26-goggles-only` path is unchanged.
When there is no direct eyewear evidence, or multiple detected people include
an uncovered eye region, two sequential
640-square passes place the aspect-preserved source at one quarter and one sixth
of canvas size. Only positive boxes with unique mutual IoU >=0.5 agreement and
at least 90% source-content coverage are projected back once. Confidence is the
lower of the two scores. With multiple people or direct eyewear evidence in the scene, both recovered
centers must belong to the same single uncovered upper-person region and
neither box may overlap direct positive or negative eyewear evidence. This never creates missing-eyewear evidence; normal
person ownership, observability and eye-region guards still apply downstream.

The adapter preserves direct outputs and other PPE classes, binds every pass to
the same source frame/artifact and adds no model instance. It can add two model
passes and resizing work on frames without eyewear evidence; shared-camera
latency/resource qualification is required before activation. A repeatedly
inspected230-input offline screen recovered one close-up case without additional
false boxes in that screen. This is a hypothesis/regression result, not independent
accuracy or real-camera acceptance. Scale agreement can still repeat class errors.

## Terminal camera diagnostics

Terminal source failures retain measured processed/enqueued work counts and an
optional fixed `sourceErrorReason` in the private runtime outcome. The reason
distinguishes EOF, read, connection, timeout and identity/sequence errors without
retaining raw exception text or camera URLs. Unrecognized reasons are omitted.
Counts measure completed processing, not all decoded frames or persisted alerts.

This adds diagnostics only: capture retries, trusted generation renewal, model
loading and camera recovery are unchanged. It does not establish the cause of an
earlier failure whose detailed reason was not recorded.

## Goggles landmark bounds

When optional same-frame eye landmarks are enabled, Goggles and NO-Goggles boxes
must fit within 1.25 times the detected face width as well as height. A box centered
on the eyes can otherwise span the entire head and pass the height-only check.
PPE evidence and guarded tracked/preliminary previews use the same predicate;
rejection abstains rather than inventing missing-PPE evidence.

This is a conservative geometry heuristic, not an accuracy calibration: a narrow
or cropped face estimate can omit valid wide goggles. It does not recover missed
glasses, fix glove class confusion, or enable the optional landmark model. Keep
camera evaluation and explicit model activation separate from this source change.

## Mask box localization

Person-owned Mask and NO-Mask evidence now share a coarse size guard in PPE
association and guarded preview output. Boxes taller than 35 percent of their
owner are omitted as unknown; rejection never creates missing-Mask evidence.
The same rule applies to regional positive Mask observations. Model weights,
class mapping, confidence thresholds and other PPE rules are unchanged.

This bounds the reproduced whole-head/body Mask box on close-up framing. It is
not mouth localization or a detector accuracy result: whole-head boxes on a
full-body owner can pass, and tight face-only framing can omit a valid mask.
Guarded previews apply the same size limit against the frame when no Person is
available; normal-sized detached objects remain raw objects, never wearing
evidence. Other PPE detached-object semantics stay unchanged. Per-class
real-camera acceptance is still required before claiming reliable Mask detection.

## Bounded inference execution

The multi-camera runtime owns one dedicated prediction thread for all composed
YOLO/YOLOE adapters, separate from the default capture/delivery I/O executor.
Configuration validation, inference priority, model thresholds, frame binding and
Backend authorization remain unchanged. Native predictions drain on cancellation
before the runtime closes its models and joins the prediction thread. Standalone
adapter callers retain their existing default-executor behavior.

A local RTX 4060 / Torch 2.14.0+cu126 check used twelve predictions of a synthetic
640x360 frame with one configured core checkpoint and six busy I/O threads.
The previous path used seven prediction threads/cuBLAS handles and reserved
338 MiB CUDA memory; the dedicated path used one handle and reserved 146 MiB.
This narrow reproduction does not establish full-profile throughput, all-model
peak memory, or recovery from host-wide exhaustion. Do not infer GPU capacity
for additional cameras from registration capacity or these measurements.

## Physical-camera registration slots

`enrollmentPreviewPorts` may explicitly configure up to 16 distinct physical-camera
registration ports. Existing registrations keep their ports and state across a
restart; adding capacity never replaces a camera or bypasses a physical-source
lease. An exhausted pool rejects new registrations. Empty and existing two-port
profiles retain their behavior. This is a registration limit, not a promise of
concurrent inference throughput; running cameras still need measured hardware
capacity. Browser-worker capacity is unchanged.

## Updating an enrolled control runtime template

Persisted physical-camera enrollment manifests are immutable at normal startup.
Changing the parent model/runtime template makes startup fail closed with
`Enrolled template changed; operator reconciliation required`; restarting does
not silently upgrade existing children.

After a verified cooperative stop of the control and all its camera readers, an
operator may explicitly reconcile runtime manifests using the reviewed old and
candidate file hashes:

```sh
python -m smartsite_ai.tools.enrolled_runtime_upgrade \
  --profile /private/operator-profile.json \
  --candidate /private/reviewed-runtime.json \
  --expected-parent-sha256 <old-file-sha256> \
  --expected-candidate-sha256 <candidate-file-sha256> \
  --control-port 62046
```

The default is a dry run. Review its runtime-file pins, then repeat with `--apply`.
The command holds the control maintenance lease, control/preview ports and
physical capture leases, rejects unresolved browser owners or changed child
attribution, and backs up affected runtime manifests before replacement. Camera
entries, source registries, generation credentials, outboxes and evidence remain
unchanged. New control processes hold the same maintenance lease from before
application construction through shutdown. Older installed control versions do
not honor that lease: stop and disable their launcher during maintenance.

Restart one control with the reviewed interpreter and resume cameras through the
Backend's normal generation/configuration lifecycle. Do not delete ownership
markers or outboxes to force an upgrade. A hard crash during multi-file replacement
may leave mismatched manifests; keep the backup and reconcile while stopped.
This command does not activate a Backend release, authorize a model, or prove
deployed camera/evidence/notification behavior.

## Optional goggles localization

An already configured PPE runtime can optionally set `eyeLocalizationModelSpec`
to an absolute path to a private YuNet artifact-spec JSON. The field defaults to
absent, preserving existing runtime behavior. The spec declares `modelFamily:
"yunet"`, `device: "cpu"`, an existing local `.onnx` artifact, its SHA-256,
version, source, license and dataset provenance. No model is downloaded or
committed. OpenCV is loaded only when the explicitly enabled runtime opens the
model; install the locked `vision` extra for this path.

The guard uses eye/nose/mouth landmarks from the same frame to reject misplaced
`Goggles` and `NO-Goggles` boxes around the mouth or chin. Both outcomes abstain
rather than invent missing PPE. Landmarks must belong to one unambiguous person;
detached PPE keeps its existing semantics. Missing landmarks or extraction errors
retain the existing coarse spatial guard. This does not improve detector recall,
prove correct wearing, recognize identity, or change Zone permissions.

CPU work runs off the event loop, with at most eight owner crops and a maximum
crop dimension of 320 pixels. The default 25 ms budget stops subsequent crops;
it cannot interrupt a native inference call. Diagnostics separately record lock
wait, compute time and total overruns. Cancellation drains active extraction
before model cleanup.

Default tests use deterministic adapters. Real-model validation is separately
marked `real_model` and requires `SMARTSITE_AI_RUN_REAL_MODEL_TESTS=1`, a pinned
local ONNX and permitted fixture paths. Run the marked test explicitly in the
locked vision environment and record actual latency and artifact provenance.
Dataset and model licensing require their own review; a code license alone does
not establish rights to every training image or a commercial release.

## Bounded upper-body Boots guard

Both `PpePipeline` and guarded preview `modelObjects` apply the same central
`fits_boots_foot_region` check to person-owned `Boots` and `NO-Boots` detections:
a box whose center lies strictly in the owner's upper half (head/chest/upper torso)
abstains to `UNKNOWN` symmetrically for `PRESENT` and `MISSING` without fabricating
`MISSING` or modifying model thresholds. Valid lower-half boxes (standing, seated,
crouched, knee-raised, or bottom-edge full-body feet) and detached objects keep
their existing semantics. This coarse upper-body rejection is not foot-pose
estimation and does not prove that feet are observable on a bottom-clipped webcam
crop; bottom-edge person clipping and Hardhat visibility remain unchanged.

## Staged additional PPE support

The optional `nov26-12` supplement adds Gloves, Boots and Goggles detections while
retaining core Person, Hardhat and Safety Vest detections. It is disabled by
default. In an existing camera-runtime manifest, the opt-in fields are:

```json
{
  "observationSchemaVersion": "1.1.0",
  "supplementModelSpec": "/absolute/private/nov26-artifact-spec.json",
  "supplementModelProfile": "nov26-12",
  "supplementEmitNegatives": false
}
```

This is a fragment, not a complete manifest. The artifact spec must identify an
existing local model, checksum, license, source and exact `nov26-12` class map;
the loader also verifies the provider taxonomy. No implicit model download is
performed. Both supplement fields must be supplied together. Do not combine
this supplement with `experimentalModelProfile`.

Keep `supplementEmitNegatives` false for the current unqualified supplemental
artifact: visible objects alone do not establish missing PPE. In this mode only
core hat/vest families are advertised for policy enforcement. Explicit negative
detections require separate qualification before enabling that option; absence
or an unobservable body part must never become `MISSING`. Supplemental processing
retains tracked-event `1.7.0` and policy-bundle `2.0.0` compatibility for a camera
shared with MF06. Benchmark the extra inference cost before rollout.

Mask producer support is a separate staged opt-in (`trackedV17.wireVersion`
`1.8.0`, `unified-ppe-15`, policy bundle `2.1.0`). Operator resume reads `2.1.0`
only when its validated runtime manifest selects `1.8.0`; existing `1.7.0`
operators retain `2.0.0` and reject the newer policy. Platform PR #414 adds paired
MF06 reader support, but public policy writes still issue `2.0.0`. These source
changes do not activate a Mask model or qualify an operational Mask release.
A composed legacy-core runtime may instead opt into the explicit Mask-only supplement:

```json
{
  "observationSchemaVersion": "1.1.0",
  "supplementModelSpec": "/absolute/private/nov26-artifact-spec.json",
  "supplementModelProfile": "nov26-12",
  "supplementEmitNegatives": true,
  "maskSupplementModelSpec": "/absolute/private/unified15-artifact-spec.json",
  "maskSupplementModelProfile": "unified15-mask-only"
}
```

This fragment retains the existing `legacy-ppe-5` core. The Mask supplement verifies
an exact `unified-ppe-15` artifact taxonomy but forwards only Mask and NO-Mask;
it does not replace the core detector or advertise unified15 core weights. Each
tracked camera separately selects `trackedV17.wireVersion: "1.8.0"` for Mask and
policy bundle `2.1.0`; a `1.7.0` camera retains its five-family policy and `2.0.0`
bundle. A v1.8 camera without a compatible explicit Mask profile is rejected.
Explicit unambiguous NO-Mask can emit `MISSING`; absence, occlusion, contradictory
Mask/NO-Mask and ambiguous ownership remain `UNKNOWN`. This opt-in enables source
support for a practical demo; model accuracy and live runtime acceptance remain
unverified. An optional `yoloe-present-mhh-3` supplement suppresses its duplicate
Mask proposals and retains Harness/Hook positive object evidence only.

An existing two-class Mask checkpoint can instead opt into
`maskSupplementModelProfile: "mask-two-class"`. This profile requires the exact
source labels `0: Mask`, `1: NO-Mask` and remaps them to canonical `11: Mask`,
`12: NO-Mask`; a unified-15 artifact is rejected under this profile and vice versa.
The artifact spec, file SHA256 and actual YOLO11 provider metadata must agree.
The v1.8/v2.1 camera requirements and `UNKNOWN` handling above remain unchanged.
This is source compatibility, not a claim of accuracy or runtime activation.

For a reviewed shared deployment, a capable host may additionally set
`maskTrackingProfileSha256` to the reviewed Mask tracking profile hash while
retaining its v1.7 camera template and existing profile hash. Assigned-camera
preflight reads the authenticated saved policy: v2.0 keeps v1.7 and its original
hash; v2.1 selects v1.8 and the explicit Mask hash. The Backend must configure
that same hash in `profile.additionalProfiles["1.8.0"]` and qualify the expanded
database fence. Physical and browser camera children inherit this opt-in;
users do not select an AI host or edit environment variables per camera.
Selection never changes the parent template, camera policy or authorization.

The Nov26 supplement contains no Mask, Harness or Hook classes.
Harness and Hook object evidence must never imply correct wearing, safe anchorage
or missing-PPE findings. Filtering unsupported families from the immutable v1
preview retains `UNKNOWN` rather than falsely displaying `COMPLIANT`.

An existing `nov26-12` runtime manifest may also opt into a dedicated Goggles-only
specialist by supplying both `gogglesSupplementModelSpec` (an existing local
absolute artifact spec matching `nov26-12`) and
`gogglesSupplementModelProfile: "nov26-goggles-only"`. Both fields default to
absent and are omitted from serialized manifests when unset so existing five-model
templates, provenance hashes and runner lifecycles stay unchanged. When enabled,
the baseline `nov26-12` supplement suppresses `Goggles`/`NO-Goggles` while
retaining verbatim `Gloves`, `NO-Gloves`, `Boots` and `NO-Boots` ownership, and
the specialist forwards only `Goggles` (plus `NO-Goggles` when
`supplementEmitNegatives` is true) without fabricating `MISSING` from absence or
falling back silently after a configured artifact error. This source routing does
not activate any checkpoint, change thresholds, or resolve macro clear-glasses or
black-gloves gaps.

The optional `supplementModelProfile: "gloves-boots-four-class"` replaces the
baseline supplement slot with an artifact whose exact class map is
`0: Gloves, 1: NO-Gloves, 2: Boots, 3: NO-Boots`. It requires the paired
`nov26-goggles-only` specialist above, so replacing this slot cannot silently
remove Goggles support. `supplementEmitNegatives` still controls explicit
negative observations; the core, Mask and present-only Harness/Hook runners are
unchanged. The artifact must pass the existing checksum, license and source
validation. This routing option does not activate a model or establish accuracy;
compare all four classes against the running checkpoint before activation.

SmartSite AI is the independent computer-vision and AI service for the SmartSite construction-site management platform.

The service is responsible for camera ingestion, visual detection, tracking, PPE monitoring, restricted-zone monitoring, identity experiments, evidence generation, and supplementary OpenAI analysis. It does **not** own construction-site business authorization.

Before contributing or using a coding assistant, read [AGENTS.md](AGENTS.md) for the mandatory AI architecture, model, privacy, testing, Git, and code-quality rules, then follow [CONTRIBUTING.md](CONTRIBUTING.md) for the team workflow.

## Responsibilities

SmartSite AI is intended to provide:

- RTSP camera ingestion;
- person and PPE detection;
- multi-frame tracking;
- restricted-zone entry detection;
- optional identity-candidate generation;
- evidence generation;
- technical detection events;
- supplementary OpenAI evidence analysis.

The service does not independently decide whether a worker is allowed into a Site, whether a worker has permission for a Zone, whether an alert is an official violation, whether an Incident should be closed, or whether an identity prediction is sufficient for business action. Those decisions remain under the SmartSite backend and authorized human operators.

## Architecture

```text
IP Camera / RTSP
       |
       v
Camera Ingestion
       |
       v
Person / PPE Detection
       |
       +------> PPE Pipeline (MF05)
       |
       v
Tracking
       |
       +------> Restricted-Zone Pipeline (MF06)
       |                    |
       |                    v
       |              Identity Candidate
       |              InsightFace / ArcFace
       |
       v
Evidence Builder
       |
       +------> OpenAI Evidence Analysis
       |
       v
AI Detection Event
       |
       v
SmartSite Backend
       |
       +-- business validation
       +-- Zone authorization
       +-- deduplication
       +-- Safety Alert
       +-- Incident workflow
```

## Technology Direction

| Responsibility | Technology |
| --- | --- |
| API | Python, FastAPI |
| Detection | YOLO11s baseline |
| Tracking | Deterministic IoU tracker at the provider-neutral pipeline boundary |
| PPE monitoring | Trained PPE detection weights |
| Zone monitoring | Tracking + configured geometry |
| Identity experiment | InsightFace / ArcFace |
| Evidence analysis | OpenAI API |
| Business authorization | SmartSite Backend |
| Business database | Neon PostgreSQL through Backend |

YOLO11s is the selected implementation baseline for MF05/MF06. RF-DETR Nano/Small and YOLO26s remain optional benchmark challengers; they do not block the first implementation. Roboflow Workflows and NVIDIA DeepStream have been researched but are not part of the initial implementation baseline.

## Design Principles

### Detection is not a business conclusion

A model prediction is supporting evidence. Safety Officers remain responsible for verification where required.

### Track ID is not Worker ID

A tracker identifier represents an object across frames. It is not a worker identity.

### Unknown identity is valid

When identity confidence is insufficient, the system keeps the person unidentified. It must not fabricate or infer identity from clothing, prior attendance, or camera presence.

### Identity and authorization are separate

For MF06:

```text
Person detected
      |
      v
Identity candidate
      |
      v
SmartSite Backend
      |
      v
Zone permission evaluation
      |
      v
Allowed / Denied / Unavailable
```

The AI service does not own Site/Zone authorization rules.

## Current Status

**Current phase: FastAPI and technical MF05/MF06 pipeline foundation.**

Implemented:

- FastAPI application factory;
- validated environment configuration;
- strict, versioned MF05/MF06 observation models and vendored JSON Schema provenance;
- RFC 8785 compatible hashing with cross-runtime safe-integer guards;
- authenticated Backend ingestion client with bounded retries and strict response validation;
- authenticated, bounded camera-configuration polling with strong ETag/304 support and stale-snapshot fail-closed behavior;
- an explicit one-camera headless worker that connects ingestion, verified YOLO11 inference, tracking, MF05/MF06 pipelines, and Backend delivery without a browser session;
- a crash-tolerant SQLite observation outbox with canonical payload conflict detection, retry scheduling, terminal 4xx classification, and Backend idempotency compatibility;
- camera ingestion worker foundation (typed `FrameEnvelope`, `FrameSource` protocol boundary, `BoundedFrameQueue` with drop-stale backpressure, bounded exponential backoff with jitter and cancellation, `FakeFrameSource` for deterministic testing, and URL credential sanitization);
- optional OpenCV video source for local video files, camera indexes, and RTSP URLs, plus a worker smoke-test command;
- verified local model-artifact metadata, a lazy Ultralytics YOLO runner, and normalized `DetectionBatch` output;
- local annotated-video validation with an optional MF05/MF06 UI timeline export;
- deterministic IoU person tracking with stream/session-scoped track IDs;
- PPE-to-person association with explicit `PRESENT`/`MISSING` evidence; boxes fitting multiple
  current person tracks remain unknown, including competitors outside the observation region.
  Ambiguous items cannot use the legacy absence fallback; independent clear items still emit.
  Camera-scoped HARD_HAT can pause once for an omitted item on an active track within a one-second window from first to final evidence. Three explicit missing observations are still required by default. Conflicting evidence, person loss or configuration changes break the run.
  Other unknown evidence, including a processed frame without the person, interrupts pending
  confirmation and consecutive clearing evidence but does not clear an already
  confirmed missing episode or establish Worker identity;
- configured polygon restricted-zone transition detection with geometry-version handling;
- MF05/MF06 orchestration into the locked technical observation event, with synthetic fixtures and behavior tests;
- liveness endpoint;
- readiness endpoint;
- capability endpoint;
- production documentation disabling;
- automated tests;
- Python package build;
- Docker image;
- non-root runtime;
- GitHub Actions CI.

Not yet implemented:

- live RTSP hardware/network validation;
- production/container GPU deployment and 1–3 camera end-to-end capacity validation;
- PPE model weights;
- production tracker/model calibration and evaluation on representative site data;
- InsightFace integration;
- dynamic camera discovery;
- an operational retention/pruning policy for delivered outbox rows;
- Safety Alert list/detail/review APIs and Web integration;
- exact processed-frame synchronization for live Web overlays;
- OpenAI adapter;
- benchmark results.

The API explicitly reports `inference_ready: false` until a configured worker has a verified local
artifact, active camera source, and tested runtime; the local video command does not change API
readiness.

## Requirements

Face recognition dependencies use the optional `identity` profile:
`uv sync --frozen --extra identity`. Core, `vision`, and `cuda126` installations do not
require InsightFace/ONNX Runtime or a native InsightFace build. On Windows, building the
pinned InsightFace source requires Microsoft C++ Build Tools; install the identity profile
only on the face-service host with those prerequisites. The Docker builder explicitly
installs this profile with its existing compiler toolchain. This changes installation scope,
not face verification thresholds or model approval. Identity remains unavailable unless its
existing opt-in model/key configuration is supplied; missing SDK/model failures stay closed.

### Guided enrollment quality (demo policy v1)

Authenticated verification JSON can include `enrollmentTarget: "front" | "left" | "right"`
with `templates: []`. This is a quality-only operation, never identity matching or permission.
It returns `UNKNOWN` + `FACE_QUALITY_ACCEPTED` on success, `QUALITY_FAILED` with a safe reason
on rejection, or `AI_UNAVAILABLE`. Enrollment independently rechecks all three ordered poses
and checks embedding consistency before encrypting the template.

Versioned demo checks: one detected face, detector confidence >=0.70, face dimensions >=160px,
width/frame ratio >=0.18 and <=0.75, height/frame <=0.90, horizontal/vertical center offsets
<=0.22/0.25, grayscale mean 45..215, face-crop Laplacian variance >=45, eye distance >=20px,
head roll <=18 degrees. Nose displacement projected onto the eye axis, normalized by eye
distance, is within +/-0.10 for front, +0.12..+0.50 for the user's left, -0.50..-0.12 for right.
Raw frames are unmirrored; only Web previews are mirrored. These are tunable, uncalibrated
heuristics, not yaw-angle measurements, anti-spoofing or production biometric validation.
Calibrate on permitted real-camera captures before making accuracy claims.

- Python **3.12.x**
- uv **0.11.6**

Install the configured Python version and dependencies:

```sh
uv python install 3.12.13
uv sync --frozen
```

Run the service:

```sh
uv run --frozen smartsite-ai
```

### Video source smoke test

The video files used for local validation must stay outside Git. Install the
optional vision dependencies, then pass an absolute path from Downloads:

```powershell
uv sync --frozen --extra vision
uv run --frozen --extra vision python -m smartsite_ai.ingestion.video_smoke `
  "$env:USERPROFILE\Downloads\hazard_restricted_zone_test.mp4" `
  --stream-id hazard-demo --camera-external-id hazard-demo --max-frames 120

uv run --frozen --extra vision python -m smartsite_ai.ingestion.video_smoke `
  "$env:USERPROFILE\Downloads\morteza_ppe_test_video.mp4" `
  --stream-id ppe-demo --camera-external-id ppe-demo --max-frames 120
```

The command validates OpenCV open/decode, BGR24 frame envelope creation, EOF,
worker queue delivery, and cleanup. It does not run YOLO inference or claim PPE
or zone accuracy.

### Headless MF05/MF06 worker

`smartsite-ai-camera-worker` runs one configured video, laptop camera, or RTSP stream without an
open Web page. It fetches the Backend-owned region snapshot before loading the model or opening the
source, polls with ETag, applies newer geometry at a frame boundary, and writes every deliverable
event to a local SQLite outbox before sending it. A crash after Backend acceptance but before the
local acknowledgement safely resends the same event ID; the Backend's ingestion idempotency avoids
duplicating the business event.

The Backend must already contain the camera and active regions, and the camera UUID must be present
in its `AI_CONFIGURATION_CAMERA_IDS` allowlist. The AI process uses the same server-side service
credential for configuration and event ingestion:

```powershell
$env:SMARTSITE_AI_BACKEND_INGESTION_URL = 'http://127.0.0.1:3000'
$env:SMARTSITE_AI_BACKEND_SERVICE_TOKEN = '<local-service-token>'

uv sync --frozen --extra cuda126
uv run --frozen --extra cuda126 smartsite-ai-camera-worker `
  --source 'C:\SmartSiteData\recordings\ppe-demo.mp4' `
  --stream-id 'site-gate-01' `
  --camera-id '<backend-camera-uuid>' `
  --camera-external-id 'CAM-GATE-01' `
  --ppe-region-id '<active-ppe-region-uuid>' `
  --model-spec 'C:\SmartSiteData\config\yolo11s-ppe-artifact.json' `
  --outbox 'C:\SmartSiteData\runtime\smartsite-ai-outbox.sqlite3' `
  --target-fps 10
```

For a laptop webcam, use `--source 0 --live`. For credentialed RTSP, set
`SMARTSITE_AI_WORKER_SOURCE` and omit `--source`, then add `--live`; never commit camera credentials
or put them in command history. A finite video exits after EOF. Exit code `0` means the run ended
with no pending or terminal outbox entries; exit code `2` means events remain pending or a
non-retryable Backend response requires operator review.

### Multi-camera runtime

Before starting a worker on another machine, check its reviewed manifest with
the same private environment and CPU or GPU model configuration it will use:

```sh
smartsite-ai-camera-runtime --manifest /absolute/private/runtime.json --check
```

This fetches and validates the assigned camera configuration from Backend and
loads and warms the pinned model on a synthetic image. Exit code `0` means
these checks passed. The output reports `configuration_checked` for each camera.
The check does not open a camera, start preview, claim a worker generation, or
write to the outbox. Check camera connectivity and live delivery by starting
the worker with the reviewed configuration and without `--check`.

`smartsite-ai-camera-runtime` supervises one to three cameras declared in a strict manifest. It
loads one verified YOLO11s artifact and closes that runner once. Each camera keeps its own region
store, configuration poller, tracker, PPE temporal gate, outbox, and optional evidence directory.
Ultralytics inference is serialized: `UltralyticsYoloRunner.concurrent_inference_safe` is false, so
one `predict` runs at a time. A failed stream is recorded and does not stop a camera that is still
healthy. Credentialed RTSP belongs in an environment reference such as
`SMARTSITE_AI_CAMERA_YARD_02_SOURCE`; the manifest stores the variable name, not the URL.

Exit `0` means every camera finished with no pending or terminal outbox rows. Exit `2` means every
camera finished and at least one outbox still needs operator review. Exit `1` means a camera failed
during preflight or while running, including a camera left `not_started` after an earlier preflight
failure. The manifest shape is `examples/camera-runtime-manifest.example.json`.

```powershell
uv run --frozen --extra cuda126 smartsite-ai-camera-runtime `
  --manifest 'C:\SmartSiteData\config\camera-runtime.json'
```

### MF05 camera continuity during detector outages

Video and setup snapshots run on a dedicated single encoder per camera.
The latest-frame queue fences source changes. A slow optional overlay lookup
shares a 25 ms budget with the other overlay lookups for that iteration.
A frame from a retired session cannot refresh the current setup snapshot.

For a synthetic RTSP check, use a disposable vision environment with PyAV,
numpy and OpenCV installed. Run `python scripts/rtsp_preview_soak.py 120`
and `python scripts/rtsp_preview_soak.py --stall`. The script binds to
loopback and generates H.264 locally. It never reads camera credentials.
With two sources, require first images within 5 seconds, gaps at most 2
seconds, advancing sequence numbers, bounded drops in the unconsumed AI
queue and a matching setup snapshot. The stall check requires a new session.
Use `python scripts/rtsp_preview_soak.py --isolation` to interrupt one
source while two other cameras keep sending frames. The test rejects a stale
session reappearing after expiry and requires an updated setup image on the
replacement session. It measures JPEG delivery with no inference consumer.

The dedicated `smartsite-ai-camera-runtime` command applies a 500 ms analysis
budget and a 32 KiB FFmpeg probe size when all sources are live RTSP and at
least two share a process. OpenCV can serialize camera opens. The preset
prefers TCP and preserves fallback. Single cameras, mixed sources, embedded
callers, check mode and explicit FFmpeg options keep their probe settings.
For streams that need longer probing, set `SMARTSITE_AI_FAST_RTSP_PROBE=0`
for the dedicated command. This also enables a baseline run of the soak.

On OpenCV builds with FFmpeg timeout support, live RTSP opens request a
5 s timeout and reads request 3 s. Ignore decoded frames arriving after
the read budget, including buffered frames returned by a stalled source.
An empty read can retry within the budget. Reopening starts a new session.
Camera I/O uses one serial executor per live source and drains in-flight
native work before releasing the capture. These limits do not guarantee
an end-to-end recovery time on every decoder or network.

### Source probe

`smartsite-ai-source-probe` checks one video or camera source before the runtime opens a model.
Pass the environment variable name, never the URI. The variable name must match
`SMARTSITE_AI_[A-Z0-9_]{1,80}`. `--max-frames` is 1..300 and `--timeout-seconds` is 1..120.
A successful run prints one JSON line with `status`, `framesRead`, `width`, `height`, and
`elapsedMs`. Failures print `error`, `code`, and an allowlisted `message`. Exit `0` is success,
`1` is a closed failure, and `130` is interruption. The installed command supervises the read in
a child process. The child inherits the environment and its command receives only the variable
name and numeric bounds. The parent waits for `--timeout-seconds` plus 1 second of startup
allowance. If the child is still alive, the parent terminates it, kills it when terminate does
not finish, and waits until that process has exited. A normal worker exit closes the capture.
Forced timeout or Ctrl-C ends the worker process so the operating system reclaims it; that path
does not gracefully release the capture. The parent repeats the child's stdout only when it is
exactly one allowlisted JSON object, and it never prints the child's stderr. A real OpenCV
source needs the `vision` extra; this command does not load a model or claim that a camera is
healthy beyond the frames it decoded.

```powershell
$env:SMARTSITE_AI_CAMERA_TAPO_SOURCE = '<rtsp-url>'
uv run --frozen --extra vision smartsite-ai-source-probe `
  --source-env SMARTSITE_AI_CAMERA_TAPO_SOURCE `
  --max-frames 30 `
  --timeout-seconds 15
```

Vision import and configuration smoke. This checks that the runner is not marked thread-safe and
that the example manifest parses. It does not download weights, open a camera, or measure GPU
capacity:

```powershell
uv sync --frozen --extra vision
uv run --frozen --extra vision python -c "from pathlib import Path; from smartsite_ai.inference.ultralytics_runner import UltralyticsYoloRunner; from smartsite_ai.runtime.manifest import load_manifest_bytes; assert UltralyticsYoloRunner.concurrent_inference_safe is False; manifest = load_manifest_bytes(Path('examples/camera-runtime-manifest.example.json').read_bytes()); assert len(manifest.cameras) == 2 and manifest.cameras[1].source.kind == 'env'"
```

This slice provides durable technical event production. It does not yet provide the Safety Alert
review screen or frame-perfect browser streaming.

Default development address: `http://127.0.0.1:8000`.

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /health/live` | HTTP process liveness |
| `GET /health/ready` | FastAPI lifecycle readiness |
| `GET /v1/capabilities` | Runtime AI capability status |
| `GET /docs` | Development Swagger UI |
| `GET /openapi.json` | Development OpenAPI schema |

Documentation endpoints are disabled in production.

## Configuration

Environment variables use the `SMARTSITE_AI_` prefix.

| Variable | Default | Description |
| --- | --- | --- |
| `SMARTSITE_AI_ENVIRONMENT` | `development` | Runtime environment |
| `SMARTSITE_AI_HOST` | `127.0.0.1` | API bind address |
| `SMARTSITE_AI_PORT` | `8000` | API port |
| `SMARTSITE_AI_LOG_LEVEL` | `info` | Logging level |
| `SMARTSITE_AI_BACKEND_INGESTION_URL` | unset | Backend origin or exact AI ingestion endpoint |
| `SMARTSITE_AI_BACKEND_SERVICE_TOKEN` | unset | Bearer credential for Backend ingestion |
| `SMARTSITE_AI_WORKER_SOURCE` | unset | Secret worker video/camera/RTSP source; CLI `--source` overrides it |
| `SMARTSITE_AI_REALTIME_DEVICE` | `auto` | `auto`, `cpu`, `cuda`, or a CUDA index such as `cuda:0` |

Invalid configuration prevents worker startup. The ingestion clients fail closed when their URL or
token is absent, while the FastAPI health/capability foundation can run without a camera worker.
Camera sources and verified local model artifact paths are supported by the explicit headless worker;
OpenAI credentials are not yet an implemented runtime capability.

## Vision Dependencies

Vision dependencies are isolated from the core API environment.

```sh
uv sync --frozen --extra vision
```

On an NVIDIA deployment compatible with CUDA 12.6 wheels, install the pinned GPU profile instead:

```sh
uv sync --frozen --extra cuda126
uv run --frozen --extra cuda126 python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

`SMARTSITE_AI_REALTIME_DEVICE=auto` selects `cuda:0` only when this runtime reports CUDA as
available. An explicit unavailable CUDA device fails worker initialization rather than silently
falling back to CPU. The CUDA extra changes only the local/deployment environment; API imports and
startup still do not initialize a model or GPU.

The optional vision group currently pins Ultralytics and Supervision. YOLO11s selects the detector architecture/size, not a validated PPE checkpoint. GPU support must be validated against the selected PyTorch, CUDA, hardware, and trained weights before it is treated as a supported runtime. Ultralytics artifacts are AGPL-3.0 by default; a proprietary or commercial deployment must complete a license review before release.

## Local PPE reference-video validation

The annotated-video command provides a local, explicit validation path. It does not download a
model or video, and it requires an existing local model, exact SHA-256, HTTPS source URL, declared
license, and JSON class map. Acquire and verify the two smoke-only reference inputs as described in
[models/README.md](models/README.md), then install the optional dependencies and run:

```powershell
uv sync --frozen --extra vision
uv run --frozen smartsite-ai-detect-video --input recordings/ppe-reference.mp4 --model models/ppe-yolov8-reference.pt --model-artifact-id ansarimajid-construction-ppe-yolov8-reference --model-version 8139436e91aecb109362e13cacfea44a16e08358 --model-family yolov8 --model-sha256 5c981fd81432236cd6c88fa336697370f110383a62cc967f7759debf3c2b147e --class-map .cache/ppe-yolov8-reference.class-map.json --output runs/ppe-reference.annotated.mp4 --metadata-output runs/ppe-reference.run.json --model-source-url https://raw.githubusercontent.com/Ansarimajid/Construction-PPE-Detection/8139436e91aecb109362e13cacfea44a16e08358/Model/ppe.pt --model-license 'MIT (repository declaration; checkpoint terms unverified)' --confidence-threshold 0.25 --iou-threshold 0.45 --image-size 640 640 --device cpu
```

The command writes an annotated MP4 to `runs/ppe-reference.annotated.mp4` and atomic run metadata
to `runs/ppe-reference.run.json`. Both paths are ignored and must remain local. A successful local
run proves only that this checkpoint, class map, local clip, and runtime completed the bounded
video command. It does not establish the checkpoint's training-data provenance, license,
accuracy, PPE-policy validity, production suitability, YOLO11s performance, or GPU support. Run
with a GPU device only after `torch.cuda.is_available()` is true in the installed vision
environment, and record the resulting hardware/runtime evidence separately.

This YOLOv8 command is a **smoke reference only**. It proves that the local video, provider, and
annotation path can run; it is not the selected production model and its output must not be reported
as YOLO11s evaluation evidence.

## Reviewed tracking-continuity diagnostics

This local tool counts continuity failures in an **already matched, reviewed ledger**. It does
not run a detector or tracker, perform bounding-box matching, resolve Workers, or calculate
IDF1/HOTA. The output always identifies its scope as `MATCHED_LEDGER_DIAGNOSTICS`.

```powershell
uv run --frozen python -m smartsite_ai.tools.evaluate_tracking_continuity `
  --input examples/tracking-continuity-ledger.example.json
```

The synthetic crossing example produces two `identitySwitches` and two `trackSubjectChanges`.
These are fixture results, not evidence of model accuracy. For real inputs, record review metadata
and source rights, then associate anonymized ground-truth people with predicted tracks per frame.
Use a null predicted track for an explicitly unmatched person. Omitted frames are not inferred
misses. Frame indices refer to the source clip across session restarts; each file describes one
inference run per camera/clip. Overlapping sessions and conflicting frame associations are rejected.

`identitySwitches` counts changes of matched track for a ground-truth person within a session.
`trackSubjectChanges` counts one track changing ground-truth people. `fragmentsAfterMiss` requires
matched/missed/matched observations; `sessionBoundaryContinuations` describes ground-truth matches
across session boundaries, without proving online recovery. Counts use sampled ledger rows; no
unseen frames, accuracy denominator, false-alert rate, or cross-camera identity is invented.

The loader rejects unknown properties, duplicate JSON keys, invalid types, non-UTC review times,
link/reparse paths, files over 4 MiB, and more than 20,000 rows. Review/source metadata are recorded
attestations, not automated certification. Real recordings and review ledgers remain outside Git.
Full tracker selection still requires independently annotated media, boxes/occlusion review,
held-out splits, and integrated PPE/event measurements.

## Reviewed frame-level Person count metrics

`evaluation.person_count_metrics.compute_person_count_metrics` is a pure diagnostic for
caller-supplied `PersonCountSample` rows (`frameId`, `predictedCount`, `groundTruthCount`,
`reviewStatus`). Only `REVIEWED` rows with an explicit non-negative integer ground-truth count
are scored. `UNREVIEWED` and `EXCLUDED` rows require null truth and appear in separate coverage
lists. Missing annotations are never inferred to mean an empty frame. Duplicate frame IDs fail.

The report records MAE, RMSE, signed error, exact-count fraction, over/under-count frame totals,
and sums over reviewed frames only. No reviewed rows produce undefined metrics with a reason,
not a perfect score. Frame totals are not unique Workers or whole-site headcounts. A correct count
can still contain wrongly localized boxes; detection, association, tracking and event metrics
must be assessed separately. `REVIEWED` is a caller assertion, not proof of human adjudication.
The report always has `is_model_acceptance=false`; it does not change the existing accuracy gate,
promote a checkpoint, or automatically mark vendor labels as reviewed. Real annotations and
provenance stay outside Git. The existing evaluation CLI does not yet ingest these count rows.

## Official YOLO11s PPE evaluation gate

The selected gate evaluates a locally fine-tuned **official Ultralytics YOLO11s detector** against
versioned, representative PPE data. The command never downloads weights or datasets. Keep model
weights, dataset media, labels, episode indexes, provider data configuration, annotated evidence,
and run outputs outside Git. Commit only non-secret example contracts and reviewed aggregate
results when the team explicitly decides they belong in the repository.

Copy [examples/yolo11s-ppe-artifact.example.json](examples/yolo11s-ppe-artifact.example.json) to a
local ignored path and replace every placeholder. `artifactPath` must be an absolute path to the
fine-tuned `.pt` file, `sha256` must be the checksum of that exact file, and the public source URL
and license must describe the actual artifact. The example uses a Windows absolute path because the
artifact contract rejects relative paths; it does not refer to a bundled or downloadable model.

An evaluation run requires all of these existing local inputs:

- a dataset manifest plus the selected split index and referenced images/labels;
- the verified YOLO11s artifact specification;
- a ground-truth episode index for candidate-level alert scoring;
- a camera-region configuration and the UUID of its PPE region;
- a provider data configuration used for independent provider validation.

Create a new report directory name for every run. The CLI rejects an existing report directory so a
previous result cannot be silently overwritten.

The evaluation CLI starts a temporary Ultralytics runtime sandbox before importing the provider.
Ultralytics settings, Matplotlib/provider caches, temporary files, and local fallback fonts stay in
that sandbox; offline mode is enabled and auto-install is disabled. Independent provider validation
also writes run output only to a unique temporary workspace. Both locations are removed on success
and failure. The provider YAML must declare an absolute dataset root and resolve its selected,
training, and validation image directories inside one bounded, local, non-symlink dataset root.
Validation snapshots pre-existing `*.cache` files, removes only caches created by that invocation,
and discards the result if cleanup or the integrity of a pre-existing cache cannot be verified.

```powershell
uv sync --frozen --extra vision
uv run --frozen --extra vision smartsite-ai-evaluate `
  --dataset-manifest C:\SmartSite\local-data\ppe-evaluation-manifest.json `
  --artifact-spec C:\SmartSite\local-config\yolo11s-ppe-artifact.json `
  --episodes-index C:\SmartSite\local-data\indexes\test-episodes.jsonl `
  --region-configuration C:\SmartSite\local-config\ppe-evaluation-regions.json `
  --ppe-region-id f81d4fae-7dec-11d0-a765-00a0c91e6bf6 `
  --provider-data-config C:\SmartSite\local-data\data.yaml `
  --split test `
  --match-iou 0.50 `
  --report-dir C:\SmartSite\local-runs\yolo11s-ppe-test-2026-09-24 `
  --annotated
```

The gate must produce predictions, detection accuracy, candidate/episode metrics, and a summary from
the same verified artifact and dataset split. Annotated media is optional evidence and is generated
outside the timed evaluation path. Until a real fine-tuned artifact and the required local inputs
have completed this gate, SmartSite must describe YOLO11s as the selected architecture and training
target, not as a validated PPE checkpoint.

### Frame-level Person count evaluation (FR-86)

The same evaluation run also counts raw canonical `Person` detections in each frame. PPE
boxes and tracker histories do not contribute to this count. This is visible-person frame
counting, not unique Worker headcount or cross-camera identity.

To measure count errors, add `--person-count-review-index <local-review.json>` to the command
above. The optional local JSON file has this structure (all identifiers and hashes below are
illustrative and must be replaced with the actual evaluated inputs):

```json
{
  "schemaVersion": "1.0.0",
  "datasetAggregateSha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "split": "test",
  "frames": [
    {
      "frameId": "clip-1:120",
      "mediaSha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
      "reviewScope": "FULL_FRAME_PERSON_COUNT",
      "reviewStatus": "REVIEWED",
      "groundTruthCount": 3,
      "reviewedBy": "reviewer-reference",
      "reviewedAtUtc": "2026-10-02T00:00:00Z"
    }
  ]
}
```

Each review binds to the dataset aggregate hash, split, frame ID and original media hash.
Duplicate/unknown frames, mismatched hashes, non-integer or negative counts, missing reviewer
metadata and invalid UTC review times are rejected before provider validation or frame inference.
The bounded index permits at most 100,000 records and 16 MiB of UTF-8 JSON; unknown properties
and duplicate JSON keys are rejected. To explicitly exclude an ambiguous frame, use
`reviewStatus: "EXCLUDED"`, omit `groundTruthCount` (or set it to null), and provide a non-blank
`reason` together with the same review scope and reviewer metadata.

`candidate.report.json` includes `personCountSamples`, `personCountMetrics` and the exact loaded
index's `personCountReviewIndexSha256`. The summary reports MAE, RMSE, signed bias and review
coverage. Frames omitted from the index, or all frames when no index is supplied, remain
`UNREVIEWED`. They cannot supply ground truth from model predictions or existing annotations.
Excluded and unreviewed frames do not contribute to the metric denominator. With no reviewed
frames, errors and exact-match fraction are null, rather than a misleading zero-error result.

Review metadata is a caller assertion, not proof of human review or dataset/model approval.
Do not generate human-reviewed counts with AI or substitute a second model's predictions for
ground truth. Count diagnostics do not alter the existing five-class detection gate; a completed
run or a good count score cannot establish localization, PPE association, tracking, Worker
identity or full model acceptance. Keep real review files and media outside Git.

### Local YOLO11s PPE fine-tuning

Before fine-tuning, prepare the pinned local Roboflow **Construction Site Safety v27** YOLO export
with `smartsite-ai-prepare-ppe-dataset`. The command performs no network access and never mutates
the downloaded export. It validates the export's Roboflow metadata against the reviewed project
and version, requires exactly 2,603 train, 114 validation, and 82 test image/label pairs, decodes
every bounded image, validates every normalized YOLO row, and remaps only these five classes:

```text
source 5 Person          -> 0 Person
source 0 Hardhat         -> 1 Hardhat
source 2 NO-Hardhat      -> 2 NO-Hardhat
source 7 Safety Vest     -> 3 Safety Vest
source 4 NO-Safety Vest  -> 4 NO-Safety Vest
```

`Mask`, `NO-Mask`, `Safety Cone`, `machinery`, and `vehicle` annotations are counted and removed.
The metadata inside an export is self-declared and does not by itself authenticate its publisher.
Download version 27 from the linked official project page, then run `--inspect-only`. Review and
retain the printed SHA-256 locally; it pins the exact downloaded bytes. Preparation requires that
value and publishes a new directory only after validation succeeds. The result contains canonical
`data.yaml` plus `preparation.manifest.json` with every file hash, class/split counts, license,
attribution, and input/output aggregate hashes. Keep both source and prepared datasets outside Git
and retain attribution to
Roboflow Universe Projects with the [version 27 dataset page](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety/dataset/27)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The provider page and archive README currently advertise 2,801 images, while the reviewed
YOLOv11 ZIP downloaded on 2026-09-25 contains 2,799 image/label pairs: 2,603 train, 114 validation,
and 82 test. The preparation gate uses the files actually present in that reviewed artifact. If a
later provider export changes these counts, treat it as a new source artifact and review it instead
of weakening the validation to make it pass. The reviewed ZIP checksum, extracted-content
aggregate, and actual split counts are recorded in
[`provenance/construction-site-safety-v27-yolov11.json`](provenance/construction-site-safety-v27-yolov11.json).
The generated `data.yaml` pins the absolute prepared-dataset root because Ultralytics resolves a
relative `path` through its machine-level dataset setting. Move the prepared dataset only by
running preparation again into the new destination so its manifest and data configuration remain
consistent.

```powershell
uv run --frozen smartsite-ai-prepare-ppe-dataset `
  --input-dir C:\SmartSite\local-data\construction-site-safety-27 `
  --inspect-only

uv run --frozen smartsite-ai-prepare-ppe-dataset `
  --input-dir C:\SmartSite\local-data\construction-site-safety-27 `
  --expected-source-aggregate <64-lowercase-hex-from-inspection> `
  --output-dir C:\SmartSite\local-data\smartsite-ppe-5class
```

Use the prepared directory's `data.yaml` as the training input below. Do not delete class names in
the provider YAML manually: the numeric IDs in every label file must be remapped as this command
does.

`smartsite-ai-train-ppe` fine-tunes an explicit local **official Ultralytics YOLO11s** base
checkpoint. It does not download weights or datasets. Keep the base checkpoint, dataset, labels,
training runs, and resulting weights in ignored local directories. The launcher requires absolute
paths, rejects an existing final run directory, resolves `auto` to an available CUDA device or CPU,
pins deterministic training, disables Ultralytics AMP so its safety check cannot download an
unreviewed auxiliary model, uses in-process data loading to avoid unstable Windows worker
subprocesses, and writes `training.manifest.json` atomically only after a non-empty
`weights/best.pt` exists. The manifest records the command, normalized configuration, requested
and resolved device, exact `data.yaml` and base-checkpoint SHA-256 values, runtime/GPU facts, Git
SHA and dirty state, verified prepared-dataset aggregate, and fine-tuned checkpoint SHA-256. It
recomputes every prepared file before and after provider execution; a changed, missing, extra,
linked, or unmanifested file fails the run. A failed or interrupted run has no `COMPLETE` manifest.

Training also rejects identical image bytes across `train/images`, `val/images` and
`test/images`, and Roboflow `.rf.` variants sharing an original-image filename across
those splits. This check uses the byte-verified inventory before provider loading and
again before/after training. Same-split duplicates do not trigger this cross-split gate.
Frame names following `<source>_<mp4|mov|avi|mkv|webm>-<frame>_jpg` (optionally
followed by `.rf.` variants) are also grouped by the case-insensitive video-source
filename. Different frames from that source crossing splits are rejected. This is a
conservative provenance signal; resolve filename collisions through reviewed source
metadata and a new prepared export rather than bypassing the train gate.
It does not detect all similar images or prove scene/video/site independence; annotation,
source-group and held-out evaluation review remain required. Historical artifact/evaluation
inspection keeps byte-integrity checks without retroactively rewriting old provenance.

The input `data.yaml` must reference existing local `train`, `val`, and `test` inputs and already
use this exact class ID map:

```text
0 Person
1 Hardhat
2 NO-Hardhat
3 Safety Vest
4 NO-Safety Vest
```

The recommended source research dataset currently exports more classes. **Deleting extra entries
from `names` is invalid** because existing label IDs would then describe different objects. Prepare
and review a canonical five-class dataset by filtering/remapping both the labels and the class map
before using this launcher. Dataset acquisition, license review, and label transformation are
deliberately outside this command. [The example data configuration](examples/yolo11s-ppe-data.example.yaml)
shows only the required final shape.

After placing an official `yolo11s.pt` checkpoint and the prepared dataset outside Git, create a
new run name and execute:

```powershell
uv sync --frozen --extra cuda126
New-Item -ItemType Directory -Force C:\SmartSite\local-runs | Out-Null
uv run --frozen --extra cuda126 smartsite-ai-train-ppe `
  --data C:\SmartSite\local-data\ppe\data.yaml `
  --base-weights C:\SmartSite\local-models\yolo11s.pt `
  --output-root C:\SmartSite\local-runs `
  --name yolo11s-ppe-2026-09-25 `
  --epochs 100 `
  --imgsz 640 `
  --batch 16 `
  --patience 30 `
  --seed 42 `
  --device cuda:0
```

Use `--device cpu` on a machine without supported CUDA. Training time and feasible batch size vary
by GPU and available VRAM; the RTX 4060 is a local validation target, not a runtime requirement.
After training, create the ignored artifact specification using the exact `best.pt` checksum from
the manifest, then run the evaluation gate above on the held-out test split. A completed training
manifest proves reproducibility of the run inputs and artifact identity; it does not by itself
prove PPE accuracy or production readiness.

Build the evaluation inputs from the verified prepared dataset instead of manually translating
YOLO labels. The converter re-verifies every prepared byte, requires the canonical five-class map,
copies media into a new self-contained local directory, converts normalized YOLO boxes into strict
evaluation annotations, and atomically publishes loader-validated train, validation, and test
JSONL indexes. `conversion.manifest.json` links the resulting evaluation aggregate to the exact
prepared-dataset aggregate and preparation manifest. Keep the output outside Git or under an
ignored path such as `.cache/`.

```powershell
uv run --frozen smartsite-ai-build-evaluation-dataset `
  --data C:\SmartSiteData\smartsite-ppe-5class-v27\data.yaml `
  --output-dir C:\SmartSiteData\smartsite-ppe-evaluation-v27 `
  --dataset-id construction-site-safety `
  --dataset-version 27-smartsite-5class-v1
```

The source dataset contains independent annotated images. It does not contain reviewed person
track identities or temporal missing-PPE episodes, so the converter does not invent an episode
index. Candidate-level alert scoring still requires a separately reviewed video episode JSONL via
`--episodes-index`; use the converted held-out images for detection metrics and provider validation.

### Reviewed video corpus for event-level PPE metrics

Build temporal evaluation inputs only from videos and labels that a person has reviewed. Copy
[`examples/ppe-video-corpus-source.example.json`](examples/ppe-video-corpus-source.example.json),
[`examples/ppe-video-reviewed-frames.example.jsonl`](examples/ppe-video-reviewed-frames.example.jsonl),
and [`examples/ppe-video-episodes.example.jsonl`](examples/ppe-video-episodes.example.jsonl) to an
ignored local directory, then replace every example value. Frame labels use stable
`personInstanceId` values throughout a clip and connect every PPE object to that frame's Person
annotation with `relatedPersonAnnotationId`. `observablePpeItems` records which body-area evidence
was actually reviewable; absence of a PPE box is not a missing-PPE label.
The official video dataset loader also rejects repeated Person identities within one frame,
PPE labels outside their owner's `observablePpeItems`, and both positive and negative labels for
the same person and PPE item in one frame. Integer and string identities remain distinct;
identities may continue across frames. These checks do not change legacy image-only label rules.

The builder runs no model inference and makes no network request. It verifies source hashes,
probes actual video dimensions/frame count/duration, decodes each selected frame to verify its
timestamp, and enforces the reviewed `maxFrameGapSeconds` cadence (at most one second). It rejects
orphan, conflicting, or duplicate-person relationships and requires every reviewed negative-PPE
frame to belong to exactly one non-overlapping ground-truth episode with no positive-PPE evidence
inside that interval. It copies the reviewed videos and labels into a new atomic, self-contained
evaluation directory and loads the result through the official dataset and episode loaders before
publishing `COMPLETE`.

```powershell
uv sync --frozen --extra vision
uv run --frozen --extra vision smartsite-ai-build-video-evaluation-corpus `
  --source-manifest C:\SmartSiteData\ppe-video-labels\source.json `
  --output-dir C:\SmartSiteData\ppe-video-evaluation-v1
```

The generated `corpus.manifest.json` records input hashes, reviewer metadata, evaluated camera
seconds, and rate-gate eligibility. The official false-candidate-rate gate requires at least 1,800
reviewed camera-seconds. A smaller corpus remains useful for smoke evaluation but is explicitly
marked ineligible. Tool validation proves structural consistency and traceability; it does not
replace a second-person review of the visual labels. Pass the generated
`evaluation.manifest.json` and `indexes/test-episodes.jsonl` to `smartsite-ai-evaluate`.

Candidate scoring uses the offline attribution policy
`gt-primary-duplicate-fallback-subject-segments-v2`. Person boxes first receive deterministic
one-to-one GT matches using `matchIoU`; an extra track overlapping an already matched subject
retains that subject for duplicate/fragmentation scoring. Unmatched tracks remain false candidates.
Ties are scoring conventions, not evidence of physical identity. When a track's attributed subject
changes, becomes unmatched, or disappears, its next contiguous visit gets a separate temporal-gate
namespace. Pending evidence, confirmation, and cooldown cannot transfer between visits; each new
visit must satisfy the unchanged confirmation settings. Omitted PPE for a still-visible, unchanged
subject keeps the existing gate semantics: reset pending streaks without clearing confirmed state.

The candidate JSON records `attributionPolicy` and the complete `predictedEpisodes` ledger,
including original track/session IDs and segment start/confirmation/end times. The accuracy report
records the policy in `metricDefinitions`. These GT-conditioned candidates are offline diagnostics;
they are **not raw runtime alert counts**, Worker identification, cross-camera correlation, or
proof that a matched GT episode's entire duration was covered. Keep the policy version with any
comparison; older unversioned results use different attribution semantics. Runtime tracking,
Backend grouping, and the technical-event contract are unchanged.

### DRAFT temporal PPE review package

Use the verified YOLO11s detector to reduce the first pass of manual video labeling. This command
samples and decodes real local frames at a cadence no greater than one second, resets provisional
tracking at every clip boundary, and exports original JPEGs, clearly marked overlay JPEGs, and a
strict `proposals.jsonl` worklist. It runs in the offline Ultralytics sandbox and never treats a
missing detection as proof that PPE is missing.

```powershell
uv run --frozen --extra cuda126 smartsite-ai-prepare-video-review `
  --input C:\SmartSiteData\review-source\ppe-shift-a.mp4 `
  --artifact-spec C:\SmartSiteData\runtime\yolo11s-ppe-artifact.json `
  --output-dir C:\SmartSiteData\review-packages\ppe-shift-a-draft `
  --cadence-seconds 0.5
```

The output directory must be new and either outside the repository or ignored by Git. Every
manifest and proposal row is permanently marked `DRAFT`; provisional track IDs are clip-local and
are not worker identities. The package deliberately omits reviewer identity, review time,
ground-truth annotations, and PPE episodes, so it cannot be passed to the official reviewed-corpus
builder. A person must correct the boxes, identities, PPE labels, and temporal episodes in a
separate review step before `smartsite-ai-build-video-evaluation-corpus` can accept the data. The
manifest records the clean Git commit and exact before/after hashes of the artifact spec,
checkpoint, and every source video. Failure or interruption removes the staged package.
The hidden `.smartsite-publication-owner` file is internal ownership metadata used only to make
interruption cleanup safe; it is not an annotation, review result, or ground-truth record.

### Shared-runner multistream benchmark

Measure the verified local YOLO11s detector with one shared, serialized model runner and one to
three concurrent local video replays. The command performs no rendering, output-video writing,
Backend calls, or network requests. Its JSON is a report-only baseline: `COMPLETE` means the run
finished and its provenance is intact; it does not mean a performance threshold passed.

```powershell
uv sync --frozen --extra cuda126
uv run --frozen --extra cuda126 smartsite-ai-benchmark-multistream `
  --input C:\SmartSiteData\benchmark\ppe.mp4 `
  --artifact-spec C:\SmartSiteData\runtime\artifact.json `
  --output C:\SmartSiteData\benchmark\yolo11s-multistream.json `
  --stream-counts 1 2 3 `
  --warmup-seconds 10 `
  --measurement-seconds 60 `
  --target-fps 10
```

Run the command from a clean Git commit; a dirty or unavailable repository is rejected so a
`COMPLETE` report always identifies the exact implementation. One input is replayed as independent
logical streams and is marked `syntheticConcurrentReplay: true` for the two- and three-stream
scenarios. Supply three distinct `--input` values to benchmark three different videos. The report
records processed/dropped frames, effective FPS, p50/p95/p99 decode-and-pack, queue, full detector,
pipeline and scheduled-replay-to-detection
latency, sampled RSS/CPU, synchronized Torch allocator VRAM, NVIDIA driver and hardware/runtime
versions, Git commit, and exact input/artifact/checkpoint hashes. A frame completed after the fixed
measurement window is counted as dropped instead of inflating throughput, and skipped schedules
also advance the replay source. The report records the actual execution time separately when a
slow inference drains beyond the measurement window. It deliberately does not claim
physical-camera-to-alert latency or total process VRAM outside the Torch allocator.

After a training run reaches `COMPLETE`, generate the artifact spec from its manifest. The command
verifies `weights/best.pt`, its exact path, size and SHA-256, the prepared dataset aggregate, and the
canonical class map. It requires an explicit public HTTPS artifact URL and an explicitly confirmed
license review; it does not upload the checkpoint or test the URL over the network. Use `--device
cpu` when evaluating on a CPU host; the default `trained` value reuses the resolved device recorded
by training.

```powershell
uv run --frozen smartsite-ai-build-artifact-spec `
  --training-manifest C:\SmartSiteData\runs\yolo11s-ppe-run\training.manifest.json `
  --output C:\SmartSiteData\local-config\yolo11s-ppe-artifact.json `
  --artifact-id smartsite-yolo11s-ppe `
  --source-url https://github.com/smartsite-sep490/model-releases/releases/download/v1/best.pt `
  --license AGPL-3.0-only `
  --license-reviewed
```

### Local MF05/MF06 UI test export

The local command can pass normalized YOLO batches through the technical MF05/MF06 pipeline and
write a timeline file consumed by the web UI. It stays local, does not call the Backend, and does
not decide an authorized/unauthorized result. The output paths below are ignored by Git.

```powershell
uv run --frozen --extra vision smartsite-ai-detect-video --input ..\smartsite\apps\web\public\assets\morteza_ppe_test_video.mp4 --camera-external-id ppe-demo --model models\ppe-yolov8-reference.pt --model-artifact-id ansarimajid-construction-ppe-yolov8-reference --model-version 8139436e91aecb109362e13cacfea44a16e08358 --model-family yolov8 --model-sha256 5c981fd81432236cd6c88fa336697370f110383a62cc967f7759debf3c2b147e --class-map .cache\ppe-yolov8-reference.class-map.json --output runs\ppe-ui.annotated.mp4 --metadata-output runs\ppe-ui.run.json --ui-timeline-output ..\smartsite\apps\web\public\assets\ppe-ai.timeline.json --region-configuration examples\ppe-ui-region-configuration.example.json --ppe-region-id f81d4fae-7dec-11d0-a765-00a0c91e6bf6 --model-source-url https://raw.githubusercontent.com/Ansarimajid/Construction-PPE-Detection/8139436e91aecb109362e13cacfea44a16e08358/Model/ppe.pt --model-license 'MIT (repository declaration; checkpoint terms unverified)' --device cpu

uv run --frozen --extra vision smartsite-ai-detect-video --input ..\smartsite\apps\web\public\assets\hazard_restricted_zone_test.mp4 --camera-external-id zone-demo --model models\ppe-yolov8-reference.pt --model-artifact-id ansarimajid-construction-ppe-yolov8-reference --model-version 8139436e91aecb109362e13cacfea44a16e08358 --model-family yolov8 --model-sha256 5c981fd81432236cd6c88fa336697370f110383a62cc967f7759debf3c2b147e --class-map .cache\ppe-yolov8-reference.class-map.json --output runs\zone-ui.annotated.mp4 --metadata-output runs\zone-ui.run.json --ui-timeline-output ..\smartsite\apps\web\public\assets\zone-ai.timeline.json --region-configuration examples\zone-ui-region-configuration.example.json --ppe-region-id f81d4fae-7dec-11d0-a765-00a0c91e6bf6 --model-source-url https://raw.githubusercontent.com/Ansarimajid/Construction-PPE-Detection/8139436e91aecb109362e13cacfea44a16e08358/Model/ppe.pt --model-license 'MIT (repository declaration; checkpoint terms unverified)' --device cpu
```

## Testing

Run the validation suite:

```sh
uv lock --check
uv sync --frozen
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv run --frozen pytest
uv build
```

Tests must not depend on paid external API calls, production credentials, live cameras, or model downloads.

## Docker

For the explicit YOLO camera worker image, operator configuration and shared-Backend
limits, see [edge worker container](docs/edge-worker-container.md). The API image
below remains separate and does not include vision inference.

Build and run:

```sh
docker build -t smartsite-ai:dev .
docker run --rm --name smartsite-ai -p 127.0.0.1:8000:8000 smartsite-ai:dev
```

The runtime image installs core runtime dependencies plus the explicit identity profile, runs as a non-root user, excludes datasets/model artifacts/environment secrets, and exposes a health check. It does not include the YOLO vision/GPU profiles or download face models at application startup.

## MF05 — PPE Monitoring

```text
RTSP Frame
   -> Person / PPE Detection
   -> Tracking
   -> PPE Observation / Missing-PPE Signal
   -> Evidence
   -> Detection Event
   -> SmartSite Backend
   -> Safety Alert
   -> Safety Officer Verification
```

The initial PPE scope focuses on missing safety helmets and high-visibility vests. Exact model classes and weights must be validated against representative project data. Required-PPE business policy and violation determination belong to the SmartSite Backend.

## MF06 — Restricted-Zone Monitoring

```text
RTSP Frame
   -> Person Detection
   -> Tracking
   -> Configured Zone Entry
   -> Identity Candidate
   -> SmartSite Backend
   -> Zone Permission Evaluation
```

For zones prohibited to everyone, identity may not be required to generate a detection. For zones controlled by individual permission, identity and authorization remain separate. If identity or authorization cannot be resolved, the event remains unverified rather than becoming a false definitive conclusion.

## OpenAI Integration

OpenAI is a supplementary evidence-analysis capability. Its role includes assisting with visible-evidence description, PPE observations, Safety Officer review, and incident context.

OpenAI does not replace detection, tracking, worker identity, Zone authorization, or human verification. Original detections and evidence remain preserved even when OpenAI analysis is unavailable or disagrees.

## Model and Artifact Management

Model artifacts and datasets should not be committed directly to Git. Traceable model metadata should include model family/version, weights checksum, training/evaluation dataset versions, input resolution, confidence thresholds, benchmark hardware, and benchmark date.

See [models/README.md](models/README.md).

## Performance Validation

### Read-only dataset split audit

Before a training/evaluation run, prepare a local metadata manifest and audit declared
source groups and candidate similarity links:

```sh
uv run --frozen python -m smartsite_ai.tools.audit_dataset_splits \
  --manifest /absolute/path/split-input.json \
  --output /absolute/path/new-split-report.json
```

```json
{
  "schemaVersion": "1.0.0",
  "samples": [
    {"sampleId": "train/a.jpg", "split": "train", "sha256": "<64 lowercase hex>", "sourceGroupId": "dataset-v1:scene-a"},
    {"sampleId": "test/b.jpg", "split": "test", "sha256": "<64 lowercase hex>", "sourceGroupId": null}
  ],
  "links": [
    {"leftSampleId": "train/a.jpg", "rightSampleId": "test/b.jpg", "reason": "visual-similarity-candidate"}
  ]
}
```

Use unique, unpadded sample IDs and globally namespaced source/video/scene groups.
Replace the illustrative hash placeholders with hashes verified from the source files.
The CLI reads metadata only: it does **not** verify image bytes, approve annotations,
infer source groups, move samples, train a model, or integrate automatically with training.
Filename-derived original-image groups may catch augmentation leakage but cannot prove
independence between videos/sites. Unknown source groups remain `null`.

Equal declared hashes or source groups crossing splits produce `BLOCKED_KNOWN_OVERLAP`.
Similarity links, including transitive chains, stay candidates (`REVIEW_REQUIRED`),
never confirmed duplicates. Otherwise missing groups produce `INCOMPLETE_SOURCE_GROUPS`.
Exit codes are 2 for those findings, 1 for invalid input/I/O, and 0 for
`NO_KNOWN_OVERLAP`. Status priority follows that order; inspect all report sections.
Missing splits are reported separately. Even exit 0 always has `datasetAccepted: false`
and `fileBytesVerified: false`; it is not an independent-holdout or model acceptance gate.

Input is bounded to 32 MiB, 100,000 samples and 250,000 links. Duplicate JSON keys,
unknown fields and invalid references are rejected. Paths must be absolute and contain
no symlinks/junctions. The output parent must exist; a report is published only to a
new path without replacing an existing or concurrent writer's file. Keep manifests,
reports, image/label data and personal review decisions outside Git.

The current prototype target is an NVIDIA RTX 4060 with approximately 1–3 camera streams.

No FPS, latency, throughput, or accuracy claim is considered guaranteed until benchmarked using representative SmartSite footage. See [docs/feasibility.md](docs/feasibility.md).

## Backend Integration

### Database-backed face templates

The opt-in face demo no longer stores templates in a local file. Enrollment returns a Fernet-encrypted
template over the authenticated service endpoint; the Backend persists it in PostgreSQL together
with an explicit account/worker link. The AI runtime retains the encryption key, not DB credentials.
`SMARTSITE_AI_IDENTITY_TEMPLATE_STORE_PATH` is no longer used.

On a multicore demo host, set `SMARTSITE_AI_IDENTITY_FAST_CPU=true` for the
Face process before startup to reduce the time between live identity samples.
This enables ONNX Runtime graph optimization and three intra-op threads with
idle spinning disabled. Both modes keep sequential execution, the same two
models, image geometry and match thresholds. Compare local memory use and
match latency under camera load before enabling it. Set the flag to false and
restart Face to return to the default single-thread, low-memory configuration.
The flag does not enable enrollment, grant access or extend live name expiry.

The existing verification endpoint also accepts authenticated JSON containing `jpegBase64` and
`templates` (`profileReferenceHash`, `encryptedTemplate`). The Backend selects active, site-scoped
account profiles from PostgreSQL. AI decrypts them transiently and returns only technical match
evidence. Corruption, wrong keys, incompatible dimensions and ambiguous matches fail closed.
JPEG requests remain supported for quality assessment, with no database candidates.

Deploy with the paired Backend account-template migration. Legacy local profiles require explicit
account linking and reenrollment; old files are preserved. Configure the same
`SMARTSITE_AI_IDENTITY_TEMPLATE_ENCRYPTION_KEY` and compatible model on every AI instance. Startup
still does not load or download a model; missing model files return unavailable during inference.

Integration notes live in [docs/integration.md](docs/integration.md).

The AI service emits technical detection evidence through `POST /api/v1/integrations/ai/events`. The client validates both request and acknowledgement contracts, retries only transport/408/429/5xx failures, and checks that the returned `eventId` matches the submitted event. The SmartSite backend is responsible for validating events, enforcing business rules, resolving access permission, deduplicating detections, creating Safety Alerts, and maintaining Incident lifecycle.

## Security and Privacy

### Experimental source connection tests

Run `python -m smartsite_ai.tools.run_source_control --manifest <operator-file>`
with `SMARTSITE_AI_SOURCE_CONTROL_TOKEN` supplied server-side. The opt-in service
binds loopback port 62035 and does not start inference. A trusted TLS gateway is
required for remote use. The manifest defines `host_id`, `label`, `scopes`
(Site/camera external ID pairs), `webcams` (opaque ID to index), `videos` (opaque
ID to approved absolute file), `networks` (permitted literal-IP RTSP CIDRs), and
optional `active_sources` (existing camera owner, source, and trusted preview
origin). A Site wildcard camera scope delegates selection to the authenticated
Backend. Declare every capture owner; a matching test reuses its fresh preview
and refuses another camera's device rather than opening a duplicate reader.

Authenticated capabilities and bounded tests are exposed at
`/v1/source-control/{siteId}/{cameraExternalId}/capabilities` and `/probe`.
RTSP credentials are separate fields; browser file paths, embedded credentials,
DNS targets and destinations outside the configured policy are rejected. A test
returns a short-lived JPEG and LIVE/REPLAY label. Disconnect/timeout cancels and
reaps its decode child. It does not save a source, issue a generation, start AI,
or create a business alert. The stock command is test-only (`applySupported=false`).
An explicit operator composition may attach `SourceActivator`, an encrypted
single-writer `SourceRegistry`, and `SourceProcessDriver` with fixed reviewed
commands/environment. Tests issue short-lived scope-bound receipts; Backend
prepare stops the prior owner before issuing a fresh generation and commit starts
the new process. Uncertain STOPPING/STARTING states require operator reconciliation;
they are not silently replayed as running. Host restart does not adopt unknown
processes. Source/generation secrets stay in encrypted state and filtered child
environment, never browser responses or command arguments. The configured runtime
must expose a fresh session-matching preview and wait for new geometry/PPE before
inference. Replay activation and browser ingestion remain unavailable.
For a shared processor accepting user-configured camera addresses, an operator
may set `"rtsp_address_policy": "UNICAST"` in the private host manifest once.
This admits literal IPv4/IPv6 Internet addresses, RFC1918 LANs, IPv6 ULA and
shared-address VPN networks without maintaining one CIDR entry per camera.
Existing manifests default to `APPROVED_NETWORKS` and keep their `networks`
allowlist. UNICAST still rejects loopback, link-local/metadata, multicast,
unspecified, reserved/documentation, IPv4-mapped and transition IPv6 addresses,
and known cloud platform endpoints. An exact `local_relay_endpoints` pin is
still required for any loopback relay. Authentication, camera/Site scope,
separate credentials and scope-bound probe receipts remain mandatory.
Do not enable this on an unrestricted server network: the processor's egress
rules must isolate camera networks from sensitive services. This mode does not
discover an IP, bypass router isolation/NAT, establish a VPN or verify a stream.
After DHCP changes, use the camera's current device-information IP. An off-site
private camera requires an approved route/VPN or a processor at that site.

Native RTSP redirects/SDP egress still require external network enforcement and
real-device validation; the URL allowlist alone is not a production egress fence.

The canonical multi-camera command has an optional **resume-only POSIX child profile**:

```sh
python -m smartsite_ai.tools.run_camera_runtime \
  --manifest /private/reviewed-camera-runtime.json \
  --source-control-profile /private/reviewed-source-host.json \
  --expected-camera-id 00000000-0000-4000-8000-000000000077
```

This fixed operator command consumes `SMARTSITE_AI_SOURCE_RUNTIME_SOURCE`,
`SMARTSITE_AI_SOURCE_RUNTIME_GENERATION`, and the required
`SMARTSITE_AI_SOURCE_RUNTIME_EXPECTED_CONFIGURATION` from the trusted driver.
It requires exactly one tracked LIVE camera, the matching configured Site/camera
scope, and a webcam/RTSP source allowed by the host policy. It atomically publishes
the fresh credential only to the existing private `generationCredentialFile` in
the reviewed runtime manifest. Source selection changes in memory; model, outbox,
evidence paths and the manifest on disk remain fixed. The fetched bundle and new
camera/generation/session must match before loading a model or opening capture.
Source/generation environment values without this explicit profile are rejected.

Windows profile execution fails closed: secure DACL-preserving credential creation
and replacement require a separate implementation and validation. POSIX atomic
publication tests are skipped on Windows. This profile does not bootstrap a known
process owner, provide camera preview/reference authoring, implement source
replacement, or qualify hardware. The stock source-control host remains test-only;
the local Windows operator wrapper is a separate composition, not proof of canonical
Windows support or production deployment.

Gate presence mode (`gatePresenceSession`, 64 hex characters scoped by Backend) cannot carry templates or enrollment targets. It returns only technical presence reasons, never identities/authorization. Two stable observations trigger a new-face signal; the same face suppresses duplicate gate verification. Confirmed absence (2 seconds) permits reentry. Continuity embeddings stay in bounded transient RAM (128 sessions, 30-second idle expiry), with no DB/file writes. Similarity thresholds 0.55 (same/stable) and 0.45 (definitely different) are demo heuristics, not calibrated person-change accuracy or liveness.

AI and biometric data must be treated as sensitive. Important principles include secrets outside source control, least-privilege service authentication, encrypted transport, controlled evidence access, explicit biometric retention rules, auditability, and no identity assignment below the approved confidence policy.

## Related Repository

Main application platform: [smartsite-sep490/smartsite](https://github.com/smartsite-sep490/smartsite).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development and review conventions.

## PPE confirmation in analyzed previews

Analyzed camera previews retain the temporal gate's confirmed PPE items for the
current track and source session until explicit clearing or the existing scope/
expiry reset. A preview does not revert to pending merely because no new delivery
candidate is emitted on that frame. This presentation state does not emit another
event or replace Backend review and authorization.

## PPE configuration and model capability

Runtime preflight checks configured PPE families against the selected observation
profile before opening capture or loading a model. The default legacy profile
supports Hardhat and Safety Vest; an explicit expanded profile is needed for
Gloves, Boots or Goggles. Subsequent bundle updates use the same capability bound.
An unsupported requirement is rejected without replacing the last accepted
configuration or acknowledging the new one. Disabled PPE policies can still be
used for Zone-only monitoring.

This check establishes taxonomy compatibility only. It does not qualify model
accuracy, prove that PPE is worn correctly, or infer missing PPE from absence.

## Academic Context

SmartSite AI is developed as part of the SmartSite SEP490 capstone project. The service is currently a prototype and engineering platform; it must not be interpreted as a certified safety system or as a replacement for qualified safety personnel.


### Opt-in Site Camera enrollment on the source operator

An operator profile can add `"enrollmentPreviewPorts": [62037, 62038]` to the existing
`smartsite_ai.tools.source_operator` command. Omit this field to retain exact single-Camera
operation. The template HostManifest must explicitly include `["<template-site-uuid>", "*"]`.
The pool admits at most two additional Cameras alongside the existing template Camera;
these are operator-chosen private loopback preview ports, not advertised camera capacity.
All enrolled captures conservatively share the template's physical-resource UUID/lock
directory. Two Camera bindings therefore cannot open that resource concurrently.

The trusted Backend supplies one server-only `X-SmartSite-Camera-Id` UUID header on
source-control calls, after applying its user role and exact Site/Camera/host checks.
The existing exact template Camera still accepts legacy calls without the header.
Missing/malformed/duplicate headers, external-ID/UUID rebinding and other Sites fail
closed. Capability reads validate this binding and advertise the template without
reserving a slot, writing files or starting capture. The first valid mutating probe
reserves a private binding; allocation does not establish that a probe or activation
succeeded. Source selection still uses the configured device/video/network policy,
and existing receipt-bound prepare/commit and generation renewal remain required.

The optional operator profile field `browserWorkerGenerationMaxLifetimeSeconds`
defaults to 300 seconds and accepts integers from 300 through 28800. Set it to
28800 only for a reviewed Backend paired with browser session generations. The
Backend still caps each generation at the owning login session expiry; the AI
host rejects deadlines beyond its configured budget. Stopped-generation
tombstones use the same budget so a delayed start cannot resurrect a stopped
owner. This setting is browser-only and is not copied into physical-camera
operator profiles. Capture/reader leases and revocation checks remain unchanged.

Derived capture/runtime/operator manifests live under
`stateDirectory/enrolled/<cameraUUID>/`. They inherit the reviewed model and source
policy and use distinct outbox/evidence/state paths; HTTP accepts no manifest path,
command, model or preview port. Dynamic physical tracked manifests select
`assignedConfiguration: true`; their accepted-configuration fetch and ACK use the
issued generation credentials. Capture-only setup frames also use the existing
generation-bound source adapter, preserving the issued session with expiry and
underlying-source continuity checks. The inherited legacy `ppeRegionId` is not a
new Region: tracked v2 processing resolves the accepted Backend policy/geometry.

Already-bound, currently owned Cameras can be observed through the source gateway's
existing `/v1/realtime/configuration-image`, `/video-stream` and `/preview/latest`
paths with `cameraExternalId`. These reads use the private preview service token,
never allocate/start a source, and preserve generation/session/frame metadata.
The Backend's service token must match this preview token for its configured host;
source-control authorization can use a separate token. Generation-bound media
responses include `X-SmartSite-Worker-Generation` on all three paths.

Shutdown stops every owned child and waits for cooperative release. Restart restores
bounded binding attribution and encrypted source state, never adopts an unknown PID
or listening port, and requires existing stopped-owner reconciliation/resume rules.
Slots and uncertain partial state are not automatically removed or reassigned; an
operator must reconcile them. Restrict the configured state directory to the host
service account (including Windows ACLs). Generated profile documents contain no
service token; existing source registries remain encrypted and credentials stay at
the existing server-only process boundary. This source change does not deploy a
host, qualify GPU/model throughput, or prove live camera/product acceptance.

A tracked browser manifest may also opt into `assignedConfiguration: true`.
The runtime still requires a private browser-reader handoff and a current worker
generation for the exact Camera/Site, with the generation stream session matching
the browser capture lease. Missing or mismatched leases fail before configuration
requests, model loading or capture. This permits the scoped client path; it does
not create a host assignment or start a worker automatically. Backend support for
the corresponding browser assignment authority must be installed before using it.

### Browser worker control host and restart reconciliation

An operator profile may opt into automatic Backend-assigned browser workers by
configuring `"browserWorkerPreviewPorts": [62041, 62042]` (default empty `[]` OFF,
max 2 distinct ports disjoint from `previewPort` and `enrollmentPreviewPorts`, with
explicit Site wildcard scope `["<site-uuid>", "*"]` or opt-in shared-provider global
scope `["*", "*"]` plus `X-SmartSite-Camera-Id`).
Each active start persists a non-secret ownership marker
`stateDirectory/browser-workers/<cameraUUID>/<generationUUID>-owner.json` (and durable
non-secret camera-to-Site attribution in `camera-attributions.json`) before
spawning, and removes both private credentials and the ownership marker only after
confirming the worker exited. Every confirmed `stop` (including never-started
generations) also persists a durable non-secret STOPPED tombstone in
`stateDirectory/browser-workers/stopped-tombstones.json` before replying `STOPPED`,
retained across restarts for at least 5 minutes within a bounded 256-entry map
(failing closed with `503` rather than evicting unexpired tombstones) so delayed `start`
retries for stopped generations are rejected. On host restart, leftover secret/manifest
files are scrubbed without blindly deleting `*-owner.json`, `camera-attributions.json`,
or `stopped-tombstones.json`; persisted Site+Camera attributions restore exact Sites
without cross-Site rebinding, and any remaining `*-owner.json` (or persisted binding
whose Site is no longer authorized) fails closed (`503` unconfirmed or startup error,
blocking new starts and port reuse without PID adoption). Full container restart terminates
children in its PID namespace so operators may remove stale `*-owner.json` markers
only after verifying no container/worker survived; a plain OS host restart cannot
assume old children died and requires explicit operator process reconciliation.

### Opt-in composed demo present-only object supplement (`yoloe-present-mhh-3`)

A `legacy-ppe-5` camera runtime manifest (standalone or paired with `supplementModelProfile: "nov26-12"`)
may opt into `presentOnlyObjectModelSpec` + `presentOnlyObjectModelProfile: "yoloe-present-mhh-3"`
(default OFF / `None`). This loads a pinned local YOLOE checkpoint `.pt` together with a pinned
SHA-256-verified `.npy` float text-embedding tensor (`allow_pickle`-free, zero `clip` dependency or
network downloads at runtime) and maps indices `0..2` strictly to canonical positive object classes
`11: Mask`, `13: fullbody-Harness`, and `14: Lanyard-Hook` in preview `modelObjects`
(`scope: "OBJECT_DETECTION_ONLY"`).

Truthful boundaries:
- Core `legacy-ppe-5` (`0..4`) weights, preprocessing, and `v1.7.0` five-PPE wearer policy ingestion
  remain unchanged; the runtime never claims core `unified-ppe-15` weights or enables `v1.8.0` Mask
  policy writes from this profile.
- Legacy preview envelope compatibility: immutable v1 preview and `overlay-metadata` payloads
  retain the fixed field `modelObjects.modelFamily: "yolo11s"` strictly for Backend/Web wire
  compatibility without changing the canonical wire contract. That legacy envelope field is NOT a
  claim that every composed box comes from a single `yolo11s` checkpoint; exact composed provenance
  (core `legacy-ppe-5`, `nov26-12`, YOLOE `.pt`, pinned `.npy` embedding digest, and prompt map) is
  cryptographically bound in `modelObjects.artifactId` and `modelObjects.artifactSha256` (and
  exposed structurally via `composed_runtime_capabilities(...)`).
- Regional tracked evidence (`v1.7.0`/`v1.8.0`): inside an enabled Monitoring Region (non-`DISABLED`
  PPE policy), a tracked camera with `yoloe-present-mhh-3` also emits unambiguous, person-associated
  `RegionalSupplementalPpeObservation` (`PRESENT` only) for `FULL_BODY_HARNESS` and `LANYARD_HOOK`
  under the existing `v1.7.0`/`v1.8.0` contract (and `MASK: PRESENT` only on legacy `v1.7.0`
  runtimes without a dedicated `maskSupplementModelProfile`). On shared hosts that also configure
  `maskSupplementModelProfile` (`mask-two-class` or `unified15-mask-only`), `v1.8.0` cameras keep
  explicit `MASK` (`PRESENT`/`MISSING`) owned by the Mask supplement while `v1.7.0` cameras suppress
  regional presence `MASK` so shared Mask detections never leak onto `v1.7.0` wire. People outside
  all configured polygons, `DISABLED` regions, non-tracked legacy `v1.0.0`/`v1.1.0` pipelines, and
  ambiguous multi-person overlaps emit no regional Harness/Hook wire observations (people outside
  polygons remain visible in preview `modelObjects` only, never mixed with `scope: "CAMERA"`).
- `Mask`, `fullbody-Harness`, and `Lanyard-Hook` outputs from this adapter are strictly positive
  object proposals (`PRESENT_ONLY`) and NEVER emit `NO-Mask`, `MISSING`, wearing compliance,
  tie-off/fall-arrest anchorage conclusions, or standalone temporal missing-PPE delivery triggers;
  absence never implies a violation and human Safety review remains required.
- Open-vocabulary `Lanyard-Hook` recall on small metal snap hooks remains an open gap (`0` hook boxes
  on bounded non-frozen public verification samples) until a dedicated rights-cleared specialist
  artifact is qualified; this source support does not claim model accuracy or live runtime acceptance.

### Combined tracked delivery

After the compatible Backend `POST /api/v1/integrations/ai/tracked-parts/deliver` release,
operators can enable `SMARTSITE_AI_TRACKED_FRAME_REQUEST_PROGRESS=true` and
`SMARTSITE_AI_TRACKED_FRAME_COMBINED_DELIVERY=true` with Backend `REQUEST_DRIVEN` recovery.
Both AI options default to false. Source and browser-worker launchers forward them to their
children; models, camera policies and continuity limits stay unchanged.

The combined call returns a raw receipt plus an explicit sealed, pending or review-only outcome.
Only an exact matched seal and a complete set of original part receipts commit a local predecessor,
atomically with removing the pending frame. Network retries keep the same event IDs and bytes.
Live staging can wait past the initial predecessor timeout only for an exact pending frame in
the same generation and session. The extra wait is capped at twice the initial interval and ends no later
than the earlier of the two original lease deadlines.
A pending result cannot advance tracking, and a review-only result requires trusted source recovery.
Keep the option off until the canonical contract, Backend and paired AI consumer have passed their
release checks; protocol tests alone do not prove live video or inference performance.

### Bounded empty-read recovery in monitoring workers

Both camera runtime entrypoints try up to three reads on the same open LIVE capture,
with 100 ms pauses between empty reads. Recovered frames retain the capture session and
advance sequence only for actual images. This is not a reconnect or generation renewal;
persistent read failure still reaches the existing worker failure/recovery path. REPLAY
EOF and browser-uplink capture are unchanged. Native decoder/socket stalls have their own
I/O timeout and are not made bounded by these retry pauses. For hybrid browser-uplink
sources, fallback HTTP `204` idle timeouts and push-disconnect timeout races preserve the
active push receiver across bounded backoff (`keep_connected` / `wait_ready`) so an
authorized WebSocket reconnect on the same lease is not rejected solely due to idle
backoff; terminal auth/revocation, malformed payloads, and the `max_consecutive_failures`
bound remain fail-closed.

## Offline reconciliation after a database restore

A restored Backend may name an older current generation than the stopped host's
persisted capture journal. Normal resume deliberately rejects that mismatch.
A privileged local operator can archive the complete stopped runtime state and
write an encrypted `restoreRecovery` attestation into the source registry while
all capture leases are released. This is an offline operator operation, with no
HTTP field or endpoint that creates the attestation.

The attestation binds the exact resume command, restored Backend generation and
session, actual prior host generation and session, Site/camera, accepted source,
configuration/view/bundle, archive-manifest digest and database-proof digest.
It expires within 120 seconds. The same-command PREPARED path checks those
bindings, the unchanged archive manifest, the actual persisted prior generation
and released capture leases. Commit checks them again before starting the fresh
Backend-issued generation. The old generation credential is retained as actual
local history; no credential for the restored owner is fabricated. PREPARED's
`currentGenerationId` is the Backend owner to retire, never a claim that the host
ran that generation. Successful start retains the consumed proof in encrypted
history and subsequent resumes use the ordinary path.
If that fresh start fails, only the existing trusted failed-start reconciliation
can retire the active proof, recording `FAILED_START_RECONCILED` after confirming
the actual failed generation stopped. A fresh ordinary resume can then recover
that generation; denied reconciliation preserves the active proof and journal.

The Backend's existing scoped Site Manager resume remains responsible for
canonical generation renewal and credential delivery. An expired or changed
proof requires a new offline review; retrying another command cannot use it.
This mechanism does not prove deployed inference or alert delivery.

This is a bounded manual repair, not automatic crash recovery. If Backend
issuance commits before host commit is confirmed, the new Backend owner may
conflict with the still-PREPARED restored-owner request. Preserve the encrypted
journal and credential artifacts and reconcile them manually; retries must not
mint another owner or claim idempotent success. Proof expiry also leaves the
existing state intact for review, rather than extending or bypassing its TTL.

## Regional PPE checks on the same frame

With fall-gear detail enabled, a hook clipped by an internal crop edge needs
an overlapping harness box in full-frame coordinates. A distant harness cannot
support that candidate. This may discard true hooks when the harness is hidden.
Nested detail hooks are resolved before confidence-based duplicate removal.
The opt-in detail path (`rotating-corner-625-v8`) examines one rotating tile
even if both classes were present elsewhere. This can cost one extra detector
call on such frames. Additional instances need local overlapping evidence of
the complementary gear class. A pair of boxes cannot establish attachment.

For offline evaluation only, the present-only spec accepts
`"pairedHookDetail": true` with `"fallGearDetail": true`. It alternates
four 62.5% corners and four 50% corners over eight analyzed frames. Each
corner hook and each partial source hook within one pixel of a frame edge
requires a harness overlapping at least half of the smaller box. In v9,
support based only on overlap requires a harness score of at least 0.40,
consistent with the wide recheck. A complete corner hook can also match
one overlapping harness in the same crop when the hook fits vertically,
is at most half its height and no wider than the harness. A weaker
full-frame harness can still guide a side crop. The next two frames
inspect 33% crops centered on its
left and right sides. A side hook must fit vertically within the harness,
cross its side with at least 20% of the hook width on each side, and clear
the tile boundary by more than one pixel. Each cycle rotates the harness
index in spatial order so changes in confidence do not starve a stationary
second worker. In v7 the right-side turn looks for one current harness
overlapping the preceding turn's box at IoU ≥ 0.50. If the match is
ambiguous or missing, use the center pass. Previous boxes only guide
crop selection and cannot supply evidence. After visiting all visible anchors, one cycle uses its
last two turns to check centered tiles at 62.5% and 37.5% for another
worker missed by the full-frame pass. With a stable count of N harnesses
this happens every N+1 cycles, including every cycle when N is zero.
Both hook and harness must clear
the tile edge by more than a pixel and score at least 0.50. A centered hook
also needs the same local harness overlap as a corner hook.
In paired mode, a clipped hook on a half tile with a harness anchor or on
the 37.5% center tile can trigger one extra 2/3-width and 2/3-height view.
An existing hook only suppresses rechecking an overlapping fragment.
The recheck keeps the center crop when it covers the fragments and nearby
full-frame harness proposals. On each axis it includes their combined span
if it fits, prioritizing fragments otherwise. The crop stays within the
source image without adding another model call.
This can add a recheck on a frame with more than one connector. The
recheck emits only complete boxes. The complete hook must meet the normal
confidence threshold, match the fragment at IoU ≥ 0.50, and sit alongside
exactly one harness proposal scoring at least 0.40. Where a full-frame
anchor exists it must match this harness at IoU ≥ 0.50. These checks use
only the current frame and do not establish attachment or worker identity.

Paired detail v23 adds a bounded fourth detector call in offline
`earlyHookDetail` mode only after a small, complete quadrant harness
recheck with no connector in either tile or eligible source hook. A single
complete hook must straddle the harness edge near its lower end. Never infer
attachment from this observation. The extra 27.5% crop cost 145 ms in one
local CPU probe. Measure live latency separately before enabling this path.

Paired detail v22 in offline `earlyHookDetail` mode can revisit one
clipped quadrant harness (0.30 to below 0.50) when the full frame has
no belt and the tile has no accepted detail. Only a unique, complete
harness scoring at least 0.50 in a 33% crop can be emitted. At least
half the smaller box must overlap. Seam rounding up to 1.5 pixels applies
only to matching. The fragment cannot supply hook evidence.

Paired detail v21 rechecks clipped center harness proposals even at high
confidence. The complete second observation must match at IoU ≥ 0.85.
The 12% source size limit now applies to both hook views.
Offline `earlyHookDetail` mode allows one more
same-frame crop on a side pass. A single full-frame harness and exactly
one complete hook hint (0.40 to below 0.50, at most 12% on each source
axis) crossing its edge are required. The centered 22.5% view must return
a unique hook with source IoU ≥ 0.75, confidence ≥ 0.50 and the same
edge crossing. Only this second observation can be emitted. The side
pass uses at most three calls including the full frame. This opt-in
recheck does not verify attachment.

Paired detail v19 in offline `earlyHookDetail` mode can use a small
complete seam candidate (score 0.30 to below 0.50, area below 12.5%
of the first tile) to request a closer look. Emit only the second
observation when it passes the normal threshold and unique source IoU
agreement of at least 0.75. A clipped center harness may guide a
recentered 50% crop on the clipped axes. Require a single complete
harness in the recheck at score ≥ 0.40 and IoU ≥ 0.85. Emit only
the complete geometry at the lower score.

Paired detail v18 keeps the harness edge turn across an intervening seam
check. The second edge still needs one matching current harness. In offline
`earlyHookDetail` mode a full-frame hook needs a nearby or overlapping
full-frame harness scoring at least 0.40 or a matching detail harness
scoring at least 0.50. This intentionally loses isolated
connectors, including real hooks when the harness is hidden. When the 37.5%
center tile needs no hook recheck and the source has no harness proposal,
a single complete harness scoring 0.40 to below 0.50 can be corroborated
by a 50% crop. Require one complete belt at score ≥ 0.40 and source IoU
≥ 0.75, retain the lower score and never infer attachment.

Distance detail v14 requires both crops of a recovered glove to point to the
same unique person when several people appear in the source. Direct evidence
is unchanged. This guard does not establish that the glove is worn.

Early detail v24 reserves the first connector recheck for a single unmatched
harness, even after empty startup frames. Normal detail passes continue between
rechecks. A fresh budget requires wrapping the sweep without an unmatched belt.

In paired detail v17, a corner harness must score at least 0.25 even
when fully visible. The second seam crop shifts horizontally if the edge
view cannot contain the proposed hook. For offline trials only, adding
`"earlyHookDetail": true` to a paired spec gives a single unmatched
harness an immediate seam check at stream start and one retry after a
regular turn. It defaults to false. Clear the flag to restore the original
schedule. Earlier seam checks can delay coverage of the corner tiles.

As in v16, harnesses cut by an artificial tile edge need a score
of at least 0.50 both to appear and to support hook proposals. Genuine source edges are
unaffected. A single harness proposal with no eligible full-frame
hook gets one extra turn after the ten regular views. A 50% crop looks
across the horizontal split on the side opposite the harness center.
Only a unique, complete connector beside the harness near the split can
trigger a second 33% crop. Allow up to half a connector height away from
the split, bounded between one pixel and 5% of the frame height.
Outside that v19 proposal exception, both views must independently
pass the hook threshold, fit within harness reach, clear the crop edges
and agree at IoU ≥ 0.75 in source coordinates. A hit schedules another
check after one regular turn. One miss allows a single further check after
another regular turn. Two misses, an ambiguous belt or a full-frame hook
end the accelerated checks. Only the crop schedule persists, never a
hook detection. This can cost one extra inference every second analyzed
frame while the connector remains visible. Benchmark throughput before
enabling it on any live source.

Omit the option to restore the prior four-corner path. Both options default
to false. The prompt digest and detail mode are part of the composed hash.

Distance v13 shifts the first half-frame crop just enough to include
the gloves whose centers it covers when they fit together. Full-frame
eyewear coordinates are retained when the first crop cuts the source
box. A partial tight view cannot override a complete first estimate.
No extra inference pass is required.

Distance v12 permits a second glove confirmed in both crops next to an
existing glove at IoU ≤ 0.10 with at most 25% of the smaller box covered.
Contrary observations still veto recovery. Tight 3/8 eyewear crops carry
more coordinate weight only for corroborated boxes, with no score boost.
Distance v11 blends the two refined coordinates equally when a unique
tight match agrees with the first refinement but scores lower. It keeps
the direct class and confidence, adds no inference calls and uses no
past frames. Both refinements must pass the existing conflict checks.

Distance v10 allows a 0.25 to below 0.30 detail score only for
localizing a same-class direct box scoring at least 0.50 with IoU ≥ 0.50
when both frame dimensions are at least 320. It cannot initiate a
new detection. Negative evidence and uniqueness checks still apply.

Distance v9 uses a 37.5% tile only when the recovery pass did not run,
both source dimensions are at least 320, and a direct glove or goggles
box smaller than 16% on both axes was already refined. A unique refinement
from this tile must agree with the first refinement at IoU ≥ 0.60.
This changes localization only and costs at most three total detector
calls per analyzed frame in this adapter. Restore the standard profile
to disable it. Do not infer missing gear from a failed match.

Distance v8 leaves direct detections unchanged when resolving conflicting
evidence. A negative proposal below 0.30 cut at an artificial tile edge
can be disregarded when it only touches a positive by at most one pixel
and at most 10% of its area. Full-frame negatives still veto recovery.
The separate two-scale goggles adapter requires a score of 0.30 or higher
on both padded views. These thresholds are local evaluation settings.

For local distance trials set `supplementModelProfile` to `nov26-distance`
with the same pinned Nov26 artifact. Restore `nov26-12` for normal use.
The detector rotates across nine tile positions per stream and session
(64 most recent per lane). Preview and durable inference have independent
crop schedules for both distance and fall-gear detail. A 50% tile proposing
gloves or goggles without a conflicting direct observation triggers a second
62.5% tile on that same frame. Both boxes must clear the tile edges by
more than one pixel, score at least 0.30 and uniquely agree at IoU ≥ 0.50.
Direct evidence and overlapping negative proposals take precedence. In v3,
when a direct positive uniquely matches a first tile at IoU ≥ 0.50, refine
only its coordinates by confidence-weighted averaging. Keep the direct
score and class. Skip refinement on overlapping same-item neighbors or
negative evidence. This uses no extra inference. The helmet and vest
paths do not participate. In distance v5 the 50% tile carries twice its
confidence weight for coordinate fusion, reflecting its doubled linear
sampling. The direct score and the conflict checks are unchanged.
In v4 the second pass is skipped if all first-pass candidates already overlap
direct evidence or a first-tile negative for the same item. When a separate
eyewear specialist is selected, only gloves can trigger that pass and only
glove boxes are refined by this adapter. Glove box coordinates average the
two agreeing scales. Goggles retain the finer crop's coordinates.
The extra passes never generate missing-item evidence. A separate goggles
specialist still owns eyewear if configured. This adds one or two model
calls per eligible frame and can miss brief appearances between turns.
Benchmark frame age, throughput and false positives before live use.

Distance v7 uses the 4x sampled area instead of 2x linear scale for coordinate
fusion only when the unique detail match has a stronger score. It preserves
the v6 treatment of adjacent, independently matched pairs with less than
0.50 IoU against earlier recoveries. Any overlapping direct or opposing
observation retains its veto. Rolling back to v5 restores the old veto on
all contact between recovered boxes. Reconcile artifact digests before use.

`legacy5-with-unified15-noncore-v3` fuses duplicate detections within each
glove, bare hand, goggles and no-goggles class before tracking. Every pair in a group
must have IoU ≥ 0.5 and center offsets ≤ 1/8 of the smaller size on both axes.
Coordinates use confidence weights. The top score stays unchanged. Core
helmet and vest detections bypass fusion. Check the 1,024-row cap first.
Reconcile both composed artifact digests with the release manifest and
measure throughput under concurrent cameras before enabling a new build.

Compositions with the present-only fall gear detector also record
`hookExclusion=same-object-goggles-iou50-center125-v1` in the composition
digest. A hook proposal matching a positive goggles box under the same
center and IoU rule is withheld before preview and tracking. This does
not establish absence. A separate hook remains eligible. This rule cannot
resolve a false hook when the eyewear detector itself misses the glasses.

With the optional YuNet extractor enabled, prioritize Mask and Goggles candidates
before Gloves, NO-Gloves, Harness and Hook candidates in the top 55% of the
person box, matching the minimum head crop height. This lets an
isolated hook prediction over one lens trigger localization even if there was
no eyewear prediction. The existing owner cap and cooperative time budget apply.
Additional head crops can increase CPU time. No second face pass is required
for regional presence observations.

The object preview and regional pipeline reuse the owner's same-frame landmarks.
A goggles box must intersect the horizontal eye span. A mask box must cover the
mouth and remain horizontally centered within the face. A glove or fall-gear
box centered on the face and crossing the eye segment is ambiguous. Abstain
on these boxes, including an actual hand occluding the eye. The horizontal
segment approximates eye position and may be inaccurate for tilted heads.
Without landmarks the existing coarse checks remain in effect.

Harness and hook emit positive regional evidence only. These detections cannot
establish whether an attachment is safe. No detector weights or alert policies
change. For local CPU validation with the approved YuNet artifact and G02
fixture, set `SMARTSITE_AI_RUN_REAL_MODEL_TESTS=1` for just this selection.

```sh
python -m pytest -q tests/test_yunet_eye_localization_guard.py tests/test_eye_landmark_geometry_boundaries.py tests/test_regional_ppe_presence_pipeline.py
```

### Spatial checks before a second person acquires a track

When a tracked person cannot own a proposed glove, eyewear, harness or
hook, guarded previews also check eligible same-frame person detections.
Pending owners use coarse eye location and reject boxes wholly below both
eyes and the nose. They cannot override a tracked owner or create evidence.
For both evidence and previews a compact proposal spanning the nose and
mouth and staying inside the vertical face bounds is ambiguous even if it
crosses the cheeks. This can also hide a real glove held over the mouth.

## Local RTSP camera relays

A host operator can register one dedicated loopback stream by adding its exact URL
to the optional `local_relay_endpoints` array in the source host manifest. For
example, `rtsp://127.0.0.1:18554/example-camera` permits only that stream. Use an
explicit port and a single path segment. Run the relay on the AI host, bind its
listener to loopback, protect the manifest, and keep camera credentials in the
relay's secret store. Apply the source through the usual probe and activation
flow. An empty list grants no additional access.

### Mask localization
When YuNet localization is enabled, Mask and NO-Mask proposals also request same-frame landmarks. A matched proposal must contain the mouth midpoint below the eyes and fit the lower face. Invalid boxes abstain in both preview and PPE observation. Missing landmarks retain the coarse size guard. Boxes are never synthesized. This does not verify respirator fit or identity.

## MF05 offline harness and hook detail evaluation

For a reviewed YOLOE deployment set `fallGearDetail` to JSON boolean `true`
in the pinned present-only model spec. Omit the field to restore the default
(disabled) and before reverting to an older runtime. Verify the embedding hash
and evaluate the extra inference cost before activation. When
either object class is absent from the full frame, one 62.5% corner crop reuses the same
detector. Four eligible analyzed frames cover all corners per stream and
session (64 most recent). Only the current frame contributes boxes.
Brief appearances can be missed between turns. Only absent classes can
contribute extra positive boxes. Same-class crops overlapping at least half
the smaller area keep the higher score. This can merge adjacent objects.
Experimental hook proposals require confidence 0.50, or 0.90 for boxes
covering at least one eighth of the source view (full frame or crop).
A rejected full-frame proposal does not prevent detail recovery. A crop-only
hook within one pixel of a synthetic boundary must overlap a harness proposal
in the same frame or crop after coordinate alignment. Overlap alone cannot establish ownership. It may
miss clipped hooks or admit unrelated objects when a harness is nearby.
For nested hooks, discard the larger box when it covers at least 95% of the
smaller one and has at least twice its area. This may hide overlapping hooks.
A visible hook gives no evidence that it is attached. No missing classes,
permissions or violation decisions are added. Qualify latency and false
positives before connecting this option to a shared camera runtime.

## M1 shared RTSP camera on a single AI host

Use one MediaMTX pull for a scene explicitly approved for more than one Site.
Each Site keeps its own camera UUID, unique external ID, worker generation,
preview, Zone geometry, PPE policy, outbox and Safety recipients. The relay
shares compressed video only. Decoding and inference still cost resources per
worker. Check free preview ports, GPU and RAM before adding Sites.

### Automatic joining with the original RTSP address

For a host-approved camera, the Manager chooses the authorized AI host and
enters the physical RTSP endpoint plus camera username and password in
the separate credential fields. Probe and apply normally. No per-Site
manifest entry, alias, or restart is needed for additional registrations.
Existing explicit readers keep their credentials and leases. A new registration
gets its own internal reader keyed by Site and camera external ID.

Provision once per approved device in the protected host installer before
starting the operator and relay. Keep existing host scopes unchanged. Only
enable this on a host where possession of the matching camera credentials
is sufficient for any authorized camera within those scopes to join.
Use the same private manifest for the relay and the operator.

```python
from smartsite_ai.source_control_models import AutomaticRelay
from smartsite_ai.tools.run_source_control import HostManifest

# host_doc is the private host document. upstream comes from protected storage.
binding = AutomaticRelay.create(endpoint, upstream)
host_doc.setdefault("automatic_relays", []).append(
    dict(binding.model_dump(mode="json"), key=binding.key.get_secret_value())
)
HostManifest.model_validate(host_doc)
```

Save once in restricted storage. Never print this document. Recreating
the binding rotates its key and invalidates derived readers. The origin
must match the literal IP, effective port, scheme, path, query and both
credentials. Unsupported variants on that device fail closed. The relay
checks the upstream binding at startup and authenticates loopback TCP
readers through its own ephemeral HTTP listener. Only RTSP read access
on the configured path is permitted. No external auth port is required.
Use step 3 below to launch. Moving an existing static-only deployment to
this mode requires a coordinated operator and relay restart. For rollback
restore the earlier manifest and release together. Re-probe new cameras
after a key change or revocation.

### Explicit readers using aliases

1. Register a camera in each authorized Site. The display code can be the same.
   Record each Site UUID and camera external ID. The external ID is distinct
   from both the camera UUID and the display code.
2. In a **private runtime copy** of the operator host manifest, add a
   `shared_readers` array. Use one row per approved Site with the same
   loopback endpoint, a unique random 32–128 character URL-safe password
   per row, and the exact camera external ID. No wildcard reader is supported.
   A port may serve only one alias. The operator rejects reused reader passwords,
   conflicting aliases and out-of-scope readers before accepting any requests.
   Keep the manifest private to the host account, outside source control.
   The following is a synthetic example only.

```json
{
  "shared_readers": [
    {"site_id":"11111111-1111-4111-8111-111111111111","camera_external_id":"demo-a","endpoint":"rtsp://127.0.0.1:18554/ssfan-demo","password":"EXAMPLE_ONLY_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
    {"site_id":"22222222-2222-4222-8222-222222222222","camera_external_id":"demo-b","endpoint":"rtsp://127.0.0.1:18554/ssfan-demo","password":"EXAMPLE_ONLY_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"},
    {"site_id":"33333333-3333-4333-8333-333333333333","camera_external_id":"demo-c","endpoint":"rtsp://127.0.0.1:18554/ssfan-demo","password":"EXAMPLE_ONLY_cccccccccccccccccccccccccccccccc"}
  ]
}
```

3. Use a dedicated loopback TCP port per physical camera. Install the
   operator-reviewed MediaMTX binary separately (tested with 1.22.1 on Windows).
   Stop any existing direct reader **during a maintenance window**. Use the
   same operator profile, capture resource UUID and private lock directory
   for the relay and AI operator. Supply the canonical, credentialed RTSP URL
   via the relay process environment `SMARTSITE_AI_RELAY_UPSTREAM` from
   protected storage. Never put it in command arguments or in the website.
   The literal IP must satisfy the host network policy. Start the relay under
   process supervision together with the operator. Keep the relay running.

```powershell
python -I -m smartsite_ai.tools.shared_rtsp --profile D:\runtime\operator.json --endpoint rtsp://127.0.0.1:18554/ssfan-demo --mediamtx D:\tools\mediamtx.exe
```

4. In each Manager session select the Site and its registered camera. Choose
   RTSP on that AI host. Enter the same local alias above without username
   or password. Test, apply, and check fresh frames. Set each Site's own
   Zone and PPE rules. Confirm the view separately for each camera. Check
   that only its Safety recipients get the corresponding alerts.
5. One authenticated reader can stop without affecting the others. The
   upstream closes five seconds after the last consumer leaves. The relay
   retains the physical lease until it exits. For revocation, stop the affected
   worker, remove its grant, rotate credentials, and restart both the relay
   and operator. Re-probe affected registrations. Editing the file alone
   does not revoke a running session. To roll back, stop the readers and
   relay before reconnecting a single camera directly.

If the relay cannot acquire the physical lock, check for an existing direct
worker. Never delete lock files to force ownership. The shared endpoint is
reserved for this feature. Existing direct LAN sources retain one lock per
canonical IP and port even when their paths differ.
