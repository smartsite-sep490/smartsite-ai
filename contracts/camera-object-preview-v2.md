# Camera object preview v2 (dormant)

This additive contract is not enabled by the v1 stream negotiation. Existing
`parseOptInOverlayMetadataVersion`, stream parsers and `overlayVersion: 1` packets
retain their current behavior. `parseCameraOverlayV2Frame` and
`parseCameraOverlayV2Payload` explicitly validate v2 packets; adding these exports
does not activate any producer, proxy or Web caller.

Both stages have the existing exact camera/session/sequence/capturedAt identity,
dimensions, region geometry revisions and packet limits. Preview sequences stay
decimal strings in `0..9223372036854775807`; durable event uint64s are separate.

- `overlayStage: PRELIMINARY_OBJECT_PREVIEW` requires `modelObjects` with
  `scope: OBJECT_DETECTION_ONLY`. It permits only positive canonical classes
  `0,1,3,5,7,9,11,13,14`. It forbids tracked `detections`, `zoneDetections`,
  missing-PPE classes, worker identity, access decisions and alert verdicts.
  An empty detection list is valid. Visible harness/hook hardware does not prove
  correct wearing or anchorage. A detected Person object is not a confirmed track.
- `overlayStage: TRACKED_ANALYSIS` preserves all existing v1 tracked payload
  validation, including its current evidence/status semantics. The stage means
  the existing producer pipeline, not human confirmation of a violation.

In an opted-in v2 stream, each stage has its own strictly increasing sequence
frontier and nondecreasing capture time within the active session. A fresh tracked
result may arrive behind a newer preliminary result. Raw presentation still moves
forward globally: late tracked metadata can update a separate fresh tracked
summary, but must not repaint old boxes on newer pixels. On the same raw frame,
tracked analysis may replace preliminary boxes; the reverse is forbidden. Session,
source or configuration replacement clears both frontiers and summaries. Keep at
most one latest metadata slot per stage; this is not permission for a backlog or
stale status. Existing v1 ordering remains unchanged.

For a preliminary example, take a valid v1 overlay's identity, dimensions,
`zonePolygons` and optional `zoneAnchor`; set `overlayVersion: 2` and the
preliminary stage; remove `detections` and `zoneDetections`; include positive-only
`modelObjects`. The deterministic executable examples are in
`test/camera-object-preview.test.ts`.

## Adoption order

Merge the reviewed canonical contract first. Vendor exact merged Main bytes and
provenance into AI. Add explicit Backend transport negotiation, exact raw-frame
pair retention and scoped revocation checks; add paired AI production and Web
rendering tests. A renderer must not draw boxes on a different raw frame or treat
preliminary packets as business alerts. Keep tracked evidence/notification
processing independent of display cadence. Review the concrete operational
release and measure real foreground display before claiming smooth playback.

No runtime, model, permission, schema migration or UI change is activated by this
contract-only addition.
