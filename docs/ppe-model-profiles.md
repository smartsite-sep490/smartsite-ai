# Explicit experimental PPE profiles

The manifest executable `smartsite-ai-camera-runtime --manifest <absolute path>` can opt into `experimentalModelProfile: native-ppe-10` or `unified-ppe-15`, together with `observationSchemaVersion: 1.1.0`. Both are explicit: omitting the profile keeps the existing exact five-class loader and two-item observation pipeline. An expanded profile with the older consumer version fails validation before model/source opening.

The profile validates the artifact class map exactly, including IDs and names. It does not select weights, change thresholds, download a model, qualify accuracy or authorize deployment. The runtime uses the existing artifact-verification/provider boundary and ordinary loader; this unit adds no warmup inference.

`unified-ppe-15` recognizes the declared detector taxonomy for Person, Hardhat/NO-Hardhat, Safety Vest/NO-Safety Vest, Gloves/NO-Gloves, Boots/NO-Boots, Goggles/NO-Goggles, Mask/NO-Mask, fullbody-Harness and Lanyard-Hook. Only the five existing canonical observation families can be emitted: hard hat, vest, gloves, boots and goggles. Mask, harness and hook remain detector objects, not wearer-state or business-violation claims.

PPE association requires one observable person owner. Ambiguous or contradictory detections remain unknown. An absent object never supplies a missing observation. Native10 has no explicit NO-Vest family; unified15 does. Existing Backend Site/Zone policy remains authoritative.

This extraction preserves current partitioned and generation-bound delivery flags, original credentials/context, event identity guards and captured subject lifecycle. Their existing defaults and operational gates do not change. The single-camera legacy CLI and diagnostic realtime preview retain their existing profile behavior; expanded operation uses the manifest path above.

Source tests use fake detections, manifests and artifact documents. Real-model quality, wearing qualification, camera latency, physical tracking, live notifications and production deployment require separate evidence. The held head-position heuristic, model warmup, preview/media, capture recovery, Face HTTP and supervisor binding from the original aggregate PR are separate source units.

## M5 offline hook and harness training

Use the opt-in criterion from `smartsite_ai.training.fall_gear_loss` only for
the local two-class specialist with hook at index 0 and harness at index 1.
Provide an exact training-path inventory, disable all multi-image augmentation
and call `make_fall_gear_loss(model, inventory)` on the unwrapped model after
trainer setup. Assign the returned criterion before processing any batch.
Original partial connector labels supervise positive hook anchors only.
Composites need an exhaustively checked hook background. Ordinary harness samples must
be exhaustive for harnesses. A negative must be checked for both classes.

| Additional offline scope | Positive terms | Background terms |
| --- | --- | --- |
| harness_with_connectors | Hook and harness | Harness only |
| partial_harness | Harness only | None |

Use the first scope to add sparse connector annotations to a fully labelled
harness photo. Use the second for incompletely annotated harness scenes.
Keep the existing boxes when adding newly identified targets. An unmatched
detector proposal can be a missing annotation. Review it before treating it
as background, and keep evaluation images out of training.

The first eight local fine-tunes remain quarantined. Trial 7 matched 549/704 harness
boxes on 440 development photos with 58 unmatched predictions, compared with
546 and 48 from the native specialist at confidence 0.50 and match IoU 0.50.
It recovered one of four provisional wide-frame connector targets at 640.
Trial 8 matched two but lost both at 960. These small development probes do
not establish field accuracy. Require independent, exhaustively labelled
distance clips and license review before promotion. No runtime profile changes.

### Mixed-scope follow-up on local development images

Trial 9 added provisional connector boxes on 19 existing training photos
selected from 475 training scenes, with five sampling slots each. Eighteen
of these boxes span less than 15% on both axes. Trial 10 also repaired seven
partially annotated harness scenes and added eight provisional harness
background crops from the training split. No validation crops were trained.
Both started from the native two-class parent, AdamW, seed 2305, three epochs,
640 px, batch 8, lr0 0.0001, first ten layers frozen. RTX 4060 Laptop, Torch
2.14.0+cu126 and Ultralytics 8.4.155. No modification to core weights.

| Final checkpoint | Hook targets /7 at 640,960 | Other wide /4 at 640,960 | Hook boxes on 30 confusers at 640 | Harness matches /704 at 640 | Unmatched harness predictions |
| --- | --- | --- | --- | --- | --- |
| Native parent | 0,0 | 0,0 | 5 | 546 | 48 |
| Trial 9 | 3,3 | 2,1 | 5 | 555 | 55 |
| Trial 10 | 6,6 | 2,1 | 6 | 553 | 58 |

The seven new provisional validation targets are one per real image, including
five below 15% on both axes. They are not seven independent sites. Trial 10
also produced seven unmatched hook predictions at 640 on these images, some
covering a much larger assembly. Labels are incomplete. At 0.50 confidence,
0.45 NMS IoU and 0.50 matching IoU the new trials improve target recovery but
increase unmatched harness predictions. Neither is approved for runtime use.

### Hard negatives and checkpoint averaging (local, 2026-12-16)

Trial 11 added 27 background crops and 32 hook confusers from training
images to a three-epoch two-class fine-tune (640 px, seed 2305, freeze 10).
Trial 12 averaged the floating-point state of trials 10 and 11 equally.
The same development samples and thresholds above were reused.

| Candidate | Hook targets /7 at 640,960 | Other wide /4 at 640,960 | Hook / harness boxes on 30 confusers at 640 | Harness matches /704 | Small harness matches /290 | Unmatched harness predictions |
| --- | --- | --- | --- | --- | --- | --- |
| Trial 10 | 6,6 | 2,1 | 6 / 4 | 553 | 184 | 58 |
| Trial 11 | 4,5 | 2,0 | 3 / 4 | 561 | 191 | 67 |
| Trial 12 | 5,6 | 2,1 | 5 / 5 | 565 | 195 | 63 |

Reject both candidates for promotion. Fewer hook boxes on confusers at
640 came with lower hook recall on the seven photos and more unmatched
harness boxes on 440 validation images. Partially labeled photos cannot
establish precision. Keep the existing helmet and vest paths unchanged.

### Local detector head and hard-negative follow-up (2026-12-18)

Using the same training split and evaluation script as trial 11, trial 13
froze the first 23 layers for three epochs from the native parent. Trial 14
started from trial 10, froze the first 16 layers, and used one epoch at
lr0 0.00004. Training used the RTX 4060 Laptop and only the two-class fall
gear branch. The harness counts use the separate 440-image development set.
No runtime weights were replaced.

| Candidate | Hook targets /7 at 640,960 | Other wide /4 at 640,960 | Hook / harness boxes on 30 confusers at 640 | Harness matches /704 | Small harness matches /290 | Unmatched harness predictions |
| --- | --- | --- | --- | --- | --- | --- |
| Trial 13 | 0,0 | 0,0 | 2 / 2 | 551 | 190 | 60 |
| Trial 14 | 3,4 | 1,0 | 5 / 4 | 554 | 186 | 60 |

Both regress relative to trial 10 on distant hooks and add unmatched harness
boxes. Neither qualifies for promotion. These figures describe repeatedly
inspected development examples. Unmatched boxes require label review before
counting them as false positives.
