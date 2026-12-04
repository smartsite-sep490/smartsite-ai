import assert from 'node:assert/strict';
import { test } from 'node:test';
import * as api from '../src/camera-preview.js';

const parse = (value: unknown): Record<string, unknown> => {
  const parser = (api as unknown as Record<string, unknown>).parseCameraOverlayV2Frame;
  assert.equal(typeof parser, 'function');
  return (parser as (input: unknown) => Record<string, unknown>)(value);
};
const frame = () => ({
  type: 'overlay-metadata',
  overlayVersion: 2,
  overlayStage: 'PRELIMINARY_OBJECT_PREVIEW',
  sourceKind: 'LIVE',
  cameraExternalId: '112',
  sessionId: '11111111-1111-4111-8111-111111111111',
  sequenceNumber: '9223372036854775807',
  capturedAt: '2026-12-04T12:00:00.000Z',
  width: 640,
  height: 360,
  zonePolygons: [],
  modelObjects: {
    modelFamily: 'yolo11s',
    experimental: true,
    scope: 'OBJECT_DETECTION_ONLY',
    artifactId: 'synthetic-preview',
    artifactSha256: 'a'.repeat(64),
    detections: [
      {
        classId: 0,
        className: 'Person',
        confidence: 0.9,
        boundingBox: { x1: 0.1, y1: 0.1, x2: 0.8, y2: 0.9, coordinateSpace: 'NORMALIZED_0_1' },
      },
    ],
  },
});

test('v2 preliminary is a detached exact-frame positive object observation, never v1', () => {
  const input = frame();
  const parsed = parse(input);
  assert.deepEqual(parsed, input);
  input.modelObjects.detections[0]!.confidence = 0.1;
  assert.notDeepEqual(parsed, input);
  assert.equal(parsed.sequenceNumber, '9223372036854775807');
  assert.throws(() => api.parseCameraOverlayMetadataFrame(parsed));
  assert.throws(() => api.parseOptInCameraMediaStreamPacket(parsed, { overlayVersion: 1 }));
  assert.throws(() => api.parseOptInOverlayMetadataVersion(2));
});

test('preliminary rejects business/track verdicts, negative classes and unknown fields', () => {
  for (const key of [
    'trackId',
    'ppeStatus',
    'alertState',
    'confirmedMissingItems',
    'detections',
    'zoneDetections',
    'workerId',
    'zoneId',
    'allowed',
    'imageDataUrl',
  ]) {
    assert.throws(() => parse({ ...frame(), [key]: [] }), key);
  }
  for (const [classId, className] of [
    [2, 'NO-Hardhat'],
    [4, 'NO-Safety Vest'],
    [6, 'NO-Gloves'],
    [8, 'NO-Boots'],
    [10, 'NO-Goggles'],
    [12, 'NO-Mask'],
  ] as const) {
    const input = frame();
    Object.assign(input.modelObjects.detections[0]!, { classId, className });
    assert.throws(() => parse(input), className);
  }
  const input = frame();
  Object.assign(input.modelObjects.detections[0]!, { trackId: 1 });
  assert.throws(() => parse(input));
});

test('positive classes retain canonical IDs and normalized geometry; empty scene is valid', () => {
  for (const classId of [0, 1, 3, 5, 7, 9, 11, 13, 14]) {
    const input = frame();
    Object.assign(input.modelObjects.detections[0]!, {
      classId,
      className: api.EXPERIMENTAL_OBJECT_CLASSES[classId],
    });
    assert.deepEqual(parse(input), input);
  }
  const empty = frame();
  empty.modelObjects.detections = [];
  assert.deepEqual(parse(empty), empty);
  for (const patch of [
    { className: 'NO-Mask' },
    { confidence: NaN },
    { confidence: 1.1 },
    { boundingBox: { x1: 0.8, x2: 0.1, y1: 0, y2: 1, coordinateSpace: 'NORMALIZED_0_1' } },
  ]) {
    const input = frame();
    Object.assign(input.modelObjects.detections[0]!, patch);
    assert.throws(() => parse(input));
  }
  const oversized = frame();
  oversized.modelObjects.detections = Array.from(
    { length: 513 },
    () => frame().modelObjects.detections[0]!,
  );
  assert.throws(() => parse(oversized));
});

test('v2 requires valid stage, original envelope and required object payload', () => {
  for (const patch of [
    { overlayStage: 'CONFIRMED' },
    { overlayVersion: 1 },
    { sequenceNumber: '9223372036854775808' },
    { sequenceNumber: 12 },
    { width: 0 },
    { sessionId: 'invalid' },
    { capturedAt: '2026-02-30T12:00:00Z' },
    { modelObjects: undefined },
    { arbitrary: true },
  ]) {
    assert.throws(() => parse({ ...frame(), ...patch }));
  }
  assert.throws(() => parse(Object.assign(frame(), { [Symbol('hidden')]: true })));
  assert.throws(() => parse(Object.assign(Object.create({ inherited: true }), frame())));
});

test('v2 durable stage preserves existing tracked validation and excludes speculative verdicts', () => {
  const input: Record<string, unknown> = frame();
  delete input.modelObjects;
  const durable = {
    ...input,
    overlayStage: 'TRACKED_ANALYSIS',
    detections: [],
    zoneDetections: [],
  };
  assert.deepEqual(parse(durable), durable);
  assert.throws(() => parse({ ...durable, detections: [{ trackId: 1, alertState: 'CONFIRMED' }] }));
  assert.throws(() => parse({ ...durable, workerId: 'untrusted' }));
});

test('v2 wire parser rejects duplicate JSON keys and oversized packets', () => {
  const parser = (api as unknown as Record<string, unknown>).parseCameraOverlayV2Payload;
  assert.equal(typeof parser, 'function');
  const wireParse = parser as (input: string | Uint8Array) => unknown;
  const wire = JSON.stringify(frame());
  assert.deepEqual(wireParse(new TextEncoder().encode(wire)), frame());
  assert.throws(() =>
    wireParse(wire.replace('"overlayVersion":2', '"overlayVersion":1,"overlayVersion":2')),
  );
  assert.throws(() => wireParse(' '.repeat(32_769) + wire));
  assert.throws(() => wireParse(new Uint8Array([255])));
});

test('v2 rejects hidden nested authority and accessor/serializer changes before reading them', () => {
  for (const hidden of [Symbol('trackId'), 'trackId']) {
    const input = frame();
    Object.defineProperty(input.modelObjects.detections[0]!, hidden, { value: 42 });
    assert.throws(() => parse(input));
  }
  let reads = 0;
  const accessor = frame();
  Object.defineProperty(accessor, 'overlayStage', {
    enumerable: true,
    get() {
      reads += 1;
      return reads === 1 ? 'PRELIMINARY_OBJECT_PREVIEW' : 'CONFIRMED';
    },
  });
  assert.throws(() => parse(accessor));
  assert.equal(reads, 0);
  const customArray = frame();
  Object.assign(customArray.modelObjects.detections, { allowed: true });
  assert.throws(() => parse(customArray));
  const sparse = frame();
  const disguised: unknown[] = new Array(1);
  Object.assign(disguised, { '4294967295': frame().modelObjects.detections[0] });
  sparse.modelObjects.detections = disguised as typeof sparse.modelObjects.detections;
  assert.throws(() => parse(sparse));
  assert.throws(() => parse({ ...frame(), toJSON: () => ({ allowed: true }) }));
});
