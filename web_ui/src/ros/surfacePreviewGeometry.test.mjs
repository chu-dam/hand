import assert from "node:assert/strict";
import { surfacePreviewPositions } from "./surfacePreviewGeometry.ts";
import { surfaceFrameFromSection } from "./fixedSurfaceFrame.ts";
import { localSurfacePositions } from "./localSurfaceGeometry.ts";
const frame = surfaceFrameFromSection({ center: { x: .1, y: .02, z: .03 },
  axisU: { x: 0, y: 1, z: 0 }, axisV: { x: 0, y: 0, z: 1 }, major: .06, minor: .03 });
const model = { referenceX: .01, centerY: .02, centerZ: -.01, radiusSquared: .0016,
  radiusSquaredSlope: .004, minX: 0, maxX: .02 };
const saved = JSON.stringify({ model, frame });
const one = surfacePreviewPositions(model, frame, 1);
const five = surfacePreviewPositions(model, frame, 5);
const original = localSurfacePositions(model);
for (let i = 0; i < one.length; i += 3) {
  assert.equal(one[i], five[i]);
  assert.equal(one[i+2], five[i+2]);
  assert(Math.abs(five[i+1]-5*one[i+1]) < 1e-8);
  assert(Math.abs(one[i]-(original[i+1]-model.centerY)*frame.scaleU) < 1e-8);
}
assert.equal(JSON.stringify({ model, frame }), saved);
assert.equal(surfacePreviewPositions(model, frame, NaN), null);
assert.equal(surfacePreviewPositions(model, frame, 0), null);
assert.equal(surfacePreviewPositions({ ...model, radiusSquared: -1 }, frame, 1), null);
console.log("Surface preview checks passed: only normal height is exaggerated; PCA aspect ratio and fitted parameters stay unchanged");

const { previewTaper } = await import("./surfacePreviewGeometry.ts");
for (const slope of [-.004, 0, .004]) {
  const fitted = { ...model, radiusSquaredSlope: slope };
  const actual = surfacePreviewPositions(fitted, frame, 1, 1);
  const exaggerated = surfacePreviewPositions(fitted, frame, 1, 5);
  const metrics = previewTaper(fitted, 5);
  for (let i = 0; i < actual.length; i += 3) {
    assert.equal(actual[i+1], exaggerated[i+1]);
    const r = Math.hypot(actual[i]/frame.scaleU, actual[i+2]/frame.scaleV);
    const drawn = Math.hypot(exaggerated[i]/frame.scaleU, exaggerated[i+2]/frame.scaleV);
    assert(Math.abs(drawn-(metrics.referenceRadius+5*(r-metrics.referenceRadius))) < 5e-8);
  }
  if (slope === 0) assert.deepEqual(actual, exaggerated);
}
const steep = { ...model, radiusSquaredSlope: .15 };
assert(previewTaper(steep, 20).appliedGain < 20);
const limited = surfacePreviewPositions(steep, frame, 1, 20);
assert([...limited].every(Number.isFinite));
assert(Math.hypot(limited[0]/frame.scaleU, limited[2]/frame.scaleV) > 0);
assert.equal(surfacePreviewPositions(model, frame, 1, NaN), null);
assert.equal(surfacePreviewPositions(model, frame, 1, 0), null);
assert.equal(JSON.stringify({ model, frame }), saved);
console.log("Taper checks passed: signed radius deviations magnified, cylinder unchanged, height preserved and positive-radius limit");
