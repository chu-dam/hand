import assert from "node:assert/strict";
import { THUMB_TRIANGLES, thumbTrianglePoints, triangleXZAngleDeg, triangleAreaMm2,
  triangleHeightSample } from "./thumbTriangles.ts";

const points = [
  { x: .1, y: .04, z: .07 }, { x: .09, y: .03, z: .14 },
  { x: .07, y: 0, z: .15 }, { x: .09, y: -.03, z: .14 },
  { x: .1, y: -.04, z: .09 },
];
const debug = { header: { frame_id: "link_base" }, controller_state: "GROPED_GRASP",
  finger_ids: [1, 2, 3, 4, 5], active_finger_ids: [1, 2, 3, 4, 5], fingertip_positions: points };
assert.equal(THUMB_TRIANGLES.length, 6);
assert.equal(new Set(THUMB_TRIANGLES.map(t => t.fingers.join())).size, 6);
for (const { fingers } of THUMB_TRIANGLES) {
  assert.equal(fingers[0], 1);
  const expected = fingers.map(id => points[id-1]);
  assert.deepEqual(thumbTrianglePoints(debug, fingers), expected);
  assert.deepEqual(thumbTrianglePoints({ ...debug, finger_ids: [5, 4, 3, 2, 1],
    fingertip_positions: [...points].reverse() }, fingers), expected);
  assert.equal(thumbTrianglePoints({ ...debug, active_finger_ids: [2, 3, 4, 5] }, fingers), null);
}
for (const fields of [
  { controller_state: "PRE_GRASP_POSE" }, { teaching_mode: true },
  { header: { frame_id: "world" } }, { finger_ids: [1, 1, 3, 4, 5] },
  { fingertip_positions: points.map((_, i) => ({ x: i, y: 0, z: 0 })) },
  { fingertip_positions: [{ x: NaN, y: 0, z: 0 }, ...points.slice(1)] },
]) assert.equal(thumbTrianglePoints({ ...debug, ...fields }, [1, 2, 3]), null);
assert.equal(thumbTrianglePoints(null, [1, 2, 3]), null);
assert.deepEqual(thumbTrianglePoints({ ...debug, active_finger_ids: [1, 2, 3] }, [1, 2, 3]), points.slice(0, 3));
console.log("Thumb triangle checks passed: six combinations, finger mapping and invalid grasp hiding");

for (const angle of [-60, -30, 0, 30, 60]) {
  const slope = Math.tan(angle*Math.PI/180);
  const vertices = [[.08, .02], [.12, -.03], [.16, .04]].map(([x, y]) => ({ x, y, z: .14-slope*x+.4*y }));
  for (const values of [vertices, [...vertices].reverse()]) {
    const measured = triangleXZAngleDeg(values);
    assert.notEqual(measured, null);
    assert(Math.abs(measured-Math.abs(angle)) < 1e-8);
  }
}
assert.equal(triangleXZAngleDeg([{ x: .1, y: .02, z: .1 }, { x: .1, y: -.02, z: .1 }, { x: .1, y: 0, z: .2 }]), 90);
assert.equal(triangleXZAngleDeg([{ x: 0, y: .1, z: 0 }, { x: .1, y: .1, z: 0 }, { x: 0, y: .1, z: .1 }]), null);
assert.equal(triangleXZAngleDeg([{ x: 0, y: 0, z: 0 }, { x: .1, y: 0, z: 0 }, { x: 0, y: 0, z: .1 }]), null);
assert.equal(triangleXZAngleDeg(null), null);
console.log("XZ intersection checks passed: tilt sign symmetry, vertical and parallel cases");

const rightTriangle = [{ x: 0, y: 0, z: 0 }, { x: .03, y: 0, z: 0 }, { x: 0, y: .04, z: 0 }];
assert(Math.abs(triangleAreaMm2(rightTriangle)-600) < 1e-8);
assert(Math.abs(triangleAreaMm2([...rightTriangle].reverse())-600) < 1e-8);
const rotatedTranslated = rightTriangle.map(p => ({ x: .1-p.y, y: .2, z: .3+p.x }));
assert(Math.abs(triangleAreaMm2(rotatedTranslated)-600) < 1e-8);
assert(Math.abs(triangleAreaMm2(rightTriangle.map(p => ({ x: 2*p.x, y: 2*p.y, z: 2*p.z })))-2400) < 1e-8);
assert.equal(triangleAreaMm2([{ x: 0, y: 0, z: 0 }, { x: 1, y: 0, z: 0 }, { x: 2, y: 0, z: 0 }]), 0);
assert.equal(triangleAreaMm2(null), null);
console.log("Area checks passed: mm² units, rigid-motion invariance and squared scale");

const yzTriangle = [{ x: .01, y: 0, z: 0 }, { x: .02, y: .03, z: 0 }, { x: .03, y: 0, z: .04 }];
const sample = triangleHeightSample(yzTriangle);
assert.equal(sample.meanXmm, 20);
assert(Math.abs(sample.projectedAreaMm2-600) < 1e-8);
const differentHeights = triangleHeightSample(yzTriangle.map((p, i) => ({ ...p, x: p.x+i*.01 })));
assert.equal(differentHeights.meanXmm, 30);
assert.equal(differentHeights.projectedAreaMm2, sample.projectedAreaMm2);
const t = .83;
const rolled = triangleHeightSample(yzTriangle.map(p => ({ x: p.x,
  y: Math.cos(t)*p.y-Math.sin(t)*p.z+.1, z: Math.sin(t)*p.y+Math.cos(t)*p.z-.2 })));
assert(Math.abs(rolled.projectedAreaMm2-sample.projectedAreaMm2) < 1e-8);
assert.equal(triangleHeightSample(null), null);
console.log("Height sample checks passed: YZ projection and rotation about X");
