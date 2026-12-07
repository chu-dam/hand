import assert from "node:assert/strict";
import { pcaSectionFromDebug } from "./pcaGeometry.ts";
import { thumbExtensionDirection, virtualContactsFromDebug } from "./virtualContacts.ts";

const points = [0, 1, 2.4, 3.5, 5.1].map(t => ({ x: .1, y: .049*Math.cos(t), z: .1+.039*Math.sin(t) }));
const debug = { header: { frame_id: "link_base" }, controller_state: "GROPED_GRASP",
  finger_ids: [1, 2, 3, 4, 5], active_finger_ids: [1, 2, 3, 4, 5], fingertip_positions: points };
const state = { name: [4, 2, 1, 3].map(j => `joint_1_${j}`), position: [-.4, -.6, .3, .2] };
const distance = (a, b) => Math.hypot(a.x-b.x, a.y-b.y, a.z-b.z);
const before = JSON.stringify(debug);
for (const side of ["left", "right"]) {
  const geometry = virtualContactsFromDebug(debug, state, side);
  assert(geometry);
  assert(distance(geometry.center, pcaSectionFromDebug(debug).center) < 1e-12);
  assert(Math.abs(distance(geometry.origins[0], points[0])-.005) < 1e-12);
  const direction = thumbExtensionDirection(state, side);
  assert(Math.abs(Math.hypot(direction.x, direction.y, direction.z)-1) < 1e-12);
  for (const axis of ["x", "y", "z"]) {
    assert(Math.abs(geometry.origins[0][axis]-points[0][axis]-.005*direction[axis]) < 1e-12);
  }
  for (let i = 0; i < 5; i++) {
    const p = geometry.origins[i], contact = geometry.debug.fingertip_positions[i];
    assert(Math.abs(distance(p, contact)-.009) < 1e-12);
    assert(Math.abs(distance(p, geometry.center)-distance(contact, geometry.center)-.009) < 1e-12);
    if (i) assert.deepEqual(p, points[i]);
  }
  const reordered = virtualContactsFromDebug({ ...debug, finger_ids: [5, 4, 3, 2, 1], fingertip_positions: [...points].reverse() }, state, side);
  assert.deepEqual(reordered.debug.fingertip_positions, geometry.debug.fingertip_positions);
}
assert.equal(JSON.stringify(debug), before);
assert.equal(virtualContactsFromDebug(debug, null, "right"), null);
assert.equal(virtualContactsFromDebug({ ...debug, active_finger_ids: [1, 2, 3, 4] }, state, "right"), null);
assert.equal(virtualContactsFromDebug({ ...debug, finger_ids: [1, 1, 3, 4, 5] }, state, "right"), null);
assert.equal(virtualContactsFromDebug({ ...debug, fingertip_positions: [] }, state, "right"), null);
assert.equal(virtualContactsFromDebug(debug, { name: ["joint_1_1"], position: [0] }, "right"), null);
console.log("Virtual contact checks passed: thumb extension, 9 mm radial offsets, PCA center preservation and ID mapping");

const preRotation = virtualContactsFromDebug({ ...debug, pose_type: 5 }, state, "right");
const preRotation2 = virtualContactsFromDebug({ ...debug, pose_type: 6 }, state, "right");
assert.deepEqual(preRotation.section, pcaSectionFromDebug(debug));
assert.deepEqual(preRotation2.debug.fingertip_positions, preRotation.debug.fingertip_positions);
const { fitPcaSection } = await import("./pcaGeometry.ts");
const expectedContactFit = fitPcaSection(preRotation2.debug.fingertip_positions, 0);
assert(expectedContactFit);
assert.deepEqual(preRotation2.section, expectedContactFit);
const doubleCorrected = fitPcaSection(preRotation2.debug.fingertip_positions);
assert(doubleCorrected);
assert(preRotation2.section.major-doubleCorrected.major > .006);
assert.equal(JSON.stringify(debug), before);
console.log("Pose-specific PCA checks passed: pose 5 unchanged; pose 6 refits identical virtual contacts without duplicate tip offset");
