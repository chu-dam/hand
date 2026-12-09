import assert from "node:assert/strict";
import { pcaSectionFromDebug } from "./pcaGeometry.ts";
import { virtualContactsFromDebug } from "./virtualContacts.ts";

const points = [0, 1, 2.4, 3.5, 5.1].map(t => ({ x: .1, y: .049*Math.cos(t), z: .1+.039*Math.sin(t) }));
const debug = { header: { frame_id: "link_base" }, controller_state: "GROPED_GRASP",
  finger_ids: [1, 2, 3, 4, 5], active_finger_ids: [1, 2, 3, 4, 5], fingertip_positions: points };
const distance = (a, b) => Math.hypot(a.x-b.x, a.y-b.y, a.z-b.z);
const before = JSON.stringify(debug);
{
  const geometry = virtualContactsFromDebug(debug);
  assert(geometry);
  assert(distance(geometry.center, pcaSectionFromDebug(debug).center) < 1e-12);
  for (let i = 0; i < 5; i++) {
    const p = geometry.origins[i], contact = geometry.debug.fingertip_positions[i];
    assert(Math.abs(distance(p, contact)-.009) < 1e-12);
    assert(Math.abs(distance(p, geometry.center)-distance(contact, geometry.center)-.009) < 1e-12);
    assert.deepEqual(p, points[i], "FK thumb length must not be added a second time");
  }
  const reordered = virtualContactsFromDebug({ ...debug, finger_ids: [5, 4, 3, 2, 1], fingertip_positions: [...points].reverse() });
  assert.deepEqual(reordered.debug.fingertip_positions, geometry.debug.fingertip_positions);
}
assert.equal(JSON.stringify(debug), before);
assert.equal(virtualContactsFromDebug(null), null);
assert.equal(virtualContactsFromDebug({ ...debug, active_finger_ids: [1, 2, 3, 4] }), null);
assert.equal(virtualContactsFromDebug({ ...debug, finger_ids: [1, 1, 3, 4, 5] }), null);
assert.equal(virtualContactsFromDebug({ ...debug, fingertip_positions: [] }), null);
console.log("Virtual contact checks passed: no duplicate thumb extension, 9 mm radial offsets, PCA center preservation and ID mapping");

const preRotation = virtualContactsFromDebug({ ...debug, pose_type: 5 });
const preRotation2 = virtualContactsFromDebug({ ...debug, pose_type: 6 });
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
