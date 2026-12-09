import assert from "node:assert/strict";
import { surfaceSnapshotFromDebug } from "./surfaceSnapshot.ts";
import { fitLocalSurface } from "./localSurfaceFit.ts";
const heights = [-.012, .007, -.003, .013, -.007], angles = [0, 1.1, 2.4, 3.8, 5.1];
const points = heights.map((x,i) => ({ x: .1+x, y: .02+(.04+.25*x)*Math.cos(angles[i]), z: .09+(.04+.25*x)*Math.sin(angles[i]) }));
const debug = { pose_type: 6, surface_feedback_final_valid: true, surface_feedback_valid: true,
  surface_feedback_snapshot_id: 1, surface_feedback_contact_points: points,
  controller_state: "GROPED_GRASP", active_finger_ids: [1,2,4,5], fingertip_positions: [] };
const before = JSON.stringify(debug);
const snapshot = surfaceSnapshotFromDebug(debug);
assert(snapshot?.section);
assert.deepEqual(snapshot.debug.active_finger_ids, [1,2,3,4,5]);
assert.deepEqual(snapshot.debug.fingertip_positions, points);
assert(fitLocalSurface(snapshot.debug.fingertip_positions).model);
assert.equal(JSON.stringify(debug), before);
for (const invalid of [null, {...debug, pose_type: 5}, {...debug, surface_feedback_final_valid: false},
  {...debug, surface_feedback_valid: false}, {...debug, surface_feedback_snapshot_id: 0},
  {...debug, surface_feedback_contact_points: points.slice(1)},
  {...debug, surface_feedback_contact_points: points.map(p=>({...p,x:NaN}))}]) {
  assert.equal(surfaceSnapshotFromDebug(invalid), null);
}
console.log("Final snapshot checks passed: validated cached 5F contacts remain usable during finger release");
