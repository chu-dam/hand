import assert from "node:assert/strict";
import { surfaceFrameFromSection, fitInSurfaceFrame, fitCircularInSurfaceFrame, surfacePositionsToHand } from "./fixedSurfaceFrame.ts";
import { surfaceFitFromDebug } from "./localSurfaceFit.ts";
import { localSurfacePositions } from "./localSurfaceGeometry.ts";

const angle = .45;
const section = { major: .04, minor: .04, center: { x: .08, y: .02, z: .1 },
  axisU: { x: -Math.sin(angle), y: Math.cos(angle), z: 0 }, axisV: { x: 0, y: 0, z: 1 } };
const frame = surfaceFrameFromSection(section);
const original = JSON.stringify(frame);
assert(frame.n.x > 0);
const heights = [-12, 7, -3, 13, -7];
const debug = { header: { frame_id: "link_base" }, controller_state: "GROPED_GRASP",
  finger_ids: [1, 2, 3, 4, 5], active_finger_ids: [1, 2, 3, 4, 5],
  fingertip_positions: [0, 1.1, 2.4, 3.8, 5.1].map((a, i) => {
    const r = Math.sqrt(1600+8*heights[i])/1000;
    return { x: heights[i]/1000, y: r*Math.cos(a), z: r*Math.sin(a) };
  }) };
const toHand = p => Object.fromEntries(["x", "y", "z"].map(key => [key,
  frame.origin[key]+frame.n[key]*p.x+frame.u[key]*p.y+frame.v[key]*p.z]));
const transformed = { ...debug, fingertip_positions: debug.fingertip_positions.map(toHand) };
const expected = surfaceFitFromDebug(debug);
const actual = fitInSurfaceFrame(transformed, frame);
assert(Math.abs(expected.radiusSlope-actual.radiusSlope) < 1e-10);
assert(Math.abs(expected.spanMm-actual.spanMm) < 1e-10);
const mesh = localSurfacePositions(actual.model);
const handMesh = surfacePositionsToHand(mesh, frame);
for (let i = 0; i < mesh.length; i += 3) {
  const expectedPoint = toHand({ x: mesh[i], y: mesh[i+1], z: mesh[i+2] });
  ["x", "y", "z"].forEach((key, j) => assert(Math.abs(handMesh[i+j]-expectedPoint[key]) < 1e-8));
}
// Regrasping at a translated height must not move the saved reference frame.
fitInSurfaceFrame({ ...transformed, fingertip_positions: transformed.fingertip_positions.map(p => ({ ...p, x: p.x+.003 })) }, frame);
assert.equal(JSON.stringify(frame), original);
const flat = { ...debug, fingertip_positions: debug.fingertip_positions.map(p => toHand({ ...p, x: 0 })) };
assert.equal(fitInSurfaceFrame(flat, frame).model, undefined);
assert(fitInSurfaceFrame(flat, frame).spanMm < 2);
assert.equal(fitInSurfaceFrame({ ...debug, active_finger_ids: [1, 2, 3] }, frame).model, undefined);
assert.equal(fitInSurfaceFrame(null, frame).model, undefined);
assert.equal(fitInSurfaceFrame({ ...debug, fingertip_positions: [undefined] }, frame).model, undefined);
// Flipping PCA eigenvector signs must still orient +N toward hand +X.
const flipped = surfaceFrameFromSection({ ...section, axisV: { x: 0, y: 0, z: -1 } });
assert(flipped.n.x > 0);
console.log("Fixed UVN checks passed: tilted-frame fit, hand-space mesh, fixed origin, sign, partial grasp and low-span rejection");

// Recover known taper from tilted elliptical sections with a fixed 2:1 PCA ratio.
const ellipseFrame = surfaceFrameFromSection({ ...section, major: .06, minor: .03 });
const ellipseToHand = p => Object.fromEntries(["x", "y", "z"].map(key => [key,
  ellipseFrame.origin[key]+ellipseFrame.n[key]*p.x+ellipseFrame.u[key]*ellipseFrame.scaleU*p.y+ellipseFrame.v[key]*ellipseFrame.scaleV*p.z]));
const ellipseDebug = { ...debug, fingertip_positions: debug.fingertip_positions.map(ellipseToHand) };
const ellipseFit = fitInSurfaceFrame(ellipseDebug, ellipseFrame);
assert(Math.abs(ellipseFit.radiusSlope-expected.radiusSlope) < 1e-10);
assert(Math.abs(ellipseFrame.scaleU/ellipseFrame.scaleV-2) < 1e-12);
const ellipseMesh = localSurfacePositions(ellipseFit.model);
const ellipseHandMesh = surfacePositionsToHand(ellipseMesh, ellipseFrame);
for (let i = 0; i < ellipseMesh.length; i += 3) {
  const p = ellipseToHand({ x: ellipseMesh[i], y: ellipseMesh[i+1], z: ellipseMesh[i+2] });
  ["x", "y", "z"].forEach((key, j) => assert(Math.abs(ellipseHandMesh[i+j]-p[key]) < 1e-8));
}
// Equivalent-area radius is unchanged by ellipticity: a*b = r^2.
assert(Math.abs(ellipseFrame.scaleU*ellipseFrame.scaleV-1) < 1e-12);
assert.equal(fitInSurfaceFrame(ellipseDebug, { ...ellipseFrame, scaleU: NaN }).model, undefined);
console.log("UV ellipse checks passed: fixed PCA ratio, signed taper recovery, area-preserving units and mesh transform");

// Axis comparison must rotate the same contacts, without rescaling by the PCA axis ratio.
const circular = fitCircularInSurfaceFrame(transformed.fingertip_positions, ellipseFrame);
assert(Math.abs(circular.radiusSlope-expected.radiusSlope) < 1e-10);
assert(Math.abs(circular.spanMm-expected.spanMm) < 1e-10);
const signFlipped = fitCircularInSurfaceFrame(transformed.fingertip_positions, flipped);
assert(Math.abs(signFlipped.radiusSlope-circular.radiusSlope) < 1e-10);
assert.equal(fitCircularInSurfaceFrame(flat.fingertip_positions, frame).model, undefined);
assert(fitCircularInSurfaceFrame(flat.fingertip_positions, frame).spanMm < 2);
assert.equal(fitCircularInSurfaceFrame(null, frame).model, undefined);
console.log("Circular PCA-normal comparison checks passed: slope/height recovery, no ellipse rescaling, normal sign and low-span rejection");

// The comparison mesh uses unit UV scales even when the reference PCA ellipse is noncircular.
const normalMesh = localSurfacePositions(circular.model);
const unitFrame = { ...ellipseFrame, scaleU: 1, scaleV: 1 };
const normalHandMesh = surfacePositionsToHand(normalMesh, unitFrame);
for (let i = 0; i < normalMesh.length; i += 3) {
  const d = { x: normalHandMesh[i]-unitFrame.origin.x,
    y: normalHandMesh[i+1]-unitFrame.origin.y, z: normalHandMesh[i+2]-unitFrame.origin.z };
  const project = axis => d.x*axis.x+d.y*axis.y+d.z*axis.z;
  assert(Math.abs(project(unitFrame.n)-normalMesh[i]) < 1e-8);
  assert(Math.abs(project(unitFrame.u)-normalMesh[i+1]) < 1e-8);
  assert(Math.abs(project(unitFrame.v)-normalMesh[i+2]) < 1e-8);
}
console.log("PCA-normal preview mesh checks passed: model-to-hand mapping preserves height and circular section dimensions");
