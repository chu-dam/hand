import assert from "node:assert/strict";
import { performance } from "node:perf_hooks";
import { fitPcaSection, pcaSectionFromDebug } from "./pcaGeometry.ts";

globalThis.window = { atob: globalThis.atob };
const center = { x: 0.1, y: -0.02, z: 0.08 };
const axisU = { x: 1 / Math.sqrt(3), y: 1 / Math.sqrt(3), z: 1 / Math.sqrt(3) };
const axisV = { x: -1 / Math.sqrt(2), y: 1 / Math.sqrt(2), z: 0 };
const normal = { x: -1 / Math.sqrt(6), y: -1 / Math.sqrt(6), z: 2 / Math.sqrt(6) };
const dot = (a, b) => a.x * b.x + a.y * b.y + a.z * b.z;
const close = (a, b, tolerance = 2e-6) => assert(Math.abs(a - b) < tolerance, `${a} != ${b}`);
// True fingertip centers are 9 mm along the ellipse's outward normal, not radial offsets.
function contacts(a, b, angles, origin = center, u = axisU, v = axisV) {
  return angles.map((t) => {
    const nx = Math.cos(t) / a, ny = Math.sin(t) / b;
    const length = Math.hypot(nx, ny);
    const x = a * Math.cos(t) + 0.009 * nx / length;
    const y = b * Math.sin(t) + 0.009 * ny / length;
    return Object.fromEntries(["x", "y", "z"].map((key) => [key, origin[key] + u[key] * x + v[key] * y]));
  });
}
const angles = [0.1, 1, 2.4, 3.5, 5.1];
const points = contacts(0.04, 0.02, angles);
const section = fitPcaSection(points);
assert(section);
for (const key of ["x", "y", "z"]) close(section.center[key], center[key]);
close(section.major, 0.04);
close(section.minor, 0.02);
close(Math.abs(dot(section.axisU, axisU)), 1, 1e-5);
close(Math.abs(dot(section.axisV, axisV)), 1, 1e-5);
close(dot(section.axisU, section.axisV), 0);
assert(section.orientationValid);
assert(section.fitRms < 1e-6);
const circle = fitPcaSection(contacts(0.03, 0.03, angles));
assert(circle && !circle.orientationValid);
close(circle.major, 0.03);
close(circle.minor, 0.03);
// Rotation, translation, a vertical XY plane and nonuniform sampling must all work.
for (const theta of [0, 0.4, 1.1]) {
  const xy = fitPcaSection(contacts(0.05, 0.012, angles,
    { x: -0.04, y: 0.05, z: 0.1 },
    { x: Math.cos(theta), y: Math.sin(theta), z: 0 },
    { x: -Math.sin(theta), y: Math.cos(theta), z: 0 }));
  assert(xy);
  close(xy.major, 0.05);
  close(xy.minor, 0.012);
  close(xy.center.x, -0.04);
  close(xy.center.y, 0.05);
  close(xy.axisU.z, 0);
  close(xy.axisV.z, 0);
}
const nonplanar = fitPcaSection(points.map((p, i) => Object.fromEntries(
  ["x", "y", "z"].map((key) => [key, p[key] + normal[key] * 0.0001 * Math.cos(i)]),
)));
assert(nonplanar);
close(nonplanar.major, 0.04, 1e-4);
close(nonplanar.minor, 0.02, 1e-4);
// Independently sample the fitted surface to check each actual contact gap.
for (const p of points) {
  const delta = { x: p.x - section.center.x, y: p.y - section.center.y, z: p.z - section.center.z };
  const x = dot(delta, section.axisU), y = dot(delta, section.axisV);
  let closest = Infinity;
  for (let i = 0; i < 10000; i += 1) {
    const t = i * 2 * Math.PI / 10000;
    closest = Math.min(closest, Math.hypot(x - section.major * Math.cos(t), y - section.minor * Math.sin(t)));
  }
  close(closest, 0.009);
  assert((x / section.major) ** 2 + (y / section.minor) ** 2 > 1);
}
assert.equal(fitPcaSection(points.slice(1)), null);
assert.equal(fitPcaSection(points.map(() => center)), null);
assert.equal(fitPcaSection(points.map((_, i) => ({ x: i, y: 2 * i, z: -3 * i }))), null);
assert.equal(fitPcaSection(points.map((p) => ({ ...p, x: NaN }))), null);
// A fifth center inside four surrounding tips cannot all touch an external ellipse.
assert.equal(fitPcaSection([
  { x: 0, y: 0, z: 0 }, { x: 0.04, y: 0, z: 0 }, { x: -0.04, y: 0, z: 0 },
  { x: 0, y: 0.04, z: 0 }, { x: 0, y: -0.04, z: 0 },
]), null);
const noisy = fitPcaSection(points.map((p, i) => ({ ...p, y: p.y + 0.0001 * Math.sin(i) })));
assert(noisy && noisy.fitRms <= 0.001);
close(noisy.major, 0.04, 0.0005);
close(noisy.minor, 0.02, 0.0005);
for (const radius of [0.004, 0.005, 0.008, 0.009]) {
  assert.equal(fitPcaSection(angles.map((t) => ({ x: 0, y: radius * Math.cos(t), z: radius * Math.sin(t) }))), null);
}
const debug = {
  header: { frame_id: "link_base" }, controller_state: "GROPED_GRASP", teaching_mode: false,
  finger_ids: [5, 4, 3, 2, 1], active_finger_ids: [1, 2, 3, 4, 5], fingertip_positions: [...points].reverse(),
};
assert.deepEqual(pcaSectionFromDebug(debug), section);
assert.deepEqual(pcaSectionFromDebug({ ...debug, active_finger_ids: "AQIDBAU=", finger_ids: "BQQDAgE=" }), section);
for (const change of [
  { active_finger_ids: [1, 2, 3, 4] }, { active_finger_ids: [1, 2, 3, 4, 4] },
  { controller_state: "IDLE" }, { teaching_mode: true }, { header: { frame_id: "world" } }, { finger_ids: [1, 2, 3, 4] },
]) assert.equal(pcaSectionFromDebug({ ...debug, ...change }), null);
assert.equal(pcaSectionFromDebug(null), null);
const start = performance.now();
for (let i = 0; i < 100; i += 1) fitPcaSection(points);
console.log(`PCA/contact fitting checks passed (${((performance.now() - start) / 100).toFixed(2)} ms/fit)`);

// Surface contacts are already corrected: zero tip radius must recover their dimensions.
const surfacePoints = angles.map(t => Object.fromEntries(["x", "y", "z"].map(key => [key,
  center[key]+axisU[key]*.04*Math.cos(t)+axisV[key]*.02*Math.sin(t)])));
const surfaceSection = fitPcaSection(surfacePoints, 0);
assert(surfaceSection);
close(surfaceSection.major, .04);
close(surfaceSection.minor, .02);
for (const key of ["x", "y", "z"]) close(surfaceSection.center[key], center[key]);
assert(surfaceSection.fitRms < 1e-6);
assert.equal(fitPcaSection(surfacePoints, -.009), null);
assert.equal(fitPcaSection(surfacePoints, NaN), null);
console.log("Surface-point PCA checks passed: no repeated fingertip-radius subtraction");
