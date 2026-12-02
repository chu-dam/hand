import assert from "node:assert/strict";
import { fitLocalSurface, surfaceFitFromDebug } from "./localSurfaceFit.ts";

function surface(k) {
  const heights = [-12, 7, -3, 13, -7];
  return [0, 1.1, 2.4, 3.8, 5.1].map((angle, i) => {
    const radius = Math.sqrt(1600+k*heights[i]);
    return { x: (.1+heights[i]/1000), y: (.018+radius*Math.cos(angle)/1000), z: (.09+radius*Math.sin(angle)/1000) };
  });
}

for (const k of [-8, 8]) {
  const points = surface(k);
  const result = fitLocalSurface(points);
  assert.equal(result.direction, k > 0 ? "+X" : "-X");
  assert(Math.abs(result.rmsMm) < 1e-8);
  assert(Math.abs(result.lowRadiusMm-Math.sqrt(1600+k*(-12))) < 1e-8);
  assert(Math.abs(result.highRadiusMm-Math.sqrt(1600+k*13)) < 1e-8);
  const meanX = [-12, 7, -3, 13, -7].reduce((a, b) => a+b)/5;
  assert(Math.abs(result.radiusSlope-k/(2*Math.sqrt(1600+k*meanX))) < 1e-8);
  assert.equal(fitLocalSurface([...points].reverse()).direction, result.direction);
  const rotated = points.map(p => ({ x: p.x+.03,
    y: Math.cos(.7)*p.y-Math.sin(.7)*p.z+.12,
    z: Math.sin(.7)*p.y+Math.cos(.7)*p.z-.08 }));
  const after = fitLocalSurface(rotated);
  assert.equal(after.direction, result.direction);
  assert(Math.abs(after.radiusSlope-result.radiusSlope) < 1e-8);
}

assert.equal(fitLocalSurface(surface(0)).direction, "Unclear");
assert(fitLocalSurface(surface(0)).reason.includes("No clear local widening"));
assert.equal(fitLocalSurface(surface(.1)).direction, "Unclear");
const equalHeight = surface(8).map(p => ({ ...p, x: .1 }));
assert(fitLocalSurface(equalHeight).reason.includes("span"));
const correlatedHeight = surface(8).map(p => ({ ...p, x: .1+2*p.y }));
assert(fitLocalSurface(correlatedHeight).reason.includes("cannot separate"));
assert.equal(fitLocalSurface(surface(8).slice(1)).direction, "Unclear");
assert.equal(fitLocalSurface([undefined, ...surface(8).slice(1)]).direction, "Unclear");
assert.equal(fitLocalSurface(surface(8).map(p => ({ ...p, x: NaN }))).direction, "Unclear");

const debug = { header: { frame_id: "link_base" }, controller_state: "GROPED_GRASP", finger_ids: [5, 4, 3, 2, 1],
  active_finger_ids: [1, 2, 3, 4, 5], fingertip_positions: [...surface(8)].reverse() };
assert.equal(surfaceFitFromDebug(debug).direction, "+X");
for (const fields of [{ active_finger_ids: [1, 2, 3, 4] }, { active_finger_ids: [1, 2, 3, 4, 6] },
  { finger_ids: [1, 1, 3, 4, 5] }, { teaching_mode: true }, { controller_state: "PRE_GRASP_POSE" },
  { header: { frame_id: "world" } }, { fingertip_positions: [] }]) {
  assert.equal(surfaceFitFromDebug({ ...debug, ...fields }).direction, "Unclear");
}
console.log("Local surface fit checks passed: taper signs, section radii, coordinate invariance, degeneracy and 5F gating");

// These exact points fit both an untapered ellipse and a tapered circular envelope.
// Preserve this counterexample: a tiny residual cannot establish regrasp direction.
const ellipticalCylinder = [0, 1.1, 2.4, 3.8, 5.1].map(a => ({
  x: .1+.01*Math.cos(2*a), y: .05*Math.cos(a), z: .09+.035*Math.sin(a),
}));
const ambiguous = fitLocalSurface(ellipticalCylinder);
assert.equal(ambiguous.direction, "+X");
assert(ambiguous.rmsMm < 1e-8);
assert(ambiguous.reason.includes("trend only"));
assert.equal(fitLocalSurface(ellipticalCylinder.map(p => ({ ...p, x: .2-p.x }))).direction, "-X");
console.log("Model limitation reproduced: untapered elliptical sections can mimic signed circular taper");
