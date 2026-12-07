import assert from "node:assert/strict";
import { fitLocalSurface } from "./localSurfaceFit.ts";
import { localSurfacePositions, surfacePositionsInWorld } from "./localSurfaceGeometry.ts";
const heights = [-.012, .007, -.003, .013, -.007];
const angles = [0, 1.1, 2.4, 3.8, 5.1];
const points = radius => heights.map((h, i) => ({ x: .1+h,
  y: .018+radius(h)*Math.cos(angles[i]), z: .09+radius(h)*Math.sin(angles[i]) }));
for (const slope of [-.25, .25]) {
  const contacts = points(h => .04+slope*h);
  const fit = fitLocalSurface(contacts);
  assert(fit.model);
  assert.equal(Math.sign(fit.radiusSlope), Math.sign(slope));
  assert(Math.abs(fit.radiusSlope-slope) < .04);
  assert.equal(fit.model.minX, Math.min(...contacts.map(p => p.x)));
  assert(Math.abs(fit.model.maxX-Math.max(...contacts.map(p => p.x))) < 1e-12);
  const mesh = localSurfacePositions(fit.model);
  const m = fit.model;
  for (let i = 0; i < mesh.length; i += 3) {
    const expected = m.radiusSquared+m.radiusSquaredSlope*(mesh[i]-m.referenceX);
    assert(Math.abs((mesh[i+1]-m.centerY)**2+(mesh[i+2]-m.centerZ)**2-expected) < 2e-9);
  }
  const origin = { x: m.referenceX, y: m.centerY, z: m.centerZ };
  const world = surfacePositionsInWorld(mesh, origin, [0,-1,0, 1,0,0, 0,0,1]);
  for (let i = 0; i < mesh.length; i += 3) {
    assert(Math.abs(world[i]+mesh[i+1]-origin.y) < 1e-8);
    assert(Math.abs(world[i+1]-mesh[i]+origin.x) < 1e-8);
    assert(Math.abs(world[i+2]-mesh[i+2]+origin.z) < 1e-8);
  }
}
for (const center of [-.012, 0, .012]) {
  const fit = fitLocalSurface(points(h => Math.sqrt(.04**2-(h-center)**2)));
  assert(fit.model);
  if (center) assert.equal(Math.sign(fit.radiusSlope), Math.sign(center));
  else assert(Math.abs(fit.radiusSlope) < .1, "Local first-order sphere fit should be near its maximum section");
}
assert.equal(fitLocalSurface(points(() => .04).map(p => ({ ...p, x: .1 }))).model, undefined);
console.log("Direct local surface checks passed: cup taper reversal, sphere-height trend, observed bounds, fitted equation and unexaggerated world transformation");
