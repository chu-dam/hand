import assert from "node:assert/strict";
import { fitLocalSurface } from "./localSurfaceFit.ts";
import { localSurfacePositions, localSurfaceGrid, LOCAL_SURFACE_INDICES,
  SURFACE_VERTEX_COUNT, SURFACE_HEIGHT_SEGMENTS, SURFACE_RING_SEGMENTS } from "./localSurfaceGeometry.ts";

for (const k of [-8, 0, 8]) {
  const heights = [-12, 7, -3, 13, -7];
  const points = [0, 1.1, 2.4, 3.8, 5.1].map((angle, i) => {
    const r = Math.sqrt(1600+k*heights[i])/1000;
    return { x: .1+heights[i]/1000, y: .018+r*Math.cos(angle), z: .09+r*Math.sin(angle) };
  });
  const fit = fitLocalSurface(points);
  assert(fit.model);
  const model = fit.model;
  assert(Math.abs(model.radiusSquaredSlope/(2*Math.sqrt(model.radiusSquared))-fit.radiusSlope) < 1e-10);
  const positions = localSurfacePositions(model);
  assert.equal(positions.length, SURFACE_VERTEX_COUNT*3);
  for (let i = 0; i < positions.length; i += 3) {
    const [x, y, z] = positions.slice(i, i+3);
    assert(x >= model.minX-1e-8 && x <= model.maxX+1e-8);
    assert(Math.abs((y-model.centerY)**2+(z-model.centerZ)**2
      -model.radiusSquared-model.radiusSquaredSlope*(x-model.referenceX)) < 2e-9);
  }
  const firstRadius = Math.hypot(positions[1]-model.centerY, positions[2]-model.centerZ);
  assert(Math.abs(firstRadius*1000-fit.lowRadiusMm) < 1e-4);
  assert.equal(LOCAL_SURFACE_INDICES.length, SURFACE_HEIGHT_SEGMENTS*SURFACE_RING_SEGMENTS*6);
  assert(LOCAL_SURFACE_INDICES.every(i => i >= 0 && i < SURFACE_VERTEX_COUNT));
  const grid = localSurfaceGrid(positions);
  assert.equal(grid.length, (3*SURFACE_RING_SEGMENTS+6*SURFACE_HEIGHT_SEGMENTS)*6);
  assert([...grid].every(Number.isFinite));
  assert.equal(localSurfacePositions({ ...model, maxX: model.minX }), null);
  assert.equal(localSurfacePositions({ ...model, radiusSquared: -1 }), null);
  assert.equal(localSurfacePositions({ ...model, centerY: NaN }), null);
}
assert.equal(fitLocalSurface(null).model, undefined);
console.log("Local surface mesh checks passed: fitted equation, meter units, observed bounds, taper signs and invalid-data hiding");
