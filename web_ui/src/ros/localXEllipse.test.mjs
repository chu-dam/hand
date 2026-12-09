import assert from "node:assert/strict";
import { localXEllipseFrameFromSection, fitEllipticalInSurfaceFrame, surfacePositionsToHand } from "./fixedSurfaceFrame.ts";
import { fitLocalSurface } from "./localSurfaceFit.ts";
import { localSurfacePositions } from "./localSurfaceGeometry.ts";
const theta = .6;
const section = { center: {x:.1,y:.02,z:.09}, major:.06, minor:.03,
  axisU:{x:Math.sin(theta),y:Math.cos(theta),z:0}, axisV:{x:0,y:0,z:1} };
const frame = localXEllipseFrameFromSection(section);
assert.deepEqual(frame.n, {x:1,y:0,z:0});
assert.equal(frame.u.x, 0); assert.equal(frame.v.x, 0);
assert(Math.abs(frame.scaleU/frame.scaleV-2) < 1e-12);
assert(Math.abs(frame.scaleU*frame.scaleV-1) < 1e-12);
const heights = [-12,7,-3,13,-7], angles=[0,1.1,2.4,3.8,5.1];
for (const k of [-8,0,8]) {
  const points = heights.map((h,i) => {
    const radius=Math.sqrt(1600+k*h)/1000;
    return {x:section.center.x+h/1000,
      y:section.center.y+frame.scaleU*radius*Math.cos(angles[i]),
      z:section.center.z+frame.scaleV*radius*Math.sin(angles[i])};
  });
  const fit=fitEllipticalInSurfaceFrame(points,frame);
  assert(fit.model);
  assert(Math.abs(fit.radiusSlope-k/(2*Math.sqrt(1600+k*heights.reduce((a,b)=>a+b)/5))) < 1e-10);
  assert(Math.abs(fit.spanMm-fitLocalSurface(points).spanMm) < 1e-10);
  const model=fit.model, mesh=surfacePositionsToHand(localSurfacePositions(model),frame);
  for (let i=0;i<mesh.length;i+=3) {
    const x=mesh[i]-section.center.x;
    const y=(mesh[i+1]-section.center.y)/frame.scaleU-model.centerY;
    const z=(mesh[i+2]-section.center.z)/frame.scaleV-model.centerZ;
    assert(Math.abs(y*y+z*z-model.radiusSquared-model.radiusSquaredSlope*(x-model.referenceX)) < 2e-9);
    assert(mesh[i] >= section.center.x+model.minX-1e-8 && mesh[i] <= section.center.x+model.maxX+1e-8);
  }
  const circularFrame=localXEllipseFrameFromSection({...section,major:.04,minor:.04});
  const circular=fitEllipticalInSurfaceFrame(points,circularFrame);
  assert(Math.abs(circular.radiusSlope-fitLocalSurface(points).radiusSlope) < 1e-10);
}
const fallback=localXEllipseFrameFromSection({...section,axisU:{x:1,y:0,z:0},axisV:{x:0,y:0,z:1}});
assert(Math.hypot(fallback.u.x,fallback.u.y-1,fallback.u.z) < 1e-12);
assert.equal(fitEllipticalInSurfaceFrame(null,frame).model,undefined);
assert.equal(fitEllipticalInSurfaceFrame([], {...frame,scaleU:NaN}).model,undefined);
console.log("Local-X ellipse checks passed: fixed X height, PCA ratio, area preservation, signed taper recovery, mesh mapping, circle equivalence and projected-axis fallback");
