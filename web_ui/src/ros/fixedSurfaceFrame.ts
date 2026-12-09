import type { PcaSection } from "./pcaGeometry.ts";
import { fitLocalSurface, surfaceFitFromDebug } from "./localSurfaceFit.ts";
import type { GraspDebugMessage, Point3 } from "./types.ts";

// Model X is the PCA plane normal; model Y/Z follow the PCA ellipse axes.
export interface SurfaceFrame { origin: Point3; n: Point3; u: Point3; v: Point3; scaleU: number; scaleV: number }
const dot = (a: Point3, b: Point3) => a.x*b.x+a.y*b.y+a.z*b.z;

export function surfaceFrameFromSection(section: PcaSection): SurfaceFrame {
  const u = { ...section.axisU }, v = { ...section.axisV };
  const n = { x: u.y*v.z-u.z*v.y, y: u.z*v.x-u.x*v.z, z: u.x*v.y-u.y*v.x };
  // Make positive height agree with hand +X, independently of PCA eigenvector signs.
  if (n.x < 0) for (const key of ["x", "y", "z"] as const) { n[key] *= -1; v[key] *= -1; }
  // Area-preserving normalization: circles in model coordinates become PCA-ratio ellipses.
  const scaleU = Math.sqrt(section.major/section.minor);
  return { origin: { ...section.center }, n, u, v, scaleU, scaleV: 1/scaleU };
}

export function fitInSurfaceFrame(debug: GraspDebugMessage | null, frame: SurfaceFrame) {
  if (![frame.scaleU, frame.scaleV].every(value => Number.isFinite(value) && value > 0) || !debug || !debug.fingertip_positions?.every(p => p && [p.x, p.y, p.z].every(Number.isFinite))) return surfaceFitFromDebug(null);
  const points = debug.fingertip_positions.map(p => {
    const d = { x: p.x-frame.origin.x, y: p.y-frame.origin.y, z: p.z-frame.origin.z };
    return { x: dot(d, frame.n), y: dot(d, frame.u)/frame.scaleU, z: dot(d, frame.v)/frame.scaleV };
  });
  return surfaceFitFromDebug({ ...debug, fingertip_positions: points });
}

// Rotate axes only, without ellipse normalization, for comparison with the local-X circle fit.
export function fitCircularInSurfaceFrame(points: Point3[] | null, frame: SurfaceFrame) {
  return fitLocalSurface(points?.map(p => {
    const d = { x: p.x-frame.origin.x, y: p.y-frame.origin.y, z: p.z-frame.origin.z };
    return { x: dot(d, frame.n), y: dot(d, frame.u), z: dot(d, frame.v) };
  }) ?? null);
}

export function localXEllipseFrameFromSection(section: PcaSection): SurfaceFrame {
  // Keep height along hand X; use the projected PCA major direction only within YZ.
  let y = section.axisU.y, z = section.axisU.z;
  if (Math.hypot(y, z) < 1e-6) {
    y = section.axisV.z;
    z = -section.axisV.y;
  }
  const length = Math.hypot(y, z);
  const scaleU = Math.sqrt(section.major/section.minor);
  return { origin: { ...section.center }, n: { x: 1, y: 0, z: 0 },
    u: { x: 0, y: y/length, z: z/length }, v: { x: 0, y: -z/length, z: y/length },
    scaleU, scaleV: 1/scaleU };
}

export function fitEllipticalInSurfaceFrame(points: Point3[] | null, frame: SurfaceFrame) {
  if (![frame.scaleU, frame.scaleV].every(value => Number.isFinite(value) && value > 0)) return fitLocalSurface(null);
  return fitLocalSurface(points?.map(p => {
    const d = { x: p.x-frame.origin.x, y: p.y-frame.origin.y, z: p.z-frame.origin.z };
    return { x: dot(d, frame.n), y: dot(d, frame.u)/frame.scaleU, z: dot(d, frame.v)/frame.scaleV };
  }) ?? null);
}

export function surfacePositionsToHand(positions: Float32Array, frame: SurfaceFrame): Float32Array {
  const result = new Float32Array(positions.length);
  for (let i = 0; i < positions.length; i += 3) {
    for (const [j, key] of (["x", "y", "z"] as const).entries()) {
      result[i+j] = frame.origin[key]+frame.n[key]*positions[i]+frame.u[key]*frame.scaleU*positions[i+1]+frame.v[key]*frame.scaleV*positions[i+2];
    }
  }
  return result;
}
