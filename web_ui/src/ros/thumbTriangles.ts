import { decodeFingerIds, type GraspDebugMessage, type Point3 } from "./types.ts";

export const THUMB_TRIANGLES = [
  { fingers: [1, 2, 3], label: "Thumb · Index · Middle", color: "#e85d4a" },
  { fingers: [1, 2, 4], label: "Thumb · Index · Ring", color: "#e5a21a" },
  { fingers: [1, 2, 5], label: "Thumb · Index · Pinky", color: "#46a85d" },
  { fingers: [1, 3, 4], label: "Thumb · Middle · Ring", color: "#279dd1" },
  { fingers: [1, 3, 5], label: "Thumb · Middle · Pinky", color: "#8060cf" },
  { fingers: [1, 4, 5], label: "Thumb · Ring · Pinky", color: "#d458a6" },
] as const;

export function thumbTrianglePoints(debug: GraspDebugMessage | null, fingers: readonly number[]): Point3[] | null {
  if (!debug || debug.header.frame_id !== "link_base" || debug.controller_state !== "GROPED_GRASP" || debug.teaching_mode) return null;
  const ids = decodeFingerIds(debug.finger_ids);
  const active = decodeFingerIds(debug.active_finger_ids ?? []);
  if (new Set(ids).size !== ids.length || !fingers.every(id => active.includes(id) && ids.includes(id))) return null;
  const points = fingers.map(id => debug.fingertip_positions?.[ids.indexOf(id)]);
  if (points.some(p => !p || ![p.x, p.y, p.z].every(Number.isFinite))) return null;
  const [a, b, c] = points;
  const u = [b.x-a.x, b.y-a.y, b.z-a.z], v = [c.x-a.x, c.y-a.y, c.z-a.z];
  const area = Math.hypot(u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]);
  return area > Math.max(1e-12, .001*Math.hypot(...u)*Math.hypot(...v)) ? points : null;
}

export function triangleXZAngleDeg(points: Point3[] | null): number | null {
  if (!points || points.length !== 3 || points.some(p => ![p.x, p.y, p.z].every(Number.isFinite))) return null;
  const [a, b, c] = points;
  const u = [b.x-a.x, b.y-a.y, b.z-a.z], v = [c.x-a.x, c.y-a.y, c.z-a.z];
  const nx = u[1]*v[2]-u[2]*v[1], ny = u[2]*v[0]-u[0]*v[2], nz = u[0]*v[1]-u[1]*v[0];
  const length = Math.hypot(nx, nz);
  if (length <= Math.max(1e-12, 1e-6*Math.hypot(nx, ny, nz))) return null;
  return Math.atan2(Math.abs(nx), Math.abs(nz))*180/Math.PI;
}

export function triangleAreaMm2(points: Point3[] | null): number | null {
  if (!points || points.length !== 3 || points.some(p => ![p.x, p.y, p.z].every(Number.isFinite))) return null;
  const [a, b, c] = points;
  const u = [b.x-a.x, b.y-a.y, b.z-a.z], v = [c.x-a.x, c.y-a.y, c.z-a.z];
  return .5e6 * Math.hypot(u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]);
}

export interface TriangleHeightSample {
  meanXmm: number;
  projectedAreaMm2: number;
}

export function triangleHeightSample(points: Point3[] | null): TriangleHeightSample | null {
  if (!points || points.length !== 3 || points.some(p => ![p.x, p.y, p.z].every(Number.isFinite))) return null;
  const [a, b, c] = points;
  return {
    meanXmm: (a.x+b.x+c.x)/3*1000,
    projectedAreaMm2: .5e6*Math.abs((b.y-a.y)*(c.z-a.z)-(b.z-a.z)*(c.y-a.y)),
  };
}
