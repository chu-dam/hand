import { decodeFingerIds, type GraspDebugMessage, type Point3 } from "./types.ts";

export interface LocalSurfaceModel {
  referenceX: number;
  centerY: number;
  centerZ: number;
  radiusSquared: number;
  radiusSquaredSlope: number;
  minX: number;
  maxX: number;
}

interface SurfaceFit {
  direction: "+X" | "-X" | "Unclear";
  reason: string;
  spanMm?: number;
  rmsMm?: number;
  lowRadiusMm?: number;
  highRadiusMm?: number;
  radiusSlope?: number;
  model?: LocalSurfaceModel;
}

// Four-column least squares, with column scaling and QR instead of normal equations.
function solveSurface(rows: number[][], target: number[]): number[] | null {
  const scales = rows[0].map((_, j) => Math.hypot(...rows.map(row => row[j])));
  if (scales.some(s => s < 1e-9)) return null;
  const q: number[][] = [], r = Array.from({ length: 4 }, () => Array(4).fill(0));
  for (let j = 0; j < 4; j++) {
    const column = rows.map(row => row[j]/scales[j]);
    for (let k = 0; k < j; k++) {
      r[k][j] = column.reduce((sum, value, i) => sum+value*q[k][i], 0);
      column.forEach((_, i) => { column[i] -= r[k][j]*q[k][i]; });
    }
    r[j][j] = Math.hypot(...column);
    if (r[j][j] < .05) return null;
    q.push(column.map(value => value/r[j][j]));
  }
  const result = q.map(column => column.reduce((sum, value, i) => sum+value*target[i], 0));
  for (let j = 3; j >= 0; j--) {
    for (let k = j+1; k < 4; k++) result[j] -= r[j][k]*result[k];
    result[j] /= r[j][j];
  }
  return result.map((value, j) => value/scales[j]);
}

export function fitLocalSurface(points: Point3[] | null): SurfaceFit {
  const reject = (reason: string, extra: Partial<SurfaceFit> = {}): SurfaceFit => ({ ...extra, direction: "Unclear", reason });
  if (!points || points.length !== 5 || points.some(p => !p || ![p.x, p.y, p.z].every(Number.isFinite))) {
    return reject("Waiting for five valid FK fingertips in a 5F grasp.");
  }
  const origin = ["x", "y", "z"].map(key => points.reduce((sum, p) => sum+p[key as keyof Point3], 0)/5*1000);
  const local = points.map(p => [p.x*1000-origin[0], p.y*1000-origin[1], p.z*1000-origin[2]]);
  const minX = Math.min(...local.map(p => p[0])), maxX = Math.max(...local.map(p => p[0]));
  const spanMm = maxX-minX;
  if (spanMm < 2) return reject("Fingertip X span is below 2 mm; height variation is insufficient.", { spanMm });
  // Local model: (y-cy)^2+(z-cz)^2 = r0^2+k*(x-x0).
  // shortcut: circular sections with an X-parallel centerline; revisit for tilted/elliptical objects.
  const solution = solveSurface(local.map(([x, y, z]) => [1, y, z, x]), local.map(([, y, z]) => y*y+z*z));
  if (!solution) return reject("Point layout cannot separate taper from YZ center displacement.", { spanMm });
  const [constant, twiceY, twiceZ, k] = solution;
  const cy = twiceY/2, cz = twiceZ/2;
  const rSquared = constant+cy*cy+cz*cz;
  const lowSquared = rSquared+k*minX, highSquared = rSquared+k*maxX;
  if (![...solution, rSquared, lowSquared, highSquared].every(Number.isFinite)
      || Math.min(rSquared, lowSquared, highSquared) <= 0) {
    return reject("The fitted local section has an invalid radius.", { spanMm });
  }
  const lowRadiusMm = Math.sqrt(lowSquared), highRadiusMm = Math.sqrt(highSquared);
  const radius = Math.sqrt(rSquared);
  const rmsMm = Math.sqrt(local.reduce((sum, [x, y, z]) => {
    const error = Math.hypot(y-cy, z-cz)-Math.sqrt(rSquared+k*x);
    return sum+error*error;
  }, 0)/5);
  // Mesh parameters use hand-local meters; keep the fitted coefficients unchanged.
  const model: LocalSurfaceModel = {
    referenceX: origin[0]/1000, centerY: (origin[1]+cy)/1000, centerZ: (origin[2]+cz)/1000,
    radiusSquared: rSquared/1e6, radiusSquaredSlope: k/1000,
    minX: (origin[0]+minX)/1000, maxX: (origin[0]+maxX)/1000,
  };
  const metrics = { spanMm, rmsMm, lowRadiusMm, highRadiusMm, radiusSlope: k/(2*radius), model };
  const angles = local.map(([, y, z]) => Math.atan2(z-cz, y-cy)).sort((a, b) => a-b);
  const gaps = angles.map((a, i) => (i < 4 ? angles[i+1] : angles[0]+2*Math.PI)-a);
  if (Math.max(...gaps) > Math.PI+.05) return reject("Fingertips do not surround the fitted YZ center.", metrics);
  if (rmsMm > Math.max(1, .05*radius)) return reject("Circular-section model does not fit these fingertips well.", metrics);
  const deltaRadius = highRadiusMm-lowRadiusMm;
  if (Math.abs(deltaRadius) <= Math.max(.5, 2*rmsMm)) {
    return reject("No clear local widening over the sampled X range; this does not locate the center.", metrics);
  }
  return { ...metrics, direction: deltaRadius > 0 ? "+X" : "-X",
    reason: "Circular-model trend only; elliptical sections and fingertip layout can produce the same sign." };
}

export function surfaceFitFromDebug(debug: GraspDebugMessage | null): SurfaceFit {
  if (!debug || debug.header.frame_id !== "link_base" || debug.controller_state !== "GROPED_GRASP" || debug.teaching_mode) return fitLocalSurface(null);
  const ids = decodeFingerIds(debug.finger_ids), active = decodeFingerIds(debug.active_finger_ids ?? []);
  if (new Set(ids).size !== ids.length || new Set(active).size !== 5 || ![1, 2, 3, 4, 5].every(id => ids.includes(id) && active.includes(id))) return fitLocalSurface(null);
  return fitLocalSurface([1, 2, 3, 4, 5].map(id => debug.fingertip_positions?.[ids.indexOf(id)]));
}
