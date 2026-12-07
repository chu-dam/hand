import { decodeFingerIds, type GraspDebugMessage, type Point3 } from "./types.ts";
import { fitEllipseContacts } from "./ellipseContactFit.ts";

const FINGERTIP_RADIUS_M = 0.009;

export interface PcaSection {
  center: Point3;
  major: number;
  minor: number;
  axisU: Point3;
  axisV: Point3;
  orientationValid: boolean;
  fitRms: number;
}

export function fitPcaSection(points: Point3[], tipRadius = FINGERTIP_RADIUS_M): PcaSection | null {
  if (points.length !== 5 || points.some((p) => ![p.x, p.y, p.z].every(Number.isFinite))) return null;
  const center = points.reduce((c, p) => ({ x: c.x + p.x / 5, y: c.y + p.y / 5, z: c.z + p.z / 5 }), { x: 0, y: 0, z: 0 });
  const covariance = Array.from({ length: 3 }, () => [0, 0, 0]);
  for (const p of points) {
    const offset = [p.x - center.x, p.y - center.y, p.z - center.z];
    for (let i = 0; i < 3; i += 1) {
      for (let j = 0; j < 3; j += 1) covariance[i][j] += offset[i] * offset[j] / 5;
    }
  }
  // Symmetric covariance eigenvectors span the same best-fit UV plane as centered-point SVD.
  const basis = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const totalVariance = covariance[0][0] + covariance[1][1] + covariance[2][2];
  for (let iteration = 0; iteration < 24; iteration += 1) {
    let p = 0, q = 1;
    for (const [i, j] of [[0, 2], [1, 2]]) {
      if (Math.abs(covariance[i][j]) > Math.abs(covariance[p][q])) { p = i; q = j; }
    }
    if (Math.abs(covariance[p][q]) <= totalVariance * 1e-14) break;
    const angle = 0.5 * Math.atan2(2 * covariance[p][q], covariance[p][p] - covariance[q][q]);
    const c = Math.cos(angle), s = Math.sin(angle);
    const pp = covariance[p][p], qq = covariance[q][q], pq = covariance[p][q];
    covariance[p][p] = c * c * pp + 2 * c * s * pq + s * s * qq;
    covariance[q][q] = s * s * pp - 2 * c * s * pq + c * c * qq;
    covariance[p][q] = covariance[q][p] = 0;
    for (let k = 0; k < 3; k += 1) {
      if (k !== p && k !== q) {
        const kp = covariance[k][p], kq = covariance[k][q];
        covariance[k][p] = covariance[p][k] = c * kp + s * kq;
        covariance[k][q] = covariance[q][k] = -s * kp + c * kq;
      }
      const up = basis[k][p], uq = basis[k][q];
      basis[k][p] = c * up + s * uq;
      basis[k][q] = -s * up + c * uq;
    }
  }
  const order = [0, 1, 2].sort((a, b) => covariance[b][b] - covariance[a][a]);
  const majorVariance = covariance[order[0]][order[0]];
  const minorVariance = covariance[order[1]][order[1]];
  if (minorVariance <= 1e-12) return null;
  const axis = (index: number): Point3 => {
    const values = basis.map((row) => row[index]);
    const largest = values.reduce((best, value, i) => Math.abs(value) > Math.abs(values[best]) ? i : best, 0);
    const sign = values[largest] < 0 ? -1 : 1;
    return { x: sign * values[0], y: sign * values[1], z: sign * values[2] };
  };
  const u = axis(order[0]), v = axis(order[1]);
  const projected = points.map((p): [number, number] => [
    (p.x - center.x) * u.x + (p.y - center.y) * u.y + (p.z - center.z) * u.z,
    (p.x - center.x) * v.x + (p.y - center.y) * v.y + (p.z - center.z) * v.z,
  ]);
  const fit = fitEllipseContacts(projected, Math.sqrt(2 * majorVariance), Math.sqrt(2 * minorVariance), tipRadius);
  if (!fit) return null;
  const angle = fit.angle + (fit.b > fit.a ? Math.PI / 2 : 0);
  const c = Math.cos(angle), s = Math.sin(angle);
  return {
    center: {
      x: center.x + u.x * fit.center[0] + v.x * fit.center[1],
      y: center.y + u.y * fit.center[0] + v.y * fit.center[1],
      z: center.z + u.z * fit.center[0] + v.z * fit.center[1],
    },
    major: Math.max(fit.a, fit.b),
    minor: Math.min(fit.a, fit.b),
    axisU: { x: c * u.x + s * v.x, y: c * u.y + s * v.y, z: c * u.z + s * v.z },
    axisV: { x: -s * u.x + c * v.x, y: -s * u.y + c * v.y, z: -s * u.z + c * v.z },
    orientationValid: Math.abs(fit.a ** 2 - fit.b ** 2) / (fit.a ** 2 + fit.b ** 2) > 0.05,
    fitRms: fit.rms,
  };
}

export function pcaSectionFromDebug(debug: GraspDebugMessage | null): PcaSection | null {
  if (!debug || debug.header.frame_id !== "link_base" || debug.controller_state !== "GROPED_GRASP" || debug.teaching_mode) return null;
  const active = decodeFingerIds(debug.active_finger_ids ?? []);
  const ids = decodeFingerIds(debug.finger_ids);
  if (active.length !== 5 || new Set(active).size !== 5 || ![1, 2, 3, 4, 5].every((id) => active.includes(id))) return null;
  const points = [1, 2, 3, 4, 5].map((id) => debug.fingertip_positions[ids.indexOf(id)]);
  return points.some((p) => !p) ? null : fitPcaSection(points);
}
