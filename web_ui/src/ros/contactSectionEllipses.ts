import type { PcaSection } from "./pcaGeometry.ts";
import { rotateVectorToWorld } from "./frames.ts";
import type { Point3, RotationMatrix3 } from "./types.ts";

export function contactSectionEllipse(section: PcaSection, contact: Point3) {
  if (!contact || ![section.major, section.minor, ...Object.values(section.center),
    ...Object.values(section.axisU), ...Object.values(section.axisV), ...Object.values(contact)].every(Number.isFinite)
    || Math.min(section.major, section.minor) <= 0) return null;
  const u = section.axisU, v = section.axisV;
  const normal = { x: u.y*v.z-u.z*v.y, y: u.z*v.x-u.x*v.z, z: u.x*v.y-u.y*v.x };
  const length = Math.hypot(normal.x, normal.y, normal.z);
  if (length < 1e-9) return null;
  normal.x /= length; normal.y /= length; normal.z /= length;
  const d = { x: contact.x-section.center.x, y: contact.y-section.center.y, z: contact.z-section.center.z };
  const height = d.x*normal.x+d.y*normal.y+d.z*normal.z;
  const du = d.x*u.x+d.y*u.y+d.z*u.z, dv = d.x*v.x+d.y*v.y+d.z*v.z;
  const planarDistance = Math.hypot(du, dv);
  if (planarDistance < 1e-9) return null;
  // Set the ellipse radius in the contact's projected direction to the full 3D center distance.
  const scale = Math.hypot(du/section.major, dv/section.minor)
    * Math.hypot(d.x, d.y, d.z)/planarDistance;
  if (!Number.isFinite(scale) || scale < 1e-6) return null;
  return {
    center: { x: section.center.x+height*normal.x, y: section.center.y+height*normal.y, z: section.center.z+height*normal.z },
    major: scale*section.major, minor: scale*section.minor, scale, height,
    phase: Math.atan2(dv/section.minor, du/section.major),
  };
}

export const CONTACT_SECTION_SEGMENTS = 96;

export function contactSectionPreviewRings(section: PcaSection, contacts: Point3[], heightScale = 10, shapeGain = 1) {
  if (!Number.isFinite(heightScale) || heightScale <= 0 || !Number.isFinite(shapeGain) || shapeGain < 1 || contacts.length !== 5) return null;
  const samples = contacts.map(point => contactSectionEllipse(section, point));
  if (samples.some(sample => !sample)) return null;
  const displayScales = samples.map(sample => Math.max(.05, 1+shapeGain*(1/sample!.scale-1)));
  const nx = section.axisU.y*section.axisV.z-section.axisU.z*section.axisV.y;
  const sign = nx < 0 ? -1 : 1;
  return [{ major: section.major, minor: section.minor, height: 0 }, ...samples].map((sample, index) => {
    const positions = new Float32Array(CONTACT_SECTION_SEGMENTS*3);
    // Display only: larger measured radius becomes smaller, relative to the fixed reference.
    const scale = index === 0 ? 1 : displayScales[index-1];
    for (let i = 0; i < CONTACT_SECTION_SEGMENTS; i++) {
      const angle = i*2*Math.PI/CONTACT_SECTION_SEGMENTS;
      positions[i*3] = section.major*scale*Math.cos(angle);
      positions[i*3+1] = sign*sample!.height*heightScale;
      positions[i*3+2] = -section.minor*scale*Math.sin(angle);
    }
    return positions;
  });
}

export function contactSectionWall(rings: Float32Array[]) {
  const size = CONTACT_SECTION_SEGMENTS*3;
  if (rings.some(ring => ring.length !== size || !ring.every(Number.isFinite))) return null;
  const ordered = [...rings].sort((a, b) => a[1]-b[1]);
  const levels: Float32Array[] = [];
  for (const ring of ordered) {
    const last = levels.at(-1);
    if (last && Math.abs(ring[1]-last[1]) < 1e-6) {
      // Coincident heights can specify incompatible radii; use the outer envelope for the wall.
      if (ring[0] > last[0]) levels[levels.length-1] = ring;
    } else levels.push(ring);
  }
  if (levels.length < 2) return null;
  const values = [...levels[0]], indices: number[] = [];
  const steps = 12;
  for (let i = 1; i < levels.length; i++) {
    const low = levels[i-1], high = levels[i];
    for (let step = 1; step <= steps; step++) {
      const t = step/steps, smooth = t*t*(3-2*t);
      for (let j = 0; j < CONTACT_SECTION_SEGMENTS; j++) {
        values.push(low[j*3]+smooth*(high[j*3]-low[j*3]),
          low[1]+t*(high[1]-low[1]),
          low[j*3+2]+smooth*(high[j*3+2]-low[j*3+2]));
      }
    }
  }
  const rows = 1+(levels.length-1)*steps;
  for (let i = 0; i < rows-1; i++) for (let j = 0; j < CONTACT_SECTION_SEGMENTS; j++) {
    const next = (j+1)%CONTACT_SECTION_SEGMENTS;
    const a = i*CONTACT_SECTION_SEGMENTS+j, b = (i+1)*CONTACT_SECTION_SEGMENTS+j;
    indices.push(a, b, i*CONTACT_SECTION_SEGMENTS+next,
      i*CONTACT_SECTION_SEGMENTS+next, b, (i+1)*CONTACT_SECTION_SEGMENTS+next);
  }
  return { positions: new Float32Array(values), indices };
}

export function contactSectionPreviewToWorld(section: PcaSection, positions: Float32Array, handToWorld: RotationMatrix3) {
  const u = section.axisU, v = section.axisV;
  const n = { x: u.y*v.z-u.z*v.y, y: u.z*v.x-u.x*v.z, z: u.x*v.y-u.y*v.x };
  const length = Math.hypot(n.x, n.y, n.z);
  const sign = n.x < 0 ? -1 : 1;
  const result = new Float32Array(positions.length);
  for (let i = 0; i < positions.length; i += 3) {
    // Preview coordinates are (U, positive-hand-X normal, -V); restore the PCA basis first.
    const du = positions[i], dn = sign*positions[i+1]/length, dv = -sign*positions[i+2];
    const world = rotateVectorToWorld({
      x: u.x*du+n.x*dn+v.x*dv,
      y: u.y*du+n.y*dn+v.y*dv,
      z: u.z*du+n.z*dn+v.z*dv,
    }, handToWorld);
    result[i] = world.x; result[i+1] = world.y; result[i+2] = world.z;
  }
  return result;
}
