import { fitPcaSection, pcaSectionFromDebug, type PcaSection } from "./pcaGeometry.ts";
import { decodeFingerIds, type GraspDebugMessage, type JointStateMessage, type HandSide, type Point3 } from "./types.ts";

export const VIRTUAL_CONTACT_OFFSET_M = .009;
export const THUMB_EXTENSION_M = .005;

export function thumbExtensionDirection(state: JointStateMessage | null, side: HandSide): Point3 | null {
  if (!state) return null;
  const q = [1, 2, 3, 4].map(j => state.position[state.name.indexOf(`joint_1_${j}`)]);
  if (!q.every(Number.isFinite)) return null;
  const [a, b, c, d] = q, sign = side === "right" ? 1 : -1;
  // Unit direction multiplying the terminal 31.8 mm link in the left/right FK formulas.
  return {
    x: sign*(-Math.sin(b)*Math.cos(c+d)),
    y: sign*(-Math.sin(a)*Math.sin(c+d)+Math.cos(a)*Math.cos(b)*Math.cos(c+d)),
    z: sign*(Math.sin(a)*Math.cos(b)*Math.cos(c+d)+Math.cos(a)*Math.sin(c+d)),
  };
}

export interface VirtualContactGeometry {
  debug: GraspDebugMessage;
  center: Point3;
  origins: Point3[];
  section: PcaSection | null;
}

export function virtualContactsFromDebug(debug: GraspDebugMessage | null, state: JointStateMessage | null, side: HandSide): VirtualContactGeometry | null {
  if (!debug) return null;
  const ids = decodeFingerIds(debug.finger_ids);
  if (new Set(ids).size !== ids.length) return null;
  const section = pcaSectionFromDebug(debug);
  const direction = thumbExtensionDirection(state, side);
  if (!section || !direction) return null;
  const origins = [1, 2, 3, 4, 5].map(id => ({ ...debug.fingertip_positions[ids.indexOf(id)] }));
  origins[0] = { x: origins[0].x+THUMB_EXTENSION_M*direction.x,
    y: origins[0].y+THUMB_EXTENSION_M*direction.y, z: origins[0].z+THUMB_EXTENSION_M*direction.z };
  const contacts: Point3[] = [];
  for (const p of origins) {
    const dx = section.center.x-p.x, dy = section.center.y-p.y, dz = section.center.z-p.z;
    const distance = Math.hypot(dx, dy, dz);
    if (!Number.isFinite(distance) || distance <= VIRTUAL_CONTACT_OFFSET_M) return null;
    const scale = VIRTUAL_CONTACT_OFFSET_M/distance;
    contacts.push({ x: p.x+scale*dx, y: p.y+scale*dy, z: p.z+scale*dz });
  }
  // Pose 6 fits surface points directly; the 9 mm offset was already applied above.
  const displayedSection = debug.pose_type === 6 ? fitPcaSection(contacts, 0) : section;
  return { center: section.center, origins, section: displayedSection,
    debug: { ...debug, finger_ids: [1, 2, 3, 4, 5], fingertip_positions: contacts } };
}
