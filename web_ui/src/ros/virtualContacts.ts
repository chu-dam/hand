import { fitPcaSection, pcaSectionFromDebug, type PcaSection } from "./pcaGeometry.ts";
import { decodeFingerIds, type GraspDebugMessage, type Point3 } from "./types.ts";

export const VIRTUAL_CONTACT_OFFSET_M = .009;
export interface VirtualContactGeometry {
  debug: GraspDebugMessage;
  center: Point3;
  origins: Point3[];
  section: PcaSection | null;
}

export function virtualContactsFromDebug(debug: GraspDebugMessage | null): VirtualContactGeometry | null {
  if (!debug) return null;
  const ids = decodeFingerIds(debug.finger_ids);
  if (new Set(ids).size !== ids.length) return null;
  const section = pcaSectionFromDebug(debug);
  if (!section) return null;
  const origins = [1, 2, 3, 4, 5].map(id => ({ ...debug.fingertip_positions[ids.indexOf(id)] }));
  // Incoming FK points already include the physical 5 mm thumb extension.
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
