import { fitPcaSection } from "./pcaGeometry.ts";
import type { GraspDebugMessage } from "./types.ts";

export function surfaceSnapshotFromDebug(debug: GraspDebugMessage | null) {
  const points = debug?.surface_feedback_contact_points;
  if (!debug || debug.pose_type !== 6 || !debug.surface_feedback_final_valid
    || !debug.surface_feedback_valid || !debug.surface_feedback_snapshot_id
    || !points || points.length !== 5 || points.some(p => !p || ![p.x,p.y,p.z].every(Number.isFinite))) return null;
  return { section: fitPcaSection(points, 0), debug: {
    ...debug, controller_state: "GROPED_GRASP", finger_ids: [1,2,3,4,5],
    active_finger_ids: [1,2,3,4,5], fingertip_positions: points,
  } };
}
